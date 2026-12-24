"""Qwen3-VL Text Encoder Adapter & `MC-ARA` (4B/8B -> 5120) Conditioning Bridge.

Enforces:
- `num_hidden_layers >= 51` contract for native 32B conditioning (`hidden_states[50]` pre-norm,
  matching `diffusers/modular_pipelines/minimax_h3/encoders.py:63-70`).
- Real `Qwen3VLForConditionalGeneration` instantiation + `hidden_states[50]` extraction from
  Diffusers `text_encoder` OR `Comfy-Org` `nvfp4_awq` / `int8_convrot` `.safetensors`
  (via `QuantizedLinear.from_comfy_quant` so 15.7 GB `nvfp4_awq` fits on 1x RTX 4090).
- `MC-ARA`: 2-layer SwiGLU + residual `ConditioningAdapter` projecting dynamically detected
  `hidden_size` (4B=2560, 8B=4096, 32B=5120) -> `5120`, with `3x` acoustic/Ref2VA weighting.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from minimax_h3_foundry.models.checkpoint_io import (
    ComfyQuantTensorMeta,
    dequantize_comfy_tensor,
    parse_comfy_quant_metadata,
    read_safetensors_header,
)
from minimax_h3_foundry.quant.ptq_engine import QuantizedLinear
from minimax_h3_foundry.utils.env_guard import validate_path_under_home

MINIMAX_H3_TEXT_DIM = 5120
MINIMAX_H3_TEXT_ENCODER_LAYER = 50
MIN_QWEN3VL_HIDDEN_LAYERS = 51
MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1


def validate_qwen3vl_layer_contract(num_hidden_layers: int, target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER) -> None:
    """Enforce `num_hidden_layers > target_layer` (`>= 51` for `hidden_states[50]` pre-norm)."""
    if int(num_hidden_layers) <= int(target_layer):
        raise ValueError(
            f"MiniMax-H3 conditions on `hidden_states[{target_layer}]` of Qwen3-VL, which requires "
            f"`num_hidden_layers >= {target_layer + 1}` (layers 0..{target_layer} pre-norm), "
            f"but got num_hidden_layers={num_hidden_layers}."
        )


def detect_qwen3vl_hidden_size(config_or_path: Any) -> int:
    """Dynamically detect Qwen3-VL `hidden_size` from a config object, dict, or directory/file path."""
    if isinstance(config_or_path, (str, Path)):
        p = validate_path_under_home(config_or_path, allow_missing=False)
        cfg_file = p / "config.json" if p.is_dir() else p
        with cfg_file.open("r", encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
        return detect_qwen3vl_hidden_size(cfg_dict)

    if isinstance(config_or_path, dict):
        text_cfg = config_or_path.get("text_config")
        if isinstance(text_cfg, dict) and "hidden_size" in text_cfg:
            return int(text_cfg["hidden_size"])
        if "hidden_size" in config_or_path:
            return int(config_or_path["hidden_size"])
        raise KeyError("Could not find `hidden_size` or `text_config.hidden_size` in Qwen3-VL config.")

    text_cfg = getattr(config_or_path, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    if hasattr(config_or_path, "hidden_size"):
        return int(config_or_path.hidden_size)
    raise TypeError(f"Unsupported config_or_path type for hidden_size detection: {type(config_or_path)}")


def detect_qwen3vl_num_hidden_layers(config_or_path: Any) -> int:
    """Extract `num_hidden_layers` from a Qwen3-VL config object, dict, or path."""
    if isinstance(config_or_path, (str, Path)):
        p = validate_path_under_home(config_or_path, allow_missing=False)
        cfg_file = p / "config.json" if p.is_dir() else p
        with cfg_file.open("r", encoding="utf-8") as fh:
            cfg_dict = json.load(fh)
        return detect_qwen3vl_num_hidden_layers(cfg_dict)

    if isinstance(config_or_path, dict):
        text_cfg = config_or_path.get("text_config")
        if isinstance(text_cfg, dict) and "num_hidden_layers" in text_cfg:
            return int(text_cfg["num_hidden_layers"])
        if "num_hidden_layers" in config_or_path:
            return int(config_or_path["num_hidden_layers"])
        raise KeyError("Could not find `num_hidden_layers` in Qwen3-VL config.")

    text_cfg = getattr(config_or_path, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "num_hidden_layers"):
        return int(text_cfg.num_hidden_layers)
    if hasattr(config_or_path, "num_hidden_layers"):
        return int(config_or_path.num_hidden_layers)
    raise TypeError(f"Unsupported config_or_path type for num_hidden_layers detection: {type(config_or_path)}")


class ConditioningAdapter(nn.Module):
    """MC-ARA 2-layer SwiGLU + Residual ConditioningAdapter (`in_dim -> 5120`)."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int = MINIMAX_H3_TEXT_DIM,
        hidden_dim: int | None = None,
        *,
        norm_eps: float = 1e-5,
        use_out_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim or max(self.in_dim, self.out_dim))

        self.in_norm = nn.RMSNorm(self.in_dim, eps=norm_eps)
        self.proj_res = (
            nn.Identity() if self.in_dim == self.out_dim else nn.Linear(self.in_dim, self.out_dim, bias=False)
        )
        self.w_gate = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.w_up = nn.Linear(self.in_dim, self.hidden_dim, bias=False)
        self.drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.w_down = nn.Linear(self.hidden_dim, self.out_dim, bias=False)
        # Fix 18-3: Qwen3-VL hidden_states[50] is pre-norm (std ~ 2.2-4.8); default Identity preserves target norm
        self.out_norm: nn.Module = nn.RMSNorm(self.out_dim, eps=norm_eps) if use_out_norm else nn.Identity()

        nn.init.normal_(self.w_down.weight, mean=0.0, std=0.01)

    @classmethod
    def from_config(
        cls,
        config_or_path: Any,
        *,
        out_dim: int = MINIMAX_H3_TEXT_DIM,
        hidden_dim: int | None = None,
    ) -> "ConditioningAdapter":
        in_dim = detect_qwen3vl_hidden_size(config_or_path)
        return cls(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        normed = self.in_norm(hidden_states)
        swiglu = self.drop(F.silu(self.w_gate(normed)) * self.w_up(normed))
        residual = self.proj_res(hidden_states)
        return self.out_norm(residual + self.w_down(swiglu))


class MultiLayerGatedAdapter(nn.Module):
    """PROP-18 & PROP-21 (v2): Multi-layer gated student hidden-state fusion + ConditioningAdapter (`d_s -> 5120`).

    When `preserve_input_norm=True` (`PROP-21 MC-ARA v2`), omits `layer_norms[i]` on the linear skip path so
    per-token salience & attention-sink norms are preserved intact for `proj_res(fused_raw)`.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int = MINIMAX_H3_TEXT_DIM,
        hidden_dim: int | None = None,
        layer_indices: tuple[int, ...] = (24, 28, 32, 34),
        *,
        norm_eps: float = 1e-5,
        preserve_input_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.preserve_input_norm = bool(preserve_input_norm)
        init_logits = torch.zeros(len(self.layer_indices), dtype=torch.float32)
        init_logits[-1] = 2.0  # start biased toward deepest layer
        self.layer_logits = nn.Parameter(init_logits)
        self.layer_norms = (
            nn.ModuleList([nn.Identity() for _ in self.layer_indices])
            if self.preserve_input_norm
            else nn.ModuleList([nn.RMSNorm(self.in_dim, eps=norm_eps) for _ in self.layer_indices])
        )
        self.layer_scales = nn.Parameter(torch.ones(len(self.layer_indices), dtype=torch.float32))
        self.adapter = ConditioningAdapter(
            in_dim=self.in_dim,
            out_dim=self.out_dim,
            hidden_dim=hidden_dim,
            norm_eps=norm_eps,
            use_out_norm=False,
            dropout=dropout,
        )

    def fuse_layers(self, layer_states: list[torch.Tensor] | tuple[torch.Tensor, ...]) -> torch.Tensor:
        weights = torch.softmax(self.layer_logits, dim=0)
        fused = None
        for idx, h in enumerate(layer_states):
            h_in = h if self.preserve_input_norm else self.layer_norms[idx](h)
            term = (weights[idx] * self.layer_scales[idx]).to(h.dtype) * h_in
            fused = term if fused is None else (fused + term)
        assert fused is not None
        return fused

    def forward(self, layer_states: list[torch.Tensor] | tuple[torch.Tensor, ...] | torch.Tensor) -> torch.Tensor:
        if isinstance(layer_states, torch.Tensor):
            return self.adapter(layer_states)
        return self.adapter(self.fuse_layers(layer_states))


class _Int8StudentLinear(nn.Module):
    """Compact per-row symmetric INT8 linear layer for `MC-ARA-4B/8B` Stage-1 student trunks (`4.1 GiB` for 4B)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        w_f = linear.weight.detach().float()
        s = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.clamp(torch.round(w_f / s), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", q)
        self.register_buffer("w_scale", s.squeeze(-1).to(torch.float16).contiguous())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().to(torch.bfloat16).contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (self.qweight.to(x.dtype) * self.w_scale.to(x.dtype).unsqueeze(-1))
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


def _apply_mc_ara_checkpoint_to_student(
    model: nn.Module,
    mc_ara_ckpt_path: str | Path,
    *,
    quantize_int8_trunk: bool = False,
) -> MultiLayerGatedAdapter:
    """Merge top-layer LoRA deltas from `mc_ara_ckpt_path` into student Qwen3-VL, optionally INT8-quantize trunk, and return adapter."""
    payload = torch.load(str(mc_ara_ckpt_path), map_location="cpu", weights_only=False)
    meta = payload["meta"]
    lora_sd = payload.get("lora_state_dict", {})

    # 1. Merge LoRA deltas directly into student nn.Linear weights in FP32
    name_to_mod = dict(model.named_modules())
    for mod_name, entry in lora_sd.items():
        mod = name_to_mod.get(mod_name)
        if isinstance(mod, nn.Linear):
            la = entry["lora_a"].float()
            lb = entry["lora_b"].float()
            sc = float(entry["scale"])
            with torch.no_grad():
                mod.weight.data = (mod.weight.data.float() + sc * (lb @ la)).to(mod.weight.dtype)

    # 2. Optional per-row INT8 quantization of language_model transformer blocks (4B -> ~4.1 GiB VRAM!)
    if quantize_int8_trunk:
        lang_layers = getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)
        if lang_layers is not None:
            def _quantize_sub(parent: nn.Module) -> None:
                for cname, child in list(parent.named_children()):
                    if isinstance(child, nn.Linear) and child.in_features >= 256 and child.out_features >= 256:
                        setattr(parent, cname, _Int8StudentLinear(child))
                    else:
                        _quantize_sub(child)

            for blk in lang_layers:
                _quantize_sub(blk)

    adapter = MultiLayerGatedAdapter(
        in_dim=int(meta["in_dim"]),
        out_dim=int(meta.get("out_dim", MINIMAX_H3_TEXT_DIM)),
        hidden_dim=int(meta["hidden_dim"]),
        layer_indices=tuple(int(i) for i in meta["layer_indices"]),
        preserve_input_norm=bool(meta.get("preserve_input_norm", False)),
    )
    adapter.load_state_dict(payload["adapter_state_dict"], strict=True)
    adapter.eval()
    return adapter


def _load_mc_ara_w4_model_and_adapter(
    w4_ckpt_path: str | Path,
    config_path: str | Path,
    *,
    device: str | torch.device = "cuda:0",
    torch_dtype: torch.dtype = torch.bfloat16,
    load_visual: bool = False,
) -> tuple[nn.Module, MultiLayerGatedAdapter]:
    """PROP-21 Part C (Fix 21-3): Fast-load single-file `mc_ara_8b_w4.safetensors` (`~4.1 GiB` VRAM, `< 2 s` cold).

    - Uses `bitsandbytes` `Linear4bit` (`NF4`, `compress_statistics=True`) directly from serialized packed quant_state.
    - Strips `lm_head`, wraps `embed_tokens` in `_CPUOffloadedEmbedding` (`0 GiB` VRAM).
    - Skips `model.visual.*` when `load_visual=False` (T2VA) and lazy-loads it if `keyframes` are passed (`FL2VA/Ref2VA`).
    """
    import bitsandbytes as bnb
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration

    exec_dev = torch.device(device)
    w4_p = Path(w4_ckpt_path)
    cfg = AutoConfig.from_pretrained(str(config_path), local_files_only=True)
    with init_empty_weights(include_buffers=False):
        model = Qwen3VLForConditionalGeneration(cfg)
    model.lm_head = nn.Identity()

    with safe_open(str(w4_p), framework="pt", device="cpu") as f:
        meta_hdr = f.metadata() or {}
        adapter_meta = json.loads(meta_hdr["mc_ara_adapter_meta"])
        all_keys = list(f.keys())

        # Group NF4 quantized linear bases (`<mod>.weight` + `<mod>.weight.<qstate_suffix>`)
        nf4_bases: dict[str, list[str]] = {}
        plain_keys: list[str] = []
        adapter_sd: dict[str, torch.Tensor] = {}
        for k in all_keys:
            if k.startswith("__adapter__."):
                adapter_sd[k[len("__adapter__.") :]] = f.get_tensor(k)
                continue
            if not load_visual and k.startswith("model.visual."):
                continue
            if ".weight.quant_state." in k or k.endswith(
                (".weight.absmax", ".weight.quant_map", ".weight.nested_absmax", ".weight.nested_quant_map")
            ):
                base = k.split(".weight.", 1)[0]
                nf4_bases.setdefault(base, []).append(k)
            else:
                plain_keys.append(k)

        nf4_weight_keys = {f"{b}.weight" for b in nf4_bases}
        non_nf4_sd: dict[str, torch.Tensor] = {}
        for k in plain_keys:
            if k in nf4_weight_keys:
                continue
            if k == "model.language_model.embed_tokens.weight":
                continue
            non_nf4_sd[k] = f.get_tensor(k)

        # Load embed_tokens strictly on CPU (`_CPUOffloadedEmbedding`, 0.00 GiB VRAM!)
        emb_w = f.get_tensor("model.language_model.embed_tokens.weight")
        model.model.language_model.embed_tokens = _CPUOffloadedEmbedding(emb_w.to(torch_dtype))

        # Install NF4 Linear4bit modules directly onto GPU
        name_to_mod = dict(model.named_modules())
        for base, qs_keys in nf4_bases.items():
            parent_name, _, leaf = base.rpartition(".")
            parent = name_to_mod[parent_name]
            orig_lin = getattr(parent, leaf)
            in_f = int(orig_lin.in_features)
            out_f = int(orig_lin.out_features)
            has_bias = f"{base}.bias" in non_nf4_sd
            bias_t = non_nf4_sd.pop(f"{base}.bias") if has_bias else None

            w_data = f.get_tensor(f"{base}.weight")
            stats_dict: dict[str, Any] = {}
            for qk in qs_keys:
                sub_k = qk.split(".weight.", 1)[1]
                stats_dict[sub_k] = f.get_tensor(qk)
            with init_empty_weights():
                lin4 = bnb.nn.Linear4bit(
                    in_f,
                    out_f,
                    bias=has_bias,
                    compute_dtype=torch_dtype,
                    compress_statistics=True,
                    quant_type="nf4",
                )
            lin4.weight = bnb.nn.Params4bit.from_prequantized(
                data=w_data,
                quantized_stats=stats_dict,
                requires_grad=False,
                device=exec_dev,
                module=lin4,
            )
            if bias_t is not None:
                lin4.bias = nn.Parameter(bias_t.to(device=exec_dev, dtype=torch_dtype), requires_grad=False)
            setattr(parent, leaf, lin4)

        # Load remaining non-quantized norms/biases/rotary params
        if non_nf4_sd:
            model.load_state_dict(non_nf4_sd, strict=False, assign=True)
            for mod in model.modules():
                if isinstance(mod, _CPUOffloadedEmbedding):
                    continue
                for pname, p in mod.named_parameters(recurse=False):
                    if not p.is_meta and p.device != exec_dev and not isinstance(p, bnb.nn.Params4bit):
                        p.data = p.data.to(device=exec_dev, dtype=torch_dtype if p.is_floating_point() else p.dtype)
                for bname, b in mod.named_buffers(recurse=False):
                    if not b.is_meta and b.device != exec_dev:
                        b.data = b.data.to(device=exec_dev)

    adapter = MultiLayerGatedAdapter(
        in_dim=int(adapter_meta["in_dim"]),
        out_dim=int(adapter_meta.get("out_dim", MINIMAX_H3_TEXT_DIM)),
        hidden_dim=int(adapter_meta["hidden_dim"]),
        layer_indices=tuple(int(i) for i in adapter_meta["layer_indices"]),
        preserve_input_norm=bool(adapter_meta.get("preserve_input_norm", True)),
    )
    adapter.load_state_dict(adapter_sd, strict=True)
    adapter.to(device=exec_dev, dtype=torch.float32).eval()
    model._mc_ara_w4_path = str(w4_p)  # type: ignore[attr-defined]
    model._mc_ara_w4_config_path = str(config_path)  # type: ignore[attr-defined]
    model._mc_ara_w4_has_visual = bool(load_visual)  # type: ignore[attr-defined]
    model.eval()
    return model, adapter


def _centered_linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x_f = x.to(torch.float32)
    y_f = y.to(torch.float32)
    x_c = x_f - x_f.mean(dim=0, keepdim=True)
    y_c = y_f - y_f.mean(dim=0, keepdim=True)
    hsic_xy = torch.linalg.matrix_norm(x_c.transpose(0, 1) @ y_c) ** 2
    hsic_xx = torch.linalg.matrix_norm(x_c.transpose(0, 1) @ x_c)
    hsic_yy = torch.linalg.matrix_norm(y_c.transpose(0, 1) @ y_c)
    denom = (hsic_xx * hsic_yy).clamp(min=1e-12)
    return hsic_xy / denom


def mc_ara_distillation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    token_tags: torch.Tensor | None = None,
    acoustic_ref_mask: torch.Tensor | None = None,
    *,
    acoustic_weight: float = 3.0,
    cosine_weight: float = 1.0,
    l2_weight: float = 1.0,
    cka_weight: float = 0.2,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute `MC-ARA` alignment loss with `3x` weighting on acoustic & Ref2VA/vision tokens."""
    pred_f = pred.to(torch.float32)
    target_f = target.to(torch.float32)

    weights = torch.ones(pred_f.shape[:-1], dtype=torch.float32, device=pred_f.device)
    if token_tags is not None:
        tags = token_tags.to(device=pred_f.device)
        if tags.ndim == 1:
            tags = tags.unsqueeze(0).expand_as(weights)
        weights = torch.where(tags != 1, float(acoustic_weight), weights)
    if acoustic_ref_mask is not None:
        mask = acoustic_ref_mask.to(device=pred_f.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0).expand_as(weights)
        weights = torch.where(mask, float(acoustic_weight), weights)

    norm_weights = weights / weights.mean().clamp(min=1e-8)

    cos_sim = F.cosine_similarity(pred_f, target_f, dim=-1)
    cos_loss = ((1.0 - cos_sim) * norm_weights).mean()

    l2_per_tok = (pred_f - target_f).pow(2).mean(dim=-1)
    l2_loss = (l2_per_tok * norm_weights).mean()

    cka_sim = _centered_linear_cka(pred_f.reshape(-1, pred_f.shape[-1]), target_f.reshape(-1, target_f.shape[-1]))
    cka_loss = 1.0 - cka_sim

    total = cosine_weight * cos_loss + l2_weight * l2_loss + cka_weight * cka_loss
    metrics = {
        "loss": float(total.detach().item()),
        "cosine_loss": float(cos_loss.detach().item()),
        "l2_loss": float(l2_loss.detach().item()),
        "cka_loss": float(cka_loss.detach().item()),
        "mean_cosine_sim": float(cos_sim.detach().mean().item()),
        "mean_token_weight": float(weights.mean().item()),
        "max_token_weight": float(weights.max().item()),
    }
    return total, metrics


@dataclass
class TextEncoderArtifact:
    """Loaded text encoder weights/config or lightweight MC-ARA adapter bundle."""

    variant: str
    hidden_size: int
    num_hidden_layers: int
    target_layer: int
    quant_format: str
    state_dict: dict[str, torch.Tensor] | None = None
    comfy_quant_meta: dict[str, ComfyQuantTensorMeta] | None = None
    adapter: ConditioningAdapter | None = None
    model: nn.Module | None = None


def _remap_qwen3vl_key(raw_key: str, model_keys: set[str]) -> str:
    """Map Comfy-Org / HF Qwen3-VL tensor key names to `Qwen3VLForConditionalGeneration` keys."""
    k = raw_key
    for prefix in ("text_encoder.", "conditioner."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    candidates = (
        k,
        f"model.{k}",
        f"model.language_model.{k}",
        k.replace("language_model.model.", "model.language_model."),
        k.replace("model.", "model.language_model."),
        k.replace("model.layers.", "model.language_model.layers."),
        k.replace("layers.", "model.language_model.layers."),
        k.replace("visual.", "model.visual."),
    )
    for cand in candidates:
        if cand in model_keys:
            return cand
    return k


class _CPUOffloadedEmbedding(nn.Module):
    """Keep large vocabulary embedding tables on CPU across `.to(cuda)` calls (`~1.45 GiB` VRAM saved)."""

    def __init__(self, weight: torch.Tensor, output_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.detach().to(device="cpu", dtype=output_dtype), requires_grad=False)
        self.output_dtype = output_dtype

    def _apply(self, fn: Any, recurse: bool = True) -> "_CPUOffloadedEmbedding":
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = F.embedding(input_ids.detach().to("cpu"), self.weight)
        return out.to(device=input_ids.device, dtype=self.output_dtype)


class Qwen3VLAdapterLoader:
    """Loader for Qwen3-VL-32B (>=51L), Comfy-Org `nvfp4_awq`/`int8_convrot`, and `MC-ARA` 4B/8B."""

    def __init__(
        self,
        adapter: ConditioningAdapter | None = None,
        quant_format: str = "bf16",
        *,
        enforce_home_paths: bool = True,
    ) -> None:
        self.adapter = adapter
        self.quant_format = quant_format
        self.enforce_home_paths = enforce_home_paths

    def _check_path(self, path: str | Path) -> Path:
        p = Path(path)
        return validate_path_under_home(p, allow_missing=False) if self.enforce_home_paths else p

    def load_comfy_text_encoder_weights(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        *,
        dequantize: bool = False,
        target_dtype: torch.dtype = torch.bfloat16,
        device: str = "cpu",
    ) -> TextEncoderArtifact:
        """Load Comfy-Org `qwen3vl_32b_minimax_h3_{nvfp4_awq,int8_convrot}.safetensors`."""
        ckpt = self._check_path(checkpoint_path)
        hdr = read_safetensors_header(ckpt)

        raw_sd: dict[str, torch.Tensor] = {}
        with safe_open(str(ckpt), framework="pt", device=device) as f:
            for key in f.keys():
                raw_sd[key] = f.get_tensor(key)

        cq_meta = parse_comfy_quant_metadata(header_meta=hdr, state_dict=raw_sd)
        clean_sd: dict[str, torch.Tensor] = {}
        detected_fmt = self.quant_format

        for k, v in raw_sd.items():
            if k.endswith((
                ".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale",
                ".pre_quant_scale", ".weight_s_channel", ".weight_s_rel",
            )):
                continue
            if k in cq_meta:
                detected_fmt = cq_meta[k].format
                clean_sd[k] = (
                    dequantize_comfy_tensor(v, cq_meta[k], target_dtype=target_dtype) if dequantize else v
                )
            else:
                clean_sd[k] = v

        hidden_size = MINIMAX_H3_TEXT_DIM
        num_layers = MIN_QWEN3VL_HIDDEN_LAYERS
        if config_path is not None:
            cfg_p = self._check_path(config_path)
            hidden_size = detect_qwen3vl_hidden_size(cfg_p)
            num_layers = detect_qwen3vl_num_hidden_layers(cfg_p)
            validate_qwen3vl_layer_contract(num_layers, MINIMAX_H3_TEXT_ENCODER_LAYER)

        return TextEncoderArtifact(
            variant="qwen3vl_32b",
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            target_layer=MINIMAX_H3_TEXT_ENCODER_LAYER,
            quant_format=detected_fmt,
            state_dict=clean_sd,
            comfy_quant_meta=cq_meta,
            adapter=self.adapter,
        )

    def instantiate_comfy_qwen3vl_model(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path,
        *,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        keep_embed_on_cpu: bool = False,
        low_vram_mode: bool = False,
    ) -> nn.Module:
        """Instantiate `Qwen3VLForConditionalGeneration` via PROP-26C streaming `safe_open` (zero `raw_sd` spike)."""
        import gc
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        cfg_p = self._check_path(config_path)
        cfg_file = cfg_p / "config.json" if cfg_p.is_dir() else cfg_p
        qwen_cfg = Qwen3VLConfig.from_json_file(str(cfg_file))
        num_layers = detect_qwen3vl_num_hidden_layers(qwen_cfg)
        hidden_size = detect_qwen3vl_hidden_size(qwen_cfg)
        if hidden_size == MINIMAX_H3_TEXT_DIM:
            validate_qwen3vl_layer_contract(num_layers, MINIMAX_H3_TEXT_ENCODER_LAYER)

        ckpt = self._check_path(checkpoint_path)
        hdr = read_safetensors_header(ckpt)
        meta_suffixes = (
            ".comfy_quant",
            ".weight_scale",
            ".weight_scale_2",
            ".input_scale",
            ".pre_quant_scale",
            ".weight_s_channel",
            ".weight_s_rel",
        )

        # PROP-26C: Inspect keys & load ONLY small quant metadata tensors first (0 GiB weight RAM spike!)
        with safe_open(str(ckpt), framework="pt", device="cpu") as sf:
            all_keys = list(sf.keys())
            meta_sd: dict[str, torch.Tensor] = {}
            for k in all_keys:
                if k.endswith(meta_suffixes):
                    meta_sd[k] = sf.get_tensor(k)
            cq_meta = parse_comfy_quant_metadata(header_meta=hdr, state_dict=meta_sd, state_dict_keys=all_keys)
            del meta_sd

            weight_keys = [k for k in all_keys if not k.endswith(meta_suffixes)]
            layer_indices = [
                int(m.group(1))
                for k in weight_keys
                if (m := re.search(r"(?:^|\.)layers\.(\d+)\.", k)) is not None
            ]
            max_layer_idx = max(layer_indices) if layer_indices else (num_layers - 1)
            pruned_layers = max_layer_idx + 1
            is_comfy_pruned = False
            if pruned_layers < num_layers and pruned_layers >= MINIMAX_H3_TEXT_ENCODER_LAYER:
                if hasattr(qwen_cfg, "text_config") and hasattr(qwen_cfg.text_config, "num_hidden_layers"):
                    qwen_cfg.text_config.num_hidden_layers = pruned_layers
                elif hasattr(qwen_cfg, "num_hidden_layers"):
                    qwen_cfg.num_hidden_layers = pruned_layers
                is_comfy_pruned = True

            has_lm_head = any(k == "lm_head.weight" or k.endswith(".lm_head.weight") for k in weight_keys)
            has_final_norm = any(
                k in ("norm.weight", "model.norm.weight", "language_model.norm.weight", "model.language_model.norm.weight")
                or k.endswith("language_model.norm.weight")
                for k in weight_keys
            )
            if not has_lm_head and hasattr(qwen_cfg, "tie_word_embeddings"):
                qwen_cfg.tie_word_embeddings = False

            with torch.device("meta"):
                model = Qwen3VLForConditionalGeneration(qwen_cfg)
                if not has_lm_head and hasattr(model, "lm_head"):
                    model.lm_head = nn.Identity()
                if not has_final_norm:
                    lang_mod = getattr(getattr(model, "model", None), "language_model", None)
                    if lang_mod is not None and hasattr(lang_mod, "norm"):
                        lang_mod.norm = nn.Identity()

            if is_comfy_pruned:
                setattr(model, "_comfy_pruned_layers", True)

            model_keys = set(model.state_dict().keys())
            remapped_key_to_raw = {_remap_qwen3vl_key(k, model_keys): k for k in weight_keys}
            remapped_meta = {_remap_qwen3vl_key(k, model_keys): v for k, v in cq_meta.items()}
            offload_embed = bool(keep_embed_on_cpu or low_vram_mode)
            exec_dev = torch.device(device)
            lang_layers = getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None)
            use_stream_gpu = bool(
                low_vram_mode and exec_dev.type == "cuda" and lang_layers is not None and len(lang_layers) > 24
            )
            resident_count = 24

            def _target_dev_for_prefix(full_name: str) -> torch.device:
                if exec_dev.type != "cuda":
                    return exec_dev
                if not use_stream_gpu:
                    return exec_dev
                m = re.search(r"language_model\.layers\.(\d+)(?:\.|$)", full_name)
                if m is not None and int(m.group(1)) >= resident_count:
                    return torch.device("cpu")
                return exec_dev

            def _install_quant(parent: nn.Module, prefix: str) -> None:
                for child_name, child in list(parent.named_children()):
                    full_name = f"{prefix}.{child_name}" if prefix else child_name
                    w_key = f"{full_name}.weight"
                    b_key = f"{full_name}.bias"
                    if isinstance(child, nn.Embedding) and w_key in remapped_meta:
                        raw_w = sf.get_tensor(remapped_key_to_raw[w_key])
                        emb_w = dequantize_comfy_tensor(
                            raw_w,
                            remapped_meta.pop(w_key),
                            target_dtype=torch_dtype,
                        )
                        del raw_w
                        if offload_embed:
                            setattr(parent, child_name, _CPUOffloadedEmbedding(emb_w, output_dtype=torch_dtype))
                        else:
                            child.weight = nn.Parameter(emb_w.to(_target_dev_for_prefix(full_name)), requires_grad=False)
                    elif isinstance(child, nn.Embedding) and w_key in remapped_key_to_raw and offload_embed:
                        emb_w = sf.get_tensor(remapped_key_to_raw[w_key]).to(dtype=torch_dtype, device="cpu")
                        setattr(parent, child_name, _CPUOffloadedEmbedding(emb_w, output_dtype=torch_dtype))
                    elif isinstance(child, nn.Linear) and w_key in remapped_meta:
                        raw_w = sf.get_tensor(remapped_key_to_raw[w_key])
                        raw_b = sf.get_tensor(remapped_key_to_raw[b_key]) if b_key in remapped_key_to_raw else None
                        q_lin = QuantizedLinear.from_comfy_quant(
                            raw_w,
                            remapped_meta.pop(w_key),
                            bias=raw_b,
                            name=full_name,
                            protect_audio_tokens=False,
                        )
                        del raw_w, raw_b
                        t_dev = _target_dev_for_prefix(full_name)
                        if t_dev.type == "cuda":
                            q_lin.to(device=t_dev)
                        setattr(parent, child_name, q_lin)
                    else:
                        _install_quant(child, full_name)

            _install_quant(model, "")

            for name, param in list(model.named_parameters()):
                if param.device.type != "meta":
                    continue
                t_dev = _target_dev_for_prefix(name)
                tensor = (
                    sf.get_tensor(remapped_key_to_raw[name]).to(dtype=torch_dtype, device=t_dev)
                    if name in remapped_key_to_raw
                    else torch.zeros(param.shape, dtype=torch_dtype, device=t_dev)
                )
                parts = name.split(".")
                sub = model
                for part in parts[:-1]:
                    sub = getattr(sub, part)
                setattr(sub, parts[-1], nn.Parameter(tensor, requires_grad=False))

        # Recompute all non-persistent rotary buffers (`inv_freq`, `original_inv_freq`) left on "meta"
        for mod in model.modules():
            for buf_name, buf in list(mod.named_buffers(recurse=False)):
                if buf.device.type != "meta":
                    continue
                if hasattr(mod, "rope_init_fn"):
                    inv_freq, attn_scale = mod.rope_init_fn(getattr(mod, "config", qwen_cfg.text_config), device="cpu")
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                    if hasattr(mod, "original_inv_freq"):
                        mod.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
                    if hasattr(mod, "attention_scaling"):
                        mod.attention_scaling = attn_scale
                elif buf_name == "inv_freq":
                    # Qwen3VLVisionRotaryEmbedding: dim // 2 entries -> inv_freq = 1 / theta**(arange(0, dim, 2) / dim)
                    n_freqs = int(buf.shape[0])
                    dim = n_freqs * 2
                    theta = float(getattr(mod, "theta", 10000.0))
                    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / float(dim)))
                    mod.register_buffer("inv_freq", inv_freq, persistent=False)
                else:
                    mod.register_buffer(buf_name, torch.zeros(buf.shape, dtype=buf.dtype, device="cpu"), persistent=False)

        if has_lm_head and not isinstance(getattr(model, "lm_head", None), nn.Identity) and hasattr(model, "tie_weights"):
            try:
                model.tie_weights()
            except Exception:
                pass

        if use_stream_gpu and lang_layers is not None:
            for name, child in model.named_children():
                if name != "model":
                    child.to(device=exec_dev)
            inner = model.model
            for name, child in inner.named_children():
                if name != "language_model":
                    child.to(device=exec_dev)
            lang_mod = inner.language_model
            for name, child in lang_mod.named_children():
                if name != "layers":
                    child.to(device=exec_dev)
            for idx, layer in enumerate(lang_layers):
                if idx < resident_count:
                    layer.to(device=exec_dev)
                else:
                    layer.to(device="cpu")

                    def _pre_hook(mod: nn.Module, _inputs: Any, _dev: torch.device = exec_dev) -> None:
                        mod.to(device=_dev, non_blocking=True)

                    def _post_hook(mod: nn.Module, _inputs: Any, _output: Any) -> None:
                        mod.to(device="cpu", non_blocking=True)

                    layer.register_forward_pre_hook(_pre_hook)
                    layer.register_forward_hook(_post_hook)
            setattr(model, "_low_vram_streamed_layers", len(lang_layers) - resident_count)
        else:
            model.to(device=exec_dev)
        gc.collect()
        try:
            import ctypes

            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        model.eval()
        return model

    def _load_model_tokenizer_processor(
        self,
        *,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        keep_embed_on_cpu: bool = False,
        low_vram_mode: bool = False,
        mc_ara_checkpoint: str | Path | None = None,
        mc_ara_int8_trunk: bool = False,
        load_visual: bool = False,
    ) -> tuple[nn.Module, Any, Any]:
        from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

        tok_p = self._check_path(tokenizer_dir) if tokenizer_dir is not None else None
        proc_p = self._check_path(processor_dir) if processor_dir is not None else None
        if tok_p is None and config_path is not None:
            tok_p = self._check_path(config_path)
        if proc_p is None and tok_p is not None:
            proc_p = tok_p
        if tok_p is None or proc_p is None:
            raise ValueError("tokenizer_dir (or config_path with tokenizer files) is required to encode prompts.")

        tokenizer = Qwen2TokenizerFast.from_pretrained(str(tok_p), local_files_only=True)
        processor = Qwen3VLProcessor.from_pretrained(str(proc_p), local_files_only=True)

        ckpt_p = self._check_path(checkpoint_path) if checkpoint_path is not None else None
        if ckpt_p is not None and ckpt_p.is_file() and ckpt_p.suffix == ".safetensors":
            if config_path is None:
                raise ValueError("config_path is required when loading a single-file text encoder.")
            is_mc_ara_w4 = False
            try:
                from safetensors import safe_open

                with safe_open(str(ckpt_p), framework="pt", device="cpu") as _sf:
                    is_mc_ara_w4 = (_sf.metadata() or {}).get("format") == "mc_ara_w4_nf4"
            except Exception:
                is_mc_ara_w4 = False
            if is_mc_ara_w4:
                model, self.adapter = _load_mc_ara_w4_model_and_adapter(
                    ckpt_p,
                    config_path,
                    device=device,
                    torch_dtype=torch_dtype,
                    load_visual=bool(load_visual),
                )
            else:
                model = self.instantiate_comfy_qwen3vl_model(
                    ckpt_p,
                    config_path,
                    device=device,
                    torch_dtype=torch_dtype,
                    keep_embed_on_cpu=keep_embed_on_cpu,
                    low_vram_mode=low_vram_mode,
                )
        elif ckpt_p is not None and ckpt_p.is_dir():
            model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(ckpt_p), torch_dtype=torch_dtype, local_files_only=True, use_kernels=False
            )
            if mc_ara_checkpoint is not None:
                mc_p = self._check_path(mc_ara_checkpoint)
                self.adapter = _apply_mc_ara_checkpoint_to_student(
                    model, mc_p, quantize_int8_trunk=bool(mc_ara_int8_trunk)
                )
            model = model.to(device)
            model.eval()
        else:
            raise FileNotFoundError(f"Invalid text_encoder checkpoint_path: {checkpoint_path}")

        return model, tokenizer, processor

    def _encode_with_loaded(
        self,
        model: nn.Module,
        tokenizer: Any,
        processor: Any,
        prompt: str,
        *,
        keyframes: list[Any] | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_size = detect_qwen3vl_hidden_size(model.config)
        num_layers = detect_qwen3vl_num_hidden_layers(model.config)
        if hidden_size == MINIMAX_H3_TEXT_DIM:
            lang_norm = getattr(getattr(getattr(model, "model", None), "language_model", None), "norm", None)
            if getattr(model, "_comfy_pruned_layers", False) or isinstance(lang_norm, nn.Identity):
                if num_layers < target_layer:
                    raise ValueError(
                        f"Comfy-pruned Qwen3-VL requires >= {target_layer} layers to extract pre-norm "
                        f"hidden_states[{target_layer}], got {num_layers}."
                    )
            else:
                validate_qwen3vl_layer_contract(num_layers, target_layer)
            extract_layer = target_layer
        else:
            extract_layer = max(1, num_layers - 2)

        vision_inputs: dict[str, Any] = {}
        token_ids: list[int] = []
        token_tags: list[int] = []
        if keyframes:
            # Fix 21-3: Lazy-load model.visual.* for MC-ARA-W4 when FL2VA/Ref2VA keyframes are provided!
            if getattr(model, "_mc_ara_w4_path", None) and not getattr(model, "_mc_ara_w4_has_visual", True):
                import gc

                w4_p = model._mc_ara_w4_path
                w4_cfg = model._mc_ara_w4_config_path
                del model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                model, self.adapter = _load_mc_ara_w4_model_and_adapter(
                    w4_p,
                    w4_cfg,
                    device=device,
                    torch_dtype=torch_dtype,
                    load_visual=True,
                )
            vision = processor.image_processor(images=keyframes, return_tensors="pt")
            image_grid_thw = vision["image_grid_thw"]
            vision_inputs = {"pixel_values": vision["pixel_values"], "image_grid_thw": image_grid_thw}
            merge_size = processor.image_processor.merge_size**2
            for idx in range(len(keyframes)):
                num_img_toks = int(image_grid_thw[idx].prod()) // merge_size
                label_ids = tokenizer(f"<Picture {idx + 1}>: ", add_special_tokens=False)["input_ids"]
                vis_ids = (
                    [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                    + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * num_img_toks
                    + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
                )
                token_ids += label_ids + vis_ids
                token_tags += [MINIMAX_H3_TEXT_TAG] * len(label_ids) + [MINIMAX_H3_VIDEO_TAG] * len(vis_ids)

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        token_ids += prompt_ids
        token_tags += [MINIMAX_H3_TEXT_TAG] * len(prompt_ids)

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        mm_token_type_ids = torch.tensor(
            processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device
        )
        vis_kwargs = {
            k: (v.to(device=device, dtype=torch_dtype) if k.startswith("pixel_") else v.to(device=device))
            for k, v in vision_inputs.items()
        }

        with torch.no_grad():
            outputs = model.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=mm_token_type_ids,
                use_cache=False,
                output_hidden_states=True,
                **vis_kwargs,
            )
            if isinstance(self.adapter, MultiLayerGatedAdapter):
                self.adapter.to(device=device, dtype=torch.float32)
                states = [outputs.hidden_states[li].to(dtype=torch.float32) for li in self.adapter.layer_indices]
                prompt_embeds = self.adapter(states).to(dtype=torch_dtype)
            else:
                prompt_embeds = outputs.hidden_states[extract_layer].to(dtype=torch_dtype)

        if prompt_embeds.shape[-1] != MINIMAX_H3_TEXT_DIM:
            if self.adapter is None:
                self.build_mc_ara_adapter(model.config)
            assert self.adapter is not None
            self.adapter.to(device=device, dtype=torch_dtype)
            with torch.no_grad():
                prompt_embeds = self.adapter(prompt_embeds)

        tags_tensor = torch.tensor(token_tags, dtype=torch.long, device="cpu")
        return prompt_embeds.cpu(), tags_tensor

    def build_encode_fn(
        self,
        *,
        checkpoint_path: str | Path,
        config_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        lazy_load: bool = True,
        keep_embed_on_cpu: bool = False,
        low_vram_mode: bool = False,
    ) -> Any:
        """Build a Stage-1 `text_encoder_fn` compatible with `LifecyclePipeline` & `SingleGPURunner`."""
        from minimax_h3_foundry.models.lifecycle_pipeline import ConditioningBundle

        eff_cfg = config_path if config_path is not None else config_dir
        state: dict[str, Any] = {}

        def _ensure_loaded() -> None:
            if "model" not in state:
                m, tok, proc = self._load_model_tokenizer_processor(
                    checkpoint_path=checkpoint_path,
                    config_path=eff_cfg,
                    tokenizer_dir=tokenizer_dir,
                    processor_dir=processor_dir,
                    device=device,
                    torch_dtype=torch_dtype,
                    keep_embed_on_cpu=keep_embed_on_cpu,
                    low_vram_mode=low_vram_mode,
                )
                state["model"] = m
                state["tokenizer"] = tok
                state["processor"] = proc

        if not lazy_load:
            _ensure_loaded()

        def _encode_fn(
            *,
            prompt: str,
            images: list[Any] | None = None,
            ref_videos: list[Any] | None = None,
            ref_audios: list[Any] | None = None,
            backend_cfg: dict[str, Any] | None = None,
        ) -> ConditioningBundle:
            _ensure_loaded()
            prompt_embeds, text_tags = self._encode_with_loaded(
                state["model"],
                state["tokenizer"],
                state["processor"],
                prompt,
                keyframes=images,
                device=device,
                torch_dtype=torch_dtype,
                target_layer=target_layer,
            )
            return ConditioningBundle(
                prompt_embeds=prompt_embeds,
                text_token_tags=text_tags,
                keyframe_anchors=("first",) * len(images) if images else (),
                metadata={"synthetic_fallback": False, "prompt_tokens": int(text_tags.numel())},
            )

        return _encode_fn

    def load_model_and_encode(
        self,
        prompt: str,
        *,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        keyframes: list[Any] | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        keep_embed_on_cpu: bool = False,
        low_vram_mode: bool = False,
        mc_ara_checkpoint: str | Path | None = None,
        mc_ara_int8_trunk: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load Qwen3-VL (Diffusers dir OR Comfy-Org quantized file) and extract `hidden_states[50]`."""
        model, tokenizer, processor = self._load_model_tokenizer_processor(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            tokenizer_dir=tokenizer_dir,
            processor_dir=processor_dir,
            device=device,
            torch_dtype=torch_dtype,
            keep_embed_on_cpu=keep_embed_on_cpu,
            low_vram_mode=low_vram_mode,
            mc_ara_checkpoint=mc_ara_checkpoint,
            mc_ara_int8_trunk=mc_ara_int8_trunk,
            load_visual=bool(keyframes),
        )
        return self._encode_with_loaded(
            model,
            tokenizer,
            processor,
            prompt,
            keyframes=keyframes,
            device=device,
            torch_dtype=torch_dtype,
            target_layer=target_layer,
        )

    def load_model_and_encode_batch(
        self,
        prompts: list[str],
        *,
        checkpoint_path: str | Path | None = None,
        config_path: str | Path | None = None,
        tokenizer_dir: str | Path | None = None,
        processor_dir: str | Path | None = None,
        keyframes_list: list[list[Any] | None] | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        target_layer: int = MINIMAX_H3_TEXT_ENCODER_LAYER,
        keep_embed_on_cpu: bool = False,
        low_vram_mode: bool = False,
        mc_ara_checkpoint: str | Path | None = None,
        mc_ara_int8_trunk: bool = False,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """PROP-19: Load Qwen3-VL ONCE and encode an entire shard of prompts back-to-back."""
        model, tokenizer, processor = self._load_model_tokenizer_processor(
            checkpoint_path=checkpoint_path,
            config_path=config_path,
            tokenizer_dir=tokenizer_dir,
            processor_dir=processor_dir,
            device=device,
            torch_dtype=torch_dtype,
            keep_embed_on_cpu=keep_embed_on_cpu,
            low_vram_mode=low_vram_mode,
            mc_ara_checkpoint=mc_ara_checkpoint,
            mc_ara_int8_trunk=mc_ara_int8_trunk,
            load_visual=bool(keyframes_list and any(bool(k) for k in keyframes_list)),
        )
        results: list[tuple[torch.Tensor, torch.Tensor]] = []
        try:
            for idx, prompt in enumerate(prompts):
                kfs = keyframes_list[idx] if (keyframes_list and idx < len(keyframes_list)) else None
                results.append(
                    self._encode_with_loaded(
                        model,
                        tokenizer,
                        processor,
                        prompt,
                        keyframes=kfs,
                        device=device,
                        torch_dtype=torch_dtype,
                        target_layer=target_layer,
                    )
                )
        finally:
            try:
                model.to("cpu")
            except Exception:
                pass
            del model, tokenizer, processor
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return results

    def build_mc_ara_adapter(
        self,
        config_or_path: Any,
        *,
        out_dim: int = MINIMAX_H3_TEXT_DIM,
        hidden_dim: int | None = None,
    ) -> ConditioningAdapter:
        """Instantiate an `MC-ARA` `ConditioningAdapter` matching the config's `hidden_size`."""
        self.adapter = ConditioningAdapter.from_config(
            config_or_path,
            out_dim=out_dim,
            hidden_dim=hidden_dim,
        )
        return self.adapter

    def encode_with_adapter(self, student_hidden_states: torch.Tensor) -> torch.Tensor:
        """Project student hidden states to 5120-dim MiniMax-H3 conditioning space."""
        if self.adapter is None:
            if student_hidden_states.shape[-1] == MINIMAX_H3_TEXT_DIM:
                return student_hidden_states
            raise RuntimeError(
                f"Expected 5120-dim embeddings or an initialized ConditioningAdapter, "
                f"got dim={student_hidden_states.shape[-1]}."
            )
        return self.adapter(student_hidden_states)
