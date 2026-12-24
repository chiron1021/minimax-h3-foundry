"""4-Step / 8-Step Turbo LoRA Loader & Dual-Flow Aligned Schedulers (`shift=12.0 / 3.0`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open

from minimax_h3_foundry.models.checkpoint_io import MINIMAX_H3_KEYS_RENAME_DICT
from minimax_h3_foundry.models.lifecycle_pipeline import compute_shifted_sigmas
from minimax_h3_foundry.utils.env_guard import validate_path_under_home


@dataclass
class TurboLoraConfig:
    """Configuration for 4-step / 8-step MiniMax-H3 Turbo LoRA inference."""

    steps: int = 8
    lora_path: str | Path | None = None
    alpha: float = 1.0
    video_shift: float = 12.0
    audio_shift: float = 3.0
    stochastic_sampling: bool = False
    variant: str = "fl2va"

    def __post_init__(self) -> None:
        if self.steps not in (4, 8, 12, 20):
            if self.steps < 1:
                raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.video_shift <= 0 or self.audio_shift <= 0:
            raise ValueError("video_shift and audio_shift must be positive.")


def build_aligned_turbo_schedules(
    num_inference_steps: int,
    *,
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> dict[str, torch.Tensor]:
    """Return aligned `(video_sigmas, video_timesteps, audio_sigmas, audio_timesteps)` for Turbo NFE."""
    vid_sigmas, vid_t = compute_shifted_sigmas(num_inference_steps, video_shift)
    aud_sigmas, aud_t = compute_shifted_sigmas(num_inference_steps, audio_shift)
    return {
        "video_sigmas": vid_sigmas,
        "video_timesteps": vid_t,
        "audio_sigmas": aud_sigmas,
        "audio_timesteps": aud_t,
    }


def remap_lora_key(raw_key: str) -> str:
    """Normalize ComfyUI / Diffusers MiniMax-H3 LoRA key names."""
    k = raw_key
    for prefix in ("diffusion_model.", "model.diffusion_model.", "transformer."):
        if k.startswith(prefix):
            k = k[len(prefix) :]
    if k.startswith("blocks."):
        k = k.replace("blocks.", "transformer_blocks.", 1)
    for old_sub, new_sub in MINIMAX_H3_KEYS_RENAME_DICT.items():
        k = k.replace(old_sub, new_sub)
    k = k.replace(".lora_down.weight", ".lora_A.weight").replace(".lora_up.weight", ".lora_B.weight")
    return k


class TurboLoraLoader:
    """Loads, remaps, and merges/unmerges 4-step / 8-step Turbo LoRA adapters."""

    def __init__(self, *, enforce_home_paths: bool = True) -> None:
        self.enforce_home_paths = enforce_home_paths
        self._applied_deltas: dict[str, torch.Tensor] = {}
        self._quantized_lora_modules: list[Any] = []

    def load_lora_state_dict(self, lora_path: str | Path, *, device: str = "cpu") -> dict[str, torch.Tensor]:
        p = Path(lora_path)
        if self.enforce_home_paths:
            p = validate_path_under_home(p, allow_missing=False)
        sd: dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device=device) as f:
            for key in f.keys():
                sd[key] = f.get_tensor(key)
        return sd

    @staticmethod
    def _extract_lora_pairs(lora_sd: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
        pairs: dict[str, dict[str, Any]] = {}
        for raw_k, v in lora_sd.items():
            is_comfy_fc1 = ".mlp.fc1." in raw_k
            k = remap_lora_key(raw_k)
            if k.endswith(".lora_A.weight"):
                base = k[: -len(".lora_A.weight")]
                entry = pairs.setdefault(base, {})
                entry["A"] = v
                entry["is_comfy_fc1"] = entry.get("is_comfy_fc1", False) or is_comfy_fc1
            elif k.endswith(".lora_B.weight"):
                base = k[: -len(".lora_B.weight")]
                entry = pairs.setdefault(base, {})
                entry["B"] = v
                entry["is_comfy_fc1"] = entry.get("is_comfy_fc1", False) or is_comfy_fc1
            elif k.endswith(".alpha"):
                base = k[: -len(".alpha")]
                pairs.setdefault(base, {})["alpha"] = v
        return pairs

    @staticmethod
    def _apply_one_target(
        base: str,
        mod: nn.Module,
        a: torch.Tensor,
        b: torch.Tensor,
        eff_scale: float,
        applied_deltas: dict[str, torch.Tensor],
        quant_mods: list[Any],
        *,
        fuse_into_quantized: bool = False,
        fuse_compute_device: torch.device | str | None = None,
    ) -> bool:
        from minimax_h3_foundry.quant.ptq_engine import QuantizedLinear

        if isinstance(mod, QuantizedLinear):
            if a.shape[1] == mod.in_features and b.shape[0] == mod.out_features:
                if fuse_into_quantized and hasattr(mod, "fuse_lora_adapter"):
                    if mod.fuse_lora_adapter(a, b, eff_scale, compute_device=fuse_compute_device):
                        return True
                mod.add_lora_adapter(a, b, eff_scale)
                quant_mods.append(mod)
                return True
            return False
        if hasattr(mod, "weight") and mod.weight is not None:
            dev = mod.weight.device
            delta = (b.to(device=dev, dtype=torch.float32) @ a.to(device=dev, dtype=torch.float32)) * eff_scale
            if delta.shape == mod.weight.shape:
                mod.weight.data.add_(delta.to(mod.weight.dtype))
                applied_deltas[base] = delta.cpu()
                return True
        return False

    @torch.no_grad()
    def merge_lora_weights(
        self,
        model: nn.Module,
        lora_sd: dict[str, torch.Tensor],
        *,
        scale: float = 1.0,
        qkv_layout: str = "stacked",
        num_heads: int = 56,
        head_dim: int = 128,
        fuse_into_quantized: bool = False,
        fuse_compute_device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Merge remapped `(lora_A, lora_B)` deltas into Diffusers/QuantizedLinear weights.

        When `fuse_into_quantized=True`, fuses LoRA deltas directly into `QuantizedLinear` ConvRot
        weights (re-quantizing in-place for zero runtime LoRA latency and zero extra adapter memory).
        """
        from minimax_h3_foundry.models.checkpoint_io import split_qkv_weight

        pairs = self._extract_lora_pairs(lora_sd)
        named_modules = dict(model.named_modules())

        merged_layers = 0
        for base, parts in pairs.items():
            if "A" not in parts or "B" not in parts:
                continue
            a = parts["A"]
            b = parts["B"]
            rank = max(1, int(a.shape[0]))
            alpha_val = float(parts["alpha"].item()) if "alpha" in parts else float(rank)
            eff_scale = float(scale) * (alpha_val / float(rank))

            if base.endswith(".attn.qkv_proj") and base not in named_modules:
                attn_prefix = base[: -len(".qkv_proj")]
                fused_qkv_key = f"{attn_prefix}.to_qkv"
                fused_mod = named_modules.get(fused_qkv_key)

                # Detect exact block-diagonal QKV LoRA (`B` has 3 diagonal blocks [d, r]; off-diagonals == 0)
                is_block_diag = False
                b_q_diag = b_k_diag = b_v_diag = None
                a_q = a_k = a_v = None
                if qkv_layout == "stacked" and (b.shape[0] % 3 == 0) and (rank % 3 == 0) and (b.shape[1] == rank):
                    d_part = b.shape[0] // 3
                    r_part = rank // 3
                    off_max = max(
                        float(b[0:d_part, r_part:].abs().max().item()),
                        float(b[d_part : 2 * d_part, :r_part].abs().max().item()),
                        float(b[d_part : 2 * d_part, 2 * r_part :].abs().max().item()),
                        float(b[2 * d_part :, : 2 * r_part].abs().max().item()),
                    )
                    if off_max <= 1e-6:
                        is_block_diag = True
                        b_q_diag = b[0:d_part, 0:r_part].contiguous()
                        b_k_diag = b[d_part : 2 * d_part, r_part : 2 * r_part].contiguous()
                        b_v_diag = b[2 * d_part :, 2 * r_part :].contiguous()
                        a_q = a[0:r_part].contiguous()
                        a_k = a[r_part : 2 * r_part].contiguous()
                        a_v = a[2 * r_part :].contiguous()

                if fused_mod is not None:
                    from minimax_h3_foundry.quant.ptq_engine import QuantizedLinear

                    if (
                        is_block_diag
                        and not fuse_into_quantized
                        and isinstance(fused_mod, QuantizedLinear)
                        and hasattr(fused_mod, "add_block_diag_qkv_lora")
                        and a.shape[1] == fused_mod.in_features
                        and b.shape[0] == fused_mod.out_features
                    ):
                        assert b_q_diag is not None and b_k_diag is not None and b_v_diag is not None
                        fused_mod.add_block_diag_qkv_lora(a, b_q_diag, b_k_diag, b_v_diag, eff_scale)
                        self._quantized_lora_modules.append(fused_mod)
                        merged_layers += 1
                    elif self._apply_one_target(
                        fused_qkv_key,
                        fused_mod,
                        a,
                        b,
                        eff_scale,
                        self._applied_deltas,
                        self._quantized_lora_modules,
                        fuse_into_quantized=fuse_into_quantized,
                        fuse_compute_device=fuse_compute_device,
                    ):
                        merged_layers += 1
                    continue

                if is_block_diag:
                    assert a_q is not None and a_k is not None and a_v is not None
                    assert b_q_diag is not None and b_k_diag is not None and b_v_diag is not None
                    # Exact unpack: (alpha/3) / (rank/3) == alpha / rank == eff_scale! Saves 0.94 GiB & 3x B FLOPs.
                    for suffix, a_part, b_part in (
                        ("to_q", a_q, b_q_diag),
                        ("to_k", a_k, b_k_diag),
                        ("to_v", a_v, b_v_diag),
                    ):
                        target_key = f"{attn_prefix}.{suffix}"
                        mod = named_modules.get(target_key)
                        if mod is not None and self._apply_one_target(
                            target_key,
                            mod,
                            a_part,
                            b_part,
                            eff_scale,
                            self._applied_deltas,
                            self._quantized_lora_modules,
                            fuse_into_quantized=fuse_into_quantized,
                            fuse_compute_device=fuse_compute_device,
                        ):
                            merged_layers += 1
                else:
                    b_q, b_k, b_v = split_qkv_weight(
                        b, qkv_layout=qkv_layout, num_heads=num_heads, head_dim=head_dim
                    )
                    for suffix, b_part in (("to_q", b_q), ("to_k", b_k), ("to_v", b_v)):
                        target_key = f"{attn_prefix}.{suffix}"
                        mod = named_modules.get(target_key)
                        if mod is not None and self._apply_one_target(
                            target_key,
                            mod,
                            a,
                            b_part,
                            eff_scale,
                            self._applied_deltas,
                            self._quantized_lora_modules,
                            fuse_into_quantized=fuse_into_quantized,
                            fuse_compute_device=fuse_compute_device,
                        ):
                            merged_layers += 1
                continue

            if parts.get("is_comfy_fc1") and base.endswith(".ff.net.0.proj"):
                b_gate, b_val = torch.chunk(b, 2, dim=0)
                b = torch.cat([b_val, b_gate], dim=0).contiguous()

            mod = named_modules.get(base)
            if mod is not None and self._apply_one_target(
                base,
                mod,
                a,
                b,
                eff_scale,
                self._applied_deltas,
                self._quantized_lora_modules,
                fuse_into_quantized=fuse_into_quantized,
                fuse_compute_device=fuse_compute_device,
            ):
                merged_layers += 1

        if fuse_into_quantized and fuse_compute_device is not None and torch.cuda.is_available():
            dev_obj = torch.device(fuse_compute_device)
            if dev_obj.type == "cuda":
                torch.cuda.empty_cache()

        return {"merged_layers": merged_layers, "scale": float(scale), "fused_quantized": bool(fuse_into_quantized)}

    @torch.no_grad()
    def unmerge_lora_weights(self, model: nn.Module) -> int:
        """Restore base weights by subtracting merged LoRA deltas and clearing quantized adapters."""
        named_modules = dict(model.named_modules())
        restored = 0
        for base, delta in list(self._applied_deltas.items()):
            mod = named_modules.get(base)
            if mod is not None and hasattr(mod, "weight") and mod.weight is not None:
                mod.weight.data.sub_(delta.to(device=mod.weight.device, dtype=mod.weight.dtype))
                restored += 1
        self._applied_deltas.clear()
        for qmod in self._quantized_lora_modules:
            if hasattr(qmod, "clear_lora_adapters"):
                qmod.clear_lora_adapters()
                restored += 1
        self._quantized_lora_modules.clear()
        return restored
