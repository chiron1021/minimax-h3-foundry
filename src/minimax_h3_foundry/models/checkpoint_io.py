"""Unified Checkpoint I/O for MiniMax-H3 Diffusers and Comfy-Org checkpoints.

Supports:
- Diffusers sharded checkpoints (`MiniMax/MiniMax-H3` with `qkv_layout="interleaved"` and FP32 `time_embedder`)
- Comfy-Org single-file checkpoints: BOTH full-width `(T, 96768)` tables AND real Comfy-Org
  low-rank `(1025, r)` basis `adaln_t_table` paired with `adaln_proj.linear [96768, r]` and
  `final_layer.adaln_proj.linear [10752, r]`, `.comfy_quant` (`convrot`, `convrot_groupsize`),
  and `qkv_layout="stacked"`.
- Proper `fc1` `[gate; value] -> [value; gate]` swapping for BOTH weights and `weight_scale`.
- `FL2VA` <-> `Ref2VA` shared-trunk verification and AdaLN hot-swap delta extraction/application.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from minimax_h3_foundry.quant.convrot import apply_convrot
from minimax_h3_foundry.quant.ptq_engine import (
    QuantizedLinear,
    attach_token_tags_hook,
    unswizzle_nvfp4_weight_scale,
)
from minimax_h3_foundry.utils.env_guard import validate_path_under_home

MINIMAX_H3_MODALITY_NUM = 3

MINIMAX_H3_CONFIG: dict[str, Any] = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": (1, 2, 2),
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-5,
    "qk_norm_eps": 1e-5,
    "final_norm_eps": 1e-5,
    "modality_num": MINIMAX_H3_MODALITY_NUM,
}

MINIMAX_H3_KEEP_IN_FP32_PATTERNS: tuple[str, ...] = (
    "proj_in",
    "audio_proj_in",
    "time_embedder",
    "proj_out",
    "audio_proj_out",
    "rope",
)

MINIMAX_H3_KEYS_RENAME_DICT: dict[str, str] = {
    "token_refiner.blocks.": "token_refiner.refiner_blocks.",
    "time_embedder.proj_in.": "time_embedder.linear_1.",
    "time_embedder.proj_out.": "time_embedder.linear_2.",
    "video_patch_proj.": "proj_in.",
    "audio_patch_proj.": "audio_proj_in.",
    "condition_proj.": "context_embedder.",
    "final_layer.norm.": "norm_out.norm.",
    "final_layer.adaln_proj.linear.": "norm_out.linear.",
    "final_layer.video_out.": "proj_out.",
    "final_layer.audio_out.": "audio_proj_out.",
    ".attn.q_norm.": ".attn.norm_q.",
    ".attn.k_norm.": ".attn.norm_k.",
    ".attn.out_proj.": ".attn.to_out.0.",
    ".mlp.fc1.": ".ff.net.0.proj.",
    ".mlp.fc2.": ".ff.net.2.",
}

_NVFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


@dataclass
class ComfyQuantTensorMeta:
    """Parsed `.comfy_quant` metadata and scale references for one quantized weight tensor."""

    format: str = "bf16"
    weight_scale: torch.Tensor | float | None = None
    input_scale: torch.Tensor | float | None = None
    weight_scale_2: torch.Tensor | float | None = None
    group_size: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    convrot: bool | None = None
    convrot_groupsize: int | None = None
    convrot_kind: str = "b4_kronecker"
    pre_quant_scale: torch.Tensor | None = None
    weight_s_channel: torch.Tensor | None = None
    weight_s_rel: torch.Tensor | None = None


@dataclass
class CheckpointBundle:
    """Unified container returned by `UnifiedCheckpointLoader`."""

    format: Literal["diffusers_sharded", "comfy_single_file", "gguf"]
    state_dict: dict[str, torch.Tensor]
    adaln_t_table: torch.Tensor | None = None
    t_grid: torch.Tensor | None = None
    comfy_quant_meta: dict[str, ComfyQuantTensorMeta] = field(default_factory=dict)
    qkv_layout: str = "stacked"
    config: dict[str, Any] = field(default_factory=lambda: dict(MINIMAX_H3_CONFIG))


class TimestepPassthrough(nn.Module):
    """Drop-in replacement for `time_embedder` when `AdalnTableModulation` is attached."""

    def __init__(self, orig_time_embedder: nn.Module | None = None) -> None:
        super().__init__()
        self.register_buffer("_fp32_dtype_anchor", torch.zeros((), dtype=torch.float32), persistent=False)
        self.orig_time_embedder = orig_time_embedder
        self._last_timestep: torch.Tensor | None = None

    def capture_timestep(self, timestep: torch.Tensor) -> None:
        self._last_timestep = timestep.detach().to(torch.float32)

    def clear_timestep(self) -> None:
        self._last_timestep = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._last_timestep is not None and self._last_timestep.shape[0] == x.shape[0]:
            return self._last_timestep.to(device=x.device, dtype=torch.float32)
        if self.orig_time_embedder is not None:
            return self.orig_time_embedder(x)
        return x.to(torch.float32)


def _interpolate_table_rows(
    table: torch.Tensor,
    t_grid: torch.Tensor,
    t: torch.Tensor,
    interpolation: str = "cubic",
) -> torch.Tensor:
    """Interpolate `(T, D)` table at continuous timesteps `t in [0, 1]`."""
    t_flat = t.to(device=table.device, dtype=torch.float32).reshape(-1)
    grid = t_grid
    num_t = grid.numel()
    if num_t == 1:
        return table[0:1].expand(t_flat.numel(), -1)

    if grid[-1] < grid[0]:
        grid = grid.flip(0)
        tbl = table.flip(0)
    else:
        tbl = table

    t_clamped = t_flat.clamp(min=float(grid[0]), max=float(grid[-1]))
    idx_hi = torch.searchsorted(grid, t_clamped, right=False).clamp(1, num_t - 1)
    idx_lo = idx_hi - 1

    t_lo = grid[idx_lo]
    t_hi = grid[idx_hi]
    denom = (t_hi - t_lo).clamp(min=1e-8)
    u = ((t_clamped - t_lo) / denom).clamp(0.0, 1.0).unsqueeze(-1)

    y1 = tbl[idx_lo].to(torch.float32)
    y2 = tbl[idx_hi].to(torch.float32)

    if interpolation == "linear" or num_t < 4:
        return (y1 + u * (y2 - y1)).to(table.dtype)

    idx_m1 = (idx_lo - 1).clamp(min=0)
    idx_p2 = (idx_hi + 1).clamp(max=num_t - 1)
    y0 = tbl[idx_m1].to(torch.float32)
    y3 = tbl[idx_p2].to(torch.float32)

    m1 = 0.5 * (y2 - y0)
    m2 = 0.5 * (y3 - y1)
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    out = h00 * y1 + h10 * m1 + h01 * y2 + h11 * m2
    return out.to(table.dtype)


class AdalnTableModulation(nn.Module):
    """Adapter for `Comfy-Org` pruned `adaln_t_table` checkpoints.

    Supports BOTH:
    1. Full-width tables `(T, 6 * 3 * hidden_size)` or `(T, 3, 6 * hidden_size)`.
    2. Low-rank basis tables `(T, r)` (e.g., real Comfy-Org `[1025, 8]`) paired with
       per-block `linear` projection `(6 * 3 * hidden_size, r)` (`[96768, 8]`).
    """

    def __init__(
        self,
        adaln_t_table: torch.Tensor,
        hidden_size: int = 5376,
        t_grid: torch.Tensor | None = None,
        interpolation: Literal["linear", "cubic"] = "cubic",
        modality_num: int = MINIMAX_H3_MODALITY_NUM,
        proj_weight: torch.Tensor | None = None,
        proj_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.modality_num = int(modality_num)
        if interpolation not in ("linear", "cubic"):
            raise ValueError(f"interpolation must be 'linear' or 'cubic', got {interpolation!r}")
        self.interpolation = interpolation
        self._captured_timestep: torch.Tensor | None = None

        table = adaln_t_table.detach()
        expected_cols = 6 * self.modality_num * self.hidden_size

        if proj_weight is not None:
            # Low-rank basis table `(T, r)` paired with `(expected_cols, r)` linear projection
            if table.ndim != 2:
                raise ValueError(
                    f"Low-rank adaln_t_table with proj_weight must be 2D (T, r), got {tuple(table.shape)}"
                )
            if proj_weight.shape != (expected_cols, table.shape[1]):
                raise ValueError(
                    f"proj_weight shape {tuple(proj_weight.shape)} incompatible with "
                    f"(expected_cols={expected_cols}, rank={table.shape[1]})"
                )
            self.is_low_rank = True
            self.linear = nn.Linear(table.shape[1], expected_cols, bias=proj_bias is not None)
            self.linear.weight = nn.Parameter(proj_weight.detach().clone(), requires_grad=False)
            if proj_bias is not None:
                self.linear.bias = nn.Parameter(proj_bias.detach().clone(), requires_grad=False)
        else:
            self.is_low_rank = False
            self.linear = None
            if table.ndim == 3 and table.shape[1] == self.modality_num and table.shape[2] == 6 * self.hidden_size:
                table = table.reshape(table.shape[0], expected_cols)
            elif table.ndim == 3 and table.shape[1] == 6 and table.shape[2] == self.modality_num * self.hidden_size:
                table = table.permute(0, 2, 1).reshape(table.shape[0], expected_cols)
            elif table.ndim != 2 or table.shape[1] != expected_cols:
                raise ValueError(
                    f"Expected adaln_t_table of shape (T, {expected_cols}) or (T, {self.modality_num}, {6 * self.hidden_size}), "
                    f"got {tuple(adaln_t_table.shape)}"
                )

        self.register_buffer("table", table.contiguous(), persistent=True)
        num_t = table.shape[0]
        if t_grid is None:
            grid = torch.linspace(0.0, 1.0, num_t, dtype=torch.float32)
        else:
            grid = t_grid.detach().to(torch.float32).flatten()
            if grid.numel() != num_t:
                raise ValueError(f"t_grid length {grid.numel()} != table length {num_t}")
        self.register_buffer("t_grid", grid, persistent=True)

    def forward(self, temb_or_t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self._captured_timestep is not None:
            rows = _interpolate_table_rows(self.table, self.t_grid, self._captured_timestep, self.interpolation)
        elif temb_or_t.dtype in (torch.int32, torch.int64, torch.long):
            rows = self.table.index_select(0, temb_or_t.reshape(-1).clamp(0, self.table.shape[0] - 1))
        elif temb_or_t.ndim == 1 or (temb_or_t.ndim == 2 and temb_or_t.shape[-1] == 1):
            rows = _interpolate_table_rows(self.table, self.t_grid, temb_or_t, self.interpolation)
        else:
            raise RuntimeError(
                "AdalnTableModulation received a 2D embedding without a captured 1D `timestep`. "
                "Ensure `UnifiedCheckpointLoader.attach_adaln_t_table()` registered its forward_pre_hook "
                "or pass 1D timesteps `t in [0, 1]` directly."
            )

        if self.is_low_rank and self.linear is not None:
            rows = self.linear(rows.to(self.linear.weight.dtype))

        rows = rows.view(-1, 6 * self.hidden_size)
        return rows.chunk(6, dim=-1)


class PrunedSafeAdaLayerNormOut(nn.Module):
    """Wraps `MiniMaxH3AdaLayerNormOut` for full-width LUT, low-rank `(T, r)` + `[2*H, r]`, or Diffusers."""

    def __init__(
        self,
        orig_norm_out: nn.Module,
        adaln_out_table: torch.Tensor | None = None,
        t_grid: torch.Tensor | None = None,
        *,
        proj_weight: torch.Tensor | None = None,
        proj_bias: torch.Tensor | None = None,
        interpolation: str = "cubic",
    ) -> None:
        super().__init__()
        self.norm = orig_norm_out.norm
        self.interpolation = interpolation
        self._captured_timestep: torch.Tensor | None = None
        if proj_weight is not None:
            lin = nn.Linear(proj_weight.shape[1], proj_weight.shape[0], bias=proj_bias is not None)
            lin.weight = nn.Parameter(proj_weight.detach().clone(), requires_grad=False)
            if proj_bias is not None:
                lin.bias = nn.Parameter(proj_bias.detach().clone(), requires_grad=False)
            self.linear: nn.Module | None = lin
        else:
            self.linear = getattr(orig_norm_out, "linear", None)

        if adaln_out_table is not None:
            self.register_buffer("table", adaln_out_table.detach().contiguous(), persistent=True)
            num_t = adaln_out_table.shape[0]
            grid = (
                torch.linspace(0.0, 1.0, num_t, dtype=torch.float32)
                if t_grid is None
                else t_grid.detach().to(torch.float32).flatten()
            )
            self.register_buffer("t_grid", grid, persistent=True)
        else:
            self.register_buffer("table", torch.empty(0), persistent=False)
            self.register_buffer("t_grid", torch.empty(0), persistent=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        normed = self.norm(hidden_states)
        if self.table.numel() > 0:
            t_q = (
                self._captured_timestep
                if self._captured_timestep is not None
                else temb.reshape(-1)
            ).to(device=self.table.device, dtype=torch.float32)
            row = _interpolate_table_rows(self.table, self.t_grid, t_q, self.interpolation)
            if self.linear is not None and row.shape[-1] == self.linear.in_features:
                row = self.linear(row.to(self.linear.weight.dtype))
            shift, scale = row.to(normed.dtype).chunk(2, dim=-1)
            return normed * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)

        if self.linear is not None and temb.ndim == 2 and temb.shape[-1] == self.linear.in_features:
            lin_dtype = next(self.linear.parameters()).dtype
            shift, scale = self.linear(F.silu(temb.float()).to(lin_dtype)).chunk(2, dim=-1)
            return normed * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(0, timestep_indices)

        return normed


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the JSON header of a `.safetensors` file without loading tensors."""
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        raw = fh.read(header_len)
    return json.loads(raw.decode("utf-8"))


def _normalize_comfy_format(raw_fmt: str | None, *, convrot: bool | None = None) -> str:
    if not raw_fmt:
        return "bf16"
    low = raw_fmt.lower().strip()
    if "nvfp4" in low or "e2m1" in low or "fp4" in low:
        return "nvfp4_awq"
    if "w6a8_int8" in low:
        return "w6a8_int8"
    if "w6a8" in low or "int6" in low:
        return "w6a8"
    if "w4a8" in low:
        return "w4a8_convrot"
    if "int8_tensorwise" in low or "tensorwise" in low:
        return "int8_tensorwise"
    if "int8" in low:
        return "int8_convrot" if (convrot is not False) else "int8_tensorwise"
    if "fp8" in low or "float8" in low or "e4m3" in low:
        return "fp8_scaled"
    return low


def parse_comfy_quant_metadata(
    header_meta: dict[str, Any] | None = None,
    state_dict: dict[str, torch.Tensor] | None = None,
    state_dict_keys: Iterable[str] | None = None,
) -> dict[str, ComfyQuantTensorMeta]:
    """Parse `.comfy_quant` metadata (`format`, `convrot`, `convrot_groupsize`) & scale tensors."""
    meta_map: dict[str, ComfyQuantTensorMeta] = {}
    keys = list(state_dict_keys) if state_dict_keys is not None else (list(state_dict.keys()) if state_dict else [])
    key_set = set(keys)

    global_fmt: str | None = None
    if header_meta:
        top_meta = header_meta.get("__metadata__", {}) or {}
        if "comfy_quant" in top_meta:
            raw_cq = top_meta["comfy_quant"]
            parsed = json.loads(raw_cq) if isinstance(raw_cq, str) else raw_cq
            if isinstance(parsed, dict):
                global_fmt = _normalize_comfy_format(parsed.get("format"), convrot=parsed.get("convrot"))
                for k, v in parsed.get("layers", {}).items():
                    if isinstance(v, dict):
                        meta_map[k] = ComfyQuantTensorMeta(
                            format=_normalize_comfy_format(v.get("format", global_fmt), convrot=v.get("convrot")),
                            group_size=v.get("group_size"),
                            extra=dict(v),
                            convrot=v.get("convrot"),
                            convrot_groupsize=v.get("convrot_groupsize"),
                        )
        elif "format" in top_meta:
            global_fmt = _normalize_comfy_format(str(top_meta["format"]))

    weight_keys = [k for k in keys if k.endswith(".weight")]
    for wk in weight_keys:
        prefix = wk[: -len(".weight")]
        cq_key = f"{prefix}.comfy_quant"
        ws_key = f"{prefix}.weight_scale"
        ws2_key = f"{prefix}.weight_scale_2"
        is_key = f"{prefix}.input_scale"
        pqs_key = f"{prefix}.pre_quant_scale"
        wsc_key = f"{prefix}.weight_s_channel"
        wsr_key = f"{prefix}.weight_s_rel"

        entry = meta_map.get(wk) or ComfyQuantTensorMeta(format=global_fmt or "bf16")
        if state_dict is not None and cq_key in state_dict:
            cq_tensor = state_dict[cq_key]
            try:
                raw_bytes = bytes(cq_tensor.detach().cpu().to(torch.uint8).tolist())
                cq_json = json.loads(raw_bytes.decode("utf-8"))
                if "convrot" in cq_json:
                    entry.convrot = bool(cq_json["convrot"])
                if "convrot_groupsize" in cq_json:
                    entry.convrot_groupsize = int(cq_json["convrot_groupsize"])
                if "convrot_kind" in cq_json:
                    entry.convrot_kind = str(cq_json["convrot_kind"])
                entry.format = _normalize_comfy_format(
                    cq_json.get("format", entry.format), convrot=entry.convrot
                )
                if "group_size" in cq_json:
                    entry.group_size = int(cq_json["group_size"])
                elif entry.convrot_groupsize is not None and entry.group_size is None:
                    entry.group_size = entry.convrot_groupsize
                entry.extra.update(cq_json)
            except Exception:
                pass
        elif cq_key in key_set and entry.format == "bf16":
            entry.format = global_fmt or "fp8_scaled"

        if state_dict is not None:
            if ws_key in state_dict:
                entry.weight_scale = state_dict[ws_key]
            if ws2_key in state_dict:
                entry.weight_scale_2 = state_dict[ws2_key]
            if is_key in state_dict:
                entry.input_scale = state_dict[is_key]
            if pqs_key in state_dict:
                entry.pre_quant_scale = state_dict[pqs_key]
            if wsc_key in state_dict:
                entry.weight_s_channel = state_dict[wsc_key]
            if wsr_key in state_dict:
                entry.weight_s_rel = state_dict[wsr_key]

        if entry.format == "bf16" and (wsc_key in key_set or wsr_key in key_set):
            entry.format = "w6a8_int8"
        if entry.format == "bf16":
            w_tensor = state_dict.get(wk) if state_dict is not None else None
            hdr_dtype = (header_meta.get(wk) or {}).get("dtype") if isinstance(header_meta, dict) else None
            if (w_tensor is not None and w_tensor.dtype == torch.int8) or hdr_dtype == "I8":
                entry.format = "int8_convrot"
            elif (
                w_tensor is not None
                and hasattr(torch, "float8_e4m3fn")
                and w_tensor.dtype == torch.float8_e4m3fn
            ) or hdr_dtype in ("F8_E4M3", "F8_E5M2"):
                entry.format = "fp8_scaled"
            elif ((w_tensor is not None and w_tensor.dtype == torch.uint8) or hdr_dtype == "U8") and ws2_key in key_set:
                entry.format = "nvfp4_awq"
            elif ws_key in key_set:
                entry.format = "fp8_scaled"

        if entry.format != "bf16" or ws_key in key_set or is_key in key_set or pqs_key in key_set or wsc_key in key_set:
            meta_map[wk] = entry

    return meta_map


def dequantize_comfy_tensor(
    weight: torch.Tensor,
    meta: ComfyQuantTensorMeta | None,
    *,
    target_dtype: torch.dtype = torch.bfloat16,
    reverse_convrot: bool = False,
    rotation_block_size: int = 32,
    convrot_kind: str | None = None,
) -> torch.Tensor:
    """Dequantize a Comfy-Org quantized tensor (`int8_convrot`, `fp8_scaled`, `w6a8`, `nvfp4_awq`)."""
    if meta is None or meta.format in ("bf16", "pruned_bf16", "unknown"):
        return weight.to(target_dtype)

    fmt = meta.format
    w = weight
    eff_rot_bs = int(meta.convrot_groupsize or rotation_block_size)
    eff_kind = str(convrot_kind or getattr(meta, "convrot_kind", None) or "b4_kronecker")

    if fmt == "w6a8_int8" and w.ndim == 2 and (w.shape[1] % 3 == 0):
        from minimax_h3_foundry.quant.ptq_engine import unpack_w6a8_split_int8

        in_features = (w.shape[1] * 4) // 3
        q_unpacked = unpack_w6a8_split_int8(w, in_features).to(torch.float32)
        if meta.weight_s_rel is not None and meta.weight_s_channel is not None:
            s_ch = meta.weight_s_channel.to(device=w.device, dtype=torch.float32).view(-1)
            s_rel = meta.weight_s_rel.to(device=w.device, dtype=torch.float32)
            group_size = int(meta.group_size or max(1, in_features // max(1, s_rel.shape[1])))
            scale_full = (s_ch[:, None] * s_rel).repeat_interleave(group_size, dim=1)[:, :in_features]
            w_fp32 = q_unpacked * scale_full
        elif meta.weight_s_channel is not None:
            s_ch = meta.weight_s_channel.to(device=w.device, dtype=torch.float32).view(-1, 1)
            w_fp32 = q_unpacked * s_ch
        else:
            w_fp32 = q_unpacked
        is_convrot = meta.convrot if meta.convrot is not None else True
        if reverse_convrot and is_convrot and (w_fp32.shape[1] % eff_rot_bs == 0):
            w_fp32 = apply_convrot(w_fp32, block_size=eff_rot_bs, kind=eff_kind)
        return w_fp32.to(target_dtype)

    if fmt == "nvfp4_awq" and w.dtype == torch.uint8:
        high_nib = ((w >> 4) & 0x0F).to(torch.long)
        low_nib = (w & 0x0F).to(torch.long)
        lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=torch.float32, device=w.device)
        unpacked = torch.stack([lut[high_nib], lut[low_nib]], dim=-1).reshape(*w.shape[:-1], w.shape[-1] * 2)
        if isinstance(meta.weight_scale, torch.Tensor):
            s1 = unswizzle_nvfp4_weight_scale(meta.weight_scale.to(device=w.device, dtype=torch.float32))
            group_size = meta.group_size or max(1, unpacked.shape[-1] // max(1, s1.shape[-1]))
            if s1.ndim == unpacked.ndim and s1.shape[-1] != unpacked.shape[-1]:
                unpacked = unpacked.view(*unpacked.shape[:-1], -1, group_size) * s1.unsqueeze(-1)
                unpacked = unpacked.reshape(*w.shape[:-1], w.shape[-1] * 2)
            else:
                unpacked = unpacked * s1
        if meta.weight_scale_2 is not None:
            s2 = (
                meta.weight_scale_2.to(device=w.device, dtype=torch.float32)
                if isinstance(meta.weight_scale_2, torch.Tensor)
                else float(meta.weight_scale_2)
            )
            unpacked = unpacked * s2
        return unpacked.to(target_dtype)

    w_fp32 = w.to(torch.float32)
    if meta.weight_scale is not None:
        scale = (
            meta.weight_scale.to(device=w.device, dtype=torch.float32)
            if isinstance(meta.weight_scale, torch.Tensor)
            else float(meta.weight_scale)
        )
        if isinstance(scale, torch.Tensor) and scale.ndim == 1 and w_fp32.ndim >= 2 and scale.shape[0] == w_fp32.shape[0]:
            w_fp32 = w_fp32 * scale.view(scale.shape[0], *([1] * (w_fp32.ndim - 1)))
        elif isinstance(scale, torch.Tensor) and scale.ndim == w_fp32.ndim and scale.shape[-1] != w_fp32.shape[-1]:
            if scale.shape[-1] == 1:
                w_fp32 = w_fp32 * scale
            else:
                group_size = meta.group_size or max(1, w_fp32.shape[-1] // scale.shape[-1])
                w_fp32 = (w_fp32.view(*w_fp32.shape[:-1], -1, group_size) * scale.unsqueeze(-1)).reshape_as(w_fp32)
        else:
            w_fp32 = w_fp32 * scale

    if meta.weight_scale_2 is not None:
        s2 = (
            meta.weight_scale_2.to(device=w.device, dtype=torch.float32)
            if isinstance(meta.weight_scale_2, torch.Tensor)
            else float(meta.weight_scale_2)
        )
        w_fp32 = w_fp32 * s2

    is_convrot = meta.convrot if meta.convrot is not None else ("convrot" in fmt)
    if reverse_convrot and is_convrot and w_fp32.ndim == 2 and (w_fp32.shape[1] % eff_rot_bs == 0):
        w_fp32 = apply_convrot(w_fp32, block_size=eff_rot_bs, kind=eff_kind)

    return w_fp32.to(target_dtype)


def split_qkv_weight(
    weight: torch.Tensor,
    qkv_layout: str = "stacked",
    num_heads: int = 56,
    head_dim: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split fused QKV projection weight into `(to_q, to_k, to_v)`."""
    if qkv_layout not in ("stacked", "interleaved"):
        raise ValueError(f"qkv_layout must be 'stacked' or 'interleaved', got {qkv_layout!r}")
    if qkv_layout == "interleaved":
        unflat = weight.unflatten(0, (num_heads, 3, head_dim))
        to_q, to_k, to_v = (part.flatten(0, 1).contiguous() for part in unflat.unbind(dim=1))
        return to_q, to_k, to_v
    to_q, to_k, to_v = torch.chunk(weight, 3, dim=0)
    return to_q.contiguous(), to_k.contiguous(), to_v.contiguous()


def _split_row_tensor_qkv(
    t: torch.Tensor | float | None,
    qkv_layout: str,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor | float | None, torch.Tensor | float | None, torch.Tensor | float | None]:
    if isinstance(t, torch.Tensor) and t.ndim >= 1 and t.shape[0] % 3 == 0:
        if qkv_layout == "interleaved" and t.shape[0] == num_heads * 3 * head_dim:
            qs = t.unflatten(0, (num_heads, 3, head_dim)).unbind(dim=1)
            return tuple(p.flatten(0, 1).contiguous() for p in qs)  # type: ignore[return-value]
        return tuple(c.contiguous() for c in torch.chunk(t, 3, dim=0))  # type: ignore[return-value]
    return t, t, t


def _split_qkv_meta(
    meta: ComfyQuantTensorMeta,
    qkv_layout: str,
    num_heads: int,
    head_dim: int,
) -> tuple[ComfyQuantTensorMeta, ComfyQuantTensorMeta, ComfyQuantTensorMeta]:
    q_ws, k_ws, v_ws = _split_row_tensor_qkv(meta.weight_scale, qkv_layout, num_heads, head_dim)
    q_sc, k_sc, v_sc = _split_row_tensor_qkv(meta.weight_s_channel, qkv_layout, num_heads, head_dim)
    q_sr, k_sr, v_sr = _split_row_tensor_qkv(meta.weight_s_rel, qkv_layout, num_heads, head_dim)

    return (
        ComfyQuantTensorMeta(
            meta.format, q_ws, meta.input_scale, meta.weight_scale_2, meta.group_size, dict(meta.extra),
            convrot=meta.convrot, convrot_groupsize=meta.convrot_groupsize, convrot_kind=meta.convrot_kind,
            pre_quant_scale=meta.pre_quant_scale, weight_s_channel=q_sc, weight_s_rel=q_sr,
        ),
        ComfyQuantTensorMeta(
            meta.format, k_ws, meta.input_scale, meta.weight_scale_2, meta.group_size, dict(meta.extra),
            convrot=meta.convrot, convrot_groupsize=meta.convrot_groupsize, convrot_kind=meta.convrot_kind,
            pre_quant_scale=meta.pre_quant_scale, weight_s_channel=k_sc, weight_s_rel=k_sr,
        ),
        ComfyQuantTensorMeta(
            meta.format, v_ws, meta.input_scale, meta.weight_scale_2, meta.group_size, dict(meta.extra),
            convrot=meta.convrot, convrot_groupsize=meta.convrot_groupsize, convrot_kind=meta.convrot_kind,
            pre_quant_scale=meta.pre_quant_scale, weight_s_channel=v_sc, weight_s_rel=v_sr,
        ),
    )


def _swap_halves_row_scale(scale: torch.Tensor | float | None, num_rows: int) -> torch.Tensor | float | None:
    if isinstance(scale, torch.Tensor) and scale.ndim >= 1 and scale.shape[0] == num_rows:
        s_gate, s_val = torch.chunk(scale, 2, dim=0)
        return torch.cat([s_val, s_gate], dim=0).contiguous()
    return scale


def _strip_common_prefixes(key: str) -> str:
    for prefix in ("model.diffusion_model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def convert_minimax_h3_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    qkv_layout: str = "stacked",
    num_heads: int = 56,
    head_dim: int = 128,
    allow_pruned_adaln: bool = True,
    comfy_quant_meta: dict[str, ComfyQuantTensorMeta] | None = None,
    dequantize: bool = False,
    reverse_convrot: bool = False,
    target_dtype: torch.dtype = torch.bfloat16,
    keep_fused_qkv: bool = False,
    consume_input: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Convert raw Comfy-Org or Diffusers MiniMax-H3 state dict to canonical Diffusers keys."""
    if qkv_layout not in ("stacked", "interleaved"):
        raise ValueError(f"qkv_layout must be 'stacked' or 'interleaved', got {qkv_layout!r}")

    cq_meta = comfy_quant_meta if comfy_quant_meta is not None else parse_comfy_quant_metadata(state_dict=state_dict)
    converted: dict[str, torch.Tensor] = {}
    adaln_t_table: torch.Tensor | None = None
    norm_out_table: torch.Tensor | None = None
    t_grid: torch.Tensor | None = None
    remapped_meta: dict[str, ComfyQuantTensorMeta] = {}

    raw_keys = list(state_dict.keys())
    for raw_key in raw_keys:
        tensor = state_dict.pop(raw_key) if consume_input else state_dict[raw_key]
        clean_key = _strip_common_prefixes(raw_key)

        if clean_key.endswith((
            ".comfy_quant", ".weight_scale", ".weight_scale_2", ".input_scale",
            ".pre_quant_scale", ".weight_s_channel", ".weight_s_rel",
        )):
            continue

        if clean_key == "rope.inv_freq":
            continue

        if clean_key == "adaln_t_table" or clean_key.endswith(".adaln_t_table"):
            if not allow_pruned_adaln:
                raise ValueError(
                    f"Checkpoint contains pruned {clean_key!r} of shape {tuple(tensor.shape)} "
                    "and allow_pruned_adaln=False."
                )
            if clean_key == "adaln_t_table":
                adaln_t_table = tensor
            elif "final_layer." in clean_key or "norm_out." in clean_key:
                norm_out_table = tensor
            else:
                converted[clean_key.replace("blocks.", "transformer_blocks.", 1)] = tensor
            continue

        if clean_key in ("adaln_t_grid", "t_grid"):
            t_grid = tensor
            continue

        new_key = clean_key
        if new_key.startswith("blocks."):
            new_key = new_key.replace("blocks.", "transformer_blocks.", 1)
        for old_sub, new_sub in MINIMAX_H3_KEYS_RENAME_DICT.items():
            new_key = new_key.replace(old_sub, new_sub)

        val = tensor
        if raw_key in cq_meta:
            meta = cq_meta[raw_key]
            if dequantize:
                val = dequantize_comfy_tensor(
                    val,
                    meta,
                    target_dtype=target_dtype,
                    reverse_convrot=reverse_convrot,
                )
            else:
                remapped_meta[new_key] = ComfyQuantTensorMeta(
                    meta.format,
                    meta.weight_scale,
                    meta.input_scale,
                    meta.weight_scale_2,
                    meta.group_size,
                    dict(meta.extra),
                    convrot=meta.convrot,
                    convrot_groupsize=meta.convrot_groupsize,
                    convrot_kind=meta.convrot_kind,
                    pre_quant_scale=meta.pre_quant_scale,
                    weight_s_channel=meta.weight_s_channel,
                    weight_s_rel=meta.weight_s_rel,
                )

        if new_key.endswith(".attn.qkv_proj.weight"):
            base = new_key[: -len(".attn.qkv_proj.weight")]
            if keep_fused_qkv and qkv_layout == "stacked" and base.startswith("transformer_blocks."):
                # PROP-11 Fix 11-1: Keep 50 transformer_blocks QKV fused natively (`to_qkv`),
                # eliminating 100 redundant ConvRot + INT8 quant passes/step while leaving token_refiner unfused.
                converted[f"{base}.attn.to_qkv.weight"] = val
                if new_key in remapped_meta:
                    remapped_meta[f"{base}.attn.to_qkv.weight"] = remapped_meta.pop(new_key)
                continue
            to_q, to_k, to_v = split_qkv_weight(val, qkv_layout=qkv_layout, num_heads=num_heads, head_dim=head_dim)
            converted[f"{base}.attn.to_q.weight"] = to_q
            converted[f"{base}.attn.to_k.weight"] = to_k
            converted[f"{base}.attn.to_v.weight"] = to_v
            if new_key in remapped_meta:
                q_meta = remapped_meta.pop(new_key)
                mq, mk, mv = _split_qkv_meta(q_meta, qkv_layout, num_heads, head_dim)
                remapped_meta[f"{base}.attn.to_q.weight"] = mq
                remapped_meta[f"{base}.attn.to_k.weight"] = mk
                remapped_meta[f"{base}.attn.to_v.weight"] = mv
            continue

        # Reorder SwiGLU [gate; value] -> [value; gate] for BOTH weight and per-row weight_scale!
        if new_key.endswith(".ff.net.0.proj.weight") and ".mlp.fc1." in clean_key:
            num_rows = val.shape[0]
            gate, value = torch.chunk(val, 2, dim=0)
            swapped = torch.cat([value, gate], dim=0).contiguous()
            del val, gate, value
            val = swapped
            if new_key in remapped_meta:
                m = remapped_meta[new_key]
                m.weight_scale = _swap_halves_row_scale(m.weight_scale, num_rows)
                m.weight_scale_2 = _swap_halves_row_scale(m.weight_scale_2, num_rows)
                m.weight_s_channel = _swap_halves_row_scale(m.weight_s_channel, num_rows)
                m.weight_s_rel = _swap_halves_row_scale(m.weight_s_rel, num_rows)

        converted[new_key] = val
        del tensor

    info = {
        "adaln_t_table": adaln_t_table,
        "norm_out_table": norm_out_table,
        "t_grid": t_grid,
        "comfy_quant_meta": remapped_meta,
        "qkv_layout": qkv_layout,
        "is_pruned_adaln": adaln_t_table is not None
        or any(k.endswith(".adaln_t_table") for k in converted),
    }
    return converted, info


def set_captured_timestep(model: nn.Module, timestep: torch.Tensor | None) -> None:
    """Explicitly set or clear `_captured_timestep` on `time_embedder`, `AdalnTableModulation`, and `norm_out`.

    Essential for `1+4 PP4` (`PROP-09`) stage workers executing `transformer_blocks[start:end]`
    directly without invoking top-level `MiniMaxH3Transformer3DModel.forward()`.
    """
    te = getattr(model, "time_embedder", None)
    if isinstance(te, TimestepPassthrough):
        if timestep is None:
            te.clear_timestep()
        else:
            te.capture_timestep(timestep)
    ts_f32 = timestep.detach().to(torch.float32) if timestep is not None else None
    for blk in getattr(model, "transformer_blocks", []):
        ap = getattr(blk, "adaln_proj", None)
        if isinstance(ap, AdalnTableModulation):
            ap._captured_timestep = ts_f32
    no = getattr(model, "norm_out", None)
    if isinstance(no, PrunedSafeAdaLayerNormOut):
        no._captured_timestep = ts_f32


class UnifiedCheckpointLoader:
    """Unified loader bridging Diffusers sharded checkpoints and Comfy-Org single-file checkpoints."""

    def __init__(self, *, enforce_home_paths: bool = True) -> None:
        self.enforce_home_paths = enforce_home_paths

    def _validate_path(self, path: str | Path) -> Path:
        p = Path(path)
        if self.enforce_home_paths:
            return validate_path_under_home(p, allow_missing=True)
        return p

    def detect_checkpoint_format(
        self, path: str | Path
    ) -> Literal["diffusers_sharded", "comfy_single_file", "gguf"]:
        p = self._validate_path(path)
        if p.suffix == ".gguf":
            return "gguf"
        if p.is_dir():
            if (p / "diffusion_pytorch_model.safetensors.index.json").exists() or (
                p / "model.safetensors.index.json"
            ).exists() or list(p.glob("*.safetensors")):
                return "diffusers_sharded"
            raise FileNotFoundError(f"No safetensors shards found in directory: {p}")
        if p.suffix == ".safetensors":
            return "comfy_single_file"
        raise ValueError(f"Unsupported checkpoint path: {p}")

    def load_transformer_state_dict(
        self,
        path: str | Path,
        *,
        qkv_layout: str | None = None,
        allow_pruned_adaln: bool = True,
        dequantize: bool = False,
        reverse_convrot: bool = False,
        device: str = "cpu",
        keep_fused_qkv: bool = False,
    ) -> CheckpointBundle:
        p = self._validate_path(path)
        fmt = self.detect_checkpoint_format(p)
        if fmt == "gguf":
            raise NotImplementedError("GGUF runtime loading is handled via llama.cpp / Unsloth GGUF backend.")

        raw_sd: dict[str, torch.Tensor] = {}
        merged_header_meta: dict[str, Any] = {}

        if fmt == "diffusers_sharded":
            shard_files = sorted(p.glob("*.safetensors"))
            inferred_layout = qkv_layout or "interleaved"
            for shard in shard_files:
                hdr = read_safetensors_header(shard)
                if "__metadata__" in hdr:
                    merged_header_meta.setdefault("__metadata__", {}).update(hdr["__metadata__"])
                with safe_open(str(shard), framework="pt", device=device) as f:
                    for key in f.keys():
                        raw_sd[key] = f.get_tensor(key)
        else:
            inferred_layout = qkv_layout or "stacked"
            hdr = read_safetensors_header(p)
            merged_header_meta = hdr
            with safe_open(str(p), framework="pt", device=device) as f:
                for key in f.keys():
                    raw_sd[key] = f.get_tensor(key)

        cq_meta = parse_comfy_quant_metadata(header_meta=merged_header_meta, state_dict=raw_sd)
        converted_sd, info = convert_minimax_h3_state_dict(
            raw_sd,
            qkv_layout=inferred_layout,
            allow_pruned_adaln=allow_pruned_adaln,
            comfy_quant_meta=cq_meta,
            dequantize=dequantize,
            reverse_convrot=reverse_convrot,
            keep_fused_qkv=keep_fused_qkv,
            consume_input=True,
        )
        raw_sd.clear()
        cfg = dict(MINIMAX_H3_CONFIG)
        if info.get("norm_out_table") is not None:
            cfg["_norm_out_table"] = info["norm_out_table"]
        return CheckpointBundle(
            format=fmt,
            state_dict=converted_sd,
            adaln_t_table=info["adaln_t_table"],
            t_grid=info["t_grid"],
            comfy_quant_meta=info["comfy_quant_meta"],
            qkv_layout=inferred_layout,
            config=cfg,
        )

    @staticmethod
    def attach_adaln_t_table(
        model: nn.Module,
        adaln_t_table: torch.Tensor,
        t_grid: torch.Tensor | None = None,
        *,
        interpolation: Literal["linear", "cubic"] = "cubic",
        norm_out_table: torch.Tensor | None = None,
        table_dtype: torch.dtype | None = torch.bfloat16,
        state_dict: dict[str, torch.Tensor] | None = None,
    ) -> nn.Module:
        """Attach `AdalnTableModulation` (full-width OR low-rank `(T, r)`) + automatic pre-hook."""
        blocks = getattr(model, "transformer_blocks", None)
        if blocks is None:
            raise AttributeError("Model has no `transformer_blocks` attribute.")

        hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 5376))
        num_blocks = len(blocks)
        expected_cols = 6 * MINIMAX_H3_MODALITY_NUM * hidden_size
        tbl = adaln_t_table.to(table_dtype) if (table_dtype is not None and adaln_t_table.ndim == 3) else adaln_t_table

        is_low_rank_basis = (
            tbl.ndim == 2
            and tbl.shape[1] != expected_cols
        )

        if is_low_rank_basis:
            # Low-rank `(T, r)` shared basis table (e.g. Comfy-Org `[1025, 8]`) paired with per-block `adaln_proj.linear`
            rank = tbl.shape[1]
            for idx, block in enumerate(blocks):
                w_key = f"transformer_blocks.{idx}.adaln_proj.linear.weight"
                b_key = f"transformer_blocks.{idx}.adaln_proj.linear.bias"
                pw = state_dict.pop(w_key, None) if state_dict is not None else None
                pb = state_dict.pop(b_key, None) if state_dict is not None else None
                if pw is None and hasattr(block.adaln_proj, "linear") and block.adaln_proj.linear is not None:
                    lin = block.adaln_proj.linear
                    if lin.weight.device.type != "meta" and lin.weight.shape == (expected_cols, rank):
                        pw = lin.weight.detach()
                        pb = lin.bias.detach() if lin.bias is not None else None
                if pw is None:
                    raise ValueError(
                        f"Low-rank adaln_t_table {tuple(tbl.shape)} requires `{w_key}` of shape ({expected_cols}, {rank})."
                    )
                block.adaln_proj = AdalnTableModulation(
                    tbl,
                    hidden_size=hidden_size,
                    t_grid=t_grid,
                    interpolation=interpolation,
                    proj_weight=pw.to(table_dtype) if table_dtype is not None else pw,
                    proj_bias=(pb.to(table_dtype) if (pb is not None and table_dtype is not None) else pb),
                )
        else:
            tbl_cast = tbl.to(table_dtype) if table_dtype is not None else tbl
            if tbl_cast.ndim == 3 and tbl_cast.shape[0] == num_blocks:
                per_block_tables = [tbl_cast[i] for i in range(num_blocks)]
            elif tbl_cast.ndim == 3 and tbl_cast.shape[1] == num_blocks:
                per_block_tables = [tbl_cast[:, i, :] for i in range(num_blocks)]
            elif tbl_cast.ndim == 2:
                per_block_tables = [tbl_cast for _ in range(num_blocks)]
            else:
                raise ValueError(
                    f"Cannot map adaln_t_table of shape {tuple(adaln_t_table.shape)} onto {num_blocks} blocks."
                )

            for idx, block in enumerate(blocks):
                block.adaln_proj = AdalnTableModulation(
                    per_block_tables[idx],
                    hidden_size=hidden_size,
                    t_grid=t_grid,
                    interpolation=interpolation,
                )

        if hasattr(model, "time_embedder"):
            orig_te = model.time_embedder if not isinstance(model.time_embedder, TimestepPassthrough) else None
            if orig_te is not None and any(p.device.type == "meta" for p in orig_te.parameters()):
                orig_te = None
            model.time_embedder = TimestepPassthrough(orig_time_embedder=orig_te)

        if hasattr(model, "norm_out") and model.norm_out is not None:
            no_w = state_dict.pop("norm_out.linear.weight", None) if state_dict is not None else None
            no_b = state_dict.pop("norm_out.linear.bias", None) if state_dict is not None else None
            eff_no_table = norm_out_table if norm_out_table is not None else (tbl if is_low_rank_basis else None)
            if not isinstance(model.norm_out, PrunedSafeAdaLayerNormOut) or no_w is not None:
                model.norm_out = PrunedSafeAdaLayerNormOut(
                    model.norm_out,
                    adaln_out_table=eff_no_table,
                    t_grid=t_grid,
                    proj_weight=(no_w.to(table_dtype) if (no_w is not None and table_dtype is not None) else no_w),
                    proj_bias=(no_b.to(table_dtype) if (no_b is not None and table_dtype is not None) else no_b),
                    interpolation=interpolation,
                )

        prev_pre = getattr(model, "_adaln_timestep_pre_hook", None)
        prev_post = getattr(model, "_adaln_timestep_post_hook", None)
        if prev_pre is not None:
            prev_pre.remove()
        if prev_post is not None:
            prev_post.remove()

        def _capture_timestep_pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            ts = kwargs.get("timestep")
            if ts is None and len(args) >= 4:
                ts = args[3]
            if ts is not None:
                set_captured_timestep(mod, ts)

        def _clear_timestep_post_hook(mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
            set_captured_timestep(mod, None)

        model._adaln_timestep_pre_hook = model.register_forward_pre_hook(  # type: ignore[attr-defined]
            _capture_timestep_pre_hook, with_kwargs=True
        )
        model._adaln_timestep_post_hook = model.register_forward_hook(  # type: ignore[attr-defined]
            _clear_timestep_post_hook
        )
        return model

    set_captured_timestep = staticmethod(set_captured_timestep)

    @staticmethod
    def apply_as_svd_residuals(
        model: nn.Module,
        residuals: dict[str, dict[str, torch.Tensor]] | Path | str,
    ) -> int:
        """Attach saved `PROP-08A` `{layer_name: {'U_a': ..., 'V_a': ...}}` audio residuals."""
        if isinstance(residuals, (str, Path)):
            p = validate_path_under_home(residuals, allow_missing=False)
            loaded = torch.load(str(p), map_location="cpu", weights_only=False)
            if isinstance(loaded, dict) and "as_svd_residuals" in loaded:
                residuals_map = loaded["as_svd_residuals"]
            else:
                residuals_map = loaded
        else:
            residuals_map = residuals

        attached = 0
        for name, mod in model.named_modules():
            if isinstance(mod, QuantizedLinear) and name in residuals_map:
                entry = residuals_map[name]
                u_a = entry.get("U_a") if isinstance(entry, dict) else entry[0]
                v_a = entry.get("V_a") if isinstance(entry, dict) else entry[1]
                if u_a is not None and v_a is not None:
                    mod.set_audio_subspace_residual(u_a, v_a)
                    attached += 1
        return attached

    def _restore_protected_from_bf16(
        self,
        model: nn.Module,
        donor_path: str | Path,
        *,
        qkv_layout: str = "stacked",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> int:
        """Selectively restore `token_refiner.*` (BF16) and `proj_out` (FP32) from `pruned_bf16`."""
        donor_p = self._validate_path(donor_path)
        donor_prefixes = (
            "token_refiner.",
            "diffusion_model.token_refiner.",
            "model.diffusion_model.token_refiner.",
            "final_layer.video_out.",
            "diffusion_model.final_layer.video_out.",
            "model.diffusion_model.final_layer.video_out.",
            "proj_out.",
        )
        raw_sub: dict[str, torch.Tensor] = {}
        with safe_open(str(donor_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(donor_prefixes):
                    raw_sub[k] = f.get_tensor(k)
        if not raw_sub:
            return 0
        conv_sd, _ = convert_minimax_h3_state_dict(
            raw_sub, qkv_layout=qkv_layout, allow_pruned_adaln=True, dequantize=False
        )

        restored = 0

        def _walk_restore(parent: nn.Module, prefix: str) -> None:
            nonlocal restored
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                w_key = f"{full_name}.weight"
                b_key = f"{full_name}.bias"
                if (
                    isinstance(child, (nn.Linear, QuantizedLinear))
                    and w_key in conv_sd
                    and conv_sd[w_key].ndim == 2
                    and (full_name.startswith("token_refiner.") or full_name == "proj_out")
                ):
                    w_t = conv_sd[w_key]
                    b_t = conv_sd.get(b_key)
                    t_dt = torch.float32 if full_name == "proj_out" else torch_dtype
                    lin = nn.Linear(w_t.shape[1], w_t.shape[0], bias=(b_t is not None), dtype=t_dt)
                    lin.weight = nn.Parameter(w_t.to(dtype=t_dt, device="cpu"), requires_grad=False)
                    if b_t is not None:
                        lin.bias = nn.Parameter(b_t.to(dtype=t_dt, device="cpu"), requires_grad=False)
                    setattr(parent, child_name, lin)
                    restored += 1
                else:
                    # Also restore non-linear weights like token_refiner LayerNorms if present
                    for p_name, p_val in list(child.named_parameters(recurse=False)):
                        pk = f"{full_name}.{p_name}"
                        if pk in conv_sd and (full_name.startswith("token_refiner.") or full_name == "proj_out"):
                            t_dt = torch.float32 if full_name == "proj_out" else torch_dtype
                            setattr(child, p_name, nn.Parameter(conv_sd[pk].to(dtype=t_dt, device="cpu"), requires_grad=False))
                    _walk_restore(child, full_name)

        _walk_restore(model, "")
        return restored

    def load_quantized_pt_transformer(
        self,
        pt_path: str | Path,
        config_path: str | Path | None = None,
        *,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        protect_audio_tokens: bool = True,
    ) -> tuple[nn.Module, CheckpointBundle]:
        """Load pre-exported `MA-W4A8` (+ optional `AS-SVD`) `.pt` checkpoint in `< 3 s`."""
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MiniMaxH3RotaryPosEmbed,
            MiniMaxH3Transformer3DModel,
        )
        from minimax_h3_foundry.quant.ptq_engine import QuantConfig

        p = self._validate_path(pt_path)
        payload = torch.load(str(p), map_location="cpu", weights_only=False)
        q_cfg_d = dict(payload.get("quant_config", {}))
        q_cfg = QuantConfig(
            mode=str(q_cfg_d.get("mode", "w4a8_convrot")),
            group_size=int(q_cfg_d.get("group_size", 128)),
            double_quant=bool(q_cfg_d.get("double_quant", True)),
            rotation_block_size=int(q_cfg_d.get("rotation_block_size", 32)),
            convrot_kind=str(q_cfg_d.get("convrot_kind", "b4_kronecker")),
            svd_rank=int(q_cfg_d.get("svd_rank", 0)),
            protect_audio_tokens=protect_audio_tokens,
        )
        sd: dict[str, torch.Tensor] = dict(payload["state_dict"])

        model_cfg = {k: v for k, v in MINIMAX_H3_CONFIG.items() if k != "modality_num"}
        if config_path is not None:
            cfg_p = self._validate_path(config_path)
            cfg_file = cfg_p / "config.json" if cfg_p.is_dir() else cfg_p
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as fh:
                    loaded_cfg = json.load(fh)
                for k in list(model_cfg.keys()):
                    if k in loaded_cfg:
                        model_cfg[k] = tuple(loaded_cfg[k]) if isinstance(loaded_cfg[k], list) else loaded_cfg[k]

        with torch.device("meta"):
            model = MiniMaxH3Transformer3DModel(**model_cfg)

        buf_names = (
            "smooth_scales", "pre_quant_scale", "qweight", "w_scale", "w_s_rel",
            "w_min", "super_scale", "input_scale", "lora_u", "lora_v", "as_svd_u", "as_svd_v",
        )

        def _install_pt_quant(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                qw_k = f"{full_name}.qweight"
                if isinstance(child, nn.Linear) and qw_k in sd:
                    b_k = f"{full_name}.bias"
                    has_b = b_k in sd
                    ql = QuantizedLinear(child.in_features, child.out_features, q_cfg, bias=has_b, name=full_name)
                    for bn in buf_names:
                        bk = f"{full_name}.{bn}"
                        if bk in sd:
                            setattr(ql, bn, sd.pop(bk).detach().contiguous())
                    if has_b:
                        ql.bias = nn.Parameter(sd.pop(b_k).detach().to(dtype=torch_dtype), requires_grad=False)
                    setattr(parent, child_name, ql)
                else:
                    _install_pt_quant(child, full_name)

        _install_pt_quant(model, "")

        if payload.get("adaln_t_table") is not None:
            self.attach_adaln_t_table(
                model,
                payload["adaln_t_table"],
                t_grid=payload.get("t_grid"),
                norm_out_table=payload.get("norm_out_table"),
                table_dtype=torch_dtype,
                state_dict=sd,
            )

        keep_fp32 = MINIMAX_H3_KEEP_IN_FP32_PATTERNS
        for name, param in list(model.named_parameters()):
            if param.device.type != "meta":
                continue
            target_dt = torch.float32 if any(pat in name for pat in keep_fp32) else torch_dtype
            tensor = sd.pop(name).to(dtype=target_dt, device="cpu") if name in sd else torch.zeros(param.shape, dtype=target_dt)
            parts = name.split(".")
            sub = model
            for part in parts[:-1]:
                sub = getattr(sub, part)
            setattr(sub, parts[-1], nn.Parameter(tensor, requires_grad=False))

        if hasattr(model, "rope"):
            model.rope = MiniMaxH3RotaryPosEmbed(
                rope_freq_dim=model_cfg["rope_freq_dim"],
                rope_theta=model_cfg["rope_theta"],
            )
        if payload.get("as_svd_residuals"):
            self.apply_as_svd_residuals(model, payload["as_svd_residuals"])
        attach_token_tags_hook(model)
        model.to(device=device)
        bundle = CheckpointBundle(
            format="comfy_single_file",
            state_dict=sd,
            adaln_t_table=payload.get("adaln_t_table"),
            t_grid=payload.get("t_grid"),
            comfy_quant_meta={},
            qkv_layout=str(payload.get("qkv_layout", "stacked")),
            config={**MINIMAX_H3_CONFIG, "_prequantized_pt_mode": q_cfg.mode},
        )
        return model, bundle

    def load_comfy_transformer(
        self,
        checkpoint_path: str | Path,
        config_path: str | Path | None = None,
        *,
        qkv_layout: str | None = None,
        device: str | torch.device = "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
        protect_audio_tokens: bool = True,
        group_size: int = 128,
        restore_protected_from_bf16: str | Path | None = None,
        keep_fused_qkv: bool = False,
    ) -> tuple[nn.Module, CheckpointBundle]:
        """Instantiate `MiniMaxH3Transformer3DModel` from a `Comfy-Org` or Diffusers checkpoint."""
        from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

        model_cfg = {k: v for k, v in MINIMAX_H3_CONFIG.items() if k != "modality_num"}
        if config_path is not None:
            cfg_p = self._validate_path(config_path)
            cfg_file = cfg_p / "config.json" if cfg_p.is_dir() else cfg_p
            if cfg_file.exists():
                with cfg_file.open("r", encoding="utf-8") as fh:
                    loaded_cfg = json.load(fh)
                for k in list(model_cfg.keys()):
                    if k in loaded_cfg:
                        model_cfg[k] = tuple(loaded_cfg[k]) if isinstance(loaded_cfg[k], list) else loaded_cfg[k]

        bundle = self.load_transformer_state_dict(
            checkpoint_path,
            qkv_layout=qkv_layout,
            allow_pruned_adaln=True,
            dequantize=False,
            device="cpu",
            keep_fused_qkv=keep_fused_qkv,
        )

        with torch.device("meta"):
            model = MiniMaxH3Transformer3DModel(**model_cfg)

        # PROP-11 Fix 11-1: Install native fused `attn.to_qkv` directly from state_dict & delete meta to_q/k/v
        if keep_fused_qkv and hasattr(model, "transformer_blocks"):
            for idx, blk in enumerate(model.transformer_blocks):
                attn = getattr(blk, "attn", None)
                w_key = f"transformer_blocks.{idx}.attn.to_qkv.weight"
                b_key = f"transformer_blocks.{idx}.attn.to_qkv.bias"
                if attn is None or w_key not in bundle.state_dict:
                    continue
                if w_key in bundle.comfy_quant_meta:
                    qkv_mod: nn.Module = QuantizedLinear.from_comfy_quant(
                        bundle.state_dict.pop(w_key),
                        bundle.comfy_quant_meta[w_key],
                        bias=bundle.state_dict.pop(b_key, None),
                        name=f"transformer_blocks.{idx}.attn.to_qkv",
                        group_size=group_size,
                        protect_audio_tokens=protect_audio_tokens,
                    )
                else:
                    w_t = bundle.state_dict.pop(w_key).to(dtype=torch_dtype, device="cpu")
                    b_t = bundle.state_dict.pop(b_key, None)
                    qkv_lin = nn.Linear(w_t.shape[1], w_t.shape[0], bias=(b_t is not None), device="meta")
                    qkv_lin.weight = nn.Parameter(w_t, requires_grad=False)
                    if b_t is not None:
                        qkv_lin.bias = nn.Parameter(b_t.to(dtype=torch_dtype, device="cpu"), requires_grad=False)
                    qkv_mod = qkv_lin
                attn.to_qkv = qkv_mod
                attn.fused_projections = True
                for split_attr in ("to_q", "to_k", "to_v"):
                    if hasattr(attn, split_attr):
                        delattr(attn, split_attr)

        def _install_quant_modules(parent: nn.Module, prefix: str) -> None:
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                w_key = f"{full_name}.weight"
                b_key = f"{full_name}.bias"
                if isinstance(child, nn.Linear) and w_key in bundle.comfy_quant_meta:
                    q_mod = QuantizedLinear.from_comfy_quant(
                        bundle.state_dict.pop(w_key),
                        bundle.comfy_quant_meta[w_key],
                        bias=bundle.state_dict.pop(b_key, None),
                        name=full_name,
                        group_size=group_size,
                        protect_audio_tokens=protect_audio_tokens,
                    )
                    setattr(parent, child_name, q_mod)
                else:
                    _install_quant_modules(child, full_name)

        _install_quant_modules(model, "")

        # Attach AdalnTableModulation (handles both full-width AND low-rank (T, r) tables + norm_out.linear)
        per_block_keys = [
            f"transformer_blocks.{i}.adaln_t_table" for i in range(len(model.transformer_blocks))
        ]
        if bundle.adaln_t_table is not None:
            self.attach_adaln_t_table(
                model,
                bundle.adaln_t_table,
                t_grid=bundle.t_grid,
                norm_out_table=bundle.config.get("_norm_out_table"),
                table_dtype=torch_dtype,
                state_dict=bundle.state_dict,
            )
        elif all(k in bundle.state_dict for k in per_block_keys):
            stacked_tbl = torch.stack([bundle.state_dict.pop(k) for k in per_block_keys], dim=0)
            self.attach_adaln_t_table(
                model,
                stacked_tbl,
                t_grid=bundle.t_grid,
                norm_out_table=bundle.config.get("_norm_out_table"),
                table_dtype=torch_dtype,
                state_dict=bundle.state_dict,
            )

        # Materialize remaining non-quantized parameters (norms, embeddings, heads) onto CPU
        keep_fp32 = MINIMAX_H3_KEEP_IN_FP32_PATTERNS
        for name, param in list(model.named_parameters()):
            if param.device.type != "meta":
                continue
            target_dt = torch.float32 if any(pat in name for pat in keep_fp32) else torch_dtype
            if name in bundle.state_dict:
                tensor = bundle.state_dict.pop(name).to(dtype=target_dt, device="cpu")
            else:
                tensor = torch.zeros(param.shape, dtype=target_dt, device="cpu")
            parts = name.split(".")
            sub = model
            for part in parts[:-1]:
                sub = getattr(sub, part)
            setattr(sub, parts[-1], nn.Parameter(tensor, requires_grad=False))

        if hasattr(model, "rope"):
            from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3RotaryPosEmbed

            model.rope = MiniMaxH3RotaryPosEmbed(
                rope_freq_dim=model_cfg["rope_freq_dim"],
                rope_theta=model_cfg["rope_theta"],
            )

        attach_token_tags_hook(model)
        if restore_protected_from_bf16 is not None:
            self._restore_protected_from_bf16(
                model,
                restore_protected_from_bf16,
                qkv_layout=bundle.qkv_layout,
                torch_dtype=torch_dtype,
            )
        model.to(device=device)
        return model, bundle

    @staticmethod
    def extract_fl2va_ref2va_delta(
        fl2va_sd: dict[str, torch.Tensor],
        ref2va_sd: dict[str, torch.Tensor],
    ) -> dict[str, Any]:
        """Verify shared-trunk similarity between `FL2VA` and `Ref2VA` and isolate AdaLN delta."""
        adaln_markers = ("adaln_proj", "adaln_t_table", "time_embedder", "norm_out.linear")
        delta_state: dict[str, torch.Tensor] = {}
        trunk_diffs: list[float] = []
        max_trunk_rel_l2 = 0.0
        common_trunk_keys = 0

        all_keys = set(fl2va_sd.keys()) | set(ref2va_sd.keys())
        for k in sorted(all_keys):
            is_adaln = any(m in k for m in adaln_markers)
            if is_adaln:
                if k in ref2va_sd:
                    delta_state[k] = ref2va_sd[k].detach().clone()
                continue
            if k in fl2va_sd and k in ref2va_sd:
                a = fl2va_sd[k].to(torch.float32)
                b = ref2va_sd[k].to(torch.float32)
                if a.shape == b.shape:
                    common_trunk_keys += 1
                    denom = float(a.norm().item())
                    rel_l2 = float((a - b).norm().item()) / max(denom, 1e-8)
                    trunk_diffs.append(rel_l2)
                    if rel_l2 > max_trunk_rel_l2:
                        max_trunk_rel_l2 = rel_l2

        mean_trunk_rel_l2 = sum(trunk_diffs) / max(1, len(trunk_diffs))
        delta_bytes = sum(t.numel() * t.element_size() for t in delta_state.values())
        return {
            "delta_state": delta_state,
            "delta_bytes": delta_bytes,
            "common_trunk_keys": common_trunk_keys,
            "max_trunk_rel_l2": max_trunk_rel_l2,
            "mean_trunk_rel_l2": mean_trunk_rel_l2,
            "trunk_identical_within_1pct": max_trunk_rel_l2 <= 0.01,
        }

    @staticmethod
    def apply_adaln_hotswap(model: nn.Module, delta_state: dict[str, torch.Tensor]) -> nn.Module:
        """Hot-swap AdaLN weights/tables onto a resident shared trunk without reloading trunk weights."""
        if "adaln_t_table" in delta_state:
            t_grid = delta_state.get("adaln_t_grid") or delta_state.get("t_grid")
            UnifiedCheckpointLoader.attach_adaln_t_table(
                model, delta_state["adaln_t_table"], t_grid=t_grid, state_dict=dict(delta_state)
            )
            return model

        model_sd = model.state_dict()
        filtered = {k: v for k, v in delta_state.items() if k in model_sd and model_sd[k].shape == v.shape}
        model.load_state_dict(filtered, strict=False)
        return model
