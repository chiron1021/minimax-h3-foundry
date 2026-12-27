"""Post-Training Quantization (PTQ) Engine for MiniMax-H3.

Supports:
- `bf16`, `pruned_bf16`
- `int8_convrot` (W8A8 with Block-32/256 ConvRot; parses `convrot_groupsize`)
- `fp8_scaled` (E4M3FN with per-channel/tensor scale)
- `w6a8` (genuinely packed 6-bit weights: 4 values -> 3 uint8 bytes = 0.75 B/param)
- `w4a8_convrot` (packed INT4 weight with `g128` / double-quant 16GB budget + FWHT-32)
- `w4a8_fwht32_svd` (packed INT4 + FWHT-32 + SVD low-rank residual branch)
- `nf4` (4-bit NormalFloat codebook with `g128` + double-quantization)

Enforces:
- Strict protection for output/input heads (`proj_out`, `audio_proj_out`, `proj_in`, `audio_proj_in`,
  `time_embedder`, `norm_q`, `norm_k`).
- Strict protection for audio token rows (`token_tags == 2`) via model-level `ContextVar` + forward
  hook (`attach_token_tags_hook`), splitting audio rows out of `torch._int_mm` rather than
  disabling CUDA INT8 acceleration on the whole sequence.
- Memory-safe BF16/FP16 GEMM execution (plus CUDA `torch._int_mm` dispatch), never inflating
  20.1B weights to FP32 during forward passes.
"""

from __future__ import annotations

import importlib.util
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.quant.convrot import (
    apply_convrot,
    compute_modality_aware_smooth_scales,
    convrot_transform_weights,
    fwht_block,
)

SUPPORTED_QUANT_MODES: tuple[str, ...] = (
    "bf16",
    "pruned_bf16",
    "int8_convrot",
    "fp8_scaled",
    "w6a8",
    "w4a8_convrot",
    "w4a8_fwht32_svd",
    "nf4",
)

_AUDIO_SPLIT_CACHE: dict[
    tuple[int, int, int, str],
    tuple[bool, bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, int, int],
] = {}


def _get_cached_audio_split(
    token_tags: torch.Tensor,
    device: torch.device,
) -> tuple[bool, bool, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool, int, int]:
    """Cache `(has_aud, has_na, na_idx, aud_idx, non_aud_mask, aud_mask, is_contig_aud, a0, a1)`."""
    key = (id(token_tags), int(token_tags.data_ptr()), int(token_tags.numel()), str(device))
    cached = _AUDIO_SPLIT_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_AUDIO_SPLIT_CACHE) >= 8:
        _AUDIO_SPLIT_CACHE.clear()
    tags = token_tags.to(device=device)
    aud_mask = tags == 2
    non_aud_mask = ~aud_mask
    aud_idx = torch.nonzero(aud_mask, as_tuple=False).squeeze(-1)
    na_idx = torch.nonzero(non_aud_mask, as_tuple=False).squeeze(-1)
    has_aud = bool(aud_idx.numel() > 0)
    has_na = bool(na_idx.numel() > 0)
    if has_aud:
        a0 = int(aud_idx[0].item())
        a1 = int(aud_idx[-1].item()) + 1
        is_contig_aud = (a1 - a0) == int(aud_idx.numel())
    else:
        a0, a1, is_contig_aud = 0, 0, False
    res = (has_aud, has_na, na_idx, aud_idx, non_aud_mask, aud_mask, is_contig_aud, a0, a1)
    _AUDIO_SPLIT_CACHE[key] = res
    return res

PROTECTED_HEAD_PATTERNS: tuple[str, ...] = (
    "proj_in",
    "audio_proj_in",
    "proj_out",
    "audio_proj_out",
    "time_embedder",
    "adaln_proj",
    "norm_out",
    "norm_q",
    "norm_k",
)

NF4_CODEBOOK: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_NVFP4_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_ACTIVE_TOKEN_TAGS: ContextVar[torch.Tensor | None] = ContextVar("_ACTIVE_TOKEN_TAGS", default=None)


def set_active_token_tags(token_tags: torch.Tensor | None) -> Any:
    """Set active sequence `token_tags` in ContextVar for automatic `QuantizedLinear` modality protection."""
    return _ACTIVE_TOKEN_TAGS.set(token_tags)


def get_active_token_tags() -> torch.Tensor | None:
    """Retrieve currently active sequence `token_tags`, if set."""
    return _ACTIVE_TOKEN_TAGS.get()


@contextmanager
def active_token_tags_context(token_tags: torch.Tensor | None) -> Iterator[None]:
    """Scoped context setting active `token_tags` for all nested `QuantizedLinear` calls."""
    tok = _ACTIVE_TOKEN_TAGS.set(token_tags)
    try:
        yield
    finally:
        _ACTIVE_TOKEN_TAGS.reset(tok)


def attach_token_tags_hook(model: nn.Module) -> nn.Module:
    """Attach forward pre/post hooks on `model` to propagate `token_tags` automatically."""
    prev_pre = getattr(model, "_token_tags_pre_hook", None)
    prev_post = getattr(model, "_token_tags_post_hook", None)
    if prev_pre is not None:
        prev_pre.remove()
    if prev_post is not None:
        prev_post.remove()

    tokens_stack: list[Any] = []

    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        tags = kwargs.get("token_tags")
        if tags is None and len(args) >= 6:
            tags = args[5]
        tokens_stack.append(_ACTIVE_TOKEN_TAGS.set(tags))

    def _post_hook(_mod: nn.Module, _args: tuple[Any, ...], _output: Any) -> None:
        if tokens_stack:
            _ACTIVE_TOKEN_TAGS.reset(tokens_stack.pop())

    model._token_tags_pre_hook = model.register_forward_pre_hook(_pre_hook, with_kwargs=True)  # type: ignore[attr-defined]
    model._token_tags_post_hook = model.register_forward_hook(_post_hook)  # type: ignore[attr-defined]
    return model


def has_triton() -> bool:
    return importlib.util.find_spec("triton") is not None


def has_cu130_kernels() -> bool:
    return importlib.util.find_spec("comfy_kitchen") is not None


def pack_int4_uint8(q_int4: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 4-bit values `[0..15]` (`uint8`) two per byte along the last dim."""
    q = q_int4.to(torch.uint8) & 0x0F
    if q.shape[-1] % 2 != 0:
        q = F.pad(q, (0, 1))
    low = q[..., 0::2]
    high = q[..., 1::2]
    return (low | (high << 4)).contiguous()


def unpack_int4_uint8(packed: torch.Tensor, orig_last_dim: int) -> torch.Tensor:
    """Unpack 2-per-byte `uint8` tensor back to `[0..15]` `uint8` values."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    out = torch.stack([low, high], dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)
    return out[..., :orig_last_dim].contiguous()


def pack_int6_uint8(q_int6: torch.Tensor) -> torch.Tensor:
    """Pack unsigned 6-bit values `[0..63]` (`uint8`) 4 values into 3 `uint8` bytes (6.0 bpw)."""
    q = q_int6.to(torch.uint8) & 0x3F
    pad = (-q.shape[-1]) % 4
    if pad > 0:
        q = F.pad(q, (0, pad))
    v0 = q[..., 0::4]
    v1 = q[..., 1::4]
    v2 = q[..., 2::4]
    v3 = q[..., 3::4]
    b0 = v0 | ((v1 & 0x03) << 6)
    b1 = (v1 >> 2) | ((v2 & 0x0F) << 4)
    b2 = (v2 >> 4) | (v3 << 2)
    return torch.stack([b0, b1, b2], dim=-1).reshape(*q.shape[:-1], (q.shape[-1] // 4) * 3).contiguous()


def unpack_int6_uint8(packed: torch.Tensor, orig_last_dim: int) -> torch.Tensor:
    """Unpack 3-byte-per-4-element `uint8` buffer back to `[0..63]` `uint8` values."""
    groups = packed.shape[-1] // 3
    p = packed.reshape(*packed.shape[:-1], groups, 3)
    b0 = p[..., 0]
    b1 = p[..., 1]
    b2 = p[..., 2]
    v0 = b0 & 0x3F
    v1 = (b0 >> 6) | ((b1 & 0x0F) << 2)
    v2 = (b1 >> 4) | ((b2 & 0x03) << 4)
    v3 = b2 >> 2
    out = torch.stack([v0, v1, v2, v3], dim=-1).reshape(*packed.shape[:-1], groups * 4)
    return out[..., :orig_last_dim].contiguous()


def unswizzle_nvfp4_weight_scale(scale: torch.Tensor) -> torch.Tensor:
    """Unswizzle Comfy/CUTLASS `(M//128, K16//4, 32, 4, 4)` NVFP4 block scales to `(M, K16)`."""
    if scale.ndim != 2:
        return scale
    m_rows, k_blocks = scale.shape
    if m_rows % 128 == 0 and k_blocks >= 4 and k_blocks % 4 == 0:
        return (
            scale.reshape(m_rows // 128, k_blocks // 4, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(m_rows, k_blocks)
            .contiguous()
        )
    return scale


def unpack_w6a8_split_int8(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    """Unpack Comfy-Org `w6a8_int8` (`split_4_2_off`) `[out, in*3/4]` int8 into signed `[-32, 31]`."""
    raw_u8 = packed.view(torch.uint8)
    n4 = in_features // 2
    p4 = raw_u8[..., :n4]
    p2 = raw_u8[..., n4:]
    low4 = torch.stack([p4 & 0x0F, (p4 >> 4) & 0x0F], dim=-1).reshape(*packed.shape[:-1], in_features).to(torch.int16)
    hi2 = torch.stack(
        [p2 & 0x03, (p2 >> 2) & 0x03, (p2 >> 4) & 0x03, (p2 >> 6) & 0x03], dim=-1
    ).reshape(*packed.shape[:-1], in_features).to(torch.int16)
    return (low4 | (hi2 << 4)) - 32


def pack_w6a8_split_int8(q_signed: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `unpack_w6a8_split_int8`: pack signed `[-32, 31]` `[..., in]` into `[..., in*3/4]` int8."""
    in_features = int(q_signed.shape[-1])
    if in_features % 4 != 0:
        raise ValueError(f"w6a8_int8 split pack requires in_features % 4 == 0, got {in_features}")
    u = (q_signed.clamp(-32, 31) + 32).to(torch.uint8)
    low4 = u & 0x0F
    p4 = low4[..., 0::2] | (low4[..., 1::2] << 4)
    hi2 = (u >> 4) & 0x03
    p2 = hi2[..., 0::4] | (hi2[..., 1::4] << 2) | (hi2[..., 2::4] << 4) | (hi2[..., 3::4] << 6)
    return torch.cat([p4, p2], dim=-1).view(torch.int8).contiguous()


@dataclass
class QuantConfig:
    """Unified quantization configuration across PTQ & 16GB/24GB deployment tiers."""

    mode: str = "int8_convrot"
    group_size: int = 128
    double_quant: bool = True
    rotation_block_size: int = 32
    convrot_kind: str = "sylvester"
    svd_rank: int = 32
    protect_audio_tokens: bool = True
    protect_output_heads: bool = True
    modality_weights: tuple[float, float, float] = (0.45, 0.20, 0.35)
    prefer_triton_fallback: bool = True
    use_triton_w6a8: bool = False

    def __post_init__(self) -> None:
        if self.mode not in SUPPORTED_QUANT_MODES:
            raise ValueError(
                f"Unsupported quant mode {self.mode!r}; supported: {SUPPORTED_QUANT_MODES}"
            )
        if self.group_size < 16 or (self.group_size & (self.group_size - 1)) != 0:
            raise ValueError(f"group_size must be a power of 2 >= 16, got {self.group_size}")


def _quantize_groupwise_asymmetric(
    w: torch.Tensor,
    bits: int,
    group_size: int,
    double_quant: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Asymmetric group-wise integer quantization returning `(q_int, scale, w_min, super_scale)`."""
    out_f, in_f = w.shape
    pad = (-in_f) % group_size
    w_fp32 = F.pad(w.to(torch.float32), (0, pad)) if pad > 0 else w.to(torch.float32)
    num_groups = w_fp32.shape[1] // group_size
    wg = w_fp32.view(out_f, num_groups, group_size)

    w_min = wg.amin(dim=-1)
    w_max = wg.amax(dim=-1)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp(min=1e-8)
    q = torch.clamp(torch.round((wg - w_min.unsqueeze(-1)) / scale.unsqueeze(-1)), 0, qmax)

    super_scale: torch.Tensor | None = None
    if double_quant:
        s_max = scale.amax(dim=-1, keepdim=True).clamp(min=1e-8)
        super_scale = (s_max / 255.0).squeeze(-1)
        scale_q = torch.clamp(torch.round(scale / s_max * 255.0), 1, 255).to(torch.uint8)
        scale_out = scale_q
    else:
        scale_out = scale.to(torch.float16)

    return q.reshape(out_f, -1)[:, :in_f].contiguous(), scale_out, w_min.to(torch.float16), super_scale


def _dequantize_groupwise_asymmetric(
    q_vals: torch.Tensor,
    scale: torch.Tensor,
    w_min: torch.Tensor,
    super_scale: torch.Tensor | None,
    group_size: int,
    in_features: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    out_f = q_vals.shape[0]
    pad = (-in_features) % group_size
    qf = F.pad(q_vals.to(dtype), (0, pad)) if pad > 0 else q_vals.to(dtype)
    qg = qf.view(out_f, -1, group_size)

    if super_scale is not None:
        s_eff = scale.to(dtype) * super_scale.to(dtype).unsqueeze(-1)
    else:
        s_eff = scale.to(dtype)

    w_deq = qg * s_eff.unsqueeze(-1) + w_min.to(dtype).unsqueeze(-1)
    return w_deq.reshape(out_f, -1)[:, :in_features]


def _quantize_nf4(
    w: torch.Tensor,
    group_size: int,
    double_quant: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """NF4 codebook quantization with `group_size` and optional double-quantization."""
    out_f, in_f = w.shape
    pad = (-in_f) % group_size
    w_fp32 = F.pad(w.to(torch.float32), (0, pad)) if pad > 0 else w.to(torch.float32)
    wg = w_fp32.view(out_f, -1, group_size)

    absmax = wg.abs().amax(dim=-1).clamp(min=1e-8)
    normed = wg / absmax.unsqueeze(-1)
    codebook = torch.tensor(NF4_CODEBOOK, dtype=torch.float32, device=w.device)
    idx = (normed.unsqueeze(-1) - codebook).abs().argmin(dim=-1).to(torch.uint8)
    packed = pack_int4_uint8(idx.reshape(out_f, -1)[:, :in_f])

    super_scale: torch.Tensor | None = None
    if double_quant:
        s_max = absmax.amax(dim=-1, keepdim=True).clamp(min=1e-8)
        super_scale = (s_max / 255.0).squeeze(-1)
        scale_out = torch.clamp(torch.round(absmax / s_max * 255.0), 1, 255).to(torch.uint8)
    else:
        scale_out = absmax.to(torch.float16)

    return packed, scale_out, super_scale


def _quantize_activations_modality_aware(
    x: torch.Tensor,
    token_tags: torch.Tensor | None,
    *,
    protect_audio_tokens: bool,
    bits: int = 8,
) -> torch.Tensor:
    """Dynamic per-modality activation quantization protecting `token_tags == 2` audio rows."""
    if x.ndim < 2:
        return x
    qmax = float((1 << (bits - 1)) - 1)  # 127 for INT8

    if token_tags is None or x.shape[-2] != token_tags.numel():
        amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = amax / qmax
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale

    tags = token_tags.to(device=x.device)
    out = torch.empty_like(x)
    for tag_val in (0, 1, 2):
        mask = tags == tag_val
        if not bool(mask.any()):
            continue
        x_slice = x[..., mask, :]
        if tag_val == 2 and protect_audio_tokens:
            out[..., mask, :] = x_slice
            continue
        amax = x_slice.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = amax / qmax
        out[..., mask, :] = torch.clamp(torch.round(x_slice / scale), -qmax, qmax) * scale
    return out


class QuantizedLinear(nn.Module):
    """Unified quantized linear layer with ConvRot/FWHT, Comfy-Org loading, and audio protection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        cfg: QuantConfig,
        *,
        bias: bool = False,
        name: str = "",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.cfg = cfg
        self.layer_name = name
        self.mode = cfg.mode
        self.backend_path = (
            "cu130"
            if has_cu130_kernels()
            else ("triton_fallback" if has_triton() else "pytorch_fallback")
        )
        self._use_rotation = cfg.mode in ("int8_convrot", "w4a8_convrot", "w4a8_fwht32_svd") and (
            in_features % cfg.rotation_block_size == 0
        )

        self.register_buffer("smooth_scales", torch.ones(in_features, dtype=torch.float32), persistent=True)
        self.register_buffer("pre_quant_scale", torch.empty(0, dtype=torch.float32), persistent=True)
        self.register_buffer("qweight", torch.empty(0, dtype=torch.uint8), persistent=True)
        self.register_buffer("w_scale", torch.empty(0, dtype=torch.float16), persistent=True)
        self.register_buffer("w_s_rel", torch.empty(0, dtype=torch.float16), persistent=True)
        self.register_buffer("w4p2_shifts", torch.empty(0, dtype=torch.uint8), persistent=True)
        self.register_buffer("w_min", torch.empty(0, dtype=torch.float16), persistent=True)
        self.register_buffer("super_scale", torch.empty(0, dtype=torch.float32), persistent=True)
        self.register_buffer("input_scale", torch.empty(0, dtype=torch.float32), persistent=True)
        self.register_buffer("lora_u", torch.empty(0, dtype=torch.float16), persistent=True)
        self.register_buffer("lora_v", torch.empty(0, dtype=torch.float16), persistent=True)
        self.register_buffer("as_svd_u", torch.empty(0, dtype=torch.bfloat16), persistent=True)
        self.register_buffer("as_svd_v", torch.empty(0, dtype=torch.bfloat16), persistent=True)
        self.register_buffer("lora_a_buf", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("lora_b_buf", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        self._lora_buf_scale: float = 0.0
        self._lora_block_diag_3: bool = False
        self._w6a8_repacked: bool = False
        self._w4p2_group_size: int = 128
        self._lora_adapters: list[tuple[torch.Tensor, torch.Tensor, float]] = []

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    @classmethod
    @torch.no_grad()
    def from_comfy_quant(
        cls,
        weight: torch.Tensor,
        meta: Any,
        *,
        bias: torch.Tensor | None = None,
        name: str = "",
        group_size: int = 128,
        rotation_block_size: int = 32,
        protect_audio_tokens: bool = True,
    ) -> "QuantizedLinear":
        """Instantiate `QuantizedLinear` directly from pre-quantized `Comfy-Org` weights & scales.

        Handles:
        - `int8_convrot` / `int8_tensorwise` (`convrot_groupsize=256`, 1D-squeezed `(out,)` scale)
        - `w6a8_int8` (`I8 [out, in*3/4]` split 4+2 packed + `weight_s_channel` + `weight_s_rel`)
        - `nvfp4_awq` / `nvfp4` (packed `U8 [out, in/2]` + `weight_scale` + `weight_scale_2` + `pre_quant_scale`)
        - `fp8_scaled`
        """
        raw_fmt = str(getattr(meta, "format", "int8_convrot"))
        extra = getattr(meta, "extra", None)
        is_convrot = (
            getattr(meta, "convrot", None)
            if getattr(meta, "convrot", None) is not None
            else (
                extra.get("convrot", "convrot" in raw_fmt)
                if isinstance(extra, dict)
                else ("convrot" in raw_fmt)
            )
        )

        if raw_fmt == "w6a8_int8":
            mapped_mode = "w6a8"
        elif raw_fmt == "int8_tensorwise":
            mapped_mode = "int8_convrot"
        elif raw_fmt in ("nvfp4_awq", "nvfp4"):
            mapped_mode = "w4a8_convrot"
        elif raw_fmt in SUPPORTED_QUANT_MODES:
            mapped_mode = raw_fmt
        else:
            mapped_mode = "fp8_scaled"

        convrot_gs = getattr(meta, "convrot_groupsize", None)
        if convrot_gs is None and isinstance(extra, dict):
            convrot_gs = extra.get("convrot_groupsize")

        eff_rot_bs = int(convrot_gs or rotation_block_size)
        eff_gs = int(getattr(meta, "group_size", None) or (32 if raw_fmt == "w6a8_int8" else group_size))
        convrot_kind = getattr(meta, "convrot_kind", None) or "b4_kronecker"

        if raw_fmt in ("nvfp4_awq", "nvfp4") and weight.dtype == torch.uint8:
            in_f = weight.shape[1] * 2
        elif raw_fmt == "w6a8_int8":
            in_f = (weight.shape[1] * 4) // 3
        else:
            in_f = weight.shape[1]
        out_f = weight.shape[0]

        cfg = QuantConfig(
            mode=mapped_mode,
            group_size=eff_gs,
            double_quant=getattr(meta, "weight_scale_2", None) is not None,
            rotation_block_size=eff_rot_bs,
            convrot_kind=str(convrot_kind),
            protect_audio_tokens=protect_audio_tokens,
        )
        layer = cls(in_f, out_f, cfg, bias=bias is not None, name=name)
        layer._comfy_raw_format = "nvfp4_awq" if raw_fmt in ("nvfp4_awq", "nvfp4") else raw_fmt
        layer._use_rotation = bool(is_convrot) and (in_f % eff_rot_bs == 0)

        layer.qweight = weight.detach().contiguous()
        pqs = getattr(meta, "pre_quant_scale", None)
        if isinstance(pqs, torch.Tensor):
            layer.pre_quant_scale = pqs.detach().contiguous()

        ws_ch = getattr(meta, "weight_s_channel", None)
        ws_rel = getattr(meta, "weight_s_rel", None)
        ws = ws_ch if ws_ch is not None else getattr(meta, "weight_scale", None)
        if ws is not None:
            if isinstance(ws, torch.Tensor):
                ws_t = ws.detach()
                if ws_t.ndim == 2 and ws_t.shape[1] == 1:
                    ws_t = ws_t.squeeze(-1)
                if raw_fmt in ("nvfp4_awq", "nvfp4"):
                    ws_t = unswizzle_nvfp4_weight_scale(ws_t)
                layer.w_scale = ws_t.contiguous()
            else:
                layer.w_scale = torch.tensor([float(ws)], dtype=torch.float32)
        if isinstance(ws_rel, torch.Tensor):
            layer.w_s_rel = ws_rel.detach().contiguous()

        ws2 = getattr(meta, "weight_scale_2", None)
        if ws2 is not None:
            layer.super_scale = (
                ws2.detach().contiguous()
                if isinstance(ws2, torch.Tensor)
                else torch.tensor([float(ws2)], dtype=torch.float32)
            )
        inp_s = getattr(meta, "input_scale", None)
        if inp_s is not None:
            layer.input_scale = (
                inp_s.detach().contiguous()
                if isinstance(inp_s, torch.Tensor)
                else torch.tensor([float(inp_s)], dtype=torch.float32)
            )
        if bias is not None:
            layer.bias = nn.Parameter(bias.detach().clone())
        return layer

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        cfg: QuantConfig,
        *,
        act_stats: dict[int, torch.Tensor] | None = None,
        name: str = "",
    ) -> "QuantizedLinear":
        layer = cls(
            linear.in_features,
            linear.out_features,
            cfg,
            bias=linear.bias is not None,
            name=name,
        )
        if linear.bias is not None:
            layer.bias = nn.Parameter(linear.bias.detach().clone())

        w = linear.weight.detach()
        mod_w = {0: cfg.modality_weights[0], 1: cfg.modality_weights[1], 2: cfg.modality_weights[2]}
        use_rot = (
            cfg.mode in ("int8_convrot", "w4a8_convrot", "w4a8_fwht32_svd")
            and (w.shape[1] % cfg.rotation_block_size == 0)
        )
        if use_rot:
            scales = (
                compute_modality_aware_smooth_scales(act_stats, w, modality_weights=mod_w)
                if act_stats
                else torch.ones(w.shape[1], dtype=torch.float32, device=w.device)
            )
            w_eff, scales = convrot_transform_weights(
                w,
                block_size=cfg.rotation_block_size,
                smooth_scales=scales,
                kind=cfg.convrot_kind,
            )
            layer.smooth_scales = scales.cpu()
        else:
            w_eff = w
            layer.smooth_scales = torch.ones(w.shape[1], dtype=torch.float32)

        layer._use_rotation = use_rot

        if cfg.mode == "int8_convrot":
            w_f = w_eff.to(torch.float32)
            row_max = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            s = row_max / 127.0
            q = torch.clamp(torch.round(w_f / s), -127, 127).to(torch.int8)
            layer.qweight = q.cpu()
            layer.w_scale = s.squeeze(-1).to(torch.float16).cpu()

        elif cfg.mode == "fp8_scaled":
            w_f = w_eff.to(torch.float32)
            fp8_max = 448.0
            row_max = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            s = row_max / fp8_max
            fp8_dtype = getattr(torch, "float8_e4m3fn", torch.float16)
            layer.qweight = (w_f / s).to(fp8_dtype).cpu()
            layer.w_scale = s.squeeze(-1).to(torch.float32).cpu()

        elif cfg.mode == "w6a8":
            q_vals, s, w_min, sup = _quantize_groupwise_asymmetric(
                w_eff, bits=6, group_size=cfg.group_size, double_quant=cfg.double_quant
            )
            layer.qweight = pack_int6_uint8(q_vals).cpu()
            layer.w_scale = s.cpu()
            layer.w_min = w_min.cpu()
            if sup is not None:
                layer.super_scale = sup.cpu()

        elif cfg.mode in ("w4a8_convrot", "w4a8_fwht32_svd"):
            q_vals, s, w_min, sup = _quantize_groupwise_asymmetric(
                w_eff, bits=4, group_size=cfg.group_size, double_quant=cfg.double_quant
            )
            layer.qweight = pack_int4_uint8(q_vals).cpu()
            layer.w_scale = s.cpu()
            layer.w_min = w_min.cpu()
            if sup is not None:
                layer.super_scale = sup.cpu()

            if cfg.mode == "w4a8_fwht32_svd" and cfg.svd_rank > 0:
                w_deq = _dequantize_groupwise_asymmetric(
                    q_vals, s, w_min, sup, cfg.group_size, w_eff.shape[1], dtype=torch.float32
                )
                residual = (w_eff.to(torch.float32) - w_deq).cpu()
                r = min(cfg.svd_rank, residual.shape[0], residual.shape[1])
                u, sv, vh = torch.linalg.svd(residual, full_matrices=False)
                sqrt_s = torch.sqrt(sv[:r].clamp(min=0.0))
                layer.lora_u = (u[:, :r] * sqrt_s.unsqueeze(0)).to(torch.float16).contiguous()
                layer.lora_v = (sqrt_s.unsqueeze(1) * vh[:r, :]).to(torch.float16).contiguous()

        elif cfg.mode == "nf4":
            packed, s, sup = _quantize_nf4(w_eff, group_size=cfg.group_size, double_quant=cfg.double_quant)
            layer.qweight = packed.cpu()
            layer.w_scale = s.cpu()
            if sup is not None:
                layer.super_scale = sup.cpu()

        return layer

    def _apply_scale_broadcast(self, w: torch.Tensor, s: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        s_cast = s.to(device=w.device, dtype=dtype)
        if s_cast.ndim == 0 or s_cast.numel() == 1:
            return w * s_cast
        if s_cast.ndim == 1 and s_cast.shape[0] == w.shape[0]:
            return w * s_cast.unsqueeze(-1)
        if s_cast.ndim == 2 and s_cast.shape[0] == w.shape[0] and s_cast.shape[1] != w.shape[1]:
            if s_cast.shape[1] == 1:
                return w * s_cast
            gs = max(1, w.shape[1] // s_cast.shape[1])
            if gs * s_cast.shape[1] == w.shape[1]:
                return (w.view(w.shape[0], s_cast.shape[1], gs) * s_cast.unsqueeze(-1)).reshape_as(w)
        return w * s_cast

    def dequantize_weight(self, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        dev = self.qweight.device
        raw_fmt = getattr(self, "_comfy_raw_format", None)
        if raw_fmt == "nvfp4_awq" and self.qweight.dtype == torch.uint8:
            lut = torch.tensor(_NVFP4_E2M1_LUT, dtype=dtype, device=dev)
            w = torch.empty((self.out_features, self.in_features), dtype=dtype, device=dev)
            w[:, 0::2] = lut[((self.qweight >> 4) & 0x0F).to(torch.int32)]
            w[:, 1::2] = lut[(self.qweight & 0x0F).to(torch.int32)]
            if self.w_scale.numel() > 0:
                w = self._apply_scale_broadcast(w, self.w_scale, dtype)
            if self.super_scale.numel() > 0:
                w = w * self.super_scale.to(device=dev, dtype=dtype)
            return w

        if raw_fmt == "w6a8_int8":
            if getattr(self, "_w6a8_repacked", False):
                from minimax_h3_foundry.quant.triton_w6a8 import unpack_w6a8_repacked_group32

                q_signed = unpack_w6a8_repacked_group32(self.qweight, self.in_features).to(dtype)
                s_rel_nr = self.w_s_rel.t().to(device=dev, dtype=dtype) if self.w_s_rel.numel() > 0 else None
            else:
                q_signed = unpack_w6a8_split_int8(self.qweight, self.in_features).to(dtype)
                s_rel_nr = self.w_s_rel.to(device=dev, dtype=dtype) if self.w_s_rel.numel() > 0 else None
            s_ch = self.w_scale.to(device=dev, dtype=dtype).view(self.out_features, 1)
            if s_rel_nr is not None:
                gs = max(1, self.in_features // s_rel_nr.shape[1])
                scale_full = (s_ch * s_rel_nr).repeat_interleave(gs, dim=1)[:, : self.in_features]
            else:
                scale_full = s_ch
            return q_signed * scale_full

        if raw_fmt == "w4p2_int8":
            from minimax_h3_foundry.quant.triton_w4p2 import triton_unpack_w4p2_to_int8

            w_i8 = triton_unpack_w4p2_to_int8(
                self.qweight, self.w4p2_shifts, group_size=int(getattr(self, "_w4p2_group_size", 128))
            )
            w = w_i8.to(dtype)
            if self.w_scale.numel() > 0:
                w = self._apply_scale_broadcast(w, self.w_scale, dtype)
            return w

        if self.mode in ("int8_convrot", "fp8_scaled"):
            w = self.qweight.to(dtype)
            if self.w_scale.numel() > 0:
                w = self._apply_scale_broadcast(w, self.w_scale, dtype)
            return w
        if self.mode == "w6a8":
            if self.w_min.numel() == 0:
                w = self.qweight.to(dtype)
                return self._apply_scale_broadcast(w, self.w_scale, dtype) if self.w_scale.numel() > 0 else w
            unpacked = unpack_int6_uint8(self.qweight, self.in_features)
            sup = self.super_scale if self.super_scale.numel() > 0 else None
            return _dequantize_groupwise_asymmetric(
                unpacked, self.w_scale, self.w_min, sup, self.cfg.group_size, self.in_features, dtype=dtype
            )
        if self.mode in ("w4a8_convrot", "w4a8_fwht32_svd"):
            unpacked = unpack_int4_uint8(self.qweight, self.in_features)
            sup = self.super_scale if self.super_scale.numel() > 0 else None
            w = _dequantize_groupwise_asymmetric(
                unpacked, self.w_scale, self.w_min, sup, self.cfg.group_size, self.in_features, dtype=dtype
            )
            if self.mode == "w4a8_fwht32_svd" and self.lora_u.numel() > 0:
                w = w + self.lora_u.to(dtype) @ self.lora_v.to(dtype)
            return w
        if self.mode == "nf4":
            idx = unpack_int4_uint8(self.qweight, self.in_features).to(torch.int32)
            pad = (-self.in_features) % self.cfg.group_size
            if pad > 0:
                idx = F.pad(idx, (0, pad))
            idx_g = idx.view(self.out_features, -1, self.cfg.group_size)
            codebook = torch.tensor(NF4_CODEBOOK, dtype=dtype, device=dev)
            vals = codebook[idx_g]
            if self.super_scale.numel() > 0:
                s = self.w_scale.to(dtype) * self.super_scale.to(dtype).unsqueeze(-1)
            else:
                s = self.w_scale.to(dtype)
            return (vals * s.unsqueeze(-1)).reshape(self.out_features, -1)[:, : self.in_features]
        raise RuntimeError(f"Unexpected mode {self.mode!r}")

    @torch.no_grad()
    def convert_to_w4p2_inplace(self, *, group_size: int = 128, mse_search: bool = True) -> None:
        """PROP-31 (Fix 31-1): Convert an `int8_convrot` layer in-place to `w4p2_int8` (0.51 B/param)."""
        if self.qweight.dtype != torch.int8 or self.in_features % group_size != 0:
            return
        from minimax_h3_foundry.quant.triton_w4p2 import pack_w4p2_int8

        dev = self.qweight.device
        out_f, in_f = int(self.out_features), int(self.in_features)
        n_groups = in_f // group_size
        q4_u8 = torch.empty((out_f, in_f // 2), dtype=torch.uint8, device=dev)
        shifts_u8 = torch.empty((out_f, n_groups), dtype=torch.uint8, device=dev)
        s_row = torch.empty((out_f,), dtype=torch.float32, device=dev)
        is_row_scale = self.w_scale.numel() == out_f
        is_scalar_scale = self.w_scale.numel() == 1
        sc_f = self.w_scale.float()
        step = 4096
        for r0 in range(0, out_f, step):
            r1 = min(out_f, r0 + step)
            wf = self.qweight[r0:r1].float()
            if is_row_scale:
                wf.mul_(sc_f[r0:r1].view(-1, 1))
            elif is_scalar_scale:
                wf.mul_(sc_f.view(1, 1))
            q_c, sh_c, s_c = pack_w4p2_int8(wf, group_size=group_size, mse_search=mse_search, row_chunk=step)
            q4_u8[r0:r1] = q_c
            shifts_u8[r0:r1] = sh_c
            s_row[r0:r1] = s_c
        self.qweight = q4_u8
        self.w4p2_shifts = shifts_u8
        self.w_scale = s_row
        self._comfy_raw_format = "w4p2_int8"
        self._w4p2_group_size = int(group_size)

    def _get_int8_weight_view(self, device: torch.device) -> torch.Tensor:
        if getattr(self, "_comfy_raw_format", None) == "w4p2_int8":
            from minimax_h3_foundry.quant.triton_w4p2 import triton_unpack_w4p2_to_int8

            # PROP-33B (Fix 33-3): 2-slot ping-pong owner-cached scratch (slot 0 = fc1/qkv/out, slot 1 = fc2)
            # eliminates ~32 redundant unpacks/block across chunked FFN & 4-quarter QKV!
            slot = 1 if self.in_features > self.out_features else 0
            qw = self.qweight if self.qweight.device == device else self.qweight.to(device=device, non_blocking=True)
            sh = self.w4p2_shifts if self.w4p2_shifts.device == device else self.w4p2_shifts.to(device=device, non_blocking=True)
            return triton_unpack_w4p2_to_int8(
                qw,
                sh,
                group_size=int(getattr(self, "_w4p2_group_size", 128)),
                slot=slot,
                use_owner_cache=(self.qweight.device == device),
            )
        return self.qweight

    def _cuda_int8_mm_2d(
        self,
        x_2d: torch.Tensor,
        out_dtype: torch.dtype,
        *,
        out_buf: torch.Tensor | None = None,
        row_indices: torch.Tensor | None = None,
        fuse_b4: bool = False,
    ) -> torch.Tensor:
        m = int(x_2d.shape[0])
        out = out_buf if out_buf is not None else torch.empty((m, self.out_features), dtype=out_dtype, device=x_2d.device)
        if m == 0:
            return out

        from minimax_h3_foundry.quant.triton_int8_epilogue import (
            HAS_TRITON as _HAS_TRITON_EPILOGUE,
            triton_dynamic_row_quant_int8,
            triton_fused_b4_quant_int8,
            triton_int32_rescale_epilogue,
        )

        w_t = self._get_int8_weight_view(x_2d.device).t()
        chunk_m = 4096

        if _HAS_TRITON_EPILOGUE and x_2d.is_cuda:
            ws_f = self.w_scale.to(device=x_2d.device, dtype=torch.float32)
            if ws_f.ndim == 2 and ws_f.shape[1] == 1:
                ws_f = ws_f.squeeze(-1)
            bias_f = self.bias.to(device=x_2d.device, dtype=torch.float32) if self.bias is not None else None
            use_fused_b4 = fuse_b4 and (self.in_features % 256 == 0)
            for start in range(0, m, chunk_m):
                end = min(start + chunk_m, m)
                cm = end - start
                if use_fused_b4:
                    x_int8, x_scale = triton_fused_b4_quant_int8(x_2d[start:end])
                else:
                    x_int8, x_scale = triton_dynamic_row_quant_int8(x_2d[start:end])
                acc_i32 = torch._int_mm(x_int8, w_t)
                del x_int8
                if row_indices is not None:
                    triton_int32_rescale_epilogue(
                        acc_i32, x_scale, ws_f, bias_f, out, cm, row_indices=row_indices[start:end]
                    )
                else:
                    triton_int32_rescale_epilogue(
                        acc_i32, x_scale, ws_f, bias_f, out[start:end], cm, row_indices=None
                    )
                del acc_i32, x_scale
            return out

        ws = self.w_scale.to(device=x_2d.device, dtype=out_dtype)
        if ws.ndim == 2 and ws.shape[1] == 1:
            ws = ws.squeeze(-1)
        ws_row = ws.unsqueeze(0) if ws.numel() == self.out_features else ws.view(1, 1)
        bias_cast = self.bias.to(device=x_2d.device, dtype=out_dtype) if self.bias is not None else None

        # Process in 4096-row chunks so INT32 accumulator stays <= 224 MiB even on 28672-wide FFN
        # while keeping RTX 4090 INT8 Tensor Cores 100% compute-saturated and avoiding duplicate 2 GiB out buffers.
        for start in range(0, m, chunk_m):
            end = min(start + chunk_m, m)
            x_c = x_2d[start:end]
            cm = end - start
            pad_m = (-cm) % 8
            x_pad = F.pad(x_c, (0, 0, 0, pad_m)) if pad_m > 0 else x_c
            if x_pad.shape[0] <= 16:
                x_pad = F.pad(x_pad, (0, 0, 0, 24 - x_pad.shape[0]))
            amax = x_pad.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
            x_scale = amax / 127.0
            x_int8 = torch.clamp(torch.round(x_pad / x_scale), -127, 127).to(torch.int8)
            acc_i32 = torch._int_mm(x_int8, w_t)
            c_out = acc_i32[:cm].to(out_dtype)
            del acc_i32, x_int8
            c_out.mul_(x_scale[:cm].to(out_dtype))
            c_out.mul_(ws_row)
            if bias_cast is not None:
                c_out.add_(bias_cast)
            if row_indices is not None:
                out.index_copy_(0, row_indices[start:end], c_out)
            else:
                out[start:end] = c_out
            del c_out
        return out

    def _try_cuda_int8_mm(
        self,
        x_rot: torch.Tensor,
        token_tags: torch.Tensor | None,
        *,
        fuse_b4: bool = False,
        apply_as_svd: bool = False,
    ) -> torch.Tensor | None:
        """Fast CUDA `torch._int_mm` path for `int8_convrot` splitting out protected audio rows.

        When `fuse_b4=True`, `x_rot` is UNROTATED; non-audio rows fuse `B4^{⊗4} + INT8 quant`
        in registers inside Triton (eliminating the full `387 MiB` `x_rot` buffer!), while the
        tiny `~414` audio rows are rotated once for exact Split-INT8 + `AS-SVD`.
        """
        is_w4p2 = getattr(self, "_comfy_raw_format", None) == "w4p2_int8"
        if (
            not x_rot.is_cuda
            or getattr(self, "_comfy_raw_format", None) == "w6a8_int8"
            or (not is_w4p2 and self.qweight.dtype != torch.int8)
            or not hasattr(torch, "_int_mm")
            or x_rot.ndim < 2
            or (self.in_features % 8 != 0)
            or (self.out_features % 8 != 0)
        ):
            return None

        ws = self.w_scale
        if ws.numel() not in (1, self.out_features):
            return None

        compute_dtype = x_rot.dtype if x_rot.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        has_audio_split = (
            token_tags is not None
            and self.cfg.protect_audio_tokens
            and x_rot.shape[-2] == token_tags.numel()
        )
        if not has_audio_split:
            x_2d = x_rot.reshape(-1, self.in_features)
            if x_2d.shape[0] <= 16:
                return None
            return (
                self._cuda_int8_mm_2d(x_2d, compute_dtype, fuse_b4=fuse_b4)
                .reshape(*x_rot.shape[:-1], self.out_features)
                .to(x_rot.dtype)
            )

        # Isolate protected audio rows (`token_tags == 2`) while running 98.75% of tokens via _int_mm
        split = _get_cached_audio_split(token_tags, x_rot.device)
        if not split[0]:
            x_2d = x_rot.reshape(-1, self.in_features)
            if x_2d.shape[0] <= 16:
                return None
            return (
                self._cuda_int8_mm_2d(x_2d, compute_dtype, fuse_b4=fuse_b4)
                .reshape(*x_rot.shape[:-1], self.out_features)
                .to(x_rot.dtype)
            )

        _has_aud, has_na, na_idx, aud_idx, non_aud_mask, aud_mask, is_contig_aud, a0, a1 = split
        out = x_rot.new_empty((*x_rot.shape[:-1], self.out_features), dtype=compute_dtype)

        def _aud_mm(x_aud_raw: torch.Tensor) -> torch.Tensor:
            x_aud_b = (
                apply_convrot(x_aud_raw, block_size=self.cfg.rotation_block_size, kind=self.cfg.convrot_kind)
                if fuse_b4
                else x_aud_raw
            )
            y_aud = self._cuda_split_int8_audio_mm(x_aud_b, compute_dtype)
            if apply_as_svd and self.as_svd_u.numel() > 0:
                u = self.as_svd_u.to(device=y_aud.device, dtype=compute_dtype)
                v = self.as_svd_v.to(device=y_aud.device, dtype=compute_dtype)
                y_aud = (y_aud.to(compute_dtype) + F.linear(F.linear(x_aud_b.to(compute_dtype), v), u)).to(compute_dtype)
            return y_aud

        # PROP-15 Part B: Zero-copy contiguous slicing when audio forms a single span [a0:a1) (standard MiniMax-H3)
        if x_rot.ndim == 3 and x_rot.shape[0] == 1 and is_contig_aud:
            s_tot = int(x_rot.shape[1])
            if a0 > 0:
                self._cuda_int8_mm_2d(x_rot[0, :a0], compute_dtype, out_buf=out[0, :a0], fuse_b4=fuse_b4)
            if a1 < s_tot:
                self._cuda_int8_mm_2d(x_rot[0, a1:], compute_dtype, out_buf=out[0, a1:], fuse_b4=fuse_b4)
            out[0, a0:a1] = _aud_mm(x_rot[0, a0:a1])
            return out.to(x_rot.dtype)

        if has_na:
            if x_rot.ndim == 3 and x_rot.shape[0] == 1:
                x_na = x_rot[0].index_select(0, na_idx)
                self._cuda_int8_mm_2d(x_na, compute_dtype, out_buf=out[0], row_indices=na_idx, fuse_b4=fuse_b4)
                del x_na
            else:
                x_na = x_rot[..., non_aud_mask, :].reshape(-1, self.in_features)
                out[..., non_aud_mask, :] = self._cuda_int8_mm_2d(
                    x_na, compute_dtype, fuse_b4=fuse_b4
                ).reshape(*x_rot.shape[:-2], int(na_idx.numel()), self.out_features)
                del x_na

        if x_rot.ndim == 3 and x_rot.shape[0] == 1:
            x_aud = x_rot[0].index_select(0, aud_idx)
            out[0].index_copy_(0, aud_idx, _aud_mm(x_aud))
        else:
            x_aud = x_rot[..., aud_mask, :].reshape(-1, self.in_features)
            out[..., aud_mask, :] = _aud_mm(x_aud).reshape(
                *x_rot.shape[:-2], int(aud_idx.numel()), self.out_features
            )

        return out.to(x_rot.dtype)

    def _get_rotated_lora_a(self, compute_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """PROP-20B (Fix 20-4): Lazily compute & cache `A_rot = apply_convrot(lora_a_buf)` (`K=K^T`)."""
        cache_key = (self.lora_a_buf.data_ptr(), device, compute_dtype)
        if getattr(self, "_lora_a_rot_cache_key", None) != cache_key:
            la = self.lora_a_buf.to(device=device, dtype=compute_dtype)
            la_rot = apply_convrot(
                la, block_size=self.cfg.rotation_block_size, kind=self.cfg.convrot_kind
            ).contiguous()
            self._lora_a_rot_cache = la_rot
            self._lora_a_rot_cache_key = cache_key
        return self._lora_a_rot_cache

    def _get_rotated_lora_a_int8(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """PROP-42B (Fix 42-3/42-4): Cache per-row INT8 `A_rot` (`-87.5 MiB` vs BF16 cache!) for zero-dequant `fc2` LoRA."""
        cache_key = (id(self.lora_a_buf), int(self.lora_a_buf.data_ptr()), int(self.lora_a_buf._version), device)
        if getattr(self, "_lora_a_rot_i8_cache_key", None) != cache_key:
            la = self.lora_a_buf.to(device=device, dtype=torch.bfloat16)
            la_rot = apply_convrot(
                la, block_size=self.cfg.rotation_block_size, kind=self.cfg.convrot_kind
            ).float()
            la_scale = (la_rot.abs().amax(dim=-1).clamp(min=1e-12) / 127.0).contiguous()
            la_i8 = torch.clamp(torch.round(la_rot / la_scale[:, None]), -127, 127).to(torch.int8).contiguous()
            del la, la_rot
            self._lora_a_rot_i8_cache = (la_i8, la_scale)
            self._lora_a_rot_i8_cache_key = cache_key
        return self._lora_a_rot_i8_cache

    def forward_from_prequant(
        self,
        q_mid: torch.Tensor,
        s_mid: torch.Tensor,
        x_aud_rot_bf16: torch.Tensor | None,
        *,
        m_orig: int,
        audio_span: tuple[int, int] | None,
        orig_dtype: torch.dtype,
    ) -> torch.Tensor:
        """PROP-20B (Fix 20-5) + PROP-42B (Fix 42-3/42-4): Execute `fc2` directly from pre-quantized `(q_mid, s_mid)`."""
        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_int32_rescale_epilogue

        compute_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        dev = q_mid.device
        out = torch.empty((m_orig, self.out_features), dtype=compute_dtype, device=dev)
        w_t = self._get_int8_weight_view(dev).t()
        ws_f = self.w_scale.to(device=dev, dtype=torch.float32)
        if ws_f.ndim == 2 and ws_f.shape[1] == 1:
            ws_f = ws_f.squeeze(-1)
        bias_f = self.bias.to(device=dev, dtype=torch.float32) if self.bias is not None else None

        # 1. INT8 _int_mm over all m_orig rows directly from pre-quantized q_mid (zero extra HBM quant!)
        acc_i32 = torch._int_mm(q_mid, w_t)
        triton_int32_rescale_epilogue(acc_i32, s_mid, ws_f, bias_f, out, m_orig, row_indices=None)
        del acc_i32

        # 2. Overwrite protected audio span [a0:a1) with exact Split-INT8 + AS-SVD on exact BF16 x_aud_rot_bf16
        a0, a1 = (0, 0)
        if x_aud_rot_bf16 is not None and audio_span is not None and audio_span[1] > audio_span[0]:
            a0, a1 = int(audio_span[0]), int(audio_span[1])
            y_aud = self._cuda_split_int8_audio_mm(x_aud_rot_bf16, compute_dtype)
            if self.as_svd_u.numel() > 0:
                u = self.as_svd_u.to(device=dev, dtype=compute_dtype)
                v = self.as_svd_v.to(device=dev, dtype=compute_dtype)
                y_aud = (y_aud + F.linear(F.linear(x_aud_rot_bf16.to(compute_dtype), v), u)).to(compute_dtype)
            out[a0:a1] = y_aud

        # 3. PROP-42B (Fix 42-3/42-4): Direct-INT8 zero-dequant Turbo LoRA down-proj (-206 GB/vid HBM & -87.5 MiB VRAM!)
        if self.lora_a_buf.numel() > 0 and self.lora_b_buf.numel() > 0:
            lb_c = self.lora_b_buf.to(device=dev, dtype=compute_dtype)
            r_rank = int(self.lora_a_buf.shape[0])
            can_int8_lora = (
                dev.type == "cuda"
                and (r_rank % 8 == 0)
                and (self.in_features % 8 == 0)
                and (int(q_mid.shape[0]) >= 24)
            )
            if can_int8_lora:
                la_i8, la_s = self._get_rotated_lora_a_int8(dev)
                la_i8_t = la_i8.t()
                h_aud_exact: torch.Tensor | None = None
                if x_aud_rot_bf16 is not None and a1 > a0:
                    # Fix 42-3: Symmetric orthogonal K^2 = I avoids keeping 175 MiB BF16 A_rot cache!
                    x_aud_unrot = apply_convrot(
                        x_aud_rot_bf16.to(compute_dtype),
                        block_size=self.cfg.rotation_block_size,
                        kind=self.cfg.convrot_kind,
                    )
                    h_aud_exact = F.linear(x_aud_unrot, self.lora_a_buf.to(device=dev, dtype=compute_dtype))
                    del x_aud_unrot
                chunk_lora = 4096
                m_pad_tot = int(q_mid.shape[0])
                for s in range(0, m_orig, chunk_lora):
                    e = min(s + chunk_lora, m_orig)
                    cm = e - s
                    e_pad = min(m_pad_tot, s + ((cm + 7) // 8) * 8)
                    if (e_pad - s) >= 17 and (e_pad - s) % 8 == 0:
                        h_i32 = torch._int_mm(q_mid[s:e_pad], la_i8_t)[:cm]
                        h = (h_i32.float() * s_mid[s:e, None] * la_s[None, :]).to(compute_dtype)
                        del h_i32
                    else:
                        x_deq = q_mid[s:e].to(compute_dtype) * s_mid[s:e, None].to(compute_dtype)
                        h = F.linear(x_deq, (la_i8.float() * la_s[:, None]).to(compute_dtype))
                        del x_deq
                    if h_aud_exact is not None and a1 > a0:
                        ov0 = max(s, a0)
                        ov1 = min(e, a1)
                        if ov1 > ov0:
                            h[ov0 - s : ov1 - s] = h_aud_exact[ov0 - a0 : ov1 - a0]
                    out[s:e].addmm_(h, lb_c.t(), alpha=self._lora_buf_scale)
                    del h
                del h_aud_exact
            else:
                la_rot = self._get_rotated_lora_a(compute_dtype, dev)
                chunk_lora = 4096
                for s in range(0, m_orig, chunk_lora):
                    e = min(s + chunk_lora, m_orig)
                    x_deq = q_mid[s:e].to(compute_dtype) * s_mid[s:e, None].to(compute_dtype)
                    if x_aud_rot_bf16 is not None and a1 > a0:
                        ov0 = max(s, a0)
                        ov1 = min(e, a1)
                        if ov1 > ov0:
                            x_deq[ov0 - s : ov1 - s] = x_aud_rot_bf16[ov0 - a0 : ov1 - a0].to(compute_dtype)
                    h = F.linear(x_deq, la_rot)
                    out[s:e].addmm_(h, lb_c.t(), alpha=self._lora_buf_scale)
                    del x_deq, h

        return out.to(orig_dtype)

    def forward_from_prequant_residual_add(
        self,
        q_mid: torch.Tensor,
        s_mid: torch.Tensor,
        x_aud_rot_bf16: torch.Tensor | None,
        residual_2d: torch.Tensor,
        gate_tbl: torch.Tensor,
        adaln_indices: torch.Tensor,
        *,
        m_orig: int,
        audio_span: tuple[int, int] | None,
        orig_dtype: torch.dtype,
    ) -> torch.Tensor:
        """PROP-66B (Fix 66-4): Fused `fc2` `Int32 + LoRA + Gate + Residual` in-place skipping `[a0, a1)` audio rows."""
        from minimax_h3_foundry.quant.triton_int8_epilogue import (
            _B4_ROT_BUF_CACHE,
            triton_int32_lora_gate_res_add_inplace,
            triton_residual_gate_add_inplace,
        )

        compute_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        dev = q_mid.device
        dev_idx = int(dev.index or 0)
        w_t = self._get_int8_weight_view(dev).t()
        ws_f = self.w_scale.to(device=dev, dtype=torch.float32)
        if ws_f.ndim == 2 and ws_f.shape[1] == 1:
            ws_f = ws_f.squeeze(-1)
        bias_f = self.bias.to(device=dev, dtype=torch.float32) if self.bias is not None else None

        a0, a1 = (0, 0)
        if x_aud_rot_bf16 is not None and audio_span is not None and audio_span[1] > audio_span[0]:
            a0, a1 = int(audio_span[0]), int(audio_span[1])

        acc_i32 = torch._int_mm(q_mid, w_t)

        lora_cur: torch.Tensor | None = None
        h_aud_exact: torch.Tensor | None = None
        has_lora = self.lora_a_buf.numel() > 0 and self.lora_b_buf.numel() > 0
        if has_lora:
            lb_c = self.lora_b_buf.to(device=dev, dtype=compute_dtype)
            r_rank = int(self.lora_a_buf.shape[0])
            l_key = ("res_lora_out", dev_idx, max(4096, m_orig), self.out_features, compute_dtype)
            l_buf = _B4_ROT_BUF_CACHE.get(l_key)
            if l_buf is None or l_buf.device != dev or l_buf.shape[0] < m_orig:
                l_buf = torch.empty((max(4096, m_orig), self.out_features), dtype=compute_dtype, device=dev)
                _B4_ROT_BUF_CACHE[l_key] = l_buf
            lora_cur = l_buf[:m_orig]
            can_int8_lora = (
                dev.type == "cuda"
                and (r_rank % 8 == 0)
                and (self.in_features % 8 == 0)
                and (int(q_mid.shape[0]) >= 24)
            )
            if can_int8_lora:
                la_i8, la_s = self._get_rotated_lora_a_int8(dev)
                la_i8_t = la_i8.t()
                m_pad_tot = int(q_mid.shape[0])
                e_pad = min(m_pad_tot, ((m_orig + 7) // 8) * 8)
                if e_pad >= 17 and e_pad % 8 == 0:
                    h_i32 = torch._int_mm(q_mid[:e_pad], la_i8_t)[:m_orig]
                    h = (h_i32.float() * s_mid[:m_orig, None] * la_s[None, :]).to(compute_dtype)
                    del h_i32
                else:
                    x_deq = q_mid[:m_orig].to(compute_dtype) * s_mid[:m_orig, None].to(compute_dtype)
                    h = F.linear(x_deq, (la_i8.float() * la_s[:, None]).to(compute_dtype))
                    del x_deq
                if x_aud_rot_bf16 is not None and a1 > a0:
                    x_aud_unrot = apply_convrot(
                        x_aud_rot_bf16.to(compute_dtype),
                        block_size=self.cfg.rotation_block_size,
                        kind=self.cfg.convrot_kind,
                    )
                    h_aud_exact = F.linear(x_aud_unrot, self.lora_a_buf.to(device=dev, dtype=compute_dtype))
                    del x_aud_unrot
            else:
                la_rot = self._get_rotated_lora_a(compute_dtype, dev)
                x_deq = q_mid[:m_orig].to(compute_dtype) * s_mid[:m_orig, None].to(compute_dtype)
                h = F.linear(x_deq, la_rot)
                del x_deq
                if x_aud_rot_bf16 is not None and a1 > a0:
                    h_aud_exact = F.linear(x_aud_rot_bf16.to(compute_dtype), la_rot)
            torch.mm(h, lb_c.t(), out=lora_cur)
            if abs(float(self._lora_buf_scale) - 1.0) > 1e-6:
                lora_cur.mul_(float(self._lora_buf_scale))
            del h

        triton_int32_lora_gate_res_add_inplace(
            residual_2d,
            acc_i32,
            s_mid,
            ws_f,
            bias_f,
            lora_cur,
            gate_tbl,
            adaln_indices,
            m_valid=m_orig,
            audio_span=(a0, a1) if a1 > a0 else None,
        )
        del acc_i32

        if x_aud_rot_bf16 is not None and a1 > a0:
            y_aud = self._cuda_split_int8_audio_mm(x_aud_rot_bf16, compute_dtype)
            if self.as_svd_u.numel() > 0:
                u = self.as_svd_u.to(device=dev, dtype=compute_dtype)
                v = self.as_svd_v.to(device=dev, dtype=compute_dtype)
                y_aud = (y_aud + F.linear(F.linear(x_aud_rot_bf16.to(compute_dtype), v), u)).to(compute_dtype)
            if h_aud_exact is not None and has_lora:
                lb_c = self.lora_b_buf.to(device=dev, dtype=compute_dtype)
                y_aud = y_aud + F.linear(h_aud_exact, lb_c) * float(self._lora_buf_scale)
            triton_residual_gate_add_inplace(
                residual_2d[a0:a1].unsqueeze(0),
                y_aud.unsqueeze(0),
                gate_tbl,
                adaln_indices[a0:a1],
            )
            del y_aud
        del h_aud_exact
        return residual_2d

    def forward_residual_add(
        self,
        x_3d: torch.Tensor,
        residual_3d: torch.Tensor,
        gate_tbl: torch.Tensor,
        adaln_indices: torch.Tensor,
        tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """PROP-66B (Fix 66-4): Fused `to_out` `B4 -> Int32 + LoRA + Gate + Residual` in-place skipping audio span."""
        from minimax_h3_foundry.quant.triton_int8_epilogue import (
            _B4_ROT_BUF_CACHE,
            triton_fused_b4_quant_int8,
            triton_int32_lora_gate_res_add_inplace,
            triton_residual_gate_add_inplace,
        )

        can_fast = (
            x_3d.is_cuda
            and x_3d.ndim == 3
            and x_3d.shape[0] == 1
            and self.cfg.convrot_kind == "b4_kronecker"
            and int(self.cfg.rotation_block_size) == 256
            and getattr(self, "_comfy_raw_format", None) != "w6a8_int8"
            and (getattr(self, "_comfy_raw_format", None) == "w4p2_int8" or self.qweight.dtype == torch.int8)
            and not self._lora_block_diag_3
            and not bool(self._lora_adapters)
            and (self.in_features % 256 == 0)
            and hasattr(torch, "_int_mm")
        )
        m_orig = int(x_3d.shape[1])
        a0, a1 = 0, 0
        if can_fast and tags is not None and self.cfg.protect_audio_tokens and int(tags.numel()) == m_orig:
            split = _get_cached_audio_split(tags, x_3d.device)
            if split[0]:
                if split[6]:
                    a0, a1 = int(split[7]), int(split[8])
                else:
                    can_fast = False

        if not can_fast:
            if tags is not None:
                with active_token_tags_context(tags):
                    y = self(x_3d)
            else:
                y = self(x_3d)
            triton_residual_gate_add_inplace(residual_3d, y, gate_tbl, adaln_indices)
            return residual_3d

        dev = x_3d.device
        dev_idx = int(dev.index or 0)
        compute_dtype = x_3d.dtype if x_3d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        x_2d = x_3d[0].to(compute_dtype)
        qx, xs = triton_fused_b4_quant_int8(x_2d)
        w_t = self._get_int8_weight_view(dev).t()
        acc_i32 = torch._int_mm(qx, w_t)
        del qx

        ws_f = self.w_scale.to(device=dev, dtype=torch.float32)
        if ws_f.ndim == 2 and ws_f.shape[1] == 1:
            ws_f = ws_f.squeeze(-1)
        bias_f = self.bias.to(device=dev, dtype=torch.float32) if self.bias is not None else None

        lora_cur: torch.Tensor | None = None
        if self.lora_a_buf.numel() > 0 and self.lora_b_buf.numel() > 0:
            la_c = self.lora_a_buf.to(device=dev, dtype=compute_dtype)
            lb_c = self.lora_b_buf.to(device=dev, dtype=compute_dtype)
            l_key = ("res_lora_out", dev_idx, max(4096, m_orig), self.out_features, compute_dtype)
            l_buf = _B4_ROT_BUF_CACHE.get(l_key)
            if l_buf is None or l_buf.device != dev or l_buf.shape[0] < m_orig:
                l_buf = torch.empty((max(4096, m_orig), self.out_features), dtype=compute_dtype, device=dev)
                _B4_ROT_BUF_CACHE[l_key] = l_buf
            lora_cur = l_buf[:m_orig]
            h = F.linear(x_2d, la_c)
            torch.mm(h, lb_c.t(), out=lora_cur)
            if abs(float(self._lora_buf_scale) - 1.0) > 1e-6:
                lora_cur.mul_(float(self._lora_buf_scale))
            del h

        triton_int32_lora_gate_res_add_inplace(
            residual_3d[0],
            acc_i32,
            xs,
            ws_f,
            bias_f,
            lora_cur,
            gate_tbl,
            adaln_indices,
            m_valid=m_orig,
            audio_span=(a0, a1) if a1 > a0 else None,
        )
        del acc_i32, xs

        if a1 > a0:
            if tags is not None:
                with active_token_tags_context(tags[a0:a1]):
                    y_aud = self(x_3d[:, a0:a1, :])
            else:
                y_aud = self(x_3d[:, a0:a1, :])
            triton_residual_gate_add_inplace(residual_3d[:, a0:a1, :], y_aud, gate_tbl, adaln_indices[a0:a1])
            del y_aud
        return residual_3d

    def forward_residual_add_from_hnd(
        self,
        x_hnd_4d: torch.Tensor,
        s_start: int,
        s_end: int,
        residual_3d: torch.Tensor,
        gate_tbl: torch.Tensor,
        adaln_indices: torch.Tensor,
        *,
        tags: torch.Tensor | None = None,
        lora_a_rot: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """PROP-75A (Fix 75-1): Direct HND `[1, H, S, 128]` -> `B4 -> Int32 + L2 LoRA + Gate + Residual` (0 permute HBM!).

        Preserves 100% exact BF16 `Split-INT8 + AS-SVD v3 + BF16 LoRA` on protected audio rows `[a0:a1)`.
        """
        from minimax_h3_foundry.quant.triton_int8_epilogue import (
            _B4_ROT_BUF_CACHE,
            triton_hnd_b4_quant_int8,
            triton_int32_lora_gate_res_add_inplace,
            triton_residual_gate_add_inplace,
        )

        m_orig = int(s_end) - int(s_start)
        can_fast = (
            x_hnd_4d.is_cuda
            and x_hnd_4d.ndim == 4
            and int(x_hnd_4d.shape[0]) == 1
            and int(x_hnd_4d.shape[3]) == 128
            and (int(x_hnd_4d.shape[1]) % 2 == 0)
            and (int(x_hnd_4d.shape[1]) * 128 == self.in_features)
            and m_orig > 16
            and self.cfg.convrot_kind == "b4_kronecker"
            and int(self.cfg.rotation_block_size) == 256
            and getattr(self, "_comfy_raw_format", None) != "w6a8_int8"
            and (getattr(self, "_comfy_raw_format", None) == "w4p2_int8" or self.qweight.dtype == torch.int8)
            and not self._lora_block_diag_3
            and not bool(self._lora_adapters)
            and (self.in_features % 256 == 0)
            and hasattr(torch, "_int_mm")
        )
        a0, a1 = 0, 0
        if can_fast and tags is not None and self.cfg.protect_audio_tokens and int(tags.numel()) == m_orig:
            split = _get_cached_audio_split(tags, x_hnd_4d.device)
            if split[0]:
                if split[6]:
                    a0, a1 = int(split[7]), int(split[8])
                else:
                    can_fast = False

        if not can_fast:
            x_3d = x_hnd_4d[:, :, s_start:s_end, :].permute(0, 2, 1, 3).reshape(1, m_orig, -1)
            return self.forward_residual_add(x_3d, residual_3d, gate_tbl, adaln_indices, tags=tags)

        dev = x_hnd_4d.device
        dev_idx = int(dev.index or 0)
        compute_dtype = x_hnd_4d.dtype if x_hnd_4d.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        has_lora = self.lora_a_buf.numel() > 0 and self.lora_b_buf.numel() > 0

        from minimax_h3_foundry.quant.dit_epilogue_sm89 import is_dit_epilogue_sm89_available, sm89_dit_hnd_b4_int8

        use_sm89_hnd = (
            self.in_features == 7168
            and int(x_hnd_4d.shape[1]) == 56
            and int(x_hnd_4d.shape[3]) == 128
            and x_hnd_4d.stride(-1) == 1
            and x_hnd_4d.dtype == compute_dtype
            and is_dit_epilogue_sm89_available(dev)
        )

        x_nhd_sm89: torch.Tensor | None = None
        h_lora: torch.Tensor | None = None
        if use_sm89_hnd:
            # PROP-77B (Fix 77-2): Single-pass coalesced SM89 CUDA HND->NHD (`x_nhd`) + B4 + INT8 (4.01x, bit-exact!)
            # Transient x_nhd allocation via PyTorch caching allocator avoids +56 MiB persistent peak VRAM on 6 GB laptops!
            x_nhd_sm89, qx, xs = sm89_dit_hnd_b4_int8(x_hnd_4d, s_start, s_end, x_nhd_buf=None)
            if has_lora:
                la_c = self.lora_a_buf.to(device=dev, dtype=compute_dtype)
                h_lora = F.linear(x_nhd_sm89, la_c)
        else:
            la_rot_use: torch.Tensor | None = None
            if has_lora:
                if lora_a_rot is not None:
                    la_rot_use = lora_a_rot
                else:
                    la_rot_use = apply_convrot(
                        self.lora_a_buf.to(device=dev, dtype=compute_dtype),
                        block_size=self.cfg.rotation_block_size,
                        kind=self.cfg.convrot_kind,
                    ).contiguous()
            qx, xs, h_lora = triton_hnd_b4_quant_int8(x_hnd_4d, s_start, s_end, lora_a_rot=la_rot_use)

        w_t = self._get_int8_weight_view(dev).t()
        acc_i32 = torch._int_mm(qx, w_t)
        del qx

        ws_f = self.w_scale.to(device=dev, dtype=torch.float32)
        if ws_f.ndim == 2 and ws_f.shape[1] == 1:
            ws_f = ws_f.squeeze(-1)
        bias_f = self.bias.to(device=dev, dtype=torch.float32) if self.bias is not None else None

        lora_cur: torch.Tensor | None = None
        if has_lora and h_lora is not None:
            lb_c = self.lora_b_buf.to(device=dev, dtype=compute_dtype)
            l_key = ("res_lora_out", dev_idx, max(4096, m_orig), self.out_features, compute_dtype)
            l_buf = _B4_ROT_BUF_CACHE.get(l_key)
            if l_buf is None or l_buf.device != dev or l_buf.shape[0] < m_orig:
                l_buf = torch.empty((max(4096, m_orig), self.out_features), dtype=compute_dtype, device=dev)
                _B4_ROT_BUF_CACHE[l_key] = l_buf
            lora_cur = l_buf[:m_orig]
            torch.mm(h_lora, lb_c.t(), out=lora_cur)
            if abs(float(self._lora_buf_scale) - 1.0) > 1e-6:
                lora_cur.mul_(float(self._lora_buf_scale))
            del h_lora

        triton_int32_lora_gate_res_add_inplace(
            residual_3d[0],
            acc_i32,
            xs,
            ws_f,
            bias_f,
            lora_cur,
            gate_tbl,
            adaln_indices,
            m_valid=m_orig,
            audio_span=(a0, a1) if a1 > a0 else None,
        )
        del acc_i32, xs

        # Fix 75-1 + Fix 77-2: Exact BF16 Split-INT8 + AS-SVD v3 + BF16 LoRA on protected audio rows (reuse x_nhd!)
        if a1 > a0:
            if x_nhd_sm89 is not None:
                x_aud = x_nhd_sm89[a0:a1].unsqueeze(0)
            else:
                x_aud = (
                    x_hnd_4d[:, :, s_start + a0 : s_start + a1, :]
                    .permute(0, 2, 1, 3)
                    .reshape(1, a1 - a0, -1)
                    .to(compute_dtype)
                )
            if tags is not None:
                with active_token_tags_context(tags[a0:a1]):
                    y_aud = self(x_aud)
            else:
                y_aud = self(x_aud)
            del x_aud
            triton_residual_gate_add_inplace(residual_3d[:, a0:a1, :], y_aud, gate_tbl, adaln_indices[a0:a1])
            del y_aud
        return residual_3d

    def _cuda_split_int8_audio_mm(
        self,
        x_aud_2d: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Zero-dequant 2-Pass Split-INT8 GEMM for protected audio rows (`14-bit` effective precision)."""
        m_orig = int(x_aud_2d.shape[0])
        if m_orig == 0:
            return x_aud_2d.new_empty((0, self.out_features), dtype=out_dtype)

        x_f = x_aud_2d.float()
        s_hi = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        q_hi = torch.clamp(torch.round(x_f / s_hi), -127, 127).to(torch.int8)
        res = x_f - q_hi.float() * s_hi
        s_lo = res.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
        q_lo = torch.clamp(torch.round(res / s_lo), -127, 127).to(torch.int8)

        # Single fused 2*M_aud GEMM reads INT8 weights ONCE; pad rows to multiple of 8 (>= 24) for _int_mm
        q_cat = torch.cat([q_hi, q_lo], dim=0)
        m_cat = 2 * m_orig
        m_pad = max(24, ((m_cat + 7) // 8) * 8)
        if m_pad > m_cat:
            q_cat = F.pad(q_cat, (0, 0, 0, m_pad - m_cat))

        acc_cat = torch._int_mm(q_cat, self._get_int8_weight_view(x_aud_2d.device).t())
        acc_hi = acc_cat[:m_orig].float()
        acc_lo = acc_cat[m_orig : 2 * m_orig].float()

        ws_f = self.w_scale.to(device=x_aud_2d.device, dtype=torch.float32)
        if ws_f.ndim == 2 and ws_f.shape[1] == 1:
            ws_f = ws_f.squeeze(-1)
        ws_row = ws_f.unsqueeze(0) if ws_f.numel() == self.out_features else ws_f.view(1, 1)

        y = (acc_hi * s_hi + acc_lo * s_lo) * ws_row
        if self.bias is not None:
            y = y + self.bias.to(device=x_aud_2d.device, dtype=torch.float32).unsqueeze(0)
        return y.to(out_dtype)

    def _ensure_w6a8_repacked(self) -> bool:
        """Lazily repack `w6a8_int8` (`g=32`) into coalesced `[K/32, 24, N]` & `[K/32, N]` (0 extra bytes)."""
        if getattr(self, "_w6a8_repacked", False):
            return True
        if (
            getattr(self, "_comfy_raw_format", None) != "w6a8_int8"
            or self.in_features % 32 != 0
            or self.w_s_rel.numel() == 0
            or self.w_s_rel.shape != (self.out_features, self.in_features // 32)
        ):
            return False
        from minimax_h3_foundry.quant.triton_w6a8 import repack_w6a8_group32_coalesced

        packed_t, s_rel_t = repack_w6a8_group32_coalesced(self.qweight, self.w_s_rel, self.in_features)
        self.qweight = packed_t
        self.w_s_rel = s_rel_t
        self._w6a8_repacked = True
        return True

    def _try_triton_w6a8_mm(
        self,
        x_rot: torch.Tensor,
        token_tags: torch.Tensor | None,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        """PROP-10 Path A: Fused Triton `W6A8` `g=32` INT8 Tensor Core GEMM with Split-INT8 audio protection."""
        if not x_rot.is_cuda or x_rot.ndim < 2 or self.in_features % 32 != 0:
            return None
        from minimax_h3_foundry.quant.triton_w6a8 import (
            HAS_TRITON,
            triton_w6a8_linear_2d,
            triton_w6a8_split_int8_audio_2d,
        )

        if not HAS_TRITON or not self._ensure_w6a8_repacked():
            return None

        has_audio_split = (
            token_tags is not None
            and self.cfg.protect_audio_tokens
            and x_rot.shape[-2] == token_tags.numel()
        )
        if not has_audio_split:
            x_2d = x_rot.reshape(-1, self.in_features)
            return triton_w6a8_linear_2d(
                x_2d, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
            ).reshape(*x_rot.shape[:-1], self.out_features)

        split = _get_cached_audio_split(token_tags, x_rot.device)
        if not split[0]:
            x_2d = x_rot.reshape(-1, self.in_features)
            return triton_w6a8_linear_2d(
                x_2d, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
            ).reshape(*x_rot.shape[:-1], self.out_features)

        _has_aud, has_na, na_idx, aud_idx, non_aud_mask, aud_mask = split[:6]
        out = x_rot.new_empty((*x_rot.shape[:-1], self.out_features), dtype=compute_dtype)
        if has_na:
            if x_rot.ndim == 3 and x_rot.shape[0] == 1:
                x_na = x_rot[0].index_select(0, na_idx)
                y_na = triton_w6a8_linear_2d(
                    x_na, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
                )
                out[0].index_copy_(0, na_idx, y_na)
                del x_na, y_na
            else:
                x_na = x_rot[..., non_aud_mask, :].reshape(-1, self.in_features)
                out[..., non_aud_mask, :] = triton_w6a8_linear_2d(
                    x_na, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
                ).reshape(*x_rot.shape[:-2], int(na_idx.numel()), self.out_features)
                del x_na

        if x_rot.ndim == 3 and x_rot.shape[0] == 1:
            x_aud = x_rot[0].index_select(0, aud_idx)
            y_aud = triton_w6a8_split_int8_audio_2d(
                x_aud, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
            )
            out[0].index_copy_(0, aud_idx, y_aud)
            del x_aud, y_aud
        else:
            x_aud = x_rot[..., aud_mask, :].reshape(-1, self.in_features)
            out[..., aud_mask, :] = triton_w6a8_split_int8_audio_2d(
                x_aud, self.qweight, self.w_s_rel, self.w_scale, self.bias, compute_dtype
            ).reshape(*x_rot.shape[:-2], int(aud_idx.numel()), self.out_features)
            del x_aud

        return out

    def add_lora_adapter(self, lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float) -> None:
        if self.lora_a_buf.numel() == 0:
            dev = self.qweight.device
            self.lora_a_buf = lora_a.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            self.lora_b_buf = lora_b.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            self._lora_buf_scale = float(scale)
            self._lora_block_diag_3 = False
            return
        self._lora_adapters.append((lora_a.detach(), lora_b.detach(), float(scale)))

    def add_block_diag_qkv_lora(
        self,
        lora_a_3r: torch.Tensor,
        b_q: torch.Tensor,
        b_k: torch.Tensor,
        b_v: torch.Tensor,
        scale: float,
    ) -> None:
        """Attach exact block-diagonal QKV LoRA (`[3*r, in]`, `[3, out//3, r]`) with zero wasted zeros/FLOPs."""
        dev = self.qweight.device
        self.lora_a_buf = lora_a_3r.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
        self.lora_b_buf = torch.stack(
            [b_q.detach(), b_k.detach(), b_v.detach()], dim=0
        ).to(device=dev, dtype=torch.bfloat16).contiguous()
        self._lora_buf_scale = float(scale)
        self._lora_block_diag_3 = True

    @torch.no_grad()
    def fuse_lora_adapter(
        self,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scale: float,
        *,
        compute_device: torch.device | str | None = None,
    ) -> bool:
        """Fuse `(lora_a, lora_b, scale)` directly into quantized ConvRot-basis weights (zero runtime LoRA overhead).

        Mathematically exact in the orthogonal ConvRot basis:
            `W_rot_fused = W_rot_deq + scale * B @ ((A * smooth_scales) @ Q^T)`
        Supports `int8_convrot`, `fp8_scaled`, and Comfy-Org `w6a8_int8`. Falls back to returning `False`
        for unsupported storage formats so callers can safely attach runtime adapters instead.
        """
        raw_fmt = getattr(self, "_comfy_raw_format", None)
        can_int8 = self.mode == "int8_convrot" and raw_fmt not in ("nvfp4_awq", "w6a8_int8") and self.qweight.dtype == torch.int8
        can_fp8 = self.mode == "fp8_scaled" and raw_fmt not in ("nvfp4_awq", "w6a8_int8")
        can_w6a8 = raw_fmt == "w6a8_int8" and self.in_features % 4 == 0
        if not (can_int8 or can_fp8 or can_w6a8):
            return False

        store_dev = self.qweight.device
        cdev = torch.device(compute_device) if compute_device is not None else store_dev
        a_f32 = lora_a.detach().to(device=cdev, dtype=torch.float32)
        b_f32 = lora_b.detach().to(device=cdev, dtype=torch.float32)

        # Transform LoRA down-projection A into the exact same SmoothQuant + ConvRot basis as qweight
        if self._use_rotation:
            scales = self.smooth_scales.to(device=cdev, dtype=torch.float32) if self.smooth_scales.numel() == self.in_features else None
            a_rot, _ = convrot_transform_weights(
                a_f32,
                block_size=self.cfg.rotation_block_size,
                smooth_scales=scales,
                kind=self.cfg.convrot_kind,
            )
        else:
            a_rot = a_f32

        if cdev != store_dev:
            # Move only this single layer's compact quantized buffers to GPU for ~1ms dequant+addmm+requant
            q_orig = self.qweight
            ws_orig = self.w_scale
            sr_orig = self.w_s_rel
            self.qweight = q_orig.to(cdev)
            self.w_scale = ws_orig.to(cdev)
            if sr_orig.numel() > 0:
                self.w_s_rel = sr_orig.to(cdev)
            w_fused = self.dequantize_weight(dtype=torch.float32)
            self.qweight = q_orig
            self.w_scale = ws_orig
            self.w_s_rel = sr_orig
        else:
            w_fused = self.dequantize_weight(dtype=torch.float32)

        w_fused.addmm_(b_f32, a_rot, alpha=float(scale))
        del a_f32, b_f32, a_rot

        if can_int8:
            row_max = w_fused.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            s = row_max / 127.0
            self.qweight = torch.clamp(torch.round(w_fused / s), -127, 127).to(torch.int8).to(store_dev).contiguous()
            scale_dtype = self.w_scale.dtype if self.w_scale.numel() > 0 else torch.float16
            self.w_scale = s.squeeze(-1).to(dtype=scale_dtype).to(store_dev).contiguous()
            del w_fused
            return True

        if can_fp8:
            fp8_max = 448.0
            row_max = w_fused.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            s = row_max / fp8_max
            self.qweight = (w_fused / s).to(self.qweight.dtype).to(store_dev).contiguous()
            scale_dtype = self.w_scale.dtype if self.w_scale.numel() > 0 else torch.float32
            self.w_scale = s.squeeze(-1).to(dtype=scale_dtype).to(store_dev).contiguous()
            del w_fused
            return True

        # can_w6a8 (Comfy-Org `w6a8_int8` split_4_2_off with per-channel scale + optional per-group s_rel)
        if self.w_s_rel.numel() > 0:
            n_groups = int(self.w_s_rel.shape[1])
            gs = max(1, self.in_features // n_groups)
            if gs * n_groups == self.in_features:
                g_max = w_fused.view(self.out_features, n_groups, gs).abs().amax(dim=-1).clamp(min=1e-8)
                s_ch = g_max.amax(dim=-1, keepdim=True) / 31.0
                s_rel = (g_max / 31.0) / s_ch.clamp(min=1e-8)
                s_ch_cast = s_ch.to(device=cdev, dtype=self.w_scale.dtype)
                s_rel_cast = s_rel.to(device=cdev, dtype=self.w_s_rel.dtype)
                scale_full = (s_ch_cast.float() * s_rel_cast.float()).repeat_interleave(gs, dim=1)
                q_signed = torch.clamp(torch.round(w_fused / scale_full.clamp(min=1e-8)), -32, 31).to(torch.int16)
                self.qweight = pack_w6a8_split_int8(q_signed).to(store_dev)
                self.w_scale = s_ch_cast.view_as(self.w_scale).to(store_dev).contiguous()
                self.w_s_rel = s_rel_cast.to(store_dev).contiguous()
                del w_fused, scale_full, q_signed
                return True
        s_ch = w_fused.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 31.0
        s_ch_cast = s_ch.to(device=cdev, dtype=self.w_scale.dtype if self.w_scale.numel() > 0 else torch.float32)
        q_signed = torch.clamp(torch.round(w_fused / s_ch_cast.float().clamp(min=1e-8)), -32, 31).to(torch.int16)
        self.qweight = pack_w6a8_split_int8(q_signed).to(store_dev)
        self.w_scale = s_ch_cast.view(self.out_features).to(store_dev).contiguous()
        del w_fused, q_signed
        return True

    def clear_lora_adapters(self) -> None:
        self.lora_a_buf = torch.empty(0, dtype=torch.bfloat16, device=self.qweight.device)
        self.lora_b_buf = torch.empty(0, dtype=torch.bfloat16, device=self.qweight.device)
        self._lora_buf_scale = 0.0
        self._lora_block_diag_3 = False
        self._lora_adapters.clear()

    def _apply_lora_residuals_inplace(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        compute_dtype: torch.dtype,
    ) -> None:
        """Apply BF16/FP16 LoRA residuals in-place via `addmm_` with zero extra full-width allocation."""
        x_2d = x.reshape(-1, self.in_features)
        out_2d = out.reshape(-1, self.out_features)
        m_tot = x_2d.shape[0]
        # Primary GPU/BlockSwap-resident registered buffer path (zero per-step PCIe stalls!)
        if self.lora_a_buf.numel() > 0:
            la_c = (
                self.lora_a_buf
                if (self.lora_a_buf.device == x.device and self.lora_a_buf.dtype == compute_dtype)
                else self.lora_a_buf.to(device=x.device, dtype=compute_dtype)
            )
            lb_c = (
                self.lora_b_buf
                if (self.lora_b_buf.device == x.device and self.lora_b_buf.dtype == compute_dtype)
                else self.lora_b_buf.to(device=x.device, dtype=compute_dtype)
            )
            # (M, in) @ (in, r) -> (M, r) is tiny (~3 MB for M=25200, r=64)
            h_all = F.linear(x_2d.to(compute_dtype), la_c)
            if self._lora_block_diag_3 and lb_c.ndim == 3 and lb_c.shape[0] == 3:
                d_part = int(lb_c.shape[1])
                r_part = int(lb_c.shape[2])
                for i in range(3):
                    h_i = h_all[:, i * r_part : (i + 1) * r_part]
                    out_slice = out_2d[:, i * d_part : (i + 1) * d_part]
                    if out_slice.dtype == compute_dtype:
                        out_slice.addmm_(h_i, lb_c[i].t(), alpha=self._lora_buf_scale)
                    else:
                        chunk_m = 4096
                        for s in range(0, m_tot, chunk_m):
                            e = min(s + chunk_m, m_tot)
                            out_slice[s:e].add_(F.linear(h_i[s:e] * self._lora_buf_scale, lb_c[i]).to(out_slice.dtype))
            elif out_2d.dtype == compute_dtype:
                out_2d.addmm_(h_all, lb_c.t(), alpha=self._lora_buf_scale)
            else:
                chunk_m = 4096
                for s in range(0, m_tot, chunk_m):
                    e = min(s + chunk_m, m_tot)
                    out_2d[s:e].add_(F.linear(h_all[s:e] * self._lora_buf_scale, lb_c).to(out_2d.dtype))
            del h_all
        if self._lora_adapters:
            chunk_m = 4096
            for la, lb, lscale in self._lora_adapters:
                la_c = la.to(device=x.device, dtype=compute_dtype)
                lb_c = lb.to(device=x.device, dtype=compute_dtype)
                h_all = F.linear(x_2d.to(compute_dtype), la_c)
                if out_2d.dtype == compute_dtype:
                    out_2d.addmm_(h_all, lb_c.t(), alpha=lscale)
                else:
                    for s in range(0, m_tot, chunk_m):
                        e = min(s + chunk_m, m_tot)
                        out_2d[s:e].add_(F.linear(h_all[s:e] * lscale, lb_c).to(out_2d.dtype))
                del h_all

    def set_audio_subspace_residual(self, u_a: torch.Tensor, v_a: torch.Tensor) -> None:
        """Attach `PROP-08A` audio-only rank-r residual `(U_a @ V_a)` (`(out, r)`, `(r, in)`)."""
        if u_a.shape[0] != self.out_features or v_a.shape[1] != self.in_features or u_a.shape[1] != v_a.shape[0]:
            raise ValueError(
                f"AS-SVD shape mismatch for ({self.out_features}, {self.in_features}): "
                f"U_a={tuple(u_a.shape)}, V_a={tuple(v_a.shape)}"
            )
        dev = self.qweight.device
        self.as_svd_u = u_a.detach().to(device=dev, dtype=torch.bfloat16).contiguous()
        self.as_svd_v = v_a.detach().to(device=dev, dtype=torch.bfloat16).contiguous()

    def clear_audio_subspace_residual(self) -> None:
        self.as_svd_u = torch.empty(0, dtype=torch.bfloat16, device=self.qweight.device)
        self.as_svd_v = torch.empty(0, dtype=torch.bfloat16, device=self.qweight.device)

    def _apply_as_svd_residual(
        self,
        out: torch.Tensor,
        x_rot_basis: torch.Tensor,
        eff_tags: torch.Tensor,
        compute_dtype: torch.dtype,
    ) -> torch.Tensor:
        has_aud, _has_na, _na_idx, aud_idx, _non_aud_mask, aud_mask, is_contig_aud, a0, a1 = _get_cached_audio_split(
            eff_tags, x_rot_basis.device
        )
        if not has_aud:
            return out
        u = self.as_svd_u.to(device=out.device, dtype=compute_dtype)
        v = self.as_svd_v.to(device=out.device, dtype=compute_dtype)
        if x_rot_basis.ndim == 3 and eff_tags.numel() == x_rot_basis.shape[1]:
            if x_rot_basis.shape[0] == 1 and not torch.is_grad_enabled():
                if is_contig_aud:
                    x_aud = x_rot_basis[0, a0:a1].to(compute_dtype)
                    delta_aud = F.linear(F.linear(x_aud, v), u)
                    out[0, a0:a1] = (out[0, a0:a1].to(compute_dtype) + delta_aud).to(out.dtype)
                    return out
                x_aud = x_rot_basis[0].index_select(0, aud_idx).to(compute_dtype)
                delta_aud = F.linear(F.linear(x_aud, v), u)
                cur = out[0].index_select(0, aud_idx).to(compute_dtype)
                out[0].index_copy_(0, aud_idx, (cur + delta_aud).to(out.dtype))
                return out
            x_aud = x_rot_basis[:, aud_mask, :].to(compute_dtype)
            delta_aud = F.linear(F.linear(x_aud, v), u)
            out_next = out if not torch.is_grad_enabled() else out.clone()
            out_next[:, aud_mask, :] = (out_next[:, aud_mask, :].to(compute_dtype) + delta_aud).to(out.dtype)
            return out_next
        x_2d = x_rot_basis.reshape(-1, x_rot_basis.shape[-1])
        if x_2d.shape[0] == eff_tags.numel():
            x_aud = x_2d[aud_mask].to(compute_dtype)
            delta_aud = F.linear(F.linear(x_aud, v), u)
            out_2d = out.reshape(-1, out.shape[-1]) if not torch.is_grad_enabled() else out.reshape(-1, out.shape[-1]).clone()
            out_2d[aud_mask] = (out_2d[aud_mask].to(compute_dtype) + delta_aud).to(out.dtype)
            return out_2d.reshape(out.shape)
        return out

    def forward(
        self,
        x: torch.Tensor,
        token_tags: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        eff_tags = token_tags if token_tags is not None else get_active_token_tags()

        compute_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else (
            torch.bfloat16 if x.is_cuda else torch.float32
        )

        x_eff = x
        if self.pre_quant_scale.numel() > 0:
            x_eff = x_eff * self.pre_quant_scale.to(device=x.device, dtype=x.dtype)
        ss_ptr = (self.smooth_scales.data_ptr(), self.smooth_scales.device)
        if getattr(self, "_smooth_ones_key", None) != ss_ptr:
            self._smooth_is_ones = bool(torch.all(self.smooth_scales == 1.0).item())
            self._smooth_ones_key = ss_ptr
        if not self._smooth_is_ones:
            x_eff = x_eff / self.smooth_scales.to(device=x.device, dtype=x.dtype)

        if self._use_rotation and self.in_features % self.cfg.rotation_block_size == 0:
            x_eff = apply_convrot(
                x_eff,
                block_size=self.cfg.rotation_block_size,
                kind=self.cfg.convrot_kind,
            )

        x_rot_basis = x_eff

        if self.mode == "int8_convrot":
            fast_out = self._try_cuda_int8_mm(x_eff, eff_tags)
            if fast_out is not None:
                out = fast_out
                if self.lora_a_buf.numel() > 0 or self._lora_adapters:
                    self._apply_lora_residuals_inplace(out, x, compute_dtype)
                if self.as_svd_u.numel() > 0 and eff_tags is not None:
                    out = self._apply_as_svd_residual(out, x_rot_basis, eff_tags, compute_dtype)
                return out

        if getattr(self, "_comfy_raw_format", None) == "w6a8_int8" and self.cfg.use_triton_w6a8:
            fast_w6 = self._try_triton_w6a8_mm(x_eff, eff_tags, compute_dtype)
            if fast_w6 is not None:
                out = fast_w6
                if self.lora_a_buf.numel() > 0 or self._lora_adapters:
                    self._apply_lora_residuals_inplace(out, x, compute_dtype)
                if self.as_svd_u.numel() > 0 and eff_tags is not None:
                    out = self._apply_as_svd_residual(out, x_rot_basis, eff_tags, compute_dtype)
                return out.to(orig_dtype)

        if self.mode in ("int8_convrot", "w6a8", "w4a8_convrot", "w4a8_fwht32_svd") and (
            getattr(self, "_comfy_raw_format", None) != "nvfp4_awq"
        ):
            x_eff = _quantize_activations_modality_aware(
                x_eff,
                eff_tags,
                protect_audio_tokens=self.cfg.protect_audio_tokens,
                bits=8,
            )

        w_deq = self.dequantize_weight(dtype=compute_dtype).to(device=x.device)
        b = self.bias.to(device=x.device, dtype=compute_dtype) if self.bias is not None else None
        out = F.linear(x_eff.to(compute_dtype), w_deq, b)
        if self.lora_a_buf.numel() > 0 or self._lora_adapters:
            self._apply_lora_residuals_inplace(out, x, compute_dtype)
        if self.as_svd_u.numel() > 0 and eff_tags is not None:
            out = self._apply_as_svd_residual(out, x_rot_basis, eff_tags, compute_dtype)
        return out.to(orig_dtype)


class PTQEngine:
    """Applies PTQ quantization across MiniMax-H3 modules with modality & head protection."""

    def __init__(self, config: QuantConfig | None = None) -> None:
        self.config = config or QuantConfig()

    @staticmethod
    def is_protected_module(name: str) -> bool:
        """Protect input/output heads (`proj_out`, `audio_proj_out`, etc.) and norms from quantization."""
        return any(pat in name for pat in PROTECTED_HEAD_PATTERNS)

    def quantize_linear(
        self,
        linear: nn.Linear,
        cfg: QuantConfig | None = None,
        *,
        act_stats: dict[int, torch.Tensor] | None = None,
        name: str = "",
    ) -> nn.Module:
        eff_cfg = cfg or self.config
        if eff_cfg.protect_output_heads and self.is_protected_module(name):
            return linear
        if eff_cfg.mode in ("bf16", "pruned_bf16"):
            return linear.to(torch.bfloat16) if not self.is_protected_module(name) else linear
        return QuantizedLinear.from_linear(linear, eff_cfg, act_stats=act_stats, name=name)

    def quantize_model(
        self,
        model: nn.Module,
        cfg: QuantConfig | None = None,
        *,
        calib_stats: dict[str, dict[int, torch.Tensor]] | None = None,
    ) -> tuple[nn.Module, dict[str, Any]]:
        eff_cfg = cfg or self.config
        quantized_count = 0
        protected_count = 0

        def _replace(parent: nn.Module, prefix: str) -> None:
            nonlocal quantized_count, protected_count
            for child_name, child in list(parent.named_children()):
                full_name = f"{prefix}.{child_name}" if prefix else child_name
                if isinstance(child, nn.Linear):
                    if eff_cfg.protect_output_heads and self.is_protected_module(full_name):
                        protected_count += 1
                        continue
                    act_s = calib_stats.get(full_name) if calib_stats else None
                    new_mod = self.quantize_linear(child, eff_cfg, act_stats=act_s, name=full_name)
                    if new_mod is not child:
                        setattr(parent, child_name, new_mod)
                        quantized_count += 1
                    else:
                        quantized_count += 1
                else:
                    _replace(child, full_name)

        _replace(model, "")
        attach_token_tags_hook(model)
        report = {
            "mode": eff_cfg.mode,
            "group_size": eff_cfg.group_size,
            "double_quant": eff_cfg.double_quant,
            "quantized_layers": quantized_count,
            "protected_layers": protected_count,
            "protect_audio_tokens": eff_cfg.protect_audio_tokens,
            "backend_path": (
                "cu130"
                if has_cu130_kernels()
                else ("triton_fallback" if has_triton() else "pytorch_fallback")
            ),
            "estimated_vram_bytes": self.estimate_vram_bytes(model),
        }
        return model, report

    @staticmethod
    def estimate_vram_bytes(model: nn.Module) -> int:
        total = 0
        for p in model.parameters():
            total += p.numel() * p.element_size()
        for b in model.buffers():
            total += b.numel() * b.element_size()
        return total


@torch.no_grad()
def build_as_svd_residual(
    w_bf16: torch.Tensor,
    w_quant_rot: torch.Tensor,
    audio_acts: torch.Tensor,
    *,
    basis_rank: int = 64,
    residual_rank: int = 16,
    rotation_block_size: int = 256,
    convrot_kind: str = "b4_kronecker",
    smooth_scales: torch.Tensor | None = None,
    pre_quant_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute closed-form `PROP-08A` Audio-Subspace-Weighted SVD residual `(U_a, V_a)`.

    Uses thin SVD on `M <= 2048` sampled audio activation rows (`~22-58 MB/layer`) instead of
    materializing `300 x [14336, 14336]` FP32 covariance matrices (`~180 GB`).
    Inputs `x_aud_rot` in `QuantizedLinear` are already post-scale & post-ConvRot, matching
    `w_bf16_rot` and `w_quant_rot` in the exact same basis.
    """
    if audio_acts.ndim != 2:
        audio_acts = audio_acts.reshape(-1, audio_acts.shape[-1])
    if audio_acts.shape[0] > 2048:
        idx = torch.linspace(0, audio_acts.shape[0] - 1, steps=2048, dtype=torch.long, device=audio_acts.device)
        audio_acts = audio_acts.index_select(0, idx)

    in_f = int(w_bf16.shape[1])
    x_f = audio_acts.detach().to(torch.float32)
    w_f = w_bf16.detach().to(torch.float32)
    if pre_quant_scale is not None and pre_quant_scale.numel() == in_f:
        pqs = pre_quant_scale.detach().to(device=x_f.device, dtype=torch.float32).view(1, in_f)
        x_f = x_f * pqs
        w_f = w_f / pqs.clamp(min=1e-6)
    if smooth_scales is not None and smooth_scales.numel() == in_f:
        ss = smooth_scales.detach().to(device=x_f.device, dtype=torch.float32).view(1, in_f)
        x_f = x_f / ss.clamp(min=1e-6)
        w_f = w_f * ss

    if rotation_block_size > 0 and in_f % rotation_block_size == 0:
        x_rot = apply_convrot(x_f, block_size=rotation_block_size, kind=convrot_kind)
        w_rot = apply_convrot(w_f, block_size=rotation_block_size, kind=convrot_kind)
    else:
        x_rot = x_f
        w_rot = w_f

    # 1. Activation-weighted orthonormal audio subspace PCA basis (Q_a, Sigma_x) minimizing E[||(dW - UV)x||^2]
    # Sanitize & scale into [-1, 1] before SVD to prevent SLASCL/cuSOLVER overflow on large BF16 FFN spikes.
    x_rot = torch.nan_to_num(x_rot, nan=0.0, posinf=0.0, neginf=0.0)
    x_norm_scale = float(x_rot.abs().amax().item())
    if x_norm_scale <= 0.0:
        out_f = int(w_rot.shape[0])
        k_zero = min(int(residual_rank), out_f, in_f)
        return (
            torch.zeros((out_f, k_zero), dtype=torch.bfloat16, device=w_rot.device),
            torch.zeros((k_zero, in_f), dtype=torch.bfloat16, device=w_rot.device),
        )
    x_svd_in = x_rot / x_norm_scale
    k_basis = min(int(basis_rank), int(x_svd_in.shape[0]), int(x_svd_in.shape[1]))
    q_oversample = min(k_basis + 16, int(x_svd_in.shape[0]), int(x_svd_in.shape[1]))
    if min(x_svd_in.shape) > 128 and q_oversample < min(x_svd_in.shape):
        try:
            _, s_act, v_act = torch.svd_lowrank(x_svd_in, q=q_oversample, niter=4)
            vt_act = v_act.T
        except RuntimeError:
            _, s_act, vt_act = torch.linalg.svd(x_svd_in.cpu(), full_matrices=False)
            s_act = s_act.to(x_rot.device)
            vt_act = vt_act.to(x_rot.device)
    else:
        try:
            _, s_act, vt_act = torch.linalg.svd(x_svd_in, full_matrices=False)
        except RuntimeError:
            _, s_act, vt_act = torch.linalg.svd(x_svd_in.cpu(), full_matrices=False)
            s_act = s_act.to(x_rot.device)
            vt_act = vt_act.to(x_rot.device)
    s_act = s_act * x_norm_scale
    q_a = vt_act[:k_basis].T.contiguous()  # (in_f, k_basis)
    s_keep = s_act[:k_basis]
    s_floor = float(s_keep[0].item()) * 1e-4 if s_keep.numel() > 0 else 1e-6
    s_safe = s_keep.clamp(min=max(s_floor, 1e-6))

    # 2. Weighted projection (dW @ Q_a @ Sigma_x) and closed-form optimal rank-r factorization
    delta_w = torch.nan_to_num(w_rot - w_quant_rot.detach().to(device=w_rot.device, dtype=torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    m_proj = (delta_w @ q_a) * s_safe.unsqueeze(0)  # (out_f, k_basis)
    m_scale = float(m_proj.abs().amax().item())
    if m_scale <= 0.0:
        out_f = int(w_rot.shape[0])
        k_zero = min(int(residual_rank), out_f, in_f)
        return (
            torch.zeros((out_f, k_zero), dtype=torch.bfloat16, device=w_rot.device),
            torch.zeros((k_zero, in_f), dtype=torch.bfloat16, device=w_rot.device),
        )
    m_in = m_proj / m_scale
    try:
        u_p, s_p, vh_p = torch.linalg.svd(m_in, full_matrices=False)
    except RuntimeError:
        u_p, s_p, vh_p = torch.linalg.svd(m_in.cpu(), full_matrices=False)
        u_p, s_p, vh_p = u_p.to(w_rot.device), s_p.to(w_rot.device), vh_p.to(w_rot.device)
    s_p = s_p * m_scale
    k_res = min(int(residual_rank), int(s_p.numel()))
    s_sqrt = torch.sqrt(s_p[:k_res].clamp(min=0.0))
    u_a = (u_p[:, :k_res] * s_sqrt.unsqueeze(0)).to(torch.bfloat16).contiguous()
    v_coeff = (s_sqrt.unsqueeze(1) * vh_p[:k_res]) / s_safe.unsqueeze(0)
    v_a = (v_coeff @ q_a.T).to(torch.bfloat16).contiguous()
    return u_a, v_a


@torch.no_grad()
def export_ma_w4a8_with_as_svd(
    bf16_checkpoint_path: str | Path,
    output_path: str | Path,
    *,
    transformer_config_dir: str | Path | None = None,
    group_size: int = 128,
    rotation_block_size: int = 32,
    convrot_kind: str = "b4_kronecker",
    double_quant: bool = True,
    audio_activations: dict[str, torch.Tensor] | None = None,
    as_svd_rank: int = 16,
    device: str = "cpu",
) -> dict[str, Any]:
    """Offline export of `pruned_bf16` -> `MA-W4A8-g128` (`svd_rank=0`) + optional `AS-SVD` `.pt`.

    Avoids running `30+ min` full-matrix SVD on CPU during inference/benchmark startup (Trap 1 fix).
    """
    from minimax_h3_foundry.models.checkpoint_io import UnifiedCheckpointLoader
    from minimax_h3_foundry.utils.env_guard import validate_path_under_home

    out_p = validate_path_under_home(output_path, allow_missing=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    loader = UnifiedCheckpointLoader()
    model, bundle = loader.load_comfy_transformer(
        bf16_checkpoint_path,
        config_path=transformer_config_dir,
        device=device,
        torch_dtype=torch.bfloat16,
    )

    q_cfg = QuantConfig(
        mode="w4a8_convrot",
        group_size=group_size,
        double_quant=double_quant,
        rotation_block_size=rotation_block_size,
        convrot_kind=convrot_kind,
        svd_rank=0,
        protect_audio_tokens=True,
        protect_output_heads=True,
    )
    engine = PTQEngine(q_cfg)
    # Also protect `token_refiner` in BF16 alongside `proj_out`/`audio_proj_out`/`time_embedder`
    named_mods = dict(model.named_modules())
    orig_bf16_weights: dict[str, torch.Tensor] = {}
    if audio_activations:
        for mod_name in audio_activations:
            mod = named_mods.get(mod_name)
            if isinstance(mod, nn.Linear) and not engine.is_protected_module(mod_name) and "token_refiner" not in mod_name:
                orig_bf16_weights[mod_name] = mod.weight.detach().cpu()

    # Quantize strictly transformer_blocks.* linears (leaving token_refiner & heads in BF16/FP32)
    quantized_layers = 0
    for blk_idx, blk in enumerate(getattr(model, "transformer_blocks", [])):
        _, rep = engine.quantize_model(blk, q_cfg)
        quantized_layers += int(rep["quantized_layers"])

    as_svd_residuals: dict[str, dict[str, torch.Tensor]] = {}
    if audio_activations:
        for name, mod in model.named_modules():
            if isinstance(mod, QuantizedLinear) and name in audio_activations and name in orig_bf16_weights:
                w_q_rot = mod.dequantize_weight(torch.float32)
                u_a, v_a = build_as_svd_residual(
                    orig_bf16_weights[name],
                    w_q_rot,
                    audio_activations[name],
                    residual_rank=as_svd_rank,
                    rotation_block_size=mod.cfg.rotation_block_size if mod._use_rotation else 0,
                    convrot_kind=mod.cfg.convrot_kind,
                    smooth_scales=mod.smooth_scales,
                    pre_quant_scale=mod.pre_quant_scale if mod.pre_quant_scale.numel() > 0 else None,
                )
                mod.set_audio_subspace_residual(u_a, v_a)
                as_svd_residuals[name] = {"U_a": u_a.cpu(), "V_a": v_a.cpu()}

    payload = {
        "format": "ma_w4a8_pt",
        "quant_config": {
            "mode": q_cfg.mode,
            "group_size": q_cfg.group_size,
            "double_quant": q_cfg.double_quant,
            "rotation_block_size": q_cfg.rotation_block_size,
            "convrot_kind": q_cfg.convrot_kind,
            "svd_rank": 0,
        },
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "adaln_t_table": bundle.adaln_t_table.cpu() if bundle.adaln_t_table is not None else None,
        "norm_out_table": bundle.config.get("_norm_out_table"),
        "t_grid": bundle.t_grid.cpu() if bundle.t_grid is not None else None,
        "qkv_layout": bundle.qkv_layout,
        "as_svd_residuals": as_svd_residuals,
        "quantized_layers": quantized_layers,
    }
    torch.save(payload, out_p)
    return {
        "output_path": str(out_p),
        "quantized_layers": quantized_layers,
        "as_svd_layers": len(as_svd_residuals),
        "size_bytes": out_p.stat().st_size,
    }
