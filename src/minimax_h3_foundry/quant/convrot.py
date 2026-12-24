"""Block-32 Regular Hadamard / FWHT-32 Rotation & Modality-Aware Smoothing (`ConvRot`).

Implements:
- Normalized Sylvester-Hadamard matrix `H_n` (`H^T H = I`) for `block_size=32`.
- Exact butterfly `fwht_block(x, block_size=32)` along the last dimension.
- Modality-aware SmoothQuant channel scaling (`0.45 Video + 0.20 Text + 0.35 Audio`)
  so the 1.25% audio stream (`token_tags == 2`) is not drowned out by 98.4% video outliers.
- `convrot_transform_weights`: exact algebraic invariance `(fwht(x / s)) @ (fwht(W * s))^T == x @ W^T`.
"""

from __future__ import annotations

import math
from functools import lru_cache

import torch


def _is_power_of_two(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


@lru_cache(maxsize=16)
def _cached_hadamard_cpu(n: int, normalized: bool) -> torch.Tensor:
    if not _is_power_of_two(n):
        raise ValueError(f"Hadamard matrix size must be a power of 2, got {n}.")
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat(
            [
                torch.cat([h, h], dim=1),
                torch.cat([h, -h], dim=1),
            ],
            dim=0,
        )
    if normalized:
        h = h / math.sqrt(float(n))
    return h


def hadamard_matrix(
    n: int = 32,
    *,
    normalized: bool = True,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return an `(n, n)` Sylvester Walsh-Hadamard matrix (`H^T H = I` when `normalized=True`)."""
    base = _cached_hadamard_cpu(int(n), bool(normalized))
    return base.to(device=device, dtype=dtype)


def fwht_block(x: torch.Tensor, block_size: int = 32, *, pad_if_needed: bool = False) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last axis in blocks of `block_size`.

    Uses `log2(block_size)` exact butterfly stages in float32, guaranteeing orthogonality:
    `fwht_block(fwht_block(x, 32), 32) == x` up to float32 rounding.
    """
    if not _is_power_of_two(block_size):
        raise ValueError(f"block_size must be a power of 2, got {block_size}.")
    orig_dtype = x.dtype
    last_dim = x.shape[-1]
    pad_len = 0
    if last_dim % block_size != 0:
        if not pad_if_needed:
            raise ValueError(
                f"Last dimension {last_dim} is not divisible by block_size={block_size}. "
                "MiniMax-H3 hidden dims (5376, 7168, 14336, 5120, 2688) are all divisible by 32."
            )
        pad_len = block_size - (last_dim % block_size)
        x = torch.nn.functional.pad(x, (0, pad_len))

    cur_dim = x.shape[-1]
    num_blocks = cur_dim // block_size
    y = x.to(torch.float32).reshape(*x.shape[:-1], num_blocks, block_size)

    stages = int(math.log2(block_size))
    step = 1
    for _ in range(stages):
        y_view = y.reshape(*y.shape[:-1], block_size // (2 * step), 2, step)
        a = y_view[..., 0, :]
        b = y_view[..., 1, :]
        y = torch.cat([a + b, a - b], dim=-1).reshape(*y.shape[:-1], block_size)
        step *= 2

    y = y * (1.0 / math.sqrt(float(block_size)))
    out = y.reshape(*x.shape[:-1], cur_dim)
    if pad_len > 0:
        out = out[..., :last_dim]
    return out.to(orig_dtype)


def _is_power_of_four(n: int) -> bool:
    return n >= 4 and _is_power_of_two(n) and ((n.bit_length() - 1) % 2 == 0)


@lru_cache(maxsize=8)
def _cached_b4_kronecker_cpu(n: int) -> torch.Tensor:
    if not _is_power_of_four(n):
        raise ValueError(f"Comfy-Org B4 Kronecker size must be a power of 4 >= 4, got {n}.")
    b4 = 0.5 * torch.tensor(
        [
            [1.0, 1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    mat = b4
    while mat.shape[0] < n:
        mat = torch.kron(mat, b4)
    return mat


def comfy_b4_kronecker_matrix(
    n: int = 256,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return Comfy-Org Kronecker rotation matrix `K_n = B_4^{\\otimes k}` (`K^T K = I`)."""
    return _cached_b4_kronecker_cpu(int(n)).to(device=device, dtype=dtype)


_B4_DEVICE_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_cached_b4_matrix(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(n), str(device), dtype)
    mat = _B4_DEVICE_CACHE.get(key)
    if mat is None:
        mat = _cached_b4_kronecker_cpu(int(n)).to(device=device, dtype=dtype).contiguous()
        _B4_DEVICE_CACHE[key] = mat
    return mat


def b4_kronecker_block(
    x: torch.Tensor,
    block_size: int = 256,
    *,
    pad_if_needed: bool = False,
) -> torch.Tensor:
    """Fast Comfy-Org `B_4^{\\otimes k}` block transform along the last axis.

    Matches `x @ K_n` (and `x @ K_n^T` since `B_4` is symmetric involutory) for
    `block_size in {4, 16, 64, 256, 1024, ...}`. Uses a single cached Tensor-Core
    GEMM on CUDA for `block_size <= 1024` to avoid multi-GB FP32 intermediate spikes.
    """
    if not _is_power_of_four(block_size):
        raise ValueError(f"block_size must be a power of 4 >= 4 for b4_kronecker, got {block_size}.")
    orig_dtype = x.dtype
    last_dim = x.shape[-1]
    pad_len = 0
    if last_dim % block_size != 0:
        if not pad_if_needed:
            raise ValueError(f"Last dimension {last_dim} is not divisible by block_size={block_size}.")
        pad_len = block_size - (last_dim % block_size)
        x = torch.nn.functional.pad(x, (0, pad_len))

    cur_dim = x.shape[-1]
    if x.is_cuda and block_size <= 1024 and orig_dtype in (torch.bfloat16, torch.float16, torch.float32):
        mat = _get_cached_b4_matrix(block_size, x.device, orig_dtype)
        out = torch.matmul(x.reshape(-1, block_size), mat).reshape(*x.shape[:-1], cur_dim)
        return out[..., :last_dim] if pad_len > 0 else out

    num_blocks = cur_dim // block_size
    y = x.to(torch.float32).reshape(*x.shape[:-1], num_blocks, block_size)

    stages = (block_size.bit_length() - 1) // 2
    stride = 1
    for _ in range(stages):
        y_view = y.reshape(*y.shape[:-1], block_size // (4 * stride), 4, stride)
        a0, a1, a2, a3 = y_view.unbind(dim=-2)
        s_all = 0.5 * (a0 + a1 + a2 + a3)
        y = torch.stack([s_all - a3, s_all - a2, s_all - a1, s_all - a0], dim=-2).reshape(
            *y.shape[:-1], block_size
        )
        stride *= 4

    out = y.reshape(*x.shape[:-1], cur_dim)
    if pad_len > 0:
        out = out[..., :last_dim]
    return out.to(orig_dtype)


def apply_convrot(
    x: torch.Tensor,
    block_size: int = 32,
    *,
    kind: str = "sylvester",
    pad_if_needed: bool = False,
) -> torch.Tensor:
    """Dispatch block rotation (`'sylvester'` FWHT or `'b4_kronecker'` / `'comfy_b4'`)."""
    norm_kind = (kind or "sylvester").lower().strip()
    if norm_kind in ("b4_kronecker", "comfy_b4", "kronecker_b4"):
        if _is_power_of_four(block_size):
            return b4_kronecker_block(x, block_size=block_size, pad_if_needed=pad_if_needed)
        # Fallback if a non-power-of-4 block size (e.g., 32) is passed without explicit sylvester override
        return fwht_block(x, block_size=block_size, pad_if_needed=pad_if_needed)
    return fwht_block(x, block_size=block_size, pad_if_needed=pad_if_needed)


def compute_modality_aware_smooth_scales(
    act_stats: dict[int, torch.Tensor],
    weight: torch.Tensor,
    *,
    alpha: float = 0.5,
    modality_weights: dict[int, float] | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Compute modality-stratified SmoothQuant/ConvRot channel scales `(in_features,)`.

    Instead of letting 98.4% video rows dominate activation channel maxes, weights
    modality statistics by `{0 (video): 0.45, 1 (text): 0.20, 2 (audio): 0.35}`.
    """
    in_features = weight.shape[1]
    mod_w = modality_weights or {0: 0.45, 1: 0.20, 2: 0.35}

    blended_act: torch.Tensor | None = None
    total_w = 0.0
    for tag, stat in act_stats.items():
        if stat is None:
            continue
        w_tag = float(mod_w.get(int(tag), 0.1))
        s_fp32 = stat.detach().to(device=weight.device, dtype=torch.float32).reshape(-1)
        if s_fp32.numel() != in_features:
            raise ValueError(f"Expected act_stats of length {in_features}, got {s_fp32.numel()} for tag={tag}")
        if blended_act is None:
            blended_act = w_tag * s_fp32.abs()
        else:
            # Blend weighted max/L-inf statistics preserving audio salience
            blended_act = torch.maximum(blended_act, s_fp32.abs()) * 0.5 + (blended_act + w_tag * s_fp32.abs()) * 0.5
        total_w += w_tag

    if blended_act is None:
        return torch.ones(in_features, dtype=torch.float32, device=weight.device)

    if total_w > 0:
        blended_act = blended_act / max(total_w, eps)

    w_col_max = weight.detach().to(torch.float32).abs().amax(dim=0).clamp(min=eps)
    act_pow = blended_act.clamp(min=eps).pow(float(alpha))
    w_pow = w_col_max.pow(1.0 - float(alpha))
    scales = (act_pow / w_pow).clamp(min=eps, max=1e4)
    return scales


def convrot_transform_weights(
    weight: torch.Tensor,
    *,
    block_size: int = 32,
    smooth_scales: torch.Tensor | None = None,
    pad_if_needed: bool = False,
    kind: str = "sylvester",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply SmoothQuant scaling + orthogonal block rotation to `(out, in)` weight.

    Returns `(rotated_weight, smooth_scales)` such that:
    `apply_convrot(x / smooth_scales, kind=kind) @ rotated_weight.T == x @ weight.T`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(weight.shape)}")
    in_features = weight.shape[1]
    if smooth_scales is None:
        scales = torch.ones(in_features, dtype=torch.float32, device=weight.device)
    else:
        scales = smooth_scales.detach().to(device=weight.device, dtype=torch.float32).reshape(-1)
        if scales.numel() != in_features:
            raise ValueError(f"smooth_scales length {scales.numel()} != in_features {in_features}")

    w_scaled = weight.to(torch.float32) * scales.unsqueeze(0)
    w_rot = apply_convrot(w_scaled, block_size=block_size, kind=kind, pad_if_needed=pad_if_needed)
    return w_rot.to(weight.dtype), scales
