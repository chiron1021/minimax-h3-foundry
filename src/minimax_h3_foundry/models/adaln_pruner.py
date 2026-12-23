"""AdaLN Pruning for MiniMax-H3 (`AdaLN-MSVD` continuous factorization + `adaln_t_table` LUT).

Preserves the Diffusers contract: FP32 `time_embedder` + `F.silu(temb)` is executed
before projecting onto the low-rank manifold `U_r` (`AdaLN-MSVD`), preventing coherent
BF16 rounding bias across all 50 transformer blocks while cutting AdaLN storage from
26.02 GB (BF16) to ~0.31 GB (r=32) / ~0.62 GB (r=64).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.models.checkpoint_io import (
    MINIMAX_H3_MODALITY_NUM,
    AdalnTableModulation,
    TimestepPassthrough,
    UnifiedCheckpointLoader,
)


@dataclass
class AdaLNMSVDConfig:
    """Configuration for continuous input-manifold SVD AdaLN pruning."""

    rank: int = 64
    num_grid_samples: int = 1024
    include_shifts: tuple[float, ...] = (12.0, 3.0, 1.0)
    keep_time_embedder_fp32: bool = True
    modality_num: int = MINIMAX_H3_MODALITY_NUM


class AdaLNMSVDProjection(nn.Module):
    """Factorized continuous AdaLN projection preserving FP32 `F.silu(temb)`.

    Original block computes:
        y = W @ silu(temb).to(W.dtype) + b
    Factorized via orthogonal input-manifold basis `U_r` of shape `(time_embed_dim, rank)`:
        W_tilde = W @ U_r   of shape `(6 * modality_num * hidden_size, rank)`
        z = (F.silu(temb.float()) @ U_r.float()).to(W_tilde.dtype)
        y = F.linear(z, W_tilde, b)
    """

    def __init__(
        self,
        basis_u: torch.Tensor,
        w_tilde: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        hidden_size: int = 5376,
        modality_num: int = MINIMAX_H3_MODALITY_NUM,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.modality_num = int(modality_num)
        self.rank = int(basis_u.shape[1])

        # Keep basis_u in FP32 so `silu(temb) @ U_r` stays in FP32 before casting to BF16/FP16 linear
        self.register_buffer("basis_u", basis_u.detach().to(torch.float32).contiguous(), persistent=True)
        self.w_tilde = nn.Parameter(w_tilde.detach().clone())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        orig_linear: nn.Linear,
        basis_u: torch.Tensor,
        *,
        hidden_size: int = 5376,
        modality_num: int = MINIMAX_H3_MODALITY_NUM,
    ) -> "AdaLNMSVDProjection":
        w = orig_linear.weight.detach()
        u_cast = basis_u.to(device=w.device, dtype=torch.float32)
        w_tilde = (w.to(torch.float32) @ u_cast).to(w.dtype)
        bias = orig_linear.bias.detach() if orig_linear.bias is not None else None
        return cls(
            basis_u=u_cast.cpu(),
            w_tilde=w_tilde,
            bias=bias,
            hidden_size=hidden_size,
            modality_num=modality_num,
        )

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # Strictly evaluate SiLU + manifold projection in FP32 per Diffusers FP32 temb invariant
        temb_fp32 = F.silu(temb.to(torch.float32))
        z_fp32 = temb_fp32 @ self.basis_u.to(device=temb_fp32.device, dtype=torch.float32)
        z = z_fp32.to(self.w_tilde.dtype)
        out = F.linear(z, self.w_tilde, self.bias)
        out = out.view(-1, 6 * self.hidden_size)
        return out.chunk(6, dim=-1)


@torch.no_grad()
def sample_temb_manifold(
    time_proj: nn.Module,
    time_embedder: nn.Module,
    *,
    num_samples: int = 1024,
    shifts: tuple[float, ...] = (12.0, 3.0, 1.0),
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample the continuous 1D trajectory `phi(t) = silu(time_embedder(time_proj(t)))` for `t in [0, 1]`.

    Covers uniform points as well as `shift=12.0` (video) and `shift=3.0` (audio) shifted schedules
    plus exact endpoints `t=0.0`, `t=0.999` (keyframe noise aug), and `t=1.0`.
    """
    if device is None:
        try:
            device = next(time_embedder.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    per_shift = max(8, num_samples // max(1, len(shifts)))
    t_parts: list[torch.Tensor] = [torch.tensor([0.0, 0.999, 1.0], dtype=torch.float32)]
    base_sigmas = torch.linspace(1.0, 0.0, per_shift, dtype=torch.float32)
    for s in shifts:
        shifted_sigmas = (s * base_sigmas) / (1.0 + (s - 1.0) * base_sigmas)
        t_parts.append(1.0 - shifted_sigmas)

    t_all = torch.unique(torch.cat(t_parts), sorted=True).to(device=device)
    # Keep time_embedder evaluation strictly in FP32
    time_embedder_dtype = next(
        (p.dtype for p in time_embedder.parameters()), torch.float32
    )
    proj = time_proj(t_all).to(device=device, dtype=time_embedder_dtype)
    temb = time_embedder(proj).to(torch.float32)
    phi = F.silu(temb)  # (N, time_embed_dim)
    return t_all, phi.transpose(0, 1).contiguous()  # (time_embed_dim, N)


def compute_manifold_svd(phi: torch.Tensor, rank: int = 64) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute truncated SVD `Phi = U S V^T` on the `(time_embed_dim, N)` activation manifold."""
    if phi.ndim != 2:
        raise ValueError(f"Expected 2D manifold matrix (time_embed_dim, N), got {tuple(phi.shape)}")
    max_rank = min(phi.shape[0], phi.shape[1])
    eff_rank = min(int(rank), max_rank)
    if eff_rank < 1:
        raise ValueError(f"rank must be >= 1, got {rank}")

    u, s, _ = torch.linalg.svd(phi.to(torch.float32), full_matrices=False)
    u_r = u[:, :eff_rank].contiguous()
    total_energy = float((s**2).sum().item())
    kept_energy = float((s[:eff_rank] ** 2).sum().item())
    tail_sv = float(s[eff_rank].item()) if eff_rank < s.numel() else 0.0
    stats = {
        "rank": float(eff_rank),
        "total_energy": total_energy,
        "kept_energy_ratio": kept_energy / max(total_energy, 1e-12),
        "tail_singular_value": tail_sv,
        "top_singular_value": float(s[0].item()) if s.numel() > 0 else 0.0,
    }
    return u_r, s, stats


@torch.no_grad()
def measure_adaln_msvd_error(
    orig_linear: nn.Linear,
    msvd_mod: AdaLNMSVDProjection,
    temb_fp32: torch.Tensor,
) -> dict[str, float]:
    """Measure relative L2 approximation error between original AdaLN linear and `AdaLNMSVDProjection`."""
    orig_w_dtype = orig_linear.weight.dtype
    orig_in = F.silu(temb_fp32.to(torch.float32)).to(orig_w_dtype)
    ref_out = orig_linear(orig_in).to(torch.float32)

    approx_chunks = msvd_mod(temb_fp32.to(torch.float32))
    approx_out = torch.cat(approx_chunks, dim=-1).view_as(ref_out).to(torch.float32)

    diff_norm = torch.linalg.vector_norm(approx_out - ref_out, dim=-1)
    ref_norm = torch.linalg.vector_norm(ref_out, dim=-1).clamp(min=1e-8)
    rel_err = diff_norm / ref_norm
    return {
        "max_rel_l2": float(rel_err.max().item()),
        "mean_rel_l2": float(rel_err.mean().item()),
    }


@torch.no_grad()
def prune_transformer_adaln_msvd(
    model: nn.Module,
    *,
    cfg: AdaLNMSVDConfig | None = None,
    rank: int | None = None,
    num_samples: int | None = None,
) -> dict[str, Any]:
    """Apply continuous `AdaLN-MSVD` pruning across all blocks of a Diffusers MiniMax-H3 transformer.

    Preserves FP32 `time_embedder` + `F.silu(temb)` contract!
    """
    cfg = cfg or AdaLNMSVDConfig()
    eff_rank = rank if rank is not None else cfg.rank
    eff_samples = num_samples if num_samples is not None else cfg.num_grid_samples

    if not hasattr(model, "time_proj") or not hasattr(model, "time_embedder"):
        raise AttributeError("Model must expose `time_proj` and `time_embedder` for continuous AdaLN-MSVD.")
    if cfg.keep_time_embedder_fp32:
        model.time_embedder.to(torch.float32)

    _, phi = sample_temb_manifold(
        model.time_proj,
        model.time_embedder,
        num_samples=eff_samples,
        shifts=cfg.include_shifts,
    )
    basis_u, _, svd_stats = compute_manifold_svd(phi, rank=eff_rank)

    blocks = getattr(model, "transformer_blocks", None)
    if blocks is None:
        raise AttributeError("Model must expose `transformer_blocks`.")

    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 5376))
    orig_bytes = 0
    pruned_bytes = 0
    replaced_blocks = 0

    for block in blocks:
        adaln_proj = getattr(block, "adaln_proj", None)
        if adaln_proj is None or not hasattr(adaln_proj, "linear"):
            continue
        orig_linear = adaln_proj.linear
        orig_bytes += orig_linear.weight.numel() * orig_linear.weight.element_size()
        if orig_linear.bias is not None:
            orig_bytes += orig_linear.bias.numel() * orig_linear.bias.element_size()

        msvd_proj = AdaLNMSVDProjection.from_linear(
            orig_linear,
            basis_u,
            hidden_size=hidden_size,
            modality_num=cfg.modality_num,
        )
        pruned_bytes += msvd_proj.w_tilde.numel() * msvd_proj.w_tilde.element_size()
        pruned_bytes += msvd_proj.basis_u.numel() * msvd_proj.basis_u.element_size()
        if msvd_proj.bias is not None:
            pruned_bytes += msvd_proj.bias.numel() * msvd_proj.bias.element_size()

        block.adaln_proj = msvd_proj
        replaced_blocks += 1

    return {
        "method": "adaln_msvd",
        "rank": int(svd_stats["rank"]),
        "replaced_blocks": replaced_blocks,
        "orig_adaln_bytes": orig_bytes,
        "pruned_adaln_bytes": pruned_bytes,
        "compression_ratio": orig_bytes / max(1, pruned_bytes),
        "svd_stats": svd_stats,
        "time_embedder_dtype": str(next(model.time_embedder.parameters()).dtype)
        if any(True for _ in model.time_embedder.parameters())
        else "float32",
    }


@torch.no_grad()
def prune_adaln_to_lookup_table(
    model: nn.Module,
    t_grid: torch.Tensor | None = None,
    *,
    num_grid_points: int = 1001,
    interpolation: str = "cubic",
    attach: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Precompute discrete `adaln_t_table` across `t_grid` (Comfy-Org LUT pruning style).

    Returns `(adaln_t_table, stats)` of shape `(num_blocks, len(t_grid), 6 * 3 * hidden_size)`.
    """
    if not hasattr(model, "time_proj") or not hasattr(model, "time_embedder"):
        raise AttributeError("Model must expose `time_proj` and `time_embedder` to materialize `adaln_t_table`.")
    blocks = getattr(model, "transformer_blocks", None)
    if blocks is None:
        raise AttributeError("Model must expose `transformer_blocks`.")

    hidden_size = int(getattr(getattr(model, "config", None), "hidden_size", 5376))
    device = next(model.time_embedder.parameters()).device
    te_dtype = next(model.time_embedder.parameters()).dtype

    grid = (
        torch.linspace(0.0, 1.0, num_grid_points, dtype=torch.float32, device=device)
        if t_grid is None
        else t_grid.to(device=device, dtype=torch.float32).flatten()
    )
    temb_fp32 = model.time_embedder(model.time_proj(grid).to(dtype=te_dtype)).to(torch.float32)

    tables: list[torch.Tensor] = []
    for block in blocks:
        chunks = block.adaln_proj(temb_fp32)
        # Each chunk is (T * 3, hidden_size); pack back to (T, 6 * 3 * hidden_size)
        stacked = torch.cat(chunks, dim=-1).view(grid.numel(), -1)
        tables.append(stacked.cpu())

    adaln_t_table = torch.stack(tables, dim=0)  # (num_blocks, T, 18 * hidden)

    if attach:
        UnifiedCheckpointLoader.attach_adaln_t_table(
            model,
            adaln_t_table,
            t_grid=grid.cpu(),
            interpolation=interpolation,  # type: ignore[arg-type]
            table_dtype=None,
        )

    stats = {
        "method": "adaln_t_table",
        "table_shape": tuple(adaln_t_table.shape),
        "table_bytes": adaln_t_table.numel() * adaln_t_table.element_size(),
        "num_grid_points": int(grid.numel()),
        "attached": attach,
    }
    return adaln_t_table, stats
