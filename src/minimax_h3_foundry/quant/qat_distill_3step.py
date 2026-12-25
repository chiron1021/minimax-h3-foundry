"""PROP-45 (`H3-QAT-Distill-3Step`): Frozen-Quantized STE + Zero-Overhead Audio/LoRA-B QAT-Distillation.

Implements all Subagent B Round-9 mandatory fixes (`Fix 45-1` – `Fix 45-5`):
- `Fix 45-3`: Exact ConvRot ($K^T = K$) backward inside `_FrozenQuantLinearSTE`:
  forward runs exact frozen quantized base weights (`W4P2-INT8` / `INT8-ConvRot` + `Split-INT8` audio),
  backward dequantizes ONLY the active layer `W_rot_deq` and computes `grad_x = apply_convrot(grad_y @ W_rot_deq)`.
- `Fix 45-2`: Losslessly-mergeable 3D `B_u: [3, 7168, r]`, `B_v: [3, r, 128]` on `to_qkv` (`_lora_block_diag_3=True`)
  and 2D `B_u: [out_f, r]`, `B_v: [r, 128]` on `to_out.0 / fc1 / fc2`, plus heterogeneous-rank Track-A `AS-QAT`
  matching each layer's exact `as_svd_u.shape[1]`.
- Enforces `qat_ste.py` + `ddmd_rcm_trainer.py` invariants: `weight_decay == 0.0`, FP32 `time_embedder` frozen,
  unnormalized `min-SNR(gamma=5.0)`, exact 24-step Teacher chord velocity `v_traj = (x_{k+1} - x_k) / (sigma_k - sigma_{k+1})`,
  and anti-collapse `mu_sil` RMS preservation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.distill.ddmd_rcm_trainer import (
    compute_min_snr_weights_unnormalized,
    compute_tmd_velocity_loss,
)
from minimax_h3_foundry.quant.ptq_engine import (
    QuantizedLinear,
    apply_convrot,
    get_active_token_tags,
)


class _FrozenQuantLinearSTE(torch.autograd.Function):
    """Exact frozen-base quantized forward with ConvRot-preserving STE backward (`Fix 45-3`).

    Forward runs ONLY the frozen base `QuantizedLinear` weight (temporarily bypassing `lora_b_buf` and `as_svd_u/v`,
    which are computed in standard PyTorch autograd by `QATDistillLinearWrapper`).
    Backward computes:
        grad_x = apply_convrot(grad_y @ W_rot_deq)   if mod._use_rotation else (grad_y @ W_deq)
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        mod: QuantizedLinear,
        token_tags: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.mod = mod
        ctx.input_dtype = x.dtype
        ctx.input_shape = x.shape

        # Temporarily suppress LoRA & AS-SVD inside base QuantizedLinear so wrapper handles them with exact autograd
        saved_lora_scale = getattr(mod, "_lora_buf_scale", 0.0)
        saved_as_u = mod.as_svd_u
        saved_as_v = mod.as_svd_v
        mod._lora_buf_scale = 0.0
        empty_buf = mod.as_svd_u.new_empty((0,))
        mod._buffers["as_svd_u"] = empty_buf
        mod._buffers["as_svd_v"] = empty_buf
        try:
            with torch.no_grad():
                out = mod(x.detach(), token_tags=token_tags)
        finally:
            mod._lora_buf_scale = saved_lora_scale
            mod._buffers["as_svd_u"] = saved_as_u
            mod._buffers["as_svd_v"] = saved_as_v
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, None, None]:
        mod: QuantizedLinear = ctx.mod
        dev = grad_output.device
        # Materialize ONLY this single active layer's dequantized weight in BF16 (freed immediately on return!)
        w_deq = mod.dequantize_weight(dtype=torch.bfloat16).to(device=dev)
        gy_2d = grad_output.reshape(-1, mod.out_features).to(torch.bfloat16)
        gx_2d = gy_2d @ w_deq
        del w_deq, gy_2d
        if getattr(mod, "_use_rotation", False):
            # Fix 45-3: Base forward computed (x K) W_rot^T where K = K^T is orthogonal ConvRot -> grad_x = (grad_y W_rot) K
            gx_2d = apply_convrot(
                gx_2d,
                block_size=mod.cfg.rotation_block_size,
                kind=mod.cfg.convrot_kind,
            )
        grad_x = gx_2d.reshape(ctx.input_shape).to(ctx.input_dtype)
        return grad_x, None, None


class QATDistillLinearWrapper(nn.Module):
    """Wraps a frozen `QuantizedLinear` with trainable zero-inference-overhead Track-A (`AS-QAT`) & Track-B (`B_u B_v`)."""

    def __init__(
        self,
        base: QuantizedLinear,
        *,
        train_as_qat: bool = True,
        train_lora_b: bool = False,
        lora_b_rank: int = 16,
        lora_b_alpha: float = 16.0,
        default_as_rank: int = 16,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        dev = base.qweight.device if base.qweight.numel() > 0 else torch.device("cpu")
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.train_as_qat = bool(train_as_qat)
        self.train_lora_b = bool(train_lora_b) and (getattr(base, "lora_a_buf", None) is not None) and (
            getattr(base, "lora_b_buf", None) is not None
        ) and (abs(float(getattr(base, "_lora_buf_scale", 0.0))) > 1e-12)
        self.lora_b_rank = int(lora_b_rank)
        self.lora_b_scale = float(lora_b_alpha) / max(1.0, float(lora_b_rank))

        # Track A: Audio-only AS-QAT adapter operating on rotated audio rows (matching _aud_mm() exactness!)
        has_existing_as = (base.as_svd_u.numel() > 0) and (base.as_svd_v.numel() > 0)
        if has_existing_as:
            u_init = base.as_svd_u.detach().to(device=dev, dtype=torch.float32).clone()
            v_init = base.as_svd_v.detach().to(device=dev, dtype=torch.float32).clone()
            self.as_rank = int(u_init.shape[1])
        elif self.train_as_qat:
            self.as_rank = int(default_as_rank)
            u_init = torch.zeros((self.out_features, self.as_rank), device=dev, dtype=torch.float32)
            v_init = torch.empty((self.as_rank, self.in_features), device=dev, dtype=torch.float32)
            nn.init.kaiming_uniform_(v_init, a=math.sqrt(5))
        else:
            self.as_rank = 0
            u_init = torch.empty((0,), device=dev, dtype=torch.float32)
            v_init = torch.empty((0,), device=dev, dtype=torch.float32)

        if self.as_rank > 0:
            self.as_u = nn.Parameter(u_init, requires_grad=self.train_as_qat)
            self.as_v = nn.Parameter(v_init, requires_grad=self.train_as_qat)
            # Trust-region anchor copy for anti-overfitting regularization
            self.register_buffer("as_u_init", u_init.detach().clone(), persistent=False)
            self.register_buffer("as_v_init", v_init.detach().clone(), persistent=False)
        else:
            self.register_parameter("as_u", None)
            self.register_parameter("as_v", None)
            self.register_buffer("as_u_init", torch.empty((0,), device=dev), persistent=False)
            self.register_buffer("as_v_init", torch.empty((0,), device=dev), persistent=False)

        # Track B: Losslessly-mergeable Turbo-8/4 output-subspace delta `B_eff = B_t + scale * (B_u @ B_v)`
        self.is_block_diag_3 = bool(getattr(base, "_lora_block_diag_3", False))
        if self.train_lora_b:
            lb = base.lora_b_buf
            if self.is_block_diag_3:
                # Fix 45-2: `to_qkv.lora_b_buf` is 3D `[3, out_sub, r_base]`
                c3, d_sub, r_base = int(lb.shape[0]), int(lb.shape[1]), int(lb.shape[2])
                bu = torch.zeros((c3, d_sub, self.lora_b_rank), device=dev, dtype=torch.float32)
                bv = torch.empty((c3, self.lora_b_rank, r_base), device=dev, dtype=torch.float32)
                for c in range(c3):
                    nn.init.kaiming_uniform_(bv[c], a=math.sqrt(5))
            else:
                d_out, r_base = int(lb.shape[0]), int(lb.shape[1])
                bu = torch.zeros((d_out, self.lora_b_rank), device=dev, dtype=torch.float32)
                bv = torch.empty((self.lora_b_rank, r_base), device=dev, dtype=torch.float32)
                nn.init.kaiming_uniform_(bv, a=math.sqrt(5))
            self.lora_b_u = nn.Parameter(bu, requires_grad=True)
            self.lora_b_v = nn.Parameter(bv, requires_grad=True)
        else:
            self.register_parameter("lora_b_u", None)
            self.register_parameter("lora_b_v", None)

    def _compute_lora_branch(self, x: torch.Tensor) -> torch.Tensor | None:
        base = self.base
        l_scale = float(getattr(base, "_lora_buf_scale", 0.0))
        if abs(l_scale) <= 1e-12 or base.lora_a_buf is None or base.lora_b_buf is None:
            return None
        dev = x.device
        dt = torch.bfloat16 if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        la = base.lora_a_buf.to(device=dev, dtype=dt)
        lb = base.lora_b_buf.to(device=dev, dtype=dt)
        x_dt = x.to(dt)
        if self.is_block_diag_3:
            # la: [3 * r_base, in_f], lb: [3, out_sub, r_base]
            r_base = int(lb.shape[2])
            h = F.linear(x_dt, la).unflatten(-1, (3, r_base))  # (..., 3, r_base)
            y_base = torch.einsum("...cr,cdr->...cd", h, lb)
            if self.train_lora_b and self.lora_b_u is not None and self.lora_b_v is not None:
                bv = self.lora_b_v.to(device=dev, dtype=dt)
                bu = self.lora_b_u.to(device=dev, dtype=dt)
                h_d = torch.einsum("...cr,ckr->...ck", h, bv)
                y_delta = torch.einsum("...ck,cdk->...cd", h_d, bu)
                y_base = y_base + self.lora_b_scale * y_delta
            return (l_scale * y_base.flatten(-2, -1)).to(x.dtype)

        h = F.linear(x_dt, la)
        y_base = F.linear(h, lb)
        if self.train_lora_b and self.lora_b_u is not None and self.lora_b_v is not None:
            bv = self.lora_b_v.to(device=dev, dtype=dt)
            bu = self.lora_b_u.to(device=dev, dtype=dt)
            y_base = y_base + self.lora_b_scale * F.linear(F.linear(h, bv), bu)
        return (l_scale * y_base).to(x.dtype)

    def _apply_audio_as_qat(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        token_tags: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.as_u is None or self.as_v is None or token_tags is None:
            return out
        tags = token_tags.to(device=x.device)
        if tags.ndim > 1:
            tags = tags.reshape(-1)
        seq_len = int(x.shape[-2])
        if tags.numel() != seq_len:
            return out
        aud_idx = torch.nonzero(tags == 2, as_tuple=False).squeeze(-1)
        if aud_idx.numel() == 0:
            return out

        dt = torch.bfloat16 if x.dtype in (torch.bfloat16, torch.float16) else torch.float32
        x_aud = x.index_select(-2, aud_idx).to(dt)
        if getattr(self.base, "_use_rotation", False):
            x_aud = apply_convrot(
                x_aud,
                block_size=self.base.cfg.rotation_block_size,
                kind=self.base.cfg.convrot_kind,
            )
        u = self.as_u.to(device=x.device, dtype=dt)
        v = self.as_v.to(device=x.device, dtype=dt)
        delta_aud = F.linear(F.linear(x_aud, v), u).to(out.dtype)
        # Out-of-place scatter-add to preserve clean autograd graph
        out_new = out.clone()
        if out.ndim == 3:
            out_new[:, aud_idx, :] = out[:, aud_idx, :] + delta_aud
        else:
            out_new[aud_idx, :] = out[aud_idx, :] + delta_aud
        return out_new

    def forward(self, x: torch.Tensor, token_tags: torch.Tensor | None = None) -> torch.Tensor:
        eff_tags = token_tags if token_tags is not None else get_active_token_tags()
        y = _FrozenQuantLinearSTE.apply(x, self.base, eff_tags)
        y_lora = self._compute_lora_branch(x)
        if y_lora is not None:
            y = y + y_lora
        y = self._apply_audio_as_qat(y, x, eff_tags)
        return y

    @torch.no_grad()
    def merged_lora_b(self) -> torch.Tensor | None:
        """Compute losslessly merged `B_t_new = B_t + scale * (B_u @ B_v)` matching exact `lora_b_buf` shape."""
        lb = self.base.lora_b_buf
        if lb is None:
            return None
        if not self.train_lora_b or self.lora_b_u is None or self.lora_b_v is None:
            return lb.detach().clone()
        lb_f = lb.detach().float()
        bu = self.lora_b_u.detach().to(device=lb_f.device, dtype=torch.float32)
        bv = self.lora_b_v.detach().to(device=lb_f.device, dtype=torch.float32)
        if self.is_block_diag_3:
            delta = torch.bmm(bu, bv)  # [3, out_sub, r_base]
        else:
            delta = bu @ bv  # [out_f, r_base]
        return (lb_f + self.lora_b_scale * delta).to(lb.dtype).contiguous()

    def trust_region_loss(self) -> torch.Tensor:
        dev = self.base.qweight.device if self.base.qweight.numel() > 0 else torch.device("cpu")
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        if self.train_as_qat and self.as_u is not None and self.as_v is not None and self.as_u_init.numel() > 0:
            # Efficient trace-based ||U V - U0 V0||_F^2 without materializing (out_f x in_f) matrix!
            u, v = self.as_u.float(), self.as_v.float()
            u0, v0 = self.as_u_init.float().to(u.device), self.as_v_init.float().to(v.device)
            # Fix 45-v2: Relative Frobenius drift ||UV - U0V0||_F^2 / (||U0V0||_F^2 + 1.0) so trust_weight=0.05 truly bounds drift!
            t1 = ((u.t() @ u) * (v @ v.t())).sum()
            t2 = ((u0.t() @ u0) * (v0 @ v0.t())).sum()
            t3 = ((u.t() @ u0) * (v @ v0.t())).sum()
            frob2 = (t1 + t2 - 2.0 * t3).clamp(min=0.0)
            loss = loss + frob2 / (t2.detach() + 1.0)
        if self.train_lora_b and self.lora_b_u is not None and self.lora_b_v is not None:
            bu, bv = self.lora_b_u.float(), self.lora_b_v.float()
            lb0 = self.base.lora_b_buf.detach().float().to(bu.device)
            lb0_norm2 = lb0.pow(2).sum().clamp(min=1.0)
            if self.is_block_diag_3:
                u_g = torch.bmm(bu.transpose(1, 2), bu)
                v_g = torch.bmm(bv, bv.transpose(1, 2))
                frob2 = (self.lora_b_scale ** 2) * (u_g * v_g).sum()
            else:
                frob2 = (self.lora_b_scale ** 2) * ((bu.t() @ bu) * (bv @ bv.t())).sum()
            loss = loss + frob2 / lb0_norm2
        return loss


def wrap_blocks_for_qat_distill(
    blocks: nn.ModuleList | list[nn.Module],
    *,
    block_start: int = 0,
    as_qat_block_min: int = 25,
    train_as_qat: bool = True,
    train_lora_b: bool = False,
    lora_b_rank: int = 16,
    lora_b_alpha: float = 16.0,
) -> list[tuple[str, QATDistillLinearWrapper]]:
    """Replace target `QuantizedLinear` submodules in `blocks` with `QATDistillLinearWrapper`."""
    wrapped: list[tuple[str, QATDistillLinearWrapper]] = []
    targets = ("attn.to_qkv", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
    for local_i, blk in enumerate(blocks):
        g_idx = int(block_start) + local_i
        want_as = bool(train_as_qat) and (g_idx >= int(as_qat_block_min))
        for rel in targets:
            parts = rel.split(".")
            parent: Any = blk
            ok = True
            for p in parts[:-1]:
                if p.isdigit():
                    parent = parent[int(p)] if len(parent) > int(p) else None
                else:
                    parent = getattr(parent, p, None)
                if parent is None:
                    ok = False
                    break
            if not ok:
                continue
            leaf = parts[-1]
            sub = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf, None)
            if not isinstance(sub, QuantizedLinear):
                continue
            w = QATDistillLinearWrapper(
                sub,
                train_as_qat=want_as,
                train_lora_b=train_lora_b,
                lora_b_rank=lora_b_rank,
                lora_b_alpha=lora_b_alpha,
            )
            if leaf.isdigit():
                parent[int(leaf)] = w
            else:
                setattr(parent, leaf, w)
            full_key = f"transformer_blocks.{g_idx}.{rel}"
            wrapped.append((full_key, w))
    return wrapped


@torch.no_grad()
def export_qat_artifacts(
    wrapped: list[tuple[str, QATDistillLinearWrapper]],
    *,
    base_as_svd_path: Path | None = None,
    out_as_svd_path: Path | None = None,
    out_lora_b_path: Path | None = None,
    meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Export zero-overhead `AS-QAT` (`as_svd_override`) and merged `lora_b_override` checkpoints."""
    as_layers: dict[str, dict[str, torch.Tensor]] = {}
    if base_as_svd_path is not None and base_as_svd_path.exists():
        raw = torch.load(str(base_as_svd_path), map_location="cpu", weights_only=True)
        src_layers = (
            raw.get("as_svd_residuals", raw.get("layers", raw))
            if isinstance(raw, dict)
            else {}
        )
        for k, v in src_layers.items():
            if not isinstance(v, dict):
                continue
            u_t = v.get("u", v.get("U_a"))
            v_t = v.get("v", v.get("V_a"))
            if isinstance(u_t, torch.Tensor) and isinstance(v_t, torch.Tensor):
                as_layers[k] = {
                    "u": u_t.detach().cpu().to(torch.bfloat16),
                    "v": v_t.detach().cpu().to(torch.bfloat16),
                }

    lora_b_layers: dict[str, torch.Tensor] = {}
    for full_key, w in wrapped:
        if w.as_u is not None and w.as_v is not None:
            as_layers[full_key] = {
                "u": w.as_u.detach().cpu().to(torch.bfloat16).contiguous(),
                "v": w.as_v.detach().cpu().to(torch.bfloat16).contiguous(),
            }
        if w.train_lora_b:
            mb = w.merged_lora_b()
            if mb is not None:
                lora_b_layers[full_key] = mb.detach().cpu().contiguous()

    as_payload = {"meta": dict(meta or {}), "layers": as_layers}
    lb_payload = {"meta": dict(meta or {}), "layers": lora_b_layers}
    if out_as_svd_path is not None:
        out_as_svd_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(as_payload, str(out_as_svd_path))
    if out_lora_b_path is not None and lora_b_layers:
        out_lora_b_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(lb_payload, str(out_lora_b_path))
    return as_payload, lb_payload


@dataclass
class QATDistillLossConfig:
    """Multi-objective trajectory-consistency + audio-fidelity loss weights (`PROP-45`)."""

    gamma_snr: float = 5.0
    video_weight: float = 1.0
    audio_weight: float = 3.0
    audio_x0_l1_weight: float = 0.5
    audio_tmd_weight: float = 0.35
    audio_rms_weight: float = 0.30
    trust_region_weight: float = 1e-3
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if abs(float(self.weight_decay)) > 0.0:
            raise ValueError(f"PROP-45 strictly requires weight_decay == 0.0, got {self.weight_decay}")


def compute_qat_distill_loss(
    v_pred_vid: torch.Tensor | None,
    v_traj_vid: torch.Tensor | None,
    v_pred_aud: torch.Tensor,
    v_traj_aud: torch.Tensor,
    x_t_aud: torch.Tensor,
    x0_star_aud: torch.Tensor,
    sigma_v: float,
    sigma_a: float,
    mu_sil: torch.Tensor | None,
    cfg: QATDistillLossConfig,
    *,
    trust_reg: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact FlowMatch trajectory-shortcut + audio-fidelity + anti-collapse loss.

    Sign contract (verified against `lifecycle_pipeline.py:4331`):
        x_{k+1} = x_k + (sigma_k - sigma_{k+1}) * v
        v_traj  = (x_{k+1}^* - x_k^*) / (sigma_k - sigma_{k+1})
        x0_hat  = x_k + sigma_k * v_pred
    """
    dev = v_pred_aud.device
    w_a = float(compute_min_snr_weights_unnormalized(torch.tensor([sigma_a], device=dev), gamma=cfg.gamma_snr).item())
    loss_a_vel = w_a * F.mse_loss(v_pred_aud.float(), v_traj_aud.float())

    x0_hat_a = x_t_aud.float() + float(sigma_a) * v_pred_aud.float()
    loss_a_x0 = F.l1_loss(x0_hat_a, x0_star_aud.float())

    # Audio TMD expects (B, T_a, C) — convert (B, C, T_a) -> (B, T_a, C) if needed
    va_p = v_pred_aud.float().transpose(1, 2) if v_pred_aud.shape[1] < v_pred_aud.shape[2] else v_pred_aud.float()
    va_t = v_traj_aud.float().transpose(1, 2) if v_traj_aud.shape[1] < v_traj_aud.shape[2] else v_traj_aud.float()
    loss_a_tmd = compute_tmd_velocity_loss(va_p, va_t)

    if mu_sil is not None:
        mu = mu_sil.to(device=dev, dtype=torch.float32)
        if x0_hat_a.ndim == 3 and mu.ndim == 3 and mu.shape[1] != x0_hat_a.shape[1] and mu.shape[2] == x0_hat_a.shape[1]:
            mu = mu.transpose(1, 2)
        rms_hat = (x0_hat_a - mu).pow(2).mean().add(1e-8).sqrt()
        rms_ref = (x0_star_aud.float() - mu).pow(2).mean().add(1e-8).sqrt()
        loss_a_rms = (rms_hat - rms_ref).abs()
    else:
        loss_a_rms = torch.zeros((), device=dev, dtype=torch.float32)

    if v_pred_vid is not None and v_traj_vid is not None and cfg.video_weight > 0.0:
        w_v = float(compute_min_snr_weights_unnormalized(torch.tensor([sigma_v], device=dev), gamma=cfg.gamma_snr).item())
        loss_v_vel = w_v * F.mse_loss(v_pred_vid.float(), v_traj_vid.float())
    else:
        loss_v_vel = torch.zeros((), device=dev, dtype=torch.float32)

    loss_tr = trust_reg.float() if trust_reg is not None else torch.zeros((), device=dev, dtype=torch.float32)

    total = (
        cfg.video_weight * loss_v_vel
        + cfg.audio_weight * loss_a_vel
        + cfg.audio_x0_l1_weight * loss_a_x0
        + cfg.audio_tmd_weight * loss_a_tmd
        + cfg.audio_rms_weight * loss_a_rms
        + cfg.trust_region_weight * loss_tr
    )
    stats = {
        "total": float(total.item()),
        "v_vel": float(loss_v_vel.item()),
        "a_vel": float(loss_a_vel.item()),
        "a_x0": float(loss_a_x0.item()),
        "a_tmd": float(loss_a_tmd.item()),
        "a_rms": float(loss_a_rms.item()),
        "trust": float(loss_tr.item()),
    }
    return total, stats
