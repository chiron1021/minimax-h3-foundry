"""Frozen-Base QAT-LoRA (`DF-QALoRA`: RV-LSQ-SVD + Gated Block-AP + E2E-QP + FraQAT).

Enforces all mandatory QAT invariants (`SPEC.md` §5.1, `subagent B` guards):
- `lsq_grad_scale(x, N_g, Q_p)` scaling gradients by `1 / sqrt(N_g * Q_p)` with identity forward.
- `weight_decay = 0.0` strictly enforced to prevent INT4 STE bin-flip oscillation.
- Decoupled per-role AdamW parameter groups (`q4_scale`, `q4_w_min`, `qa_lora`, `audio_heads_fp32`).
- Frozen base integer/base weights (`requires_grad=False`) during Stage 2 E2E-QP.
- `QA-LoRA` operates on **post-`FWHT-32`** group sums so it merges losslessly into `w_min` (`+0 MB`).
- Stage 1 Gated Block-AP accepts block updates iff `mse_after < mse_before` (and audio MSE guarded).
- `min-SNR(gamma=5.0)` weighting **without** `bs=1` batch-mean normalization.
- `< 21 GiB/GPU` VRAM budget guard and FP32 `time_embedder` (`temb`) invariant.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.quant.convrot import fwht_block
from minimax_h3_foundry.quant.ptq_engine import pack_int4_uint8, unpack_int4_uint8


def lsq_grad_scale(x: torch.Tensor, N_g: int | float, Q_p: int | float) -> torch.Tensor:
    """LSQ gradient scale: forward = `x`, backward gradient scaled by `1 / sqrt(N_g * Q_p)`."""
    n_g = max(1.0, float(N_g))
    q_p = max(1.0, float(Q_p))
    scale = 1.0 / math.sqrt(n_g * q_p)
    y_scaled = x * scale
    return (x - y_scaled).detach() + y_scaled


def ste_round(x: torch.Tensor) -> torch.Tensor:
    """Straight-Through Estimator (STE) rounding."""
    return (torch.round(x) - x).detach() + x


class FraQATSchedule:
    """Fractional-bitwidth annealing schedule (`8.0 -> 6.0 -> 4.5 -> 4.0`)."""

    def __init__(
        self,
        milestones: tuple[tuple[float, float], ...] = (
            (0.0, 8.0),
            (0.25, 6.0),
            (0.55, 4.5),
            (0.80, 4.0),
        ),
    ) -> None:
        self.milestones = sorted(milestones, key=lambda p: p[0])

    def bitwidth_at(self, progress: float) -> float:
        p = max(0.0, min(1.0, float(progress)))
        if p <= self.milestones[0][0]:
            return self.milestones[0][1]
        for (p0, b0), (p1, b1) in zip(self.milestones[:-1], self.milestones[1:]):
            if p <= p1:
                t = (p - p0) / max(1e-8, p1 - p0)
                return b0 + t * (b1 - b0)
        return self.milestones[-1][1]


@dataclass
class DFQALoRAConfig:
    """Configuration for `DF-QALoRA` (Stage 1 Gated Block-AP + Stage 2 E2E-QP)."""

    bits: float = 4.0
    group_size: int = 32
    lora_rank: int = 16
    rotation_block_size: int = 32
    weight_decay: float = 0.0
    block_ap_steps: int = 40
    block_ap_lr: float = 1e-4
    q4_scale_lr: float = 1.5e-6
    q4_w_min_lr: float = 3.0e-6
    q8_scale_lr: float = 3.75e-7
    qa_lora_lr: float = 2.5e-5
    audio_heads_fp32_lr: float = 8.0e-6
    gamma_snr: float = 5.0
    lambda_audio: float = 2.0
    tmd_weight: float = 0.25
    fm_weight: float = 0.002
    vram_budget_gib: float = 21.0
    max_num_frames_480p: int = 39

    def __post_init__(self) -> None:
        if abs(float(self.weight_decay)) > 0.0:
            raise ValueError(
                f"DF-QALoRA strictly requires weight_decay == 0.0 to avoid STE bin-flip oscillation, got {self.weight_decay}."
            )
        if self.vram_budget_gib > 21.0:
            raise ValueError(f"vram_budget_gib must be <= 21.0 GiB/GPU for 5x RTX 4090, got {self.vram_budget_gib}.")


class Q4_1FWHT32QALoRALinear(nn.Module):
    """Frozen-`qweight` `Q4_1 + FWHT-32` STE linear with mergeable post-rotation `QA-LoRA`.

    - Base integer grid `qweight` (`requires_grad=False`) stays frozen in Stage 2.
    - Trainable parameters: `q4_scale`, `q4_w_min`, `qa_lora_a`, `qa_lora_b`.
    - `qa_lora` operates on group-averaged post-FWHT-32 activations `(in_features // group_size)`
      so `qa_lora_b @ qa_lora_a` folds losslessly into `q4_w_min` with `+0.0 MB` runtime cost!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 32,
        lora_rank: int = 16,
        bits: float = 4.0,
        rotation_block_size: int = 32,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(f"in_features={in_features} must be divisible by group_size={group_size}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.group_size = int(group_size)
        self.num_groups = self.in_features // self.group_size
        self.lora_rank = int(lora_rank)
        self.bits = float(bits)
        self.rotation_block_size = int(rotation_block_size)

        # Frozen packed uint8 4-bit base weight (`0.5 B/param`, requires_grad=False)
        packed_shape = (out_features, (in_features + 1) // 2)
        self.register_buffer("qweight", torch.zeros(packed_shape, dtype=torch.uint8))

        self.q4_scale = nn.Parameter(torch.ones((out_features, self.num_groups), dtype=torch.bfloat16))
        self.q4_w_min = nn.Parameter(torch.zeros((out_features, self.num_groups), dtype=torch.bfloat16))

        # Group-aligned QA-LoRA: (num_groups -> rank -> out_features)
        self.qa_lora_a = nn.Parameter(torch.zeros((self.lora_rank, self.num_groups), dtype=torch.float32))
        self.qa_lora_b = nn.Parameter(torch.zeros((out_features, self.lora_rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.qa_lora_a, a=math.sqrt(5))
        nn.init.zeros_(self.qa_lora_b)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self._merged = False
        self._init_scale_ref: torch.Tensor | None = None
        self._init_wmin_ref: torch.Tensor | None = None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 32,
        lora_rank: int = 16,
        bits: float = 4.0,
        rotation_block_size: int = 32,
    ) -> "Q4_1FWHT32QALoRALinear":
        mod = cls(
            linear.in_features,
            linear.out_features,
            group_size=group_size,
            lora_rank=lora_rank,
            bits=bits,
            rotation_block_size=rotation_block_size,
            bias=linear.bias is not None,
        )
        w = linear.weight.detach().to(torch.float32)
        if linear.in_features % rotation_block_size == 0:
            w_rot = fwht_block(w, block_size=rotation_block_size)
        else:
            w_rot = w

        wg = w_rot.view(linear.out_features, mod.num_groups, group_size)
        w_min = wg.amin(dim=-1)
        w_max = wg.amax(dim=-1)
        qmax = float((1 << int(round(bits))) - 1)
        scale = ((w_max - w_min) / qmax).clamp(min=1e-6)
        q = torch.clamp(torch.round((wg - w_min.unsqueeze(-1)) / scale.unsqueeze(-1)), 0.0, qmax).to(torch.uint8)

        mod.qweight.copy_(pack_int4_uint8(q.reshape(linear.out_features, linear.in_features)))
        mod.q4_scale.data.copy_(scale.to(torch.bfloat16))
        mod.q4_w_min.data.copy_(w_min.to(torch.bfloat16))
        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(torch.float32))
        return mod

    def set_fractional_bits(self, bits: float) -> None:
        self.bits = float(bits)

    def _effective_weight(self, *, freeze_qweight: bool = True, compute_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        q_p = float((1 << int(round(self.bits))) - 1)
        scale_gs = lsq_grad_scale(self.q4_scale.to(compute_dtype), self.group_size, q_p).clamp(min=1e-6)
        wmin_gs = lsq_grad_scale(self.q4_w_min.to(compute_dtype), self.group_size, q_p)

        q_unpacked = unpack_int4_uint8(self.qweight, self.in_features).to(compute_dtype)
        q_g = q_unpacked.view(self.out_features, self.num_groups, self.group_size)
        if not freeze_qweight:
            # Stage 1 Block-AP STE re-binning using initial group scale/min snapshot (zero extra full-matrix copy)
            if self._init_scale_ref is None:
                self._init_scale_ref = self.q4_scale.detach().clone()
                self._init_wmin_ref = self.q4_w_min.detach().clone()
            s0 = self._init_scale_ref.to(device=q_g.device, dtype=compute_dtype)
            m0 = self._init_wmin_ref.to(device=q_g.device, dtype=compute_dtype)
            w_approx = q_g * s0.unsqueeze(-1) + m0.unsqueeze(-1)
            q_cont = (w_approx - wmin_gs.unsqueeze(-1)) / scale_gs.unsqueeze(-1)
            q_g = torch.clamp(ste_round(q_cont), 0.0, q_p)

        w_deq = q_g * scale_gs.unsqueeze(-1) + wmin_gs.unsqueeze(-1)
        return w_deq.reshape(self.out_features, self.in_features)

    @torch.no_grad()
    def merge_qalora_into_w_min(self) -> None:
        """Fold `qa_lora_b @ qa_lora_a` losslessly into `q4_w_min` (`+0.0 MB` inference overhead)."""
        if self._merged:
            return
        delta_wmin = (self.qa_lora_b.data @ self.qa_lora_a.data).to(self.q4_w_min.dtype)
        self.q4_w_min.data.add_(delta_wmin)
        self.qa_lora_b.data.zero_()
        self._init_scale_ref = None
        self._init_wmin_ref = None
        self._merged = True

    def forward(self, x: torch.Tensor, *, freeze_qweight: bool = True) -> torch.Tensor:
        orig_dtype = x.dtype
        compute_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else (
            torch.bfloat16 if x.is_cuda else torch.float32
        )
        x_f = x.to(compute_dtype)
        if self.in_features % self.rotation_block_size == 0:
            x_rot = fwht_block(x_f, block_size=self.rotation_block_size)
        else:
            x_rot = x_f

        w_eff = self._effective_weight(freeze_qweight=freeze_qweight, compute_dtype=compute_dtype)
        b = self.bias.to(compute_dtype) if self.bias is not None else None
        out = F.linear(x_rot, w_eff, b)

        if not self._merged:
            x_group_sum = x_rot.reshape(*x_rot.shape[:-1], self.num_groups, self.group_size).sum(dim=-1)
            lora_out = F.linear(
                F.linear(x_group_sum.to(self.qa_lora_a.dtype), self.qa_lora_a),
                self.qa_lora_b,
            )
            out = out + lora_out.to(compute_dtype)

        return out.to(orig_dtype)


def freeze_base_weights_preserve_fp32_temb(model: nn.Module) -> dict[str, Any]:
    """Freeze all non-QAT base weights (`requires_grad=False`) and lock `time_embedder` in FP32."""
    frozen = 0
    trainable = 0
    for name, param in model.named_parameters():
        is_qat_param = any(
            k in name for k in ("q4_scale", "q4_w_min", "q8_scale", "qa_lora_", "audio_proj_in", "audio_proj_out")
        )
        if "time_embedder" in name:
            param.data = param.data.to(torch.float32)
            param.requires_grad_(False)
            frozen += 1
        elif is_qat_param:
            param.requires_grad_(True)
            trainable += 1
        else:
            param.requires_grad_(False)
            frozen += 1
    return {"frozen_params": frozen, "trainable_params": trainable}


def build_decoupled_adamw_param_groups(
    model: nn.Module,
    cfg: DFQALoRAConfig | None = None,
) -> list[dict[str, Any]]:
    """Build decoupled AdamW LR groups with `weight_decay=0.0` (eliminates LSQ scale cancellation)."""
    cfg = cfg or DFQALoRAConfig()
    if abs(float(cfg.weight_decay)) > 0.0:
        raise ValueError(f"weight_decay must be 0.0, got {cfg.weight_decay}")

    freeze_base_weights_preserve_fp32_temb(model)

    groups: dict[str, list[nn.Parameter]] = {
        "q4_scale": [],
        "q4_w_min": [],
        "q8_scale": [],
        "qa_lora": [],
        "audio_heads_fp32": [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "q4_scale" in name:
            groups["q4_scale"].append(param)
        elif "q4_w_min" in name:
            groups["q4_w_min"].append(param)
        elif "q8_scale" in name:
            groups["q8_scale"].append(param)
        elif "qa_lora" in name:
            groups["qa_lora"].append(param)
        elif "audio_proj_in" in name or "audio_proj_out" in name:
            param.data = param.data.to(torch.float32)
            groups["audio_heads_fp32"].append(param)

    lr_map = {
        "q4_scale": cfg.q4_scale_lr,
        "q4_w_min": cfg.q4_w_min_lr,
        "q8_scale": cfg.q8_scale_lr,
        "qa_lora": cfg.qa_lora_lr,
        "audio_heads_fp32": cfg.audio_heads_fp32_lr,
    }
    return [
        {"name": role, "params": params, "lr": lr_map[role], "weight_decay": 0.0}
        for role, params in groups.items()
        if len(params) > 0
    ]


def compute_min_snr_weights(sigmas: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    """Compute min-SNR(gamma) rectified-flow weights WITHOUT `bs=1` batch-mean normalization.

    For rectified flow `x_t = (1 - sigma) * x_0 + sigma * eps`, SNR = `((1 - sigma) / sigma)^2`.
    Returns `min(SNR, gamma) / max(SNR, eps)` per sample without dividing by batch mean.
    """
    s = sigmas.to(torch.float32).clamp(1e-4, 1.0 - 1e-4)
    snr = ((1.0 - s) / s) ** 2
    clipped = torch.minimum(snr, torch.full_like(snr, float(gamma)))
    return clipped / snr.clamp(min=1e-6)


def compute_df_qalora_loss(
    v_pred_vid: torch.Tensor,
    v_teacher_vid: torch.Tensor,
    v_pred_aud: torch.Tensor,
    v_teacher_aud: torch.Tensor,
    sigma_vid: torch.Tensor,
    sigma_aud: torch.Tensor,
    *,
    v_target_fm_vid: torch.Tensor | None = None,
    v_target_fm_aud: torch.Tensor | None = None,
    cfg: DFQALoRAConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dual-flow (`shift=12.0` video + `shift=3.0` audio) control-variate + TMD loss."""
    cfg = cfg or DFQALoRAConfig()
    w_vid = compute_min_snr_weights(sigma_vid, gamma=cfg.gamma_snr).mean()
    w_aud = compute_min_snr_weights(sigma_aud, gamma=cfg.gamma_snr).mean()

    cv_vid = F.mse_loss(v_pred_vid.float(), v_teacher_vid.float())
    cv_aud = F.mse_loss(v_pred_aud.float(), v_teacher_aud.float())

    # Temporal velocity difference (TMD) along sequence / temporal dim when >= 2 tokens
    tmd_vid = (
        F.mse_loss(
            v_pred_vid[:, 1:].float() - v_pred_vid[:, :-1].float(),
            v_teacher_vid[:, 1:].float() - v_teacher_vid[:, :-1].float(),
        )
        if v_pred_vid.shape[1] >= 2
        else torch.zeros((), device=v_pred_vid.device)
    )
    tmd_aud = (
        F.mse_loss(
            v_pred_aud[:, 1:].float() - v_pred_aud[:, :-1].float(),
            v_teacher_aud[:, 1:].float() - v_teacher_aud[:, :-1].float(),
        )
        if v_pred_aud.shape[1] >= 2
        else torch.zeros((), device=v_pred_aud.device)
    )

    total = (
        w_vid * cv_vid
        + cfg.lambda_audio * w_aud * cv_aud
        + cfg.tmd_weight * (tmd_vid + cfg.lambda_audio * tmd_aud)
    )
    if v_target_fm_vid is not None and v_target_fm_aud is not None:
        fm_loss = F.mse_loss(v_pred_vid.float(), v_target_fm_vid.float()) + cfg.lambda_audio * F.mse_loss(
            v_pred_aud.float(), v_target_fm_aud.float()
        )
        total = total + cfg.fm_weight * fm_loss

    return total, {
        "loss": float(total.detach().item()),
        "cv_vid": float(cv_vid.detach().item()),
        "cv_aud": float(cv_aud.detach().item()),
        "tmd_vid": float(tmd_vid.detach().item()),
        "tmd_aud": float(tmd_aud.detach().item()),
    }


def run_stage1_gated_block_ap(
    block: nn.Module,
    teacher_forward_fn: Callable[[nn.Module, torch.Tensor], torch.Tensor],
    calib_inputs: list[torch.Tensor],
    cfg: DFQALoRAConfig | None = None,
    *,
    audio_token_mask: torch.Tensor | None = None,
    fraqat: FraQATSchedule | None = None,
) -> dict[str, Any]:
    """Stage 1 Gated Block-AP: optimizes QAT params on 1 block; accepts iff `mse_after < mse_before`."""
    cfg = cfg or DFQALoRAConfig()
    fraqat = fraqat or FraQATSchedule()

    with torch.no_grad():
        targets = [teacher_forward_fn(block, x).detach() for x in calib_inputs]

    # Backup initial QAT state for strict rollback if gate fails
    snapshot = copy.deepcopy(block.state_dict())

    def _eval_mse() -> tuple[float, float]:
        tot_sum = 0.0
        aud_sum = 0.0
        with torch.no_grad():
            for x, tgt in zip(calib_inputs, targets):
                pred = teacher_forward_fn(block, x).float()
                tgt_f = tgt.float()
                tot_sum += float(F.mse_loss(pred, tgt_f).item())
                if audio_token_mask is not None and bool(audio_token_mask.any()):
                    m = audio_token_mask.to(device=pred.device)
                    aud_sum += float(F.mse_loss(pred[:, m], tgt_f[:, m]).item())
                else:
                    aud_sum += tot_sum
        n = max(1, len(calib_inputs))
        return tot_sum / n, aud_sum / n

    mse_before, aud_mse_before = _eval_mse()

    qat_params = [
        p
        for n, p in block.named_parameters()
        if any(k in n for k in ("q4_scale", "q4_w_min", "qa_lora_"))
    ]
    if not qat_params:
        return {
            "accepted": False,
            "reason": "no_qat_parameters",
            "mse_before": mse_before,
            "mse_after": mse_before,
        }

    for p in block.parameters():
        p.requires_grad_(False)
    for p in qat_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(qat_params, lr=cfg.block_ap_lr, weight_decay=0.0)
    for step in range(cfg.block_ap_steps):
        cur_bits = fraqat.bitwidth_at(step / max(1, cfg.block_ap_steps - 1))
        for m in block.modules():
            if isinstance(m, Q4_1FWHT32QALoRALinear):
                m.set_fractional_bits(cur_bits)

        for x, tgt in zip(calib_inputs, targets):
            opt.zero_grad(set_to_none=True)
            pred = teacher_forward_fn(block, x).float()
            loss = F.mse_loss(pred, tgt.float())
            if audio_token_mask is not None and bool(audio_token_mask.any()):
                mask = audio_token_mask.to(device=pred.device)
                loss = loss + cfg.lambda_audio * F.mse_loss(pred[:, mask], tgt.float()[:, mask])
            loss.backward()
            opt.step()

    mse_after, aud_mse_after = _eval_mse()
    accepted = (mse_after < mse_before) and (aud_mse_after <= 1.02 * max(aud_mse_before, 1e-12))
    if not accepted:
        block.load_state_dict(snapshot, strict=True)

    return {
        "accepted": accepted,
        "mse_before": mse_before,
        "mse_after": mse_after if accepted else mse_before,
        "aud_mse_before": aud_mse_before,
        "aud_mse_after": aud_mse_after if accepted else aud_mse_before,
    }


class DFQALoRATrainer:
    """Orchestrator for Stage 1 Gated Block-AP & Stage 2 E2E-QP (`< 21 GiB/GPU`)."""

    def __init__(self, model: nn.Module, config: DFQALoRAConfig | None = None) -> None:
        self.model = model
        self.config = config or DFQALoRAConfig()
        self.param_groups = build_decoupled_adamw_param_groups(self.model, self.config)
        self.optimizer = torch.optim.AdamW(self.param_groups, weight_decay=0.0)

    def check_vram_budget(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        peak_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
        if peak_gib > self.config.vram_budget_gib:
            raise MemoryError(
                f"QAT peak VRAM {peak_gib:.2f} GiB exceeded budget {self.config.vram_budget_gib:.2f} GiB/GPU."
            )
        return peak_gib

    def train_e2e_step(
        self,
        forward_fn: Callable[[nn.Module, dict[str, Any]], tuple[torch.Tensor, torch.Tensor]],
        batch: dict[str, Any],
    ) -> dict[str, float]:
        """Execute one Stage-2 E2E-QP step with frozen `qweight`, `wd=0.0`, and FP32 `temb`."""
        num_frames = int(batch.get("num_frames", 39))
        if num_frames > self.config.max_num_frames_480p:
            raise ValueError(
                f"Stage 2 5x4090 E2E-QP caps training clips at {self.config.max_num_frames_480p}f (480p) "
                f"to stay <21 GiB/GPU, got {num_frames}f."
            )

        self.optimizer.zero_grad(set_to_none=True)
        v_pred_vid, v_pred_aud = forward_fn(self.model, batch)
        loss, metrics = compute_df_qalora_loss(
            v_pred_vid,
            batch["v_teacher_vid"],
            v_pred_aud,
            batch["v_teacher_aud"],
            batch["sigma_vid"],
            batch["sigma_aud"],
            v_target_fm_vid=batch.get("v_target_fm_vid"),
            v_target_fm_aud=batch.get("v_target_fm_aud"),
            cfg=self.config,
        )
        loss.backward()
        self.optimizer.step()
        metrics["peak_vram_gib"] = self.check_vram_budget()
        return metrics

    @torch.no_grad()
    def export_merged_model(self) -> int:
        """Fold all `QA-LoRA` adapters into `q4_w_min` (`+0.0 MB` inference overhead)."""
        merged_count = 0
        for mod in self.model.modules():
            if isinstance(mod, Q4_1FWHT32QALoRALinear):
                mod.merge_qalora_into_w_min()
                merged_count += 1
        return merged_count
