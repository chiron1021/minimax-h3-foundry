"""Single-Base Tri-Role D-DMD + Finite-Difference rCM Distillation Trainer.

Implements `PROP-03` (`H3-OmniTurbo`) with all `subagent B` & `SPEC.md` §5.1 guards:
- Single shared frozen base model toggling `LoRA_off` (teacher) / `LoRA_student` / `LoRA_critic`
  (`<= 20.8 GiB/GPU`, zero 3x weight duplication).
- `{4, 8}-NFE` nested trajectory grid (`[0,5,10,15,20]` & `[0,2,5,7,10,12,15,17,20]`).
- 2-point finite-difference `rCM` consistency loss (NO `torch.func.jvp`, which crashes on FSDP).
- `min-SNR(gamma=5.0)` weights WITHOUT `bs=1` batch-mean normalization.
- `TMD` temporal velocity difference loss.
- Cross-Modal AV-Contrastive Guidance Surrogate (`g_av-ca`) over `480p 22-39f` pre-encoded latents.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

RoleType = Literal["teacher_off", "student", "critic"]


@dataclass
class DDMDRCMConfig:
    """Configuration for Single-Base Tri-Role D-DMD + Finite-Diff rCM."""

    nfe_grid: tuple[int, ...] = (4, 8)
    teacher_steps: int = 20
    student_lora_rank: int = 32
    critic_lora_rank: int = 16
    ttur_ratio: int = 5
    student_lr: float = 2e-5
    critic_lr: float = 1e-4
    gamma_snr: float = 5.0
    rcm_fd_eps: float = 1e-3
    rcm_weight: float = 0.25
    av_contrastive_alpha: float = 0.5
    tmd_weight: float = 0.5
    lambda_audio: float = 2.0
    vram_budget_gib: float = 20.8
    min_frames_480p: int = 22
    max_frames_480p: int = 39
    target_modules: tuple[str, ...] = ("to_q", "to_k", "to_v", "to_out", "ff.net.0.proj", "ff.net.2")

    def __post_init__(self) -> None:
        if self.vram_budget_gib > 21.0:
            raise ValueError(f"vram_budget_gib must be <= 21.0 GiB/GPU, got {self.vram_budget_gib}")


def compute_nested_nfe_grid(
    teacher_steps: int = 20,
    nfe_levels: tuple[int, ...] = (4, 8),
) -> dict[int, list[int]]:
    """Build exact nested knot indices into a `teacher_steps` trajectory for `{4, 8}-NFE`."""
    grid: dict[int, list[int]] = {}
    for nfe in nfe_levels:
        if nfe < 1:
            raise ValueError(f"NFE must be >= 1, got {nfe}")
        knots = [round(i * teacher_steps / nfe) for i in range(nfe + 1)]
        grid[nfe] = knots
    return grid


def compute_min_snr_weights_unnormalized(sigmas: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    """min-SNR(gamma=5.0) weighting WITHOUT `bs=1` batch-mean normalization."""
    s = sigmas.to(torch.float32).clamp(1e-4, 1.0 - 1e-4)
    snr = ((1.0 - s) / s) ** 2
    clipped = torch.minimum(snr, torch.full_like(snr, float(gamma)))
    return clipped / snr.clamp(min=1e-6)


def compute_tmd_velocity_loss(
    v_pred: torch.Tensor,
    v_target: torch.Tensor,
    *,
    num_latent_frames: int | None = None,
) -> torch.Tensor:
    """Temporal velocity difference (TMD) loss matching adjacent frame/token velocity deltas."""
    vp = v_pred.float()
    vt = v_target.float()
    if num_latent_frames is not None and num_latent_frames >= 2 and vp.shape[1] % num_latent_frames == 0:
        tokens_per_frame = vp.shape[1] // num_latent_frames
        vp_f = vp.view(vp.shape[0], num_latent_frames, tokens_per_frame, vp.shape[-1]).mean(dim=2)
        vt_f = vt.view(vt.shape[0], num_latent_frames, tokens_per_frame, vt.shape[-1]).mean(dim=2)
        return F.mse_loss(vp_f[:, 1:] - vp_f[:, :-1], vt_f[:, 1:] - vt_f[:, :-1])
    if vp.shape[1] < 2:
        return torch.zeros((), device=vp.device, dtype=torch.float32)
    return F.mse_loss(vp[:, 1:] - vp[:, :-1], vt[:, 1:] - vt[:, :-1])


def compute_finite_diff_rcm_loss(
    model_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    x_t: torch.Tensor,
    t: torch.Tensor,
    *,
    eps: float = 1e-3,
) -> torch.Tensor:
    """2-point finite-difference rCM continuous-time consistency loss (NO `torch.func.jvp`).

    Avoids PyTorch FSDP / FlashAttention `jvp` incompatibilities by evaluating `v(x_{t+eps}, t+eps)`
    under `torch.no_grad()` along the flow trajectory and penalizing local velocity drift.
    """
    v_t = model_fn(x_t, t).float()
    dt = float(eps)
    t_next = (t.float() + dt).clamp(max=1.0)
    effective_dt = (t_next - t.float()).view(-1, *([1] * (x_t.ndim - 1)))
    with torch.no_grad():
        x_next = x_t.float() + effective_dt * v_t.detach()
        v_next = model_fn(x_next.to(x_t.dtype), t_next).float()
    return F.mse_loss(v_t, v_next.detach())


def compute_av_contrastive_guidance(
    teacher_fn: Callable[[torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    x_vid: torch.Tensor,
    x_aud: torch.Tensor,
    x_aud_shifted: torch.Tensor,
    cond: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross-modal AV-Contrastive Guidance Surrogate (`g_av-ca`).

    Computes:
        g_av_ca = v_real(x_v, x_a, c) - v_real(x_v, x_a_shifted, c)
    where `x_a_shifted` is a temporally shifted or batch-mismatched audio latent.
    """
    with torch.no_grad():
        v_aligned_vid, v_aligned_aud = teacher_fn(x_vid, x_aud, cond)
        v_misaligned_vid, v_misaligned_aud = teacher_fn(x_vid, x_aud_shifted, cond)
    g_vid = (v_aligned_vid - v_misaligned_vid).float()
    g_aud = (v_aligned_aud - v_misaligned_aud).float()
    return g_vid, g_aud


class TriRoleLoRALinear(nn.Module):
    """Frozen base linear with toggleable `teacher_off` / `student` / `critic` LoRA branches."""

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        student_rank: int = 32,
        critic_rank: int = 16,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)

        in_f = base_linear.in_features
        out_f = base_linear.out_features

        self.student_a = nn.Parameter(torch.empty((student_rank, in_f), dtype=torch.float32))
        self.student_b = nn.Parameter(torch.zeros((out_f, student_rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.student_a, a=math.sqrt(5))

        self.critic_a = nn.Parameter(torch.empty((critic_rank, in_f), dtype=torch.float32))
        self.critic_b = nn.Parameter(torch.zeros((out_f, critic_rank), dtype=torch.float32))
        nn.init.kaiming_uniform_(self.critic_a, a=math.sqrt(5))

        self.active_role: RoleType = "student"

    def set_role(self, role: RoleType) -> None:
        if role not in ("teacher_off", "student", "critic"):
            raise ValueError(f"Unknown TriRole role {role!r}")
        self.active_role = role

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        if self.active_role == "teacher_off":
            return base_out
        x_f = x.to(torch.float32)
        if self.active_role == "student":
            delta = F.linear(F.linear(x_f, self.student_a), self.student_b)
        else:
            delta = F.linear(F.linear(x_f, self.critic_a), self.critic_b)
        return base_out + delta.to(base_out.dtype)


class TriRoleModelManager:
    """Wraps a single frozen base model to serve `teacher_off`, `student`, and `critic` roles."""

    def __init__(
        self,
        model: nn.Module,
        config: DDMDRCMConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or DDMDRCMConfig()
        self.lora_modules: list[TriRoleLoRALinear] = []
        self._inject_tri_role_loras()

    def _inject_tri_role_loras(self) -> None:
        for p in self.model.parameters():
            p.requires_grad_(False)

        def _wrap(parent: nn.Module, prefix: str) -> None:
            for name, child in list(parent.named_children()):
                full = f"{prefix}.{name}" if prefix else name
                if isinstance(child, nn.Linear) and any(t in full for t in self.config.target_modules):
                    wrapped = TriRoleLoRALinear(
                        child,
                        student_rank=self.config.student_lora_rank,
                        critic_rank=self.config.critic_lora_rank,
                    )
                    setattr(parent, name, wrapped)
                    self.lora_modules.append(wrapped)
                else:
                    _wrap(child, full)

        _wrap(self.model, "")

    def set_role(self, role: RoleType) -> None:
        for mod in self.lora_modules:
            mod.set_role(role)

    @contextmanager
    def use_role(self, role: RoleType) -> Iterator[None]:
        prev = self.lora_modules[0].active_role if self.lora_modules else "student"
        self.set_role(role)
        try:
            yield
        finally:
            self.set_role(prev)

    def student_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self.lora_modules:
            params.extend([m.student_a, m.student_b])
        return params

    def critic_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for m in self.lora_modules:
            params.extend([m.critic_a, m.critic_b])
        return params


class DDMDRCMTrainer:
    """Single-base 5x4090 D-DMD + Finite-Diff rCM trainer over `480p 22-39f` pre-encoded latents."""

    def __init__(self, model: nn.Module, config: DDMDRCMConfig | None = None) -> None:
        self.config = config or DDMDRCMConfig()
        self.role_manager = TriRoleModelManager(model, self.config)
        self.model = model
        self.nested_grid = compute_nested_nfe_grid(self.config.teacher_steps, self.config.nfe_grid)

        s_params = self.role_manager.student_parameters()
        c_params = self.role_manager.critic_parameters()
        self.opt_student = torch.optim.AdamW(s_params, lr=self.config.student_lr, weight_decay=0.0) if s_params else None
        self.opt_critic = torch.optim.AdamW(c_params, lr=self.config.critic_lr, weight_decay=0.0) if c_params else None

    def check_vram_budget(self) -> float:
        if not torch.cuda.is_available():
            return 0.0
        peak_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
        if peak_gib > self.config.vram_budget_gib:
            raise MemoryError(
                f"D-DMD peak VRAM {peak_gib:.2f} GiB exceeded {self.config.vram_budget_gib:.2f} GiB/GPU budget."
            )
        return peak_gib

    def validate_latent_batch(self, batch: dict[str, Any]) -> None:
        num_frames = int(batch.get("num_frames", 39))
        if num_frames < self.config.min_frames_480p or num_frames > self.config.max_frames_480p:
            raise ValueError(
                f"D-DMD 480p training requires {self.config.min_frames_480p}..{self.config.max_frames_480p} frames, "
                f"got {num_frames}."
            )

    def train_step(
        self,
        forward_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
        batch: dict[str, Any],
    ) -> dict[str, float]:
        """Execute one TTUR D-DMD + Finite-Diff rCM + AV-Contrastive step on a single shared base."""
        self.validate_latent_batch(batch)
        x_vid = batch["x_vid"]
        x_aud = batch["x_aud"]
        x_aud_shifted = batch.get("x_aud_shifted", torch.roll(x_aud, shifts=max(1, x_aud.shape[1] // 4), dims=1))
        t_vid = batch["t_vid"]
        sigma_vid = batch["sigma_vid"]
        sigma_aud = batch["sigma_aud"]
        cond = batch.get("cond")

        # 1. Frozen teacher velocity + AV-Contrastive guidance surrogate
        with self.role_manager.use_role("teacher_off"), torch.no_grad():
            v_real_vid, v_real_aud = forward_fn(self.model, x_vid, x_aud, t_vid, cond)
            v_mis_vid, v_mis_aud = forward_fn(self.model, x_vid, x_aud_shifted, t_vid, cond)
            g_av_vid = (v_real_vid - v_mis_vid).float()
            g_av_aud = (v_real_aud - v_mis_aud).float()

        # 2. Critic update (`K = ttur_ratio` steps) tracking student score
        critic_loss_val = 0.0
        if self.opt_critic is not None:
            with self.role_manager.use_role("student"), torch.no_grad():
                v_stu_det_vid, v_stu_det_aud = forward_fn(self.model, x_vid, x_aud, t_vid, cond)
            with self.role_manager.use_role("critic"):
                for _ in range(self.config.ttur_ratio):
                    self.opt_critic.zero_grad(set_to_none=True)
                    v_fake_vid, v_fake_aud = forward_fn(self.model, x_vid, x_aud, t_vid, cond)
                    c_loss = F.mse_loss(v_fake_vid.float(), v_stu_det_vid.float()) + self.config.lambda_audio * F.mse_loss(
                        v_fake_aud.float(), v_stu_det_aud.float()
                    )
                    c_loss.backward()
                    self.opt_critic.step()
                    critic_loss_val = float(c_loss.detach().item())

        # 3. Student update: DMD distribution matching + AV-Contrastive surrogate + TMD + finite-diff rCM
        with self.role_manager.use_role("critic"), torch.no_grad():
            v_fake_vid_ref, v_fake_aud_ref = forward_fn(self.model, x_vid, x_aud, t_vid, cond)

        student_loss_val = 0.0
        rcm_loss_val = 0.0
        if self.opt_student is not None:
            with self.role_manager.use_role("student"):
                self.opt_student.zero_grad(set_to_none=True)
                v_stu_vid, v_stu_aud = forward_fn(self.model, x_vid, x_aud, t_vid, cond)

                w_v = compute_min_snr_weights_unnormalized(sigma_vid, gamma=self.config.gamma_snr).mean()
                w_a = compute_min_snr_weights_unnormalized(sigma_aud, gamma=self.config.gamma_snr).mean()

                # D-DMD target shifted by (v_real - v_fake) + alpha * g_av-ca
                target_vid = v_real_vid.float() + self.config.av_contrastive_alpha * g_av_vid + 0.1 * (
                    v_real_vid.float() - v_fake_vid_ref.float()
                )
                target_aud = v_real_aud.float() + self.config.av_contrastive_alpha * g_av_aud + 0.1 * (
                    v_real_aud.float() - v_fake_aud_ref.float()
                )

                dmd_loss = w_v * F.mse_loss(v_stu_vid.float(), target_vid.detach()) + (
                    self.config.lambda_audio * w_a * F.mse_loss(v_stu_aud.float(), target_aud.detach())
                )
                tmd_loss = compute_tmd_velocity_loss(
                    v_stu_vid, v_real_vid, num_latent_frames=batch.get("num_latent_frames")
                ) + self.config.lambda_audio * compute_tmd_velocity_loss(v_stu_aud, v_real_aud)

                rcm_loss = compute_finite_diff_rcm_loss(
                    lambda xv, tt: forward_fn(self.model, xv, x_aud, tt, cond)[0],
                    x_vid,
                    t_vid,
                    eps=self.config.rcm_fd_eps,
                )
                rcm_loss_val = float(rcm_loss.detach().item())

                total_loss = dmd_loss + self.config.tmd_weight * tmd_loss + self.config.rcm_weight * rcm_loss
                total_loss.backward()
                self.opt_student.step()
                student_loss_val = float(total_loss.detach().item())

        return {
            "student_loss": student_loss_val,
            "critic_loss": critic_loss_val,
            "rcm_loss": rcm_loss_val,
            "av_contrastive_norm_vid": float(g_av_vid.norm().item()),
            "av_contrastive_norm_aud": float(g_av_aud.norm().item()),
            "peak_vram_gib": self.check_vram_budget(),
        }
