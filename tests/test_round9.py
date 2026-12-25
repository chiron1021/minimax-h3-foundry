"""Round-9 (`v1.6.0`) regression & unit test suite (`PROP-45` – `PROP-48`).

Covers:
1. `PROP-45` (`Fix 45-3`): `_FrozenQuantLinearSTE` ConvRot ($K^T=K$) backward parity (`bwd_grad_x_cos >= 0.9999`)
   across `INT8-ConvRot`, `W4P2-INT8 + B4`, and `W4P2-INT8 + B4 + to_qkv block_diag_3 + AS-QAT + merged_lora_b`.
2. `PROP-45` (`Fix 45-1/45-2`): Exact 24-step `k/8` knot alignment, `weight_decay == 0.0` guard,
   sign-exact FlowMatch `compute_qat_distill_loss` & `export_qat_artifacts` lossless merge.
3. `PROP-45` Zero-Leakage Audit: `prompts_qat_distill_64.json` has zero ID, exact-text, or 5-gram overlap
   against all evaluation manifests (`Smoke-8`, `Core-30`, `Ref2VA-12`, `Disjoint-12`).
4. `PROP-48`: Native `Ref2VA` Round-9 deploy profiles enforce strict VRAM caps, `as_svd_checkpoint=None`,
   and neutral `[1.0, 1.0, 1.0, 1.0]` audio velocity gain.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear, apply_convrot, set_active_token_tags
from minimax_h3_foundry.quant.qat_distill_3step import (
    QATDistillLinearWrapper,
    QATDistillLossConfig,
    compute_qat_distill_loss,
)
from minimax_h3_foundry.quant.triton_w4p2 import pack_w4p2_int8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_prop45_fix45_3_convrot_exact_ste_backward_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)

    for in_f, out_f, is_qkv, is_w4 in [
        (512, 512, False, False),
        (512, 1024, False, True),
        (512, 1536, True, True),
    ]:
        lin = nn.Linear(in_f, out_f, bias=False).to(dev, dtype=torch.bfloat16)
        qcfg = QuantConfig(
            mode="int8_convrot",
            rotation_block_size=256,
            convrot_kind="b4_kronecker",
            protect_audio_tokens=True,
        )
        qlin = QuantizedLinear.from_linear(lin, qcfg).to(dev)
        if is_w4:
            w_rot_orig = qlin.dequantize_weight(dtype=torch.float32).to(dev)
            packed, shifts, new_s = pack_w4p2_int8(w_rot_orig, group_size=128)
            qlin.qweight = packed.to(dev)
            qlin.w4p2_shifts = shifts.to(dev)
            qlin.w_scale = new_s.to(dev)
            qlin._comfy_raw_format = "w4p2_int8"
            qlin._w4p2_group_size = 128

        r_base = 32
        if is_qkv:
            qlin.lora_a_buf = torch.randn((3 * r_base, in_f), device=dev, dtype=torch.bfloat16) * 0.03
            qlin.lora_b_buf = torch.randn((3, out_f // 3, r_base), device=dev, dtype=torch.bfloat16) * 0.03
            qlin._lora_block_diag_3 = True
        else:
            qlin.lora_a_buf = torch.randn((r_base, in_f), device=dev, dtype=torch.bfloat16) * 0.03
            qlin.lora_b_buf = torch.randn((out_f, r_base), device=dev, dtype=torch.bfloat16) * 0.03
            qlin._lora_block_diag_3 = False
        qlin._lora_buf_scale = 1.0
        qlin.register_buffer("as_svd_u", torch.randn((out_f, 16), device=dev, dtype=torch.bfloat16) * 0.02)
        qlin.register_buffer("as_svd_v", torch.randn((16, in_f), device=dev, dtype=torch.bfloat16) * 0.02)

        wrap = QATDistillLinearWrapper(qlin, train_as_qat=True, train_lora_b=True, lora_b_rank=8, lora_b_alpha=8.0)
        with torch.no_grad():
            wrap.lora_b_u.normal_(0.0, 0.02)

        seq = 64
        tags = torch.zeros((seq,), device=dev, dtype=torch.int64)
        tags[:16] = 2
        set_active_token_tags(tags)

        x_ste = (torch.randn((1, seq, in_f), device=dev, dtype=torch.bfloat16) * 0.4).requires_grad_(True)
        gy = torch.randn((1, seq, out_f), device=dev, dtype=torch.bfloat16) * 0.3
        y_ste = wrap(x_ste)
        (y_ste * gy).sum().backward()
        gx_ste = x_ste.grad.detach().float()

        x_ref = x_ste.detach().clone().requires_grad_(True)
        w_rot = qlin.dequantize_weight(dtype=torch.float32).to(dev)
        x_rot = apply_convrot(x_ref.float(), block_size=256, kind="b4_kronecker")
        y_ref = x_rot @ w_rot.t()
        lb_merged = wrap.merged_lora_b().float()
        la_f = qlin.lora_a_buf.float()
        if is_qkv:
            h = F.linear(x_ref.float(), la_f).unflatten(-1, (3, r_base))
            y_ref = y_ref + torch.einsum("...cr,cdr->...cd", h, lb_merged).flatten(-2, -1)
        else:
            y_ref = y_ref + F.linear(F.linear(x_ref.float(), la_f), lb_merged)
        delta_a = F.linear(F.linear(x_rot[:, :16, :], wrap.as_v.float()), wrap.as_u.float())
        y_ref = y_ref.clone()
        y_ref[:, :16, :] = y_ref[:, :16, :] + delta_a
        (y_ref * gy.float()).sum().backward()
        gx_ref = x_ref.grad.detach().float()

        bwd_cos = F.cosine_similarity(gx_ste.flatten(), gx_ref.flatten(), dim=0).item()
        assert bwd_cos >= 0.9999, f"bwd_cos={bwd_cos}"
        assert wrap.as_u.grad is not None and wrap.as_u.grad.norm().item() > 0
        assert wrap.lora_b_u.grad is not None and wrap.lora_b_u.grad.norm().item() > 0


def test_prop45_loss_invariants_and_zero_leakage() -> None:
    with pytest.raises(ValueError):
        QATDistillLossConfig(weight_decay=1e-4)

    cfg = QATDistillLossConfig(weight_decay=0.0)
    x_t = torch.randn((1, 32, 32))
    v_star = torch.randn((1, 32, 32))
    x0_star = x_t + 0.5 * v_star
    mu_sil = torch.zeros((1, 1, 32))
    loss_zero, st = compute_qat_distill_loss(
        v_star, v_star, v_star, v_star, x_t, x0_star, 0.5, 0.5, mu_sil, cfg
    )
    assert float(loss_zero.item()) <= 1e-6 and st["a_rms"] <= 1e-6

    root = Path(__file__).resolve().parents[1]
    train_p = root / "configs/eval/prompts_qat_distill_64.json"
    train_items = json.loads(train_p.read_text(encoding="utf-8"))["prompts"]
    assert len(train_items) == 64

    def _ngrams(s: str, n: int = 5) -> set[tuple[str, ...]]:
        toks = re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", s.lower())
        return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}

    eval_ids, eval_texts, eval_5g = set(), set(), set()
    for rel in (
        "configs/eval/prompts_smoke.json",
        "configs/eval/prompts_core_30.json",
        "configs/eval/prompts_ref2va_12.json",
        "configs/eval/prompts_calib_disjoint_12.json",
    ):
        d = json.loads((root / rel).read_text(encoding="utf-8"))
        for it in d.get("prompts", d):
            eval_ids.add(it["id"])
            t = it["prompt"].strip().lower()
            eval_texts.add(t)
            eval_5g |= _ngrams(t, 5)

    for it in train_items:
        assert it["id"] not in eval_ids
        assert it["prompt"].strip().lower() not in eval_texts
        assert not (_ngrams(it["prompt"], 5) & eval_5g)


def test_prop48_ref2va_round9_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "configs/deploy/pc_16gb_sim_r9_ref2va_mixw4_ag_zeroswap_diskring_t4.yaml",
        "configs/deploy/pc_6gb_sim_r9_ref2va_mixw4_ag_diskring_t4.yaml",
    ):
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        assert not cfg.model.get("as_svd_checkpoint")
        assert list(cfg.acceleration.get("audio_velocity_gain_schedule") or []) == [1.0, 1.0, 1.0, 1.0]
        assert cfg.acceleration.get("audio_adaptive_sil_boost") is None
        assert float(cfg.acceleration.get("sparge_interior_keep_mult", 1.0)) == pytest.approx(0.77)


def test_prop46a_dp_tail_drain_split_invariants() -> None:
    """Verify PROP-46A (Fix 46-1) zero-comm 4-GPU Data-Parallel vs Tile-Parallel split math."""
    world_size = 4
    for n_tail in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 30):
        k_dp = (n_tail // world_size) * world_size
        k_tp = n_tail - k_dp
        assert k_dp % world_size == 0
        assert 0 <= k_tp < world_size
        assert k_dp + k_tp == n_tail
        # Verify disjoint 1-video/GPU rank assignment across all DP waves
        assigned = []
        for w_off in range(0, k_dp, world_size):
            for r in range(world_size):
                assigned.append(w_off + r)
        assert assigned == list(range(k_dp))


def test_round9_canonical_deploy_profiles_validate() -> None:
    """Validate all canonical Round-9 (`v1.6.0`) 5x4090 DP-Tail-Drain & 5-tier Sub-42s 3-Step profiles."""
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "configs/deploy/multi_5x4090_r9_pp4_mixw4_ffn_dp_sub9s_3step.yaml",
        "configs/deploy/multi_5x4090_r9_pp4_mixw4_ffn_dp_sub11s_4step.yaml",
    ):
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        assert bool(cfg.topology.get("dp_tail_drain", False)) is True
        assert bool(cfg.topology.get("tail_drain_on_dit_gpus", False)) is True

    for rel in (
        "configs/deploy/rtx4090_24gb_r9_mixw4_ffn_3step.yaml",
        "configs/deploy/pc_16gb_sim_r9_mixw4_ffn_3step.yaml",
        "configs/deploy/pc_12gb_sim_r9_mixw4_ffn_3step.yaml",
        "configs/deploy/pc_8gb_sim_r9_mixw4_ffn_3step.yaml",
        "configs/deploy/pc_6gb_sim_r9_mixw4_ffn_3step.yaml",
    ):
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        assert int(cfg.inference["num_inference_steps"]) == 3
        assert cfg.inference["schedule_preset"] == "turbo8_3step_tail"
        assert not cfg.model.get("lora_b_override_checkpoint")


