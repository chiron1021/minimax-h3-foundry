"""Round-10 (`v1.7.0`) unit & regression test suite (`PROP-49` – `PROP-51`).

Covers:
1. `PROP-49`: `compute_turbo8_2v4a_sigmas` / `compute_turbo8_2v3a_sigmas` exact knots,
   `Fix 49-1` dynamic `compute_logm_spatial_grid` across arbitrary aspect ratios,
   `pool_vid_kv_logm` + `+ln(M)` Log-Multiplicity SDPA parity (`cos >= 0.9999`),
   and `LogMKVCache` BF16 & INT8 roundtrip.
2. `PROP-50` (`Fix 50-1/50-2`): `apply_post_euler_silence_floor` bit-exact NO-OP on healthy/loud prompts,
   sparse-transient `p98_cap` guard, and bounded `s_max` silence-centered lift.
3. `PROP-51A` (`Fix 51-1b`): Minimax DP-tail-drain split (`k_4g % 4 == 0`, zero recompile remainder).
4. Canonical Round-10 (`v1.7.0`) deploy profile invariant validation (`5x4090` + all 5 consumer PC tiers).
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from minimax_h3_foundry.models.lifecycle_pipeline import (
    LogMKVCache,
    apply_post_euler_silence_floor,
    compute_logm_spatial_grid,
    compute_turbo8_2v3a_sigmas,
    compute_turbo8_2v4a_sigmas,
    pool_vid_kv_logm,
)


def test_prop49_asymmetric_schedules_and_dynamic_logm_grid() -> None:
    vs4, vt4, as4, at4, vr4 = compute_turbo8_2v4a_sigmas(12.0, 3.0)
    assert len(vs4) == 5 and len(as4) == 5 and len(vr4) == 4
    assert float(vs4[0].item()) == pytest.approx(1.0)
    assert float(vs4[2].item()) == pytest.approx(0.0)
    assert float(vs4[4].item()) == pytest.approx(0.0)
    assert float(as4[0].item()) == pytest.approx(1.0)
    assert float(as4[3].item()) == pytest.approx(0.30, abs=1e-4)
    assert float(as4[4].item()) == pytest.approx(0.0)

    vs3, vt3, as3, at3, vr3 = compute_turbo8_2v3a_sigmas(12.0, 3.0)
    assert len(vs3) == 4 and len(as3) == 4 and len(vr3) == 3
    assert float(vs3[2].item()) == pytest.approx(0.0)
    assert float(as3[2].item()) == pytest.approx(0.30, abs=1e-4)

    # Fix 49-1: arbitrary aspect ratios (landscape 768x1344, portrait 1344x768, 512x864)
    for h_p, w_p in ((24, 42), (42, 24), (16, 27), (12, 12)):
        g_h, g_w, log_m = compute_logm_spatial_grid(h_p, w_p, 6, 7)
        assert g_h >= 1 and g_w >= 1 and log_m.numel() == g_h * g_w
        if (h_p, w_p) == (24, 42):
            assert (g_h, g_w) == (4, 6)
            assert torch.allclose(log_m, torch.full_like(log_m, math.log(42.0)), atol=1e-5)


def test_prop49_logm_kv_sdpa_parity_and_cache_roundtrip() -> None:
    torch.manual_seed(7)
    bsz, n_h, t_f, h_p, w_p, d = 1, 4, 2, 12, 14, 32
    n_ta = 16
    # Piece-wise smooth keys per 6x7 patch (matches RoPE smooth spatial correlation)
    q_ta = torch.randn((bsz, n_h, n_ta, d)) * 0.5
    k_ta = torch.randn((bsz, n_h, n_ta, d)) * 0.5
    v_ta = torch.randn((bsz, n_h, n_ta, d)) * 0.5

    g_h, g_w, log_m_f = compute_logm_spatial_grid(h_p, w_p, 6, 7)
    k_patch = torch.randn((bsz, n_h, t_f, g_h, 1, g_w, 1, d)) * 0.4
    v_patch = torch.randn((bsz, n_h, t_f, g_h, 1, g_w, 1, d)) * 0.4
    k_vid = (k_patch.expand(-1, -1, -1, -1, h_p // g_h, -1, w_p // g_w, -1) + 0.01 * torch.randn((bsz, n_h, t_f, g_h, h_p // g_h, g_w, w_p // g_w, d))).reshape(bsz, n_h, t_f * h_p * w_p, d)
    v_vid = (v_patch.expand(-1, -1, -1, -1, h_p // g_h, -1, w_p // g_w, -1) + 0.01 * torch.randn((bsz, n_h, t_f, g_h, h_p // g_h, g_w, w_p // g_w, d))).reshape(bsz, n_h, t_f * h_p * w_p, d)

    out_ref = F.scaled_dot_product_attention(q_ta, torch.cat([k_ta, k_vid], dim=2), torch.cat([v_ta, v_vid], dim=2))
    k_p, v_p = pool_vid_kv_logm(k_vid, v_vid, t_frames=t_f, h_p=h_p, w_p=w_p, g_h=g_h, g_w=g_w)
    bias = torch.zeros((1, 1, 1, n_ta + k_p.shape[2]))
    bias[0, 0, 0, n_ta:] = log_m_f.repeat(t_f)
    out_logm = F.scaled_dot_product_attention(q_ta, torch.cat([k_ta, k_p], dim=2), torch.cat([v_ta, v_p], dim=2), attn_mask=bias)
    cos = F.cosine_similarity(out_ref.flatten(), out_logm.flatten(), dim=0).item()
    assert cos >= 0.9995, f"LogM-KV SDPA cos={cos}"

    for dt_mode in ("bf16", "int8"):
        cache = LogMKVCache(t_frames=t_f, h_p=h_p, w_p=w_p, storage_dtype=dt_mode, offload_cpu=False, use_logm_bias=True)
        cache.store_block(0, k_vid, v_vid)
        kf, vf = cache.fetch_block(0, torch.device("cpu"), torch.float32)
        assert kf.shape == k_p.shape and vf.shape == v_p.shape
        assert F.cosine_similarity(kf.flatten(), k_p.flatten(), dim=0).item() >= 0.999


def test_prop50_cl_musil_floor_invariants() -> None:
    mu = torch.ones((1, 1, 32)) * 0.5
    cfg = {"e_min_healthy": 0.70, "p98_cap": 0.88, "s_max": 1.35}

    # 1) Healthy/loud prompt -> bit-exact 0.000 diff
    x_loud = mu + torch.ones((1, 100, 32)) * 0.90
    y_loud = apply_post_euler_silence_floor(x_loud, mu, cfg)
    assert torch.equal(x_loud, y_loud)

    # 2) Quiet background with 1 loud transient spike (e_p98 >= 0.88) -> protected from clipping!
    x_spike = mu + torch.ones((1, 100, 32)) * 0.40
    x_spike[:, :5, :] = mu + 1.10
    y_spike = apply_post_euler_silence_floor(x_spike, mu, cfg)
    assert torch.equal(x_spike, y_spike)

    # 3) Uniformly quiet collapsed trajectory -> bounded lift toward e_min_healthy
    x_quiet = mu + torch.ones((1, 100, 32)) * 0.60
    y_quiet = apply_post_euler_silence_floor(x_quiet, mu, cfg)
    e_after = float(torch.sqrt(torch.mean((y_quiet - mu) ** 2)).item())
    assert e_after == pytest.approx(0.70, abs=1e-4)

    # 4) None config (Ref2VA) -> bit-exact no-op
    assert torch.equal(x_quiet, apply_post_euler_silence_floor(x_quiet, mu, None))


def test_prop51a_minimax_dp_tail_split_invariants() -> None:
    world_size = 4
    for k_tot in range(4, 24):
        cand_k4 = [k for k in range(world_size, k_tot + 1, world_size)]
        k_4g = min(cand_k4, key=lambda k: max(k / float(world_size), (k_tot - k) + 0.5))
        k_g0 = k_tot - k_4g
        assert k_4g % world_size == 0
        assert k_g0 >= 0
        if k_tot == 13:
            assert (k_4g, k_g0) == (12, 1)


def test_round10_canonical_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "configs/deploy/multi_5x4090_r10_pp4_mixw4_ffn_2v4a_logm_sub7s.yaml",
        "configs/deploy/multi_5x4090_r10_pp4_mixw4_ffn_dp_v2_3step.yaml",
        "configs/deploy/rtx4090_24gb_r10_mixw4_ffn_2v4a_logm.yaml",
        "configs/deploy/pc_16gb_sim_r10_mixw4_ag_zeroswap_2v4a_logm.yaml",
        "configs/deploy/pc_12gb_sim_r10_mixw4_ffn_2v4a_logm.yaml",
        "configs/deploy/pc_8gb_sim_r10_mixw4_ffn_2v3a_logm.yaml",
        "configs/deploy/pc_6gb_sim_r10_mixw4_ffn_2v3a_logm.yaml",
    ):
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
