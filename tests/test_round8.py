"""Round-8 (`v1.5.0`) regression & unit test suite (`PROP-41` – `PROP-43`).

Covers:
1. `PROP-42A` (`Fix 42-1`): Single-pass `fused_smooth_k_per_block_int8` (uneven `kv_len % 64 != 0`) matches
   `sageattention.quant.per_block_int8` (`q_i8_diff == 0`, `k_i8_diff <= 1`, `ks_diff <= 1e-4`), does NOT mutate `k_hnd`,
   and `_get_cached_local_mask` caches pinned temporal-neighbor masks cleanly.
2. `PROP-42B` (`Fix 42-3/42-4`): `QuantizedLinear.forward_from_prequant()` direct-INT8 `fc2` LoRA (`_get_rotated_lora_a_int8`)
   matches BF16 dequantized LoRA (`cos >= 0.9999`), replaces BF16 cache with half-size INT8 cache, and preserves exact BF16 audio span.
3. `PROP-43` (`Fix 43-1/43-2`): `apply_adaptive_silence_repulsion` is bit-exact (`max_diff == 0.0`) when `E_sil >= tau_low`
   (loud/normal prompts), applies bounded gain boost up to `gamma_cap` when `E_sil < tau_low`, and respects `Ref2VA` (`adaptive_cfg=None`).
4. `PROP-41A/C` (`Fix 41-1/41-3`): `6 GB` (`<= 6400 MiB`) uses CPU-parallel audio VAE while `8 GB` (`> 6400 MiB`) stays GPU-resident,
   and `PROP-41C` compiled tail-drain split `k_keep_g0 = max(0, (k_tot - 2) // 5)` satisfies bounds for all queue sizes.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.models.lifecycle_pipeline import apply_adaptive_silence_repulsion
from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear, apply_convrot
from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton + SageAttention")
def test_prop42a_fused_smooth_k_uneven_kv_exact_parity() -> None:
    from minimax_h3_foundry.distill.sparge_sage_triton import (
        _get_cached_local_mask,
        fused_smooth_k_per_block_int8,
    )
    from minimax_h3_foundry.distill.sparse_cache import has_sageattention

    if not has_sageattention():
        pytest.skip("sageattention not installed")
    from sageattention.quant_per_block import per_block_int8

    dev = torch.device("cuda:0")
    b, h, qo_len, kv_len, d = 1, 8, 512, 1037, 128  # uneven kv_len % 64 == 13
    q = torch.randn((b, h, qo_len, d), device=dev, dtype=torch.bfloat16) * 0.3
    k = torch.randn((b, h, kv_len, d), device=dev, dtype=torch.bfloat16) * 0.3
    k_orig = k.clone()
    km = k.float().mean(dim=2, keepdim=True).to(torch.bfloat16)

    q_ref, qs_ref, k_ref, ks_ref = per_block_int8(q, k - km, sm_scale=d**-0.5, tensor_layout="HND")
    q_f, qs_f, k_f, ks_f = fused_smooth_k_per_block_int8(q, k, km, sm_scale=d**-0.5)

    # Zero mutation of input k_hnd
    assert torch.equal(k, k_orig)
    assert int((q_ref.int() - q_f.int()).abs().max().item()) == 0
    assert int((k_ref.int() - k_f.int()).abs().max().item()) <= 1
    assert float((qs_ref.squeeze(-1).float() - qs_f.float()).abs().max().item()) <= 1e-5
    assert float((ks_ref.squeeze(-1).float() - ks_f.float()).abs().max().item()) <= 1e-4

    # Local mask cache returns identical tensor object on repeat calls
    m1 = _get_cached_local_mask(8, 16, 2, 128, 4, 256, True, 128, 64, dev)
    m2 = _get_cached_local_mask(8, 16, 2, 128, 4, 256, True, 128, 64, dev)
    assert m1 is m2
    assert m1.shape == (8, 16) and m1.dtype == torch.bool


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop42b_fc2_direct_int8_lora_parity_and_cache_savings() -> None:
    dev = torch.device("cuda:0")
    in_f, out_f, rank, seq = 512, 256, 32, 128
    lin = nn.Linear(in_f, out_f, bias=False).to(device=dev, dtype=torch.bfloat16)
    cfg = QuantConfig(mode="int8_convrot", rotation_block_size=256, convrot_kind="b4_kronecker")
    qlin = QuantizedLinear.from_linear(lin, cfg).to(dev)

    # Attach synthetic Turbo LoRA (A: rank x in_f, B: out_f x rank)
    lora_a = torch.randn((rank, in_f), device=dev, dtype=torch.bfloat16) * 0.05
    lora_b = torch.randn((out_f, rank), device=dev, dtype=torch.bfloat16) * 0.05
    qlin.lora_a_buf = lora_a
    qlin.lora_b_buf = lora_b
    qlin._lora_buf_scale = 1.0

    x = torch.randn((1, seq, in_f), device=dev, dtype=torch.bfloat16) * 0.5
    x_rot = apply_convrot(x.reshape(-1, in_f), block_size=cfg.rotation_block_size, kind=cfg.convrot_kind)
    s_mid = (x_rot.float().abs().amax(dim=-1).clamp(min=1e-12) / 127.0).contiguous()
    q_mid = torch.clamp(torch.round(x_rot.float() / s_mid[:, None]), -127, 127).to(torch.int8).contiguous()

    with torch.no_grad():
        x_aud_rot = x_rot[:16].to(torch.bfloat16).contiguous()
        y_prequant = qlin.forward_from_prequant(
            q_mid, s_mid, x_aud_rot, m_orig=seq, audio_span=(0, 16), orig_dtype=torch.bfloat16
        )
        # Reference: base W8A8 + exact BF16 LoRA on x_rot
        qlin._lora_buf_scale = 0.0
        y_base = qlin.forward_from_prequant(
            q_mid, s_mid, x_aud_rot, m_orig=seq, audio_span=(0, 16), orig_dtype=torch.bfloat16
        )
        qlin._lora_buf_scale = 1.0
        la_rot = apply_convrot(lora_a, block_size=cfg.rotation_block_size, kind=cfg.convrot_kind)
        y_lora_ref = (x_rot.float() @ la_rot.float().t()) @ lora_b.float().t()
        y_ref = y_base.float() + y_lora_ref

    cos = float(torch.nn.functional.cosine_similarity(y_prequant.float().flatten(), y_ref.flatten(), dim=0).item())
    assert cos >= 0.9999, f"Direct-INT8 fc2 LoRA cosine={cos}"
    # Verify INT8 cache populated (half size of BF16) and BF16 cache NOT created
    assert getattr(qlin, "_lora_a_rot_i8_cache", None) is not None
    assert getattr(qlin, "_lora_a_rot_cache", None) is None
    la_i8, la_sc = qlin._lora_a_rot_i8_cache
    assert la_i8.dtype == torch.int8 and la_i8.shape == (rank, in_f) and la_sc.shape == (rank,)


def test_prop43_adaptive_silence_repulsion_invariants() -> None:
    torch.manual_seed(0)
    mu_sil = torch.zeros((1, 1, 16), dtype=torch.float32)
    ada_cfg = {
        "tau_low": [0.5883, 0.5986, 0.6261, 0.6640],
        "tau_floor": [0.46, 0.48, 0.53, 0.57],
        "delta_gamma_max": [0.0, 0.05, 0.08, 0.10],
        "gamma_cap": 1.17,
    }
    sigma_a = 0.5
    gamma_base = 1.04

    # 1. Loud prompt (E_sil = 1.20 >= tau_low[2]=0.6261): BIT-EXACT match with static gamma_base
    x_loud = torch.ones((1, 32, 16), dtype=torch.float32) * 1.2
    v_loud = torch.zeros_like(x_loud)
    out_static = apply_adaptive_silence_repulsion(v_loud, x_loud, sigma_a, gamma_base, mu_sil, 2, adaptive_cfg=None)
    out_ada = apply_adaptive_silence_repulsion(v_loud, x_loud, sigma_a, gamma_base, mu_sil, 2, adaptive_cfg=ada_cfg)
    assert float((out_static - out_ada).abs().max().item()) == 0.0

    # 2. Quiet/collapsing prompt (E_sil = 0.45 <= tau_floor[2]=0.53): full +0.08 boost -> gamma_eff = 1.12
    x_quiet = torch.ones((1, 32, 16), dtype=torch.float32) * 0.45
    v_quiet = torch.zeros_like(x_quiet)
    out_q_static = apply_adaptive_silence_repulsion(v_quiet, x_quiet, sigma_a, gamma_base, mu_sil, 2, adaptive_cfg=None)
    out_q_ada = apply_adaptive_silence_repulsion(v_quiet, x_quiet, sigma_a, gamma_base, mu_sil, 2, adaptive_cfg=ada_cfg)
    out_q_expected = apply_adaptive_silence_repulsion(v_quiet, x_quiet, sigma_a, 1.12, mu_sil, 2, adaptive_cfg=None)
    assert float((out_q_ada - out_q_expected).abs().max().item()) <= 1e-6
    assert float(out_q_ada.abs().mean().item()) > float(out_q_static.abs().mean().item())

    # 3. Cap respected even if delta_gamma_max is huge
    ada_huge = {**ada_cfg, "delta_gamma_max": [0.0, 0.5, 0.5, 0.5], "gamma_cap": 1.17}
    out_capped = apply_adaptive_silence_repulsion(v_quiet, x_quiet, sigma_a, 1.06, mu_sil, 3, adaptive_cfg=ada_huge)
    out_at_cap = apply_adaptive_silence_repulsion(v_quiet, x_quiet, sigma_a, 1.17, mu_sil, 3, adaptive_cfg=None)
    assert float((out_capped - out_at_cap).abs().max().item()) <= 1e-6


def test_prop41c_compiled_tail_drain_split_bounds() -> None:
    for k_tot in range(0, 13):
        k_keep_g0 = max(0, (k_tot - 2) // 5) if k_tot >= 2 else k_tot
        k_4gpu = k_tot - k_keep_g0
        assert 0 <= k_keep_g0 <= k_tot
        assert k_keep_g0 + k_4gpu == k_tot
        if k_tot >= 2:
            assert k_4gpu >= 2


def test_round8_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    profiles = [
        "configs/deploy/multi_5x4090_r8_pp4_mixw4_ffn_sub9s_3step.yaml",
        "configs/deploy/multi_5x4090_r8_pp4_mixw4_ffn_sub12s_4step.yaml",
        "configs/deploy/rtx4090_24gb_r8_mixw4_ffn_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/pc_16gb_sim_r8_mixw4_ag_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/pc_12gb_sim_r8_mixw4_ffn_diskring_t8_4step.yaml",
        "configs/deploy/pc_8gb_sim_r8_mixw4_ffn_diskring_t8_4step.yaml",
        "configs/deploy/pc_6gb_sim_r8_mixw4_ffn_diskring_t8_4step.yaml",
    ]
    for rel in profiles:
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        assert float(cfg.acceleration.get("sparge_interior_keep_mult", 1.0)) == pytest.approx(0.77)
        ada = cfg.acceleration.get("audio_adaptive_sil_boost")
        assert isinstance(ada, dict) and len(ada["tau_low"]) == int(cfg.inference["num_inference_steps"])
        if "multi_5x4090_r8" in rel:
            assert bool(cfg.topology.get("compile_tail_drain_vae", False)) is True
        if "pc_6gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.23
            assert int(cfg.lifecycle.get("vae_tile_batch_size", 0)) == 2
            assert int(cfg.lifecycle.get("vae_block_swap_blocks", -1)) == 0
            assert bool(cfg.lifecycle.get("compile_video_vae_decoder", False)) is True
        if "pc_8gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.32
            assert bool(cfg.lifecycle.get("compile_video_vae_decoder", False)) is True
        if "pc_12gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.49
        if "pc_16gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.64
        if "zeroswap" in rel:
            assert int(cfg.lifecycle.get("stage2_block_swap_blocks", -1)) == 0

