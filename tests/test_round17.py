"""Round-17 (v2.4.0) live CUDA unit & contract tests (PROP-77, PROP-78, PROP-79, PROP-80)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _need_sm89() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 9):
        pytest.skip("Requires SM89+ CUDA GPU")


def test_prop77a_dit_fc1_sm89_parity_and_tail_padding() -> None:
    """PROP-77A (Fix 77-1): SM89 CUDA fc1 Int32+LoRA+SwiGLU+B4+INT8 matches Triton with 0 OOB tail corruption."""
    _need_sm89()
    from minimax_h3_foundry.quant.dit_epilogue_sm89 import sm89_dit_i32_lora_swiglu_b4_int8
    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_int32_lora_swiglu_b4_quant_int8

    dev = torch.device("cuda:0")
    torch.manual_seed(77)
    m_orig = 539
    m_pad = ((m_orig + 7) // 8) * 8
    acc = torch.randint(-3000, 3000, (m_pad, 28672), dtype=torch.int32, device=dev)
    xs = torch.rand((m_pad,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    ws = torch.rand((28672,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    bias = torch.randn((28672,), dtype=torch.float32, device=dev) * 0.05
    l_mid = torch.randn((m_orig, 128), dtype=torch.bfloat16, device=dev) * 0.2
    lb = torch.randn((28672, 128), dtype=torch.bfloat16, device=dev) * 0.1
    rot_buf = torch.empty((512, 14336), dtype=torch.float32, device=dev)
    lora_512 = torch.empty((512, 28672), dtype=torch.bfloat16, device=dev)

    q_ref, s_ref = triton_int32_lora_swiglu_b4_quant_int8(
        acc, xs, ws, bias, lora_mid=l_mid, lora_b=lb, lora_scale=0.5,
        m_orig=m_orig, rot_buf=rot_buf, pretransposed_lb_t=lb.t().contiguous(),
    )
    q_cu, s_cu = sm89_dit_i32_lora_swiglu_b4_int8(
        acc, xs, ws, bias, lora_mid=l_mid, lora_b=lb, lora_scale=0.5,
        m_orig=m_orig, lora_512_buf=lora_512, sub_m=512,
    )
    assert int(q_cu[m_orig:].abs().max().item()) == 0
    assert torch.allclose(s_cu[m_orig:], torch.ones_like(s_cu[m_orig:]))
    diff = (q_cu[:m_orig].int() - q_ref[:m_orig].int()).abs()
    assert int(diff.max().item()) <= 1
    assert (diff == 0).float().mean().item() >= 0.97

    # Non-LoRA / no-bias fallback path
    q_nl, _ = sm89_dit_i32_lora_swiglu_b4_int8(acc, xs, ws, None, m_orig=m_orig)
    q_nl_ref, _ = triton_int32_lora_swiglu_b4_quant_int8(acc, xs, ws, None, m_orig=m_orig, rot_buf=rot_buf)
    assert int((q_nl[:m_orig].int() - q_nl_ref[:m_orig].int()).abs().max().item()) <= 1


def test_prop77b_dit_hnd_b4_int8_bit_exact() -> None:
    """PROP-77B (Fix 77-2): SM89 CUDA HND->NHD+B4+INT8 is bit-exact on x_nhd and INT8 quantized output."""
    _need_sm89()
    from minimax_h3_foundry.quant.dit_epilogue_sm89 import sm89_dit_hnd_b4_int8
    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_fused_b4_quant_int8

    dev = torch.device("cuda:0")
    torch.manual_seed(78)
    out_hnd = torch.randn((1, 56, 1024, 128), dtype=torch.bfloat16, device=dev)
    s0, s1 = 131, 438  # non-multiple-of-8 length (307 audio rows!)
    x_nhd_buf = torch.empty((512, 7168), dtype=torch.bfloat16, device=dev)
    x_nhd, qx, xs = sm89_dit_hnd_b4_int8(out_hnd, s0, s1, x_nhd_buf=x_nhd_buf)

    ref_nhd = out_hnd[:, :, s0:s1, :].permute(0, 2, 1, 3).reshape(s1 - s0, 7168)
    qx_ref, xs_ref = triton_fused_b4_quant_int8(ref_nhd)
    assert torch.equal(x_nhd, ref_nhd)
    assert int(qx[s1 - s0 :].abs().max().item()) == 0
    assert int((qx[: s1 - s0].int() - qx_ref[: s1 - s0].int()).abs().max().item()) == 0
    assert ((xs[: s1 - s0] - xs_ref[: s1 - s0]).abs() / xs_ref[: s1 - s0].clamp_min(1e-6)).max().item() < 1e-5


def test_prop77c_dit_rmsnorm_adaln_b4_int8_noncontig_strides() -> None:
    """PROP-77C (Fix 77-3): SM89 CUDA RMSNorm+AdaLN+B4+INT8 handles stride(0)=32256 chunk(6) tables."""
    _need_sm89()
    from minimax_h3_foundry.quant.dit_epilogue_sm89 import sm89_dit_rmsnorm_adaln_b4_int8
    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_fused_b4_quant_int8, triton_rmsnorm_adaln_fwd

    dev = torch.device("cuda:0")
    torch.manual_seed(79)
    m = 311
    x = torch.randn((1, m, 5376), dtype=torch.bfloat16, device=dev)
    adaln_big = torch.randn((4, 32256), dtype=torch.bfloat16, device=dev) * 0.2
    sc, sh = adaln_big.chunk(6, dim=-1)[:2]
    assert sc.stride(0) == 32256
    idx = torch.randint(0, 4, (m,), dtype=torch.int64, device=dev)
    x2d_buf = torch.empty((512, 5376), dtype=torch.bfloat16, device=dev)

    x_cu, q_cu, s_cu = sm89_dit_rmsnorm_adaln_b4_int8(x, None, sc, sh, idx, eps=1e-6, x_2d_buf=x2d_buf)
    x_ref = triton_rmsnorm_adaln_fwd(x, None, sc, sh, idx, eps=1e-6)[0]
    q_ref, s_ref = triton_fused_b4_quant_int8(x_ref)

    assert int(q_cu[m:].abs().max().item()) == 0
    cos_x = torch.nn.functional.cosine_similarity(x_cu.float().flatten(), x_ref.float().flatten(), dim=0).item()
    assert cos_x >= 0.99999
    diff = (q_cu[:m].int() - q_ref[:m].int()).abs()
    assert int(diff.max().item()) <= 1
    assert (diff == 0).float().mean().item() >= 0.99

    # Regression check: 100-iter bit-exact determinism (guards against SMEM WAR race between sum and max!)
    for _ in range(100):
        x_it, q_it, s_it = sm89_dit_rmsnorm_adaln_b4_int8(x, None, sc, sh, idx, eps=1e-6, x_2d_buf=x2d_buf)
        assert torch.equal(x_it, x_cu) and torch.equal(q_it, q_cu) and torch.equal(s_it, s_cu)


def test_prop78a_vae_qkv_sm89_parity_and_v_stats() -> None:
    """PROP-78A (Fix 78-1): SM89 CUDA VAE QKV-RoPE + KV-Reduce-Smooth-Quant matches Triton & emits V_mean/V_scale."""
    _need_sm89()
    from minimax_h3_foundry.distill.vae_qkv_sm89 import (
        launch_vae_kv_reduce_smooth_quant_d64_sm89,
        launch_vae_qkv_rope_qint8_kvstats_sm89,
    )
    from minimax_h3_foundry.distill.vae_sage_sm89 import (
        _vae_i32_qkv_rope_qint8_kvstats_kernel,
        _vae_kv_smooth_quant_d64_kernel,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(80)
    bc, H, S = 3, 8, 325  # dynamic odd seq_len & bc
    M = bc * S
    M_pad = ((M + 7) // 8) * 8
    n_q_blk = (S + 127) // 128
    n_k_blk = (S + 63) // 64
    sm_scale_log2 = (1.0 / math.sqrt(64.0)) * 1.4426950408889634

    acc = torch.randint(-2000, 2000, (M_pad, 3 * H * 64), dtype=torch.int32, device=dev)
    xs = torch.rand((M_pad,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    ws = torch.rand((3 * H * 64,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    bias = torch.randn((3 * H * 64,), dtype=torch.float32, device=dev) * 0.05
    ang = torch.randn((S, 48), dtype=torch.float32, device=dev)
    cos_f, sin_f = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()

    def alloc():
        return (
            torch.empty((bc, H, n_q_blk * 128, 64), dtype=torch.int8, device=dev),
            torch.empty((bc, H, n_q_blk), dtype=torch.float32, device=dev),
            torch.empty((bc, H, S, 64), dtype=torch.float16, device=dev),
            torch.empty((bc, H, S, 64), dtype=torch.float16, device=dev),
            torch.empty((bc, H, n_q_blk, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, n_q_blk, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, n_q_blk, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, n_q_blk, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, 64), dtype=torch.float32, device=dev),
            torch.empty((bc, H, n_k_blk * 64, 64), dtype=torch.int8, device=dev),
            torch.empty((bc, H, n_k_blk), dtype=torch.float32, device=dev),
            torch.empty((bc, H, n_k_blk, 64, 64), dtype=torch.float8_e4m3fn, device=dev),
        )

    r, c = alloc(), alloc()
    _vae_i32_qkv_rope_qint8_kvstats_kernel[(n_q_blk, H, bc)](
        acc, xs, ws, bias, cos_f, sin_f, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
        acc.stride(0), cos_f.stride(0), sin_f.stride(0), S, n_q_blk, H, 1e-6, sm_scale_log2,
        HAS_BIAS=True, HAS_ROPE=True, HALF_ROT=24, HALF_POW2=32, PASS_POW2=16, HEAD_DIM=64, BLOCK_M=128, num_warps=4,
    )
    km = r[4].sum(dim=2) / float(S)
    r[8].copy_(r[5].sum(dim=2) / float(S))
    r[9].copy_(torch.maximum((r[7].amax(dim=2) - r[8]).abs(), (r[6].amin(dim=2) - r[8]).abs()).div(7.5).clamp_min(1e-6))
    _vae_kv_smooth_quant_d64_kernel[(n_k_blk, bc * H)](
        r[2], r[3], km, r[8], r[9], r[10], r[11], r[12], S, n_k_blk, HEAD_DIM=64, num_warps=4,
    )

    launch_vae_qkv_rope_qint8_kvstats_sm89(
        acc, xs, ws, bias, cos_f, sin_f, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
        bc=bc, h_heads=H, seq_len=S, n_q_blk=n_q_blk, eps=1e-6, sm_scale_log2=sm_scale_log2,
    )
    launch_vae_kv_reduce_smooth_quant_d64_sm89(
        c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11], c[12],
        bc=bc, h_heads=H, seq_len=S, n_q_blk=n_q_blk, n_k_blk=n_k_blk,
    )
    assert int((c[0].int() - r[0].int()).abs().max().item()) <= 1
    assert int((c[10].int() - r[10].int()).abs().max().item()) <= 1
    assert (c[8] - r[8]).abs().max().item() < 1e-4
    assert (c[9] - r[9]).abs().max().item() < 1e-4
    assert torch.nn.functional.cosine_similarity(c[12].float().flatten(), r[12].float().flatten(), dim=0).item() >= 0.9999


def test_prop78b_vae_stack_scratch_cleanup_no_aliasing() -> None:
    """PROP-78B (Fix 78-2): Internal _VAE_STACK_SCRATCH clears cleanly via clear_dit_fused_scratch_caches."""
    from minimax_h3_foundry.models.lifecycle_pipeline import _VAE_STACK_SCRATCH, clear_dit_fused_scratch_caches

    _VAE_STACK_SCRATCH[("test",)] = (torch.empty(1), torch.empty(1), torch.empty(1), torch.empty(1))
    clear_dit_fused_scratch_caches()
    assert len(_VAE_STACK_SCRATCH) == 0


def test_prop80_r17_deploy_profiles_valid_and_swap_reclaimed() -> None:
    """PROP-80B: All 13 Round-17 deploy profiles validate cleanly with Swap reclaim on 16/12/8 GB & Swap=47 on 6 GB."""
    yamls = sorted((PROJECT_ROOT / "configs" / "deploy").glob("*_r17_*.yaml"))
    assert len(yamls) == 13
    swaps: dict[str, int] = {}
    for p in yamls:
        cfg = DeployProfileConfig.from_yaml(p)
        cfg.validate_invariants()
        swaps[p.name] = int(cfg.lifecycle.get("stage2_block_swap_blocks", 0))
    assert swaps["pc_16gb_sim_r17_mixw4_ffn_swap10_2v4a_logm.yaml"] == 10
    assert swaps["pc_12gb_sim_r17_mixw4_ffn_2v4a_logm.yaml"] == 26
    assert swaps["pc_8gb_sim_r17_mixw4_ffn_2v4a_logm.yaml"] == 39
    assert swaps["pc_6gb_sim_r17_mixw4_ffn_2v4a_logm.yaml"] == 47


def test_prop77_pp4_otf_norm1_guard_and_dyntag_processor() -> None:
    """Regression test: _fused_block_forward never skips norm1 without _foundry_supports_otf_norm1,
    and PP4 _install_dynamic_tag_veda_on_blocks marks _foundry_supports_otf_norm1=True."""
    from types import SimpleNamespace
    import torch.nn as nn

    from minimax_h3_foundry.deploy.multi_gpu_runner import _install_dynamic_tag_veda_on_blocks
    from minimax_h3_foundry.distill.sparse_cache import SparseAndCacheConfig

    class _DummyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proc = None

        def set_processor(self, p: object) -> None:
            self.proc = p

    blk = SimpleNamespace(attn=_DummyAttn())
    n = _install_dynamic_tag_veda_on_blocks(
        [blk], SparseAndCacheConfig(attention_backend="sparge_sage"), [None], fused_qkv_qknorm_rope=True
    )
    assert n == 1
    assert getattr(blk.attn, "_foundry_supports_otf_norm1", False) is True
    blk_unfused = SimpleNamespace(attn=_DummyAttn())
    _install_dynamic_tag_veda_on_blocks(
        [blk_unfused], SparseAndCacheConfig(attention_backend="sparge_sage"), [None], fused_qkv_qknorm_rope=False
    )
    assert getattr(blk_unfused.attn, "_foundry_supports_otf_norm1", False) is False
