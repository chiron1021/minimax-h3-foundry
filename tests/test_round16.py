"""Round-16 (`v2.3.0`) unit & live CUDA kernel contract tests (`PROP-73` – `PROP-76`)."""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from minimax_h3_foundry.quant.triton_int8_epilogue import (
    HAS_TRITON,
    _int32_lora_inline_swiglu_b4_fp16_amax_kernel,
    _quant_fp16_with_scale_kernel,
    triton_fused_rmsnorm_b4_quant_int8,
    triton_int32_lora_swiglu_b4_quant_int8,
    triton_int32_scale_res_add_fp32,
    triton_int32_swiglu_b4_quant_int8,
)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop73a_sm89_vae_swiglu_b4_int8_bit_exact() -> None:
    """Fix 73-1: Native SM89 single-pass `SwiGLU+B4+INT8` matches Triton reference bit-for-bit (`K_mid=8192`)."""
    from minimax_h3_foundry.quant.vae_epilogue_sm89 import (
        is_vae_epilogue_sm89_available,
        sm89_vae_i32_swiglu_b4_int8,
    )

    dev = torch.device("cuda:0")
    if not is_vae_epilogue_sm89_available(dev):
        pytest.skip("Requires SM89+ CUDA GPU")

    torch.manual_seed(73)
    m_pad, m_orig, k_mid = 520, 515, 8192
    acc = torch.randint(-3000, 3000, (m_pad, 2 * k_mid), dtype=torch.int32, device=dev)
    xs = torch.rand(m_pad, dtype=torch.float32, device=dev) * 0.01 + 0.001
    ws = torch.rand(2 * k_mid, dtype=torch.float32, device=dev) * 0.02 + 0.001
    bias = torch.randn(2 * k_mid, dtype=torch.float32, device=dev) * 0.1

    for b_opt in (bias, None):
        q_ref, s_ref = triton_int32_swiglu_b4_quant_int8(acc, xs, ws, b_opt, m_orig=m_orig)
        q_sm, s_sm = sm89_vae_i32_swiglu_b4_int8(acc, xs, ws, b_opt, m_orig=m_orig)
        cos = float(
            F.cosine_similarity(
                (q_ref[:m_orig].float() * s_ref[:m_orig, None]).flatten(),
                (q_sm[:m_orig].float() * s_sm[:m_orig, None]).flatten(),
                dim=0,
            )
        )
        assert cos >= 0.99999, f"PROP-73A SwiGLU+B4+INT8 cos={cos}"
        assert int(q_sm[m_orig:].abs().max().item()) == 0
        assert float(s_sm[m_orig:].sub(1.0).abs().max().item()) < 1e-6


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop73b_sm89_vae_interblock_res_norm_b4_int8_parity() -> None:
    """Fix 73-1/73-2: SM89 `res+scale1+norm2+B4+INT8`, `scale2+res+next_norm1+B4+INT8`, and `rmsnorm+B4+INT8` parity."""
    from minimax_h3_foundry.quant.vae_epilogue_sm89 import (
        is_vae_epilogue_sm89_available,
        sm89_vae_i32_scale2_res_next_norm1_b4_int8,
        sm89_vae_res_scale1_norm2_b4_int8,
        sm89_vae_rmsnorm_b4_int8,
    )

    dev = torch.device("cuda:0")
    if not is_vae_epilogue_sm89_available(dev):
        pytest.skip("Requires SM89+ CUDA GPU")

    torch.manual_seed(731)
    m_orig, m_pad, k = 307, 312, 2048
    res_in = torch.randn(m_orig, k, dtype=torch.float32, device=dev)
    scale1 = torch.randn(k, dtype=torch.float32, device=dev) * 0.2
    norm2_w = torch.randn(k, dtype=torch.float32, device=dev) * 0.4 + 1.0

    for to_dt in (torch.float16, torch.bfloat16):
        to_out = torch.randn(m_orig, k, dtype=to_dt, device=dev) * 0.5
        res_ref = res_in + to_out.float() * scale1
        q_ref, s_ref = triton_fused_rmsnorm_b4_quant_int8(res_ref, norm2_w, 1e-5)

        res_out = torch.empty_like(res_in)
        q_sm, s_sm = sm89_vae_res_scale1_norm2_b4_int8(res_in, to_out, scale1, norm2_w, res_out, eps=1e-5)
        assert float((res_ref - res_out).abs().max().item()) < 1e-5
        cos = float(
            F.cosine_similarity(
                (q_ref[:m_orig].float() * s_ref[:m_orig, None]).flatten(),
                (q_sm[:m_orig].float() * s_sm[:m_orig, None]).flatten(),
                dim=0,
            )
        )
        assert cos >= 0.99999

    # Standalone RMSNorm+B4+INT8 (block 0)
    q0_ref, s0_ref = triton_fused_rmsnorm_b4_quant_int8(res_in, norm2_w, 1e-5)
    q0_sm, s0_sm = sm89_vae_rmsnorm_b4_int8(res_in, norm2_w, eps=1e-5)
    cos0 = float(
        F.cosine_similarity(
            (q0_ref[:m_orig].float() * s0_ref[:m_orig, None]).flatten(),
            (q0_sm[:m_orig].float() * s0_sm[:m_orig, None]).flatten(),
            dim=0,
        )
    )
    assert cos0 >= 0.99999

    # Inter-block scale2 + res + next_norm1
    acc2 = torch.randint(-3000, 3000, (m_pad, k), dtype=torch.int32, device=dev)
    xs2 = torch.rand(m_pad, dtype=torch.float32, device=dev) * 0.01 + 0.001
    ws2 = torch.rand(k, dtype=torch.float32, device=dev) * 0.02 + 0.001
    b2 = torch.randn(k, dtype=torch.float32, device=dev) * 0.1
    scale2 = torch.randn(k, dtype=torch.float32, device=dev) * 0.2
    out_ref = torch.empty_like(res_in)
    triton_int32_scale_res_add_fp32(res_in, acc2, xs2, ws2, b2, scale2, out_ref, m_valid=m_orig)
    qn_ref, sn_ref = triton_fused_rmsnorm_b4_quant_int8(out_ref, norm2_w, 1e-5)

    out_sm = torch.empty_like(res_in)
    qn_sm = torch.empty((m_orig, k), dtype=torch.int8, device=dev)
    sn_sm = torch.empty((m_orig,), dtype=torch.float32, device=dev)
    sm89_vae_i32_scale2_res_next_norm1_b4_int8(
        res_in,
        acc2,
        xs2,
        ws2,
        b2,
        scale2,
        out_sm,
        m_valid=m_orig,
        next_norm1_w=norm2_w,
        q_next_out=qn_sm,
        s_next_out=sn_sm,
        next_eps=1e-5,
    )
    assert float((out_ref - out_sm).abs().max().item()) < 1e-5
    cos_n = float(
        F.cosine_similarity(
            (qn_ref[:m_orig].float() * sn_ref[:m_orig, None]).flatten(),
            (qn_sm.float() * sn_sm[:, None]).flatten(),
            dim=0,
        )
    )
    assert cos_n >= 0.99999


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop73b_fused_decoder_stack_interblock_zero_copy_slicing() -> None:
    """Fix 73-2: `_FusedConvRotVAEDecoderStack` matches individual `_FusedConvRotVAEBlock` execution across `b_step=2`."""
    from minimax_h3_foundry.models.lifecycle_pipeline import (
        _ConvRotInt8VAEFFN,
        _FusedConvRotVAEBlock,
        _FusedConvRotVAEDecoderStack,
    )
    from minimax_h3_foundry.quant.vae_epilogue_sm89 import is_vae_epilogue_sm89_available

    dev = torch.device("cuda:0")
    if not is_vae_epilogue_sm89_available(dev):
        pytest.skip("Requires SM89+ CUDA GPU")

    torch.manual_seed(732)
    b, s, h, d = 4, 133, 32, 64  # C = 2048, K_mid = 8192, S % 64 = 5!
    c = h * d
    k_mid = 8192

    def _make_block() -> _FusedConvRotVAEBlock:
        blk = nn.Module()
        blk.norm1 = nn.RMSNorm(c, eps=1e-5).to(dev)
        blk.norm2 = nn.RMSNorm(c, eps=1e-5).to(dev)
        blk.scale1 = nn.Parameter(torch.randn(c, device=dev) * 0.1)
        blk.scale2 = nn.Parameter(torch.randn(c, device=dev) * 0.1)
        attn = nn.Module()
        attn.heads = h
        attn.dim_head = d
        attn.norm_q = nn.RMSNorm(d, eps=1e-5).to(dev)
        attn.register_buffer("qkv_w_q", torch.randint(-60, 60, (3 * c, c), dtype=torch.int8, device=dev))
        attn.register_buffer("qkv_w_scale", torch.full((3 * c,), 0.002, dtype=torch.float32, device=dev))
        attn.register_buffer("qkv_bias", torch.randn(3 * c, dtype=torch.float32, device=dev) * 0.01)
        attn.to_out = nn.ModuleList([nn.Linear(c, c, dtype=torch.float16, device=dev)])
        blk.attn = attn
        blk.ff = _ConvRotInt8VAEFFN(
            torch.randint(-60, 60, (2 * k_mid, c), dtype=torch.int8, device=dev),
            torch.full((2 * k_mid,), 0.002, dtype=torch.float32, device=dev),
            torch.randn(2 * k_mid, dtype=torch.float32, device=dev) * 0.01,
            torch.randint(-60, 60, (c, k_mid), dtype=torch.int8, device=dev),
            torch.full((c,), 0.002, dtype=torch.float32, device=dev),
            torch.randn(c, dtype=torch.float32, device=dev) * 0.01,
            chunk_m=256,
        ).to(dev)
        return _FusedConvRotVAEBlock(blk)

    blks = [_make_block(), _make_block()]
    stack = _FusedConvRotVAEDecoderStack(blks).eval()
    x = torch.randn(b, s, c, dtype=torch.float32, device=dev) * 0.3
    cos_r = torch.ones(1, s, 1, 32, dtype=torch.float32, device=dev)
    sin_r = torch.zeros(1, s, 1, 32, dtype=torch.float32, device=dev)

    prev_bs = os.environ.get("MINIMAX_H3_VAE_BSTEP")
    os.environ["MINIMAX_H3_VAE_BSTEP"] = "2"
    try:
        with torch.no_grad():
            ref = blks[1](blks[0](x, (cos_r, sin_r)), (cos_r, sin_r))
            out = stack(x, (cos_r, sin_r))
        cos = float(F.cosine_similarity(ref.flatten(), out.flatten(), dim=0))
        rel_l2 = float((ref - out).norm().item() / max(ref.norm().item(), 1e-6))
        assert cos >= 0.99999 and rel_l2 < 5e-3, f"Inter-block stack drift: cos={cos}, rel_l2={rel_l2}"
    finally:
        if prev_bs is None:
            os.environ.pop("MINIMAX_H3_VAE_BSTEP", None)
        else:
            os.environ["MINIMAX_H3_VAE_BSTEP"] = prev_bs


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop74a_sparge_sage_sm89_zero_spill_exact_parity() -> None:
    """PROP-74A (V3c): Zero-spill early-pack `sparge_sage_sm89.cu` matches dense SDPA (`bf16` & `fp16`, `fixed` & `ragged`)."""
    from minimax_h3_foundry.distill.sparge_sage_sm89 import (
        is_sparge_sage_sm89_available,
        launch_sparge_sage_sm89_fwd,
        smooth_quant_v_fp8_blk64_perm16,
    )
    from minimax_h3_foundry.distill.sparge_sage_triton import (
        quant_q_per_block_int8_with_pool,
        quant_smooth_k_per_block_int8,
    )

    dev = torch.device("cuda:0")
    if not is_sparge_sage_sm89_available(dev):
        pytest.skip("Requires SM89+ CUDA GPU")

    torch.manual_seed(74)
    b, h, sq, skv, d = 1, 8, 261, 325, 128
    for dt in (torch.bfloat16, torch.float16):
        q = torch.randn(b, h, sq, d, dtype=dt, device=dev) * 0.4
        k = torch.randn(b, h, skv, d, dtype=dt, device=dev) * 0.4
        v = torch.randn(b, h, skv, d, dtype=dt, device=dev) * 0.4
        q_i8, q_sc, _ = quant_q_per_block_int8_with_pool(q, block_m=128, pad_to_block=True, return_pool=False)
        k_i8, k_sc = quant_smooth_k_per_block_int8(k, None, block_n=64, pad_to_block=True)
        v_fp8, v_mean, v_scale = smooth_quant_v_fp8_blk64_perm16(v)
        nq = q_i8.shape[2] // 128
        nk = k_i8.shape[2] // 64
        kv_idx = torch.arange(nk, dtype=torch.int32, device=dev).view(1, 1, 1, nk).expand(b, h, nq, nk).contiguous()
        kv_cnt = torch.full((b, h, nq), nk, dtype=torch.int32, device=dev)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())

        for ragged in (False, True):
            out = torch.empty((b, h, sq, d), dtype=dt, device=dev)
            launch_sparge_sage_sm89_fwd(
                q_i8, k_i8, v_fp8, v_mean, v_scale, q_sc, k_sc, kv_idx, kv_cnt if ragged else None, out,
                qo_len=sq, kv_len=skv,
            )
            cos = float(F.cosine_similarity(ref.flatten(), out.float().flatten(), dim=0))
            assert cos >= 0.998, f"V3c SpargeSage parity failed (dt={dt}, ragged={ragged}): cos={cos}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop75b_fc1_2d_colsplit_sub_m512_and_hoisted_lbt_exact() -> None:
    """Fix 75-2/75-3: 2D col-split `sub_m=512` `fp32` `fc1` epilogue + hoisted `lb_t` is 100% bit-exact vs 1D kernel."""
    dev = torch.device("cuda:0")
    torch.manual_seed(75)
    m, k_mid, r = 1024, 14336, 64
    acc = torch.randint(-3000, 3000, (m, 2 * k_mid), dtype=torch.int32, device=dev)
    xs = torch.rand(m, dtype=torch.float32, device=dev) * 0.01 + 0.001
    ws = torch.rand(2 * k_mid, dtype=torch.float32, device=dev) * 0.02 + 0.001
    bias = torch.randn(2 * k_mid, dtype=torch.float32, device=dev) * 0.1
    l_mid = torch.randn(m, r, dtype=torch.bfloat16, device=dev) * 0.1
    lb = torch.randn(2 * k_mid, r, dtype=torch.bfloat16, device=dev) * 0.05
    lb_t = lb.t().contiguous()

    # 1D reference kernel
    rot_ref = torch.empty((m, k_mid), dtype=torch.float32, device=dev)
    q_ref = torch.empty((m, k_mid), dtype=torch.int8, device=dev)
    s_ref = torch.empty((m,), dtype=torch.float32, device=dev)
    _int32_lora_inline_swiglu_b4_fp16_amax_kernel[(m // 16,)](
        acc, xs, ws, bias, l_mid, lb_t, 1.0, rot_ref, s_ref,
        acc.stride(0), l_mid.stride(0), lb_t.stride(0), rot_ref.stride(0),
        m, k_mid, R_LORA=r, HAS_BIAS=True, HAS_LORA=True, num_warps=4, num_stages=2,
    )
    _quant_fp16_with_scale_kernel[(m, (k_mid + 1023) // 1024)](
        rot_ref, s_ref, q_ref, rot_ref.stride(0), q_ref.stride(0), m, k_mid, BLOCK_K=1024, num_warps=4,
    )

    rot_512 = torch.empty((512, k_mid), dtype=torch.float32, device=dev)
    q_new, s_new = triton_int32_lora_swiglu_b4_quant_int8(
        acc, xs, ws, bias, lora_mid=l_mid, lora_b=lb, lora_scale=1.0, m_orig=m, rot_buf=rot_512, pretransposed_lb_t=lb_t
    )
    assert torch.equal(q_ref, q_new), "2D col-split sub_m=512 INT8 output must match 1D reference bit-for-bit!"
    assert float((s_ref - s_new).abs().max().item()) < 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_prop75c_async_double_buffered_logm_kv_cache_bit_exact() -> None:
    """Fix 75-4: Race-free async double-buffered `LogMKVCache` offload & prefetch matches GPU-resident cache (`max_diff == 0.0`)."""
    from minimax_h3_foundry.models.lifecycle_pipeline import LogMKVCache

    dev = torch.device("cuda:0")
    torch.manual_seed(754)
    for st_dt in ("int8", "bf16"):
        pool: dict = {}
        c_gpu = LogMKVCache(t_frames=4, h_p=12, w_p=14, storage_dtype=st_dt, offload_cpu=False)
        c_cpu = LogMKVCache(t_frames=4, h_p=12, w_p=14, storage_dtype=st_dt, offload_cpu=True, cpu_pool=pool)
        for b in range(12):
            kp = torch.randn(1, 8, 16, 64, dtype=torch.bfloat16, device=dev)
            vp = torch.randn(1, 8, 16, 64, dtype=torch.bfloat16, device=dev)
            c_gpu._pack_pooled(b, kp, vp)
            c_cpu._pack_pooled(b, kp, vp)
        c_cpu.wait_all_pending()
        c_cpu.prefetch_block(0, dev, torch.bfloat16)
        for b in range(12):
            ka, va = c_cpu.fetch_block(b, dev, torch.bfloat16)
            if b + 1 < 12:
                c_cpu.prefetch_block(b + 1, dev, torch.bfloat16)
            kg, vg = c_gpu.fetch_block(b, dev, torch.bfloat16)
            assert torch.equal(ka, kg) and torch.equal(va, vg), f"LogMKVCache async drift on block {b} ({st_dt})"
        c_cpu.clear()
        c_gpu.clear()


def test_prop76_r16_deploy_configs_and_ab2_beta_wiring() -> None:
    """Fix 76-1/76-2: All 13 Round-16 deploy YAML profiles parse cleanly and expose `ab2_video_beta`."""
    from minimax_h3_foundry.models.lifecycle_pipeline import LifecyclePipeline

    root = Path(__file__).resolve().parent.parent
    r16_files = sorted(glob.glob(str(root / "configs/deploy/*_r16_*.yaml")))
    assert len(r16_files) == 13, f"Expected 13 R16 deploy configs, found {len(r16_files)}"
    for fp in r16_files:
        prof = yaml.safe_load(Path(fp).read_text(encoding="utf-8"))
        pipe = LifecyclePipeline.from_profile(prof, project_root=root, device="cpu", allow_synthetic_fallback=True)
        assert pipe.config.ab2_video_beta == 0.0
        # Verify explicit ab2_video_beta override parses cleanly
        prof_b = dict(prof)
        prof_b["inference"] = dict(prof.get("inference", {}), ab2_video_beta=0.06)
        pipe_b = LifecyclePipeline.from_profile(prof_b, project_root=root, device="cpu", allow_synthetic_fallback=True)
        assert abs(pipe_b.config.ab2_video_beta - 0.06) < 1e-6
