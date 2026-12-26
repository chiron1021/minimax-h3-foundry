"""Round-15 (`v2.2.0`) unit & live CUDA kernel contract tests (`PROP-69` – `PROP-72`)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from minimax_h3_foundry.quant.triton_int8_epilogue import (
    HAS_TRITON,
    triton_int32_swiglu_b4_quant_int8,
    triton_rgb_fp16_to_nv12_uint8,
    triton_zone_b1_bf16qk_fp16v_attn,
)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop69a_vae_sage_sm89_d64_parity_and_tail_masking() -> None:
    """Fix 69-1: Native SM89 D=64 VAE attention matches exact FP32 SDPA across non-multiple-of-64 S_t=1797."""
    from minimax_h3_foundry.distill.vae_sage_sm89 import (
        is_vae_sage_sm89_d64_available,
        vae_attn_sm89_d64_hnd_impl,
    )

    dev = torch.device("cuda:0")
    if not is_vae_sage_sm89_d64_available(dev):
        pytest.skip("SM89 D=64 VAE attention requires SM89+ CUDA GPU")

    torch.manual_seed(69)
    b, h, s, d = 2, 8, 517, 64  # 517 % 64 = 5 (exact same tail remainder as S_t=1797!)
    q = torch.randn((b, h, s, d), dtype=torch.float16, device=dev) * 0.5
    k = (torch.randn((b, h, s, d), dtype=torch.float16, device=dev) * 0.4 + 0.6 * q).to(torch.float16)
    v = torch.randn((b, h, s, d), dtype=torch.float16, device=dev) * 0.5 + 0.1

    out = vae_attn_sm89_d64_hnd_impl(q, k, v)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False).transpose(1, 2).reshape(b, s, h * d)
    assert out.shape == (b, s, h * d) and out.dtype == torch.float16 and torch.isfinite(out).all()
    cos = float(F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0))
    assert cos >= 0.999, f"PROP-69A SM89 D=64 cosine similarity too low: {cos:.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop69a_vae_convrot_qkv_sm89_custom_op_end_to_end() -> None:
    """Fix 69-1/69-2: Custom op `minimax_h3::vae_convrot_qkv_sm89_attn` matches reference ConvRot QKV + RoPE + SDPA."""
    from minimax_h3_foundry.distill.vae_sage_sm89 import (
        clear_vae_attn_scratch_cache,
        is_vae_sage_sm89_d64_available,
    )
    from minimax_h3_foundry.quant.convrot import comfy_b4_kronecker_matrix

    dev = torch.device("cuda:0")
    if not is_vae_sage_sm89_d64_available(dev):
        pytest.skip("SM89 D=64 VAE attention requires SM89+ CUDA GPU")

    torch.manual_seed(690)
    b, s, h, d = 2, 133, 4, 64  # C = 256, S % 64 = 5
    c = h * d
    x = torch.randn((b, s, c), dtype=torch.float32, device=dev) * 0.5
    nw = torch.rand((c,), dtype=torch.float32, device=dev) + 0.5
    w_orig = torch.randn((3 * c, c), dtype=torch.float32, device=dev) * 0.05
    bias = torch.randn((3 * c,), dtype=torch.float32, device=dev) * 0.02

    b4 = comfy_b4_kronecker_matrix(256, dtype=torch.float32, device=dev)
    w_rot = (w_orig.reshape(3 * c, c // 256, 256) @ b4).reshape(3 * c, c)
    ws = (w_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    wq = torch.clamp(torch.round(w_rot / ws.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()

    angles = torch.randn((s, d), dtype=torch.float32, device=dev)
    cos_2d, sin_2d = torch.cos(angles), torch.sin(angles)

    out = torch.ops.minimax_h3.vae_convrot_qkv_sm89_attn(
        x, nw, wq, ws, bias, cos_2d, sin_2d, h, d, 1e-5, 1e-5, 25200
    )
    # Reference FP32
    xn = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw
    qkv = F.linear(xn, w_orig, bias)
    q, k, v = qkv.chunk(3, dim=-1)
    q = q.view(b, s, h, d)
    k = k.view(b, s, h, d)
    v = v.view(b, s, h, d).transpose(1, 2)
    q = q * torch.rsqrt(q.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    k = k * torch.rsqrt(k.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
    c_lo, c_hi = cos_2d[:, :32].view(1, s, 1, 32), cos_2d[:, 32:].view(1, s, 1, 32)
    s_lo, s_hi = sin_2d[:, :32].view(1, s, 1, 32), sin_2d[:, 32:].view(1, s, 1, 32)
    q = torch.cat([q[..., :32] * c_lo - q[..., 32:] * s_lo, q[..., 32:] * c_hi + q[..., :32] * s_hi], dim=-1).transpose(1, 2)
    k = torch.cat([k[..., :32] * c_lo - k[..., 32:] * s_lo, k[..., 32:] * c_hi + k[..., :32] * s_hi], dim=-1).transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=False).transpose(1, 2).reshape(b, s, c)

    cos_sim = float(F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0))
    assert out.shape == (b, s, c) and out.dtype == torch.float16 and torch.isfinite(out).all()
    assert cos_sim >= 0.998, f"PROP-69A custom op end-to-end cos_sim too low: {cos_sim:.6f}"
    clear_vae_attn_scratch_cache()


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop69b_gpu_bt709_nv12_and_sub_m_1024_bit_exact() -> None:
    """Fix 69-3 & Fix 69-4: BT.709 limited-range GPU NV12 matches exact BT.709 math & sub_m=1024 VAE SwiGLU is bit-exact."""
    dev = torch.device("cuda:0")
    torch.manual_seed(691)
    # 1. BT.709 limited-range NV12 check (exact `(1, 3, T, H, W)` ImageNet-normalized input)
    t, h, w = 4, 64, 96
    px_mean = (0.485, 0.456, 0.406)
    px_std = (0.229, 0.224, 0.225)
    rgb01_in = torch.rand((1, 3, t, h, w), dtype=torch.float32, device=dev)
    m_t = torch.tensor(px_mean, device=dev).view(1, 3, 1, 1, 1)
    s_t = torch.tensor(px_std, device=dev).view(1, 3, 1, 1, 1)
    chunk_norm = ((rgb01_in - m_t) / s_t).to(torch.float16)
    nv12 = triton_rgb_fp16_to_nv12_uint8(chunk_norm, px_mean=px_mean, px_std=px_std)
    assert nv12.shape == (t, h * 3 // 2, w) and nv12.dtype == torch.uint8

    # Exact FP32 reference in [0, 1] -> BT.709 limited range
    rgb01 = (chunk_norm.float() * s_t + m_t).clamp(0.0, 1.0)[0]  # (3, T, H, W)
    r, g, b_ch = rgb01[0], rgb01[1], rgb01[2]
    y_ref = (16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b_ch)).round().clamp(16, 235)
    y_got = nv12[:, :h, :].float()
    assert float((y_got - y_ref).abs().max()) <= 1.0, "BT.709 NV12 Y-plane mismatch!"

    # 2. L2-hot sub_m=1024 VAE SwiGLU bit-exact check (M=2048 > 1024)
    m, k_mid = 2048, 512
    acc = torch.randint(-3000, 3000, (m, 2 * k_mid), dtype=torch.int32, device=dev)
    xs = torch.rand((m,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    ws = torch.rand((2 * k_mid,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    rot_small = torch.empty((1024, k_mid), dtype=torch.float16, device=dev)
    q_s, s_s = triton_int32_swiglu_b4_quant_int8(acc, xs, ws, m_orig=m, rot_buf=rot_small)
    q_f, s_f = triton_int32_swiglu_b4_quant_int8(acc, xs, ws, m_orig=m, rot_buf=None)
    assert torch.equal(q_s, q_f) and torch.equal(s_s, s_f)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop70_fused_q_int8_q_pool_and_warp_guarded_sm89() -> None:
    """Fix 70-1 & Fix 70-3: Single-pass fused `q_int8 + q_pool` matches `_mean_pool_blocks_hnd` & warp-guarded SM89."""
    from minimax_h3_foundry.distill.sparge_sage_sm89 import is_sparge_sage_sm89_available
    from minimax_h3_foundry.distill.sparge_sage_triton import (
        _mean_pool_blocks_hnd,
        quant_q_per_block_int8_with_pool,
        sparge_sage_attn_h3,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(70)
    b, h, s, d = 1, 8, 555, 128  # non-multiple-of-128 tail
    q = torch.randn((b, h, s, d), dtype=torch.bfloat16, device=dev) * 0.5
    q_i8, q_sc, q_pool = quant_q_per_block_int8_with_pool(q, block_m=128, pad_to_block=True, return_pool=True)
    assert q_pool is not None
    ref_pool = _mean_pool_blocks_hnd(q, 128).to(torch.float16)
    assert float((q_pool.float() - ref_pool.float()).abs().max()) < 5e-3

    if is_sparge_sage_sm89_available(dev):
        k = (q * 0.7 + torch.randn_like(q) * 0.3).to(torch.bfloat16)
        v = torch.randn_like(q) * 0.5 + 0.1
        out_sm89 = sparge_sage_attn_h3(q.clone(), k, v.clone(), ta_len=64, keep_ratio=0.5, use_sm89_cuda=True)
        out_tri = sparge_sage_attn_h3(
            q.clone(), k, v.clone(), ta_len=64, keep_ratio=0.5, use_fp8_pv=True, use_sm89_cuda=False
        )
        rel = float((out_sm89.float() - out_tri.float()).norm() / out_tri.float().norm().clamp(min=1e-6))
        assert rel < 0.015, f"PROP-70 SM89 parity failed: rel={rel:.5f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop71b_splitkv_zone_b1_parity() -> None:
    """Fix 71-4: L2-shared Standard FlashDecoding Split-KV Zone-B1 matches FP32 SDPA at full S_kv=16384."""
    dev = torch.device("cuda:0")
    torch.manual_seed(71)
    q = torch.randn((1, 8, 307, 128), dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn((1, 8, 16384, 128), dtype=torch.bfloat16, device=dev) * 0.5
    v = torch.randn((1, 8, 16384, 128), dtype=torch.float16, device=dev) * 0.5
    out = triton_zone_b1_bf16qk_fp16v_attn(q, k, v)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False).to(torch.bfloat16)
    rel = float((out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6))
    assert out.shape == ref.shape and rel < 0.005, f"PROP-71B Split-KV Zone-B1 rel_err={rel:.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_fix69_7_persistent_d2h_slot_pool_zero_cross_prompt_bleed(tmp_path) -> None:
    """Fix 69-7: Persistent per-VAE `free_slots_q` prevents prompt k+1 overwriting prompt k's async NVENC slots."""
    import time
    import types
    from concurrent.futures import ThreadPoolExecutor
    from minimax_h3_foundry.models.lifecycle_pipeline import (
        StreamingNVENCWriter,
        _decode_video_streaming_uint8,
    )

    dev = torch.device("cuda:0")

    class _DummyVAE:
        tokens_chunk_size = 4
        token_overlap = 0
        frame_pre_padding = 0
        frame_overlap = 0
        temporal_compression_ratio = 4
        config = types.SimpleNamespace(token_drop=0, temporal_compression_ratio=4, clip_length=16)

        def _decode_clip(self, z_slice: torch.Tensor) -> torch.Tensor:
            # Emit solid color encoded by z_slice[0,0,0,0,0]: -1 -> dark, +1 -> bright
            val = float(z_slice[0, 0, 0, 0, 0].item())
            return torch.full((1, 3, 16, 32, 32), val, dtype=torch.float16, device=dev)

        def _blend(self, a: torch.Tensor, b: torch.Tensor, ov: int, dim: int = -3) -> torch.Tensor:
            return b

    vae = _DummyVAE()
    # Two prompts: prompt 0 emits dark (-3.0 -> clamped 0.0 -> Y=16), prompt 1 emits bright (+3.0 -> clamped 1.0 -> Y=235)
    z_dark = torch.full((1, 4, 8, 2, 2), -3.0, dtype=torch.float16, device=dev)
    z_bright = torch.full((1, 4, 8, 2, 2), 3.0, dtype=torch.float16, device=dev)

    captured_p0: list[float] = []
    captured_p1: list[float] = []

    class _SlowMockWriter(StreamingNVENCWriter):
        def __init__(self, out_list: list[float], delay_s: float) -> None:
            self._out_list = out_list
            self._delay_s = delay_s
            self._exc = None
            self._closed = False
            self._frames_written = 0
            self._sentinel_queues = []
            import queue as _q
            import threading as _th
            self._q: _q.Queue = _q.Queue()
            self._thread = _th.Thread(target=self._run, daemon=True)
            self._thread.start()

        def _run(self) -> None:
            while True:
                pkt = self._q.get()
                if pkt is None:
                    break
                arr, rel = pkt
                try:
                    time.sleep(self._delay_s)  # Simulate slow ZFS stall while prompt k+1 runs!
                    self._out_list.append(float(arr[:, :32, :].mean()))
                finally:
                    if rel is not None:
                        rel()

    w0 = _SlowMockWriter(captured_p0, delay_s=0.15)
    w1 = _SlowMockWriter(captured_p1, delay_s=0.01)
    with ThreadPoolExecutor(max_workers=2) as pool:
        _decode_video_streaming_uint8(vae, z_dark, chunk_callback=w0.push_chunk)
        fut0 = pool.submit(w0.close)
        # Immediately start prompt 1 on the SAME `vae` while w0 is STILL sleeping/encoding!
        _decode_video_streaming_uint8(vae, z_bright, chunk_callback=w1.push_chunk)
        fut1 = pool.submit(w1.close)
        fut0.result()
        fut1.result()

    # Prompt 0 MUST remain 100% dark (~16-30) with ZERO bright (~235) bleed from prompt 1!
    assert len(captured_p0) == 2 and all(m < 40.0 for m in captured_p0), f"Cross-prompt bleed in p0: {captured_p0}"
    assert len(captured_p1) == 2 and all(m > 200.0 for m in captured_p1), f"Cross-prompt bleed in p1: {captured_p1}"

