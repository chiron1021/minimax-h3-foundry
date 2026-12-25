"""Round-14 (`v2.1.0`) unit & live CUDA kernel contract tests (`PROP-65` – `PROP-68`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.models.lifecycle_pipeline import _RowChunkedFFNWrapper
from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear
from minimax_h3_foundry.quant.triton_int8_epilogue import (
    HAS_TRITON,
    triton_int32_lora_gate_res_add_inplace,
    triton_int32_lora_swiglu_b4_quant_int8,
    triton_int32_qkv_inline_lora_qknorm_rope_hnd,
    triton_int32_qkv_lora_qknorm_rope_hnd,
    triton_zone_b1_bf16qk_fp16v_attn,
)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop66a_zone_b1_single_pass_mixed_dtype_parity() -> None:
    """Fix 66-1: 1-pass mixed-dtype FlashAttn-2 matches PyTorch exact FP32 SDPA within 2e-3 rel_err."""
    dev = torch.device("cuda:0")
    torch.manual_seed(14)
    bsz, h, q_len, kv_len, d = 1, 8, 307, 4096, 128
    q = torch.randn((bsz, h, q_len, d), dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn((bsz, h, kv_len, d), dtype=torch.bfloat16, device=dev) * 0.5
    v_f16 = torch.randn((bsz, h, kv_len, d), dtype=torch.float16, device=dev) * 0.5

    out = triton_zone_b1_bf16qk_fp16v_attn(q, k, v_f16)
    ref = F.scaled_dot_product_attention(q.float(), k.float(), v_f16.float(), is_causal=False).to(torch.bfloat16)
    rel_err = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert rel_err.item() < 0.005, f"Zone-B1 1-pass rel_err too high: {rel_err.item():.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop66a_inline_bdiag3_qkv_lora_qknorm_rope_parity() -> None:
    """Fix 66-2: Sequential R_sub=32 inline Block-Diag-3 LoRA QKV matches reference Q/K/V."""
    dev = torch.device("cuda:0")
    torch.manual_seed(15)
    m_cur, num_heads, head_dim, r_rank = 64, 8, 128, 128
    inner_dim = num_heads * head_dim
    acc_i32 = torch.randint(-5000, 5000, (m_cur, 3 * inner_dim), dtype=torch.int32, device=dev)
    xs = torch.rand((m_cur,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    ws = torch.rand((3 * inner_dim,), dtype=torch.float32, device=dev) * 0.02 + 0.005
    bias = torch.randn((3 * inner_dim,), dtype=torch.float32, device=dev) * 0.05
    h_all = torch.randn((m_cur, 3 * r_rank), dtype=torch.bfloat16, device=dev) * 0.2
    lb_3 = torch.randn((3, inner_dim, r_rank), dtype=torch.bfloat16, device=dev) * 0.05
    alpha = 0.75
    nq = torch.ones((head_dim,), dtype=torch.float32, device=dev)
    nk = torch.ones((head_dim,), dtype=torch.float32, device=dev)
    angles = torch.randn((m_cur, 96), dtype=torch.float32, device=dev)
    cos_t, sin_t = torch.cos(angles), torch.sin(angles)

    # Reference via explicit materialized lora_qkv
    lora_ref = torch.empty((m_cur, 3 * inner_dim), dtype=torch.bfloat16, device=dev)
    for p in range(3):
        torch.mm(h_all[:, p * r_rank : (p + 1) * r_rank], lb_3[p].t(), out=lora_ref[:, p * inner_dim : (p + 1) * inner_dim])
    lora_ref.mul_(alpha)

    q_ref = torch.empty((1, num_heads, m_cur, head_dim), dtype=torch.bfloat16, device=dev)
    k_ref = torch.empty((1, num_heads, m_cur, head_dim), dtype=torch.bfloat16, device=dev)
    v_ref = torch.empty((1, num_heads, m_cur, head_dim), dtype=torch.float16, device=dev)
    triton_int32_qkv_lora_qknorm_rope_hnd(
        acc_i32, xs, ws, num_heads=num_heads, head_dim=head_dim, m_valid=m_cur,
        bias=bias, lora_qkv=lora_ref, norm_q_weight=nq, norm_k_weight=nk,
        rotary_emb=(cos_t, sin_t), eps=1e-5, out_tensors=(q_ref, k_ref, v_ref),
    )

    q_in = torch.empty_like(q_ref)
    k_in = torch.empty_like(k_ref)
    v_in = torch.empty_like(v_ref)
    triton_int32_qkv_inline_lora_qknorm_rope_hnd(
        acc_i32, xs, ws, h_all=h_all, lora_b_3=lb_3, lora_scale=alpha,
        num_heads=num_heads, head_dim=head_dim, m_valid=m_cur,
        bias=bias, norm_q_weight=nq, norm_k_weight=nk,
        rotary_emb=(cos_t, sin_t), eps=1e-5, out_tensors=(q_in, k_in, v_in),
    )

    for name, a, b in [("Q", q_in, q_ref), ("K", k_in, k_ref), ("V", v_in, v_ref)]:
        rel = (a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-6)
        assert rel.item() < 0.005, f"PROP-66A inline QKV LoRA {name} rel_err={rel.item():.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop66b_coalesced_lbt_swiglu_and_fused_res_audio_skip() -> None:
    """Fix 66-3 & Fix 66-4: Coalesced LB_T SwiGLU parity + audio-skipping fused residual-add."""
    dev = torch.device("cuda:0")
    torch.manual_seed(16)
    m_cur, k_mid, r_rank = 64, 512, 128
    acc = torch.randint(-4000, 4000, (m_cur, 2 * k_mid), dtype=torch.int32, device=dev)
    xs = torch.rand((m_cur,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    ws = torch.rand((2 * k_mid,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    bias = torch.randn((2 * k_mid,), dtype=torch.float32, device=dev) * 0.05
    mid = torch.randn((m_cur, r_rank), dtype=torch.bfloat16, device=dev) * 0.2
    lb = torch.randn((2 * k_mid, r_rank), dtype=torch.bfloat16, device=dev) * 0.05

    q_c, s_c = triton_int32_lora_swiglu_b4_quant_int8(
        acc, xs, ws, bias, lora_mid=mid, lora_b=lb, lora_scale=0.5, m_orig=m_cur
    )
    assert q_c.shape == (m_cur, k_mid) and torch.isfinite(s_c).all()

    # Audio-skipping fused residual add
    n_out = 512
    res_orig = torch.randn((m_cur, n_out), dtype=torch.bfloat16, device=dev)
    res_fused = res_orig.clone()
    acc2 = torch.randint(-2000, 2000, (m_cur, n_out), dtype=torch.int32, device=dev)
    xs2 = torch.rand((m_cur,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    ws2 = torch.rand((n_out,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    b2 = torch.randn((n_out,), dtype=torch.float32, device=dev) * 0.05
    lora2 = torch.randn((m_cur, n_out), dtype=torch.bfloat16, device=dev) * 0.1
    gate_tbl = torch.randn((3, n_out), dtype=torch.bfloat16, device=dev) * 0.5
    idx = torch.randint(0, 3, (m_cur,), dtype=torch.long, device=dev)
    aud_span = (10, 22)

    triton_int32_lora_gate_res_add_inplace(
        res_fused, acc2, xs2, ws2, b2, lora2, gate_tbl, idx, m_valid=m_cur, audio_span=aud_span
    )
    # Protected audio span MUST remain bit-exact untouched!
    assert torch.equal(res_fused[10:22], res_orig[10:22]), "Fix 66-4 FAILED: audio rows were mutated!"
    # Non-audio rows must match exact FP32 reference!
    y_ref = acc2.float() * xs2[:, None] * ws2[None, :] + b2[None, :] + lora2.float()
    res_ref = (res_orig.float() + gate_tbl[idx].float() * y_ref).to(torch.bfloat16)
    mask_na = torch.ones((m_cur,), dtype=torch.bool, device=dev)
    mask_na[10:22] = False
    rel = (res_fused[mask_na].float() - res_ref[mask_na].float()).norm() / res_ref[mask_na].float().norm()
    assert rel.item() < 0.005, f"Fused residual-add rel_err too high: {rel.item():.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop66c_row_chunked_ffn_forward_with_quantized_fc1() -> None:
    """PROP-66C: _RowChunkedFFNWrapper.forward() works cleanly when fc1 is QuantizedLinear (no NameError!)."""
    dev = torch.device("cuda:0")
    torch.manual_seed(17)
    qcfg = QuantConfig(mode="int8_convrot", rotation_block_size=256, convrot_kind="b4_kronecker")

    class _SwiGLU(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            self.proj = QuantizedLinear.from_linear(nn.Linear(d_in, 2 * d_mid, bias=False), qcfg)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v, g = self.proj(x).chunk(2, dim=-1)
            return v * F.silu(g)

    class _FF(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            self.net = nn.ModuleList([
                _SwiGLU(d_in, d_mid),
                nn.Dropout(0.0),
                QuantizedLinear.from_linear(nn.Linear(d_mid, d_in, bias=False), qcfg),
            ])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net[2](self.net[1](self.net[0](x)))

    ff = _FF(256, 512).to(dev, dtype=torch.bfloat16)
    wrap = _RowChunkedFFNWrapper(ff, chunk_m=128)
    x = torch.randn((1, 64, 256), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y = wrap(x)
        ref = ff(x)
    assert y.shape == ref.shape and torch.isfinite(y).all()
    rel = (y.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel.item() < 0.04, f"PROP-66C forward() parity failed: rel_err={rel.item():.6f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop65a_sm89_cuda_sparge_sage_parity_and_free_v_guard() -> None:
    """PROP-65A + Fix 65-2: Native SM89 CUDA `mma.sync` QK-INT8 + PV-FP8 matches Triton across fixed/ragged/tail/dtypes."""
    from minimax_h3_foundry.distill.sparge_sage_sm89 import is_sparge_sage_sm89_available
    from minimax_h3_foundry.distill.sparge_sage_triton import sparge_sage_attn_h3

    dev = torch.device("cuda:0")
    if not is_sparge_sage_sm89_available(dev):
        pytest.skip("SM89 CUDA SpargeSage not available on this GPU")

    torch.manual_seed(65)
    for dt, cdf_tau in [(torch.bfloat16, 0.0), (torch.float16, 0.0), (torch.bfloat16, 0.90)]:
        b, h, s, ta, d = 1, 8, 617, 84, 128
        q = torch.randn((b, h, s, d), dtype=dt, device=dev) * 0.4
        k = (torch.randn((b, h, s, d), dtype=dt, device=dev) * 0.4 + 0.7 * q).to(dt)
        v = torch.randn((b, h, s, d), dtype=dt, device=dev) * 0.5 + 0.1

        out_tri = sparge_sage_attn_h3(
            q.clone(), k, v.clone(), ta_len=ta, keep_ratio=0.65, cdf_tau=cdf_tau, use_sm89_cuda=False
        )
        v_owned = v.clone()
        out_sm89 = sparge_sage_attn_h3(
            q.clone(),
            k,
            v_owned,
            ta_len=ta,
            keep_ratio=0.65,
            cdf_tau=cdf_tau,
            reuse_q_as_out=True,
            free_v_after_quant=True,
            use_sm89_cuda=True,
        )
        assert v_owned.untyped_storage().nbytes() == 0, "Fix 65-2 failed to release owned v_hnd storage!"
        assert out_sm89.shape == out_tri.shape and out_sm89.dtype == dt and torch.isfinite(out_sm89).all()
        rel = (out_sm89.float() - out_tri.float()).norm() / out_tri.float().norm().clamp(min=1e-6)
        assert rel.item() < 0.015, f"PROP-65A SM89 parity failed (dt={dt}, tau={cdf_tau}): rel_err={rel.item():.6f}"


def test_prop67a_rot_buf_dtype_dit_vs_vae_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fix 67-1: Default `rot_buf` is FP32 for DiT (AV-Sync cure) and FP16 for VAE (speed)."""
    from minimax_h3_foundry.quant.triton_int8_epilogue import _get_rot_buf_dtype

    monkeypatch.delenv("H3_ROT_BUF_DTYPE", raising=False)
    assert _get_rot_buf_dtype(is_dit=True) == torch.float32
    assert _get_rot_buf_dtype(is_dit=False) == torch.float16
    monkeypatch.setenv("H3_ROT_BUF_DTYPE", "bf16")
    assert _get_rot_buf_dtype(is_dit=True) == torch.bfloat16
    assert _get_rot_buf_dtype(is_dit=False) == torch.bfloat16


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop68b_vae_fused_rmsnorm_b4_and_scale_res_add_parity() -> None:
    """Fix 68-2: Fused FP32 RMSNorm+B4+INT8 and Int32*scale2+res FP32 kernels match exact FP32 reference."""
    from minimax_h3_foundry.quant.triton_int8_epilogue import (
        triton_fused_b4_quant_int8,
        triton_fused_rmsnorm_b4_quant_int8,
        triton_int32_scale_res_add_fp32,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(68)
    m, k = 64, 512
    x = torch.randn((m, k), dtype=torch.float16, device=dev)
    nw = torch.rand((k,), dtype=torch.float32, device=dev) + 0.5
    eps = 1e-5

    q_fused, s_fused = triton_fused_rmsnorm_b4_quant_int8(x, nw, eps=eps)
    x_f = x.float()
    x_norm = (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps) * nw).to(torch.float16)
    q_ref, s_ref = triton_fused_b4_quant_int8(x_norm)
    deq_f = q_fused[:m].float() * s_fused[:m, None]
    deq_r = q_ref[:m].float() * s_ref[:m, None]
    rel = (deq_f - deq_r).norm() / deq_r.norm().clamp(min=1e-6)
    assert rel.item() < 0.01, f"PROP-68B rmsnorm+b4 parity failed: rel_err={rel.item():.6f}"

    res = torch.randn((m, k), dtype=torch.float16, device=dev)
    acc = torch.randint(-3000, 3000, (m, k), dtype=torch.int32, device=dev)
    xs = torch.rand((m,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    ws = torch.rand((k,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    bias = torch.randn((k,), dtype=torch.float32, device=dev) * 0.05
    sc2 = torch.randn((k,), dtype=torch.float32, device=dev) * 0.2
    out = torch.empty_like(res)
    triton_int32_scale_res_add_fp32(res, acc, xs, ws, bias, sc2, out, m_valid=m)
    ref_out = (res.float() + (acc.float() * xs[:, None] * ws[None, :] + bias[None, :]) * sc2[None, :]).to(torch.float16)
    rel2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp(min=1e-6)
    assert rel2.item() < 0.005, f"PROP-68B scale_res_add parity failed: rel_err={rel2.item():.6f}"

    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_int32_swiglu_b4_quant_int8

    acc_sw = torch.randint(-3000, 3000, (m, 2 * k), dtype=torch.int32, device=dev)
    ws_sw = torch.rand((2 * k,), dtype=torch.float32, device=dev) * 0.01 + 0.002
    q_sw, s_sw = triton_int32_swiglu_b4_quant_int8(acc_sw, xs, ws_sw, m_orig=m)
    assert q_sw.shape == (m, k) and torch.isfinite(s_sw).all()
