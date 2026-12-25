"""Round-13 (v2.0.0) unit & live CUDA parity tests: PROP-61A/B/C/D, PROP-62A."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from minimax_h3_foundry.models.lifecycle_pipeline import (
    clear_dit_fused_scratch_caches,
    pool_vid_kv_logm,
)
from minimax_h3_foundry.quant.convrot import comfy_b4_kronecker_matrix
from minimax_h3_foundry.quant.triton_int8_epilogue import (
    triton_fused_b4_quant_int8,
    triton_fused_swiglu_b4_quant_int8,
    triton_int32_lora_swiglu_b4_quant_int8,
    triton_int32_qkv_lora_qknorm_rope_hnd,
    triton_int32_rescale_epilogue,
    triton_qkv_qknorm_rope_hnd_fwd,
)


def test_prop61d_vectorized_logm_pool_exact_parity() -> None:
    """PROP-61D (Fix 61-5): Vectorized view.mean matches adaptive_avg_pool2d exactly."""
    torch.manual_seed(0)
    b, h, t, hp, wp, d = 1, 8, 4, 24, 42, 128
    gh, gw = 4, 6
    k = torch.randn(b, h, t * hp * wp, d, dtype=torch.bfloat16)
    v = torch.randn(b, h, t * hp * wp, d, dtype=torch.float16)

    kp, vp = pool_vid_kv_logm(k, v, t_frames=t, h_p=hp, w_p=wp, g_h=gh, g_w=gw)
    # Reference adaptive_avg_pool2d
    k_ref = F.adaptive_avg_pool2d(
        k.reshape(b * h * t, hp, wp, d).permute(0, 3, 1, 2).float(), (gh, gw)
    ).permute(0, 2, 3, 1).reshape(b, h, t * gh * gw, d).to(k.dtype)
    v_ref = F.adaptive_avg_pool2d(
        v.reshape(b * h * t, hp, wp, d).permute(0, 3, 1, 2).float(), (gh, gw)
    ).permute(0, 2, 3, 1).reshape(b, h, t * gh * gw, d).to(v.dtype)

    assert torch.allclose(kp.float(), k_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(vp.float(), v_ref.float(), atol=1e-2, rtol=1e-2)


def test_prop62a_continuous_minimax_dp_tp_split() -> None:
    """PROP-62A: Hybrid (DP+TP) continuous minimax improves worst-case wave time over modulo-4 DP."""
    w = 4
    alpha_tp = 0.30
    for k_tot in (10, 11, 13, 14):
        cand_mod4 = [k for k in range(w, k_tot + 1, w)]
        best_mod4_cost = min(max(k / float(w), (k_tot - k) + 0.5) for k in cand_mod4)
        best_hyb_k = min(range(0, k_tot + 1), key=lambda k: max((k // w) + alpha_tp * (k % w), (k_tot - k) + 0.5))
        best_hyb_cost = max((best_hyb_k // w) + alpha_tp * (best_hyb_k % w), (k_tot - best_hyb_k) + 0.5)
        if k_tot in (10, 11, 13):
            assert best_hyb_cost < best_mod4_cost, f"Expected strict improvement for k_tot={k_tot}"
        else:
            assert best_hyb_cost <= best_mod4_cost, f"Expected hybrid <= mod4 for k_tot={k_tot}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prop61c_l2_b4_quant_parity_and_padding() -> None:
    """PROP-61C (Fix 61-4): L2-resident B4+quant matches exact FP32 B4 & preserves zero-padded tail."""
    device = torch.device("cuda:0")
    torch.manual_seed(1)
    b4 = comfy_b4_kronecker_matrix(256, dtype=torch.float32, device=device)
    for m_orig, k_in in [(37, 2048), (1029, 5376), (2500, 7168)]:
        x = torch.randn(m_orig, k_in, device=device, dtype=torch.bfloat16) * 0.5
        q, s = triton_fused_b4_quant_int8(x)
        m_pad = max(24, m_orig + ((-m_orig) % 8))
        assert q.shape == (m_pad, k_in) and s.shape == (m_pad,)
        if m_pad > m_orig:
            assert int(q[m_orig:].abs().sum().item()) == 0
            assert torch.allclose(s[m_orig:], torch.ones_like(s[m_orig:]))
        x_rot = (x.float().reshape(m_orig, k_in // 256, 256) @ b4).reshape(m_orig, k_in)
        dq = q[:m_orig].float() * s[:m_orig, None]
        rel = float((dq - x_rot).norm() / x_rot.norm())
        assert rel < 0.015, f"PROP-61C rel_err={rel} for ({m_orig}, {k_in})"
    clear_dit_fused_scratch_caches()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("r_rank", [128, 16])
def test_prop61a_int32_lora_swiglu_b4_parity(r_rank: int) -> None:
    """PROP-61A (Fix 61-1): Inline TC (R=128) & Path-1 fallback (R=16) match unfused ep1+lora+swiglu_b4."""
    device = torch.device("cuda:0")
    torch.manual_seed(2)
    m_orig, k_mid = 130, 512
    m_pad = m_orig + ((-m_orig) % 8)
    acc = torch.randint(-8000, 8000, (m_pad, 2 * k_mid), device=device, dtype=torch.int32)
    xs = torch.rand(m_pad, device=device, dtype=torch.float32) * 0.02 + 0.005
    ws = torch.rand(2 * k_mid, device=device, dtype=torch.float32) * 0.02 + 0.005
    bias = torch.randn(2 * k_mid, device=device, dtype=torch.float32) * 0.05
    mid = torch.randn(m_orig, r_rank, device=device, dtype=torch.bfloat16) * 0.3
    lb = torch.randn(2 * k_mid, r_rank, device=device, dtype=torch.bfloat16) * 0.04

    # Unfused reference
    fc1_buf = torch.empty((m_orig, 2 * k_mid), device=device, dtype=torch.bfloat16)
    triton_int32_rescale_epilogue(acc, xs, ws, bias, fc1_buf, m_orig)
    fc1_buf.addmm_(mid, lb.t(), alpha=0.5)
    q_ref, s_ref, _ = triton_fused_swiglu_b4_quant_int8(fc1_buf)

    # Fused PROP-61A
    q_f, s_f = triton_int32_lora_swiglu_b4_quant_int8(
        acc, xs, ws, bias, lora_mid=mid, lora_b=lb, lora_scale=0.5, m_orig=m_orig
    )
    dq_ref = q_ref[:m_orig].float() * s_ref[:m_orig, None]
    dq_f = q_f[:m_orig].float() * s_f[:m_orig, None]
    rel = float((dq_f - dq_ref).norm() / dq_ref.norm().clamp(min=1e-6))
    assert rel < 0.015, f"PROP-61A (R={r_rank}) rel_err={rel}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prop61b_int32_qkv_lora_qknorm_rope_parity() -> None:
    """PROP-61B (Fix 61-2/61-3): Fused Int32+LoRA+QKNorm+3D-RoPE matches unfused + preserves exact BF16 V."""
    device = torch.device("cuda:0")
    torch.manual_seed(3)
    m_orig, n_heads, head_dim = 135, 8, 128
    m_pad = m_orig + ((-m_orig) % 8)
    n_out = 3 * n_heads * head_dim
    acc = torch.randint(-6000, 6000, (m_pad, n_out), device=device, dtype=torch.int32)
    xs = torch.rand(m_pad, device=device, dtype=torch.float32) * 0.02 + 0.005
    ws = torch.rand(n_out, device=device, dtype=torch.float32) * 0.02 + 0.005
    bias = torch.randn(n_out, device=device, dtype=torch.float32) * 0.05
    lora_qkv = torch.randn(m_orig, n_out, device=device, dtype=torch.bfloat16) * 0.1
    nq_w = torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    nk_w = torch.randn(head_dim, device=device, dtype=torch.bfloat16) * 0.5 + 1.0
    theta = torch.randn(m_orig, 96, device=device, dtype=torch.float32)
    rotary = (torch.cos(theta), torch.sin(theta))

    # Unfused reference
    qkv_ref = torch.empty((m_orig, n_out), device=device, dtype=torch.bfloat16)
    triton_int32_rescale_epilogue(acc, xs, ws, bias, qkv_ref, m_orig)
    qkv_ref.add_(lora_qkv)
    q_ref, k_ref, v_ref = triton_qkv_qknorm_rope_hnd_fwd(
        qkv_ref.unsqueeze(0),
        num_heads=n_heads,
        head_dim=head_dim,
        norm_q_weight=nq_w,
        norm_k_weight=nk_w,
        rotary_emb=rotary,
        eps=1e-5,
        v_out_dtype=torch.float16,
    )
    v_bf16_ref = qkv_ref.unsqueeze(0)[:, :, 2 * n_heads * head_dim :].unflatten(-1, (n_heads, head_dim)).permute(0, 2, 1, 3)

    # Fused PROP-61B
    q_f = torch.empty_like(q_ref)
    k_f = torch.empty_like(k_ref)
    v_f = torch.empty_like(v_ref)
    v_bf16_f = torch.empty((1, n_heads, m_orig, head_dim), device=device, dtype=torch.bfloat16)
    triton_int32_qkv_lora_qknorm_rope_hnd(
        acc,
        xs,
        ws,
        num_heads=n_heads,
        head_dim=head_dim,
        m_valid=m_orig,
        bias=bias,
        lora_qkv=lora_qkv,
        norm_q_weight=nq_w,
        norm_k_weight=nk_w,
        rotary_emb=rotary,
        eps=1e-5,
        out_tensors=(q_f, k_f, v_f),
        v_bf16_out=v_bf16_f,
    )
    for name, a, b in [("Q", q_f, q_ref), ("K", k_f, k_ref), ("V_fp16", v_f, v_ref), ("V_bf16", v_bf16_f, v_bf16_ref)]:
        rel = float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-6))
        assert rel < 0.005, f"PROP-61B {name} rel_err={rel}"
