"""Unit & CUDA numerical parity tests for Round-3 Phase 1 (`PROP-20A/B/D`, `PROP-22`, `PROP-23A`)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.models.lifecycle_pipeline import (
    BlockSwapManager,
    _FP8TensorwiseVAELinear,
    compute_shifted_sigmas,
    compute_turbo8_5step_tail_sigmas,
)
from minimax_h3_foundry.quant.convrot import b4_kronecker_block
from minimax_h3_foundry.quant.triton_int8_epilogue import (
    HAS_TRITON,
    triton_dynamic_row_quant_int8,
    triton_fused_b4_quant_int8,
    triton_fused_swiglu_b4_quant_int8,
    triton_residual_gate_add_inplace,
    triton_residual_gate_rmsnorm_adaln_fwd,
    triton_rmsnorm_adaln_fwd,
)


def test_turbo8_5step_tail_exact_knots() -> None:
    sv5, tv5, sa5, ta5 = compute_turbo8_5step_tail_sigmas(12.0, 3.0)
    sv8, _ = compute_shifted_sigmas(8, 12.0)
    sa8, _ = compute_shifted_sigmas(8, 3.0)
    idx = [0, 2, 4, 6, 7, 8]
    assert sv5.shape == (6,)
    assert tv5.shape == (5,)
    assert torch.allclose(sv5, sv8[idx], atol=1e-7)
    assert torch.allclose(sa5, sa8[idx], atol=1e-7)
    assert torch.allclose(tv5, 1.0 - sv5[:-1], atol=1e-7)
    assert torch.allclose(ta5, 1.0 - sa5[:-1], atol=1e-7)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop20a_fused_adaln_noncontiguous_parity() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    s_len, d_dim, k_rows = 257, 5376, 6
    x = torch.randn((1, s_len, d_dim), device=dev, dtype=torch.bfloat16)
    branch1 = torch.randn((1, s_len, d_dim), device=dev, dtype=torch.bfloat16)
    branch2 = torch.randn((1, s_len, d_dim), device=dev, dtype=torch.bfloat16)
    # Simulate exact non-contiguous `AdalnTableModulation.chunk(6)` views (`stride(0) = 6 * 5376 = 32256`)
    raw_tbl = torch.randn((k_rows, 6 * d_dim), device=dev, dtype=torch.bfloat16) * 0.2
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = raw_tbl.chunk(6, dim=-1)
    assert scale_msa.stride(0) == 6 * d_dim
    idx = torch.randint(0, k_rows, (s_len,), device=dev, dtype=torch.long)

    norm1 = nn.RMSNorm(d_dim, eps=1e-5, elementwise_affine=True, device=dev, dtype=torch.bfloat16)
    norm2 = nn.RMSNorm(d_dim, eps=1e-5, elementwise_affine=True, device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        norm1.weight.uniform_(0.5, 1.5)
        norm2.weight.uniform_(0.5, 1.5)

        # Reference PyTorch
        ref_n1 = norm1(x) * (1.0 + scale_msa.index_select(0, idx)) + shift_msa.index_select(0, idx)
        ref_res = x + gate_msa.index_select(0, idx) * branch1
        ref_n2 = norm2(ref_res) * (1.0 + scale_mlp.index_select(0, idx)) + shift_mlp.index_select(0, idx)
        ref_out = ref_res + gate_mlp.index_select(0, idx) * branch2

        # Fused Triton
        tri_n1 = triton_rmsnorm_adaln_fwd(x, norm1.weight, scale_msa, shift_msa, idx, eps=1e-5)
        tri_res, tri_n2 = triton_residual_gate_rmsnorm_adaln_fwd(
            x.clone(), branch1, gate_msa, norm2.weight, scale_mlp, shift_mlp, idx, eps=1e-5
        )
        tri_out = triton_residual_gate_add_inplace(tri_res, branch2, gate_mlp, idx)

    for ref, got in [(ref_n1, tri_n1), (ref_n2, tri_n2), (ref_out, tri_out)]:
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
        rel = (ref.float() - got.float()).norm().item() / (ref.float().norm().item() + 1e-8)
        assert cos >= 0.99995, f"cos too low: {cos}"
        assert rel < 0.01, f"rel_l2 too high: {rel}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop20b_fused_b4_and_swiglu_quant_parity() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    m_rows, k_dim = 37, 1024
    x = torch.randn((m_rows, k_dim), device=dev, dtype=torch.bfloat16)

    # 1. Pure B4 + INT8 quant
    x_rot_ref = b4_kronecker_block(x, block_size=256)
    q_ref, s_ref = triton_dynamic_row_quant_int8(x_rot_ref)
    q_got, s_got = triton_fused_b4_quant_int8(x)
    assert q_got.shape == q_ref.shape and q_got.shape[0] == 40
    deq_ref = q_ref[:m_rows].float() * s_ref[:m_rows, None]
    deq_got = q_got[:m_rows].float() * s_got[:m_rows, None]
    cos1 = torch.nn.functional.cosine_similarity(deq_ref.flatten(), deq_got.flatten(), dim=0).item()
    assert cos1 >= 0.9998, f"fused_b4 cos={cos1}"
    assert int(q_got[m_rows:].abs().max().item()) == 0

    # 2. Fused SwiGLU [val|gate] + B4 + INT8 quant + BF16 audio preservation
    fc1 = torch.randn((m_rows, 2 * k_dim), device=dev, dtype=torch.bfloat16)
    val_r, gate_r = fc1.chunk(2, dim=-1)
    mid_r = (val_r.float() * torch.nn.functional.silu(gate_r.float())).to(torch.bfloat16)
    mid_rot_r = b4_kronecker_block(mid_r, block_size=256)
    q2_ref, s2_ref = triton_dynamic_row_quant_int8(mid_rot_r)

    q2_got, s2_got, aud_rot = triton_fused_swiglu_b4_quant_int8(fc1, audio_span=(5, 13))
    assert aud_rot is not None and aud_rot.shape == (8, k_dim)
    cos_aud = torch.nn.functional.cosine_similarity(
        mid_rot_r[5:13].float().flatten(), aud_rot.float().flatten(), dim=0
    ).item()
    assert cos_aud >= 0.9999, f"audio bf16 rot cos={cos_aud}"
    deq2_ref = q2_ref[:m_rows].float() * s2_ref[:m_rows, None]
    deq2_got = q2_got[:m_rows].float() * s2_got[:m_rows, None]
    cos2 = torch.nn.functional.cosine_similarity(deq2_ref.flatten(), deq2_got.flatten(), dim=0).item()
    assert cos2 >= 0.9998, f"fused_swiglu_b4 cos={cos2}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_prop20d_fp8_tensorwise_vae_linear() -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda:0")
    lin = nn.Linear(2048, 2048, bias=True, device=dev, dtype=torch.float16)
    wf = lin.weight.detach().float()
    sc = (wf.abs().amax() / 448.0).clamp(min=1e-8)
    qw = (wf / sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    fp8_lin = _FP8TensorwiseVAELinear(qw, sc, bias=lin.bias).to(dev)
    assert next(fp8_lin.parameters()).dtype == torch.float16

    x = torch.randn((2, 1285, 2048), device=dev, dtype=torch.float16)
    with torch.no_grad():
        y_ref = lin(x)
        y_got = fp8_lin(x)
    cos = torch.nn.functional.cosine_similarity(y_ref.float().flatten(), y_got.float().flatten(), dim=0).item()
    assert cos >= 0.995, f"fp8 vae linear cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_prop22_ring_buffer_block_swap_bit_exact() -> None:
    torch.manual_seed(123)
    dev = torch.device("cuda:0")

    class _ToyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(256, 256, bias=True)
            self.register_buffer("scale_buf", torch.ones(256))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.relu(self.l1(x)) * self.scale_buf

    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([_ToyBlock() for _ in range(6)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.transformer_blocks:
                x = b(x)
            return x

    net_a = _ToyNet().to(torch.bfloat16)
    net_b = _ToyNet().to(torch.bfloat16)
    net_b.load_state_dict(net_a.state_dict())

    mgr_a = BlockSwapManager(num_resident_blocks=0, execution_device=dev, host_ram_mode="pinned_all")
    mgr_b = BlockSwapManager(num_resident_blocks=0, execution_device=dev, host_ram_mode="ring_buffer")
    mgr_a.attach(net_a)
    mgr_b.attach(net_b)
    assert mgr_b._ring_enabled is True

    x = torch.randn((4, 256), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        ya1 = net_a(x)
        yb1 = net_b(x)
        mgr_b.reset_state()
        yb2 = net_b(x)

    assert float((ya1 - yb1).abs().max().item()) == 0.0
    assert float((ya1 - yb2).abs().max().item()) == 0.0
    mgr_a.detach()
    mgr_b.detach()


def test_prop21_mc_ara_v2_norm_preserving_adapter() -> None:
    from minimax_h3_foundry.models.text_encoder_adapter import MultiLayerGatedAdapter

    torch.manual_seed(0)
    adp = MultiLayerGatedAdapter(in_dim=128, out_dim=256, hidden_dim=128, layer_indices=(0, 1), preserve_input_norm=True)
    nn.init.zeros_(adp.adapter.w_down.weight)
    h0 = torch.randn((1, 8, 128))
    h1 = torch.randn((1, 8, 128))
    y1 = adp([h0, h1])
    y2 = adp([h0 * 3.0, h1 * 3.0])
    # Norm-preserving linear skip path scales linearly with input magnitude (no norm erasure!)
    assert torch.allclose(y2, y1 * 3.0, atol=1e-4)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop20c_sparge_sage_v2_fp8pv_and_cdf_parity() -> None:
    import torch.nn.functional as F
    from minimax_h3_foundry.distill.sparge_sage_triton import sparge_sage_attn_h3

    torch.manual_seed(17)
    dev = torch.device("cuda:0")
    q = torch.randn((1, 8, 512, 128), device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn((1, 8, 512, 128), device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn((1, 8, 512, 128), device=dev, dtype=torch.bfloat16) * 0.5
    ref = F.scaled_dot_product_attention(q, k, v)
    out = sparge_sage_attn_h3(q, k.clone(), v, ta_len=64, keep_ratio=1.0, use_fp8_pv=True, cdf_tau=0.0)
    assert not torch.isnan(out).any()
    cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
    assert cos >= 0.995, f"fp8pv cos={cos}"
    assert float((ref[:, :, :64] - out[:, :, :64]).abs().max().item()) < 1e-2


def test_round3_deploy_profiles_validate_invariants() -> None:
    from pathlib import Path

    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    deploy_dir = Path(__file__).resolve().parents[1] / "configs" / "deploy"
    r3_yamls = sorted(deploy_dir.glob("*r3*.yaml"))
    assert len(r3_yamls) >= 7, f"Expected >= 7 Round-3 deploy profiles, found {len(r3_yamls)}"
    for yp in r3_yamls:
        prof = DeployProfileConfig.from_yaml(yp)
        prof.validate_invariants()
        assert prof.lifecycle.get("host_ram_mode") == "ring_buffer", f"{yp.name} missing ring_buffer"
        assert prof.lifecycle.get("vae_fp16_accumulation") is True, f"{yp.name} missing vae_fp16_accumulation"


