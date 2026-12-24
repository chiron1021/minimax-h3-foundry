"""Contract & regression tests for ConvRot/FWHT-32 orthogonality, INT4 packing, LSQ-STE, wd=0.0, FP32 temb, and audio-token protection."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.models.checkpoint_io import parse_comfy_quant_metadata
from minimax_h3_foundry.quant.convrot import (
    apply_convrot,
    b4_kronecker_block,
    comfy_b4_kronecker_matrix,
    compute_modality_aware_smooth_scales,
    convrot_transform_weights,
    fwht_block,
    hadamard_matrix,
)
from minimax_h3_foundry.quant.ptq_engine import (
    PTQEngine,
    QuantConfig,
    QuantizedLinear,
    _quantize_activations_modality_aware,
    pack_int4_uint8,
    unpack_int4_uint8,
    unpack_w6a8_split_int8,
    unswizzle_nvfp4_weight_scale,
)
from minimax_h3_foundry.quant.qat_ste import (
    DFQALoRAConfig,
    DFQALoRATrainer,
    FraQATSchedule,
    Q4_1FWHT32QALoRALinear,
    build_decoupled_adamw_param_groups,
    freeze_base_weights_preserve_fp32_temb,
    lsq_grad_scale,
    run_stage1_gated_block_ap,
)


def test_fwht32_and_convrot_orthogonality_and_algebraic_invariance() -> None:
    h32 = hadamard_matrix(32, normalized=True, dtype=torch.float32)
    assert h32.shape == (32, 32)
    assert torch.allclose(h32.T @ h32, torch.eye(32), atol=1e-5)
    assert torch.allclose(h32 @ h32.T, torch.eye(32), atol=1e-5)

    torch.manual_seed(7)
    x = torch.randn(3, 16, 64, dtype=torch.float32)
    y = fwht_block(x, block_size=32)
    # Match explicit matrix multiplication by block-diagonal H_32
    y_ref = torch.einsum("...kj,ij->...ki", x.view(3, 16, 2, 32), h32).reshape_as(x)
    assert torch.allclose(y, y_ref, atol=1e-5)
    # Involution: H^2 = I
    x_roundtrip = fwht_block(y, block_size=32)
    assert torch.allclose(x_roundtrip, x, atol=1e-5)

    # ConvRot SmoothQuant + FWHT-32 exact linear invariance:
    # fwht(x / s) @ fwht(W * s)^T == x @ W^T
    w = torch.randn(48, 64, dtype=torch.float32)
    act_stats = {
        0: torch.full((64,), 10.0),
        1: torch.full((64,), 2.0),
        2: torch.linspace(1.0, 20.0, 64),
    }
    scales = compute_modality_aware_smooth_scales(act_stats, w)
    assert scales.shape == (64,)
    assert (scales > 0).all()

    w_rot, scales_out = convrot_transform_weights(w, block_size=32, smooth_scales=scales)
    lhs = fwht_block(x / scales_out, block_size=32) @ w_rot.T
    rhs = x @ w.T
    assert torch.allclose(lhs, rhs, atol=1e-4)


@pytest.mark.parametrize("last_dim", [32, 64, 65])
def test_int4_uint8_packing_bit_exact_roundtrip(last_dim: int) -> None:
    torch.manual_seed(11)
    q_int4 = torch.randint(0, 16, (7, last_dim), dtype=torch.uint8)
    packed = pack_int4_uint8(q_int4)
    assert packed.dtype == torch.uint8
    assert packed.shape == (7, (last_dim + 1) // 2)
    unpacked = unpack_int4_uint8(packed, last_dim)
    assert unpacked.dtype == torch.uint8
    assert torch.equal(unpacked, q_int4)


@pytest.mark.parametrize(
    "mode",
    ["int8_convrot", "fp8_scaled", "w6a8", "w4a8_convrot", "w4a8_fwht32_svd", "nf4"],
)
def test_ptq_quantized_linear_modes_and_svd_residual(mode: str) -> None:
    torch.manual_seed(3)
    lin = nn.Linear(64, 48, bias=True)
    cfg = QuantConfig(mode=mode, group_size=32, svd_rank=8)
    qlin = QuantizedLinear.from_linear(lin, cfg, name="transformer_blocks.0.ff.net.2")
    x = torch.randn(2, 10, 64, dtype=torch.float32)
    tags = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 2, 2])
    y = qlin(x, token_tags=tags)
    assert y.shape == (2, 10, 48)
    assert torch.isfinite(y).all()

    if mode == "w4a8_fwht32_svd":
        base_cfg = QuantConfig(mode="w4a8_convrot", group_size=32)
        q_base = QuantizedLinear.from_linear(lin, base_cfg)
        w_rot, _ = convrot_transform_weights(lin.weight.detach(), block_size=32)
        err_base = (w_rot - q_base.dequantize_weight()).pow(2).mean().item()
        err_svd = (w_rot - qlin.dequantize_weight()).pow(2).mean().item()
        assert err_svd < err_base


def test_lsq_grad_scale_forward_identity_and_backward_scaling() -> None:
    n_g, q_p = 32, 15
    x = torch.tensor([1.0, -2.5, 4.0], dtype=torch.float32, requires_grad=True)
    y = lsq_grad_scale(x, n_g, q_p)
    assert torch.equal(y, x)
    (y * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    expected_grad = torch.tensor([1.0, 2.0, 3.0]) / math.sqrt(n_g * q_p)
    assert torch.allclose(x.grad, expected_grad, atol=1e-6)


def test_qalora_lossless_merge_into_w_min() -> None:
    torch.manual_seed(5)
    lin = nn.Linear(64, 32, bias=True)
    qmod = Q4_1FWHT32QALoRALinear.from_linear(lin, group_size=32, lora_rank=4)
    # Give qa_lora_b non-zero weights so merge is non-trivial
    with torch.no_grad():
        qmod.qa_lora_b.normal_(0.0, 0.1)

    x = torch.randn(2, 6, 64, dtype=torch.float32)
    with torch.no_grad():
        y_before = qmod(x)
        qmod.merge_qalora_into_w_min()
        y_after = qmod(x)
    assert qmod._merged is True
    assert torch.allclose(y_before, y_after, atol=2e-2, rtol=1e-2)


class _ToyQATModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.time_embedder = nn.Linear(16, 16).to(torch.bfloat16)
        self.proj_out = nn.Linear(32, 16)
        self.audio_proj_out = nn.Linear(32, 16).to(torch.bfloat16)
        self.block_lin = Q4_1FWHT32QALoRALinear.from_linear(nn.Linear(64, 32), group_size=32, lora_rank=4)
        self.other_frozen = nn.Linear(16, 16)


def test_weight_decay_zero_and_fp32_temb_and_frozen_base_invariants() -> None:
    with pytest.raises(ValueError, match="weight_decay == 0.0"):
        DFQALoRAConfig(weight_decay=1e-3)

    model = _ToyQATModel()
    stats = freeze_base_weights_preserve_fp32_temb(model)
    assert stats["frozen_params"] > 0 and stats["trainable_params"] > 0
    assert model.time_embedder.weight.dtype == torch.float32
    assert model.time_embedder.weight.requires_grad is False
    assert model.other_frozen.weight.requires_grad is False
    assert model.block_lin.q4_scale.requires_grad is True
    assert model.block_lin.q4_w_min.requires_grad is True
    assert model.block_lin.qa_lora_a.requires_grad is True

    groups = build_decoupled_adamw_param_groups(model, DFQALoRAConfig(weight_decay=0.0))
    group_names = {g["name"] for g in groups}
    assert {"q4_scale", "q4_w_min", "qa_lora", "audio_heads_fp32"}.issubset(group_names)
    assert all(g["weight_decay"] == 0.0 for g in groups)
    assert model.audio_proj_out.weight.dtype == torch.float32

    # Gated Block-AP smoke & FraQAT schedule check
    sched = FraQATSchedule()
    assert sched.bitwidth_at(0.0) == pytest.approx(8.0)
    assert sched.bitwidth_at(1.0) == pytest.approx(4.0)

    trainer = DFQALoRATrainer(model, DFQALoRAConfig(weight_decay=0.0))
    with pytest.raises(ValueError, match="caps training clips at 39f"):
        trainer.train_e2e_step(lambda m, b: (b["x"], b["x"]), {"x": torch.zeros(1, 2, 4), "num_frames": 64})

    ap_res = run_stage1_gated_block_ap(
        model.block_lin,
        lambda m, x: m(x, freeze_qweight=False),
        [torch.randn(1, 4, 64)],
        DFQALoRAConfig(block_ap_steps=3),
    )
    assert "accepted" in ap_res and "mse_before" in ap_res and "mse_after" in ap_res


def test_audio_token_and_output_head_quantization_protection() -> None:
    # Construct sequence with huge video outliers (tag=0) and tiny audio signal (tag=2)
    x = torch.zeros(1, 6, 32, dtype=torch.float32)
    x[:, :4, :] = 1e4  # video rows
    x[:, 4:, :] = torch.tensor([[0.0123, -0.0456] * 16], dtype=torch.float32)  # audio rows
    tags = torch.tensor([0, 0, 0, 0, 2, 2])

    q_act = _quantize_activations_modality_aware(x, tags, protect_audio_tokens=True, bits=8)
    # Audio rows (tag == 2) MUST be preserved bit-for-bit without quantization loss!
    assert torch.equal(q_act[:, 4:, :], x[:, 4:, :])

    # Protected head patterns in PTQEngine must stay nn.Linear (unquantized)
    class _ToyMiniMaxHeads(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj_in = nn.Linear(32, 64)
            self.audio_proj_in = nn.Linear(32, 64)
            self.time_embedder = nn.Linear(32, 64)
            self.proj_out = nn.Linear(64, 32)
            self.audio_proj_out = nn.Linear(64, 32)
            self.blk = nn.Linear(64, 64)

    toy = _ToyMiniMaxHeads()
    eng = PTQEngine(QuantConfig(mode="w4a8_convrot", group_size=32))
    quantized_toy, report = eng.quantize_model(toy)
    assert isinstance(quantized_toy.proj_in, nn.Linear)
    assert isinstance(quantized_toy.audio_proj_in, nn.Linear)
    assert isinstance(quantized_toy.time_embedder, nn.Linear)
    assert isinstance(quantized_toy.proj_out, nn.Linear)
    assert isinstance(quantized_toy.audio_proj_out, nn.Linear)
    assert isinstance(quantized_toy.blk, QuantizedLinear)
    assert report["protected_layers"] == 5
    assert report["quantized_layers"] == 1


def test_comfy_quant_convrot_groupsize_256_and_packed_footprints() -> None:
    # 1. parse_comfy_quant_metadata convrot_groupsize=256 + 2D (out, 1) weight_scale squeezing
    cq_bytes = torch.tensor(
        list(b'{"format": "int8", "convrot": true, "convrot_groupsize": 256}'),
        dtype=torch.uint8,
    )
    w_int8 = torch.randint(-120, 120, (32, 256), dtype=torch.int8)
    ws_2d = torch.full((32, 1), 0.02, dtype=torch.float16)
    sd = {
        "blk.weight": w_int8,
        "blk.weight_scale": ws_2d,
        "blk.comfy_quant": cq_bytes,
    }
    meta_map = parse_comfy_quant_metadata(state_dict=sd)
    meta = meta_map["blk.weight"]
    assert meta.convrot is True
    assert meta.convrot_groupsize == 256

    qlin = QuantizedLinear.from_comfy_quant(w_int8, meta, name="blk")
    assert qlin.cfg.rotation_block_size == 256
    assert qlin._use_rotation is True
    assert qlin.w_scale.ndim == 1 and qlin.w_scale.shape == (32,)
    y_cq = qlin(torch.randn(1, 3, 256))
    assert y_cq.shape == (1, 3, 32) and torch.isfinite(y_cq).all()

    # 2. Q4_1FWHT32QALoRALinear packed uint8 footprint < 0.40x BF16 & w6a8 < int8_convrot
    lin_big = nn.Linear(512, 512, bias=False)
    bf16_bytes = lin_big.weight.numel() * 2

    q4 = Q4_1FWHT32QALoRALinear.from_linear(lin_big, group_size=32, lora_rank=4)
    assert q4.qweight.dtype == torch.uint8
    assert q4.qweight.shape == (512, 256)
    q4_bytes = PTQEngine.estimate_vram_bytes(q4)
    assert q4_bytes < 0.40 * bf16_bytes

    q_w6 = QuantizedLinear.from_linear(lin_big, QuantConfig(mode="w6a8", group_size=128))
    q_w8 = QuantizedLinear.from_linear(lin_big, QuantConfig(mode="int8_convrot"))
    assert q_w6.qweight.shape == (512, 384)  # 6.0 bpw (3/4 bytes per element)
    assert PTQEngine.estimate_vram_bytes(q_w6) < PTQEngine.estimate_vram_bytes(q_w8)


def test_w6a8_split_int8_unpack_and_awq_pre_quant_scale() -> None:
    # Pack signed [-32, 31] into split_4_2_off format [low4_packed | hi2_packed] -> [out, in*3/4]
    torch.manual_seed(23)
    out_f, in_f, gs = 8, 64, 32
    q_signed = torch.randint(-32, 32, (out_f, in_f), dtype=torch.int16)
    u6 = (q_signed + 32).to(torch.uint8)
    low4 = u6 & 0x0F
    hi2 = (u6 >> 4) & 0x03
    p4 = low4[..., 0::2] | (low4[..., 1::2] << 4)
    p2 = (
        hi2[..., 0::4]
        | (hi2[..., 1::4] << 2)
        | (hi2[..., 2::4] << 4)
        | (hi2[..., 3::4] << 6)
    )
    packed_i8 = torch.cat([p4, p2], dim=-1).view(torch.int8)
    assert packed_i8.shape == (out_f, (in_f * 3) // 4)
    assert torch.equal(unpack_w6a8_split_int8(packed_i8, in_f), q_signed)

    ws_ch = torch.linspace(0.01, 0.08, out_f, dtype=torch.float32)
    ws_rel = torch.tensor([[0.5, 1.5]] * out_f, dtype=torch.float32)
    cq_w6 = torch.tensor(list(b'{"format": "w6a8_int8", "group_size": 32, "convrot": false}'), dtype=torch.uint8)
    sd = {
        "proj.weight": packed_i8,
        "proj.weight_s_channel": ws_ch,
        "proj.weight_s_rel": ws_rel,
        "proj.comfy_quant": cq_w6,
    }
    meta = parse_comfy_quant_metadata(state_dict=sd)["proj.weight"]
    qlin = QuantizedLinear.from_comfy_quant(packed_i8, meta, name="proj")
    assert qlin.in_features == (packed_i8.shape[1] * 4) // 3
    expected_scale = (ws_ch[:, None] * ws_rel).repeat_interleave(gs, dim=1)
    assert torch.allclose(qlin.dequantize_weight(torch.float32), q_signed.float() * expected_scale, atol=1e-5)

    # AWQ pre_quant_scale multiplies activations before quantized matmul
    w_u8 = torch.full((4, 32), 0x22, dtype=torch.uint8)  # E2M1 nibble 2 -> 1.0
    pqs = torch.full((64,), 2.0, dtype=torch.float32)
    cq_awq = torch.tensor(list(b'{"format": "nvfp4_awq", "group_size": 16}'), dtype=torch.uint8)
    sd_awq = {
        "awq.weight": w_u8,
        "awq.weight_scale": torch.ones((4, 4), dtype=torch.float32),
        "awq.weight_scale_2": torch.tensor(1.0),
        "awq.pre_quant_scale": pqs,
        "awq.comfy_quant": cq_awq,
    }
    meta_awq = parse_comfy_quant_metadata(state_dict=sd_awq)["awq.weight"]
    q_awq = QuantizedLinear.from_comfy_quant(w_u8, meta_awq, name="awq")
    x = torch.ones((1, 2, 64), dtype=torch.float32)
    # Each element=1.0, pqs=2.0 -> dot over 64 dims = 128.0
    assert torch.allclose(q_awq(x), torch.full((1, 2, 4), 128.0), atol=1e-4)


def test_b4_kronecker_convrot_orthogonality_and_fwht_distinction() -> None:
    k256 = comfy_b4_kronecker_matrix(256, dtype=torch.float32)
    assert k256.shape == (256, 256)
    assert torch.allclose(k256.T @ k256, torch.eye(256), atol=1e-5)
    assert torch.allclose(k256 @ k256.T, torch.eye(256), atol=1e-5)

    torch.manual_seed(17)
    x = torch.randn(2, 5, 256, dtype=torch.float32)
    y_blk = b4_kronecker_block(x, block_size=256)
    y_disp = apply_convrot(x, block_size=256, kind="b4_kronecker")
    assert torch.allclose(y_blk, y_disp, atol=1e-6)
    assert torch.allclose(y_blk, x @ k256, atol=1e-5)

    # Self-inverse B4^otimes4 involution and strict distinction from Sylvester FWHT
    assert torch.allclose(b4_kronecker_block(y_blk, block_size=256), x, atol=1e-5)
    y_fwht = fwht_block(x, block_size=256)
    assert not torch.allclose(y_blk, y_fwht, atol=1e-2)

    # Algebraic invariance under convrot_transform_weights(..., kind="b4_kronecker")
    w = torch.randn(64, 256, dtype=torch.float32)
    scales = torch.linspace(0.5, 2.0, 256, dtype=torch.float32)
    w_rot, scales_out = convrot_transform_weights(
        w, block_size=256, smooth_scales=scales, kind="b4_kronecker"
    )
    lhs = apply_convrot(x / scales_out, block_size=256, kind="b4_kronecker") @ w_rot.T
    rhs = x @ w.T
    assert torch.allclose(lhs, rhs, atol=1e-4)


def test_nvfp4_high_low_nibble_unpack_and_scale_unswizzle() -> None:
    # 1. Verify (M//128, K16//4, 32, 4, 4) CUTLASS/Comfy NVFP4 scale unswizzle round-trip
    m_rows, k16 = 128, 8
    orig_scale = torch.arange(1, m_rows * k16 + 1, dtype=torch.float32).reshape(m_rows, k16) / 100.0
    swizzled = (
        orig_scale.reshape(m_rows // 128, 4, 32, k16 // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(m_rows, k16)
        .contiguous()
    )
    assert not torch.equal(swizzled, orig_scale)
    recovered = unswizzle_nvfp4_weight_scale(swizzled)
    assert torch.equal(recovered, orig_scale)

    # 2. Verify NVFP4 [high_nib, low_nib] packing order + unswizzled block scales in QuantizedLinear
    # Byte 0x23 -> high_nib=0x2 (1.0 in E2M1 LUT), low_nib=0x3 (1.5 in E2M1 LUT)
    in_f = k16 * 16  # 128
    w_u8 = torch.full((m_rows, in_f // 2), 0x23, dtype=torch.uint8)
    cq_nvfp4 = torch.tensor(list(b'{"format": "nvfp4_awq", "group_size": 16}'), dtype=torch.uint8)
    sd = {
        "nv.weight": w_u8,
        "nv.weight_scale": swizzled,
        "nv.weight_scale_2": torch.tensor(0.5, dtype=torch.float32),
        "nv.comfy_quant": cq_nvfp4,
    }
    meta = parse_comfy_quant_metadata(state_dict=sd)["nv.weight"]
    qlin = QuantizedLinear.from_comfy_quant(w_u8, meta, name="nv")
    assert torch.equal(qlin.w_scale, orig_scale)

    w_deq = qlin.dequantize_weight(torch.float32)
    base_pattern = torch.tensor([1.0, 1.5] * (in_f // 2), dtype=torch.float32).unsqueeze(0).expand(m_rows, in_f)
    expected_scale = orig_scale.repeat_interleave(16, dim=1) * 0.5
    assert torch.allclose(w_deq, base_pattern * expected_scale, atol=1e-5)


def test_as_svd_audio_only_residual_zero_diff_on_text_video() -> None:
    import torch.nn.functional as F

    torch.manual_seed(29)
    lin = nn.Linear(64, 48, bias=True)
    qlin = QuantizedLinear.from_linear(
        lin, QuantConfig(mode="int8_convrot", rotation_block_size=32), name="blk"
    )
    x = torch.randn(2, 10, 64, dtype=torch.float32)
    tags = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2, 0, 2])  # 0=Video, 1=Text, 2=Audio
    non_aud = tags != 2
    aud = tags == 2

    with torch.no_grad():
        y_base = qlin(x, token_tags=tags)

    u_a = torch.randn(48, 16, dtype=torch.bfloat16) * 0.25
    v_a = torch.randn(16, 64, dtype=torch.bfloat16) * 0.25
    qlin.set_audio_subspace_residual(u_a, v_a)

    with torch.no_grad():
        y_as = qlin(x, token_tags=tags)

    # Video & Text rows must be bit-identical (0.0 diff)
    assert torch.equal(y_as[:, non_aud, :], y_base[:, non_aud, :])

    # Audio rows (tag == 2) receive exact rank-16 U_a @ V_a residual in ConvRot basis
    x_rot = apply_convrot(x / qlin.smooth_scales, block_size=32, kind=qlin.cfg.convrot_kind)
    expected_delta = F.linear(F.linear(x_rot[:, aud, :], v_a.float()), u_a.float())
    actual_delta = y_as[:, aud, :] - y_base[:, aud, :]
    assert actual_delta.abs().max().item() > 1e-2
    assert torch.allclose(actual_delta, expected_delta, atol=1e-4)


def test_convrot_basis_lora_fusion_int8_and_w6a8_exact() -> None:
    """Fusing Turbo LoRA into QuantizedLinear ConvRot weights matches unfused output with zero runtime adapters."""
    import copy
    import torch.nn.functional as F
    from minimax_h3_foundry.quant.ptq_engine import (
        QuantConfig,
        QuantizedLinear,
        pack_w6a8_split_int8,
        unpack_w6a8_split_int8,
    )

    torch.manual_seed(77)
    lin = nn.Linear(128, 96, bias=True)
    x = torch.randn(2, 16, 128)
    lora_a = torch.randn(16, 128) * 0.05
    lora_b = torch.randn(96, 16) * 0.05
    scale = 1.5

    # 1. int8_convrot fusion (with rotation + smooth scales)
    cfg = QuantConfig(mode="int8_convrot", rotation_block_size=32, convrot_kind="sylvester")
    q_unfused = QuantizedLinear.from_linear(lin, cfg)
    q_fused = QuantizedLinear.from_linear(lin, cfg)
    q_unfused.add_lora_adapter(lora_a, lora_b, scale)
    assert q_fused.fuse_lora_adapter(lora_a, lora_b, scale) is True
    assert len(q_fused._lora_adapters) == 0

    y_unfused = q_unfused(x)
    y_fused = q_fused(x)
    cos_i8 = F.cosine_similarity(y_unfused.flatten(), y_fused.flatten(), dim=0).item()
    assert cos_i8 >= 0.9995

    # 2. Comfy-Org w6a8_int8 split pack roundtrip & ConvRot-basis fusion
    q_raw = torch.randint(-32, 32, (96, 128), dtype=torch.int16)
    packed = pack_w6a8_split_int8(q_raw)
    assert packed.shape == (96, 96) and packed.dtype == torch.int8
    assert torch.equal(unpack_w6a8_split_int8(packed, 128), q_raw)

    q_w6_unfused = QuantizedLinear(128, 96, bias=False, cfg=QuantConfig(mode="w6a8", rotation_block_size=32))
    q_w6_unfused._comfy_raw_format = "w6a8_int8"
    q_w6_unfused._use_rotation = True
    q_w6_unfused.smooth_scales = torch.ones(128, dtype=torch.float32)
    q_w6_unfused.qweight = packed.clone()
    q_w6_unfused.w_scale = torch.full((96, 1), 0.02, dtype=torch.float32)
    q_w6_unfused.w_s_rel = torch.ones((96, 4), dtype=torch.float32)

    q_w6_fused = copy.deepcopy(q_w6_unfused)
    q_w6_unfused.add_lora_adapter(lora_a, lora_b, scale)
    assert q_w6_fused.fuse_lora_adapter(lora_a, lora_b, scale) is True
    assert len(q_w6_fused._lora_adapters) == 0

    y_w6_u = q_w6_unfused(x)
    y_w6_f = q_w6_fused(x)
    cos_w6 = F.cosine_similarity(y_w6_u.flatten(), y_w6_f.flatten(), dim=0).item()
    assert cos_w6 >= 0.998


def test_prop11_block_diag_qkv_lora_exact_parity() -> None:
    """PROP-11 Fix 11-3: `add_block_diag_qkv_lora` matches full block-diagonal (A, B) with zero wasted zero-blocks."""
    import torch.nn.functional as F
    from minimax_h3_foundry.distill.turbo_lora import TurboLoraLoader
    from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear

    torch.manual_seed(101)
    in_f, d_part, r_part = 64, 48, 8
    lin = nn.Linear(in_f, 3 * d_part, bias=False)
    cfg = QuantConfig(mode="int8_convrot", rotation_block_size=32, convrot_kind="sylvester")
    q_fused = QuantizedLinear.from_linear(lin, cfg)
    q_full = QuantizedLinear.from_linear(lin, cfg)

    a_cat = torch.randn(3 * r_part, in_f) * 0.08
    b_q = torch.randn(d_part, r_part) * 0.08
    b_k = torch.randn(d_part, r_part) * 0.08
    b_v = torch.randn(d_part, r_part) * 0.08
    b_full = torch.zeros(3 * d_part, 3 * r_part)
    b_full[0:d_part, 0:r_part] = b_q
    b_full[d_part : 2 * d_part, r_part : 2 * r_part] = b_k
    b_full[2 * d_part :, 2 * r_part :] = b_v

    class _Wrap(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.transformer_blocks = nn.ModuleList([nn.Module()])
            self.transformer_blocks[0].attn = nn.Module()
            self.transformer_blocks[0].attn.to_qkv = mod

    lora_sd = {
        "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": a_cat,
        "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": b_full,
        "diffusion_model.blocks.0.attn.qkv_proj.alpha": torch.tensor(float(3 * r_part)),
    }
    w_fused = _Wrap(q_fused)
    TurboLoraLoader(enforce_home_paths=False).merge_lora_weights(w_fused, lora_sd)
    assert q_fused._lora_block_diag_3 is True
    assert q_fused.lora_b_buf.shape == (3, d_part, r_part)

    q_full.add_lora_adapter(a_cat, b_full, 1.0)
    x = torch.randn(1, 16, in_f, dtype=torch.bfloat16)
    y_fused = q_fused(x)
    y_full = q_full(x)
    assert torch.allclose(y_fused, y_full, atol=1e-2, rtol=1e-2)
    assert F.cosine_similarity(y_fused.float().flatten(), y_full.float().flatten(), dim=0).item() >= 0.99995


def test_prop10_w6a8_coalesced_repack_roundtrip_and_dequant_compat() -> None:
    """PROP-10 Fix 10-1 & 10-3: Coalesced `[K/32, 24, N]` repack preserves exact bytes & dequantize_weight()."""
    from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear, pack_w6a8_split_int8
    from minimax_h3_foundry.quant.triton_w6a8 import repack_w6a8_group32_coalesced, unpack_w6a8_repacked_group32

    torch.manual_seed(107)
    n_out, k_in = 64, 128
    q_signed = torch.randint(-32, 32, (n_out, k_in), dtype=torch.int16)
    packed = pack_w6a8_split_int8(q_signed)
    s_ch = torch.rand(n_out, 1, dtype=torch.float32) * 0.05 + 0.01
    s_rel = (torch.rand(n_out, k_in // 32, dtype=torch.float32) * 2.0 + 0.875).to(torch.float8_e4m3fn)

    packed_t, s_rel_t = repack_w6a8_group32_coalesced(packed, s_rel, k_in)
    assert packed_t.shape == (k_in // 32, 24, n_out) and packed_t.numel() == packed.numel()
    assert s_rel_t.shape == (k_in // 32, n_out)
    assert torch.equal(unpack_w6a8_repacked_group32(packed_t, k_in), q_signed)

    ql = QuantizedLinear(k_in, n_out, QuantConfig(mode="w6a8"), bias=False)
    ql._comfy_raw_format = "w6a8_int8"
    ql.qweight = packed.clone()
    ql.w_scale = s_ch.clone()
    ql.w_s_rel = s_rel.clone()
    w_before = ql.dequantize_weight(torch.float32)
    assert ql._ensure_w6a8_repacked() is True
    w_after = ql.dequantize_weight(torch.float32)
    assert torch.allclose(w_before, w_after, atol=1e-6)


def test_prop12_as_svd_resilient_to_bf16_spikes_and_nan_inf() -> None:
    """PROP-12: `build_as_svd_residual` normalizes large BF16 spikes & sanitizes NaN/Inf without SLASCL failure."""
    from minimax_h3_foundry.quant.ptq_engine import build_as_svd_residual

    torch.manual_seed(111)
    w_bf16 = torch.randn(64, 128, dtype=torch.float32)
    w_q = w_bf16 + torch.randn_like(w_bf16) * 0.05
    x_aud = torch.randn(48, 128, dtype=torch.float32) * 1e5
    x_aud[0, 0] = float("inf")
    x_aud[1, 3] = float("nan")
    u_a, v_a = build_as_svd_residual(
        w_bf16,
        w_q,
        x_aud,
        basis_rank=32,
        residual_rank=8,
        rotation_block_size=32,
        convrot_kind="sylvester",
    )
    assert u_a.shape == (64, 8) and v_a.shape == (8, 128)
    assert torch.isfinite(u_a).all() and torch.isfinite(v_a).all()




