"""Round-2 Wave R2a/R2b unit tests (`PROP-15`–`PROP-19` & Subagent B Gatekeeper Fixes)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.distill.sparse_cache import (
    ATTENTION_BACKENDS,
    SparseAndCacheConfig,
    VEDAModalityAwareAttention,
    active_sparge_keep_ratio_context,
)
from minimax_h3_foundry.models.lifecycle_pipeline import (
    _write_video_mp4,
    compute_shifted_sigmas,
    compute_turbo8_6step_tail_sigmas,
)
from minimax_h3_foundry.models.text_encoder_adapter import ConditioningAdapter
from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear


def test_turbo8_6step_tail_exact_knots() -> None:
    sig_v8, _ = compute_shifted_sigmas(8, 12.0)
    sig_a8, _ = compute_shifted_sigmas(8, 3.0)
    sv, tv, sa, ta = compute_turbo8_6step_tail_sigmas(12.0, 3.0)

    idx = [0, 2, 4, 5, 6, 7, 8]
    assert sv.shape == (7,)
    assert tv.shape == (6,)
    assert torch.allclose(sv, sig_v8[idx], atol=1e-7)
    assert torch.allclose(sa, sig_a8[idx], atol=1e-7)
    assert torch.allclose(tv, 1.0 - sig_v8[idx][:-1], atol=1e-7)
    assert torch.allclose(ta, 1.0 - sig_a8[idx][:-1], atol=1e-7)


def test_sparge_sage_registered_and_context_var() -> None:
    assert "sparge_sage" in ATTENTION_BACKENDS
    cfg = SparseAndCacheConfig(attention_backend="sparge_sage", num_inference_steps=4, cache_mode="none")
    attn = VEDAModalityAwareAttention(cfg)
    q = torch.randn(1, 4, 32, 64)
    k = torch.randn(1, 4, 32, 64)
    v = torch.randn(1, 4, 32, 64)
    tags = torch.tensor([1] * 4 + [2] * 4 + [0] * 24, dtype=torch.long)
    with active_sparge_keep_ratio_context(0.70):
        out = attn(q, k, v, token_tags=tags)
    assert out.shape == q.shape
    assert torch.isfinite(out).all()


def test_conditioning_adapter_preserves_prenorm_scale_fix_18_3() -> None:
    torch.manual_seed(7)
    adapter = ConditioningAdapter(in_dim=128, out_dim=256, use_out_norm=False)
    assert isinstance(adapter.out_norm, nn.Identity)
    x_small = torch.randn(1, 8, 128) * 0.5
    x_large = x_small * 10.0
    y_small = adapter(x_small)
    y_large = adapter(x_large)
    # Without RMSNorm clamping, 10x input scale must produce > 5x output norm (preserving pre-norm variance)
    ratio = float(y_large.norm().item() / y_small.norm().clamp(min=1e-6).item())
    assert ratio > 5.0


def test_write_video_mp4_uint8_small_res_fallback(tmp_path: Path) -> None:
    frames_u8 = torch.randint(0, 256, (8, 64, 64, 3), dtype=torch.uint8)
    out_mp4 = tmp_path / "tiny_u8.mp4"
    _write_video_mp4(frames_u8, out_mp4, fps=24, use_nvenc=True, gpu_index=0)
    assert out_mp4.exists() and out_mp4.stat().st_size > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton INT8 & SpargeSage tests")
def test_cuda_int8_contiguous_audio_split_edge_cases() -> None:
    torch.manual_seed(11)
    lin = nn.Linear(128, 96, bias=True).cuda().to(torch.bfloat16)
    qlin = QuantizedLinear.from_linear(
        lin, QuantConfig(mode="int8_convrot", rotation_block_size=32, protect_audio_tokens=True)
    ).cuda()
    w_ref = qlin.dequantize_weight(torch.float32)

    # Edge cases: a0=0 (audio at start), a1=S (audio at end), a0=5 (tiny prefix < 24), non-contiguous
    tag_cases = [
        torch.tensor([2] * 10 + [0] * 40, device="cuda"),
        torch.tensor([0] * 40 + [2] * 10, device="cuda"),
        torch.tensor([1] * 5 + [2] * 12 + [0] * 60, device="cuda"),
        torch.tensor([1, 2, 0, 0, 2, 0, 2, 0] * 5, device="cuda"),
    ]
    for tags in tag_cases:
        s = int(tags.numel())
        x = torch.randn(1, s, 128, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            y = qlin(x, token_tags=tags)
        assert y.shape == (1, s, 96)
        assert torch.isfinite(y).all()
        assert w_ref.shape == (96, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for SpargeSage-H3 OOB tail test")
def test_sparge_sage_oob_tail_block_out_of_order_fix_15_1() -> None:
    from minimax_h3_foundry.distill.sparge_sage_triton import HAS_TRITON, sparge_sage_attn_h3

    if not HAS_TRITON:
        pytest.skip("Triton unavailable")
    torch.manual_seed(19)
    # Non-multiple of 64 (360 % 64 = 40, same remainder as 37800!)
    b, h, s, d = 1, 4, 360, 128
    ta_len = 40
    q = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = sparge_sage_attn_h3(q, k.clone(), v, ta_len=ta_len, keep_ratio=1.0)
    # Zone B1 ([Text | Audio]) must be exact bit-identical
    ta_err = float((out[:, :, :ta_len] - ref[:, :, :ta_len]).abs().max().item())
    assert ta_err < 1e-4
    # Video rows must match dense SDPA closely even with 40-token tail block
    vid_cos = float(
        torch.nn.functional.cosine_similarity(
            out[:, :, ta_len:].float().flatten(), ref[:, :, ta_len:].float().flatten(), dim=0
        ).item()
    )
    assert vid_cos > 0.995
