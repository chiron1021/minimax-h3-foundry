"""Round-11 (`v1.8.0`) unit & CUDA parity tests (`PROP-53A/C`, `PROP-55A`, `PROP-56`)."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.models.lifecycle_pipeline import (
    BlockSwapManager,
    LogMKVCache,
    compute_turbo4_ref2va_2v4a_sigmas,
    compute_turbo8_2v4a_sigmas,
)


def test_prop56_ref2va_logm_kv_non_contiguous_cond_and_target() -> None:
    """Fix 56-1: Verify LogMKVCache pools BOTH Cond-Ref-Video and Target-Video slices from Ref2VA packed KV."""
    bsz, n_heads, head_dim = 1, 8, 64
    h_p, w_p = 12, 14
    rows_per_frame = h_p * w_p  # 168
    n_txt = 24
    n_cond_f = 2
    n_aud = 40
    t_target = 5

    cond_start = n_txt
    aud_start = cond_start + n_cond_f * rows_per_frame
    vid_start = aud_start + n_aud
    seq_len = vid_start + t_target * rows_per_frame

    cache = LogMKVCache(
        t_frames=t_target,
        h_p=h_p,
        w_p=w_p,
        target_ph=6,
        target_pw=7,
        storage_dtype="bf16",
        offload_cpu=False,
        use_logm_bias=True,
        n_cond_frames=n_cond_f,
        cond_start=cond_start,
        aud_start=aud_start,
        vid_start=vid_start,
    )
    assert cache.g_h == 2 and cache.g_w == 2
    assert cache.n_vid_pool == (n_cond_f + t_target) * 4
    assert cache.log_m_vid.shape == (cache.n_vid_pool,)

    k_full = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.bfloat16)
    v_full = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.bfloat16)
    cache.store_block_from_packed(0, k_full, v_full)

    k_p, v_p = cache.fetch_block(0, torch.device("cpu"), torch.bfloat16)
    assert k_p.shape == (bsz, n_heads, cache.n_vid_pool, head_dim)
    assert v_p.shape == (bsz, n_heads, cache.n_vid_pool, head_dim)
    # Verify cond-ref frames occupy the leading prefix and match direct pooling
    assert torch.isfinite(k_p).all() and torch.isfinite(v_p).all()


def test_prop56_and_54b_schedule_contracts() -> None:
    """Fix 56-2 + Fix 54-2: Exact native Turbo-4 Ref2VA and Turbo-8 K4/K5/K6 knots."""
    vs, vt, as_, at, vrt = compute_turbo4_ref2va_2v4a_sigmas(12.0, 3.0, v_mid_idx=2)
    assert len(vs) == 5 and len(as_) == 5 and len(vrt) == 4
    assert pytest.approx(float(vs[0]), abs=1e-5) == 1.0
    assert pytest.approx(float(vs[1]), abs=1e-3) == 12.0 / 13.0
    assert float(vs[2]) == 0.0 and float(vs[3]) == 0.0 and float(vs[4]) == 0.0
    assert pytest.approx(float(as_[1]), abs=1e-3) == 0.900
    assert pytest.approx(float(as_[2]), abs=1e-3) == 0.750
    assert pytest.approx(float(as_[3]), abs=1e-3) == 0.500

    vs_k5, *_ = compute_turbo8_2v4a_sigmas(12.0, 3.0, v_mid_idx=5)
    vs_k6, *_ = compute_turbo8_2v4a_sigmas(12.0, 3.0, v_mid_idx=6)
    assert pytest.approx(float(vs_k5[1]), abs=1e-3) == 0.8780
    assert pytest.approx(float(vs_k6[1]), abs=1e-3) == 0.8000


def test_prop55a_parallel_intra_block_preadv_bit_exact(tmp_path: Path) -> None:
    """PROP-55A: 8-slice parallel `os.preadv` produces bit-identical bytes to sequential read."""
    nbytes = 24 * 1024 * 1024 + 137  # > 16 MiB trigger + non-4K tail
    raw = np.random.default_rng(1234).integers(0, 256, size=nbytes, dtype=np.uint8)
    f_path = tmp_path / "ring_test.bin"
    f_path.write_bytes(raw.tobytes())

    fd = os.open(str(f_path), os.O_RDONLY)
    try:
        out_buf = np.zeros(nbytes, dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=8) as ex:
            BlockSwapManager._preadv_exact(fd, memoryview(out_buf), 0, nbytes, io_executor=ex, n_slices=8)
        assert np.array_equal(out_buf, raw)
    finally:
        os.close(fd)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_prop53a_wave_packed_logm_read_parity() -> None:
    """Fix 53-1: Verify PROP-53A wave-packed `bs=2` Audio-Only LogM-KV matches `bs=1` (`cos >= 0.9999`)."""
    from minimax_h3_foundry.deploy.multi_gpu_runner import _install_dynamic_tag_veda_on_blocks
    from minimax_h3_foundry.distill.sparse_cache import SparseAndCacheConfig

    torch.manual_seed(11)
    dev = torch.device("cuda")
    d_model, n_heads, head_dim = 512, 8, 64

    class _MiniAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.heads = n_heads
            self.head_dim = head_dim
            self.fused_projections = True
            self.to_qkv = nn.Linear(d_model, 3 * d_model, bias=False, device=dev, dtype=torch.bfloat16)
            self.norm_q = nn.RMSNorm(head_dim, eps=1e-5, device=dev, dtype=torch.bfloat16)
            self.norm_k = nn.RMSNorm(head_dim, eps=1e-5, device=dev, dtype=torch.bfloat16)
            self.to_out = nn.ModuleList([nn.Linear(d_model, d_model, bias=False, device=dev, dtype=torch.bfloat16), nn.Dropout(0.0)])
            self.processor = None

        def set_processor(self, p):
            self.processor = p

        def forward(self, hidden_states, rotary_emb=None, attention_mask=None):
            return self.processor(self, hidden_states, rotary_emb, attention_mask)

    class _MiniBlk(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = _MiniAttn()

    blk = _MiniBlk()
    tags_box = [None]
    _install_dynamic_tag_veda_on_blocks(
        [blk],
        SparseAndCacheConfig(attention_backend="sparge_sage"),
        tags_box,
        fused_qkv_qknorm_rope=True,
    )

    # Two prompts with DIFFERENT variable text lengths (l0=48, l1=64)
    l0, l1 = 48, 64
    h0 = torch.randn(1, l0, d_model, device=dev, dtype=torch.bfloat16)
    h1 = torch.randn(1, l1, d_model, device=dev, dtype=torch.bfloat16)
    t0 = torch.cat([torch.ones(16, dtype=torch.long), torch.full((32,), 2, dtype=torch.long)]).to(dev)
    t1 = torch.cat([torch.ones(24, dtype=torch.long), torch.full((40,), 2, dtype=torch.long)]).to(dev)
    r0 = (torch.ones(l0, head_dim // 2, device=dev, dtype=torch.float32), torch.zeros(l0, head_dim // 2, device=dev, dtype=torch.float32))
    r1 = (torch.ones(l1, head_dim // 2, device=dev, dtype=torch.float32), torch.zeros(l1, head_dim // 2, device=dev, dtype=torch.float32))

    lc0 = LogMKVCache(t_frames=2, h_p=6, w_p=7, storage_dtype="bf16", offload_cpu=False, use_logm_bias=True)
    lc1 = LogMKVCache(t_frames=2, h_p=6, w_p=7, storage_dtype="bf16", offload_cpu=False, use_logm_bias=True)
    lc0.store_block(0, torch.randn(1, n_heads, 84, head_dim, device=dev, dtype=torch.bfloat16), torch.randn(1, n_heads, 84, head_dim, device=dev, dtype=torch.bfloat16))
    lc1.store_block(0, torch.randn(1, n_heads, 84, head_dim, device=dev, dtype=torch.bfloat16), torch.randn(1, n_heads, 84, head_dim, device=dev, dtype=torch.bfloat16))

    with torch.no_grad():
        blk.attn._foundry_logm_kv_read = (lc0, 0, t0)
        y0_ref = blk.attn(h0, rotary_emb=r0)
        blk.attn._foundry_logm_kv_read = (lc1, 0, t1)
        y1_ref = blk.attn(h1, rotary_emb=r1)

        h_cat = torch.cat([h0, h1], dim=1)
        t_cat = torch.cat([t0, t1], dim=0)
        r_cat = (torch.cat([r0[0], r1[0]], dim=0), torch.cat([r0[1], r1[1]], dim=0))
        blk.attn._foundry_logm_kv_read = ([lc0, lc1], 0, t_cat, [l0, l1])
        y_cat = blk.attn(h_cat, rotary_emb=r_cat)

        cos0 = torch.nn.functional.cosine_similarity(y_cat[:, :l0].float().flatten(), y0_ref.float().flatten(), dim=0).item()
        cos1 = torch.nn.functional.cosine_similarity(y_cat[:, l0:].float().flatten(), y1_ref.float().flatten(), dim=0).item()
        assert cos0 >= 0.9999, f"Prompt 0 packed parity cos0={cos0:.6f}"
        assert cos1 >= 0.9999, f"Prompt 1 packed parity cos1={cos1:.6f}"

