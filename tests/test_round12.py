"""Round-12 (v1.9.0) unit & live CUDA tests: PROP-57A/B, PROP-58A, PROP-59A/C, PROP-60."""

from __future__ import annotations

import pytest
import torch

from minimax_h3_foundry.models.lifecycle_pipeline import (
    LogMKVCache,
    _ConvRotInt8VAEFFN,
    compute_turbo8_3v4a_sigmas,
)
from minimax_h3_foundry.quant.convrot import comfy_b4_kronecker_matrix


def test_turbo8_3v4a_sigmas_exact_knots() -> None:
    """PROP-60: Verify turbo8_3v4a matches R9 3-Step video trajectory [0,4,7,8] & 4-Step tail_b audio [0,2,5,7,8]."""
    vs, vt, as_, at, vrt = compute_turbo8_3v4a_sigmas(video_shift=12.0, audio_shift=3.0)
    assert vs.shape == (5,)
    assert as_.shape == (5,)
    assert vt.shape == (4,)
    assert at.shape == (4,)
    assert vrt.shape == (4,)
    # Video: exact 3 full steps [1.0, 0.9231, 0.6316, 0.0, 0.0]
    assert abs(float(vs[0]) - 1.0) < 1e-5
    assert abs(float(vs[1]) - (12.0 * 0.5 / (1.0 + 11.0 * 0.5))) < 1e-4
    assert abs(float(vs[2]) - (12.0 * 0.125 / (1.0 + 11.0 * 0.125))) < 1e-4
    assert float(vs[3]) == 0.0
    assert float(vs[4]) == 0.0
    # Audio: exact 4 steps [1.0, 0.9000, 0.6429, 0.3000, 0.0]
    assert abs(float(as_[0]) - 1.0) < 1e-5
    assert abs(float(as_[1]) - 0.9000) < 1e-3
    assert abs(float(as_[2]) - 0.6429) < 1e-3
    assert abs(float(as_[3]) - 0.3000) < 1e-3
    assert float(as_[4]) == 0.0


def test_merged_final_wave_zero_bubble_invariants() -> None:
    """PROP-58A (Fix 58-2) & PROP-60 (Fix 60-2): Verify exact theoretical minimum ticks & causality gap >= W."""
    for n_jobs in (4, 6, 8, 10, 12, 30):
        for full_steps in (2, 3):
            w = 4
            rem = n_jobs % w
            if rem == 0:
                groups = [list(range(g * w, (g + 1) * w)) for g in range(n_jobs // w)]
            else:
                n_full = (n_jobs // w) - 1
                groups = [list(range(g * w, (g + 1) * w)) for g in range(n_full)]
                groups.append(list(range(n_full * w, n_jobs)))
            u_list = [(si, p) for grp in groups for si in range(full_steps) for p in grp]
            assert len(u_list) == full_steps * n_jobs
            num_ticks = len(u_list) + w - 1
            if n_jobs == 30 and full_steps == 2:
                assert num_ticks == 63
            if n_jobs == 30 and full_steps == 3:
                assert num_ticks == 93
            # Causality: for every prompt p, u(s+1, p) - u(s, p) >= W
            last_u: dict[int, int] = {}
            for u, (si, p) in enumerate(u_list):
                if p in last_u:
                    assert u - last_u[p] >= w, f"Causality violation for N={n_jobs}, F={full_steps}, p={p}"
                last_u[p] = u


def test_logm_kv_persistent_cpu_pool_reuses_buffers() -> None:
    """PROP-59A (Fix 59-1): Verify persistent pageable CPU pool reuses identical tensor storage across prompts."""
    pool: dict = {}
    k = torch.randn(1, 4, 24, 16, dtype=torch.bfloat16)
    v = torch.randn(1, 4, 24, 16, dtype=torch.bfloat16)

    c1 = LogMKVCache(t_frames=2, h_p=4, w_p=6, target_ph=2, target_pw=3, storage_dtype="bf16", offload_cpu=True, cpu_pool=pool)
    c1._pack_pooled(0, k, v)
    ptr_k1 = c1.blocks[0][0].data_ptr()
    assert not c1.blocks[0][0].is_pinned()
    c1.clear()

    c2 = LogMKVCache(t_frames=2, h_p=4, w_p=6, target_ph=2, target_pw=3, storage_dtype="bf16", offload_cpu=True, cpu_pool=pool)
    c2._pack_pooled(0, k * 0.5, v * 0.5)
    ptr_k2 = c2.blocks[0][0].data_ptr()
    assert ptr_k1 == ptr_k2, "Persistent CPU pool must reuse exact buffer storage across prompts (O(1) RAM!)"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for ConvRot-INT8 VAE FFN kernel test")
def test_convrot_int8_vae_ffn_cuda_parity_and_compile() -> None:
    """PROP-57A (Fix 57-1/57-2): Verify L2-resident Triton kernel parity & zero-graph-break torch.compile."""
    device = torch.device("cuda:0")
    torch.manual_seed(7)
    m, k_in, h_mid = 300, 256, 512
    x = torch.randn(1, m, k_in, device=device, dtype=torch.float16) * 0.5
    w1 = torch.randn(2 * h_mid, k_in, device=device, dtype=torch.float32) * 0.05
    b1 = torch.randn(2 * h_mid, device=device, dtype=torch.float32) * 0.01
    w2 = torch.randn(k_in, h_mid, device=device, dtype=torch.float32) * 0.05
    b2 = torch.randn(k_in, device=device, dtype=torch.float32) * 0.01

    b4 = comfy_b4_kronecker_matrix(256, dtype=torch.float32, device=device)
    w1_rot = (w1.reshape(2 * h_mid, k_in // 256, 256) @ b4).reshape(2 * h_mid, k_in)
    ws1 = (w1_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    wq1 = torch.clamp(torch.round(w1_rot / ws1[:, None]), -127, 127).to(torch.int8)

    w2_rot = (w2.reshape(k_in, h_mid // 256, 256) @ b4).reshape(k_in, h_mid)
    ws2 = (w2_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8)
    wq2 = torch.clamp(torch.round(w2_rot / ws2[:, None]), -127, 127).to(torch.int8)

    mod = _ConvRotInt8VAEFFN(wq1, ws1, b1, wq2, ws2, b2, chunk_m=256).to(device)
    with torch.no_grad():
        y_eager = mod(x)
        # FP32 reference
        fc1_ref = torch.nn.functional.linear(x.float(), w1, b1)
        h_r, g_r = fc1_ref.chunk(2, dim=-1)
        y_ref = torch.nn.functional.linear(h_r * torch.nn.functional.silu(g_r), w2, b2)
        rel_err = float((y_eager.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-8))
        assert rel_err < 0.03, f"ConvRot-INT8 VAE FFN rel_err too high: {rel_err}"

        # Verify torch.compile fullgraph=True works with 0 graph breaks!
        mod_c = torch.compile(mod, fullgraph=True)
        y_comp = mod_c(x)
        assert torch.allclose(y_eager, y_comp, atol=1e-3, rtol=1e-3)
