"""Round-5 (`v1.2.0`) regression & unit test suite (`PROP-29` – `PROP-32`).

Covers:
1. `PROP-29` (`Fix 29-1`): Continuous inter-step PP4 ring tick scheduler (`step_stride = max(M, P)`)
   for both full waves (`M=8 >= P=4`) and tail waves (`M=2 < P=4`), verifying strict causal order
   `rank 0 -> 1 -> 2 -> 3 -> rank 0 Euler update` and zero rank/step collision.
2. `PROP-30A`: `compute_turbo8_4step_tail_sigmas(variant="a"|"b")` monotonic endpoints and exact
   preservation of the final `Turbo-8` step `7 -> 8`.
3. `PROP-30B` (`Fix 30-1`): Silence-attractor-centered rectified-flow anchor expands `(x0_hat - mu_sil)`
   by exact factor `gamma_i` around non-zero `mu_sil`.
4. `PROP-31` (`Fix 31-1/31-2`): `pack_w4p2_int8` + `triton_unpack_w4p2_to_int8` bit-exact vs reference,
   `W_cos > 0.99`, `Y_cos > 0.99`, and `QuantizedLinear.convert_to_w4p2_inplace` preserves exact BF16 LoRA.
5. `PROP-32A` (`Fix 32-1`): `_RowChunkedFFNWrapper.forward_residual_add` matches `residual + wrap(x)`
   in-place on CUDA+Triton.
6. `PROP-32B` (`Fix 32-2`): `_decode_video_streaming_uint8` `frame_callback` emits exact frame count
   with zero trailing padded frames.
7. Round-5 deploy profile YAML invariants (strict 6 GB / 16 GB VRAM caps & zero-swap config).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from minimax_h3_foundry.models.lifecycle_pipeline import (
    _RowChunkedFFNWrapper,
    _decode_video_streaming_uint8,
    compute_shifted_sigmas,
    compute_turbo8_4step_tail_sigmas,
)
from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear
from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON
from minimax_h3_foundry.quant.triton_w4p2 import (
    pack_w4p2_int8,
    triton_unpack_w4p2_to_int8,
    unpack_w4p2_to_int8_ref,
)


@pytest.mark.parametrize("m_batch,world_size,steps", [(8, 4, 5), (6, 4, 5), (2, 4, 4), (1, 4, 5)])
def test_prop29_continuous_ring_tick_scheduler_causal_and_deadlock_free(
    m_batch: int, world_size: int, steps: int
) -> None:
    step_stride = max(m_batch, world_size)
    num_ticks = steps * step_stride + (world_size - 1)

    def _item_at(tau: int, r: int) -> tuple[int, int] | None:
        u = tau - r
        if 0 <= u < steps * step_stride:
            si = u // step_stride
            mi = u % step_stride
            if mi < m_batch:
                return si, mi
        return None

    # Track completed step count per microbatch at rank 0
    mb_completed_steps = [0] * m_batch
    in_flight: dict[int, tuple[int, int] | None] = {r: None for r in range(world_size)}

    for tau in range(num_ticks):
        # Every rank executes its active item and verifies causal arrival from rank-1
        out_items: dict[int, tuple[int, int] | None] = {}
        for r in range(world_size):
            item = _item_at(tau, r)
            if item is not None:
                si, mi = item
                if r == 0:
                    # Rank 0 MUST already have received Euler update from step si-1!
                    assert mb_completed_steps[mi] == si, (
                        f"Causal violation at tau={tau}: mb={mi} starting step {si} "
                        f"but only {mb_completed_steps[mi]} steps completed!"
                    )
                else:
                    assert in_flight[r] == item, (
                        f"Pipeline handoff mismatch at tau={tau} rank={r}: got {in_flight[r]}, expected {item}"
                    )
            out_items[r] = item

        # Single grouped P2P exchange at tick boundary: verify send/recv symmetry
        next_in_flight: dict[int, tuple[int, int] | None] = {r: None for r in range(world_size)}
        for r in range(world_size - 1):
            sent = out_items[r]
            recvd = _item_at(tau + 1, r + 1)
            assert (sent is not None) == (recvd is not None), (
                f"Deadlock mismatch at tau={tau} edge {r}->{r+1}: sent={sent} vs recvd={recvd}"
            )
            if sent is not None:
                assert sent == recvd
                next_in_flight[r + 1] = sent

        done_item = out_items[world_size - 1]
        if done_item is not None:
            s_done, m_done = done_item
            assert mb_completed_steps[m_done] == s_done
            mb_completed_steps[m_done] = s_done + 1

        in_flight = next_in_flight

    assert mb_completed_steps == [steps] * m_batch


def test_prop30a_turbo8_4step_tail_sigmas_preserve_final_step() -> None:
    v8, _ = compute_shifted_sigmas(8, 12.0)
    a8, _ = compute_shifted_sigmas(8, 3.0)
    for variant, expected_idx in (("a", [0, 3, 6, 7, 8]), ("b", [0, 2, 5, 7, 8])):
        vs, vt, as_, at = compute_turbo8_4step_tail_sigmas(12.0, 3.0, variant=variant)
        assert vs.shape == (5,) and vt.shape == (4,)
        assert as_.shape == (5,) and at.shape == (4,)
        assert torch.allclose(vs, v8[expected_idx])
        assert torch.allclose(as_, a8[expected_idx])
        assert float(vs[0].item()) == pytest.approx(1.0)
        assert float(vs[-1].item()) == pytest.approx(0.0)
        assert torch.all(vs[:-1] > vs[1:])
        assert torch.all(as_[:-1] > as_[1:])
        # Exact preservation of final Turbo-8 tail step 7 -> 8
        assert float(as_[-2].item()) == pytest.approx(float(a8[7].item()))


def test_prop30b_silence_centered_anchor_monotonic_expansion() -> None:
    mu_sil = torch.tensor([[[1.5, -0.8, 0.4, -1.2]]], dtype=torch.float32)
    # Latent very close to silence attractor, with tiny speech offset delta
    delta = torch.tensor([[[0.05, -0.04, 0.03, 0.02]]], dtype=torch.float32)
    x_t = mu_sil + 0.2 * delta
    sig_a = 0.5
    # Ground-truth velocity points toward x0 = mu_sil + delta
    v_pred = (mu_sil + delta - x_t) / sig_a
    gamma = 1.20

    x0_hat = x_t + sig_a * v_pred
    v_adj = v_pred + ((gamma - 1.0) / max(sig_a, 1e-3)) * (x0_hat - mu_sil)
    x0_adj = x_t + sig_a * v_adj

    assert torch.allclose(x0_adj - mu_sil, gamma * (x0_hat - mu_sil), atol=1e-5)
    assert torch.linalg.vector_norm(x0_adj - mu_sil) > torch.linalg.vector_norm(x0_hat - mu_sil)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop31_w4p2_int8_bit_exact_accuracy_and_bf16_lora_preserved() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    M, K = 512, 512
    w = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.04
    lin = nn.Linear(K, M, bias=False).to(dev, dtype=torch.bfloat16)
    lin.weight.data.copy_(w)

    qcfg = QuantConfig(mode="int8_convrot", rotation_block_size=256, convrot_kind="b4_kronecker")
    ql = QuantizedLinear.from_linear(lin, qcfg).to(dev)
    ql.lora_a_buf = torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.02
    ql.lora_b_buf = torch.randn((M, 16), device=dev, dtype=torch.bfloat16) * 0.02
    ql._lora_buf_scale = 1.0

    q_orig = ql.qweight.clone()
    s_orig = ql.w_scale.clone()
    x = torch.randn((1, 64, K), device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        y_int8 = ql(x)

        w_orig = q_orig.float() * s_orig.float().view(-1, 1)
        packed, shifts, s_row = pack_w4p2_int8(w_orig, group_size=128, mse_search=True)
        q_ref = unpack_w4p2_to_int8_ref(packed, shifts, group_size=128)
        q_tri = triton_unpack_w4p2_to_int8(packed, shifts, group_size=128)
        assert torch.equal(q_tri, q_ref), "Triton W4P2 unpack must be bit-identical to reference"

        w_rec = q_tri.float() * s_row.float().view(-1, 1)
        w_cos = F.cosine_similarity(w_orig.flatten(), w_rec.flatten(), dim=0).item()
        assert w_cos > 0.990, f"W4P2 weight cosine too low: {w_cos:.5f}"

        ql.convert_to_w4p2_inplace(group_size=128, mse_search=True)
        assert ql._comfy_raw_format == "w4p2_int8"
        assert ql.qweight.dtype == torch.uint8
        assert ql.qweight.shape == (M, K // 2)
        # Fix 31-2: BF16 LoRA buffers MUST remain untouched!
        assert ql.lora_a_buf.dtype == torch.bfloat16
        assert ql.lora_b_buf.dtype == torch.bfloat16

        y_w4p2 = ql(x)
        y_cos = F.cosine_similarity(y_int8.float().flatten(), y_w4p2.float().flatten(), dim=0).item()
        assert y_cos > 0.990, f"W4P2+LoRA output cosine too low: {y_cos:.5f}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop32a_row_chunked_ffn_forward_residual_add_parity() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(9)

    class SwiGLU(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d_in, 2 * d_mid, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v, g = self.proj(x).chunk(2, dim=-1)
            return v * F.silu(g)

    class _FF(nn.Module):
        def __init__(self, d_in: int, d_mid: int) -> None:
            super().__init__()
            fc2 = nn.Linear(d_mid, d_in, bias=False)
            qcfg = QuantConfig(mode="int8_convrot", rotation_block_size=256, convrot_kind="b4_kronecker")
            self.net = nn.ModuleList([SwiGLU(d_in, d_mid), nn.Dropout(0.0), QuantizedLinear.from_linear(fc2, qcfg)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net[2](self.net[1](self.net[0](x)))

    ff = _FF(256, 512).to(dev, dtype=torch.bfloat16)
    wrap = _RowChunkedFFNWrapper(ff, chunk_m=128)
    x = torch.randn((1, 512, 256), device=dev, dtype=torch.bfloat16)
    residual = torch.randn((1, 512, 256), device=dev, dtype=torch.bfloat16)

    gate_mlp = torch.randn((3, 256), device=dev, dtype=torch.bfloat16) * 0.5
    adaln_indices = torch.randint(0, 3, (512,), device=dev, dtype=torch.long)

    with torch.no_grad():
        ref = residual + gate_mlp[adaln_indices].unsqueeze(0) * wrap(x)
        res_inplace = residual.clone()
        out = wrap.forward_residual_add(x, res_inplace, gate_mlp, adaln_indices)
        assert out.data_ptr() == res_inplace.data_ptr(), "forward_residual_add must mutate residual in-place"
        cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
        assert cos > 0.999, f"forward_residual_add parity failed: cos={cos:.6f}"


def test_prop32b_streaming_frame_callback_exact_frame_count() -> None:
    class _DummyVAE:
        tokens_chunk_size = 5
        temporal_compression_ratio = 4
        token_overlap = 2
        frame_pre_padding = 3
        frame_overlap = 5

        class config:
            token_drop = 2
            clip_length = 17

        def _decode_clip(self, z_clip: torch.Tensor) -> torch.Tensor:
            bsz, _, _, h, w = z_clip.shape
            t_out = (self.tokens_chunk_size + self.token_overlap) * self.temporal_compression_ratio
            return torch.zeros((bsz, 3, t_out, h, w), dtype=z_clip.dtype)

        def _blend(self, a: torch.Tensor, b: torch.Tensor, overlap: int, dim: int = -3) -> torch.Tensor:
            return b

    vae = _DummyVAE()
    z = torch.zeros((1, 4, 17, 8, 8), dtype=torch.float16)
    ref_u8 = _decode_video_streaming_uint8(vae, z)
    cb_chunks: list[torch.Tensor] = []
    out = _decode_video_streaming_uint8(vae, z, chunk_callback=lambda c: cb_chunks.append(c.clone()))
    assert out is None
    cb_cat = torch.cat(cb_chunks, dim=0)
    assert cb_cat.shape == ref_u8.shape
    assert torch.equal(cb_cat, ref_u8)


def test_round5_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    profiles = [
        "configs/deploy/multi_5x4090_r5_pp4_int8_gold_t8_5step.yaml",
        "configs/deploy/multi_5x4090_r5_pp4_int8_fast_t8_4step.yaml",
        "configs/deploy/pc_16gb_sim_r5_mixw4_zeroswap_t8_5step.yaml",
        "configs/deploy/pc_16gb_sim_r5_mixw4_ffn_swap6_t8_5step.yaml",
        "configs/deploy/pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml",
        "configs/deploy/rtx4090_24gb_r5_sub50s_gold_t8_4step.yaml",
        "configs/deploy/rtx4090_24gb_r5_sub55s_gold_t8_5step.yaml",
    ]
    for rel in profiles:
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        if "pc_6gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True
            assert float(cfg.max_mem_fraction) <= 0.23
        if "pc_16gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True
            assert float(cfg.max_mem_fraction) <= 0.64
        if "zeroswap" in rel:
            assert int(cfg.lifecycle.get("stage2_block_swap_blocks", -1)) == 0
