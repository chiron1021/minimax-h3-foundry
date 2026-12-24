"""Round-6 (`v1.3.0`) regression & unit test suite (`PROP-33` – `PROP-36`).

Covers:
1. `PROP-33B` (`Fix 33-4`): Vectorized `uint16` coalesced `triton_unpack_w4p2_to_int8` bit-exactness across
   all negative & positive signed nibbles `q ∈ [-8, 7]` and shifts `e ∈ {0..4}` (zero sign-extension bug!).
2. `PROP-33B` (`Fix 33-3`): 2-slot owner-cached scratch (`slot 0` vs `slot 1`) + `invalidate_w4p2_int8_scratch`
   guarantees zero stale-weight aliasing when `q4_u8` contents mutate at the same `data_ptr()`.
3. `PROP-34A` (`Fix 34-1`): Zero-Bubble Continuous Wave-4 Refill Ring scheduler across `N ∈ {30, 8, 5}`
   prompts & `steps ∈ {4, 5}`, verifying strict causality, symmetric send/recv (zero deadlock), and
   early prompt-0 emission at tick `steps * world_size - 1` (`15` for `4-step` vs `93` for `M=30`!).
4. `PROP-36A` (`Fix 36-1`): `compute_turbo8_3step_tail_sigmas` exact knots `[0, 4, 7, 8]`.
5. Round-6 deploy profile YAML invariants (strict `16 GB` / `6 GB` caps & `Ref2VA` no-FL2VA-AS-SVD `Fix 36-2`).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from minimax_h3_foundry.models.lifecycle_pipeline import (
    compute_shifted_sigmas,
    compute_turbo8_3step_tail_sigmas,
)
from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON
from minimax_h3_foundry.quant.triton_w4p2 import (
    invalidate_w4p2_int8_scratch,
    pack_w4p2_int8,
    triton_unpack_w4p2_to_int8,
    unpack_w4p2_to_int8_ref,
)


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop33b_uint16_unpack_all_signed_nibbles_and_2slot_invalidation() -> None:
    dev = torch.device("cuda:0")
    # Exhaustively test all 16 nibble values q ∈ [-8, 7] × all 5 shifts e ∈ {0..4}
    out_f, in_f, g = 80, 256, 128
    q4 = torch.randint(0, 256, (out_f, in_f // 2), dtype=torch.uint8, device=dev)
    sh = torch.randint(0, 5, (out_f, in_f // g), dtype=torch.uint8, device=dev)
    ref = unpack_w4p2_to_int8_ref(q4, sh, group_size=g)
    tri = triton_unpack_w4p2_to_int8(q4, sh, group_size=g, slot=0, use_owner_cache=True)
    assert torch.equal(tri, ref), "Fix 33-4 uint16 signed nibble pack failed bit-exactness!"

    # Verify slot 1 does NOT clobber slot 0
    q4_b = torch.randint(0, 256, (64, 512 // 2), dtype=torch.uint8, device=dev)
    sh_b = torch.randint(0, 5, (64, 512 // g), dtype=torch.uint8, device=dev)
    ref_b = unpack_w4p2_to_int8_ref(q4_b, sh_b, group_size=g)
    tri_b = triton_unpack_w4p2_to_int8(q4_b, sh_b, group_size=g, slot=1, use_owner_cache=True)
    assert torch.equal(tri_b, ref_b)
    # Slot 0 must still hold exact `ref` without re-unpacking!
    tri_hit = triton_unpack_w4p2_to_int8(q4, sh, group_size=g, slot=0, use_owner_cache=True)
    assert torch.equal(tri_hit, ref)

    # Fix 33-3: Mutate q4 in-place (simulating recycled CUDA address under BlockSwap) + invalidate
    q4.bitwise_xor_(0x55)
    ref_new = unpack_w4p2_to_int8_ref(q4, sh, group_size=g)
    invalidate_w4p2_int8_scratch(dev)
    tri_new = triton_unpack_w4p2_to_int8(q4, sh, group_size=g, slot=0, use_owner_cache=True)
    assert torch.equal(tri_new, ref_new), "Fix 33-3 stale cache hit after invalidate_w4p2_int8_scratch!"


@pytest.mark.parametrize("n_jobs,world_size,steps", [(30, 4, 4), (30, 4, 5), (8, 4, 4), (5, 4, 4)])
def test_prop34a_continuous_wave4_refill_ring_causal_and_early_emit(
    n_jobs: int, world_size: int, steps: int
) -> None:
    num_groups = (n_jobs + world_size - 1) // world_size
    group_span = steps * world_size
    last_g = (n_jobs - 1) // world_size
    last_slot = (n_jobs - 1) % world_size
    num_ticks = last_g * group_span + (steps - 1) * world_size + last_slot + world_size

    def _item_at_cont(tau_val: int, r_val: int) -> tuple[int, int] | None:
        u = tau_val - r_val
        if 0 <= u < num_groups * group_span:
            g = u // group_span
            rem = u % group_span
            si = rem // world_size
            slot = rem % world_size
            p_idx = g * world_size + slot
            if p_idx < n_jobs:
                return si, p_idx
        return None

    completed = [0] * n_jobs
    emit_tick: dict[int, int] = {}
    in_flight: dict[int, tuple[int, int] | None] = {r: None for r in range(world_size)}

    for tau in range(num_ticks):
        out_items: dict[int, tuple[int, int] | None] = {}
        for r in range(world_size):
            item = _item_at_cont(tau, r)
            if item is not None:
                si, pi = item
                if r == 0:
                    assert completed[pi] == si, f"Causal violation at tau={tau}: p={pi} s={si} completed={completed[pi]}"
                else:
                    assert in_flight[r] == item
            out_items[r] = item

        next_in_flight: dict[int, tuple[int, int] | None] = {r: None for r in range(world_size)}
        for r in range(world_size - 1):
            sent = out_items[r]
            recvd = _item_at_cont(tau + 1, r + 1)
            assert (sent is not None) == (recvd is not None), f"Deadlock mismatch at tau={tau} edge {r}->{r+1}"
            if sent is not None:
                assert sent == recvd
                next_in_flight[r + 1] = sent

        done_item = out_items[world_size - 1]
        if done_item is not None:
            s_d, p_d = done_item
            assert completed[p_d] == s_d
            completed[p_d] = s_d + 1
            if s_d == steps - 1:
                emit_tick[p_d] = tau
        in_flight = next_in_flight

    assert completed == [steps] * n_jobs
    # Fix 34-1 verification: Prompt 0 MUST emit at tick (steps * world_size - 1) = 15 (4-step), NOT 93!
    assert emit_tick[0] == steps * world_size - 1


def test_prop36a_turbo8_3step_tail_sigmas() -> None:
    v8, _ = compute_shifted_sigmas(8, 12.0)
    a8, _ = compute_shifted_sigmas(8, 3.0)
    vs, vt, as_, at = compute_turbo8_3step_tail_sigmas(12.0, 3.0)
    assert vs.shape == (4,) and vt.shape == (3,)
    assert torch.allclose(vs, v8[[0, 4, 7, 8]])
    assert torch.allclose(as_, a8[[0, 4, 7, 8]])
    assert float(as_[-2].item()) == pytest.approx(float(a8[7].item()))


def test_round6_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    profiles = [
        "configs/deploy/pc_16gb_sim_r6_mixw4_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/rtx4090_24gb_r6_mixw4_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/pc_6gb_sim_r6_mixw4_diskring_t8_4step.yaml",
        "configs/deploy/pc_16gb_sim_r6_ref2va_mixw4_zeroswap_t4.yaml",
        "configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_4step.yaml",
        "configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_3step.yaml",
        "configs/deploy/multi_5x4090_r6_pp4_int8_overlap_4step.yaml",
    ]
    for rel in profiles:
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        if "pc_6gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.23
        if "pc_16gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.64
        if "zeroswap" in rel:
            assert int(cfg.lifecycle.get("stage2_block_swap_blocks", -1)) == 0
        if "ref2va" in rel:
            # Fix 36-2: Ref2VA MUST NEVER attach FL2VA AS-SVD checkpoint!
            assert not cfg.model.get("as_svd_checkpoint")
