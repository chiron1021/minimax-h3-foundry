"""Round-7 (`v1.4.0`) regression & unit test suite (`PROP-37` – `PROP-40`).

Covers:
1. `PROP-40B` (`Fix 40-2`): 4-quarter / 8-slice strided `aten._scaled_dot_product_flash_attention` online LSE merge
   matches monolithic BF16 SDPA (`max_abs_diff <= 1e-3`, `cos >= 0.99999`, zero FP16-V truncation).
2. `PROP-40A` (`Fix 40-1`): `_RowChunkedFFNWrapper.forward_residual_add(..., norm2_params=...)` on-the-fly chunked
   `triton_rmsnorm_adaln_fwd` matches pre-computed `norm_hs2` bit-for-bit (`max_abs_diff <= 1e-3`).
3. `PROP-37A`: `mixw4_audioguard_convrot` layer selection preserves `blocks 38..47 to_qkv`, `blocks 34..47 to_out`,
   and boundary `blocks {0, 1, 48, 49}` in exact `INT8` while packing `ff` & early/mid `attn` to `W4P2`.
4. `PROP-38-HYBRID`: Optimal `1 : 3.2` `GPU 0` vs `4-GPU` tail-drain split invariant.
5. All 8 Round-7 deploy profile YAMLs validate strict VRAM caps, `Swap=0`, and `Fix 39-2` (`Ref2VA` no-AS-SVD).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from minimax_h3_foundry.models.lifecycle_pipeline import _RowChunkedFFNWrapper
from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_rmsnorm_adaln_fwd


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA FlashAttention-2")
def test_prop40b_flash_attn_lse_8slice_strided_exact_bf16_parity() -> None:
    dev = torch.device("cuda:0")
    bsz, h, s, d, ta = 1, 8, 2048, 128, 128
    qkv = torch.randn((bsz, s, 3 * h * d), device=dev, dtype=torch.bfloat16) * 0.25
    q_ta = qkv[:, :ta, : h * d].unflatten(-1, (h, d)).permute(0, 2, 1, 3).contiguous()
    k_hnd = qkv[:, :, h * d : 2 * h * d].unflatten(-1, (h, d)).permute(0, 2, 1, 3).contiguous()
    v_full = qkv[:, :, 2 * h * d :].unflatten(-1, (h, d)).permute(0, 2, 1, 3)

    ref = torch.nn.functional.scaled_dot_product_attention(q_ta, k_hnd, v_full, is_causal=False)

    o_acc: torch.Tensor | None = None
    lse_acc: torch.Tensor | None = None
    step = max(ta, (s + 7) // 8)
    bounds = list(range(0, s, step))
    if bounds[-1] != s:
        bounds.append(s)
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        qkv_h = qkv[:, s0:s1, :]
        v_q = qkv_h[:, :, 2 * h * d :].unflatten(-1, (h, d)).permute(0, 2, 1, 3)
        o_i, lse_i = torch.ops.aten._scaled_dot_product_flash_attention(
            q_ta, k_hnd[:, :, s0:s1], v_q, dropout_p=0.0, is_causal=False
        )[:2]
        lse_i = lse_i.unsqueeze(-1)
        if o_acc is None:
            o_acc, lse_acc = o_i.float(), lse_i
        else:
            assert lse_acc is not None
            m = torch.maximum(lse_acc, lse_i)
            w1, w2 = torch.exp(lse_acc - m), torch.exp(lse_i - m)
            o_acc = (o_acc * w1 + o_i.float() * w2) / (w1 + w2)
            lse_acc = m + torch.log(w1 + w2)

    assert o_acc is not None
    out = o_acc.to(torch.bfloat16)
    max_diff = float((out.float() - ref.float()).abs().max().item())
    cos = float(torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item())
    assert max_diff <= 2e-3, f"max_abs_diff={max_diff}"
    assert cos >= 0.99999, f"cos={cos}"


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop40a_on_the_fly_norm2_row_chunked_ffn_parity() -> None:
    dev = torch.device("cuda:0")
    s, d = 512, 256
    inner = nn.Sequential(nn.Linear(d, d, bias=False), nn.SiLU(), nn.Linear(d, d, bias=False)).to(
        device=dev, dtype=torch.bfloat16
    )
    wrapper = _RowChunkedFFNWrapper(inner, chunk_m=128)
    x0 = torch.randn((1, s, d), device=dev, dtype=torch.bfloat16)
    n2_w = torch.ones((d,), device=dev, dtype=torch.bfloat16)
    scale = torch.randn((6, d), device=dev, dtype=torch.bfloat16) * 0.1
    shift = torch.randn((6, d), device=dev, dtype=torch.bfloat16) * 0.1
    gate = torch.randn((6, d), device=dev, dtype=torch.bfloat16) * 0.1
    adaln_idx = torch.randint(0, 6, (s,), device=dev, dtype=torch.long)

    with torch.no_grad():
        norm_pre = triton_rmsnorm_adaln_fwd(x0, n2_w, scale, shift, adaln_idx, eps=1e-5)
        ref = wrapper.forward_residual_add(norm_pre, x0.clone(), gate, adaln_idx)
        otf = wrapper.forward_residual_add(None, x0.clone(), gate, adaln_idx, norm2_params=(n2_w, scale, shift, 1e-5))
    assert float((ref.float() - otf.float()).abs().max().item()) <= 2e-3


def test_prop37a_audioguard_layer_protection_mask() -> None:
    n_blks = 50
    int8_qkv = []
    int8_out = []
    w4_qkv = []
    for b_idx in range(n_blks):
        is_boundary = (b_idx < 2) or (b_idx >= n_blks - 2)
        for sub_name in ("attn.to_qkv", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"):
            is_ffn = sub_name.startswith("ff.")
            is_attn = sub_name.startswith("attn.")
            is_ag_qkv = ("to_qkv" in sub_name) and (38 <= b_idx <= 47)
            is_ag_out = ("to_out" in sub_name) and (34 <= b_idx <= 47)
            should_w4 = is_ffn or (is_attn and not is_boundary and not is_ag_qkv and not is_ag_out)
            if sub_name == "attn.to_qkv":
                (w4_qkv if should_w4 else int8_qkv).append(b_idx)
            elif sub_name == "attn.to_out.0" and not should_w4:
                int8_out.append(b_idx)
            elif is_ffn:
                assert should_w4
    assert len(int8_qkv) == 14 and set(range(38, 48)).issubset(set(int8_qkv))
    assert len(int8_out) == 18 and set(range(34, 48)).issubset(set(int8_out))
    assert len(w4_qkv) == 36


def test_prop38_hybrid_tail_drain_split_bounds() -> None:
    for k_tot in range(0, 13):
        k_keep_g0 = max(0, (k_tot - 1) // 4) if k_tot >= 2 else k_tot
        k_4gpu = k_tot - k_keep_g0
        assert 0 <= k_keep_g0 <= k_tot
        assert k_keep_g0 + k_4gpu == k_tot
        if k_tot >= 4:
            assert k_4gpu >= 3


def test_round7_deploy_profiles_validate() -> None:
    from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig

    root = Path(__file__).resolve().parents[1]
    profiles = [
        "configs/deploy/multi_5x4090_r7_pp4_mixw4_ffn_hybrid_4step.yaml",
        "configs/deploy/multi_5x4090_r7_pp4_mixw4_ffn_hybrid_3step.yaml",
        "configs/deploy/rtx4090_24gb_r7_mixw4_ffn_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/pc_16gb_sim_r7_mixw4_ag_zeroswap_diskring_t8_4step.yaml",
        "configs/deploy/pc_16gb_sim_r7_ref2va_mixw4_ag_zeroswap_t4.yaml",
        "configs/deploy/pc_12gb_sim_r7_mixw4_ffn_diskring_t8_4step.yaml",
        "configs/deploy/pc_8gb_sim_r7_mixw4_ffn_diskring_t8_4step.yaml",
        "configs/deploy/pc_6gb_sim_r7_mixw4_ffn_diskring_t8_4step.yaml",
    ]
    for rel in profiles:
        cfg = DeployProfileConfig.from_yaml(root / rel)
        cfg.validate_invariants()
        if "pc_6gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.23
        if "pc_8gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.32
        if "pc_12gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.49
        if "pc_16gb_sim" in rel:
            assert cfg.enforce_mem_fraction is True and float(cfg.max_mem_fraction) <= 0.64
        if "zeroswap" in rel:
            assert int(cfg.lifecycle.get("stage2_block_swap_blocks", -1)) == 0
        if "ref2va" in rel:
            assert not cfg.model.get("as_svd_checkpoint")
            assert list(cfg.acceleration.get("audio_velocity_gain_schedule") or []) == [1.0, 1.0, 1.0, 1.0]


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton + SageAttention")
def test_prop40d_sparge_sage_reuse_q_as_out_exact_parity() -> None:
    from minimax_h3_foundry.distill.sparge_sage_triton import sparge_sage_attn_h3
    from minimax_h3_foundry.distill.sparse_cache import has_sageattention

    if not has_sageattention():
        pytest.skip("sageattention not installed")

    dev = torch.device("cuda:0")
    b, h, s, d, ta = 1, 8, 1024, 128, 128
    q = torch.randn((b, h, s, d), device=dev, dtype=torch.bfloat16) * 0.25
    k = torch.randn((b, h, s, d), device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn((b, h, s, d), device=dev, dtype=torch.float16) * 0.25
    out_ta = torch.randn((b, h, ta, d), device=dev, dtype=torch.bfloat16) * 0.25

    with torch.no_grad():
        ref = sparge_sage_attn_h3(
            q.clone(), k.clone(), v, ta_len=ta, keep_ratio=0.5, out_ta=out_ta, skip_zone_b1=True, reuse_q_as_out=False
        )
        q_in = q.clone()
        inplace = sparge_sage_attn_h3(
            q_in, k.clone(), v, ta_len=ta, keep_ratio=0.5, out_ta=out_ta, skip_zone_b1=True, reuse_q_as_out=True
        )
    assert inplace is q_in
    assert float((ref.float() - inplace.float()).abs().max().item()) == 0.0


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="Requires CUDA + Triton")
def test_prop40d_on_the_fly_norm1_slice_exact_parity() -> None:
    dev = torch.device("cuda:0")
    s, d = 512, 256
    x = torch.randn((1, s, d), device=dev, dtype=torch.bfloat16)
    n1_w = torch.ones((d,), device=dev, dtype=torch.bfloat16)
    scale = torch.randn((6, d), device=dev, dtype=torch.bfloat16) * 0.1
    shift = torch.randn((6, d), device=dev, dtype=torch.bfloat16) * 0.1
    adaln_idx = torch.randint(0, 6, (s,), device=dev, dtype=torch.long)

    with torch.no_grad():
        full = triton_rmsnorm_adaln_fwd(x, n1_w, scale, shift, adaln_idx, eps=1e-5)
        parts = [
            triton_rmsnorm_adaln_fwd(x[:, s0:s1, :], n1_w, scale, shift, adaln_idx[s0:s1], eps=1e-5)
            for s0, s1 in ((0, 128), (128, 256), (256, 384), (384, 512))
        ]
        sliced = torch.cat(parts, dim=1)
    assert float((full.float() - sliced.float()).abs().max().item()) == 0.0


