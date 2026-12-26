"""PROP-15 Part A + PROP-20C: `SpargeSage-H3 v2` — Pure-Triton Audio-Exempt Block-Sparse `SageAttention`.

Implements every mandatory Subagent B Gatekeeper fix (`Fix 15-1`, `Fix 15-2`, `Fix 20-6`, `Fix 20-7`, `Fix 20-8`):
- **Zone B1 (`[Text | Audio]` queries)**: Exact dense BF16 SDPA executes BEFORE in-place `smooth_k` (`k -= km`)
  and BEFORE FP8 `V` quantization (`Fix 20-7`), guaranteeing `0.0` drift on audio/text queries.
- **Zone B2 (`[Text | Audio]` keys + local `±1` frame diagonal)**: Hard-pinned using true `ta_len` query offset
  and true tail-block denominator in `K_pool`.
- **Tail OOB Softmax Fix (`Fix 15-1`)**: Masks `qk = tl.where(valid_n[None, :], qk, -1.0e9)` strictly BEFORE
  `tl.max(qk, 1)`.
- **Overflow-Proof Ada FP8 E4M3 PV (`PROP-20C Fix 20-6`)**: On GeForce RTX 4090 (SM89), FP8 `fp16`-acc hits
  `660.6 TFLOPS` (`2.0×` FP16 PV). Scales `p_fp8 = (p * 16.0).to(tl.float8e4nv)` (`[0, 16]`) and smooth-V
  `v_scale = v_amax / 32.0` (`[-32, 32]`) so `64 * 16 * 32 = 32,768 < 65,504` (mathematically guaranteed
  zero FP16 overflow!), storing `V_fp8` directly in `(B, H, D, S)` (`stride_vn = 1`) via a single Triton kernel.
- **CDF Top-P Head-Adaptive Ragged Budget (`PROP-20C Fix 20-8`, opt-in `cdf_tau > 0`)**: Computes
  `softmax(S_pool)` STRICTLY BEFORE pinning Zone B2 + local band, letting local spatial heads exit early
  while global temporal heads retain up to `max_keep_ratio`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _smooth_quant_v_fp8_hdn_kernel(
        V_in,
        V_out,
        V_mean_out,
        V_scale_out,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_oz,
        stride_oh,
        stride_od,
        kv_len,
        H_kv,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Fused smooth-V mean subtraction + per-(head, dim) `[-32, 32]` FP8 quantization -> `(B, H, D, S)`."""
        off_bh = tl.program_id(0).to(tl.int64)
        off_z = off_bh // H_kv
        off_h = off_bh % H_kv
        offs_d = tl.arange(0, HEAD_DIM)
        v_base = V_in + off_z * stride_vz + off_h * stride_vh

        # Pass 1: channel mean across S
        sum_v = tl.zeros([HEAD_DIM], dtype=tl.float32)
        for start_n in range(0, kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_len
            ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            vals = tl.load(ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            sum_v += tl.sum(vals, axis=0)
        mean_v = sum_v / kv_len
        tl.store(V_mean_out + off_bh * HEAD_DIM + offs_d, mean_v)

        # Pass 2: channel amax of centered V
        amax_v = tl.zeros([HEAD_DIM], dtype=tl.float32)
        for start_n in range(0, kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_len
            ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            vals = tl.load(ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            centered = tl.where(mask_n[:, None], vals - mean_v[None, :], 0.0)
            amax_v = tl.maximum(amax_v, tl.max(tl.abs(centered), axis=0))
        # Fix 20-6: scale to [-32, 32] so 64 * 16 * 32 = 32,768 < 65,504 (zero FP16 accumulator overflow!)
        v_scale = tl.maximum(amax_v / 32.0, 1e-6)
        inv_scale = 1.0 / v_scale
        tl.store(V_scale_out + off_bh * HEAD_DIM + offs_d, v_scale)

        # Pass 3: quantize & write transposed `(B, H, D, S)` with `stride_vn == 1`
        o_base = V_out + off_z * stride_oz + off_h * stride_oh
        for start_n in range(0, kv_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_len
            ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            vals = tl.load(ptrs, mask=mask_n[:, None], other=0.0).to(tl.float32)
            q = (vals - mean_v[None, :]) * inv_scale[None, :]
            q = tl.minimum(tl.maximum(q, -32.0), 32.0).to(tl.float8e4nv)
            q_t = tl.trans(q)  # (HEAD_DIM, BLOCK_N)
            o_ptrs = o_base + offs_d[:, None] * stride_od + offs_n[None, :]
            tl.store(o_ptrs, q_t, mask=mask_n[None, :])

    @triton.jit
    def _sparge_sage_fwd_inner(
        acc,
        l_i,
        m_i,
        q,
        q_scale,
        kv_len,
        K_base,
        K_scale_base,
        V_base,
        KV_IDX_ptr,
        stride_kn,
        stride_vn,
        keep_k,
        BLOCK_M: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        offs_n: tl.constexpr,
        offs_k: tl.constexpr,
    ):
        for idx in range(0, keep_k):
            blk_n = tl.load(KV_IDX_ptr + idx).to(tl.int64)
            start_n = blk_n * BLOCK_N
            valid_n = (start_n + offs_n) < kv_len

            k_ptrs = K_base + (start_n + offs_n[None, :]) * stride_kn + offs_k[:, None]
            k = tl.load(k_ptrs, mask=valid_n[None, :], other=0)
            k_scale = tl.load(K_scale_base + blk_n)

            qk = tl.dot(q, k).to(tl.float32) * q_scale * k_scale
            qk = tl.where(valid_n[None, :], qk, -1.0e9)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            p = tl.where(valid_n[None, :], p, 0.0)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]

            v_ptrs = V_base + (start_n + offs_n[:, None]) * stride_vn + offs_k[None, :]
            v = tl.load(v_ptrs, mask=valid_n[:, None], other=0.0)
            p_f16 = p.to(tl.float16)
            acc += tl.dot(p_f16, v, out_dtype=tl.float16)
            m_i = m_ij
        return acc, l_i

    @triton.jit
    def _sparge_sage_fwd(
        Q,
        K,
        V,
        Q_scale,
        K_scale,
        KV_IDX,
        KV_CNT,
        Out,
        stride_qz,
        stride_qh,
        stride_qn,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_oz,
        stride_oh,
        stride_on,
        stride_iz,
        stride_ih,
        stride_im,
        stride_cz,
        stride_ch,
        qo_len,
        kv_len,
        keep_k,
        USE_RAGGED: tl.constexpr,
        H: tl.constexpr,
        num_kv_groups: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        start_m = tl.program_id(0).to(tl.int64)
        off_h = tl.program_id(1).to(tl.int64)
        off_z = tl.program_id(2).to(tl.int64)

        num_q_blk = tl.cdiv(qo_len, BLOCK_M)
        num_k_blk = tl.cdiv(kv_len, BLOCK_N)
        q_scale_offset = (off_z * H + off_h) * num_q_blk
        k_scale_offset = (off_z * (H // num_kv_groups) + off_h // num_kv_groups) * num_k_blk

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)

        Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
        Q_scale_ptr = Q_scale + q_scale_offset + start_m
        K_base = K + (off_z * stride_kz + (off_h // num_kv_groups) * stride_kh)
        K_scale_base = K_scale + k_scale_offset
        V_base = V + (off_z * stride_vz + (off_h // num_kv_groups) * stride_vh)
        KV_IDX_ptr = KV_IDX + off_z * stride_iz + off_h * stride_ih + start_m * stride_im
        O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]

        eff_keep = tl.load(KV_CNT + off_z * stride_cz + off_h * stride_ch + start_m).to(tl.int32) if USE_RAGGED else keep_k

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
        q_scale = tl.load(Q_scale_ptr)
        acc, l_i = _sparge_sage_fwd_inner(
            acc,
            l_i,
            m_i,
            q,
            q_scale,
            kv_len,
            K_base,
            K_scale_base,
            V_base,
            KV_IDX_ptr,
            stride_kn,
            stride_vn,
            eff_keep,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            offs_n,
            offs_k,
        )
        acc = acc / l_i[:, None]
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)

    @triton.jit
    def _sparge_sage_fp8pv_fwd(
        Q,
        K,
        V_fp8,
        V_mean,
        V_scale,
        Q_scale,
        K_scale,
        KV_IDX,
        KV_CNT,
        Out,
        stride_qz,
        stride_qh,
        stride_qn,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_vz,
        stride_vh,
        stride_vd,
        stride_oz,
        stride_oh,
        stride_on,
        stride_iz,
        stride_ih,
        stride_im,
        stride_cz,
        stride_ch,
        qo_len,
        kv_len,
        keep_k,
        USE_RAGGED: tl.constexpr,
        H: tl.constexpr,
        num_kv_groups: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """PROP-20C (Fix 20-6): Overflow-proof Ada FP8 E4M3 PV (`660.6 TFLOPS` `fp16`-acc) + smooth-V epilogue."""
        start_m = tl.program_id(0).to(tl.int64)
        off_h = tl.program_id(1).to(tl.int64)
        off_z = tl.program_id(2).to(tl.int64)
        off_kv_h = off_h // num_kv_groups
        h_kv = H // num_kv_groups

        num_q_blk = tl.cdiv(qo_len, BLOCK_M)
        num_k_blk = tl.cdiv(kv_len, BLOCK_N)
        q_scale_offset = (off_z * H + off_h) * num_q_blk
        k_scale_offset = (off_z * h_kv + off_kv_h) * num_k_blk
        v_stat_offset = (off_z * h_kv + off_kv_h) * HEAD_DIM

        offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, HEAD_DIM)

        Q_ptrs = Q + (off_z * stride_qz + off_h * stride_qh) + offs_m[:, None] * stride_qn + offs_k[None, :]
        Q_scale_ptr = Q_scale + q_scale_offset + start_m
        K_base = K + (off_z * stride_kz + off_kv_h * stride_kh)
        K_scale_base = K_scale + k_scale_offset
        V_base = V_fp8 + (off_z * stride_vz + off_kv_h * stride_vh)
        KV_IDX_ptr = KV_IDX + off_z * stride_iz + off_h * stride_ih + start_m * stride_im
        O_block_ptr = Out + (off_z * stride_oz + off_h * stride_oh) + offs_m[:, None] * stride_on + offs_k[None, :]

        eff_keep = tl.load(KV_CNT + off_z * stride_cz + off_h * stride_ch + start_m).to(tl.int32) if USE_RAGGED else keep_k

        m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        q = tl.load(Q_ptrs, mask=offs_m[:, None] < qo_len, other=0)
        q_scale = tl.load(Q_scale_ptr)

        for idx in range(0, eff_keep):
            blk_n = tl.load(KV_IDX_ptr + idx).to(tl.int64)
            start_n = blk_n * BLOCK_N
            valid_n = (start_n + offs_n) < kv_len

            k_ptrs = K_base + (start_n + offs_n[None, :]) * stride_kn + offs_k[:, None]
            k = tl.load(k_ptrs, mask=valid_n[None, :], other=0)
            k_scale = tl.load(K_scale_base + blk_n)

            qk = tl.dot(q, k).to(tl.float32) * q_scale * k_scale
            qk = tl.where(valid_n[None, :], qk, -1.0e9)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]
            p = tl.math.exp2(qk)
            p = tl.where(valid_n[None, :], p, 0.0)
            l_ij = tl.sum(p, 1)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, None]

            # V_fp8 is stored transposed `(B, H, D, S)` -> `stride_vn == 1`; load `(D, BLOCK_N)` and transpose
            v_ptrs = V_base + offs_k[:, None] * stride_vd + (start_n + offs_n[None, :])
            v_dn = tl.load(v_ptrs, mask=valid_n[None, :], other=0.0)
            p_fp8 = (p * 16.0).to(tl.float8e4nv)
            acc += tl.dot(p_fp8, tl.trans(v_dn), out_dtype=tl.float16).to(tl.float32)
            m_i = m_ij

        v_sc = tl.load(V_scale + v_stat_offset + offs_k).to(tl.float32)
        v_mn = tl.load(V_mean + v_stat_offset + offs_k).to(tl.float32)
        acc = (acc / l_i[:, None]) * (v_sc[None, :] * (1.0 / 16.0)) + v_mn[None, :]
        tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=offs_m[:, None] < qo_len)

    @triton.jit
    def _fused_smooth_k_per_block_int8_kernel(
        K_ptr,
        KM_ptr,
        K_int8_ptr,
        K_scale_ptr,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_kmz,
        stride_kmh,
        stride_oz,
        stride_oh,
        stride_on,
        stride_sz,
        stride_sh,
        L,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        PAD_TO_BLOCK: tl.constexpr = False,
    ):
        """PROP-42A (Fix 42-1): Single-pass `(K - km)` + per-block INT8 quant (4× less HBM, exact OOB masking!)."""
        blk_n = tl.program_id(0).to(tl.int64)
        off_h = tl.program_id(1).to(tl.int64)
        off_z = tl.program_id(2).to(tl.int64)

        offs_n = blk_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_n = offs_n[:, None] < L

        km = tl.load(KM_ptr + off_z * stride_kmz + off_h * stride_kmh + offs_d).to(tl.float32)
        k_ptrs = K_ptr + off_z * stride_kz + off_h * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :]
        x = tl.load(k_ptrs, mask=mask_n, other=0.0).to(tl.float32)
        # Fix 42-1: Mask AFTER subtracting km so OOB tail lanes stay 0.0 and never poison k_scale!
        x = tl.where(mask_n, x - km[None, :], 0.0)
        scale = tl.maximum(tl.max(tl.abs(x)) / 127.0, 1e-12)
        x_q = x / scale
        x_q = x_q + 0.5 * tl.where(x_q >= 0.0, 1.0, -1.0)
        k_i8 = tl.clamp(x_q, -127.0, 127.0).to(tl.int8)

        o_ptrs = K_int8_ptr + off_z * stride_oz + off_h * stride_oh + offs_n[:, None] * stride_on + offs_d[None, :]
        if PAD_TO_BLOCK:
            tl.store(o_ptrs, tl.where(mask_n, k_i8, 0))
        else:
            tl.store(o_ptrs, k_i8, mask=mask_n)
        tl.store(K_scale_ptr + off_z * stride_sz + off_h * stride_sh + blk_n, scale)

    @triton.jit
    def _q_per_block_int8_scaled_kernel(
        Q_ptr,
        Q_int8_ptr,
        Q_scale_ptr,
        Q_pool_ptr,
        stride_qz,
        stride_qh,
        stride_qn,
        stride_oz,
        stride_oh,
        stride_on,
        stride_sz,
        stride_sh,
        stride_pz,
        stride_ph,
        stride_pn,
        L,
        sm_scale_log2,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        PAD_TO_BLOCK: tl.constexpr = False,
        SAVE_POOL: tl.constexpr = False,
    ):
        """Matches `sageattention.quant_per_block` exact `sm_scale * log2(e)` per-block INT8 Q quant + optional fused Q_pool (Fix 70-3)."""
        blk_m = tl.program_id(0).to(tl.int64)
        off_h = tl.program_id(1).to(tl.int64)
        off_z = tl.program_id(2).to(tl.int64)

        offs_m = blk_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m[:, None] < L

        q_ptrs = Q_ptr + off_z * stride_qz + off_h * stride_qh + offs_m[:, None] * stride_qn + offs_d[None, :]
        x_raw = tl.load(q_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        if SAVE_POOL:
            cnt = tl.minimum(L - blk_m * BLOCK_M, BLOCK_M).to(tl.float32)
            cnt = tl.maximum(cnt, 1.0)
            q_mean = (tl.sum(x_raw, axis=0) / cnt).to(tl.float16)
            tl.store(Q_pool_ptr + off_z * stride_pz + off_h * stride_ph + blk_m * stride_pn + offs_d, q_mean)
        x = x_raw * sm_scale_log2
        scale = tl.maximum(tl.max(tl.abs(x)) / 127.0, 1e-12)
        x_q = x / scale
        x_q = x_q + 0.5 * tl.where(x_q >= 0.0, 1.0, -1.0)
        q_i8 = tl.clamp(x_q, -127.0, 127.0).to(tl.int8)

        o_ptrs = Q_int8_ptr + off_z * stride_oz + off_h * stride_oh + offs_m[:, None] * stride_on + offs_d[None, :]
        if PAD_TO_BLOCK:
            tl.store(o_ptrs, tl.where(mask_m, q_i8, 0))
        else:
            tl.store(o_ptrs, q_i8, mask=mask_m)
        tl.store(Q_scale_ptr + off_z * stride_sz + off_h * stride_sh + blk_m, scale)


_LOCAL_MASK_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _get_cached_local_mask(
    n_q_blk: int,
    n_k_blk: int,
    n_ta_blk: int,
    ta_len: int,
    local_band_blocks: int,
    rows_per_frame: int,
    pin_temporal_neighbors: bool,
    block_m: int,
    block_n: int,
    device: torch.device,
) -> torch.Tensor:
    """PROP-42A (Fix 42-1): Cache static `(n_q_blk, n_k_blk)` local+temporal mask across all 200 block calls."""
    key = (
        n_q_blk,
        n_k_blk,
        n_ta_blk,
        ta_len,
        local_band_blocks,
        rows_per_frame,
        bool(pin_temporal_neighbors),
        block_m,
        block_n,
        str(device),
    )
    cached = _LOCAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    q_idx = torch.arange(n_q_blk, device=device)
    k_idx = torch.arange(n_k_blk, device=device)
    eff_local = min(local_band_blocks, 2) if (pin_temporal_neighbors and rows_per_frame > 0) else local_band_blocks
    q_tok_lo = ta_len + q_idx * block_m
    q_tok_hi = ta_len + (q_idx + 1) * block_m
    k_lo = (q_tok_lo // block_n - eff_local).clamp(min=0)
    k_hi = ((q_tok_hi + block_n - 1) // block_n + eff_local).clamp(max=n_k_blk)
    local_mask = (k_idx.unsqueeze(0) >= k_lo.unsqueeze(1)) & (k_idx.unsqueeze(0) < k_hi.unsqueeze(1))
    if pin_temporal_neighbors and rows_per_frame > 0:
        rpf = int(rows_per_frame)
        for shift in (-rpf, rpf):
            t_lo = ((q_tok_lo + shift) // block_n - 1).clamp(min=n_ta_blk, max=n_k_blk)
            t_hi = (((q_tok_hi + shift) + block_n - 1) // block_n + 1).clamp(min=n_ta_blk, max=n_k_blk)
            local_mask = local_mask | (
                (k_idx.unsqueeze(0) >= t_lo.unsqueeze(1)) & (k_idx.unsqueeze(0) < t_hi.unsqueeze(1))
            )
    if len(_LOCAL_MASK_CACHE) >= 32:
        _LOCAL_MASK_CACHE.clear()
    _LOCAL_MASK_CACHE[key] = local_mask
    return local_mask


def quant_q_per_block_int8_with_pool(
    q_vid: torch.Tensor,
    *,
    sm_scale: float | None = None,
    block_m: int = 128,
    pad_to_block: bool = False,
    return_pool: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """PROP-70 (Fix 70-3): Single-pass `Q` per-block INT8 quant + fused `q_pool` FP16 (-516 MiB HBM read!)."""
    b, h_qo, qo_len, d = q_vid.shape
    n_q_blk = (qo_len + block_m - 1) // block_m
    scale_eff = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(d)))
    sm_scale_log2 = scale_eff * 1.4426950408889634
    q_rows = n_q_blk * block_m if pad_to_block else qo_len
    q_int8 = torch.empty((b, h_qo, q_rows, d), dtype=torch.int8, device=q_vid.device)
    q_scale = torch.empty((b, h_qo, n_q_blk), dtype=torch.float32, device=q_vid.device)
    q_pool = torch.empty((b, h_qo, n_q_blk, d), dtype=torch.float16, device=q_vid.device) if return_pool else None
    p_ptr = q_pool if q_pool is not None else q_scale
    _q_per_block_int8_scaled_kernel[(n_q_blk, h_qo, b)](
        q_vid,
        q_int8,
        q_scale,
        p_ptr,
        q_vid.stride(0),
        q_vid.stride(1),
        q_vid.stride(2),
        q_int8.stride(0),
        q_int8.stride(1),
        q_int8.stride(2),
        q_scale.stride(0),
        q_scale.stride(1),
        q_pool.stride(0) if q_pool is not None else 0,
        q_pool.stride(1) if q_pool is not None else 0,
        q_pool.stride(2) if q_pool is not None else 0,
        qo_len,
        sm_scale_log2,
        HEAD_DIM=d,
        BLOCK_M=block_m,
        PAD_TO_BLOCK=pad_to_block,
        SAVE_POOL=return_pool,
        num_warps=4,
    )
    return q_int8, q_scale, q_pool


def quant_smooth_k_per_block_int8(
    k_hnd: torch.Tensor,
    km: torch.Tensor | None,
    *,
    block_n: int = 64,
    pad_to_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass fused `(K - km)` per-block INT8 quant (zero `k_hnd` mutation)."""
    b, h_kv, kv_len, d = k_hnd.shape
    n_k_blk = (kv_len + block_n - 1) // block_n
    k_rows = n_k_blk * block_n if pad_to_block else kv_len
    k_int8 = torch.empty((b, h_kv, k_rows, d), dtype=torch.int8, device=k_hnd.device)
    k_scale = torch.empty((b, h_kv, n_k_blk), dtype=torch.float32, device=k_hnd.device)
    km_use = (
        km.squeeze(2).contiguous()
        if km is not None
        else torch.zeros((b, h_kv, d), dtype=torch.float32, device=k_hnd.device)
    )
    _fused_smooth_k_per_block_int8_kernel[(n_k_blk, h_kv, b)](
        k_hnd,
        km_use,
        k_int8,
        k_scale,
        k_hnd.stride(0),
        k_hnd.stride(1),
        k_hnd.stride(2),
        km_use.stride(0),
        km_use.stride(1),
        k_int8.stride(0),
        k_int8.stride(1),
        k_int8.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        kv_len,
        HEAD_DIM=d,
        BLOCK_N=block_n,
        PAD_TO_BLOCK=pad_to_block,
        num_warps=4,
    )
    return k_int8, k_scale


def fused_smooth_k_per_block_int8(
    q_vid: torch.Tensor,
    k_hnd: torch.Tensor,
    km: torch.Tensor | None,
    *,
    sm_scale: float | None = None,
    block_m: int = 128,
    block_n: int = 64,
    pad_to_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-42A (Fix 42-1): Single-pass `Q` INT8 + fused `(K - km)` INT8 quant (zero `k_hnd` mutation, 4× less HBM!)."""
    q_int8, q_scale, _ = quant_q_per_block_int8_with_pool(
        q_vid, sm_scale=sm_scale, block_m=block_m, pad_to_block=pad_to_block, return_pool=False
    )
    k_int8, k_scale = quant_smooth_k_per_block_int8(
        k_hnd, km, block_n=block_n, pad_to_block=pad_to_block
    )
    return q_int8, q_scale, k_int8, k_scale


def smooth_quant_v_fp8_hdn(v_hnd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused smooth-V quantization from `(B, H, S, D)` -> transposed `(B, H, D, S)` `float8_e4m3fn` + `(v_mean, v_scale)`."""
    b, h_kv, kv_len, head_dim = v_hnd.shape
    v_fp8 = torch.empty((b, h_kv, head_dim, kv_len), dtype=torch.float8_e4m3fn, device=v_hnd.device)
    v_mean = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v_hnd.device)
    v_scale = torch.empty((b, h_kv, head_dim), dtype=torch.float32, device=v_hnd.device)
    _smooth_quant_v_fp8_hdn_kernel[(b * h_kv,)](
        v_hnd,
        v_fp8,
        v_mean,
        v_scale,
        v_hnd.stride(0),
        v_hnd.stride(1),
        v_hnd.stride(2),
        v_hnd.stride(3),
        v_fp8.stride(0),
        v_fp8.stride(1),
        v_fp8.stride(2),
        kv_len,
        h_kv,
        HEAD_DIM=head_dim,
        BLOCK_N=64,
        num_warps=4,
    )
    return v_fp8, v_mean, v_scale


def _mean_pool_blocks_hnd(x_hnd: torch.Tensor, block_size: int) -> torch.Tensor:
    """Mean-pool `(B, H, S, D)` into `(B, H, ceil(S/B_sz), D)` using exact tail length (Fix 15-1)."""
    b, h, s, d = x_hnd.shape
    n_blk = (s + block_size - 1) // block_size
    rem = s % block_size
    if rem == 0:
        return x_hnd.reshape(b, h, n_blk, block_size, d).mean(dim=3)
    full_s = (n_blk - 1) * block_size
    out = x_hnd.new_empty((b, h, n_blk, d))
    if full_s > 0:
        out[:, :, :-1, :] = x_hnd[:, :, :full_s, :].reshape(b, h, n_blk - 1, block_size, d).mean(dim=3)
    out[:, :, -1, :] = x_hnd[:, :, full_s:, :].mean(dim=2)
    return out


def build_sparge_kv_indices(
    q_vid_hnd: torch.Tensor,
    k_all_hnd: torch.Tensor,
    *,
    ta_len: int,
    keep_ratio: float = 0.45,
    local_band_blocks: int = 4,
    rows_per_frame: int = 0,
    pin_temporal_neighbors: bool = False,
    block_m: int = 128,
    block_n: int = 64,
    sm_scale: float | None = None,
    cdf_tau: float = 0.0,
    cdf_min_ratio: float = 0.14,
    cdf_max_ratio: float = 0.55,
    q_pool_precomputed: torch.Tensor | None = None,
    k_pool_precomputed: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `(kv_indices, kv_counts)` with hard-pinned `[Text|Audio]` + local band (and optional `t ± 1` frame pin)."""
    b, h, n_vid, d = q_vid_hnd.shape
    kv_len = int(k_all_hnd.shape[2])
    n_q_blk = (n_vid + block_m - 1) // block_m
    n_k_blk = (kv_len + block_n - 1) // block_n
    n_ta_blk = (ta_len + block_n - 1) // block_n if ta_len > 0 else 0

    extra_temporal = 8 if (pin_temporal_neighbors and rows_per_frame > 0) else 0
    min_pinned = min(n_k_blk, n_ta_blk + 2 * local_band_blocks + 3 + extra_temporal)

    if cdf_tau > 0.0:
        min_keep = max(min_pinned, min(n_k_blk, int(round(cdf_min_ratio * n_k_blk))))
        max_keep = max(min_keep, min(n_k_blk, int(round(cdf_max_ratio * n_k_blk))))
    else:
        keep_k = max(min_pinned, min(n_k_blk, int(round(keep_ratio * n_k_blk))))
        if keep_k >= n_k_blk:
            full = (
                torch.arange(n_k_blk, device=q_vid_hnd.device, dtype=torch.int32)
                .view(1, 1, 1, n_k_blk)
                .expand(b, h, n_q_blk, n_k_blk)
                .contiguous()
            )
            return full, None
        max_keep = keep_k
        min_keep = keep_k

    q_pool = (
        q_pool_precomputed.to(torch.float16)
        if q_pool_precomputed is not None
        else _mean_pool_blocks_hnd(q_vid_hnd, block_m).to(torch.float16)
    )
    k_pool = (
        k_pool_precomputed.to(torch.float16)
        if k_pool_precomputed is not None
        else _mean_pool_blocks_hnd(k_all_hnd, block_n).to(torch.float16)
    )
    scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(float(d)))
    scores = torch.matmul(q_pool, k_pool.transpose(-2, -1)) * scale  # (B, H, n_q_blk, n_k_blk) fp16

    kv_counts: torch.Tensor | None = None
    if cdf_tau > 0.0:
        # Fix 20-8: Compute raw softmax mass STRICTLY BEFORE pinning Zone B2 / local band to 1e4!
        probs = torch.softmax(scores.float(), dim=-1)
        probs_sorted, _ = torch.sort(probs, dim=-1, descending=True)
        cdf = torch.cumsum(probs_sorted, dim=-1)
        # Count blocks needed to reach cdf_tau (+1 for inclusive threshold)
        raw_cnt = (cdf < float(cdf_tau)).sum(dim=-1) + 1
        kv_counts = raw_cnt.clamp(min=min_keep, max=max_keep).to(torch.int32).contiguous()
        del probs, probs_sorted, cdf, raw_cnt

    # Hard-pin Zone B2: all [Text | Audio] KV blocks
    if n_ta_blk > 0:
        scores[:, :, :, :n_ta_blk] = 1.0e4

    # Hard-pin self + local spatiotemporal band + PROP-25A t±1 frame pins via cached static mask (Fix 42-1)
    local_mask = _get_cached_local_mask(
        n_q_blk,
        n_k_blk,
        n_ta_blk,
        ta_len,
        local_band_blocks,
        rows_per_frame,
        pin_temporal_neighbors,
        block_m,
        block_n,
        q_vid_hnd.device,
    )
    scores.masked_fill_(local_mask.unsqueeze(0).unsqueeze(0), 1.0e4)

    # Sorted=True when cdf_tau > 0 so ragged prefix [0 : kv_counts[b,h,q]] contains pinned + top-P blocks!
    topk_idx = (
        torch.topk(scores, k=max_keep, dim=-1, largest=True, sorted=(cdf_tau > 0.0))
        .indices.to(torch.int32)
        .contiguous()
    )
    del scores, q_pool, k_pool
    return topk_idx, kv_counts


def sparge_sage_attn_h3(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    ta_len: int,
    keep_ratio: float = 0.45,
    local_band_blocks: int = 4,
    rows_per_frame: int = 0,
    pin_temporal_neighbors: bool = False,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    use_fp8_pv: bool = False,
    cdf_tau: float = 0.0,
    out_buf: torch.Tensor | None = None,
    out_ta: torch.Tensor | None = None,
    skip_zone_b1: bool = False,
    reuse_q_as_out: bool = False,
    free_v_after_quant: bool = False,
    use_sm89_cuda: bool = True,
) -> torch.Tensor:
    """Audio-exempt pure-Triton block-sparse `SageAttention` over HND `(B, H, S, D)`.

    1. Runs exact dense BF16 SDPA on `[Text | Audio]` prefix `q[:, :, :ta_len]` BEFORE `smooth_k` (`k -= km`)
       and BEFORE FP8 `V` quantization (`Fix 15-2` / `Fix 20-7`).
    2. Runs `INT8 QK + (FP8 E4M3 or FP16) PV` block-sparse Triton attention on video queries `q[:, :, ta_len:]`
       with hard-pinned `[Text | Audio]` keys + local diagonal band, writing directly into `out[:, :, ta_len:]`.
    3. When `reuse_q_as_out=True` and `out_buf is None`, aliases `out = q_hnd` AFTER `per_block_int8(q_vid)` finishes
       (`q_hnd` is dead once quantized to `q_int8`), eliminating the entire `516.6 MiB` output buffer allocation!
    """
    from sageattention.quant_per_block import per_block_int8

    orig_dtype = q_hnd.dtype
    b, h_qo, s_tot, head_dim = q_hnd.shape
    _, h_kv, kv_len, _ = k_hnd.shape
    assert head_dim in (64, 128), f"SpargeSage-H3 expects head_dim in (64, 128), got {head_dim}"

    use_q_inplace = bool(reuse_q_as_out) and (out_buf is None)
    out: torch.Tensor | None = None
    ta_res = out_ta
    if not use_q_inplace:
        out = out_buf if out_buf is not None else q_hnd.new_empty(q_hnd.shape)
        if ta_len > 0:
            if ta_res is not None:
                out[:, :, :ta_len] = ta_res
            elif not skip_zone_b1:
                out[:, :, :ta_len] = F.scaled_dot_product_attention(
                    q_hnd[:, :, :ta_len], k_hnd, v_hnd, is_causal=False
                )
        if ta_len >= s_tot:
            return out
    else:
        if ta_len > 0 and ta_res is None and not skip_zone_b1:
            ta_res = F.scaled_dot_product_attention(
                q_hnd[:, :, :ta_len], k_hnd, v_hnd, is_causal=False
            )
        if ta_len >= s_tot:
            if ta_res is not None:
                q_hnd[:, :, :ta_len] = ta_res
            return q_hnd

    q_vid = q_hnd[:, :, ta_len:]

    # PROP-65A + PROP-70 (Fix 65-2 / Fix 70-3): Check SM89 CUDA availability upfront so we quantize V -> free v_hnd
    # FIRST (-516 MiB), then fuse `q_int8 + q_pool` in ONE HBM pass (eliminating second 516 MiB Q read)!
    can_use_sm89 = False
    if (
        use_sm89_cuda
        and HAS_TRITON
        and q_vid.is_cuda
        and head_dim == 128
        and orig_dtype in (torch.bfloat16, torch.float16)
    ):
        from minimax_h3_foundry.distill.sparge_sage_sm89 import (
            is_sparge_sage_sm89_available,
            launch_sparge_sage_sm89_fwd,
            smooth_quant_v_fp8_blk64_perm16,
        )

        can_use_sm89 = is_sparge_sage_sm89_available(q_vid.device)

    if can_use_sm89:
        # 1. Quantize V -> V_fp8 (258 MiB) FIRST, then free dead v_hnd (-516 MiB) BEFORE Q/K INT8 quant!
        v_fp8_blk, v_mean, v_scale = smooth_quant_v_fp8_blk64_perm16(v_hnd)
        if (
            free_v_after_quant
            and v_hnd.storage_offset() == 0
            and v_hnd.is_contiguous()
            and v_hnd.untyped_storage().nbytes() == v_hnd.numel() * v_hnd.element_size()
        ):
            v_hnd.untyped_storage().resize_(0)
        # 2. Single-pass fused Q INT8 + Q_pool FP16 (zero duplicate 516 MiB Q read!)
        q_int8, q_scale, q_pool = quant_q_per_block_int8_with_pool(
            q_vid, sm_scale=sm_scale, block_m=128, pad_to_block=True, return_pool=True
        )
        # 3. K mean-pool -> exact km -> routing -> K INT8 quant
        k_pool_raw = _mean_pool_blocks_hnd(k_hnd, 64)
        km: torch.Tensor | None = None
        if smooth_k:
            rem = kv_len % 64
            if rem == 0:
                km = k_pool_raw.float().mean(dim=2, keepdim=True)
            else:
                km = (
                    k_pool_raw[:, :, :-1].float().sum(dim=2, keepdim=True) * 64.0
                    + k_pool_raw[:, :, -1:].float() * float(rem)
                ) / float(kv_len)
            k_pool_sm = (k_pool_raw.float() - km).to(torch.float16)
        else:
            k_pool_sm = k_pool_raw.to(torch.float16)
        del k_pool_raw

        kv_indices, kv_counts = build_sparge_kv_indices(
            q_vid,
            k_hnd,
            ta_len=ta_len,
            keep_ratio=keep_ratio,
            local_band_blocks=local_band_blocks,
            rows_per_frame=rows_per_frame,
            pin_temporal_neighbors=pin_temporal_neighbors,
            sm_scale=sm_scale,
            cdf_tau=cdf_tau,
            q_pool_precomputed=q_pool,
            k_pool_precomputed=k_pool_sm,
        )
        del q_pool, k_pool_sm
        k_int8, k_scale = quant_smooth_k_per_block_int8(k_hnd, km, block_n=64, pad_to_block=True)

        if use_q_inplace:
            out = q_hnd
            if ta_len > 0 and ta_res is not None:
                out[:, :, :ta_len] = ta_res
        assert out is not None
        o_vid = out[:, :, ta_len:]
        qo_len = int(q_vid.shape[2])
        launch_sparge_sage_sm89_fwd(
            q_int8,
            k_int8,
            v_fp8_blk,
            v_mean,
            v_scale,
            q_scale,
            k_scale,
            kv_indices,
            kv_counts,
            o_vid,
            qo_len=qo_len,
            kv_len=kv_len,
        )
        del v_fp8_blk, v_mean, v_scale, q_int8, q_scale, k_int8, k_scale, kv_indices
        if kv_counts is not None:
            del kv_counts
        return out if out.dtype == orig_dtype else out.to(orig_dtype)

    # Fallback Triton path: fuse Q INT8 + Q_pool on CUDA as well!
    k_pool_raw = _mean_pool_blocks_hnd(k_hnd, 64)
    km = None
    if smooth_k:
        rem = kv_len % 64
        if rem == 0:
            km = k_pool_raw.float().mean(dim=2, keepdim=True)
        else:
            km = (
                k_pool_raw[:, :, :-1].float().sum(dim=2, keepdim=True) * 64.0
                + k_pool_raw[:, :, -1:].float() * float(rem)
            ) / float(kv_len)
        k_pool_sm = (k_pool_raw.float() - km).to(torch.float16)
    else:
        k_pool_sm = k_pool_raw.to(torch.float16)
    del k_pool_raw

    q_pool_fb: torch.Tensor | None = None
    if HAS_TRITON and q_vid.is_cuda:
        q_int8, q_scale, q_pool_fb = quant_q_per_block_int8_with_pool(
            q_vid, sm_scale=sm_scale, block_m=128, pad_to_block=False, return_pool=True
        )
        k_int8, k_scale = quant_smooth_k_per_block_int8(k_hnd, km, block_n=64, pad_to_block=False)
    else:
        k_work = (k_hnd - km.to(k_hnd.dtype)) if km is not None else k_hnd
        q_int8, q_scale, k_int8, k_scale = per_block_int8(
            q_vid, k_work, sm_scale=sm_scale, tensor_layout="HND"
        )

    kv_indices, kv_counts = build_sparge_kv_indices(
        q_vid,
        k_hnd,
        ta_len=ta_len,
        keep_ratio=keep_ratio,
        local_band_blocks=local_band_blocks,
        rows_per_frame=rows_per_frame,
        pin_temporal_neighbors=pin_temporal_neighbors,
        sm_scale=sm_scale,
        cdf_tau=cdf_tau,
        q_pool_precomputed=q_pool_fb,
        k_pool_precomputed=k_pool_sm,
    )
    del k_pool_sm
    if q_pool_fb is not None:
        del q_pool_fb
    keep_k = int(kv_indices.shape[-1])
    use_ragged = kv_counts is not None
    cnt_ptr = kv_counts if kv_counts is not None else kv_indices
    cnt_sz = kv_counts.stride(0) if kv_counts is not None else 0
    cnt_sh = kv_counts.stride(1) if kv_counts is not None else 0

    if use_q_inplace:
        # `q_hnd` is 100% dead now that `q_int8` holds quantized queries; reuse `q_hnd` in-place (-516.6 MiB!).
        out = q_hnd
        if ta_len > 0 and ta_res is not None:
            out[:, :, :ta_len] = ta_res
    assert out is not None
    o_vid = out[:, :, ta_len:]
    block_m, block_n = 128, 64
    qo_len = int(q_vid.shape[2])
    num_kv_groups = h_qo // h_kv
    grid = (triton.cdiv(qo_len, block_m), h_qo, b)

    if use_fp8_pv:
        v_fp8, v_mean, v_scale = smooth_quant_v_fp8_hdn(v_hnd)
        _sparge_sage_fp8pv_fwd[grid](
            q_int8,
            k_int8,
            v_fp8,
            v_mean,
            v_scale,
            q_scale,
            k_scale,
            kv_indices,
            cnt_ptr,
            o_vid,
            q_int8.stride(0),
            q_int8.stride(1),
            q_int8.stride(2),
            k_int8.stride(0),
            k_int8.stride(1),
            k_int8.stride(2),
            v_fp8.stride(0),
            v_fp8.stride(1),
            v_fp8.stride(2),
            o_vid.stride(0),
            o_vid.stride(1),
            o_vid.stride(2),
            kv_indices.stride(0),
            kv_indices.stride(1),
            kv_indices.stride(2),
            cnt_sz,
            cnt_sh,
            qo_len,
            kv_len,
            keep_k,
            USE_RAGGED=use_ragged,
            H=h_qo,
            num_kv_groups=num_kv_groups,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4 if head_dim == 64 else 8,
            num_stages=3,
        )
        del v_fp8, v_mean, v_scale
    else:
        v_f16 = v_hnd.to(torch.float16) if v_hnd.dtype != torch.float16 else v_hnd
        _sparge_sage_fwd[grid](
            q_int8,
            k_int8,
            v_f16,
            q_scale,
            k_scale,
            kv_indices,
            cnt_ptr,
            o_vid,
            q_int8.stride(0),
            q_int8.stride(1),
            q_int8.stride(2),
            k_int8.stride(0),
            k_int8.stride(1),
            k_int8.stride(2),
            v_f16.stride(0),
            v_f16.stride(1),
            v_f16.stride(2),
            o_vid.stride(0),
            o_vid.stride(1),
            o_vid.stride(2),
            kv_indices.stride(0),
            kv_indices.stride(1),
            kv_indices.stride(2),
            cnt_sz,
            cnt_sh,
            qo_len,
            kv_len,
            keep_k,
            USE_RAGGED=use_ragged,
            H=h_qo,
            num_kv_groups=num_kv_groups,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4 if head_dim == 64 else 8,
            num_stages=3,
        )
        if v_f16 is not v_hnd:
            del v_f16

    del q_int8, q_scale, k_int8, k_scale, kv_indices
    if kv_counts is not None:
        del kv_counts
    return out if out.dtype == orig_dtype else out.to(orig_dtype)
