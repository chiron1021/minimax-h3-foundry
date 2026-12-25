"""PROP-15 Part B & PROP-20A/B: Fused Triton INT8 quant/epilogue, AdaLN+RMSNorm, and SwiGLU+B4-ConvRot kernels.

Includes:
- `triton_dynamic_row_quant_int8` & `triton_int32_rescale_epilogue` (PROP-15 Part B)
- `triton_rmsnorm_adaln_fwd`, `triton_residual_gate_rmsnorm_adaln_fwd`,
  `triton_residual_gate_add_inplace` (PROP-20A, Fix 20-1/20-2: explicit non-contiguous table
  strides for `AdalnTableModulation.chunk(6)` and 2-pass tiled loop over `D=5376`)
- `triton_fused_b4_quant_int8` & `triton_fused_swiglu_b4_quant_int8` (PROP-20B, Fix 20-3:
  2-pass pure-register 4-stage radix-4 B4^{⊗4} butterfly + dynamic INT8 quant + exact BF16
  audio-row preservation)
"""

from __future__ import annotations

import torch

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
    def _b4_256_butterfly(v):
        """Exact in-register 4-stage radix-4 B4^{⊗4} transform on a length-256 FP32 vector.

        Matches `convrot.py`'s `B_4 = 0.5 * 11^T - J_4` (`y_k = s - a_{3-k}`) across all 4 axes
        of shape `(4, 4, 4, 4)` via cyclic `(64, 4) -> (4, 64)` transpose.
        """
        for _ in tl.static_range(4):
            e, o = tl.split(tl.reshape(v, (128, 2)))
            a0, a2 = tl.split(tl.reshape(e, (64, 2)))
            a1, a3 = tl.split(tl.reshape(o, (64, 2)))
            s = 0.5 * (a0 + a1 + a2 + a3)
            y0 = s - a3
            y1 = s - a2
            y2 = s - a1
            y3 = s - a0
            ye = tl.reshape(tl.join(y0, y2), (128,))
            yo = tl.reshape(tl.join(y1, y3), (128,))
            v = tl.reshape(tl.trans(tl.reshape(tl.join(ye, yo), (64, 4))), (256,))
        return v

    @triton.jit
    def _dynamic_row_quant_int8_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        stride_xm,
        stride_qm,
        M_orig,
        K,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= M_orig:
            for off_k in range(0, K, BLOCK_K):
                cols = off_k + tl.arange(0, BLOCK_K)
                mask = cols < K
                tl.store(Q_ptr + row * stride_qm + cols, tl.zeros([BLOCK_K], dtype=tl.int8), mask=mask)
            tl.store(S_ptr + row, 1.0)
            return

        row_max = 0.0
        for off_k in range(0, K, BLOCK_K):
            cols = off_k + tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            cur = tl.max(tl.abs(x), axis=0)
            row_max = tl.maximum(row_max, cur)

        scale = tl.maximum(row_max, 1e-6) / 127.0
        inv_scale = 1.0 / scale
        tl.store(S_ptr + row, scale)

        for off_k in range(0, K, BLOCK_K):
            cols = off_k + tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(x * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(Q_ptr + row * stride_qm + cols, q, mask=mask)

    @triton.jit
    def _fused_b4_quant_int8_kernel(
        X_ptr,
        Q_ptr,
        S_ptr,
        stride_xm,
        stride_qm,
        M_orig,
        K,
    ):
        """PROP-20B (Fix 20-3): 2-pass fused B4^{⊗4} ConvRot + dynamic per-row INT8 quant (`K % 256 == 0`)."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            z = tl.zeros([256], dtype=tl.int8)
            for off_k in range(0, K, 256):
                tl.store(Q_ptr + row * stride_qm + off_k + offs, z)
            tl.store(S_ptr + row, 1.0)
            return

        row_max = 0.0
        for off_k in range(0, K, 256):
            x = tl.load(X_ptr + row * stride_xm + off_k + offs).to(tl.float32)
            y = _b4_256_butterfly(x)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))

        scale = tl.maximum(row_max, 1e-6) / 127.0
        inv_scale = 1.0 / scale
        tl.store(S_ptr + row, scale)

        for off_k in range(0, K, 256):
            x = tl.load(X_ptr + row * stride_xm + off_k + offs).to(tl.float32)
            y = _b4_256_butterfly(x)
            q = tl.extra.cuda.libdevice.rint(y * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(Q_ptr + row * stride_qm + off_k + offs, q)

    @triton.jit
    def _fused_swiglu_b4_quant_int8_kernel(
        FC1_ptr,
        Q_ptr,
        S_ptr,
        AudRot_ptr,
        stride_fm,
        stride_qm,
        stride_am,
        M_orig,
        K_mid,
        aud_start,
        aud_end,
        SAVE_AUD_ROT: tl.constexpr,
    ):
        """PROP-20B (Fix 20-3): 2-pass fused SwiGLU `[val|gate]` + B4^{⊗4} + INT8 quant + BF16 audio preservation."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            z = tl.zeros([256], dtype=tl.int8)
            for off_k in range(0, K_mid, 256):
                tl.store(Q_ptr + row * stride_qm + off_k + offs, z)
            tl.store(S_ptr + row, 1.0)
            return

        is_aud = SAVE_AUD_ROT and (row >= aud_start) and (row < aud_end)
        row_max = 0.0
        for off_k in range(0, K_mid, 256):
            val = tl.load(FC1_ptr + row * stride_fm + off_k + offs).to(tl.float32)
            gate = tl.load(FC1_ptr + row * stride_fm + K_mid + off_k + offs).to(tl.float32)
            mid = val * (gate * tl.sigmoid(gate))
            y = _b4_256_butterfly(mid)
            if is_aud:
                tl.store(AudRot_ptr + (row - aud_start) * stride_am + off_k + offs, y)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))

        scale = tl.maximum(row_max, 1e-6) / 127.0
        inv_scale = 1.0 / scale
        tl.store(S_ptr + row, scale)

        for off_k in range(0, K_mid, 256):
            val = tl.load(FC1_ptr + row * stride_fm + off_k + offs).to(tl.float32)
            gate = tl.load(FC1_ptr + row * stride_fm + K_mid + off_k + offs).to(tl.float32)
            mid = val * (gate * tl.sigmoid(gate))
            y = _b4_256_butterfly(mid)
            q = tl.extra.cuda.libdevice.rint(y * inv_scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(Q_ptr + row * stride_qm + off_k + offs, q)

    @triton.jit
    def _b4_fp16_amax_kernel(
        X_ptr,
        Rot_ptr,
        S_ptr,
        stride_xm,
        stride_rm,
        M_orig,
        K,
    ):
        """PROP-61C (Fix 61-4 Stage 1): Single-pass B4^{⊗4} ConvRot -> L2 FP16 + row scale."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            tl.store(S_ptr + row, 1.0)
            return
        row_max = 0.0
        x_row = X_ptr + row * stride_xm
        r_row = Rot_ptr + row * stride_rm
        for off_k in range(0, K, 256):
            x = tl.load(x_row + off_k + offs).to(tl.float32)
            y = _b4_256_butterfly(x)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))
            tl.store(r_row + off_k + offs, y.to(tl.float16))
        tl.store(S_ptr + row, tl.maximum(row_max, 1e-6) / 127.0)

    @triton.jit
    def _int32_lora_inline_swiglu_b4_fp16_amax_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Mid_ptr,
        LB_ptr,
        alpha,
        Rot_ptr,
        OutS_ptr,
        stride_am,
        stride_mm,
        stride_lbn,
        stride_rm,
        M_orig,
        K_mid,
        R_LORA: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_LORA: tl.constexpr,
    ):
        """PROP-61A (Fix 61-1): Inline TC Int32 + LoRA -> SwiGLU -> B4^{⊗4} -> FP16 + row scale (`0 MiB` fc1_lora_buf!)."""
        pid_m = tl.program_id(0)
        rows = pid_m * 16 + tl.arange(0, 16)
        mask_m = rows < M_orig
        offs_k = tl.arange(0, 256)
        xs = tl.load(XS_ptr + rows, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        row_max = tl.zeros([16], dtype=tl.float32)
        for off_k in range(0, K_mid, 256):
            cols_h = off_k + offs_k
            cols_g = K_mid + cols_h
            ah = tl.load(Acc_ptr + rows[:, None] * stride_am + cols_h[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
            ag = tl.load(Acc_ptr + rows[:, None] * stride_am + cols_g[None, :], mask=mask_m[:, None], other=0).to(tl.float32)
            wsh = tl.load(WS_ptr + cols_h).to(tl.float32)[None, :]
            wsg = tl.load(WS_ptr + cols_g).to(tl.float32)[None, :]
            h = ah * xs * wsh
            g = ag * xs * wsg
            if HAS_BIAS:
                h = h + tl.load(Bias_ptr + cols_h).to(tl.float32)[None, :]
                g = g + tl.load(Bias_ptr + cols_g).to(tl.float32)[None, :]
            if HAS_LORA:
                acc_lh = tl.zeros([16, 256], dtype=tl.float32)
                acc_lg = tl.zeros([16, 256], dtype=tl.float32)
                for off_r in range(0, R_LORA, 32):
                    offs_r = off_r + tl.arange(0, 32)
                    mid_sub = tl.load(Mid_ptr + rows[:, None] * stride_mm + offs_r[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
                    lb_h = tl.load(LB_ptr + cols_h[None, :] * stride_lbn + offs_r[:, None]).to(tl.bfloat16)
                    acc_lh = tl.dot(mid_sub, lb_h, acc=acc_lh)
                    lb_g = tl.load(LB_ptr + cols_g[None, :] * stride_lbn + offs_r[:, None]).to(tl.bfloat16)
                    acc_lg = tl.dot(mid_sub, lb_g, acc=acc_lg)
                h = h + acc_lh * alpha
                g = g + acc_lg * alpha
            v = h * (g * tl.sigmoid(g))
            for _ in tl.static_range(4):
                e, o = tl.split(tl.reshape(v, (16, 128, 2)))
                a0, a2 = tl.split(tl.reshape(e, (16, 64, 2)))
                a1, a3 = tl.split(tl.reshape(o, (16, 64, 2)))
                s = 0.5 * (a0 + a1 + a2 + a3)
                ye = tl.reshape(tl.join(s - a3, s - a1), (16, 128))
                yo = tl.reshape(tl.join(s - a2, s - a0), (16, 128))
                v = tl.reshape(tl.trans(tl.reshape(tl.join(ye, yo), (16, 64, 4)), (0, 2, 1)), (16, 256))
            row_max = tl.maximum(row_max, tl.max(tl.abs(v), axis=1))
            tl.store(Rot_ptr + rows[:, None] * stride_rm + cols_h[None, :], v.to(tl.float16), mask=mask_m[:, None])

        scale = tl.maximum(row_max, 1e-6) / 127.0
        tl.store(OutS_ptr + rows, scale, mask=mask_m)

    @triton.jit
    def _int32_lora_add_swiglu_b4_fp16_amax_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Lora_ptr,
        Rot_ptr,
        OutS_ptr,
        stride_am,
        stride_lm,
        stride_rm,
        M_orig,
        K_mid,
        HAS_BIAS: tl.constexpr,
        HAS_LORA: tl.constexpr,
    ):
        """PROP-61A Path 1 Fallback: Int32 + precomputed Lora_ptr -> SwiGLU -> B4^{⊗4} -> FP16 + row scale."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            tl.store(OutS_ptr + row, 1.0)
            return
        xs = tl.load(XS_ptr + row).to(tl.float32)
        acc_row = Acc_ptr + row * stride_am
        lora_row = Lora_ptr + row * stride_lm
        rot_row = Rot_ptr + row * stride_rm
        row_max = 0.0
        for off_k in range(0, K_mid, 256):
            cols_h = off_k + offs
            cols_g = K_mid + cols_h
            ah = tl.load(acc_row + cols_h).to(tl.float32)
            ag = tl.load(acc_row + cols_g).to(tl.float32)
            wsh = tl.load(WS_ptr + cols_h).to(tl.float32)
            wsg = tl.load(WS_ptr + cols_g).to(tl.float32)
            h = ah * xs * wsh
            g = ag * xs * wsg
            if HAS_BIAS:
                h = h + tl.load(Bias_ptr + cols_h).to(tl.float32)
                g = g + tl.load(Bias_ptr + cols_g).to(tl.float32)
            if HAS_LORA:
                h = h + tl.load(lora_row + cols_h).to(tl.float32)
                g = g + tl.load(lora_row + cols_g).to(tl.float32)
            mid = h * (g * tl.sigmoid(g))
            y = _b4_256_butterfly(mid)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))
            tl.store(rot_row + cols_h, y.to(tl.float16))
        tl.store(OutS_ptr + row, tl.maximum(row_max, 1e-6) / 127.0)

    @triton.jit
    def _int32_qkv_lora_qknorm_rope_hnd_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Lora_ptr,
        NormQW_ptr,
        NormKW_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        V_bf16_ptr,
        stride_acc_s,
        stride_lora_s,
        stride_cos_s,
        stride_sin_s,
        stride_out_h,
        stride_out_s,
        stride_vb_h,
        stride_vb_s,
        S,
        H,
        eps,
        HAS_BIAS: tl.constexpr,
        HAS_LORA: tl.constexpr,
        PER_CH_WS: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_NORM_Q: tl.constexpr,
        HAS_NORM_K: tl.constexpr,
        WRITE_V_BF16: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_POW2: tl.constexpr,
        PASS_POW2: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """PROP-61B (Fix 61-2/61-3): Fused Int32 + LoRA + QK RMSNorm + 3D-RoPE -> direct HND (+ optional BF16 V)."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S

        hd_total = H * HEAD_DIM
        q_col_base = pid_h * HEAD_DIM
        k_col_base = hd_total + q_col_base
        v_col_base = 2 * hd_total + q_col_base

        acc_row_base = Acc_ptr + offs_s[:, None] * stride_acc_s
        lora_row_base = Lora_ptr + offs_s[:, None] * stride_lora_s
        out_row_base = pid_h * stride_out_h + offs_s[:, None] * stride_out_s
        xs = tl.load(XS_ptr + offs_s, mask=mask_s, other=0.0).to(tl.float32)[:, None]

        # 1. V: Int32 dequant + bias + LoRA -> store V_out (FP16 or BF16) + optional V_bf16 for Zone-B1 online LSE
        offs_d = tl.arange(0, HEAD_DIM)
        v_cols = v_col_base + offs_d
        v_acc = tl.load(acc_row_base + v_cols[None, :], mask=mask_s[:, None], other=0).to(tl.float32)
        if PER_CH_WS:
            v_ws = tl.load(WS_ptr + v_cols).to(tl.float32)[None, :]
            v_val = v_acc * xs * v_ws
        else:
            v_val = v_acc * xs * tl.load(WS_ptr).to(tl.float32)
        if HAS_BIAS:
            v_val = v_val + tl.load(Bias_ptr + v_cols).to(tl.float32)[None, :]
        if HAS_LORA:
            v_val = v_val + tl.load(lora_row_base + v_cols[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
        tl.store(V_out_ptr + out_row_base + offs_d[None, :], v_val.to(V_out_ptr.dtype.element_ty), mask=mask_s[:, None])
        if WRITE_V_BF16:
            vb_row_base = pid_h * stride_vb_h + offs_s[:, None] * stride_vb_s
            tl.store(V_bf16_ptr + vb_row_base + offs_d[None, :], v_val.to(tl.bfloat16), mask=mask_s[:, None])

        if HAS_ROPE:
            offs_h = tl.arange(0, HALF_POW2)
            mask_h = offs_h < HALF_ROT
            mask_sh = mask_s[:, None] & mask_h[None, :]
            rot_end = 2 * HALF_ROT
            pass_len = HEAD_DIM - rot_end
            offs_p = tl.arange(0, PASS_POW2)
            mask_p = offs_p < pass_len
            mask_sp = mask_s[:, None] & mask_p[None, :]

            c_lo = tl.load(Cos_ptr + offs_s[:, None] * stride_cos_s + offs_h[None, :], mask=mask_sh, other=1.0).to(tl.float32)
            s_lo = tl.load(Sin_ptr + offs_s[:, None] * stride_sin_s + offs_h[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            c_hi = tl.load(Cos_ptr + offs_s[:, None] * stride_cos_s + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=1.0).to(tl.float32)
            s_hi = tl.load(Sin_ptr + offs_s[:, None] * stride_sin_s + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=0.0).to(tl.float32)

            # 2. Q: Int32 + bias + LoRA -> RMSNorm -> split-half RoPE -> HND store
            qc_lo = q_col_base + offs_h
            qc_hi = q_col_base + HALF_ROT + offs_h
            qc_ps = q_col_base + rot_end + offs_p
            q_lo = tl.load(acc_row_base + qc_lo[None, :], mask=mask_sh, other=0).to(tl.float32) * xs
            q_hi = tl.load(acc_row_base + qc_hi[None, :], mask=mask_sh, other=0).to(tl.float32) * xs
            q_ps = tl.load(acc_row_base + qc_ps[None, :], mask=mask_sp, other=0).to(tl.float32) * xs
            if PER_CH_WS:
                q_lo = q_lo * tl.load(WS_ptr + qc_lo, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                q_hi = q_hi * tl.load(WS_ptr + qc_hi, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                q_ps = q_ps * tl.load(WS_ptr + qc_ps, mask=mask_p, other=0.0).to(tl.float32)[None, :]
            else:
                ws_sc = tl.load(WS_ptr).to(tl.float32)
                q_lo, q_hi, q_ps = q_lo * ws_sc, q_hi * ws_sc, q_ps * ws_sc
            if HAS_BIAS:
                q_lo = q_lo + tl.load(Bias_ptr + qc_lo, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                q_hi = q_hi + tl.load(Bias_ptr + qc_hi, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                q_ps = q_ps + tl.load(Bias_ptr + qc_ps, mask=mask_p, other=0.0).to(tl.float32)[None, :]
            if HAS_LORA:
                q_lo = q_lo + tl.load(lora_row_base + qc_lo[None, :], mask=mask_sh, other=0.0).to(tl.float32)
                q_hi = q_hi + tl.load(lora_row_base + qc_hi[None, :], mask=mask_sh, other=0.0).to(tl.float32)
                q_ps = q_ps + tl.load(lora_row_base + qc_ps[None, :], mask=mask_sp, other=0.0).to(tl.float32)
            q_lo = tl.where(mask_sh, q_lo, 0.0)
            q_hi = tl.where(mask_sh, q_hi, 0.0)
            q_ps = tl.where(mask_sp, q_ps, 0.0)
            q_ss = tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1) + tl.sum(q_ps * q_ps, axis=1)
            q_rstd = tl.rsqrt(q_ss / HEAD_DIM + eps)[:, None]
            q_lo, q_hi, q_ps = q_lo * q_rstd, q_hi * q_rstd, q_ps * q_rstd
            if HAS_NORM_Q:
                q_lo = q_lo * tl.load(NormQW_ptr + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                q_hi = q_hi * tl.load(NormQW_ptr + HALF_ROT + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                q_ps = q_ps * tl.load(NormQW_ptr + rot_end + offs_p, mask=mask_p, other=1.0).to(tl.float32)[None, :]
            tl.store(Q_out_ptr + out_row_base + offs_h[None, :], (q_lo * c_lo - q_hi * s_lo).to(Q_out_ptr.dtype.element_ty), mask=mask_sh)
            tl.store(Q_out_ptr + out_row_base + (HALF_ROT + offs_h)[None, :], (q_hi * c_hi + q_lo * s_hi).to(Q_out_ptr.dtype.element_ty), mask=mask_sh)
            if pass_len > 0:
                tl.store(Q_out_ptr + out_row_base + (rot_end + offs_p)[None, :], q_ps.to(Q_out_ptr.dtype.element_ty), mask=mask_sp)

            # 3. K: Int32 + bias + LoRA -> RMSNorm -> split-half RoPE -> HND store
            kc_lo = k_col_base + offs_h
            kc_hi = k_col_base + HALF_ROT + offs_h
            kc_ps = k_col_base + rot_end + offs_p
            k_lo = tl.load(acc_row_base + kc_lo[None, :], mask=mask_sh, other=0).to(tl.float32) * xs
            k_hi = tl.load(acc_row_base + kc_hi[None, :], mask=mask_sh, other=0).to(tl.float32) * xs
            k_ps = tl.load(acc_row_base + kc_ps[None, :], mask=mask_sp, other=0).to(tl.float32) * xs
            if PER_CH_WS:
                k_lo = k_lo * tl.load(WS_ptr + kc_lo, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                k_hi = k_hi * tl.load(WS_ptr + kc_hi, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                k_ps = k_ps * tl.load(WS_ptr + kc_ps, mask=mask_p, other=0.0).to(tl.float32)[None, :]
            else:
                ws_sc = tl.load(WS_ptr).to(tl.float32)
                k_lo, k_hi, k_ps = k_lo * ws_sc, k_hi * ws_sc, k_ps * ws_sc
            if HAS_BIAS:
                k_lo = k_lo + tl.load(Bias_ptr + kc_lo, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                k_hi = k_hi + tl.load(Bias_ptr + kc_hi, mask=mask_h, other=0.0).to(tl.float32)[None, :]
                k_ps = k_ps + tl.load(Bias_ptr + kc_ps, mask=mask_p, other=0.0).to(tl.float32)[None, :]
            if HAS_LORA:
                k_lo = k_lo + tl.load(lora_row_base + kc_lo[None, :], mask=mask_sh, other=0.0).to(tl.float32)
                k_hi = k_hi + tl.load(lora_row_base + kc_hi[None, :], mask=mask_sh, other=0.0).to(tl.float32)
                k_ps = k_ps + tl.load(lora_row_base + kc_ps[None, :], mask=mask_sp, other=0.0).to(tl.float32)
            k_lo = tl.where(mask_sh, k_lo, 0.0)
            k_hi = tl.where(mask_sh, k_hi, 0.0)
            k_ps = tl.where(mask_sp, k_ps, 0.0)
            k_ss = tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1) + tl.sum(k_ps * k_ps, axis=1)
            k_rstd = tl.rsqrt(k_ss / HEAD_DIM + eps)[:, None]
            k_lo, k_hi, k_ps = k_lo * k_rstd, k_hi * k_rstd, k_ps * k_rstd
            if HAS_NORM_K:
                k_lo = k_lo * tl.load(NormKW_ptr + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                k_hi = k_hi * tl.load(NormKW_ptr + HALF_ROT + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                k_ps = k_ps * tl.load(NormKW_ptr + rot_end + offs_p, mask=mask_p, other=1.0).to(tl.float32)[None, :]
            tl.store(K_out_ptr + out_row_base + offs_h[None, :], (k_lo * c_lo - k_hi * s_lo).to(K_out_ptr.dtype.element_ty), mask=mask_sh)
            tl.store(K_out_ptr + out_row_base + (HALF_ROT + offs_h)[None, :], (k_hi * c_hi + k_lo * s_hi).to(K_out_ptr.dtype.element_ty), mask=mask_sh)
            if pass_len > 0:
                tl.store(K_out_ptr + out_row_base + (rot_end + offs_p)[None, :], k_ps.to(K_out_ptr.dtype.element_ty), mask=mask_sp)
        else:
            q_cols = q_col_base + offs_d
            q_v = tl.load(acc_row_base + q_cols[None, :], mask=mask_s[:, None], other=0).to(tl.float32) * xs
            if PER_CH_WS:
                q_v = q_v * tl.load(WS_ptr + q_cols).to(tl.float32)[None, :]
            else:
                q_v = q_v * tl.load(WS_ptr).to(tl.float32)
            if HAS_BIAS:
                q_v = q_v + tl.load(Bias_ptr + q_cols).to(tl.float32)[None, :]
            if HAS_LORA:
                q_v = q_v + tl.load(lora_row_base + q_cols[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            q_rstd = tl.rsqrt(tl.sum(q_v * q_v, axis=1) / HEAD_DIM + eps)[:, None]
            q_v = q_v * q_rstd
            if HAS_NORM_Q:
                q_v = q_v * tl.load(NormQW_ptr + offs_d).to(tl.float32)[None, :]
            tl.store(Q_out_ptr + out_row_base + offs_d[None, :], q_v.to(Q_out_ptr.dtype.element_ty), mask=mask_s[:, None])

            k_cols = k_col_base + offs_d
            k_v = tl.load(acc_row_base + k_cols[None, :], mask=mask_s[:, None], other=0).to(tl.float32) * xs
            if PER_CH_WS:
                k_v = k_v * tl.load(WS_ptr + k_cols).to(tl.float32)[None, :]
            else:
                k_v = k_v * tl.load(WS_ptr).to(tl.float32)
            if HAS_BIAS:
                k_v = k_v + tl.load(Bias_ptr + k_cols).to(tl.float32)[None, :]
            if HAS_LORA:
                k_v = k_v + tl.load(lora_row_base + k_cols[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            k_rstd = tl.rsqrt(tl.sum(k_v * k_v, axis=1) / HEAD_DIM + eps)[:, None]
            k_v = k_v * k_rstd
            if HAS_NORM_K:
                k_v = k_v * tl.load(NormKW_ptr + offs_d).to(tl.float32)[None, :]
            tl.store(K_out_ptr + out_row_base + offs_d[None, :], k_v.to(K_out_ptr.dtype.element_ty), mask=mask_s[:, None])

    @triton.jit
    def _int32_swiglu_b4_fp16_amax_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Rot_ptr,
        OutS_ptr,
        stride_am,
        stride_rm,
        M_orig,
        K_mid,
        HAS_BIAS: tl.constexpr,
    ):
        """PROP-57A (Fix 57-1 Stage 1): Single-read Int32 -> FP32 SwiGLU [h * silu(g)] -> B4^{⊗4} -> L2 FP16 + row scale."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            tl.store(OutS_ptr + row, 1.0)
            return

        xs = tl.load(XS_ptr + row).to(tl.float32)
        acc_row = Acc_ptr + row * stride_am
        rot_row = Rot_ptr + row * stride_rm
        row_max = 0.0
        for off_k in range(0, K_mid, 256):
            cols_h = off_k + offs
            cols_g = K_mid + cols_h
            ah = tl.load(acc_row + cols_h).to(tl.float32)
            ag = tl.load(acc_row + cols_g).to(tl.float32)
            wsh = tl.load(WS_ptr + cols_h).to(tl.float32)
            wsg = tl.load(WS_ptr + cols_g).to(tl.float32)
            h = ah * xs * wsh
            g = ag * xs * wsg
            if HAS_BIAS:
                h = h + tl.load(Bias_ptr + cols_h).to(tl.float32)
                g = g + tl.load(Bias_ptr + cols_g).to(tl.float32)
            mid = h * (g * tl.sigmoid(g))
            y = _b4_256_butterfly(mid)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))
            tl.store(rot_row + cols_h, y.to(tl.float16))

        scale = tl.maximum(row_max, 1e-6) / 127.0
        tl.store(OutS_ptr + row, scale)

    @triton.jit
    def _quant_fp16_with_scale_kernel(
        Rot_ptr,
        S_ptr,
        Q_ptr,
        stride_rm,
        stride_qm,
        M_orig,
        K_mid,
        BLOCK_K: tl.constexpr,
    ):
        """PROP-57A (Fix 57-1 Stage 2): Coalesced L2-resident FP16 -> INT8 quantization using precomputed row scale."""
        row = tl.program_id(0)
        pid_k = tl.program_id(1)
        cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = cols < K_mid
        if row >= M_orig:
            tl.store(Q_ptr + row * stride_qm + cols, tl.zeros([BLOCK_K], dtype=tl.int8), mask=mask)
            return
        scale = tl.load(S_ptr + row).to(tl.float32)
        inv_scale = 1.0 / scale
        y = tl.load(Rot_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(y * inv_scale)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(Q_ptr + row * stride_qm + cols, q, mask=mask)

    @triton.jit
    def _int32_rescale_epilogue_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Out_ptr,
        RowIdx_ptr,
        stride_am,
        stride_om,
        M_valid,
        N,
        HAS_BIAS: tl.constexpr,
        PER_CH_WS: tl.constexpr,
        USE_ROW_IDX: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_valid
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        acc = tl.load(Acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=mask, other=0).to(tl.float32)
        xs = tl.load(XS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        if PER_CH_WS:
            ws = tl.load(WS_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            y = acc * xs[:, None] * ws[None, :]
        else:
            ws = tl.load(WS_ptr).to(tl.float32)
            y = acc * xs[:, None] * ws
        if HAS_BIAS:
            b = tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            y = y + b[None, :]

        if USE_ROW_IDX:
            dst_rows = tl.load(RowIdx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
            tl.store(Out_ptr + dst_rows[:, None] * stride_om + offs_n[None, :], y, mask=mask)
        else:
            tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], y, mask=mask)

    @triton.jit
    def _rmsnorm_adaln_fwd_kernel(
        X_ptr,
        W_ptr,
        Scale_ptr,
        Shift_ptr,
        Idx_ptr,
        Out_ptr,
        stride_xm,
        stride_om,
        stride_scale_k,
        stride_shift_k,
        D,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """PROP-20A (Fix 20-1): Zero-materialization 2-pass RMSNorm + indexed AdaLN modulation."""
        row = tl.program_id(0)
        k_idx = tl.load(Idx_ptr + row).to(tl.int64)
        sum_sq = 0.0
        for off_d in range(0, D, BLOCK_D):
            cols = off_d + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq / D + eps)

        scale_base = Scale_ptr + k_idx * stride_scale_k
        shift_base = Shift_ptr + k_idx * stride_shift_k
        for off_d in range(0, D, BLOCK_D):
            cols = off_d + tl.arange(0, BLOCK_D)
            mask = cols < D
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            normed = x * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                normed = normed * w
            sc = tl.load(scale_base + cols, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(shift_base + cols, mask=mask, other=0.0).to(tl.float32)
            y = normed * (1.0 + sc) + sh
            tl.store(Out_ptr + row * stride_om + cols, y, mask=mask)

    @triton.jit
    def _residual_gate_rmsnorm_adaln_fwd_kernel(
        Res_ptr,
        Branch_ptr,
        Gate_ptr,
        W_ptr,
        Scale_ptr,
        Shift_ptr,
        Idx_ptr,
        Out_ptr,
        stride_rm,
        stride_bm,
        stride_om,
        stride_gate_k,
        stride_scale_k,
        stride_shift_k,
        D,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """PROP-20A (Fix 20-1/20-2): Fused in-place `residual += gate[idx] * branch` + `RMSNorm` + `AdaLN`."""
        row = tl.program_id(0)
        k_idx = tl.load(Idx_ptr + row).to(tl.int64)
        gate_base = Gate_ptr + k_idx * stride_gate_k

        sum_sq = 0.0
        for off_d in range(0, D, BLOCK_D):
            cols = off_d + tl.arange(0, BLOCK_D)
            mask = cols < D
            r = tl.load(Res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(Branch_ptr + row * stride_bm + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_base + cols, mask=mask, other=0.0).to(tl.float32)
            upd = r + g * b
            tl.store(Res_ptr + row * stride_rm + cols, upd, mask=mask)
            sum_sq += tl.sum(upd * upd, axis=0)
        rstd = tl.rsqrt(sum_sq / D + eps)

        scale_base = Scale_ptr + k_idx * stride_scale_k
        shift_base = Shift_ptr + k_idx * stride_shift_k
        for off_d in range(0, D, BLOCK_D):
            cols = off_d + tl.arange(0, BLOCK_D)
            mask = cols < D
            u = tl.load(Res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            normed = u * rstd
            if HAS_WEIGHT:
                w = tl.load(W_ptr + cols, mask=mask, other=1.0).to(tl.float32)
                normed = normed * w
            sc = tl.load(scale_base + cols, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(shift_base + cols, mask=mask, other=0.0).to(tl.float32)
            y = normed * (1.0 + sc) + sh
            tl.store(Out_ptr + row * stride_om + cols, y, mask=mask)

    @triton.jit
    def _residual_gate_add_inplace_kernel(
        Res_ptr,
        Branch_ptr,
        Gate_ptr,
        Idx_ptr,
        stride_rm,
        stride_bm,
        stride_gate_k,
        D,
        BLOCK_D: tl.constexpr,
    ):
        """PROP-20A: Zero-materialization in-place `residual += gate[idx] * branch`."""
        row = tl.program_id(0)
        k_idx = tl.load(Idx_ptr + row).to(tl.int64)
        gate_base = Gate_ptr + k_idx * stride_gate_k
        for off_d in range(0, D, BLOCK_D):
            cols = off_d + tl.arange(0, BLOCK_D)
            mask = cols < D
            r = tl.load(Res_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(Branch_ptr + row * stride_bm + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gate_base + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(Res_ptr + row * stride_rm + cols, r + g * b, mask=mask)

    @triton.jit
    def _qkv_qknorm_rope_hnd_kernel(
        QKV_ptr,
        NormQW_ptr,
        NormKW_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        stride_qkv_b,
        stride_qkv_s,
        stride_cos_s,
        stride_sin_s,
        stride_out_b,
        stride_out_h,
        stride_out_s,
        S,
        H,
        eps,
        HAS_ROPE: tl.constexpr,
        HAS_NORM_Q: tl.constexpr,
        HAS_NORM_K: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_POW2: tl.constexpr,
        PASS_POW2: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """PROP-27A: Single-pass fused QKV split + QK RMSNorm + 3D-RoPE + direct `(B, H, S, D)` HND write."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)

        s_base = pid_s * BLOCK_S
        offs_s = s_base + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S

        hd_total = H * HEAD_DIM
        q_col_base = pid_h * HEAD_DIM
        k_col_base = hd_total + q_col_base
        v_col_base = 2 * hd_total + q_col_base

        qkv_row_base = QKV_ptr + pid_b * stride_qkv_b + offs_s[:, None] * stride_qkv_s
        out_row_base = pid_b * stride_out_b + pid_h * stride_out_h + offs_s[:, None] * stride_out_s

        # 1. Direct coalesced V transpose copy: (B, S, 3*H*D) -> (B, H, S, D) (supports direct BF16->FP16 cast!)
        offs_d = tl.arange(0, HEAD_DIM)
        v_vals = tl.load(qkv_row_base + v_col_base + offs_d[None, :], mask=mask_s[:, None], other=0.0)
        tl.store(V_out_ptr + out_row_base + offs_d[None, :], v_vals.to(V_out_ptr.dtype.element_ty), mask=mask_s[:, None])

        if HAS_ROPE:
            offs_h = tl.arange(0, HALF_POW2)
            mask_h = offs_h < HALF_ROT
            mask_sh = mask_s[:, None] & mask_h[None, :]
            rot_end = 2 * HALF_ROT
            pass_len = HEAD_DIM - rot_end
            offs_p = tl.arange(0, PASS_POW2)
            mask_p = offs_p < pass_len
            mask_sp = mask_s[:, None] & mask_p[None, :]

            c_lo = tl.load(Cos_ptr + offs_s[:, None] * stride_cos_s + offs_h[None, :], mask=mask_sh, other=1.0).to(tl.float32)
            s_lo = tl.load(Sin_ptr + offs_s[:, None] * stride_sin_s + offs_h[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            c_hi = tl.load(Cos_ptr + offs_s[:, None] * stride_cos_s + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=1.0).to(tl.float32)
            s_hi = tl.load(Sin_ptr + offs_s[:, None] * stride_sin_s + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=0.0).to(tl.float32)

            # 2. Q: load 3 slices -> RMSNorm -> split-half RoPE -> HND store
            q_lo = tl.load(qkv_row_base + q_col_base + offs_h[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            q_hi = tl.load(qkv_row_base + q_col_base + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            q_ps = tl.load(qkv_row_base + q_col_base + (rot_end + offs_p)[None, :], mask=mask_sp, other=0.0).to(tl.float32)
            q_ss = tl.sum(q_lo * q_lo, axis=1) + tl.sum(q_hi * q_hi, axis=1) + tl.sum(q_ps * q_ps, axis=1)
            q_rstd = tl.rsqrt(q_ss / HEAD_DIM + eps)[:, None]
            q_lo = q_lo * q_rstd
            q_hi = q_hi * q_rstd
            q_ps = q_ps * q_rstd
            if HAS_NORM_Q:
                wq_lo = tl.load(NormQW_ptr + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                wq_hi = tl.load(NormQW_ptr + HALF_ROT + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                wq_ps = tl.load(NormQW_ptr + rot_end + offs_p, mask=mask_p, other=1.0).to(tl.float32)[None, :]
                q_lo = q_lo * wq_lo
                q_hi = q_hi * wq_hi
                q_ps = q_ps * wq_ps
            qr_lo = q_lo * c_lo - q_hi * s_lo
            qr_hi = q_hi * c_hi + q_lo * s_hi
            tl.store(Q_out_ptr + out_row_base + offs_h[None, :], qr_lo, mask=mask_sh)
            tl.store(Q_out_ptr + out_row_base + (HALF_ROT + offs_h)[None, :], qr_hi, mask=mask_sh)
            if pass_len > 0:
                tl.store(Q_out_ptr + out_row_base + (rot_end + offs_p)[None, :], q_ps, mask=mask_sp)

            # 3. K: load 3 slices -> RMSNorm -> split-half RoPE -> HND store
            k_lo = tl.load(qkv_row_base + k_col_base + offs_h[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            k_hi = tl.load(qkv_row_base + k_col_base + (HALF_ROT + offs_h)[None, :], mask=mask_sh, other=0.0).to(tl.float32)
            k_ps = tl.load(qkv_row_base + k_col_base + (rot_end + offs_p)[None, :], mask=mask_sp, other=0.0).to(tl.float32)
            k_ss = tl.sum(k_lo * k_lo, axis=1) + tl.sum(k_hi * k_hi, axis=1) + tl.sum(k_ps * k_ps, axis=1)
            k_rstd = tl.rsqrt(k_ss / HEAD_DIM + eps)[:, None]
            k_lo = k_lo * k_rstd
            k_hi = k_hi * k_rstd
            k_ps = k_ps * k_rstd
            if HAS_NORM_K:
                wk_lo = tl.load(NormKW_ptr + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                wk_hi = tl.load(NormKW_ptr + HALF_ROT + offs_h, mask=mask_h, other=1.0).to(tl.float32)[None, :]
                wk_ps = tl.load(NormKW_ptr + rot_end + offs_p, mask=mask_p, other=1.0).to(tl.float32)[None, :]
                k_lo = k_lo * wk_lo
                k_hi = k_hi * wk_hi
                k_ps = k_ps * wk_ps
            kr_lo = k_lo * c_lo - k_hi * s_lo
            kr_hi = k_hi * c_hi + k_lo * s_hi
            tl.store(K_out_ptr + out_row_base + offs_h[None, :], kr_lo, mask=mask_sh)
            tl.store(K_out_ptr + out_row_base + (HALF_ROT + offs_h)[None, :], kr_hi, mask=mask_sh)
            if pass_len > 0:
                tl.store(K_out_ptr + out_row_base + (rot_end + offs_p)[None, :], k_ps, mask=mask_sp)
        else:
            q_v = tl.load(qkv_row_base + q_col_base + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            q_rstd = tl.rsqrt(tl.sum(q_v * q_v, axis=1) / HEAD_DIM + eps)[:, None]
            q_v = q_v * q_rstd
            if HAS_NORM_Q:
                q_v = q_v * tl.load(NormQW_ptr + offs_d).to(tl.float32)[None, :]
            tl.store(Q_out_ptr + out_row_base + offs_d[None, :], q_v, mask=mask_s[:, None])

            k_v = tl.load(qkv_row_base + k_col_base + offs_d[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32)
            k_rstd = tl.rsqrt(tl.sum(k_v * k_v, axis=1) / HEAD_DIM + eps)[:, None]
            k_v = k_v * k_rstd
            if HAS_NORM_K:
                k_v = k_v * tl.load(NormKW_ptr + offs_d).to(tl.float32)[None, :]
            tl.store(K_out_ptr + out_row_base + offs_d[None, :], k_v, mask=mask_s[:, None])


def triton_dynamic_row_quant_int8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-row dynamic INT8 quantization with `M >= 24, M % 8 == 0` zero-padding for `torch._int_mm`."""
    x_c = x_2d.contiguous()
    m_orig, k_in = int(x_c.shape[0]), int(x_c.shape[1])
    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=x_c.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=x_c.device)
    block_k = 2048 if k_in >= 2048 else 1024
    _dynamic_row_quant_int8_kernel[(m_pad,)](
        x_c,
        q_out,
        s_out,
        x_c.stride(0),
        q_out.stride(0),
        m_orig,
        k_in,
        BLOCK_K=block_k,
        num_warps=8 if block_k >= 2048 else 4,
    )
    return q_out, s_out


_B4_ROT_BUF_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def clear_triton_epilogue_caches() -> None:
    """PROP-61C (Fix 61-4): Free reusable L2-resident FP16 staging buffers between pipeline stages."""
    _B4_ROT_BUF_CACHE.clear()


def triton_fused_b4_quant_int8(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-20B + PROP-61C (Fix 61-4): Single-pass L2-resident B4^{⊗4} ConvRot + INT8 quant (`K % 256 == 0`)."""
    x_c = x_2d.contiguous()
    m_orig, k_in = int(x_c.shape[0]), int(x_c.shape[1])
    if k_in % 256 != 0:
        raise ValueError(f"triton_fused_b4_quant_int8 requires K % 256 == 0, got K={k_in}")
    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=x_c.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=x_c.device)

    cm = 2048 if k_in >= 7168 else 4096
    cm_alloc = min(cm, max(256, m_pad))
    dev_idx = int(x_c.device.index or 0)
    buf_key = (dev_idx, cm, k_in)
    rot_buf = _B4_ROT_BUF_CACHE.get(buf_key)
    if rot_buf is None or rot_buf.device != x_c.device or rot_buf.shape[0] < cm_alloc:
        rot_buf = torch.empty((cm, k_in), dtype=torch.float16, device=x_c.device)
        _B4_ROT_BUF_CACHE[buf_key] = rot_buf

    block_k = 1024
    grid_k = triton.cdiv(k_in, block_k)
    for s in range(0, m_pad, cm):
        e = min(s + cm, m_pad)
        m_chunk = e - s
        m_valid = max(0, min(m_orig - s, m_chunk))
        rb = rot_buf[:m_chunk]
        x_slice = x_c[s : s + max(1, m_valid)]
        _b4_fp16_amax_kernel[(m_chunk,)](
            x_slice,
            rb,
            s_out[s:e],
            x_c.stride(0),
            rb.stride(0),
            m_valid,
            k_in,
            num_warps=4,
        )
        _quant_fp16_with_scale_kernel[(m_chunk, grid_k)](
            rb,
            s_out[s:e],
            q_out[s:e],
            rb.stride(0),
            q_out.stride(0),
            m_valid,
            k_in,
            BLOCK_K=block_k,
            num_warps=4,
        )
    return q_out, s_out


def triton_fused_swiglu_b4_quant_int8(
    fc1_out_2d: torch.Tensor,
    audio_span: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """PROP-20B: Fused SwiGLU `[val|gate]` + B4^{⊗4} ConvRot + dynamic INT8 quant (+ exact BF16 audio span)."""
    x_c = fc1_out_2d.contiguous()
    m_orig, k_2x = int(x_c.shape[0]), int(x_c.shape[1])
    k_mid = k_2x // 2
    if k_2x % 2 != 0 or k_mid % 256 != 0:
        raise ValueError(f"triton_fused_swiglu_b4_quant_int8 requires even K with K/2 % 256 == 0, got K={k_2x}")
    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=x_c.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=x_c.device)

    save_aud = False
    a0, a1 = 0, 0
    aud_rot: torch.Tensor | None = None
    if audio_span is not None:
        a0 = max(0, int(audio_span[0]))
        a1 = min(m_orig, int(audio_span[1]))
        if a1 > a0:
            save_aud = True
            aud_rot = torch.empty((a1 - a0, k_mid), dtype=x_c.dtype, device=x_c.device)

    aud_ptr = aud_rot if aud_rot is not None else x_c
    aud_stride = aud_rot.stride(0) if aud_rot is not None else 0
    _fused_swiglu_b4_quant_int8_kernel[(m_pad,)](
        x_c,
        q_out,
        s_out,
        aud_ptr,
        x_c.stride(0),
        q_out.stride(0),
        aud_stride,
        m_orig,
        k_mid,
        a0,
        a1,
        SAVE_AUD_ROT=save_aud,
        num_warps=4,
    )
    return q_out, s_out, aud_rot


def triton_int32_rescale_epilogue(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_buf: torch.Tensor,
    m_valid: int,
    row_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-pass `INT32 -> FP32 * x_scale * w_scale + bias -> out_buf` (supports contiguous or scatter rows)."""
    n_out = int(acc_i32.shape[1])
    ws_1d = w_scale.reshape(-1).contiguous()
    per_ch = ws_1d.numel() == n_out
    has_bias = bias is not None
    b_ptr = bias.contiguous() if bias is not None else ws_1d
    use_idx = row_indices is not None
    idx_ptr = row_indices.contiguous() if row_indices is not None else x_scale

    block_m, block_n = 32, 128
    grid = (triton.cdiv(m_valid, block_m), triton.cdiv(n_out, block_n))
    _int32_rescale_epilogue_kernel[grid](
        acc_i32,
        x_scale,
        ws_1d,
        b_ptr,
        out_buf,
        idx_ptr,
        acc_i32.stride(0),
        out_buf.stride(0),
        m_valid,
        n_out,
        HAS_BIAS=has_bias,
        PER_CH_WS=per_ch,
        USE_ROW_IDX=use_idx,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_buf


def triton_rmsnorm_adaln_fwd(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor | None,
    scale_tbl: torch.Tensor,
    shift_tbl: torch.Tensor,
    adaln_indices: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    """PROP-20A: Zero-materialization `RMSNorm(x) * (1 + scale[idx]) + shift[idx]`."""
    orig_shape = hidden_states.shape
    x_2d = hidden_states.reshape(-1, orig_shape[-1]).contiguous()
    m_rows, d_dim = int(x_2d.shape[0]), int(x_2d.shape[1])
    out = torch.empty_like(x_2d)

    # Support non-contiguous `AdalnTableModulation.chunk(6)` views via explicit strides (Fix 20-1)
    sc = scale_tbl if scale_tbl.stride(-1) == 1 else scale_tbl.contiguous()
    sh = shift_tbl if shift_tbl.stride(-1) == 1 else shift_tbl.contiguous()
    idx = adaln_indices.reshape(-1).contiguous()
    if idx.numel() != m_rows and orig_shape[0] > 1 and idx.numel() == orig_shape[1]:
        idx = idx.repeat(orig_shape[0])
    has_w = norm_weight is not None
    w_ptr = norm_weight.contiguous() if has_w else x_2d

    _rmsnorm_adaln_fwd_kernel[(m_rows,)](
        x_2d,
        w_ptr,
        sc,
        sh,
        idx,
        out,
        x_2d.stride(0),
        out.stride(0),
        sc.stride(0),
        sh.stride(0),
        d_dim,
        float(eps),
        HAS_WEIGHT=has_w,
        BLOCK_D=1024,
        num_warps=4,
    )
    return out.view(orig_shape)


def triton_residual_gate_rmsnorm_adaln_fwd(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate_tbl: torch.Tensor,
    norm_weight: torch.Tensor | None,
    scale_tbl: torch.Tensor,
    shift_tbl: torch.Tensor,
    adaln_indices: torch.Tensor,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-20A: In-place `residual += gate[idx] * branch_out`, fused with `RMSNorm + AdaLN` for next sublayer."""
    orig_shape = residual.shape
    res_2d = residual.reshape(-1, orig_shape[-1])
    if not res_2d.is_contiguous():
        res_2d = res_2d.contiguous()
    br_2d = branch_out.reshape(-1, orig_shape[-1]).contiguous()
    m_rows, d_dim = int(res_2d.shape[0]), int(res_2d.shape[1])
    out = torch.empty_like(res_2d)

    gt = gate_tbl if gate_tbl.stride(-1) == 1 else gate_tbl.contiguous()
    sc = scale_tbl if scale_tbl.stride(-1) == 1 else scale_tbl.contiguous()
    sh = shift_tbl if shift_tbl.stride(-1) == 1 else shift_tbl.contiguous()
    idx = adaln_indices.reshape(-1).contiguous()
    if idx.numel() != m_rows and orig_shape[0] > 1 and idx.numel() == orig_shape[1]:
        idx = idx.repeat(orig_shape[0])
    has_w = norm_weight is not None
    w_ptr = norm_weight.contiguous() if has_w else res_2d

    _residual_gate_rmsnorm_adaln_fwd_kernel[(m_rows,)](
        res_2d,
        br_2d,
        gt,
        w_ptr,
        sc,
        sh,
        idx,
        out,
        res_2d.stride(0),
        br_2d.stride(0),
        out.stride(0),
        gt.stride(0),
        sc.stride(0),
        sh.stride(0),
        d_dim,
        float(eps),
        HAS_WEIGHT=has_w,
        BLOCK_D=1024,
        num_warps=4,
    )
    return res_2d.view(orig_shape), out.view(orig_shape)


def triton_residual_gate_add_inplace(
    residual: torch.Tensor,
    branch_out: torch.Tensor,
    gate_tbl: torch.Tensor,
    adaln_indices: torch.Tensor,
) -> torch.Tensor:
    """PROP-20A: Zero-materialization in-place `residual += gate[idx] * branch_out`."""
    orig_shape = residual.shape
    res_2d = residual.reshape(-1, orig_shape[-1])
    if not res_2d.is_contiguous():
        res_2d = res_2d.contiguous()
    br_2d = branch_out.reshape(-1, orig_shape[-1]).contiguous()
    m_rows, d_dim = int(res_2d.shape[0]), int(res_2d.shape[1])
    gt = gate_tbl if gate_tbl.stride(-1) == 1 else gate_tbl.contiguous()
    idx = adaln_indices.reshape(-1).contiguous()
    if idx.numel() != m_rows and orig_shape[0] > 1 and idx.numel() == orig_shape[1]:
        idx = idx.repeat(orig_shape[0])

    _residual_gate_add_inplace_kernel[(m_rows,)](
        res_2d,
        br_2d,
        gt,
        idx,
        res_2d.stride(0),
        br_2d.stride(0),
        gt.stride(0),
        d_dim,
        BLOCK_D=1024,
        num_warps=4,
    )
    return res_2d.view(orig_shape)


def triton_qkv_qknorm_rope_hnd_fwd(
    qkv: torch.Tensor,
    num_heads: int,
    head_dim: int,
    norm_q_weight: torch.Tensor | None = None,
    norm_k_weight: torch.Tensor | None = None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    eps: float = 1e-5,
    v_out_dtype: torch.dtype | None = None,
    out_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-27A: Single-pass fused QKV split + QK RMSNorm + 3D-RoPE -> direct `(B, H, S, D)` HND."""
    qkv_c = qkv.contiguous()
    bsz, seq_len, inner_3x = int(qkv_c.shape[0]), int(qkv_c.shape[1]), int(qkv_c.shape[2])
    if inner_3x != 3 * num_heads * head_dim:
        raise ValueError(f"Expected qkv last dim {3 * num_heads * head_dim}, got {inner_3x}")
    if head_dim not in (64, 128):
        raise ValueError(f"triton_qkv_qknorm_rope_hnd_fwd expects head_dim in (64, 128), got {head_dim}")

    if out_tensors is not None:
        q_out, k_out, v_out = out_tensors
    else:
        q_out = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
        k_out = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=qkv_c.dtype, device=qkv_c.device)
        v_dt = v_out_dtype if v_out_dtype is not None else qkv_c.dtype
        v_out = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=v_dt, device=qkv_c.device)

    has_rope = rotary_emb is not None
    if has_rope:
        assert rotary_emb is not None
        cos_t = rotary_emb[0].contiguous()
        sin_t = rotary_emb[1].contiguous()
        rot_dim = int(cos_t.shape[-1])
        half_rot = rot_dim // 2
        if rot_dim <= 0 or rot_dim > head_dim or rot_dim % 2 != 0:
            raise ValueError(f"Invalid rotary_dim={rot_dim} for head_dim={head_dim}")
        half_pow2 = 1 << (half_rot - 1).bit_length()
        pass_len = head_dim - rot_dim
        pass_pow2 = max(16, 1 << (pass_len - 1).bit_length()) if pass_len > 0 else 16
        stride_cos_s = cos_t.stride(0)
        stride_sin_s = sin_t.stride(0)
    else:
        cos_t = qkv_c
        sin_t = qkv_c
        half_rot = 16
        half_pow2 = 16
        pass_pow2 = 16
        stride_cos_s = 0
        stride_sin_s = 0

    has_nq = norm_q_weight is not None
    has_nk = norm_k_weight is not None
    nq_ptr = norm_q_weight.contiguous() if has_nq else qkv_c
    nk_ptr = norm_k_weight.contiguous() if has_nk else qkv_c

    block_s = 8
    grid = (triton.cdiv(seq_len, block_s), num_heads, bsz)
    _qkv_qknorm_rope_hnd_kernel[grid](
        qkv_c,
        nq_ptr,
        nk_ptr,
        cos_t,
        sin_t,
        q_out,
        k_out,
        v_out,
        qkv_c.stride(0),
        qkv_c.stride(1),
        stride_cos_s,
        stride_sin_s,
        q_out.stride(0),
        q_out.stride(1),
        q_out.stride(2),
        seq_len,
        num_heads,
        float(eps),
        HAS_ROPE=has_rope,
        HAS_NORM_Q=has_nq,
        HAS_NORM_K=has_nk,
        HEAD_DIM=head_dim,
        HALF_ROT=half_rot,
        HALF_POW2=half_pow2,
        PASS_POW2=pass_pow2,
        BLOCK_S=block_s,
        num_warps=4,
    )
    return q_out, k_out, v_out


def triton_int32_swiglu_b4_quant_int8(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    m_orig: int | None = None,
    rot_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-57A (Fix 57-1): L2-resident 2-stage fused Int32 -> SwiGLU -> B4^{⊗4} -> INT8 quant.

    Reads `acc_i32` (`[M_pad, 2 * K_mid]`, int32) ONCE, computes `h * silu(g)` + exact `B4^{⊗4}`
    in FP32 registers, stages rotated FP16 (`32 MiB` for `chunk_m=2048`, 100% L2-resident on RTX 4090)
    with on-the-fly `row_amax`, and quantizes to `int8` `[M_pad, K_mid]` + `float32` `[M_pad]`.
    """
    m_pad, n_full = int(acc_i32.shape[0]), int(acc_i32.shape[1])
    if n_full % 512 != 0:
        raise ValueError(f"triton_int32_swiglu_b4_quant_int8 requires N % 512 == 0, got {n_full}")
    k_mid = n_full // 2
    m_valid = m_pad if m_orig is None else int(m_orig)
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws

    if rot_buf is None or rot_buf.shape[0] < m_pad or rot_buf.shape[1] != k_mid or rot_buf.device != acc_i32.device:
        rot_fp16 = torch.empty((m_pad, k_mid), dtype=torch.float16, device=acc_i32.device)
    else:
        rot_fp16 = rot_buf[:m_pad]

    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=acc_i32.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=acc_i32.device)

    _int32_swiglu_b4_fp16_amax_kernel[(m_pad,)](
        acc_i32,
        xs,
        ws,
        b_ptr,
        rot_fp16,
        s_out,
        acc_i32.stride(0),
        rot_fp16.stride(0),
        m_valid,
        k_mid,
        HAS_BIAS=has_bias,
        num_warps=4,
    )
    block_k = 1024
    _quant_fp16_with_scale_kernel[(m_pad, triton.cdiv(k_mid, block_k))](
        rot_fp16,
        s_out,
        q_out,
        rot_fp16.stride(0),
        q_out.stride(0),
        m_valid,
        k_mid,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return q_out, s_out


def triton_int32_lora_swiglu_b4_quant_int8(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    lora_mid: torch.Tensor | None = None,
    lora_b: torch.Tensor | None = None,
    lora_scale: float = 1.0,
    m_orig: int | None = None,
    rot_buf: torch.Tensor | None = None,
    lora_buf: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-61A (Fix 61-1): Fused Int32 + LoRA -> SwiGLU -> B4^{⊗4} -> INT8 quant for DiT FFN."""
    m_pad, n_full = int(acc_i32.shape[0]), int(acc_i32.shape[1])
    if n_full % 512 != 0:
        raise ValueError(f"triton_int32_lora_swiglu_b4_quant_int8 requires N % 512 == 0, got {n_full}")
    k_mid = n_full // 2
    m_valid = m_pad if m_orig is None else int(m_orig)
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws
    has_lora = (lora_mid is not None) and (lora_b is not None) and (lora_mid.numel() > 0) and (lora_b.numel() > 0)

    if rot_buf is None or rot_buf.shape[0] < m_pad or rot_buf.shape[1] != k_mid or rot_buf.device != acc_i32.device:
        rot_fp16 = torch.empty((m_pad, k_mid), dtype=torch.float16, device=acc_i32.device)
    else:
        rot_fp16 = rot_buf[:m_pad]

    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=acc_i32.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=acc_i32.device)

    use_inline_tc = (
        has_lora
        and lora_mid is not None
        and lora_b is not None
        and int(lora_mid.shape[1]) >= 32
        and (int(lora_mid.shape[1]) % 32 == 0)
    )
    if use_inline_tc:
        assert lora_mid is not None and lora_b is not None
        mid_c = lora_mid.to(torch.bfloat16).contiguous()
        lb_c = lora_b.to(torch.bfloat16).contiguous()
        r_rank = int(mid_c.shape[1])
        _int32_lora_inline_swiglu_b4_fp16_amax_kernel[(triton.cdiv(m_valid, 16),)](
            acc_i32,
            xs,
            ws,
            b_ptr,
            mid_c,
            lb_c,
            float(lora_scale),
            rot_fp16,
            s_out,
            acc_i32.stride(0),
            mid_c.stride(0),
            lb_c.stride(0),
            rot_fp16.stride(0),
            m_valid,
            k_mid,
            R_LORA=r_rank,
            HAS_BIAS=has_bias,
            HAS_LORA=True,
            num_warps=4,
            num_stages=1,
        )
        if m_valid < m_pad:
            s_out[m_valid:].fill_(1.0)
    else:
        if has_lora:
            assert lora_mid is not None and lora_b is not None
            mid_c = lora_mid.to(torch.bfloat16)
            lb_c = lora_b.to(torch.bfloat16)
            if lora_buf is not None and lora_buf.shape[0] >= m_valid and lora_buf.shape[1] == n_full:
                lora_out = lora_buf[:m_valid]
                torch.mm(mid_c, lb_c.t(), out=lora_out)
            else:
                lora_out = torch.mm(mid_c, lb_c.t())
            if abs(float(lora_scale) - 1.0) > 1e-6:
                lora_out.mul_(float(lora_scale))
            l_ptr = lora_out
            stride_lm = lora_out.stride(0)
        else:
            l_ptr = ws
            stride_lm = 0
        _int32_lora_add_swiglu_b4_fp16_amax_kernel[(m_pad,)](
            acc_i32,
            xs,
            ws,
            b_ptr,
            l_ptr,
            rot_fp16,
            s_out,
            acc_i32.stride(0),
            stride_lm,
            rot_fp16.stride(0),
            m_valid,
            k_mid,
            HAS_BIAS=has_bias,
            HAS_LORA=has_lora,
            num_warps=4,
        )

    block_k = 1024
    _quant_fp16_with_scale_kernel[(m_pad, triton.cdiv(k_mid, block_k))](
        rot_fp16,
        s_out,
        q_out,
        rot_fp16.stride(0),
        q_out.stride(0),
        m_valid,
        k_mid,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return q_out, s_out


def triton_int32_qkv_lora_qknorm_rope_hnd(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    m_valid: int,
    bias: torch.Tensor | None = None,
    lora_qkv: torch.Tensor | None = None,
    norm_q_weight: torch.Tensor | None = None,
    norm_k_weight: torch.Tensor | None = None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    eps: float = 1e-5,
    out_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    v_bf16_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-61B (Fix 61-2/61-3): Fused Int32 + LoRA + QK RMSNorm + 3D-RoPE -> direct HND (+ optional BF16 V)."""
    q_out, k_out, v_out = out_tensors
    q_h = q_out[0]
    k_h = k_out[0]
    v_h = v_out[0]
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    per_ch_ws = ws.numel() > 1
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws
    has_lora = lora_qkv is not None
    l_ptr = lora_qkv.contiguous() if has_lora else ws
    stride_lora_s = l_ptr.stride(0) if has_lora else 0

    write_v_bf16 = v_bf16_out is not None
    vb_h = v_bf16_out[0] if write_v_bf16 else v_h
    stride_vb_h = vb_h.stride(0) if write_v_bf16 else 0
    stride_vb_s = vb_h.stride(1) if write_v_bf16 else 0

    has_rope = rotary_emb is not None
    if has_rope:
        assert rotary_emb is not None
        cos_t = rotary_emb[0].contiguous()
        sin_t = rotary_emb[1].contiguous()
        rot_dim = int(cos_t.shape[-1])
        half_rot = rot_dim // 2
        half_pow2 = 1 << (half_rot - 1).bit_length()
        pass_len = head_dim - rot_dim
        pass_pow2 = max(16, 1 << (pass_len - 1).bit_length()) if pass_len > 0 else 16
        stride_cos_s = cos_t.stride(0)
        stride_sin_s = sin_t.stride(0)
    else:
        cos_t = ws
        sin_t = ws
        half_rot = 16
        half_pow2 = 16
        pass_pow2 = 16
        stride_cos_s = 0
        stride_sin_s = 0

    has_nq = norm_q_weight is not None
    has_nk = norm_k_weight is not None
    nq_ptr = norm_q_weight.contiguous() if has_nq else ws
    nk_ptr = norm_k_weight.contiguous() if has_nk else ws

    block_s = 8
    grid = (triton.cdiv(m_valid, block_s), num_heads)
    _int32_qkv_lora_qknorm_rope_hnd_kernel[grid](
        acc_i32,
        xs,
        ws,
        b_ptr,
        l_ptr,
        nq_ptr,
        nk_ptr,
        cos_t,
        sin_t,
        q_h,
        k_h,
        v_h,
        vb_h,
        acc_i32.stride(0),
        stride_lora_s,
        stride_cos_s,
        stride_sin_s,
        q_h.stride(0),
        q_h.stride(1),
        stride_vb_h,
        stride_vb_s,
        m_valid,
        num_heads,
        float(eps),
        HAS_BIAS=has_bias,
        HAS_LORA=has_lora,
        PER_CH_WS=per_ch_ws,
        HAS_ROPE=has_rope,
        HAS_NORM_Q=has_nq,
        HAS_NORM_K=has_nk,
        WRITE_V_BF16=write_v_bf16,
        HEAD_DIM=head_dim,
        HALF_ROT=half_rot,
        HALF_POW2=half_pow2,
        PASS_POW2=pass_pow2,
        BLOCK_S=block_s,
        num_warps=4,
    )
    return q_out, k_out, v_out

