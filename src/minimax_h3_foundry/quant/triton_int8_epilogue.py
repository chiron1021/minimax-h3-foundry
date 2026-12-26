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
            tl.store(r_row + off_k + offs, y.to(Rot_ptr.dtype.element_ty))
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
        """PROP-66B (Fix 66-3): Coalesced LB_T [R, 2*K_mid] Inline TC Int32 + LoRA -> SwiGLU -> B4^{⊗4} + row scale (`M_blk=16`, zero reg spill!)."""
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
                for off_r in range(0, R_LORA, 32):
                    offs_r = off_r + tl.arange(0, 32)
                    mid_sub = (
                        tl.load(Mid_ptr + rows[:, None] * stride_mm + offs_r[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
                        * alpha
                    ).to(tl.bfloat16)
                    # LB_T is [R_LORA, 2*K_mid] row-major (stride_lbn = stride along R, stride 1 along cols!)
                    lb_h = tl.load(LB_ptr + offs_r[:, None] * stride_lbn + cols_h[None, :]).to(tl.bfloat16)
                    h = tl.dot(mid_sub, lb_h, acc=h)
                    lb_g = tl.load(LB_ptr + offs_r[:, None] * stride_lbn + cols_g[None, :]).to(tl.bfloat16)
                    g = tl.dot(mid_sub, lb_g, acc=g)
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
            tl.store(Rot_ptr + rows[:, None] * stride_rm + cols_h[None, :], v.to(Rot_ptr.dtype.element_ty), mask=mask_m[:, None])

        scale = tl.maximum(row_max, 1e-6) / 127.0
        tl.store(OutS_ptr + rows, scale, mask=mask_m)

    @triton.jit
    def _int32_lora_inline_swiglu_b4_colsplit_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Mid_ptr,
        LB_ptr,
        alpha,
        Rot_ptr,
        SPart_ptr,
        stride_am,
        stride_mm,
        stride_lbn,
        stride_rm,
        stride_sp_m,
        M_orig,
        K_mid,
        R_LORA: tl.constexpr,
        N_COL_SPLITS: tl.constexpr,
        BLOCKS_PER_SPLIT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_LORA: tl.constexpr,
    ):
        """PROP-75B (Fix 75-2): 2D grid `(cdiv(sub_m,16), 8) = 256` CTAs for L2-hot `sub_m=512` `fp32` `rot_buf` (-205 MiB VRAM!)."""
        pid_m = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_m * 16 + tl.arange(0, 16)
        mask_m = rows < M_orig
        offs_k = tl.arange(0, 256)
        xs = tl.load(XS_ptr + rows, mask=mask_m, other=0.0).to(tl.float32)[:, None]

        row_max = tl.zeros([16], dtype=tl.float32)
        base_k = pid_c * BLOCKS_PER_SPLIT * 256
        for b_i in range(0, BLOCKS_PER_SPLIT):
            off_k = base_k + b_i * 256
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
                for off_r in range(0, R_LORA, 32):
                    offs_r = off_r + tl.arange(0, 32)
                    mid_sub = (
                        tl.load(Mid_ptr + rows[:, None] * stride_mm + offs_r[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
                        * alpha
                    ).to(tl.bfloat16)
                    lb_h = tl.load(LB_ptr + offs_r[:, None] * stride_lbn + cols_h[None, :]).to(tl.bfloat16)
                    h = tl.dot(mid_sub, lb_h, acc=h)
                    lb_g = tl.load(LB_ptr + offs_r[:, None] * stride_lbn + cols_g[None, :]).to(tl.bfloat16)
                    g = tl.dot(mid_sub, lb_g, acc=g)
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
            tl.store(Rot_ptr + rows[:, None] * stride_rm + cols_h[None, :], v.to(Rot_ptr.dtype.element_ty), mask=mask_m[:, None])

        tl.store(SPart_ptr + rows * stride_sp_m + pid_c, row_max, mask=mask_m)

    @triton.jit
    def _quant_rot_reduce_scale_kernel(
        Rot_ptr,
        SPart_ptr,
        OutS_ptr,
        Q_ptr,
        stride_rm,
        stride_sp_m,
        stride_qm,
        M_orig,
        K_mid,
        N_COL_SPLITS: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """PROP-75B (Fix 75-2 Stage 2): Reduce `N_COL_SPLITS` partial maxes in registers + L2-hot FP32->INT8 quant."""
        row = tl.program_id(0)
        pid_k = tl.program_id(1)
        cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = cols < K_mid
        if row >= M_orig:
            if pid_k == 0:
                tl.store(OutS_ptr + row, 1.0)
            tl.store(Q_ptr + row * stride_qm + cols, tl.zeros([BLOCK_K], dtype=tl.int8), mask=mask)
            return
        sp_offs = tl.arange(0, N_COL_SPLITS)
        row_max = tl.max(tl.load(SPart_ptr + row * stride_sp_m + sp_offs).to(tl.float32), axis=0)
        scale = tl.maximum(row_max, 1e-6) / 127.0
        if pid_k == 0:
            tl.store(OutS_ptr + row, scale)
        inv_scale = 1.0 / scale
        y = tl.load(Rot_ptr + row * stride_rm + cols, mask=mask, other=0.0).to(tl.float32)
        q = tl.extra.cuda.libdevice.rint(y * inv_scale)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
        tl.store(Q_ptr + row * stride_qm + cols, q, mask=mask)

    @triton.jit
    def _hnd_b4_bf16_amax_kernel(
        X_hnd_ptr,
        Rot_ptr,
        S_ptr,
        stride_xh,
        stride_xs,
        stride_rm,
        S_offset,
        M_orig,
        H_PAIRS: tl.constexpr,
    ):
        """PROP-75A (Fix 75-1): Read 2 adjacent heads directly from HND `[1, H, S, 128]`, apply `B4^{⊗4}`, store L2 BF16 + scale."""
        row = tl.program_id(0)
        if row >= M_orig:
            tl.store(S_ptr + row, 1.0)
            return
        offs_d = tl.arange(0, 128)
        offs_256 = tl.arange(0, 256)
        s_row = S_offset + row
        x_s_base = X_hnd_ptr + s_row * stride_xs
        r_row = Rot_ptr + row * stride_rm
        row_max = 0.0
        for p in range(0, H_PAIRS):
            h0 = 2 * p
            h1 = h0 + 1
            v0 = tl.load(x_s_base + h0 * stride_xh + offs_d).to(tl.float32)
            v1 = tl.load(x_s_base + h1 * stride_xh + offs_d).to(tl.float32)
            x256 = tl.reshape(tl.trans(tl.join(v0, v1)), (256,))
            y = _b4_256_butterfly(x256)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))
            tl.store(r_row + p * 256 + offs_256, y.to(Rot_ptr.dtype.element_ty))
        tl.store(S_ptr + row, tl.maximum(row_max, 1e-6) / 127.0)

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
            tl.store(rot_row + cols_h, y.to(Rot_ptr.dtype.element_ty))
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
    def _zone_b1_splitkv_part_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        O_part_ptr,
        LSE_part_ptr,
        stride_qz,
        stride_qh,
        stride_qn,
        stride_kz,
        stride_kh,
        stride_kn,
        stride_vz,
        stride_vh,
        stride_vn,
        stride_op_bh,
        stride_op_sp,
        stride_op_m,
        stride_lp_bh,
        stride_lp_sp,
        q_len,
        kv_len,
        split_len,
        sm_scale_log2,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """PROP-71B (Fix 71-4): L2-shared standard FlashDecoding Split-KV Zone-B1 (`pid_m` fastest -> L2 K/V sharing!)."""
        pid_m = tl.program_id(0)
        pid_sp = tl.program_id(1)
        pid_bh = tl.program_id(2)
        off_z = pid_bh // H
        off_h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q_base = Q_ptr + off_z * stride_qz + off_h * stride_qh
        k_base = K_ptr + off_z * stride_kz + off_h * stride_kh
        v_base = V_ptr + off_z * stride_vz + off_h * stride_vh

        q = tl.load(q_base + offs_m[:, None] * stride_qn + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        kv_start = pid_sp * split_len
        kv_end = tl.minimum(kv_start + split_len, kv_len)
        for start_n in range(kv_start, kv_end, BLOCK_N):
            cur_n = start_n + offs_n
            mask_n = cur_n < kv_end
            k = tl.load(k_base + cur_n[:, None] * stride_kn + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.bfloat16)
            qk = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(mask_n[None, :], p, 0.0)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + cur_n[:, None] * stride_vn + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            p_vdt = p.to(v.dtype)
            acc = tl.dot(p_vdt, v, acc=acc, out_dtype=tl.float32)
            m_i = m_ij

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_norm = acc * inv_l[:, None]
        lse = tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -1.0e30)

        op_base = O_part_ptr + pid_bh * stride_op_bh + pid_sp * stride_op_sp
        lp_base = LSE_part_ptr + pid_bh * stride_lp_bh + pid_sp * stride_lp_sp
        tl.store(op_base + offs_m[:, None] * stride_op_m + offs_d[None, :], o_norm, mask=mask_m[:, None])
        tl.store(lp_base + offs_m, lse, mask=mask_m)

    @triton.jit
    def _zone_b1_splitkv_merge_kernel(
        O_part_ptr,
        LSE_part_ptr,
        Out_ptr,
        stride_op_bh,
        stride_op_sp,
        stride_op_m,
        stride_lp_bh,
        stride_lp_sp,
        stride_oz,
        stride_oh,
        stride_on,
        q_len,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        N_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """PROP-71B (Fix 71-4): Exact FP32 LSE reduction across N_SPLITS partial Zone-B1 outputs."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_z = pid_bh // H
        off_h = pid_bh % H
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < q_len
        offs_d = tl.arange(0, HEAD_DIM)

        lp_bh = LSE_part_ptr + pid_bh * stride_lp_bh
        op_bh = O_part_ptr + pid_bh * stride_op_bh
        m_max = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        for sp in range(0, N_SPLITS):
            lse_s = tl.load(lp_bh + sp * stride_lp_sp + offs_m, mask=mask_m, other=-1.0e30)
            m_max = tl.maximum(m_max, lse_s)

        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        l_sum = tl.zeros([BLOCK_M], dtype=tl.float32)
        for sp in range(0, N_SPLITS):
            lse_s = tl.load(lp_bh + sp * stride_lp_sp + offs_m, mask=mask_m, other=-1.0e30)
            w = tl.math.exp2(lse_s - m_max)
            o_s = tl.load(op_bh + sp * stride_op_sp + offs_m[:, None] * stride_op_m + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            acc += o_s * w[:, None]
            l_sum += w

        out = acc / tl.maximum(l_sum[:, None], 1e-12)
        o_base = Out_ptr + off_z * stride_oz + off_h * stride_oh
        tl.store(o_base + offs_m[:, None] * stride_on + offs_d[None, :], out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _rgb_fp16_to_nv12_uint8_kernel(
        In_ptr,
        Out_ptr,
        stride_in_c,
        stride_in_t,
        stride_in_h,
        stride_out_t,
        stride_out_h,
        mean_r,
        mean_g,
        mean_b,
        std_r,
        std_g,
        std_b,
        H,
        W,
        BLOCK_H2: tl.constexpr,
        BLOCK_W2: tl.constexpr,
    ):
        """PROP-69B (Fix 69-4): Fused GPU denorm + BT.709 limited-range RGB -> NV12 `(T, H*3//2, W)` uint8."""
        pid_w2 = tl.program_id(0)
        pid_h2 = tl.program_id(1)
        pid_t = tl.program_id(2)

        h2 = H // 2
        w2 = W // 2
        offs_h2 = pid_h2 * BLOCK_H2 + tl.arange(0, BLOCK_H2)
        offs_w2 = pid_w2 * BLOCK_W2 + tl.arange(0, BLOCK_W2)
        mask_2 = (offs_h2[:, None] < h2) & (offs_w2[None, :] < w2)

        y0 = offs_h2 * 2
        y1 = y0 + 1
        x0 = offs_w2 * 2
        x1 = x0 + 1

        in_t = In_ptr + pid_t * stride_in_t
        in_r = in_t
        in_g = in_t + stride_in_c
        in_b = in_t + 2 * stride_in_c

        off00 = y0[:, None] * stride_in_h + x0[None, :]
        off01 = y0[:, None] * stride_in_h + x1[None, :]
        off10 = y1[:, None] * stride_in_h + x0[None, :]
        off11 = y1[:, None] * stride_in_h + x1[None, :]

        r00 = tl.minimum(tl.maximum(tl.load(in_r + off00, mask=mask_2, other=0.0).to(tl.float32) * std_r + mean_r, 0.0), 1.0)
        r01 = tl.minimum(tl.maximum(tl.load(in_r + off01, mask=mask_2, other=0.0).to(tl.float32) * std_r + mean_r, 0.0), 1.0)
        r10 = tl.minimum(tl.maximum(tl.load(in_r + off10, mask=mask_2, other=0.0).to(tl.float32) * std_r + mean_r, 0.0), 1.0)
        r11 = tl.minimum(tl.maximum(tl.load(in_r + off11, mask=mask_2, other=0.0).to(tl.float32) * std_r + mean_r, 0.0), 1.0)

        g00 = tl.minimum(tl.maximum(tl.load(in_g + off00, mask=mask_2, other=0.0).to(tl.float32) * std_g + mean_g, 0.0), 1.0)
        g01 = tl.minimum(tl.maximum(tl.load(in_g + off01, mask=mask_2, other=0.0).to(tl.float32) * std_g + mean_g, 0.0), 1.0)
        g10 = tl.minimum(tl.maximum(tl.load(in_g + off10, mask=mask_2, other=0.0).to(tl.float32) * std_g + mean_g, 0.0), 1.0)
        g11 = tl.minimum(tl.maximum(tl.load(in_g + off11, mask=mask_2, other=0.0).to(tl.float32) * std_g + mean_g, 0.0), 1.0)

        b00 = tl.minimum(tl.maximum(tl.load(in_b + off00, mask=mask_2, other=0.0).to(tl.float32) * std_b + mean_b, 0.0), 1.0)
        b01 = tl.minimum(tl.maximum(tl.load(in_b + off01, mask=mask_2, other=0.0).to(tl.float32) * std_b + mean_b, 0.0), 1.0)
        b10 = tl.minimum(tl.maximum(tl.load(in_b + off10, mask=mask_2, other=0.0).to(tl.float32) * std_b + mean_b, 0.0), 1.0)
        b11 = tl.minimum(tl.maximum(tl.load(in_b + off11, mask=mask_2, other=0.0).to(tl.float32) * std_b + mean_b, 0.0), 1.0)

        # BT.709 limited-range luma Y in [16, 235]
        y_00 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(16.0 + 219.0 * (0.2126 * r00 + 0.7152 * g00 + 0.0722 * b00)), 16.0), 235.0).to(tl.uint8)
        y_01 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(16.0 + 219.0 * (0.2126 * r01 + 0.7152 * g01 + 0.0722 * b01)), 16.0), 235.0).to(tl.uint8)
        y_10 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(16.0 + 219.0 * (0.2126 * r10 + 0.7152 * g10 + 0.0722 * b10)), 16.0), 235.0).to(tl.uint8)
        y_11 = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(16.0 + 219.0 * (0.2126 * r11 + 0.7152 * g11 + 0.0722 * b11)), 16.0), 235.0).to(tl.uint8)

        out_t = Out_ptr + pid_t * stride_out_t
        tl.store(out_t + y0[:, None] * stride_out_h + x0[None, :], y_00, mask=mask_2)
        tl.store(out_t + y0[:, None] * stride_out_h + x1[None, :], y_01, mask=mask_2)
        tl.store(out_t + y1[:, None] * stride_out_h + x0[None, :], y_10, mask=mask_2)
        tl.store(out_t + y1[:, None] * stride_out_h + x1[None, :], y_11, mask=mask_2)

        # 2x2 box-averaged BT.709 limited-range chroma UV in [16, 240], interleaved in rows [H .. H + H//2)
        rm = 0.25 * (r00 + r01 + r10 + r11)
        gm = 0.25 * (g00 + g01 + g10 + g11)
        bm = 0.25 * (b00 + b01 + b10 + b11)
        u_v = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(128.0 + 224.0 * (-0.114572 * rm - 0.385428 * gm + 0.5 * bm)), 16.0), 240.0).to(tl.uint8)
        v_v = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(128.0 + 224.0 * (0.5 * rm - 0.454153 * gm - 0.045847 * bm)), 16.0), 240.0).to(tl.uint8)
        uv_row = (H + offs_h2)[:, None] * stride_out_h
        tl.store(out_t + uv_row + x0[None, :], u_v, mask=mask_2)
        tl.store(out_t + uv_row + x1[None, :], v_v, mask=mask_2)

    @triton.jit
    def _zone_b1_bf16qk_fp16v_attn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Out_ptr,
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
        q_len,
        kv_len,
        sm_scale_log2,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """PROP-66A (Fix 66-1): Exact 1-pass mixed-dtype FlashAttn-2 for Zone-B1 (Q/K BF16, V FP16/BF16)."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        off_z = pid_bh // H
        off_h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n = tl.arange(0, BLOCK_N)

        q_base = Q_ptr + off_z * stride_qz + off_h * stride_qh
        k_base = K_ptr + off_z * stride_kz + off_h * stride_kh
        v_base = V_ptr + off_z * stride_vz + off_h * stride_vh
        o_base = Out_ptr + off_z * stride_oz + off_h * stride_oh

        q = tl.load(q_base + offs_m[:, None] * stride_qn + offs_d[None, :], mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(0, kv_len, BLOCK_N):
            cur_n = start_n + offs_n
            mask_n = cur_n < kv_len
            k_t = tl.load(k_base + cur_n[None, :] * stride_kn + offs_d[:, None], mask=mask_n[None, :], other=0.0).to(tl.bfloat16)
            qk = tl.dot(q, k_t, out_dtype=tl.float32) * sm_scale_log2
            qk = tl.where(mask_n[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(mask_n[None, :], p, 0.0)
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + cur_n[:, None] * stride_vn + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            p_vdt = p.to(v.dtype)
            acc = tl.dot(p_vdt, v, acc=acc, out_dtype=tl.float32)
            m_i = m_ij

        out = acc / tl.maximum(l_i[:, None], 1e-12)
        tl.store(o_base + offs_m[:, None] * stride_on + offs_d[None, :], out.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _int32_qkv_inline_lora_qknorm_rope_hnd_kernel(
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        H_ptr,
        LBT_ptr,
        alpha,
        NormQW_ptr,
        NormKW_ptr,
        Cos_ptr,
        Sin_ptr,
        Q_out_ptr,
        K_out_ptr,
        V_out_ptr,
        stride_acc_s,
        stride_h_s,
        stride_lbt_p,
        stride_lbt_r,
        stride_cos_s,
        stride_sin_s,
        stride_out_h,
        stride_out_s,
        S,
        H,
        eps,
        R_LORA: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        PER_CH_WS: tl.constexpr,
        HAS_ROPE: tl.constexpr,
        HAS_NORM_Q: tl.constexpr,
        HAS_NORM_K: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HALF_ROT: tl.constexpr,
        HALF_POW2: tl.constexpr,
        PASS_POW2: tl.constexpr,
        BLOCK_S: tl.constexpr,
    ):
        """PROP-66A (Fix 66-2): Sequential V->Q->K R_sub=32 inline Block-Diag-3 LoRA (<=24 KB SRAM, 0 MiB lora_scratch!)."""
        pid_s = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        mask_s = offs_s < S

        hd_total = H * HEAD_DIM
        q_col_base = pid_h * HEAD_DIM
        k_col_base = hd_total + q_col_base
        v_col_base = 2 * hd_total + q_col_base

        acc_row_base = Acc_ptr + offs_s[:, None] * stride_acc_s
        h_row_base = H_ptr + offs_s[:, None] * stride_h_s
        out_row_base = pid_h * stride_out_h + offs_s[:, None] * stride_out_s
        xs = tl.load(XS_ptr + offs_s, mask=mask_s, other=0.0).to(tl.float32)[:, None]

        # 1. V: Int32 dequant + bias + inline LoRA (p=2) -> direct HND store
        offs_d = tl.arange(0, HEAD_DIM)
        v_cols = v_col_base + offs_d
        v_acc = tl.load(acc_row_base + v_cols[None, :], mask=mask_s[:, None], other=0).to(tl.float32)
        if PER_CH_WS:
            v_val = v_acc * xs * tl.load(WS_ptr + v_cols).to(tl.float32)[None, :]
        else:
            v_val = v_acc * xs * tl.load(WS_ptr).to(tl.float32)
        if HAS_BIAS:
            v_val = v_val + tl.load(Bias_ptr + v_cols).to(tl.float32)[None, :]
        lb_v_base = LBT_ptr + 2 * stride_lbt_p + q_col_base
        for off_r in range(0, R_LORA, 32):
            offs_r = off_r + tl.arange(0, 32)
            hv = (tl.load(h_row_base + (2 * R_LORA + offs_r)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * alpha).to(tl.bfloat16)
            lbv = tl.load(lb_v_base + offs_r[:, None] * stride_lbt_r + offs_d[None, :]).to(tl.bfloat16)
            v_val = tl.dot(hv, lbv, acc=v_val)
        tl.store(V_out_ptr + out_row_base + offs_d[None, :], v_val.to(V_out_ptr.dtype.element_ty), mask=mask_s[:, None])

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

            # 2. Q: Int32 + bias + inline LoRA (p=0) -> RMSNorm -> split-half RoPE -> HND store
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
            lb_q_base = LBT_ptr + q_col_base
            for off_r in range(0, R_LORA, 32):
                offs_r = off_r + tl.arange(0, 32)
                hq = (tl.load(h_row_base + offs_r[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * alpha).to(tl.bfloat16)
                lb_ql = tl.load(lb_q_base + offs_r[:, None] * stride_lbt_r + offs_h[None, :], mask=mask_h[None, :], other=0.0).to(tl.bfloat16)
                q_lo = tl.dot(hq, lb_ql, acc=q_lo)
                lb_qh = tl.load(lb_q_base + offs_r[:, None] * stride_lbt_r + (HALF_ROT + offs_h)[None, :], mask=mask_h[None, :], other=0.0).to(tl.bfloat16)
                q_hi = tl.dot(hq, lb_qh, acc=q_hi)
                lb_qp = tl.load(lb_q_base + offs_r[:, None] * stride_lbt_r + (rot_end + offs_p)[None, :], mask=mask_p[None, :], other=0.0).to(tl.bfloat16)
                q_ps = tl.dot(hq, lb_qp, acc=q_ps)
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
            tl.store(Q_out_ptr + out_row_base + (rot_end + offs_p)[None, :], q_ps.to(Q_out_ptr.dtype.element_ty), mask=mask_sp)

            # 3. K: Int32 + bias + inline LoRA (p=1) -> RMSNorm -> split-half RoPE -> HND store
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
            lb_k_base = LBT_ptr + stride_lbt_p + q_col_base
            for off_r in range(0, R_LORA, 32):
                offs_r = off_r + tl.arange(0, 32)
                hk = (tl.load(h_row_base + (R_LORA + offs_r)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * alpha).to(tl.bfloat16)
                lb_kl = tl.load(lb_k_base + offs_r[:, None] * stride_lbt_r + offs_h[None, :], mask=mask_h[None, :], other=0.0).to(tl.bfloat16)
                k_lo = tl.dot(hk, lb_kl, acc=k_lo)
                lb_kh = tl.load(lb_k_base + offs_r[:, None] * stride_lbt_r + (HALF_ROT + offs_h)[None, :], mask=mask_h[None, :], other=0.0).to(tl.bfloat16)
                k_hi = tl.dot(hk, lb_kh, acc=k_hi)
                lb_kp = tl.load(lb_k_base + offs_r[:, None] * stride_lbt_r + (rot_end + offs_p)[None, :], mask=mask_p[None, :], other=0.0).to(tl.bfloat16)
                k_ps = tl.dot(hk, lb_kp, acc=k_ps)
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
            lb_q_base = LBT_ptr + q_col_base
            for off_r in range(0, R_LORA, 32):
                offs_r = off_r + tl.arange(0, 32)
                hq = (tl.load(h_row_base + offs_r[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * alpha).to(tl.bfloat16)
                lbq = tl.load(lb_q_base + offs_r[:, None] * stride_lbt_r + offs_d[None, :]).to(tl.bfloat16)
                q_v = tl.dot(hq, lbq, acc=q_v)
            q_v = q_v * tl.rsqrt(tl.sum(q_v * q_v, axis=1) / HEAD_DIM + eps)[:, None]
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
            lb_k_base = LBT_ptr + stride_lbt_p + q_col_base
            for off_r in range(0, R_LORA, 32):
                offs_r = off_r + tl.arange(0, 32)
                hk = (tl.load(h_row_base + (R_LORA + offs_r)[None, :], mask=mask_s[:, None], other=0.0).to(tl.float32) * alpha).to(tl.bfloat16)
                lbk = tl.load(lb_k_base + offs_r[:, None] * stride_lbt_r + offs_d[None, :]).to(tl.bfloat16)
                k_v = tl.dot(hk, lbk, acc=k_v)
            k_v = k_v * tl.rsqrt(tl.sum(k_v * k_v, axis=1) / HEAD_DIM + eps)[:, None]
            if HAS_NORM_K:
                k_v = k_v * tl.load(NormKW_ptr + offs_d).to(tl.float32)[None, :]
            tl.store(K_out_ptr + out_row_base + offs_d[None, :], k_v.to(K_out_ptr.dtype.element_ty), mask=mask_s[:, None])

    @triton.jit
    def _int32_lora_gate_res_add_inplace_kernel(
        Res_ptr,
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Lora_ptr,
        Gate_ptr,
        Idx_ptr,
        stride_rm,
        stride_am,
        stride_lm,
        stride_gk,
        M_valid,
        N,
        aud_a0,
        aud_a1,
        HAS_BIAS: tl.constexpr,
        HAS_LORA: tl.constexpr,
        PER_CH_WS: tl.constexpr,
        HAS_AUDIO: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """PROP-66B (Fix 66-4): Fused `res += gate[idx] * (acc_i32*xs*ws + bias + lora)` skipping `[aud_a0, aud_a1)`."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_valid
        if HAS_AUDIO:
            mask_m = mask_m & ((offs_m < aud_a0) | (offs_m >= aud_a1))
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        acc = tl.load(Acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=mask, other=0).to(tl.float32)
        xs = tl.load(XS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)[:, None]
        if PER_CH_WS:
            ws = tl.load(WS_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
            y = acc * xs * ws
        else:
            y = acc * xs * tl.load(WS_ptr).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        if HAS_LORA:
            y = y + tl.load(Lora_ptr + offs_m[:, None] * stride_lm + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)

        idx = tl.load(Idx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        g = tl.load(Gate_ptr + idx[:, None] * stride_gk + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        res = tl.load(Res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        out = res + g * y
        tl.store(Res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], out.to(Res_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_b4_fp16_amax_kernel(
        X_ptr,
        NW_ptr,
        Rot_ptr,
        S_ptr,
        stride_xm,
        stride_rm,
        M_orig,
        K,
        eps,
        HAS_NW: tl.constexpr,
    ):
        """PROP-68B (Fix 68-2): Single-read FP32 RMSNorm + B4^{⊗4} ConvRot -> L2 FP16 + row_scale (0 norm_hs HBM!)."""
        row = tl.program_id(0)
        offs = tl.arange(0, 256)
        if row >= M_orig:
            tl.store(S_ptr + row, 1.0)
            return
        x_row = X_ptr + row * stride_xm
        r_row = Rot_ptr + row * stride_rm
        sum_sq = 0.0
        for off_k in range(0, K, 256):
            x = tl.load(x_row + off_k + offs).to(tl.float32)
            sum_sq += tl.sum(x * x, axis=0)
        rstd = tl.rsqrt(sum_sq / K + eps)
        row_max = 0.0
        for off_k in range(0, K, 256):
            cols = off_k + offs
            x = tl.load(x_row + cols).to(tl.float32) * rstd
            if HAS_NW:
                x = x * tl.load(NW_ptr + cols).to(tl.float32)
            # Match diffusers `.to(compute_dtype)` rounding before B4 rotation
            x = x.to(tl.float16).to(tl.float32)
            y = _b4_256_butterfly(x)
            row_max = tl.maximum(row_max, tl.max(tl.abs(y), axis=0))
            tl.store(r_row + cols, y.to(tl.float16))
        tl.store(S_ptr + row, tl.maximum(row_max, 1e-6) / 127.0)

    @triton.jit
    def _int32_scale_res_add_fp32_kernel(
        Res_ptr,
        Acc_ptr,
        XS_ptr,
        WS_ptr,
        Bias_ptr,
        Scale2_ptr,
        Out_ptr,
        stride_rm,
        stride_am,
        stride_om,
        M_valid,
        N,
        HAS_BIAS: tl.constexpr,
        PER_CH_WS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """PROP-68B (Fix 68-2): Fused `Out_fp32 = Res_fp32 + (acc_i32*xs*ws + bias) * scale2` (0 out_2d HBM!)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M_valid
        mask_n = offs_n < N
        mask = mask_m[:, None] & mask_n[None, :]

        acc = tl.load(Acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :], mask=mask, other=0).to(tl.float32)
        xs = tl.load(XS_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)[:, None]
        if PER_CH_WS:
            y = acc * xs * tl.load(WS_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        else:
            y = acc * xs * tl.load(WS_ptr).to(tl.float32)
        if HAS_BIAS:
            y = y + tl.load(Bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        sc2 = tl.load(Scale2_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        res = tl.load(Res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :], mask=mask, other=0.0).to(tl.float32)
        out = res + y * sc2
        tl.store(Out_ptr + offs_m[:, None] * stride_om + offs_n[None, :], out.to(Out_ptr.dtype.element_ty), mask=mask)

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


def _get_rot_buf_dtype(is_dit: bool = True) -> torch.dtype:
    """PROP-67A (Gate 67-1 verified): FP32 rot_buf for DiT cures AV-Sync (-134ms, 0ms speed cost), FP16 for VAE."""
    import os

    v = os.environ.get("H3_ROT_BUF_DTYPE", "").strip().lower()
    if v in ("fp16", "float16"):
        return torch.float16
    if v in ("bf16", "bfloat16"):
        return torch.bfloat16
    if v in ("fp32", "float32"):
        return torch.float32
    return torch.float32 if is_dit else torch.float16


def clear_triton_epilogue_caches() -> None:
    """PROP-61C (Fix 61-4): Free reusable L2-resident staging buffers between pipeline stages."""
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

    rot_dt = _get_rot_buf_dtype(is_dit=(k_in >= 7168))
    cm = (1024 if rot_dt == torch.float32 else 2048) if k_in >= 7168 else (2048 if rot_dt == torch.float32 else 4096)
    cm_alloc = min(cm, max(256, m_pad))
    dev_idx = int(x_c.device.index or 0)
    buf_key = (dev_idx, cm, k_in, rot_dt)
    rot_buf = _B4_ROT_BUF_CACHE.get(buf_key)
    if rot_buf is None or rot_buf.device != x_c.device or rot_buf.shape[0] < cm_alloc:
        rot_buf = torch.empty((cm, k_in), dtype=rot_dt, device=x_c.device)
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

    rot_dt = _get_rot_buf_dtype(is_dit=(k_mid >= 7168))
    # PROP-69B (Fix 69-3): 1024-row L2-hot staging (16.0 MiB for VAE FP16 << 72 MB L2 -> -0.453 s/vid bit-exact!)
    sub_m = 1024 if k_mid < 7168 else m_pad
    sub_eff = min(sub_m, m_pad)
    if (
        rot_buf is None
        or rot_buf.shape[0] < sub_eff
        or rot_buf.shape[1] != k_mid
        or rot_buf.device != acc_i32.device
        or rot_buf.dtype != rot_dt
    ):
        rot_fp16 = torch.empty((sub_eff, k_mid), dtype=rot_dt, device=acc_i32.device)
    else:
        rot_fp16 = rot_buf[:sub_eff]

    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=acc_i32.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=acc_i32.device)

    block_k = 1024
    grid_k = triton.cdiv(k_mid, block_k)
    for s0 in range(0, m_pad, sub_eff):
        e0 = min(s0 + sub_eff, m_pad)
        m_sub_pad = e0 - s0
        m_sub_val = max(0, min(m_valid - s0, m_sub_pad))
        rb = rot_fp16[:m_sub_pad]
        acc_sub = acc_i32[s0:e0]
        xs_sub = xs[s0:e0]
        s_sub = s_out[s0:e0]
        q_sub = q_out[s0:e0]
        _int32_swiglu_b4_fp16_amax_kernel[(m_sub_pad,)](
            acc_sub,
            xs_sub,
            ws,
            b_ptr,
            rb,
            s_sub,
            acc_sub.stride(0),
            rb.stride(0),
            m_sub_val,
            k_mid,
            HAS_BIAS=has_bias,
            num_warps=4,
        )
        _quant_fp16_with_scale_kernel[(m_sub_pad, grid_k)](
            rb,
            s_sub,
            q_sub,
            rb.stride(0),
            q_sub.stride(0),
            m_sub_val,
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
    pretransposed_lb_t: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-61A + PROP-75B (Fix 75-2/75-3): 2D col-split L2-hot `sub_m=512` `fp32` `rot_buf` (-205 MiB VRAM!) + hoisted `lb_t`."""
    m_pad, n_full = int(acc_i32.shape[0]), int(acc_i32.shape[1])
    if n_full % 512 != 0:
        raise ValueError(f"triton_int32_lora_swiglu_b4_quant_int8 requires N % 512 == 0, got {n_full}")
    k_mid = n_full // 2
    m_valid = m_pad if m_orig is None else int(m_orig)
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws
    has_lora = (
        (lora_mid is not None)
        and ((lora_b is not None and lora_b.numel() > 0) or (pretransposed_lb_t is not None and pretransposed_lb_t.numel() > 0))
        and (lora_mid.numel() > 0)
    )

    use_inline_tc = (
        has_lora
        and lora_mid is not None
        and int(lora_mid.shape[1]) >= 32
        and (int(lora_mid.shape[1]) % 32 == 0)
    )
    # PROP-75B (Fix 75-2): When K_mid is divisible by 256*8=2048 (e.g. 14336 = 56*256), use 2D grid (cdiv(512,16), 8) = 256 CTAs!
    # Saturates all 128 RTX 4090 SMs while keeping rot_buf at 512x14336 fp32 = 29.4 MiB (100% L2-hot, -205 MiB VRAM!).
    n_col_splits = 8
    use_colsplit = use_inline_tc and (k_mid % (256 * n_col_splits) == 0)
    blocks_per_split = k_mid // (256 * n_col_splits) if use_colsplit else 0

    rot_dt = _get_rot_buf_dtype(is_dit=True)
    cm_rot = 512 if use_colsplit else 4096
    cm_eff = min(cm_rot, m_pad)
    if (
        rot_buf is None
        or rot_buf.shape[0] < cm_eff
        or rot_buf.shape[1] != k_mid
        or rot_buf.device != acc_i32.device
        or rot_buf.dtype != rot_dt
    ):
        rot_fp16 = torch.empty((cm_eff, k_mid), dtype=rot_dt, device=acc_i32.device)
    else:
        rot_fp16 = rot_buf[:cm_eff]

    q_out = torch.empty((m_pad, k_mid), dtype=torch.int8, device=acc_i32.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=acc_i32.device)

    mid_c: torch.Tensor | None = None
    lb_t: torch.Tensor | None = None
    r_rank = 0
    lora_out_full: torch.Tensor | None = None
    dev_idx = int(acc_i32.device.index or 0)
    if use_inline_tc:
        assert lora_mid is not None
        mid_c = lora_mid.to(torch.bfloat16).contiguous()
        r_rank = int(mid_c.shape[1])
        if pretransposed_lb_t is not None:
            lb_t = pretransposed_lb_t
        else:
            assert lora_b is not None
            lbt_key = ("lb_t_ffn", dev_idx, r_rank, n_full)
            lb_t = _B4_ROT_BUF_CACHE.get(lbt_key)
            if lb_t is None or lb_t.device != acc_i32.device:
                lb_t = torch.empty((r_rank, n_full), dtype=torch.bfloat16, device=acc_i32.device)
                _B4_ROT_BUF_CACHE[lbt_key] = lb_t
            lb_t.copy_(lora_b.t())
    elif has_lora:
        assert lora_mid is not None and lora_b is not None
        mid_tmp = lora_mid.to(torch.bfloat16)
        lb_c = lora_b.to(torch.bfloat16)
        if lora_buf is not None and lora_buf.shape[0] >= m_valid and lora_buf.shape[1] == n_full:
            lora_out_full = lora_buf[:m_valid]
            torch.mm(mid_tmp, lb_c.t(), out=lora_out_full)
        else:
            lora_out_full = torch.mm(mid_tmp, lb_c.t())
        if abs(float(lora_scale) - 1.0) > 1e-6:
            lora_out_full.mul_(float(lora_scale))

    spart_buf: torch.Tensor | None = None
    if use_colsplit:
        sp_key = ("ffn_spart", dev_idx, cm_eff, n_col_splits)
        spart_buf = _B4_ROT_BUF_CACHE.get(sp_key)
        if spart_buf is None or spart_buf.device != acc_i32.device:
            spart_buf = torch.empty((cm_eff, n_col_splits), dtype=torch.float32, device=acc_i32.device)
            _B4_ROT_BUF_CACHE[sp_key] = spart_buf

    block_k = 1024
    grid_k = triton.cdiv(k_mid, block_k)
    for s0 in range(0, m_pad, cm_eff):
        e0 = min(s0 + cm_eff, m_pad)
        m_sub_pad = e0 - s0
        m_sub_val = max(0, min(m_valid - s0, m_sub_pad))
        rb = rot_fp16[:m_sub_pad]
        acc_sub = acc_i32[s0:e0]
        xs_sub = xs[s0:e0]
        s_sub = s_out[s0:e0]
        q_sub = q_out[s0:e0]
        if m_sub_val == 0:
            s_sub.fill_(1.0)
            q_sub.zero_()
            continue
        if use_colsplit:
            assert mid_c is not None and lb_t is not None and spart_buf is not None
            mid_sub = mid_c[s0 : s0 + m_sub_val]
            sp_sub = spart_buf[:m_sub_pad]
            _int32_lora_inline_swiglu_b4_colsplit_kernel[(triton.cdiv(m_sub_val, 16), n_col_splits)](
                acc_sub,
                xs_sub,
                ws,
                b_ptr,
                mid_sub,
                lb_t,
                float(lora_scale),
                rb,
                sp_sub,
                acc_sub.stride(0),
                mid_sub.stride(0),
                lb_t.stride(0),
                rb.stride(0),
                sp_sub.stride(0),
                m_sub_val,
                k_mid,
                R_LORA=r_rank,
                N_COL_SPLITS=n_col_splits,
                BLOCKS_PER_SPLIT=blocks_per_split,
                HAS_BIAS=has_bias,
                HAS_LORA=True,
                num_warps=4,
                num_stages=2,
            )
            _quant_rot_reduce_scale_kernel[(m_sub_pad, grid_k)](
                rb,
                sp_sub,
                s_sub,
                q_sub,
                rb.stride(0),
                sp_sub.stride(0),
                q_sub.stride(0),
                m_sub_val,
                k_mid,
                N_COL_SPLITS=n_col_splits,
                BLOCK_K=block_k,
                num_warps=4,
            )
            continue
        if use_inline_tc:
            assert mid_c is not None and lb_t is not None
            mid_sub = mid_c[s0 : s0 + m_sub_val]
            _int32_lora_inline_swiglu_b4_fp16_amax_kernel[(triton.cdiv(m_sub_val, 16),)](
                acc_sub,
                xs_sub,
                ws,
                b_ptr,
                mid_sub,
                lb_t,
                float(lora_scale),
                rb,
                s_sub,
                acc_sub.stride(0),
                mid_sub.stride(0),
                lb_t.stride(0),
                rb.stride(0),
                m_sub_val,
                k_mid,
                R_LORA=r_rank,
                HAS_BIAS=has_bias,
                HAS_LORA=True,
                num_warps=4,
                num_stages=2,
            )
            if m_sub_val < m_sub_pad:
                s_sub[m_sub_val:].fill_(1.0)
        else:
            if has_lora and lora_out_full is not None:
                l_ptr = lora_out_full[s0 : s0 + m_sub_val]
                stride_lm = l_ptr.stride(0)
            else:
                l_ptr = ws
                stride_lm = 0
            _int32_lora_add_swiglu_b4_fp16_amax_kernel[(m_sub_pad,)](
                acc_sub,
                xs_sub,
                ws,
                b_ptr,
                l_ptr,
                rb,
                s_sub,
                acc_sub.stride(0),
                stride_lm,
                rb.stride(0),
                m_sub_val,
                k_mid,
                HAS_BIAS=has_bias,
                HAS_LORA=has_lora,
                num_warps=4,
            )
        _quant_fp16_with_scale_kernel[(m_sub_pad, grid_k)](
            rb,
            s_sub,
            q_sub,
            rb.stride(0),
            q_sub.stride(0),
            m_sub_val,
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


def triton_zone_b1_bf16qk_fp16v_attn(
    q_ta: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
) -> torch.Tensor:
    """PROP-66A + PROP-71B (Fix 71-4): Exact mixed-dtype FlashDecoding Split-KV Zone-B1 (`pid_m` fastest -> L2 K/V sharing!)."""
    import math

    bsz, n_heads, q_len, head_dim = q_ta.shape
    kv_len = int(k_hnd.shape[2])
    out = torch.empty_like(q_ta)
    sm_scale_log2 = (1.0 / math.sqrt(head_dim)) * 1.4426950408889634

    if kv_len >= 4096 and q_len <= 512:
        # Fix 71-4: L2-shared standard FlashDecoding Split-KV (BM=32, N_SPLITS=8, fp16 O_part=34 MiB -> coalesced K/V!)
        n_splits = 8 if kv_len >= 8192 else 4
        split_len = ((kv_len + n_splits - 1) // n_splits + 63) // 64 * 64
        o_part = torch.empty((bsz * n_heads, n_splits, q_len, head_dim), dtype=torch.float16, device=q_ta.device)
        lse_part = torch.empty((bsz * n_heads, n_splits, q_len), dtype=torch.float32, device=q_ta.device)
        block_m, block_n = 32, 64
        _zone_b1_splitkv_part_kernel[(triton.cdiv(q_len, block_m), n_splits, bsz * n_heads)](
            q_ta,
            k_hnd,
            v_hnd,
            o_part,
            lse_part,
            q_ta.stride(0),
            q_ta.stride(1),
            q_ta.stride(2),
            k_hnd.stride(0),
            k_hnd.stride(1),
            k_hnd.stride(2),
            v_hnd.stride(0),
            v_hnd.stride(1),
            v_hnd.stride(2),
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            q_len,
            kv_len,
            split_len,
            sm_scale_log2,
            H=n_heads,
            HEAD_DIM=head_dim,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        _zone_b1_splitkv_merge_kernel[(triton.cdiv(q_len, block_m), bsz * n_heads)](
            o_part,
            lse_part,
            out,
            o_part.stride(0),
            o_part.stride(1),
            o_part.stride(2),
            lse_part.stride(0),
            lse_part.stride(1),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            q_len,
            H=n_heads,
            HEAD_DIM=head_dim,
            N_SPLITS=n_splits,
            BLOCK_M=block_m,
            num_warps=4,
        )
        del o_part, lse_part
        return out

    block_m, block_n = 32, 64
    grid = (triton.cdiv(q_len, block_m), bsz * n_heads)
    _zone_b1_bf16qk_fp16v_attn_kernel[grid](
        q_ta,
        k_hnd,
        v_hnd,
        out,
        q_ta.stride(0),
        q_ta.stride(1),
        q_ta.stride(2),
        k_hnd.stride(0),
        k_hnd.stride(1),
        k_hnd.stride(2),
        v_hnd.stride(0),
        v_hnd.stride(1),
        v_hnd.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q_len,
        kv_len,
        sm_scale_log2,
        H=n_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out


def triton_rgb_fp16_to_nv12_uint8(
    chunk_bcthw: torch.Tensor,
    px_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    px_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> torch.Tensor:
    """PROP-69B (Fix 69-4): Fused GPU denorm + BT.709 limited-range RGB `(1,3,T,H,W)` -> NV12 `(T, H*3//2, W)` uint8."""
    assert chunk_bcthw.ndim == 5 and int(chunk_bcthw.shape[0]) == 1 and int(chunk_bcthw.shape[1]) == 3
    t_len, h_len, w_len = int(chunk_bcthw.shape[2]), int(chunk_bcthw.shape[3]), int(chunk_bcthw.shape[4])
    assert (h_len % 2 == 0) and (w_len % 2 == 0), f"NV12 requires even H,W; got ({h_len}, {w_len})"
    src = chunk_bcthw[0]
    if src.stride(3) != 1:
        src = src.contiguous()
    out = torch.empty((t_len, h_len * 3 // 2, w_len), dtype=torch.uint8, device=src.device)
    bh2, bw2 = 16, 32
    grid = (triton.cdiv(w_len // 2, bw2), triton.cdiv(h_len // 2, bh2), t_len)
    _rgb_fp16_to_nv12_uint8_kernel[grid](
        src,
        out,
        src.stride(0),
        src.stride(1),
        src.stride(2),
        out.stride(0),
        out.stride(1),
        float(px_mean[0]),
        float(px_mean[1]),
        float(px_mean[2]),
        float(px_std[0]),
        float(px_std[1]),
        float(px_std[2]),
        h_len,
        w_len,
        BLOCK_H2=bh2,
        BLOCK_W2=bw2,
        num_warps=4,
    )
    return out


def triton_int32_qkv_inline_lora_qknorm_rope_hnd(
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    h_all: torch.Tensor,
    lora_b_3: torch.Tensor,
    lora_scale: float = 1.0,
    num_heads: int,
    head_dim: int,
    m_valid: int,
    bias: torch.Tensor | None = None,
    norm_q_weight: torch.Tensor | None = None,
    norm_k_weight: torch.Tensor | None = None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    eps: float = 1e-5,
    out_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    pretransposed_lbt: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-66A + PROP-75B (Fix 75-3): Fused Int32 + inline Block-Diag-3 LoRA + QKNorm + 3D-RoPE -> direct HND."""
    q_out, k_out, v_out = out_tensors
    q_h, k_h, v_h = q_out[0], k_out[0], v_out[0]
    xs = x_scale.reshape(-1).contiguous()
    ws = w_scale.reshape(-1).contiguous()
    per_ch_ws = ws.numel() > 1
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws

    h_c = h_all.to(torch.bfloat16).contiguous()
    r_rank = int(lora_b_3.shape[2])
    out_each = int(lora_b_3.shape[1])
    if pretransposed_lbt is not None:
        lbt = pretransposed_lbt
    else:
        dev_idx = int(acc_i32.device.index or 0)
        lbt_key = ("lb_t_qkv", dev_idx, r_rank, out_each)
        lbt = _B4_ROT_BUF_CACHE.get(lbt_key)
        if lbt is None or lbt.device != acc_i32.device:
            lbt = torch.empty((3, r_rank, out_each), dtype=torch.bfloat16, device=acc_i32.device)
            _B4_ROT_BUF_CACHE[lbt_key] = lbt
        lbt.copy_(lora_b_3.transpose(1, 2))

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

    # PROP-71A2: Live RTX 4090 sweep proved BLOCK_S=16, nw=4, num_stages=2 hits 6.81 ms/blk (-1.56 ms vs ns=1!)
    block_s = 16
    grid = (triton.cdiv(m_valid, block_s), num_heads)
    _int32_qkv_inline_lora_qknorm_rope_hnd_kernel[grid](
        acc_i32,
        xs,
        ws,
        b_ptr,
        h_c,
        lbt,
        float(lora_scale),
        nq_ptr,
        nk_ptr,
        cos_t,
        sin_t,
        q_h,
        k_h,
        v_h,
        acc_i32.stride(0),
        h_c.stride(0),
        lbt.stride(0),
        lbt.stride(1),
        stride_cos_s,
        stride_sin_s,
        q_h.stride(0),
        q_h.stride(1),
        m_valid,
        num_heads,
        float(eps),
        R_LORA=r_rank,
        HAS_BIAS=has_bias,
        PER_CH_WS=per_ch_ws,
        HAS_ROPE=has_rope,
        HAS_NORM_Q=has_nq,
        HAS_NORM_K=has_nk,
        HEAD_DIM=head_dim,
        HALF_ROT=half_rot,
        HALF_POW2=half_pow2,
        PASS_POW2=pass_pow2,
        BLOCK_S=block_s,
        num_warps=4,
        num_stages=2,
    )
    return q_out, k_out, v_out


def triton_int32_lora_gate_res_add_inplace(
    residual_2d: torch.Tensor,
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    lora_out: torch.Tensor | None,
    gate_tbl: torch.Tensor,
    adaln_indices: torch.Tensor,
    m_valid: int,
    audio_span: tuple[int, int] | None = None,
) -> torch.Tensor:
    """PROP-66B (Fix 66-4): Fused `res += gate[idx] * (acc*xs*ws + bias + lora)` skipping `[a0, a1)`."""
    n_out = int(acc_i32.shape[1])
    ws_1d = w_scale.reshape(-1).contiguous()
    per_ch = ws_1d.numel() == n_out
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws_1d
    has_lora = lora_out is not None
    l_ptr = lora_out if has_lora else ws_1d
    stride_lm = lora_out.stride(0) if lora_out is not None else 0
    g_c = gate_tbl if gate_tbl.stride(-1) == 1 else gate_tbl.contiguous()
    idx_c = adaln_indices.reshape(-1).contiguous()

    has_audio = (audio_span is not None) and (int(audio_span[1]) > int(audio_span[0]))
    a0, a1 = (int(audio_span[0]), int(audio_span[1])) if has_audio and audio_span is not None else (0, 0)

    block_m, block_n = 32, 128
    grid = (triton.cdiv(m_valid, block_m), triton.cdiv(n_out, block_n))
    _int32_lora_gate_res_add_inplace_kernel[grid](
        residual_2d,
        acc_i32,
        x_scale.reshape(-1).contiguous(),
        ws_1d,
        b_ptr,
        l_ptr,
        g_c,
        idx_c,
        residual_2d.stride(0),
        acc_i32.stride(0),
        stride_lm,
        g_c.stride(0),
        m_valid,
        n_out,
        a0,
        a1,
        HAS_BIAS=has_bias,
        HAS_LORA=has_lora,
        PER_CH_WS=per_ch,
        HAS_AUDIO=has_audio,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return residual_2d


def triton_fused_rmsnorm_b4_quant_int8(
    x_2d: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """PROP-68B (Fix 68-2): Fused FP32 RMSNorm + B4^{⊗4} ConvRot + INT8 quant (`K % 256 == 0`)."""
    x_c = x_2d.contiguous()
    m_orig, k_in = int(x_c.shape[0]), int(x_c.shape[1])
    if k_in % 256 != 0:
        raise ValueError(f"triton_fused_rmsnorm_b4_quant_int8 requires K % 256 == 0, got K={k_in}")
    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=x_c.device)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=x_c.device)

    cm = 4096 if k_in <= 4096 else 2048
    dev_idx = int(x_c.device.index or 0)
    buf_key = ("vae_rmsnorm_rot", dev_idx, cm, k_in)
    rot_buf = _B4_ROT_BUF_CACHE.get(buf_key)
    if rot_buf is None or rot_buf.device != x_c.device or rot_buf.shape[0] < min(cm, m_pad):
        rot_buf = torch.empty((cm, k_in), dtype=torch.float16, device=x_c.device)
        _B4_ROT_BUF_CACHE[buf_key] = rot_buf

    has_nw = norm_weight is not None
    nw_ptr = norm_weight.contiguous() if has_nw else x_c
    block_k = 1024
    grid_k = triton.cdiv(k_in, block_k)
    for s in range(0, m_pad, cm):
        e = min(s + cm, m_pad)
        m_chunk = e - s
        m_valid = max(0, min(m_orig - s, m_chunk))
        rb = rot_buf[:m_chunk]
        x_slice = x_c[s : s + max(1, m_valid)]
        _rmsnorm_b4_fp16_amax_kernel[(m_chunk,)](
            x_slice,
            nw_ptr,
            rb,
            s_out[s:e],
            x_c.stride(0),
            rb.stride(0),
            m_valid,
            k_in,
            float(eps),
            HAS_NW=has_nw,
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


def triton_int32_scale_res_add_fp32(
    res_2d: torch.Tensor,
    acc_i32: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    scale2: torch.Tensor,
    out_2d: torch.Tensor,
    m_valid: int,
) -> torch.Tensor:
    """PROP-68B (Fix 68-2): Fused `out_2d = res_2d + (acc_i32 * xs * ws + bias) * scale2`."""
    n_out = int(acc_i32.shape[1])
    ws_1d = w_scale.reshape(-1).contiguous()
    per_ch = ws_1d.numel() == n_out
    has_bias = bias is not None
    b_ptr = bias.reshape(-1).contiguous() if has_bias else ws_1d
    sc2_c = scale2.reshape(-1).contiguous()

    block_m, block_n = 32, 128
    grid = (triton.cdiv(m_valid, block_m), triton.cdiv(n_out, block_n))
    _int32_scale_res_add_fp32_kernel[grid](
        res_2d,
        acc_i32,
        x_scale.reshape(-1).contiguous(),
        ws_1d,
        b_ptr,
        sc2_c,
        out_2d,
        res_2d.stride(0),
        acc_i32.stride(0),
        out_2d.stride(0),
        m_valid,
        n_out,
        HAS_BIAS=has_bias,
        PER_CH_WS=per_ch,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return out_2d


def triton_hnd_b4_quant_int8(
    x_hnd: torch.Tensor,
    s_start: int,
    s_end: int,
    *,
    lora_a_rot: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """PROP-75A (Fix 75-1): Direct HND `[1, H, S, 128]` -> `B4^{⊗4}` -> INT8 + optional L2-hot rotated LoRA-A!

    Eliminates `.permute(0, 2, 1, 3).reshape()` (`542 MiB` NHD materialization per block) by reading `2` adjacent
    heads (`256` cols) directly into `_b4_256_butterfly`, staging into a `14 MiB` L2-hot `sub_m = 1024` BF16 buffer,
    quantizing to `q_out`/`s_out`, and optionally computing `h_lora = rot_bf16 @ lora_a_rot^T` straight out of L2!
    """
    assert x_hnd.ndim == 4 and int(x_hnd.shape[0]) == 1
    h_cnt, head_dim = int(x_hnd.shape[1]), int(x_hnd.shape[3])
    assert head_dim == 128 and (h_cnt % 2 == 0)
    h_pairs = h_cnt // 2
    k_in = h_cnt * head_dim
    m_orig = int(s_end) - int(s_start)
    m_pad = m_orig + ((-m_orig) % 8)
    if m_pad <= 16:
        m_pad = 24
    dev = x_hnd.device
    dev_idx = int(dev.index or 0)
    compute_dt = x_hnd.dtype if x_hnd.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16

    sub_m = min(1024, m_pad)
    buf_key = ("hnd_to_out_rot", dev_idx, sub_m, k_in, compute_dt)
    rot_buf = _B4_ROT_BUF_CACHE.get(buf_key)
    if rot_buf is None or rot_buf.device != dev or rot_buf.shape[0] < sub_m:
        rot_buf = torch.empty((sub_m, k_in), dtype=compute_dt, device=dev)
        _B4_ROT_BUF_CACHE[buf_key] = rot_buf

    q_out = torch.empty((m_pad, k_in), dtype=torch.int8, device=dev)
    s_out = torch.empty((m_pad,), dtype=torch.float32, device=dev)
    h_out: torch.Tensor | None = None
    if lora_a_rot is not None:
        h_out = torch.empty((m_orig, int(lora_a_rot.shape[0])), dtype=compute_dt, device=dev)

    x_3d = x_hnd[0]  # [H, S, 128]
    stride_xh = int(x_3d.stride(0))
    stride_xs = int(x_3d.stride(1))
    block_k = 1024
    grid_k = triton.cdiv(k_in, block_k)

    for s0 in range(0, m_pad, sub_m):
        e0 = min(s0 + sub_m, m_pad)
        m_sub_pad = e0 - s0
        m_sub_val = max(0, min(m_orig - s0, m_sub_pad))
        rb = rot_buf[:m_sub_pad]
        _hnd_b4_bf16_amax_kernel[(m_sub_pad,)](
            x_3d,
            rb,
            s_out[s0:e0],
            stride_xh,
            stride_xs,
            rb.stride(0),
            int(s_start) + s0,
            m_sub_val,
            H_PAIRS=h_pairs,
            num_warps=4,
        )
        _quant_fp16_with_scale_kernel[(m_sub_pad, grid_k)](
            rb,
            s_out[s0:e0],
            q_out[s0:e0],
            rb.stride(0),
            q_out.stride(0),
            m_sub_val,
            k_in,
            BLOCK_K=block_k,
            num_warps=4,
        )
        if lora_a_rot is not None and h_out is not None and m_sub_val > 0:
            torch.mm(rb[:m_sub_val], lora_a_rot.t(), out=h_out[s0 : s0 + m_sub_val])
    return q_out, s_out, h_out


