"""PROP-15 Part B: Fused Triton dynamic per-row INT8 quantization & INT32 rescale epilogue.

Eliminates 7 eager PyTorch quant launches + 4 separate HBM rescale passes per `4096`-row chunk
around cuBLASLt `torch._int_mm` (preserving exact `M >= 24, M % 8 == 0` padding contract and
strict bit-level parity `rel_l2 < 1e-4` with unfused `_cuda_int8_mm_2d`).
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
            # Zero-pad tail rows (`M_orig <= row < M_pad`) so cuBLASLt `_int_mm` receives clean zeros
            for off_k in range(0, K, BLOCK_K):
                cols = off_k + tl.arange(0, BLOCK_K)
                mask = cols < K
                tl.store(Q_ptr + row * stride_qm + cols, tl.zeros([BLOCK_K], dtype=tl.int8), mask=mask)
            tl.store(S_ptr + row, 1.0)
            return

        # Pass 1: row amax in FP32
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

        # Pass 2: quantize + clamp + cast(int8)
        for off_k in range(0, K, BLOCK_K):
            cols = off_k + tl.arange(0, BLOCK_K)
            mask = cols < K
            x = tl.load(X_ptr + row * stride_xm + cols, mask=mask, other=0.0).to(tl.float32)
            q = tl.extra.cuda.libdevice.rint(x * inv_scale)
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
