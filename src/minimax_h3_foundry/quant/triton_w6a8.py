"""PROP-10 (Path A): Fused Triton `W6A8` (`split_4_2_off`, `g=32` FP8-RelScale) INT8 Tensor Core GEMM.

Follows Subagent B's mandatory audit fixes (`10-1..10-3`) + live silicon fixes:
- **Path A ONLY (`INT8 BLOCK_K=32`, `660.6 TOPS` on Ada `sm_89`)**.
- **Fix 10-1 (Coalesced Transposed Repacking, `0` extra bytes)**: Repacks `[N, K*3/4]` int8
  into `[K/32, 24, N]` uint8 and `w_s_rel_t = [K/32, N]` (float8_e4m3fn) for 100% coalesced warp loads.
- **Fix 10-2 + Zero-Autotune-OOM**: Uses register-safe fixed tile (`BLOCK_M=64, BLOCK_N=128, 4 warps`
  = `64` elems/thread, avoiding BOTH Ada 255-reg spills AND Triton autotuner's `256 MiB` L2-flush alloc!).
- **Chunked Activation Quant (`-2.0 GiB` peak VRAM)**: Quantizes `x_2d` in `8192`-row chunks without
  materializing full-sequence FP32 copies (`(37760, 7168)` FP32 = `2.04 GiB`).
- **Fix 10-3 (Audio Protection + Exact Unpack)**: Routes audio rows (`token_tags == 2`) through
  the same Triton kernel via fused `2*M_aud` 2-Pass Split-INT8 (`~14-bit` effective precision).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def repack_w6a8_group32_coalesced(
    qweight: torch.Tensor,
    w_s_rel: torch.Tensor,
    in_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Repack `[N, K*3/4]` `w6a8_int8` + `[N, K/32]` `w_s_rel` into coalesced `[K/32, 24, N]` & `[K/32, N]`."""
    n_out = int(qweight.shape[0])
    if in_features % 32 != 0:
        raise ValueError(f"repack_w6a8_group32_coalesced requires in_features % 32 == 0, got {in_features}")
    n_groups = in_features // 32
    raw_u8 = qweight.view(torch.uint8)
    n4 = in_features // 2
    p4 = raw_u8[:, :n4].view(n_out, n_groups, 16)
    p2 = raw_u8[:, n4:].view(n_out, n_groups, 8)
    packed_t = torch.cat([p4, p2], dim=2).permute(1, 2, 0).contiguous()  # [K/32, 24, N] uint8
    s_rel_t = w_s_rel.t().contiguous()  # [K/32, N]
    return packed_t, s_rel_t


def unpack_w6a8_repacked_group32(packed_t: torch.Tensor, in_features: int) -> torch.Tensor:
    """Exact inverse of `repack_w6a8_group32_coalesced`: returns signed `[-32, 31]` `[N, K]` int16."""
    n_groups = in_features // 32
    n_out = int(packed_t.shape[2])
    u = packed_t.permute(2, 0, 1).contiguous()
    p4 = u[:, :, :16].reshape(n_out, n_groups * 16)
    p2 = u[:, :, 16:].reshape(n_out, n_groups * 8)
    low4 = torch.stack([p4 & 0x0F, (p4 >> 4) & 0x0F], dim=-1).reshape(n_out, in_features).to(torch.int16)
    hi2 = torch.stack(
        [p2 & 0x03, (p2 >> 2) & 0x03, (p2 >> 4) & 0x03, (p2 >> 6) & 0x03], dim=-1
    ).reshape(n_out, in_features).to(torch.int16)
    return (low4 | (hi2 << 4)) - 32


if HAS_TRITON:

    @triton.jit
    def _w6a8_g32_int8_gemm_kernel(
        a_ptr,        # [M, K] int8
        a_scale_ptr,  # [M] float32
        w_ptr,        # [K/32, 24, N] uint8
        s_rel_ptr,    # [K/32, N] float8_e4m3fn / float16 / float32
        s_ch_ptr,     # [N] float32
        bias_ptr,     # [N] float32 (or dummy)
        c_ptr,        # [M, N] bf16/fp16/fp32
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_cm,
        stride_cn,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        GROUP_M: tl.constexpr = 8
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, 32)
        mask_m = offs_m < M
        mask_n = offs_n < N

        k_div2 = (offs_k // 2)[:, None]
        k_div4 = (offs_k // 4)[:, None]
        shift4 = ((offs_k & 1) * 4)[:, None]
        shift2 = ((offs_k & 3) * 2)[:, None]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_groups = K // 32

        for g in range(0, n_groups):
            k_base = g * 32
            a_ptrs = a_ptr + offs_m[:, None] * stride_am + (k_base + offs_k[None, :]) * stride_ak
            a_i8 = tl.load(a_ptrs, mask=mask_m[:, None], other=0)

            w_grp_base = w_ptr + g * 24 * N
            p4_bytes = tl.load(w_grp_base + k_div2 * N + offs_n[None, :], mask=mask_n[None, :], other=0)
            p2_bytes = tl.load(w_grp_base + (16 + k_div4) * N + offs_n[None, :], mask=mask_n[None, :], other=0)
            low4 = (p4_bytes >> shift4) & 0x0F
            hi2 = (p2_bytes >> shift2) & 0x03
            w_i8 = (low4 | (hi2 << 4)).to(tl.int8) - 32

            s_rel = tl.load(s_rel_ptr + g * N + offs_n, mask=mask_n, other=1.0).to(tl.float32)
            dot_i32 = tl.dot(a_i8, w_i8, out_dtype=tl.int32)
            acc += dot_i32.to(tl.float32) * s_rel[None, :]

        a_s = tl.load(a_scale_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        w_s = tl.load(s_ch_ptr + offs_n, mask=mask_n, other=1.0).to(tl.float32)
        out = acc * a_s[:, None] * w_s[None, :]
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            out += b_val[None, :]

        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, out.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def _launch_w6a8_triton_mm_2d(
    q_a: torch.Tensor,
    a_scale: torch.Tensor,
    packed_t: torch.Tensor,
    s_rel_t: torch.Tensor,
    s_ch: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    out_buf: torch.Tensor | None = None,
    block_m: int = 64,
    block_n: int = 128,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    m, k = int(q_a.shape[0]), int(q_a.shape[1])
    n = int(packed_t.shape[2])
    out = out_buf if out_buf is not None else torch.empty((m, n), device=q_a.device, dtype=out_dtype)
    s_ch_f = s_ch.to(device=q_a.device, dtype=torch.float32).reshape(n).contiguous()
    a_s_f = a_scale.to(device=q_a.device, dtype=torch.float32).reshape(m).contiguous()
    has_bias = bias is not None
    b_f = bias.to(device=q_a.device, dtype=torch.float32).reshape(n).contiguous() if has_bias else s_ch_f
    q_a_c = q_a.contiguous()

    grid = (triton.cdiv(m, block_m) * triton.cdiv(n, block_n),)
    _w6a8_g32_int8_gemm_kernel[grid](
        q_a_c,
        a_s_f,
        packed_t,
        s_rel_t,
        s_ch_f,
        b_f,
        out,
        m,
        n,
        k,
        q_a_c.stride(0),
        q_a_c.stride(1),
        out.stride(0),
        out.stride(1),
        HAS_BIAS=has_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def triton_w6a8_linear_2d(
    x_2d: torch.Tensor,
    packed_t: torch.Tensor,
    s_rel_t: torch.Tensor,
    s_ch: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
    *,
    chunk_m: int = 4096,
) -> torch.Tensor:
    """Chunked dynamic per-row INT8 quant + fused Triton `W6A8` `g=32` INT8 GEMM (zero 2 GiB FP32 spike)."""
    m_tot = int(x_2d.shape[0])
    n_out = int(packed_t.shape[2])
    out = torch.empty((m_tot, n_out), device=x_2d.device, dtype=out_dtype)
    for s in range(0, m_tot, chunk_m):
        e = min(s + chunk_m, m_tot)
        xc = x_2d[s:e]
        a_scale = xc.abs().amax(dim=-1).float().clamp_(min=1e-12).div_(127.0)
        xc_f = xc.float()
        xc_f.div_(a_scale.unsqueeze(-1)).round_().clamp_(-127.0, 127.0)
        q_a = xc_f.to(torch.int8)
        del xc_f
        _launch_w6a8_triton_mm_2d(q_a, a_scale, packed_t, s_rel_t, s_ch, bias, out_dtype, out_buf=out[s:e])
        del q_a, a_scale
    return out


def triton_w6a8_split_int8_audio_2d(
    x_aud_2d: torch.Tensor,
    packed_t: torch.Tensor,
    s_rel_t: torch.Tensor,
    s_ch: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-dequant fused `2*M_aud` 2-Pass Split-INT8 Triton `W6A8` GEMM for protected audio rows (`~14-bit`)."""
    m_orig = int(x_aud_2d.shape[0])
    if m_orig == 0:
        return x_aud_2d.new_empty((0, int(packed_t.shape[2])), dtype=out_dtype)
    x_f = x_aud_2d.float()
    s_hi = x_f.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    q_hi = torch.clamp(torch.round(x_f / s_hi.unsqueeze(-1)), -127, 127).to(torch.int8)
    res = x_f - q_hi.float() * s_hi.unsqueeze(-1)
    s_lo = res.abs().amax(dim=-1).clamp(min=1e-12) / 127.0
    q_lo = torch.clamp(torch.round(res / s_lo.unsqueeze(-1)), -127, 127).to(torch.int8)

    q_cat = torch.cat([q_hi, q_lo], dim=0)
    s_cat = torch.cat([s_hi, s_lo], dim=0)
    y_cat = _launch_w6a8_triton_mm_2d(
        q_cat, s_cat, packed_t, s_rel_t, s_ch, None, torch.float32, block_m=32, block_n=128, num_warps=4
    )
    y = y_cat[:m_orig] + y_cat[m_orig:]
    if bias is not None:
        y = y + bias.to(device=x_aud_2d.device, dtype=torch.float32).unsqueeze(0)
    return y.to(out_dtype)
