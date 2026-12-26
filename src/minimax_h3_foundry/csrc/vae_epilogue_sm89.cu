// PROP-73A & PROP-73B (Fix 73-1 / Fix 73-2): Native SM89 CUDA Single-Pass Register-Resident ViT3D VAE Epilogues.
//
// Exact 4-stage radix-4 B4^{⊗4} (`B4 = 0.5 * 11^T - J4`, `y_q = s - a_{3-q}`) 100% in registers:
//   * 256 threads/CTA (8 warps/CTA) per row. Each warp owns 256 contiguous cols (8 elems/thread).
//   * Stage 1 (stride 1):  in-thread on (0..3) and (4..7)
//   * Stage 2 (stride 4):  in-thread (e[j], e[j+4]) + 3 shfl_xor(1) per pair (b3 = lane & 1, b2 = k >> 2)
//   * Stage 3 (stride 16): 3 shfl_xor (2, 4, 6) per elem  (since 3 - q == q ^ 3)
//   * Stage 4 (stride 64): 3 shfl_xor (8, 16, 24) per elem
//   => ZERO SMEM for B4, ZERO bank conflicts, ZERO rot_buf HBM/L2 traffic, STACK: 0!
//
// Kernels:
//   1. `vae_i32_swiglu_b4_int8_sm89_{nb,b}` (`K_mid = 8192`):
//      Single-pass Int32 -> FP32 SwiGLU -> B4^{⊗4} -> register __half2[16] -> CTA max -> coalesced int8 + scale.
//   2. `vae_res_scale1_norm2_b4_int8_sm89_{fp16,bf16}_{nw0,nw1}` (`K = 2048`):
//      Single-pass `u = res_in + to_out * scale1` -> write `res_out` -> RMSNorm(FP16 round) -> B4^{⊗4} -> int8 + scale.
//   3. `vae_i32_scale2_res_next_norm1_b4_int8_sm89_{b0,b1}_{nxt0,nxt1}_{nw0,nw1}` (`K = 2048`):
//      Single-pass `u = res_in + (acc2*s2*w2_s + b2) * scale2` -> write `res_out`, and when `nxt=1`
//      immediately emits `qx_qkv_next` + `xs_qkv_next` for block `i+1`!
//   4. `vae_rmsnorm_b4_int8_sm89_{nw0,nw1}` (`K = 2048`):
//      Single-pass FP32 RMSNorm(FP16 round) -> B4^{⊗4} -> int8 + scale for block 0 (zero rot_buf!).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void b4_256_warp_inplace(float e[8]) {
    // Stage 1 (stride = 1): bits (b1 b0) = k & 3
    {
        float s0 = 0.5f * (e[0] + e[1] + e[2] + e[3]);
        float t0 = s0 - e[3], t1 = s0 - e[2], t2 = s0 - e[1], t3 = s0 - e[0];
        e[0] = t0; e[1] = t1; e[2] = t2; e[3] = t3;
        float s1 = 0.5f * (e[4] + e[5] + e[6] + e[7]);
        float t4 = s1 - e[7], t5 = s1 - e[6], t6 = s1 - e[5], t7 = s1 - e[4];
        e[4] = t4; e[5] = t5; e[6] = t6; e[7] = t7;
    }
    // Stage 2 (stride = 4): b2 = (k >> 2) & 1 in-thread, b3 = lane & 1 across lane ^ 1
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = e[j];
        float hi = e[j + 4];
        float p_self = lo + hi;
        float p_other = __shfl_xor_sync(0xffffffffu, p_self, 1);
        float s_all = 0.5f * (p_self + p_other);
        float rev_lo = __shfl_xor_sync(0xffffffffu, hi, 1);
        float rev_hi = __shfl_xor_sync(0xffffffffu, lo, 1);
        e[j]     = s_all - rev_lo;
        e[j + 4] = s_all - rev_hi;
    }
    // Stage 3 (stride = 16): b4 = (lane >> 1) & 1 (d1=2), b5 = (lane >> 2) & 1 (d2=4)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = e[j];
        float p = a + __shfl_xor_sync(0xffffffffu, a, 2);
        float s = 0.5f * (p + __shfl_xor_sync(0xffffffffu, p, 4));
        float rev = __shfl_xor_sync(0xffffffffu, a, 6);
        e[j] = s - rev;
    }
    // Stage 4 (stride = 64): b6 = (lane >> 3) & 1 (d1=8), b7 = (lane >> 4) & 1 (d2=16)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = e[j];
        float p = a + __shfl_xor_sync(0xffffffffu, a, 8);
        float s = 0.5f * (p + __shfl_xor_sync(0xffffffffu, p, 16));
        float rev = __shfl_xor_sync(0xffffffffu, a, 24);
        e[j] = s - rev;
    }
}

__device__ __forceinline__ float cta_max_256(float val, float* smem_8, int warp_id, int lane_id) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    if (lane_id == 0) smem_8[warp_id] = val;
    __syncthreads();
    float m = smem_8[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) m = fmaxf(m, smem_8[w]);
    return m;
}

__device__ __forceinline__ float cta_sum_256(float val, float* smem_8, int warp_id, int lane_id) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane_id == 0) smem_8[warp_id] = val;
    __syncthreads();
    float s = smem_8[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) s += smem_8[w];
    return s;
}

__device__ __forceinline__ uint32_t pack_4_i8(float v0, float v1, float v2, float v3, float inv_s) {
    int q0 = min(127, max(-127, __float2int_rn(v0 * inv_s)));
    int q1 = min(127, max(-127, __float2int_rn(v1 * inv_s)));
    int q2 = min(127, max(-127, __float2int_rn(v2 * inv_s)));
    int q3 = min(127, max(-127, __float2int_rn(v3 * inv_s)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

// ============================================================================
// Kernel 1 (PROP-73A): Single-pass Int32 -> SwiGLU -> B4^{⊗4} -> INT8 (K_mid = 8192)
// ============================================================================
template <int HAS_BIAS>
__device__ __forceinline__ void vae_i32_swiglu_b4_int8_sm89_impl(
    const int32_t* __restrict__ Acc,
    const float* __restrict__ XS,
    const float* __restrict__ WS,
    const float* __restrict__ Bias,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_am,
    int64_t stride_qm,
    int M_valid
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    int8_t* q_row = Q_out + static_cast<int64_t>(row) * stride_qm;
    if (row >= M_valid) {
        if (tid == 0) S_out[row] = 1.0f;
        const uint2 z2 = make_uint2(0u, 0u);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int col = (warp_id * 4 + b) * 256 + lane_id * 8;
            *reinterpret_cast<uint2*>(q_row + col) = z2;
        }
        return;
    }

    const float xs = XS[row];
    const int32_t* acc_row = Acc + static_cast<int64_t>(row) * stride_am;
    constexpr int K_MID = 8192;

    __half2 out_h2[16];
    float th_max = 0.0f;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int col_h = (warp_id * 4 + b) * 256 + lane_id * 8;
        const int col_g = K_MID + col_h;

        const int4 ah0 = __ldg(reinterpret_cast<const int4*>(acc_row + col_h));
        const int4 ah1 = __ldg(reinterpret_cast<const int4*>(acc_row + col_h + 4));
        const int4 ag0 = __ldg(reinterpret_cast<const int4*>(acc_row + col_g));
        const int4 ag1 = __ldg(reinterpret_cast<const int4*>(acc_row + col_g + 4));

        const float4 wsh0 = __ldg(reinterpret_cast<const float4*>(WS + col_h));
        const float4 wsh1 = __ldg(reinterpret_cast<const float4*>(WS + col_h + 4));
        const float4 wsg0 = __ldg(reinterpret_cast<const float4*>(WS + col_g));
        const float4 wsg1 = __ldg(reinterpret_cast<const float4*>(WS + col_g + 4));

        float bh[8], bg[8];
        if (HAS_BIAS) {
            const float4 bh0 = __ldg(reinterpret_cast<const float4*>(Bias + col_h));
            const float4 bh1 = __ldg(reinterpret_cast<const float4*>(Bias + col_h + 4));
            const float4 bg0 = __ldg(reinterpret_cast<const float4*>(Bias + col_g));
            const float4 bg1 = __ldg(reinterpret_cast<const float4*>(Bias + col_g + 4));
            bh[0] = bh0.x; bh[1] = bh0.y; bh[2] = bh0.z; bh[3] = bh0.w;
            bh[4] = bh1.x; bh[5] = bh1.y; bh[6] = bh1.z; bh[7] = bh1.w;
            bg[0] = bg0.x; bg[1] = bg0.y; bg[2] = bg0.z; bg[3] = bg0.w;
            bg[4] = bg1.x; bg[5] = bg1.y; bg[6] = bg1.z; bg[7] = bg1.w;
        }

        float e[8];
        const float a_h[8] = {
            static_cast<float>(ah0.x), static_cast<float>(ah0.y), static_cast<float>(ah0.z), static_cast<float>(ah0.w),
            static_cast<float>(ah1.x), static_cast<float>(ah1.y), static_cast<float>(ah1.z), static_cast<float>(ah1.w)
        };
        const float a_g[8] = {
            static_cast<float>(ag0.x), static_cast<float>(ag0.y), static_cast<float>(ag0.z), static_cast<float>(ag0.w),
            static_cast<float>(ag1.x), static_cast<float>(ag1.y), static_cast<float>(ag1.z), static_cast<float>(ag1.w)
        };
        const float ws_h[8] = {wsh0.x, wsh0.y, wsh0.z, wsh0.w, wsh1.x, wsh1.y, wsh1.z, wsh1.w};
        const float ws_g[8] = {wsg0.x, wsg0.y, wsg0.z, wsg0.w, wsg1.x, wsg1.y, wsg1.z, wsg1.w};

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float h = a_h[j] * xs * ws_h[j];
            float g = a_g[j] * xs * ws_g[j];
            if (HAS_BIAS) {
                h += bh[j];
                g += bg[j];
            }
            float sig = __frcp_rn(1.0f + __expf(-g));
            e[j] = h * (g * sig);
        }

        b4_256_warp_inplace(e);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            th_max = fmaxf(th_max, fabsf(e[j]));
        }
        out_h2[b * 4 + 0] = __floats2half2_rn(e[0], e[1]);
        out_h2[b * 4 + 1] = __floats2half2_rn(e[2], e[3]);
        out_h2[b * 4 + 2] = __floats2half2_rn(e[4], e[5]);
        out_h2[b * 4 + 3] = __floats2half2_rn(e[6], e[7]);
    }

    __shared__ float smem_max[8];
    const float row_max = cta_max_256(th_max, smem_max, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float2 f0 = __half22float2(out_h2[b * 4 + 0]);
        const float2 f1 = __half22float2(out_h2[b * 4 + 1]);
        const float2 f2 = __half22float2(out_h2[b * 4 + 2]);
        const float2 f3 = __half22float2(out_h2[b * 4 + 3]);
        uint2 packed;
        packed.x = pack_4_i8(f0.x, f0.y, f1.x, f1.y, inv_s);
        packed.y = pack_4_i8(f2.x, f2.y, f3.x, f3.y, inv_s);
        const int col = (warp_id * 4 + b) * 256 + lane_id * 8;
        *reinterpret_cast<uint2*>(q_row + col) = packed;
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_i32_swiglu_b4_int8_sm89_nb(
    const int32_t* Acc, const float* XS, const float* WS, const float* Bias,
    int8_t* Q_out, float* S_out, int64_t stride_am, int64_t stride_qm, int M_valid
) {
    vae_i32_swiglu_b4_int8_sm89_impl<0>(Acc, XS, WS, Bias, Q_out, S_out, stride_am, stride_qm, M_valid);
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_i32_swiglu_b4_int8_sm89_b(
    const int32_t* Acc, const float* XS, const float* WS, const float* Bias,
    int8_t* Q_out, float* S_out, int64_t stride_am, int64_t stride_qm, int M_valid
) {
    vae_i32_swiglu_b4_int8_sm89_impl<1>(Acc, XS, WS, Bias, Q_out, S_out, stride_am, stride_qm, M_valid);
}

// ============================================================================
// Kernel 2 (PROP-73B): Single-pass `u = res + to_out * scale1` -> RMSNorm2 -> B4 -> INT8 (K = 2048)
// ============================================================================
template <int TO_OUT_BF16, int HAS_NW>
__device__ __forceinline__ void vae_res_scale1_norm2_b4_int8_sm89_impl(
    const float* __restrict__ Res_in,
    const void* __restrict__ ToOut,
    const float* __restrict__ Scale1,
    const float* __restrict__ Norm2W,
    float* __restrict__ Res_out,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_rm,
    int64_t stride_tm,
    int64_t stride_om,
    int64_t stride_qm,
    int M_valid,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col = warp_id * 256 + lane_id * 8;

    int8_t* q_row = Q_out + static_cast<int64_t>(row) * stride_qm;
    if (row >= M_valid) {
        if (tid == 0) S_out[row] = 1.0f;
        *reinterpret_cast<uint2*>(q_row + col) = make_uint2(0u, 0u);
        return;
    }

    const float* r_in = Res_in + static_cast<int64_t>(row) * stride_rm + col;
    float* r_out = Res_out + static_cast<int64_t>(row) * stride_om + col;

    const float4 r0 = *reinterpret_cast<const float4*>(r_in);
    const float4 r1 = *reinterpret_cast<const float4*>(r_in + 4);
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(Scale1 + col));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(Scale1 + col + 4));

    float t[8];
    if (TO_OUT_BF16) {
        const __nv_bfloat162* tp = reinterpret_cast<const __nv_bfloat162*>(
            reinterpret_cast<const __nv_bfloat16*>(ToOut) + static_cast<int64_t>(row) * stride_tm + col
        );
        const float2 a0 = __bfloat1622float2(tp[0]);
        const float2 a1 = __bfloat1622float2(tp[1]);
        const float2 a2 = __bfloat1622float2(tp[2]);
        const float2 a3 = __bfloat1622float2(tp[3]);
        t[0] = a0.x; t[1] = a0.y; t[2] = a1.x; t[3] = a1.y;
        t[4] = a2.x; t[5] = a2.y; t[6] = a3.x; t[7] = a3.y;
    } else {
        const __half2* tp = reinterpret_cast<const __half2*>(
            reinterpret_cast<const __half*>(ToOut) + static_cast<int64_t>(row) * stride_tm + col
        );
        const float2 a0 = __half22float2(tp[0]);
        const float2 a1 = __half22float2(tp[1]);
        const float2 a2 = __half22float2(tp[2]);
        const float2 a3 = __half22float2(tp[3]);
        t[0] = a0.x; t[1] = a0.y; t[2] = a1.x; t[3] = a1.y;
        t[4] = a2.x; t[5] = a2.y; t[6] = a3.x; t[7] = a3.y;
    }

    float u[8];
    u[0] = r0.x + t[0] * sc0.x;
    u[1] = r0.y + t[1] * sc0.y;
    u[2] = r0.z + t[2] * sc0.z;
    u[3] = r0.w + t[3] * sc0.w;
    u[4] = r1.x + t[4] * sc1.x;
    u[5] = r1.y + t[5] * sc1.y;
    u[6] = r1.z + t[6] * sc1.z;
    u[7] = r1.w + t[7] * sc1.w;

    *reinterpret_cast<float4*>(r_out)     = make_float4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<float4*>(r_out + 4) = make_float4(u[4], u[5], u[6], u[7]);

    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sq += u[j] * u[j];

    __shared__ float smem_red[8];
    const float sum_sq = cta_sum_256(sq, smem_red, warp_id, lane_id);
    const float rstd = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);

    float nw[8];
    if (HAS_NW) {
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(Norm2W + col));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(Norm2W + col + 4));
        nw[0] = nw0.x; nw[1] = nw0.y; nw[2] = nw0.z; nw[3] = nw0.w;
        nw[4] = nw1.x; nw[5] = nw1.y; nw[6] = nw1.z; nw[7] = nw1.w;
    }

    float e[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = u[j] * rstd;
        if (HAS_NW) x *= nw[j];
        e[j] = __half2float(__float2half_rn(x));
    }

    b4_256_warp_inplace(e);

    float th_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) th_max = fmaxf(th_max, fabsf(e[j]));
    // Need barrier before reusing smem_red!
    __syncthreads();
    const float row_max = cta_max_256(th_max, smem_red, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    // Match v2.2.0 FP16 staging rounding before INT8 quant
    const float2 f0 = __half22float2(__floats2half2_rn(e[0], e[1]));
    const float2 f1 = __half22float2(__floats2half2_rn(e[2], e[3]));
    const float2 f2 = __half22float2(__floats2half2_rn(e[4], e[5]));
    const float2 f3 = __half22float2(__floats2half2_rn(e[6], e[7]));
    uint2 packed;
    packed.x = pack_4_i8(f0.x, f0.y, f1.x, f1.y, inv_s);
    packed.y = pack_4_i8(f2.x, f2.y, f3.x, f3.y, inv_s);
    *reinterpret_cast<uint2*>(q_row + col) = packed;
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_res_scale1_norm2_b4_int8_sm89_fp16_nw0(
    const float* Res_in, const void* ToOut, const float* Scale1, const float* Norm2W,
    float* Res_out, int8_t* Q_out, float* S_out,
    int64_t stride_rm, int64_t stride_tm, int64_t stride_om, int64_t stride_qm, int M_valid, float eps
) {
    vae_res_scale1_norm2_b4_int8_sm89_impl<0, 0>(
        Res_in, ToOut, Scale1, Norm2W, Res_out, Q_out, S_out,
        stride_rm, stride_tm, stride_om, stride_qm, M_valid, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_res_scale1_norm2_b4_int8_sm89_fp16_nw1(
    const float* Res_in, const void* ToOut, const float* Scale1, const float* Norm2W,
    float* Res_out, int8_t* Q_out, float* S_out,
    int64_t stride_rm, int64_t stride_tm, int64_t stride_om, int64_t stride_qm, int M_valid, float eps
) {
    vae_res_scale1_norm2_b4_int8_sm89_impl<0, 1>(
        Res_in, ToOut, Scale1, Norm2W, Res_out, Q_out, S_out,
        stride_rm, stride_tm, stride_om, stride_qm, M_valid, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_res_scale1_norm2_b4_int8_sm89_bf16_nw0(
    const float* Res_in, const void* ToOut, const float* Scale1, const float* Norm2W,
    float* Res_out, int8_t* Q_out, float* S_out,
    int64_t stride_rm, int64_t stride_tm, int64_t stride_om, int64_t stride_qm, int M_valid, float eps
) {
    vae_res_scale1_norm2_b4_int8_sm89_impl<1, 0>(
        Res_in, ToOut, Scale1, Norm2W, Res_out, Q_out, S_out,
        stride_rm, stride_tm, stride_om, stride_qm, M_valid, eps
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_res_scale1_norm2_b4_int8_sm89_bf16_nw1(
    const float* Res_in, const void* ToOut, const float* Scale1, const float* Norm2W,
    float* Res_out, int8_t* Q_out, float* S_out,
    int64_t stride_rm, int64_t stride_tm, int64_t stride_om, int64_t stride_qm, int M_valid, float eps
) {
    vae_res_scale1_norm2_b4_int8_sm89_impl<1, 1>(
        Res_in, ToOut, Scale1, Norm2W, Res_out, Q_out, S_out,
        stride_rm, stride_tm, stride_om, stride_qm, M_valid, eps
    );
}

// ============================================================================
// Kernel 3 (PROP-73B): Single-pass `u = res + (acc2*s2*w2_s + b2)*scale2` + optional next block norm1+B4+INT8 (K = 2048)
// ============================================================================
template <int HAS_BIAS, int HAS_NEXT, int HAS_NW>
__device__ __forceinline__ void vae_i32_scale2_res_next_norm1_b4_int8_sm89_impl(
    const float* __restrict__ Res_in,
    const int32_t* __restrict__ Acc2,
    const float* __restrict__ XS2,
    const float* __restrict__ WS2,
    const float* __restrict__ Bias2,
    const float* __restrict__ Scale2,
    const float* __restrict__ NextNorm1W,
    float* __restrict__ Res_out,
    int8_t* __restrict__ Q_next,
    float* __restrict__ S_next,
    int64_t stride_rm,
    int64_t stride_am,
    int64_t stride_om,
    int64_t stride_qm,
    int M_valid,
    float next_eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col = warp_id * 256 + lane_id * 8;

    if (row >= M_valid) {
        if (HAS_NEXT) {
            if (tid == 0) S_next[row] = 1.0f;
            *reinterpret_cast<uint2*>(Q_next + static_cast<int64_t>(row) * stride_qm + col) = make_uint2(0u, 0u);
        }
        return;
    }

    const float xs2 = XS2[row];
    const float* r_in = Res_in + static_cast<int64_t>(row) * stride_rm + col;
    const int32_t* a_in = Acc2 + static_cast<int64_t>(row) * stride_am + col;
    float* r_out = Res_out + static_cast<int64_t>(row) * stride_om + col;

    const float4 r0 = *reinterpret_cast<const float4*>(r_in);
    const float4 r1 = *reinterpret_cast<const float4*>(r_in + 4);
    const int4 a0 = __ldg(reinterpret_cast<const int4*>(a_in));
    const int4 a1 = __ldg(reinterpret_cast<const int4*>(a_in + 4));
    const float4 ws0 = __ldg(reinterpret_cast<const float4*>(WS2 + col));
    const float4 ws1 = __ldg(reinterpret_cast<const float4*>(WS2 + col + 4));
    const float4 sc0 = __ldg(reinterpret_cast<const float4*>(Scale2 + col));
    const float4 sc1 = __ldg(reinterpret_cast<const float4*>(Scale2 + col + 4));

    float b2[8];
    if (HAS_BIAS) {
        const float4 b0 = __ldg(reinterpret_cast<const float4*>(Bias2 + col));
        const float4 b1 = __ldg(reinterpret_cast<const float4*>(Bias2 + col + 4));
        b2[0] = b0.x; b2[1] = b0.y; b2[2] = b0.z; b2[3] = b0.w;
        b2[4] = b1.x; b2[5] = b1.y; b2[6] = b1.z; b2[7] = b1.w;
    }

    const float rf[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    const float af[8] = {
        static_cast<float>(a0.x), static_cast<float>(a0.y), static_cast<float>(a0.z), static_cast<float>(a0.w),
        static_cast<float>(a1.x), static_cast<float>(a1.y), static_cast<float>(a1.z), static_cast<float>(a1.w)
    };
    const float wsf[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
    const float scf[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};

    float u[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float y = af[j] * xs2 * wsf[j];
        if (HAS_BIAS) y += b2[j];
        u[j] = rf[j] + y * scf[j];
    }

    *reinterpret_cast<float4*>(r_out)     = make_float4(u[0], u[1], u[2], u[3]);
    *reinterpret_cast<float4*>(r_out + 4) = make_float4(u[4], u[5], u[6], u[7]);

    if (!HAS_NEXT) return;

    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sq += u[j] * u[j];

    __shared__ float smem_red[8];
    const float sum_sq = cta_sum_256(sq, smem_red, warp_id, lane_id);
    const float rstd = rsqrtf(sum_sq * (1.0f / 2048.0f) + next_eps);

    float nw[8];
    if (HAS_NW) {
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(NextNorm1W + col));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(NextNorm1W + col + 4));
        nw[0] = nw0.x; nw[1] = nw0.y; nw[2] = nw0.z; nw[3] = nw0.w;
        nw[4] = nw1.x; nw[5] = nw1.y; nw[6] = nw1.z; nw[7] = nw1.w;
    }

    float e[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = u[j] * rstd;
        if (HAS_NW) x *= nw[j];
        e[j] = __half2float(__float2half_rn(x));
    }

    b4_256_warp_inplace(e);

    float th_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) th_max = fmaxf(th_max, fabsf(e[j]));
    __syncthreads();
    const float row_max = cta_max_256(th_max, smem_red, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_next[row] = scale;

    const float2 f0 = __half22float2(__floats2half2_rn(e[0], e[1]));
    const float2 f1 = __half22float2(__floats2half2_rn(e[2], e[3]));
    const float2 f2 = __half22float2(__floats2half2_rn(e[4], e[5]));
    const float2 f3 = __half22float2(__floats2half2_rn(e[6], e[7]));
    uint2 packed;
    packed.x = pack_4_i8(f0.x, f0.y, f1.x, f1.y, inv_s);
    packed.y = pack_4_i8(f2.x, f2.y, f3.x, f3.y, inv_s);
    *reinterpret_cast<uint2*>(Q_next + static_cast<int64_t>(row) * stride_qm + col) = packed;
}

#define DEFINE_SCALE2_RES_KERNEL(NAME, B, NXT, NW)                                                                     \
extern "C" __global__ __launch_bounds__(256, 2)                                                                        \
void NAME(                                                                                                             \
    const float* Res_in, const int32_t* Acc2, const float* XS2, const float* WS2,                                      \
    const float* Bias2, const float* Scale2, const float* NextNorm1W,                                                  \
    float* Res_out, int8_t* Q_next, float* S_next,                                                                     \
    int64_t stride_rm, int64_t stride_am, int64_t stride_om, int64_t stride_qm, int M_valid, float next_eps            \
) {                                                                                                                    \
    vae_i32_scale2_res_next_norm1_b4_int8_sm89_impl<B, NXT, NW>(                                                       \
        Res_in, Acc2, XS2, WS2, Bias2, Scale2, NextNorm1W, Res_out, Q_next, S_next,                                    \
        stride_rm, stride_am, stride_om, stride_qm, M_valid, next_eps                                                  \
    );                                                                                                                 \
}

DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b0_nxt0_nw0, 0, 0, 0)
DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b1_nxt0_nw0, 1, 0, 0)
DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b0_nxt1_nw0, 0, 1, 0)
DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b0_nxt1_nw1, 0, 1, 1)
DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b1_nxt1_nw0, 1, 1, 0)
DEFINE_SCALE2_RES_KERNEL(vae_i32_scale2_res_sm89_b1_nxt1_nw1, 1, 1, 1)

// ============================================================================
// Kernel 4 (PROP-73B): Standalone Single-Pass FP32 RMSNorm -> B4^{⊗4} -> INT8 (K = 2048, block 0)
// ============================================================================
template <int HAS_NW>
__device__ __forceinline__ void vae_rmsnorm_b4_int8_sm89_impl(
    const float* __restrict__ X_in,
    const float* __restrict__ NormW,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_xm,
    int64_t stride_qm,
    int M_valid,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col = warp_id * 256 + lane_id * 8;

    int8_t* q_row = Q_out + static_cast<int64_t>(row) * stride_qm;
    if (row >= M_valid) {
        if (tid == 0) S_out[row] = 1.0f;
        *reinterpret_cast<uint2*>(q_row + col) = make_uint2(0u, 0u);
        return;
    }

    const float* x_row = X_in + static_cast<int64_t>(row) * stride_xm + col;
    const float4 x0 = *reinterpret_cast<const float4*>(x_row);
    const float4 x1 = *reinterpret_cast<const float4*>(x_row + 4);
    const float u[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};

    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) sq += u[j] * u[j];

    __shared__ float smem_red[8];
    const float sum_sq = cta_sum_256(sq, smem_red, warp_id, lane_id);
    const float rstd = rsqrtf(sum_sq * (1.0f / 2048.0f) + eps);

    float nw[8];
    if (HAS_NW) {
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(NormW + col));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(NormW + col + 4));
        nw[0] = nw0.x; nw[1] = nw0.y; nw[2] = nw0.z; nw[3] = nw0.w;
        nw[4] = nw1.x; nw[5] = nw1.y; nw[6] = nw1.z; nw[7] = nw1.w;
    }

    float e[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = u[j] * rstd;
        if (HAS_NW) x *= nw[j];
        e[j] = __half2float(__float2half_rn(x));
    }

    b4_256_warp_inplace(e);

    float th_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) th_max = fmaxf(th_max, fabsf(e[j]));
    __syncthreads();
    const float row_max = cta_max_256(th_max, smem_red, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    const float2 f0 = __half22float2(__floats2half2_rn(e[0], e[1]));
    const float2 f1 = __half22float2(__floats2half2_rn(e[2], e[3]));
    const float2 f2 = __half22float2(__floats2half2_rn(e[4], e[5]));
    const float2 f3 = __half22float2(__floats2half2_rn(e[6], e[7]));
    uint2 packed;
    packed.x = pack_4_i8(f0.x, f0.y, f1.x, f1.y, inv_s);
    packed.y = pack_4_i8(f2.x, f2.y, f3.x, f3.y, inv_s);
    *reinterpret_cast<uint2*>(q_row + col) = packed;
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_rmsnorm_b4_int8_sm89_nw0(
    const float* X_in, const float* NormW, int8_t* Q_out, float* S_out,
    int64_t stride_xm, int64_t stride_qm, int M_valid, float eps
) {
    vae_rmsnorm_b4_int8_sm89_impl<0>(X_in, NormW, Q_out, S_out, stride_xm, stride_qm, M_valid, eps);
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_rmsnorm_b4_int8_sm89_nw1(
    const float* X_in, const float* NormW, int8_t* Q_out, float* S_out,
    int64_t stride_xm, int64_t stride_qm, int M_valid, float eps
) {
    vae_rmsnorm_b4_int8_sm89_impl<1>(X_in, NormW, Q_out, S_out, stride_xm, stride_qm, M_valid, eps);
}
