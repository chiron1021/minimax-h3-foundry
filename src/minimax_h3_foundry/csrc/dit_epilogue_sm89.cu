// PROP-77A/B/C (Fix 77-1 / Fix 77-2 / Fix 77-3): Native SM89 CUDA Single-Pass DiT Epilogue Suite.
//
// Exact 4-stage radix-4 B4^{⊗4} (`B4 = 0.5 * 11^T - J4`, `y_q = s - a_{3-q}`) 100% in registers:
//   * ZERO SMEM for B4, ZERO rot_buf HBM/L2 round-trip, FULL FP32 precision before INT8 quant, STACK: 0!
//
// Kernels:
//   1. `dit_i32_lora_swiglu_b4_int8_sm89_{t896,t448}_{l0,l1}_{b0,b1}` (`K_mid = 14336 = 56 * 256`):
//      Single-pass Int32 -> FP32 (+ L2-hot cuBLAS BF16 LoRA) SwiGLU -> B4^{⊗4} -> FP32 regs -> CTA max -> INT8.
//   2. `dit_hnd_b4_int8_sm89_{bf16,fp16}` (`H = 56, D = 128, K = 7168 = 28 * 256`):
//      Single-pass coalesced 128-bit HND read -> emit coalesced NHD (`x_nhd`) -> B4^{⊗4} -> FP32 regs -> INT8.
//   3. `dit_rmsnorm_adaln_b4_int8_sm89_{bf16,fp16}_{nw0,nw1}_{tbf16,tfp32}` (`K = 5376 = 21 * 256`):
//      Single-pass FP32 RMSNorm + non-contiguous AdaLN -> BF16/FP16 round & emit `x_2d` -> B4^{⊗4} -> INT8.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void b4_256_warp_inplace(float e[8]) {
    // Stage 1 (stride = 1)
    {
        float s0 = 0.5f * (e[0] + e[1] + e[2] + e[3]);
        float t0 = s0 - e[3], t1 = s0 - e[2], t2 = s0 - e[1], t3 = s0 - e[0];
        e[0] = t0; e[1] = t1; e[2] = t2; e[3] = t3;
        float s1 = 0.5f * (e[4] + e[5] + e[6] + e[7]);
        float t4 = s1 - e[7], t5 = s1 - e[6], t6 = s1 - e[5], t7 = s1 - e[4];
        e[4] = t4; e[5] = t5; e[6] = t6; e[7] = t7;
    }
    // Stage 2 (stride = 4)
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
    // Stage 3 (stride = 16)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = e[j];
        float p = a + __shfl_xor_sync(0xffffffffu, a, 2);
        float s = 0.5f * (p + __shfl_xor_sync(0xffffffffu, p, 4));
        float rev = __shfl_xor_sync(0xffffffffu, a, 6);
        e[j] = s - rev;
    }
    // Stage 4 (stride = 64)
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = e[j];
        float p = a + __shfl_xor_sync(0xffffffffu, a, 8);
        float s = 0.5f * (p + __shfl_xor_sync(0xffffffffu, p, 16));
        float rev = __shfl_xor_sync(0xffffffffu, a, 24);
        e[j] = s - rev;
    }
}

template <int N_WARPS>
__device__ __forceinline__ float cta_max_nw(float val, float* smem_nw, int warp_id, int lane_id) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    if (lane_id == 0) smem_nw[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane_id < N_WARPS) ? smem_nw[lane_id] : 0.0f;
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 16));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 8));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 4));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 2));
        wv = fmaxf(wv, __shfl_xor_sync(0xffffffffu, wv, 1));
        if (lane_id == 0) smem_nw[0] = wv;
    }
    __syncthreads();
    return smem_nw[0];
}

template <int N_WARPS>
__device__ __forceinline__ float cta_sum_nw(float val, float* smem_nw, int warp_id, int lane_id) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane_id == 0) smem_nw[warp_id] = val;
    __syncthreads();
    if (warp_id == 0) {
        float wv = (lane_id < N_WARPS) ? smem_nw[lane_id] : 0.0f;
        wv += __shfl_xor_sync(0xffffffffu, wv, 16);
        wv += __shfl_xor_sync(0xffffffffu, wv, 8);
        wv += __shfl_xor_sync(0xffffffffu, wv, 4);
        wv += __shfl_xor_sync(0xffffffffu, wv, 2);
        wv += __shfl_xor_sync(0xffffffffu, wv, 1);
        if (lane_id == 0) smem_nw[0] = wv;
    }
    __syncthreads();
    return smem_nw[0];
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

__device__ __forceinline__ void unpack_8_bf16(uint4 raw, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 a0 = __bfloat1622float2(p[0]);
    const float2 a1 = __bfloat1622float2(p[1]);
    const float2 a2 = __bfloat1622float2(p[2]);
    const float2 a3 = __bfloat1622float2(p[3]);
    out[0] = a0.x; out[1] = a0.y; out[2] = a1.x; out[3] = a1.y;
    out[4] = a2.x; out[5] = a2.y; out[6] = a3.x; out[7] = a3.y;
}

__device__ __forceinline__ void unpack_8_fp16(uint4 raw, float out[8]) {
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
    const float2 a0 = __half22float2(p[0]);
    const float2 a1 = __half22float2(p[1]);
    const float2 a2 = __half22float2(p[2]);
    const float2 a3 = __half22float2(p[3]);
    out[0] = a0.x; out[1] = a0.y; out[2] = a1.x; out[3] = a1.y;
    out[4] = a2.x; out[5] = a2.y; out[6] = a3.x; out[7] = a3.y;
}

// ============================================================================
// Kernel 1 (PROP-77A, Fix 77-1): DiT fc1 Int32 + L2-hot LoRA + SwiGLU + B4 -> INT8
//   K_mid = 14336 = 56 * 256. Acc layout = [val(0:14336) | gate(14336:28672)].
//   Full FP32 register retention before quantization (0 BF16/FP16 precision loss!).
// ============================================================================
template <int N_WARPS, int HAS_LORA, int HAS_BIAS>
__device__ __forceinline__ void dit_i32_lora_swiglu_b4_int8_sm89_impl(
    const int32_t* __restrict__ Acc,
    const float* __restrict__ XS,
    const float* __restrict__ WS,
    const float* __restrict__ Bias,
    const __nv_bfloat16* __restrict__ Lora,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_am,
    int64_t stride_lm,
    int64_t stride_qm,
    int M_valid,
    float lora_scale
) {
    constexpr int K_MID = 14336;
    constexpr int N_BLKS = 56 / N_WARPS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    int8_t* q_row = Q_out + static_cast<int64_t>(row) * stride_qm;
    if (row >= M_valid) {
        if (tid == 0) S_out[row] = 1.0f;
        const uint2 z2 = make_uint2(0u, 0u);
        #pragma unroll
        for (int b = 0; b < N_BLKS; ++b) {
            const int col = (warp_id * N_BLKS + b) * 256 + lane_id * 8;
            *reinterpret_cast<uint2*>(q_row + col) = z2;
        }
        return;
    }

    const float xs = XS[row];
    const int32_t* acc_row = Acc + static_cast<int64_t>(row) * stride_am;
    const __nv_bfloat16* lora_row = HAS_LORA ? (Lora + static_cast<int64_t>(row) * stride_lm) : nullptr;

    float out_f32[N_BLKS * 8];
    float th_max = 0.0f;

    #pragma unroll
    for (int b = 0; b < N_BLKS; ++b) {
        const int col_h = (warp_id * N_BLKS + b) * 256 + lane_id * 8;
        const int col_g = K_MID + col_h;

        // Compute h[8] first to keep peak live registers <= 56 (0 B stack spill on t896_l1_b1!)
        float h_v[8];
        {
            const int4 ah0 = __ldg(reinterpret_cast<const int4*>(acc_row + col_h));
            const int4 ah1 = __ldg(reinterpret_cast<const int4*>(acc_row + col_h + 4));
            const float4 wsh0 = __ldg(reinterpret_cast<const float4*>(WS + col_h));
            const float4 wsh1 = __ldg(reinterpret_cast<const float4*>(WS + col_h + 4));
            h_v[0] = static_cast<float>(ah0.x) * xs * wsh0.x;
            h_v[1] = static_cast<float>(ah0.y) * xs * wsh0.y;
            h_v[2] = static_cast<float>(ah0.z) * xs * wsh0.z;
            h_v[3] = static_cast<float>(ah0.w) * xs * wsh0.w;
            h_v[4] = static_cast<float>(ah1.x) * xs * wsh1.x;
            h_v[5] = static_cast<float>(ah1.y) * xs * wsh1.y;
            h_v[6] = static_cast<float>(ah1.z) * xs * wsh1.z;
            h_v[7] = static_cast<float>(ah1.w) * xs * wsh1.w;
            if (HAS_BIAS) {
                const float4 bh0 = __ldg(reinterpret_cast<const float4*>(Bias + col_h));
                const float4 bh1 = __ldg(reinterpret_cast<const float4*>(Bias + col_h + 4));
                h_v[0] += bh0.x; h_v[1] += bh0.y; h_v[2] += bh0.z; h_v[3] += bh0.w;
                h_v[4] += bh1.x; h_v[5] += bh1.y; h_v[6] += bh1.z; h_v[7] += bh1.w;
            }
            if (HAS_LORA) {
                float lh[8];
                unpack_8_bf16(*reinterpret_cast<const uint4*>(lora_row + col_h), lh);
                #pragma unroll
                for (int j = 0; j < 8; ++j) h_v[j] += lora_scale * lh[j];
            }
        }

        // Compute g[8] and SwiGLU into e[8]
        float e[8];
        {
            const int4 ag0 = __ldg(reinterpret_cast<const int4*>(acc_row + col_g));
            const int4 ag1 = __ldg(reinterpret_cast<const int4*>(acc_row + col_g + 4));
            const float4 wsg0 = __ldg(reinterpret_cast<const float4*>(WS + col_g));
            const float4 wsg1 = __ldg(reinterpret_cast<const float4*>(WS + col_g + 4));
            float g_v[8];
            g_v[0] = static_cast<float>(ag0.x) * xs * wsg0.x;
            g_v[1] = static_cast<float>(ag0.y) * xs * wsg0.y;
            g_v[2] = static_cast<float>(ag0.z) * xs * wsg0.z;
            g_v[3] = static_cast<float>(ag0.w) * xs * wsg0.w;
            g_v[4] = static_cast<float>(ag1.x) * xs * wsg1.x;
            g_v[5] = static_cast<float>(ag1.y) * xs * wsg1.y;
            g_v[6] = static_cast<float>(ag1.z) * xs * wsg1.z;
            g_v[7] = static_cast<float>(ag1.w) * xs * wsg1.w;
            if (HAS_BIAS) {
                const float4 bg0 = __ldg(reinterpret_cast<const float4*>(Bias + col_g));
                const float4 bg1 = __ldg(reinterpret_cast<const float4*>(Bias + col_g + 4));
                g_v[0] += bg0.x; g_v[1] += bg0.y; g_v[2] += bg0.z; g_v[3] += bg0.w;
                g_v[4] += bg1.x; g_v[5] += bg1.y; g_v[6] += bg1.z; g_v[7] += bg1.w;
            }
            if (HAS_LORA) {
                float lg[8];
                unpack_8_bf16(*reinterpret_cast<const uint4*>(lora_row + col_g), lg);
                #pragma unroll
                for (int j = 0; j < 8; ++j) g_v[j] += lora_scale * lg[j];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float g = g_v[j];
                float sig = __frcp_rn(1.0f + __expf(-g));
                e[j] = h_v[j] * (g * sig);
            }
        }

        b4_256_warp_inplace(e);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            th_max = fmaxf(th_max, fabsf(e[j]));
            out_f32[b * 8 + j] = e[j];
        }
    }

    __shared__ float smem_max[N_WARPS];
    const float row_max = cta_max_nw<N_WARPS>(th_max, smem_max, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    #pragma unroll
    for (int b = 0; b < N_BLKS; ++b) {
        const float* p = &out_f32[b * 8];
        uint2 packed;
        packed.x = pack_4_i8(p[0], p[1], p[2], p[3], inv_s);
        packed.y = pack_4_i8(p[4], p[5], p[6], p[7], inv_s);
        const int col = (warp_id * N_BLKS + b) * 256 + lane_id * 8;
        *reinterpret_cast<uint2*>(q_row + col) = packed;
    }
}

#define DEFINE_FC1_KERNEL(NAME, NW, LB, HAS_L, HAS_B) \
extern "C" __global__ __launch_bounds__((NW) * 32, LB) \
void NAME( \
    const int32_t* Acc, const float* XS, const float* WS, const float* Bias, \
    const __nv_bfloat16* Lora, int8_t* Q_out, float* S_out, \
    int64_t stride_am, int64_t stride_lm, int64_t stride_qm, int M_valid, float lora_scale \
) { \
    dit_i32_lora_swiglu_b4_int8_sm89_impl<NW, HAS_L, HAS_B>( \
        Acc, XS, WS, Bias, Lora, Q_out, S_out, stride_am, stride_lm, stride_qm, M_valid, lora_scale \
    ); \
}

DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t896_l0_b0, 28, 1, 0, 0)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t896_l0_b1, 28, 1, 0, 1)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t896_l1_b0, 28, 1, 1, 0)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t896_l1_b1, 28, 1, 1, 1)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t448_l0_b0, 14, 2, 0, 0)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t448_l0_b1, 14, 2, 0, 1)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t448_l1_b0, 14, 2, 1, 0)
DEFINE_FC1_KERNEL(dit_i32_lora_swiglu_b4_int8_sm89_t448_l1_b1, 14, 2, 1, 1)

// ============================================================================
// Kernel 2 (PROP-77B, Fix 77-2): Coalesced HND -> NHD + B4^{⊗4} -> INT8 (to_out)
//   H = 56, D = 128, K = 7168 = 28 * 256 = 14 warps * 2 blocks (448 threads, 2 CTAs/SM).
//   Lane 0..15 loads head h0[0..127] (uint4), lane 16..31 loads head h1[0..127] (uint4).
// ============================================================================
template <int IS_BF16>
__device__ __forceinline__ void dit_hnd_b4_int8_sm89_impl(
    const void* __restrict__ Out_hnd,
    void* __restrict__ X_nhd,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_h,
    int64_t stride_s,
    int64_t s_offset,
    int64_t stride_xm,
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
        for (int b = 0; b < 2; ++b) {
            const int col = (warp_id * 2 + b) * 256 + lane_id * 8;
            *reinterpret_cast<uint2*>(q_row + col) = z2;
        }
        return;
    }

    const uint16_t* src_base = reinterpret_cast<const uint16_t*>(Out_hnd);
    uint16_t* dst_nhd_row = reinterpret_cast<uint16_t*>(X_nhd) + static_cast<int64_t>(row) * stride_xm;
    const int64_t s_idx = s_offset + static_cast<int64_t>(row);
    const int head_sub = lane_id >> 4;        // 0 for lanes 0..15, 1 for lanes 16..31
    const int d0 = (lane_id & 15) * 8;        // 0, 8, ..., 120

    float out_f32[16];
    float th_max = 0.0f;

    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int blk = warp_id * 2 + b;      // 0..27
        const int h = blk * 2 + head_sub;     // 0..55
        const uint4 raw = __ldg(
            reinterpret_cast<const uint4*>(src_base + static_cast<int64_t>(h) * stride_h + s_idx * stride_s + d0)
        );
        const int col = blk * 256 + lane_id * 8;
        *reinterpret_cast<uint4*>(dst_nhd_row + col) = raw;

        float e[8];
        if (IS_BF16) {
            unpack_8_bf16(raw, e);
        } else {
            unpack_8_fp16(raw, e);
        }

        b4_256_warp_inplace(e);

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            th_max = fmaxf(th_max, fabsf(e[j]));
            out_f32[b * 8 + j] = e[j];
        }
    }

    __shared__ float smem_max[14];
    const float row_max = cta_max_nw<14>(th_max, smem_max, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        const float* p = &out_f32[b * 8];
        uint2 packed;
        packed.x = pack_4_i8(p[0], p[1], p[2], p[3], inv_s);
        packed.y = pack_4_i8(p[4], p[5], p[6], p[7], inv_s);
        const int col = (warp_id * 2 + b) * 256 + lane_id * 8;
        *reinterpret_cast<uint2*>(q_row + col) = packed;
    }
}

extern "C" __global__ __launch_bounds__(448, 2)
void dit_hnd_b4_int8_sm89_bf16(
    const void* Out_hnd, void* X_nhd, int8_t* Q_out, float* S_out,
    int64_t stride_h, int64_t stride_s, int64_t s_offset,
    int64_t stride_xm, int64_t stride_qm, int M_valid
) {
    dit_hnd_b4_int8_sm89_impl<1>(
        Out_hnd, X_nhd, Q_out, S_out, stride_h, stride_s, s_offset, stride_xm, stride_qm, M_valid
    );
}

extern "C" __global__ __launch_bounds__(448, 2)
void dit_hnd_b4_int8_sm89_fp16(
    const void* Out_hnd, void* X_nhd, int8_t* Q_out, float* S_out,
    int64_t stride_h, int64_t stride_s, int64_t s_offset,
    int64_t stride_xm, int64_t stride_qm, int M_valid
) {
    dit_hnd_b4_int8_sm89_impl<0>(
        Out_hnd, X_nhd, Q_out, S_out, stride_h, stride_s, s_offset, stride_xm, stride_qm, M_valid
    );
}

// ============================================================================
// Kernel 3 (PROP-77C, Fix 77-3): Single-Pass RMSNorm + Non-Contiguous AdaLN + B4 -> INT8
//   K = 5376 = 21 * 256 (672 threads = 21 warps, 1 block/warp = 8 FP32 regs/thread, 2 CTAs/SM!).
//   Writes exact BF16/FP16 rounded `x_2d` (for BF16 LoRA-A) and feeds rounded values to B4 for parity.
// ============================================================================
template <int IS_BF16, int HAS_NW, int TBL_BF16>
__device__ __forceinline__ void dit_rmsnorm_adaln_b4_int8_sm89_impl(
    const void* __restrict__ X_in,
    const float* __restrict__ NormW,
    const void* __restrict__ ScaleTbl,
    const void* __restrict__ ShiftTbl,
    const int64_t* __restrict__ AdalnIdx,
    void* __restrict__ X_out,
    int8_t* __restrict__ Q_out,
    float* __restrict__ S_out,
    int64_t stride_in_m,
    int64_t stride_scale_k,
    int64_t stride_shift_k,
    int64_t stride_out_m,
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

    const uint16_t* x_row = reinterpret_cast<const uint16_t*>(X_in) + static_cast<int64_t>(row) * stride_in_m;
    const uint4 raw_x = __ldg(reinterpret_cast<const uint4*>(x_row + col));
    float x[8];
    if (IS_BF16) {
        unpack_8_bf16(raw_x, x);
    } else {
        unpack_8_fp16(raw_x, x);
    }

    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss += x[j] * x[j];

    __shared__ float smem_sum[21];
    __shared__ float smem_max[21];
    const float sum_sq = cta_sum_nw<21>(ss, smem_sum, warp_id, lane_id);
    const float rstd = 1.0f / sqrtf(sum_sq * (1.0f / 5376.0f) + eps);

    const int64_t k_idx = AdalnIdx[row];
    float sc[8], sh[8];
    if (TBL_BF16) {
        const uint4 raw_sc = __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(ScaleTbl) + k_idx * stride_scale_k + col
        ));
        const uint4 raw_sh = __ldg(reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(ShiftTbl) + k_idx * stride_shift_k + col
        ));
        unpack_8_bf16(raw_sc, sc);
        unpack_8_bf16(raw_sh, sh);
    } else {
        const float* sc_p = reinterpret_cast<const float*>(ScaleTbl) + k_idx * stride_scale_k + col;
        const float* sh_p = reinterpret_cast<const float*>(ShiftTbl) + k_idx * stride_shift_k + col;
        const float4 sc0 = __ldg(reinterpret_cast<const float4*>(sc_p));
        const float4 sc1 = __ldg(reinterpret_cast<const float4*>(sc_p + 4));
        const float4 sh0 = __ldg(reinterpret_cast<const float4*>(sh_p));
        const float4 sh1 = __ldg(reinterpret_cast<const float4*>(sh_p + 4));
        sc[0] = sc0.x; sc[1] = sc0.y; sc[2] = sc0.z; sc[3] = sc0.w;
        sc[4] = sc1.x; sc[5] = sc1.y; sc[6] = sc1.z; sc[7] = sc1.w;
        sh[0] = sh0.x; sh[1] = sh0.y; sh[2] = sh0.z; sh[3] = sh0.w;
        sh[4] = sh1.x; sh[5] = sh1.y; sh[6] = sh1.z; sh[7] = sh1.w;
    }

    float nw[8];
    if (HAS_NW) {
        const float4 nw0 = __ldg(reinterpret_cast<const float4*>(NormW + col));
        const float4 nw1 = __ldg(reinterpret_cast<const float4*>(NormW + col + 4));
        nw[0] = nw0.x; nw[1] = nw0.y; nw[2] = nw0.z; nw[3] = nw0.w;
        nw[4] = nw1.x; nw[5] = nw1.y; nw[6] = nw1.z; nw[7] = nw1.w;
    }

    float e[8];
    uint4 out_packed;
    if (IS_BF16) {
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y0 = x[2 * j] * rstd;
            float y1 = x[2 * j + 1] * rstd;
            if (HAS_NW) {
                y0 *= nw[2 * j];
                y1 *= nw[2 * j + 1];
            }
            y0 = y0 * (1.0f + sc[2 * j]) + sh[2 * j];
            y1 = y1 * (1.0f + sc[2 * j + 1]) + sh[2 * j + 1];
            __nv_bfloat162 b2 = __floats2bfloat162_rn(y0, y1);
            op[j] = b2;
            float2 f2 = __bfloat1622float2(b2);
            e[2 * j]     = f2.x;
            e[2 * j + 1] = f2.y;
        }
    } else {
        __half2* op = reinterpret_cast<__half2*>(&out_packed);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float y0 = x[2 * j] * rstd;
            float y1 = x[2 * j + 1] * rstd;
            if (HAS_NW) {
                y0 *= nw[2 * j];
                y1 *= nw[2 * j + 1];
            }
            y0 = y0 * (1.0f + sc[2 * j]) + sh[2 * j];
            y1 = y1 * (1.0f + sc[2 * j + 1]) + sh[2 * j + 1];
            __half2 h2 = __floats2half2_rn(y0, y1);
            op[j] = h2;
            float2 f2 = __half22float2(h2);
            e[2 * j]     = f2.x;
            e[2 * j + 1] = f2.y;
        }
    }

    uint16_t* dst_x = reinterpret_cast<uint16_t*>(X_out) + static_cast<int64_t>(row) * stride_out_m;
    *reinterpret_cast<uint4*>(dst_x + col) = out_packed;

    b4_256_warp_inplace(e);

    float th_max = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) th_max = fmaxf(th_max, fabsf(e[j]));

    const float row_max = cta_max_nw<21>(th_max, smem_max, warp_id, lane_id);
    const float scale = fmaxf(row_max, 1.0e-6f) * (1.0f / 127.0f);
    const float inv_s = 1.0f / scale;
    if (tid == 0) S_out[row] = scale;

    uint2 packed;
    packed.x = pack_4_i8(e[0], e[1], e[2], e[3], inv_s);
    packed.y = pack_4_i8(e[4], e[5], e[6], e[7], inv_s);
    *reinterpret_cast<uint2*>(q_row + col) = packed;
}

#define DEFINE_NORM_KERNEL(NAME, IS_B, HAS_W, TBL_B) \
extern "C" __global__ __launch_bounds__(672, 2) \
void NAME( \
    const void* X_in, const float* NormW, const void* ScaleTbl, const void* ShiftTbl, \
    const int64_t* AdalnIdx, void* X_out, int8_t* Q_out, float* S_out, \
    int64_t stride_in_m, int64_t stride_scale_k, int64_t stride_shift_k, \
    int64_t stride_out_m, int64_t stride_qm, int M_valid, float eps \
) { \
    dit_rmsnorm_adaln_b4_int8_sm89_impl<IS_B, HAS_W, TBL_B>( \
        X_in, NormW, ScaleTbl, ShiftTbl, AdalnIdx, X_out, Q_out, S_out, \
        stride_in_m, stride_scale_k, stride_shift_k, stride_out_m, stride_qm, M_valid, eps \
    ); \
}

DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw0_tbf16, 1, 0, 1)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw0_tfp32, 1, 0, 0)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw1_tbf16, 1, 1, 1)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_bf16_nw1_tfp32, 1, 1, 0)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw0_tbf16, 0, 0, 1)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw0_tfp32, 0, 0, 0)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw1_tbf16, 0, 1, 1)
DEFINE_NORM_KERNEL(dit_rmsnorm_adaln_b4_int8_sm89_fp16_nw1_tfp32, 0, 1, 0)
