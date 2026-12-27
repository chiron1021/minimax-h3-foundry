// PROP-78A (Fix 78-1): Native SM89 CUDA ViT3D VAE QKV-RoPE-QInt8-KVStats + Fused KV-Reduce-Smooth-Quant.
//
// Replaces the last two Triton kernels in Stage-3 ViT3D VAE (`vae_sage_sm89.py`) plus 5 PyTorch reduction kernels:
//   1. `vae_i32_qkv_rope_qint8_kvstats_sm89_{b0,b1}`:
//      `HEAD_DIM = 64, HALF_ROT = 24, PASS_LEN = 16, BLOCK_M = 128`, 256 threads (8 warps, 16 rows/warp).
//      Warp-shuffle RMSNorm (0 SMEM), register split-half 3D-RoPE, `__half2` Q staging (0 stack spill!),
//      coalesced K_fp16 / V_fp16 stores, and 8-warp reduced K_sum / V_sum / V_min / V_max partials.
//   2. `vae_kv_reduce_smooth_quant_d64_sm89`:
//      `grid = (n_k_blk, B*H)`, 128 threads (4 warps). Reduces `n_q_blk` L2-hot stat blocks in registers
//      (eliminating 2,160 PyTorch reduction launches/vid!), writes `V_mean` & `V_scale` on `blk_n == 0`
//      (Fix 78-1), quantizes smooth-K INT8 with exact OOB zero-mask, and writes 16-col-bijection V_fp8 (E4M3).

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

__device__ __forceinline__ float warp_sum_32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ int8_t quant_i8_rn(float v, float inv_s) {
    int q = min(127, max(-127, __float2int_rn(v * inv_s)));
    return static_cast<int8_t>(q);
}

// ============================================================================
// Kernel 1: vae_i32_qkv_rope_qint8_kvstats_sm89_{b0,b1}
//   grid = (n_q_blk, H, B), block = (256, 1, 1) -> 8 warps, each warp handles 16 rows.
//   Lane mapping for Q/K (HEAD_DIM=64, HALF_ROT=24, PASS_LEN=16):
//     lane < 24:  (c0 = lane, c1 = lane + 24)  -> exact RoPE pair in SAME thread!
//     lane >= 24: (c0 = 48 + (lane - 24)*2, c1 = c0 + 1) -> pass-through dims!
//   Lane mapping for V (no RoPE):
//     lane 0..31: (d0 = lane*2, d1 = lane*2 + 1) -> coalesced int2 loads & half2 stores!
// ============================================================================
template <int HAS_BIAS>
__device__ __forceinline__ void vae_i32_qkv_rope_qint8_kvstats_sm89_impl(
    const int32_t* __restrict__ Acc,
    const float* __restrict__ XS,
    const float* __restrict__ WS,
    const float* __restrict__ Bias,
    const float* __restrict__ Cos,
    const float* __restrict__ Sin,
    int8_t* __restrict__ Q_i8,
    float* __restrict__ Q_sc,
    __half* __restrict__ K_fp16,
    __half* __restrict__ V_fp16,
    float* __restrict__ K_sum,
    float* __restrict__ V_sum,
    float* __restrict__ V_min,
    float* __restrict__ V_max,
    int64_t stride_acc_m,
    int64_t stride_cos_s,
    int64_t stride_sin_s,
    int seq_len,
    int n_q_blk,
    int H,
    float eps,
    float sm_scale_log2
) {
    const int blk_m = blockIdx.x;
    const int off_h = blockIdx.y;
    const int off_b = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int inner = H * 64;
    const int q_col0 = off_h * 64;
    const int k_col0 = inner + q_col0;
    const int v_col0 = 2 * inner + q_col0;
    const int64_t bh = static_cast<int64_t>(off_b) * H + off_h;
    const int64_t stat_base = (bh * n_q_blk + blk_m) * 64;

    const int row0_in_blk = warp_id * 16;

    // Shared memory: 8 warps * 64 floats = 2048 B for K_sum/V_sum/V_min/V_max reduction (reused sequentially)
    __shared__ float smem_red[8][64];
    __shared__ float smem_qmax[8];

    // ------------------------------------------------------------------------
    // Pass 1: V [128, 64] -> V_fp16 + V_sum / V_min / V_max partials
    // ------------------------------------------------------------------------
    {
        const int d0 = lane_id * 2;
        const float2 vws = *reinterpret_cast<const float2*>(WS + v_col0 + d0);
        const float2 vb = HAS_BIAS ? (*reinterpret_cast<const float2*>(Bias + v_col0 + d0)) : make_float2(0.0f, 0.0f);
        float vs0 = 0.0f, vs1 = 0.0f;
        float vn0 = 1.0e30f, vn1 = 1.0e30f;
        float vx0 = -1.0e30f, vx1 = -1.0e30f;

        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            const int m = blk_m * 128 + row0_in_blk + r;
            if (m < seq_len) {
                const int64_t flat_m = static_cast<int64_t>(off_b) * seq_len + m;
                const float xs = XS[flat_m];
                const int2 av = __ldg(reinterpret_cast<const int2*>(Acc + flat_m * stride_acc_m + v_col0 + d0));
                float v0 = static_cast<float>(av.x) * xs * vws.x;
                float v1 = static_cast<float>(av.y) * xs * vws.y;
                if (HAS_BIAS) {
                    v0 += vb.x;
                    v1 += vb.y;
                }
                *reinterpret_cast<__half2*>(V_fp16 + (bh * seq_len + m) * 64 + d0) = __floats2half2_rn(v0, v1);
                vs0 += v0; vs1 += v1;
                vn0 = fminf(vn0, v0); vn1 = fminf(vn1, v1);
                vx0 = fmaxf(vx0, v0); vx1 = fmaxf(vx1, v1);
            }
        }
        // Reduce V_sum across 8 warps
        smem_red[warp_id][d0]     = vs0;
        smem_red[warp_id][d0 + 1] = vs1;
        __syncthreads();
        if (tid < 64) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += smem_red[w][tid];
            V_sum[stat_base + tid] = s;
        }
        __syncthreads();
        // Reduce V_min across 8 warps
        smem_red[warp_id][d0]     = vn0;
        smem_red[warp_id][d0 + 1] = vn1;
        __syncthreads();
        if (tid < 64) {
            float mn = 1.0e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mn = fminf(mn, smem_red[w][tid]);
            V_min[stat_base + tid] = mn;
        }
        __syncthreads();
        // Reduce V_max across 8 warps
        smem_red[warp_id][d0]     = vx0;
        smem_red[warp_id][d0 + 1] = vx1;
        __syncthreads();
        if (tid < 64) {
            float mx = -1.0e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) mx = fmaxf(mx, smem_red[w][tid]);
            V_max[stat_base + tid] = mx;
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Pass 2: Q [128, 64] -> RMSNorm + 3D-RoPE -> stage __half2[16] -> Q_i8 + Q_sc
    // ------------------------------------------------------------------------
    const bool is_rot = (lane_id < 24);
    const int c0 = is_rot ? lane_id : (48 + (lane_id - 24) * 2);
    const int c1 = is_rot ? (lane_id + 24) : (c0 + 1);

    {
        const float qws0 = __ldg(WS + q_col0 + c0);
        const float qws1 = __ldg(WS + q_col0 + c1);
        const float qb0 = HAS_BIAS ? __ldg(Bias + q_col0 + c0) : 0.0f;
        const float qb1 = HAS_BIAS ? __ldg(Bias + q_col0 + c1) : 0.0f;

        __half2 q_stage[16];
        float th_qmax = 0.0f;

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = blk_m * 128 + row0_in_blk + r;
            if (m < seq_len) {
                const int64_t flat_m = static_cast<int64_t>(off_b) * seq_len + m;
                const float xs = XS[flat_m];
                const int32_t* acc_r = Acc + flat_m * stride_acc_m + q_col0;
                float v0 = static_cast<float>(__ldg(acc_r + c0)) * xs * qws0;
                float v1 = static_cast<float>(__ldg(acc_r + c1)) * xs * qws1;
                if (HAS_BIAS) {
                    v0 += qb0;
                    v1 += qb1;
                }
                const float ss = warp_sum_32(v0 * v0 + v1 * v1);
                const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
                v0 *= rstd;
                v1 *= rstd;

                float r0, r1;
                if (is_rot) {
                    const float cos_lo = __ldg(Cos + static_cast<int64_t>(m) * stride_cos_s + c0);
                    const float sin_lo = __ldg(Sin + static_cast<int64_t>(m) * stride_sin_s + c0);
                    const float cos_hi = __ldg(Cos + static_cast<int64_t>(m) * stride_cos_s + c1);
                    const float sin_hi = __ldg(Sin + static_cast<int64_t>(m) * stride_sin_s + c1);
                    r0 = (v0 * cos_lo - v1 * sin_lo) * sm_scale_log2;
                    r1 = (v1 * cos_hi + v0 * sin_hi) * sm_scale_log2;
                } else {
                    r0 = v0 * sm_scale_log2;
                    r1 = v1 * sm_scale_log2;
                }
                th_qmax = fmaxf(th_qmax, fmaxf(fabsf(r0), fabsf(r1)));
                q_stage[r] = __floats2half2_rn(r0, r1);
            } else {
                q_stage[r] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        const float wmax = warp_max_32(th_qmax);
        if (lane_id == 0) smem_qmax[warp_id] = wmax;
        __syncthreads();
        float blk_max = smem_qmax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) blk_max = fmaxf(blk_max, smem_qmax[w]);
        const float q_sc = fmaxf(blk_max * (1.0f / 127.0f), 1.0e-12f);
        const float q_inv = 1.0f / q_sc;
        if (tid == 0) Q_sc[bh * n_q_blk + blk_m] = q_sc;

        int8_t* q_out_blk = Q_i8 + (bh * n_q_blk * 128 + blk_m * 128 + row0_in_blk) * 64;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int m = blk_m * 128 + row0_in_blk + r;
            int8_t* q_row = q_out_blk + r * 64;
            if (m < seq_len) {
                const float2 f2 = __half22float2(q_stage[r]);
                q_row[c0] = quant_i8_rn(f2.x, q_inv);
                q_row[c1] = quant_i8_rn(f2.y, q_inv);
            } else {
                q_row[c0] = 0;
                q_row[c1] = 0;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pass 3: K [128, 64] -> RMSNorm + 3D-RoPE -> K_fp16 + K_sum partials
    // ------------------------------------------------------------------------
    {
        const float kws0 = __ldg(WS + k_col0 + c0);
        const float kws1 = __ldg(WS + k_col0 + c1);
        const float kb0 = HAS_BIAS ? __ldg(Bias + k_col0 + c0) : 0.0f;
        const float kb1 = HAS_BIAS ? __ldg(Bias + k_col0 + c1) : 0.0f;

        float ks0 = 0.0f, ks1 = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            const int m = blk_m * 128 + row0_in_blk + r;
            if (m < seq_len) {
                const int64_t flat_m = static_cast<int64_t>(off_b) * seq_len + m;
                const float xs = XS[flat_m];
                const int32_t* acc_r = Acc + flat_m * stride_acc_m + k_col0;
                float v0 = static_cast<float>(__ldg(acc_r + c0)) * xs * kws0;
                float v1 = static_cast<float>(__ldg(acc_r + c1)) * xs * kws1;
                if (HAS_BIAS) {
                    v0 += kb0;
                    v1 += kb1;
                }
                const float ss = warp_sum_32(v0 * v0 + v1 * v1);
                const float rstd = rsqrtf(ss * (1.0f / 64.0f) + eps);
                v0 *= rstd;
                v1 *= rstd;

                float r0, r1;
                if (is_rot) {
                    const float cos_lo = __ldg(Cos + static_cast<int64_t>(m) * stride_cos_s + c0);
                    const float sin_lo = __ldg(Sin + static_cast<int64_t>(m) * stride_sin_s + c0);
                    const float cos_hi = __ldg(Cos + static_cast<int64_t>(m) * stride_cos_s + c1);
                    const float sin_hi = __ldg(Sin + static_cast<int64_t>(m) * stride_sin_s + c1);
                    r0 = v0 * cos_lo - v1 * sin_lo;
                    r1 = v1 * cos_hi + v0 * sin_hi;
                } else {
                    r0 = v0;
                    r1 = v1;
                }
                __half* k_row = K_fp16 + (bh * seq_len + m) * 64;
                k_row[c0] = __float2half_rn(r0);
                k_row[c1] = __float2half_rn(r1);
                ks0 += r0;
                ks1 += r1;
            }
        }
        smem_red[warp_id][c0] = ks0;
        smem_red[warp_id][c1] = ks1;
        __syncthreads();
        if (tid < 64) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += smem_red[w][tid];
            K_sum[stat_base + tid] = s;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_i32_qkv_rope_qint8_kvstats_sm89_b0(
    const int32_t* Acc, const float* XS, const float* WS, const float* Bias,
    const float* Cos, const float* Sin,
    int8_t* Q_i8, float* Q_sc, __half* K_fp16, __half* V_fp16,
    float* K_sum, float* V_sum, float* V_min, float* V_max,
    int64_t stride_acc_m, int64_t stride_cos_s, int64_t stride_sin_s,
    int seq_len, int n_q_blk, int H, float eps, float sm_scale_log2
) {
    vae_i32_qkv_rope_qint8_kvstats_sm89_impl<0>(
        Acc, XS, WS, Bias, Cos, Sin, Q_i8, Q_sc, K_fp16, V_fp16,
        K_sum, V_sum, V_min, V_max,
        stride_acc_m, stride_cos_s, stride_sin_s, seq_len, n_q_blk, H, eps, sm_scale_log2
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_i32_qkv_rope_qint8_kvstats_sm89_b1(
    const int32_t* Acc, const float* XS, const float* WS, const float* Bias,
    const float* Cos, const float* Sin,
    int8_t* Q_i8, float* Q_sc, __half* K_fp16, __half* V_fp16,
    float* K_sum, float* V_sum, float* V_min, float* V_max,
    int64_t stride_acc_m, int64_t stride_cos_s, int64_t stride_sin_s,
    int seq_len, int n_q_blk, int H, float eps, float sm_scale_log2
) {
    vae_i32_qkv_rope_qint8_kvstats_sm89_impl<1>(
        Acc, XS, WS, Bias, Cos, Sin, Q_i8, Q_sc, K_fp16, V_fp16,
        K_sum, V_sum, V_min, V_max,
        stride_acc_m, stride_cos_s, stride_sin_s, seq_len, n_q_blk, H, eps, sm_scale_log2
    );
}

// ============================================================================
// Kernel 2 (Fix 78-1): vae_kv_reduce_smooth_quant_d64_sm89
//   grid = (n_k_blk, B * H), block = (128, 1, 1) -> 4 warps, 16 rows/warp.
//   Step 1: Reduce `n_q_blk` stat blocks in registers -> `K_mean`, `V_mean`, `V_scale` (+ write V_mean/V_scale if blk_n==0!).
//   Step 2: Smooth-K INT8 with exact OOB zero-mask (`K_i8`, `K_sc`).
//   Step 3: Smooth-V FP8-E4M3 16-col bijection transpose (`[64, 64]` via padded SMEM, coalesced uint4 writes).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4)
void vae_kv_reduce_smooth_quant_d64_sm89(
    const __half* __restrict__ K_fp16,
    const __half* __restrict__ V_fp16,
    const float* __restrict__ K_sum,
    const float* __restrict__ V_sum,
    const float* __restrict__ V_min,
    const float* __restrict__ V_max,
    float* __restrict__ V_mean_out,
    float* __restrict__ V_scale_out,
    int8_t* __restrict__ K_i8,
    float* __restrict__ K_sc,
    uint8_t* __restrict__ V_fp8,
    int seq_len,
    int n_q_blk,
    int n_k_blk
) {
    const int blk_n = blockIdx.x;
    const int64_t bh = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float s_km[64];
    __shared__ float s_vm[64];
    __shared__ float s_vinv[64];
    __shared__ float s_kmax[4];
    __shared__ uint8_t s_vfp8[64][65];

    // Step 1: Reduce L2-hot stat partials across n_q_blk
    if (tid < 64) {
        float ks = 0.0f, vs = 0.0f;
        float vn = 1.0e30f, vx = -1.0e30f;
        const int64_t base = bh * n_q_blk * 64 + tid;
        for (int qb = 0; qb < n_q_blk; ++qb) {
            const int64_t off = base + static_cast<int64_t>(qb) * 64;
            ks += __ldg(K_sum + off);
            vs += __ldg(V_sum + off);
            vn = fminf(vn, __ldg(V_min + off));
            vx = fmaxf(vx, __ldg(V_max + off));
        }
        const float inv_s = 1.0f / static_cast<float>(seq_len);
        const float km = ks * inv_s;
        const float vm = vs * inv_s;
        const float amax = fmaxf(fabsf(vx - vm), fabsf(vn - vm));
        const float v_sc = fmaxf(amax * (1.0f / 7.5f), 1.0e-6f);
        s_km[tid] = km;
        s_vm[tid] = vm;
        s_vinv[tid] = 1.0f / v_sc;
        if (blk_n == 0) {
            V_mean_out[bh * 64 + tid] = vm;
            V_scale_out[bh * 64 + tid] = v_sc;
        }
    }
    __syncthreads();

    // Step 2: Smooth-K INT8 (4 warps * 16 rows = 64 rows; lane owns cols d0=2*lane, d1=2*lane+1)
    {
        const int d0 = lane_id * 2;
        const float km0 = s_km[d0];
        const float km1 = s_km[d0 + 1];
        const int row0 = warp_id * 16;

        __half2 k_stage[16];
        float th_kmax = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int n = blk_n * 64 + row0 + r;
            if (n < seq_len) {
                const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(K_fp16 + (bh * seq_len + n) * 64 + d0));
                const float2 f2 = __half22float2(h2);
                const float k0 = f2.x - km0;
                const float k1 = f2.y - km1;
                th_kmax = fmaxf(th_kmax, fmaxf(fabsf(k0), fabsf(k1)));
                k_stage[r] = __floats2half2_rn(k0, k1);
            } else {
                k_stage[r] = __floats2half2_rn(0.0f, 0.0f);
            }
        }

        const float wmax = warp_max_32(th_kmax);
        if (lane_id == 0) s_kmax[warp_id] = wmax;
        __syncthreads();
        float blk_max = fmaxf(fmaxf(s_kmax[0], s_kmax[1]), fmaxf(s_kmax[2], s_kmax[3]));
        const float k_sc = fmaxf(blk_max * (1.0f / 127.0f), 1.0e-12f);
        const float k_inv = 1.0f / k_sc;
        if (tid == 0) K_sc[bh * n_k_blk + blk_n] = k_sc;

        int8_t* k_out_base = K_i8 + (bh * n_k_blk * 64 + blk_n * 64 + row0) * 64 + d0;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int n = blk_n * 64 + row0 + r;
            int8_t* dst = k_out_base + r * 64;
            if (n < seq_len) {
                const float2 f2 = __half22float2(k_stage[r]);
                dst[0] = quant_i8_rn(f2.x, k_inv);
                dst[1] = quant_i8_rn(f2.y, k_inv);
            } else {
                dst[0] = 0;
                dst[1] = 0;
            }
        }
    }

    // Step 3: Smooth-V FP8-E4M3 16-col bijection + transpose -> V_fp8[bh, blk_n, d, j]
    {
        const int d0 = lane_id * 2;
        const float vm0 = s_vm[d0];
        const float vm1 = s_vm[d0 + 1];
        const float vi0 = s_vinv[d0];
        const float vi1 = s_vinv[d0 + 1];
        const int j0 = warp_id * 16;

        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            const int j = j0 + r;
            const int j16 = j & 15;
            const int g16 = j & (~15);
            const int k_orig = g16 + ((j16 & 1) | ((j16 & 2) << 2) | ((j16 & 12) >> 1));
            const int n = blk_n * 64 + k_orig;
            uint8_t fp8_0 = 0, fp8_1 = 0;
            if (n < seq_len) {
                const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(V_fp16 + (bh * seq_len + n) * 64 + d0));
                const float2 f2 = __half22float2(h2);
                const float v0 = fminf(fmaxf((f2.x - vm0) * vi0, -7.5f), 7.5f);
                const float v1 = fminf(fmaxf((f2.y - vm1) * vi1, -7.5f), 7.5f);
                fp8_0 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0, __NV_SATFINITE, __NV_E4M3));
                fp8_1 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1, __NV_SATFINITE, __NV_E4M3));
            }
            s_vfp8[d0][j]     = fp8_0;
            s_vfp8[d0 + 1][j] = fp8_1;
        }
        __syncthreads();

        // Coalesced 16-byte stores: 4 threads per row d (each writes 16 bytes -> 64 bytes/row)
        // 128 threads * 2 iterations = 256 uint4 stores = 64 rows * 64 bytes = 4096 bytes!
        uint8_t* v_out_blk = V_fp8 + (bh * n_k_blk + blk_n) * 4096;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            const int idx = iter * 128 + tid;     // 0..255
            const int d = idx >> 2;               // 0..63
            const int j_off = (idx & 3) * 16;     // 0, 16, 32, 48
            uint4 pack;
            const uint8_t* src = &s_vfp8[d][j_off];
            pack.x = static_cast<uint32_t>(src[0])  | (static_cast<uint32_t>(src[1])  << 8) | (static_cast<uint32_t>(src[2])  << 16) | (static_cast<uint32_t>(src[3])  << 24);
            pack.y = static_cast<uint32_t>(src[4])  | (static_cast<uint32_t>(src[5])  << 8) | (static_cast<uint32_t>(src[6])  << 16) | (static_cast<uint32_t>(src[7])  << 24);
            pack.z = static_cast<uint32_t>(src[8])  | (static_cast<uint32_t>(src[9])  << 8) | (static_cast<uint32_t>(src[10]) << 16) | (static_cast<uint32_t>(src[11]) << 24);
            pack.w = static_cast<uint32_t>(src[12]) | (static_cast<uint32_t>(src[13]) << 8) | (static_cast<uint32_t>(src[14]) << 16) | (static_cast<uint32_t>(src[15]) << 24);
            *reinterpret_cast<uint4*>(v_out_blk + d * 64 + j_off) = pack;
        }
    }
}
