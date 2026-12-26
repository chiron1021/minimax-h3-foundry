// PROP-69A: Native SM89 CUDA `mma.sync` Dense `D=64` ViT3D Video VAE Attention Kernel.
//
// - QK: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (660.6 TOPS INT8 IMMA)
// - PV: `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (660.6 TFLOPS Ada FP8-E4M3 FP16-acc!)
// - Architecture tuned specifically for D=64 (`H=32, S=1797, B=14`):
//   * Q[128, 64] loaded ONCE into registers (`uint32_t q_reg[2][4]` = ONLY 8 regs/thread!) via shared staging.
//   * 3-stage `cp.async` KV pipeline in ONLY 24 KB SMEM (`3 x (4 KB K + 4 KB V)`) -> 2 CTAs/SM (16 warps/SM)
//     AND leaves 52 KB L1 cache per SM, with ONLY ONE `__syncthreads()` per K-block and ZERO register spills!
//   * Warp-guarded `o_acc` rescale (`__any_sync`) skips redundant FP32 rescales!
//   * Dynamic tail-masking (`S_t % 64`, e.g., `1797 % 64 = 5`, Fix 69-1) + direct strided FP16/BF16 output
//     (supports direct NHD `[B, S, H, 64]` output, eliminating `out.transpose(1, 2).contiguous()`!).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t c0, uint32_t c1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n"
        : "=r"(d0), "=r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1)
    );
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    uint16_t lo = cvt_f32x2_to_e4m3x2(v0, v1);
    uint16_t hi = cvt_f32x2_to_e4m3x2(v2, v3);
    return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float r;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(x));
    return r;
}

// 64-byte row stride (4 x 16B chunks), XOR swizzled on (row >> 1) & 3 -> 0 bank conflicts for ldmatrix.x4!
__device__ __forceinline__ uint32_t swiz64_off(int row, int c16) {
    return static_cast<uint32_t>((row << 6) | ((c16 ^ ((row >> 1) & 3)) << 4));
}

template <int OUT_IS_BF16>
__device__ __forceinline__ void vae_sage_sm89_d64_fwd_impl(
    const int8_t* __restrict__ Q,       // [B, H, n_q_blk*128, 64]
    const int8_t* __restrict__ K,       // [B, H, n_k_blk*64, 64]
    const uint8_t* __restrict__ V_fp8,  // [B, H, n_k_blk, 64, 64] (permuted 16-col bijection, zero-padded tail)
    const float* __restrict__ V_mean,   // [B, H, 64]
    const float* __restrict__ V_scale,  // [B, H, 64]
    const float* __restrict__ Q_scale,  // [B, H, n_q_blk]
    const float* __restrict__ K_scale,  // [B, H, n_k_blk]
    void* __restrict__ Out,             // arbitrary strided [B, H, S, 64] or [B, S, H, 64] (stride_od == 1)
    int64_t stride_oz,
    int64_t stride_oh,
    int64_t stride_on,
    int qo_len,
    int kv_len,
    int n_q_blk,
    int n_k_blk,
    int H
) {
    const int start_m    = blockIdx.x;
    const int off_h      = blockIdx.y;
    const int off_z      = blockIdx.z;
    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane_id    = tid & 31;
    const int group_id   = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;

    const int64_t bh = static_cast<int64_t>(off_z) * H + off_h;

    // 24 KB total SMEM: stage 0..2 each 8 KB (4 KB K + 4 KB V). Stage 0 doubles as Q staging in prologue!
    __shared__ __align__(128) uint8_t smem[3 * 8192];
    const uint32_t sbase = cvta_smem(&smem[0]);

    // 1. Load Q[128, 64] (8 KB) into smem[0..8191], then into persistent q_reg[2][4] (ONLY 8 regs/thread!)
    {
        const int8_t* Q_ptr = Q + (bh * (static_cast<int64_t>(n_q_blk) * 128) + static_cast<int64_t>(start_m) * 128) * 64;
        const int qr = tid >> 2;   // 0..63
        const int qc = tid & 3;    // 0..3 (16B chunks)
        cp_async_cg_16(sbase + swiz64_off(qr, qc), Q_ptr + static_cast<int64_t>(qr) * 64 + qc * 16);
        cp_async_cg_16(sbase + swiz64_off(qr + 64, qc), Q_ptr + static_cast<int64_t>(qr + 64) * 64 + qc * 16);
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();
    }

    const int q_row_ld = warp_id * 16 + (lane_id & 15);
    const int q_c16_sub = (lane_id >> 4);
    uint32_t q_reg[2][4];
    ldmatrix_x4(q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], sbase + swiz64_off(q_row_ld, q_c16_sub));
    ldmatrix_x4(q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], sbase + swiz64_off(q_row_ld, 2 + q_c16_sub));
    __syncthreads(); // Safe to overwrite smem[0] with KV stage 0!

    const float q_scale = Q_scale[bh * n_q_blk + start_m];
    const int8_t* K_base = K + bh * (static_cast<int64_t>(n_k_blk) * 64) * 64;
    const uint8_t* V_base = V_fp8 + bh * static_cast<int64_t>(n_k_blk) * 4096;
    const float* K_scale_base = K_scale + bh * n_k_blk;

    float m_i0 = -1.0e30f;
    float m_i1 = -1.0e30f;
    float l_i0 = 0.0f;
    float l_i1 = 0.0f;
    float o_acc[8][4];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        o_acc[d][0] = 0.0f;
        o_acc[d][1] = 0.0f;
        o_acc[d][2] = 0.0f;
        o_acc[d][3] = 0.0f;
    }

    const int kv_r = tid >> 2; // 0..63
    const int kv_c = tid & 3;  // 0..3
    const uint32_t kv_swiz = swiz64_off(kv_r, kv_c);
    const int kv_gmem_off = kv_r * 64 + kv_c * 16;

    auto prefetch_kv = [&](int stg, int blk) __attribute__((always_inline)) {
        const uint32_t sb = sbase + static_cast<uint32_t>(stg) * 8192u;
        const int8_t* kp = K_base + static_cast<int64_t>(blk) * 4096;
        const uint8_t* vp = V_base + static_cast<int64_t>(blk) * 4096;
        cp_async_cg_16(sb + kv_swiz, kp + kv_gmem_off);
        cp_async_cg_16(sb + 4096u + kv_swiz, vp + kv_gmem_off);
        cp_async_commit_group();
    };

    // 3-stage pipeline prologue: prefetch blk 0 and blk 1
    if (n_k_blk > 0) prefetch_kv(0, 0);
    if (n_k_blk > 1) prefetch_kv(1, 1);

    const int ld_b_row_off = (lane_id & 7) + ((lane_id >> 4) * 8);
    const int ld_b_c16_sub = (lane_id >> 3) & 1;
    const int last_k_blk = n_k_blk - 1;
    const int tail_valid = kv_len - last_k_blk * 64;

    int stg = 0;
    for (int blk_n = 0; blk_n < n_k_blk; ++blk_n) {
        // Wait for current stage `blk_n` (leaving at most 1 group in flight if blk_n+1 exists)
        if (blk_n + 1 < n_k_blk) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        // Issue prefetch for `blk_n + 2` into free stage `(stg + 2) % 3` BEFORE compute!
        // Because all warps passed __syncthreads() after finishing `blk_n - 1` (which used `(stg + 2) % 3`),
        // `(stg + 2) % 3` is 100% free with ONLY ONE __syncthreads() per iteration!
        if (blk_n + 2 < n_k_blk) {
            const int nxt_stg = (stg == 0) ? 2 : (stg - 1);
            prefetch_kv(nxt_stg, blk_n + 2);
        }

        const uint32_t sb = sbase + static_cast<uint32_t>(stg) * 8192u;

        // 2. QK = Q_int8 [16, 64] @ K_int8 [64, 64]^T -> S[8][4]
        union {
            int32_t i[8][4];
            float f[8][4];
        } s_buf;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_buf.i[nt][0] = 0;
            s_buf.i[nt][1] = 0;
            s_buf.i[nt][2] = 0;
            s_buf.i[nt][3] = 0;
        }
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int c16_ld = kc * 2 + ld_b_c16_sub;
            #pragma unroll
            for (int nt2 = 0; nt2 < 4; ++nt2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, sb + swiz64_off(nt2 * 16 + ld_b_row_off, c16_ld));
                mma_m16n8k32_s32_s8(
                    s_buf.i[nt2 * 2][0], s_buf.i[nt2 * 2][1], s_buf.i[nt2 * 2][2], s_buf.i[nt2 * 2][3],
                    q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], b0, b1
                );
                mma_m16n8k32_s32_s8(
                    s_buf.i[nt2 * 2 + 1][0], s_buf.i[nt2 * 2 + 1][1], s_buf.i[nt2 * 2 + 1][2], s_buf.i[nt2 * 2 + 1][3],
                    q_reg[kc][0], q_reg[kc][1], q_reg[kc][2], q_reg[kc][3], b2, b3
                );
            }
        }

        // 3. Rescale QK + dynamic S_t tail mask (Fix 69-1) + Online Softmax
        const float qk_scale = q_scale * K_scale_base[blk_n];
        const bool is_tail = (blk_n == last_k_blk) && (tail_valid < 64);

        float row_max0 = -1.0e30f;
        float row_max1 = -1.0e30f;
        if (!is_tail) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_buf.f[nt][0] = static_cast<float>(s_buf.i[nt][0]) * qk_scale;
                s_buf.f[nt][1] = static_cast<float>(s_buf.i[nt][1]) * qk_scale;
                s_buf.f[nt][2] = static_cast<float>(s_buf.i[nt][2]) * qk_scale;
                s_buf.f[nt][3] = static_cast<float>(s_buf.i[nt][3]) * qk_scale;
                row_max0 = fmaxf(row_max0, fmaxf(s_buf.f[nt][0], s_buf.f[nt][1]));
                row_max1 = fmaxf(row_max1, fmaxf(s_buf.f[nt][2], s_buf.f[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                s_buf.f[nt][0] = (c0 < tail_valid) ? (static_cast<float>(s_buf.i[nt][0]) * qk_scale) : -1.0e30f;
                s_buf.f[nt][1] = (c1 < tail_valid) ? (static_cast<float>(s_buf.i[nt][1]) * qk_scale) : -1.0e30f;
                s_buf.f[nt][2] = (c0 < tail_valid) ? (static_cast<float>(s_buf.i[nt][2]) * qk_scale) : -1.0e30f;
                s_buf.f[nt][3] = (c1 < tail_valid) ? (static_cast<float>(s_buf.i[nt][3]) * qk_scale) : -1.0e30f;
                row_max0 = fmaxf(row_max0, fmaxf(s_buf.f[nt][0], s_buf.f[nt][1]));
                row_max1 = fmaxf(row_max1, fmaxf(s_buf.f[nt][2], s_buf.f[nt][3]));
            }
        }
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

        const float m_new0 = fmaxf(m_i0, row_max0);
        const float m_new1 = fmaxf(m_i1, row_max1);
        const unsigned need_r0 = __any_sync(0xffffffffu, m_new0 > m_i0);
        const unsigned need_r1 = __any_sync(0xffffffffu, m_new1 > m_i1);
        const float alpha0 = need_r0 ? fast_exp2(m_i0 - m_new0) : 1.0f;
        const float alpha1 = need_r1 ? fast_exp2(m_i1 - m_new1) : 1.0f;
        m_i0 = m_new0;
        m_i1 = m_new1;

        const float m_shift0 = m_new0 - 7.0f; // fuses * 128.0f into exp2!
        const float m_shift1 = m_new1 - 7.0f;
        float l_ij0 = 0.0f;
        float l_ij1 = 0.0f;
        if (!is_tail) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s_buf.f[nt][0] = fast_exp2(s_buf.f[nt][0] - m_shift0);
                s_buf.f[nt][1] = fast_exp2(s_buf.f[nt][1] - m_shift0);
                s_buf.f[nt][2] = fast_exp2(s_buf.f[nt][2] - m_shift1);
                s_buf.f[nt][3] = fast_exp2(s_buf.f[nt][3] - m_shift1);
                l_ij0 += s_buf.f[nt][0] + s_buf.f[nt][1];
                l_ij1 += s_buf.f[nt][2] + s_buf.f[nt][3];
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int c0 = nt * 8 + tid_in_grp * 2;
                const int c1 = c0 + 1;
                s_buf.f[nt][0] = (c0 < tail_valid) ? fast_exp2(s_buf.f[nt][0] - m_shift0) : 0.0f;
                s_buf.f[nt][1] = (c1 < tail_valid) ? fast_exp2(s_buf.f[nt][1] - m_shift0) : 0.0f;
                s_buf.f[nt][2] = (c0 < tail_valid) ? fast_exp2(s_buf.f[nt][2] - m_shift1) : 0.0f;
                s_buf.f[nt][3] = (c1 < tail_valid) ? fast_exp2(s_buf.f[nt][3] - m_shift1) : 0.0f;
                l_ij0 += s_buf.f[nt][0] + s_buf.f[nt][1];
                l_ij1 += s_buf.f[nt][2] + s_buf.f[nt][3];
            }
        }
        l_ij0 += __shfl_xor_sync(0xffffffff, l_ij0, 1);
        l_ij0 += __shfl_xor_sync(0xffffffff, l_ij0, 2);
        l_ij1 += __shfl_xor_sync(0xffffffff, l_ij1, 1);
        l_ij1 += __shfl_xor_sync(0xffffffff, l_ij1, 2);

        l_i0 = l_i0 * alpha0 + l_ij0;
        l_i1 = l_i1 * alpha1 + l_ij1;

        if (need_r0) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_acc[d][0] *= alpha0;
                o_acc[d][1] *= alpha0;
            }
        }
        if (need_r1) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_acc[d][2] *= alpha1;
                o_acc[d][3] *= alpha1;
            }
        }

        // 4. Zero-shuffle P -> FP8-E4M3 packing (`s_buf.f` is ALREADY in [0, 128]!)
        uint32_t p_reg[2][4];
        #pragma unroll
        for (int kc = 0; kc < 2; ++kc) {
            const int b = kc * 4;
            p_reg[kc][0] = pack_f32x4_to_e4m3x4(s_buf.f[b][0], s_buf.f[b][1], s_buf.f[b + 1][0], s_buf.f[b + 1][1]);
            p_reg[kc][1] = pack_f32x4_to_e4m3x4(s_buf.f[b][2], s_buf.f[b][3], s_buf.f[b + 1][2], s_buf.f[b + 1][3]);
            p_reg[kc][2] = pack_f32x4_to_e4m3x4(s_buf.f[b + 2][0], s_buf.f[b + 2][1], s_buf.f[b + 3][0], s_buf.f[b + 3][1]);
            p_reg[kc][3] = pack_f32x4_to_e4m3x4(s_buf.f[b + 2][2], s_buf.f[b + 2][3], s_buf.f[b + 3][2], s_buf.f[b + 3][3]);
        }

        // 5. PV = P_fp8 [16, 64] @ V_fp8 [64, 64]^T via 660.6 TFLOPS SM89 FP8-E4M3 f16-acc MMA!
        const uint32_t sv = sb + 4096u;
        #pragma unroll
        for (int dt2 = 0; dt2 < 4; ++dt2) {
            const int v_row = dt2 * 16 + ld_b_row_off;
            uint32_t vb0, vb1, vb2, vb3, d0_a, d1_a, d0_b, d1_b;
            ldmatrix_x4(vb0, vb1, vb2, vb3, sv + swiz64_off(v_row, ld_b_c16_sub));
            mma_m16n8k32_f16_e4m3(d0_a, d1_a, p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], vb0, vb1, 0u, 0u);
            mma_m16n8k32_f16_e4m3(d0_b, d1_b, p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], vb2, vb3, 0u, 0u);
            ldmatrix_x4(vb0, vb1, vb2, vb3, sv + swiz64_off(v_row, 2 + ld_b_c16_sub));
            mma_m16n8k32_f16_e4m3(d0_a, d1_a, p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], vb0, vb1, d0_a, d1_a);
            mma_m16n8k32_f16_e4m3(d0_b, d1_b, p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], vb2, vb3, d0_b, d1_b);

            const float2 f0_a = __half22float2(*reinterpret_cast<const __half2*>(&d0_a));
            const float2 f1_a = __half22float2(*reinterpret_cast<const __half2*>(&d1_a));
            const float2 f0_b = __half22float2(*reinterpret_cast<const __half2*>(&d0_b));
            const float2 f1_b = __half22float2(*reinterpret_cast<const __half2*>(&d1_b));

            const int dt_a = dt2 * 2;
            const int dt_b = dt_a + 1;
            o_acc[dt_a][0] += f0_a.x;
            o_acc[dt_a][1] += f0_a.y;
            o_acc[dt_a][2] += f1_a.x;
            o_acc[dt_a][3] += f1_a.y;
            o_acc[dt_b][0] += f0_b.x;
            o_acc[dt_b][1] += f0_b.y;
            o_acc[dt_b][2] += f1_b.x;
            o_acc[dt_b][3] += f1_b.y;
        }

        stg = (stg == 2) ? 0 : (stg + 1);
    }

    // 6. Epilogue: O = (o_acc / l_i) * v_scale + v_mean -> direct strided HND or NHD output!
    const float inv_l0 = (l_i0 > 0.0f) ? (1.0f / l_i0) : 0.0f;
    const float inv_l1 = (l_i1 > 0.0f) ? (1.0f / l_i1) : 0.0f;
    const float* vm_ptr = V_mean + bh * 64;
    const float* vs_ptr = V_scale + bh * 64;

    const int q_row0 = start_m * 128 + warp_id * 16 + group_id;
    const int q_row1 = q_row0 + 8;
    const int64_t o_base_bh = static_cast<int64_t>(off_z) * stride_oz + static_cast<int64_t>(off_h) * stride_oh;

    if (OUT_IS_BF16) {
        __nv_bfloat16* O_bf16 = reinterpret_cast<__nv_bfloat16*>(Out) + o_base_bh;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int col = dt * 8 + tid_in_grp * 2;
            const float vs0 = vs_ptr[col], vs1 = vs_ptr[col + 1];
            const float vm0 = vm_ptr[col], vm1 = vm_ptr[col + 1];
            if (q_row0 < qo_len) {
                *reinterpret_cast<__nv_bfloat162*>(O_bf16 + static_cast<int64_t>(q_row0) * stride_on + col) =
                    __floats2bfloat162_rn(o_acc[dt][0] * inv_l0 * vs0 + vm0, o_acc[dt][1] * inv_l0 * vs1 + vm1);
            }
            if (q_row1 < qo_len) {
                *reinterpret_cast<__nv_bfloat162*>(O_bf16 + static_cast<int64_t>(q_row1) * stride_on + col) =
                    __floats2bfloat162_rn(o_acc[dt][2] * inv_l1 * vs0 + vm0, o_acc[dt][3] * inv_l1 * vs1 + vm1);
            }
        }
    } else {
        __half* O_fp16 = reinterpret_cast<__half*>(Out) + o_base_bh;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int col = dt * 8 + tid_in_grp * 2;
            const float vs0 = vs_ptr[col], vs1 = vs_ptr[col + 1];
            const float vm0 = vm_ptr[col], vm1 = vm_ptr[col + 1];
            if (q_row0 < qo_len) {
                *reinterpret_cast<__half2*>(O_fp16 + static_cast<int64_t>(q_row0) * stride_on + col) =
                    __floats2half2_rn(o_acc[dt][0] * inv_l0 * vs0 + vm0, o_acc[dt][1] * inv_l0 * vs1 + vm1);
            }
            if (q_row1 < qo_len) {
                *reinterpret_cast<__half2*>(O_fp16 + static_cast<int64_t>(q_row1) * stride_on + col) =
                    __floats2half2_rn(o_acc[dt][2] * inv_l1 * vs0 + vm0, o_acc[dt][3] * inv_l1 * vs1 + vm1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_sage_sm89_d64_fwd_fp16(
    const int8_t* Q, const int8_t* K, const uint8_t* V_fp8,
    const float* V_mean, const float* V_scale,
    const float* Q_scale, const float* K_scale,
    void* Out,
    int64_t stride_oz, int64_t stride_oh, int64_t stride_on,
    int qo_len, int kv_len, int n_q_blk, int n_k_blk, int H
) {
    vae_sage_sm89_d64_fwd_impl<0>(
        Q, K, V_fp8, V_mean, V_scale, Q_scale, K_scale, Out,
        stride_oz, stride_oh, stride_on, qo_len, kv_len, n_q_blk, n_k_blk, H
    );
}

extern "C" __global__ __launch_bounds__(256, 2)
void vae_sage_sm89_d64_fwd_bf16(
    const int8_t* Q, const int8_t* K, const uint8_t* V_fp8,
    const float* V_mean, const float* V_scale,
    const float* Q_scale, const float* K_scale,
    void* Out,
    int64_t stride_oz, int64_t stride_oh, int64_t stride_on,
    int qo_len, int kv_len, int n_q_blk, int n_k_blk, int H
) {
    vae_sage_sm89_d64_fwd_impl<1>(
        Q, K, V_fp8, V_mean, V_scale, Q_scale, K_scale, Out,
        stride_oz, stride_oh, stride_on, qo_len, kv_len, n_q_blk, n_k_blk, H
    );
}
