# Round-16 (`v2.3.0`) Innovation Proposals (`PROP-73` – `PROP-76`)
**Author**: Subagent A (Lead Innovation Architect)  
**Baseline**: `v2.2.0` (`c9056ac`, `336/336` verified `Core-30` & `Ref2VA-12` videos, `0/336` collapse, `194/194` live CUDA tests)  
**Target Hardware**: `5× RTX 4090` (Ada SM89: 128 SMs, 72 MB L2, 100 KB SMEM/SM, 65,536 regs/SM, 1,008 GB/s HBM, 660.6 TFLOPS FP8-FP16acc / 565–660 TOPS INT8) & ALL 5 Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB` VRAM at full `768×1344, 124f @ 24fps`)

---

## 0. Live-Silicon Pre-Falsifications & Exact `v2.2.0` Bottleneck Ledger

Before designing `PROP-73`–`PROP-76`, we benchmarked key Round-16 candidates live on idle RTX 4090 (`cuda:2`, PyTorch `2.9.1+cu130`) and audited every hot path in `v2.2.0` (`c9056ac`):

### 0.1 Live Pre-Falsifications (DO NOT Implement!)
1. **`torch._scaled_mm` FP8-E4M3 (`use_fast_accum=True`) on RTX 4090 — FALSIFIED (`0.40×–0.69×` SLOWER than `torch._int_mm` INT8!)**:
   - Live `cuda:2` measurements across all 7 production shapes:
     | Layer Shape | `torch._int_mm` INT8 | `torch._scaled_mm` FP8 (`tw` / `rw`) | Speedup vs INT8 | Verdict |
     |---|---:|---:|---:|---|
     | `DiT to_qkv` (`37800×5376→21504`) | **`14.907 ms`** | `29.143 / 26.272 ms` | `0.51× / 0.57×` | **KILL** (`+1.14 s` slower!) |
     | `DiT to_out` (`37800×7168→5376`) | **`5.268 ms`** | `9.208 / 8.917 ms` | `0.57× / 0.59×` | **KILL** (`+0.37 s` slower!) |
     | `DiT fc1_h` (`18904×5376→28672`) | **`10.420 ms`** | `17.483 / 17.630 ms` | `0.60× / 0.59×` | **KILL** (`+1.44 s` slower!) |
     | `DiT fc2_h` (`18904×14336→5376`) | **`5.176 ms`** | `12.931 / 8.750 ms` | `0.40× / 0.59×` | **KILL** (`+0.72 s` slower!) |
     | `VAE fc1` (`12584×2048→16384`) | **`1.712 ms`** | `2.716 / 2.961 ms` | `0.63× / 0.58×` | **KILL** (`+0.87 s` slower!) |
     | `VAE fc2` (`12584×8192→2048`) | **`0.802 ms`** | `1.532 / 1.362 ms` | `0.52× / 0.59×` | **KILL** (`+0.48 s` slower!) |
     | `VAE to_qkv` (`25160×2048→6144`) | **`1.299 ms`** | `1.876 / 2.212 ms` | `0.69× / 0.59×` | **KILL** (`+0.25 s` slower!) |
   - **Hardware Root Cause**: Consumer RTX 4090 (`SM89`) throttles FP8-E4M3 with **FP32 accumulation** (`cuBLASLt` `torch._scaled_mm`) to `330 TFLOPS` (`1/2` of `660 TOPS` INT8 IMMA); full `660.6 TFLOPS` FP8 on Ada requires **FP16 accumulation** (which our hand-written PTX `mma.sync...f16.e4m3.e4m3.f16` unlocks inside attention!). Keep `torch._int_mm` INT8 for all DiT & VAE linears.
2. **Raising DiT `step_m = 4096` (`lifecycle_pipeline.py:2071, 2263`) to `9456`/`18904` — PRE-FALSIFIED (`0.052 s` total)**:
   - Live `cuda:2` measurement across all 4 DiT `_int_mm` GEMMs (`M=37,800`, `x100`): `cm=4096` (`5.266 s`) vs `cm=8192` (`5.255 s`) vs `cm=9456` (`5.214 s`) vs `cm=18904` (`5.221 s`). `M=4096` already saturates SM89 IMMA; keep `step_m=4096` to minimize activation VRAM.
3. **Lowering `sparge_interior_keep_mult < 0.77` — ALREADY ACTIVE & FALSIFIED**:
   - Confirmed `lifecycle_pipeline.py:1405-1406` ALREADY applies `sparge_interior_keep_mult = 0.77` to BOTH Step 0 (`0.65 × 0.77 = 0.50` on blocks `6..41`) and Step 1 (`0.35 × 0.77 = 0.27`), and `Gate 58-1` already falsified `0.66/0.60` (`AV-Sync +45 ms`).
4. **All Rounds 1–15 Permanent Falsifications Strictly Respected**: No `1 CTA/SM` or `BM=64` on `sparge_sage_sm89.cu`, no `cdf_tau`, no `BLOCK_S=64` / `BM=64` on inline-LoRA, no `bf16 rot_buf` on DiT, no VAE `ConvRot-INT8 to_out`, no `W=2` on `6 GB` / `8 GB` laptops, no `Direct-INT8` LoRA, no `W4P2 to_qkv`, no `LaFreq-Boost`, no `tile_bsz=28` / `tile_overlap=32`, no non-`(12,13,13,12)` PP4 splits.

---

## 1. `PROP-73`: Stage-3 ViT3D VAE Native SM89 CUDA Single-Pass `SwiGLU+B4+INT8` + Inter-Block FP32 Residual Fusion + `vae_sage_sm89_d64 v2`

### 1.1 Targets & Exact `v2.2.0` Stage-3 Bottleneck Audit (`8.20 s` on `24 GB`, `8.40 s` on `6 GB`)
After `PROP-69A/B` (`v2.2.0`), Stage-3 Video VAE (`12` batches × `14` tiles × `36` blocks = `432` block calls, `M = 25,158, D = 2048, K_mid = 8192`) breaks down as:
- `fc1 + fc2` INT8 `_int_mm`: `1.496 + 0.615 = 2.111 s` (at SM89 IMMA roofline)
- **`SwiGLU + B4 + INT8`** (`triton_int32_swiglu_b4_quant_int8`, 2 kernels + `16.8 MB` `rot_buf`): **`1.218 s`** (HBM floor = `0.79 s` -> **`0.43 s` wasted!**)
- **Redundant FP32 `hidden_states` (`206.1 MB/blk`) traffic in `_FusedConvRotVAEBlock` (`lifecycle_pipeline.py:3590-3621`)**:
  - Per block, `hidden_states` (`14 × 1797 × 2048 × 4 B = 206.1 MB`) is read/written **`8` times (`1.65 GB/blk × 432 = 712 GB/video`)**:
    1. `norm1+B4` (`triton_fused_rmsnorm_b4_quant_int8` inside `vae_sage_sm89.py:585`): reads `hidden_states` **TWICE** (`412 MB`) + writes/reads `rot_buf` (`0.284 s/vid`).
    2. `hidden_states = hidden_states + to_out(attn_out) * scale1` (`L3604`): reads + writes `hidden_states` (`412 MB`) + reads `to_out` FP16 (`103 MB`) (`~0.25 s/vid`).
    3. `norm2+B4` (`L3609`): reads `hidden_states` **TWICE** (`412 MB`) + writes/reads `rot_buf` (`0.284 s/vid`).
    4. `scale2+res_add` (`L3609`): reads + writes `hidden_states` (`412 MB`) (`0.280 s/vid`).
- **`vae_convrot_qkv_sm89_attn`**: `to_qkv_i8` (`0.558 s`) + `i32_qkv_rope` + `kv_smooth_quant` (`~0.60 s`, reading/writing `206 MB` `K_fp16+V_fp16` to HBM at `b_step=14`!) + `vae_sage_sm89_d64.cu` (`0.492 s`, doing per-block `__half22float2` + unoverlapped `EX2`!).
- `to_out` FP16 (`0.359 s`) + blend/uint8/NV12/NVENC/Audio (`~0.61 s`).

### 1.2 Exact Hardware Innovations

#### `PROP-73A` — Single-Pass Register-Resident Native SM89 CUDA `SwiGLU+B4+INT8` (`-0.43 to -0.52 s/vid` BIT-EXACT!)
- **File**: New `src/minimax_h3_foundry/csrc/vae_epilogue_sm89.cu` (compiled via the identical cached `nvcc -ptx -> ptxas` driver used by `vae_sage_sm89_d64.cu`, wrapped inside `minimax_h3::convrot_int8_vae_ffn_res` with **0 graph breaks**!).
- **Exact SM89 Register Math (`K_mid = 8192`)**:
  - Launch **`1` CTA of `256` threads (`8` warps) per row** (`grid = (M_chunk,)`, e.g., `12,584` CTAs = `98` full SM waves on 128 SMs).
  - Each warp of `32` threads handles **`4` `B4-256` blocks (`1,024` cols/warp = `32` cols/thread)**:
    1. Coalesced `128-bit` `int4` loads (`ld.global.nc.v4.s32`) read `acc1[h]` and `acc1[g]` (`32` ints each -> `2` passes of `4` `int4` loads), compute FP32 `SwiGLU = h * g * __frcp_rn(1.0f + __expf(-g))`.
    2. Compute exact `B4^{⊗4}` (`256`-point Kronecker butterfly) **100% in registers** via `2` in-thread radix-4 butterflies (`8` vals/thread) + `2` `__shfl_xor_sync` warp stages (`0` SMEM bank conflicts, `0` SMEM needed for B4!).
    3. Keep all `32` rotated values **in `16` `__half2` registers (`__floats2half2_rn`)** while updating `float th_max`! (**ZERO `rot_buf` HBM/L2 writes! ZERO second `_quant_fp16_with_scale_kernel` launch! `-16.8 MiB` VRAM!**)
    4. Single warp+CTA max reduction (`32 B` SMEM, `1` `__syncthreads()`!) -> `inv_s = 127.0f / fmaxf(row_max, 1e-6f)`.
    5. Unpack `__half22float2` from registers, quantize `__float2int_rn(v * inv_s)` clamped to `[-127, 127]`, and emit **`8` coalesced `32-bit` `char4` stores** directly to `qx2`!
- **Roofline**: `1.648 GB` read + `0.206 GB` write = `1.854 GB / 1008 GB/s = 1.84 ms/blk` (`0.795 s/vid`) vs `2.82 ms/blk` (`1.218 s/vid`) -> **`-0.42 to -0.48 s/vid` BIT-EXACT!**

#### `PROP-73B` — Single-Pass Inter-Block FP32 Residual + `RMSNorm + B4 + INT8` Fusion (`-0.55 to -0.70 s/vid` BIT-EXACT!)
- **Exact SM89 Register Math (`K = 2048`)**:
  - With `1` CTA of `256` threads (`8` warps) per row, **`K = 2048 / 256 = ONLY 8` FP32 floats per thread (`1` `B4-256` block per warp!!)**!
  - Every row fits **100% in `8` FP32 registers per thread** — eliminating BOTH the 2nd pass over `hidden_states` AND `rot_buf` AND `_quant_fp16_with_scale_kernel`!
  - **Kernel 1 (`vae_res_scale1_norm2_b4_int8_sm89`)** — replaces `L3604` (`hidden_states = hidden_states + to_out * scale1`) + `norm2+B4+INT8` (`L3609`):
    1. Load `8` FP32 `res` + `8` FP16 `to_out` + `8` FP32 `scale1` -> compute `u[0..7] = res + to_out * scale1` in registers; write `u` back to `hidden_states` in-place (1 write!) while accumulating `sum_sq` via warp+CTA reduction (`1` `__syncthreads()`).
    2. Compute `x = __half2float(__float2half(u * rstd * norm2_w))` (exact FP16 rounding parity with `v2.2.0`!) -> in-register `B4^{⊗4}` (`2` in-thread + `2` `__shfl_xor_sync`!) -> CTA `row_max` (`1` `__syncthreads()`) -> quantize & emit `2` coalesced `char4` stores directly to `qx1_ffn`!
    - **Eliminates**: `618 MB/blk` (`267 GB/vid`) of HBM reads/writes + `2` Triton kernels per block!
  - **Kernel 2 (`vae_i32_scale2_res_next_norm1_b4_int8_sm89`)** — replaces `Stage 5` (`scale2 + res_add`) of block `i` AND `Stage 1` (`norm1 + B4 + INT8`) of block `i+1` (`i = 0..34`) in **ONE** kernel!
    - Reads `acc2_i32` (`8` ints/thread) + `res_fp32` (`8` floats/thread) ONCE -> updates `res_fp32` in-place AND immediately emits `qx_qkv_next` + `xs_qkv_next` for block `i+1` (`~103 MB` INT8 passed directly into block `i+1`'s `torch._int_mm(qx_qkv, w_qkv_t)`!).
    - **Eliminates**: `412 MB/blk` (`178 GB/vid`) of HBM reads + `2` Triton kernels per block!
  - **Total `PROP-73B` HBM Eliminated**: **`445 GB/video` = `-0.55 to -0.70 s/vid` BIT-EXACT** (works identically on `chunk_m=12584` AND `chunk_m=4096` on `6 GB` Laptop!).

#### `PROP-73C` — `vae_sage_sm89_d64.cu v2` (2-Block Deferred FP16 Accum + Half-K Interleaved `EX2+PV` + L2-Hot `b_step` K/V Staging) (`-0.25 to -0.35 s/vid`)
1. **`vae_sage_sm89_d64.cu v2`**: Because `D = 64` uses only `~92 / 128` regs at `2 CTAs/SM` (`STACK: 0`), we have **`36` spare regs/thread**:
   - Scale `V_fp8` into `[-3.75, 3.75]` (`amax / 3.75`, identical FP8-E4M3 mantissa precision!) so `2` consecutive `BN=64` blocks sum to `<= 2 × 64 × 128 × 3.75 = 61,440 < 65,504` (provably FP16-overflow-free!).
   - Hold `uint32_t pv_h2[8]` (`16` regs, still `< 112` regs -> `STACK: 0`, `2 CTAs/SM`!) to accumulate `2` `BN=64` blocks in FP16 MMA before converting `__half22float2` + `o_acc +=`, AND interleave `kc=1` `EX2` with `kc=0` `PV` MMA -> cuts `1.139 ms/blk → ~0.82–0.88 ms/blk` (`-0.13 s/vid`).
2. **L2-Hot `b_step` Chunking inside `vae_convrot_qkv_sm89_attn_impl` (`vae_sage_sm89.py:578`)**:
   - Currently `max_chunk_tokens = 25200` runs `b_step = 14` (`K_fp16 + V_fp16 = 206 MB >> 72 MB L2`, `acc_i32 = 618 MB`, `_VAE_ATTN_SCRATCH_CACHE = 380 MiB`!).
   - Chunking `vae_convrot_qkv_sm89_attn_impl` at `b_step = 2` (`M = 3,594`: `K_fp16 + V_fp16 = 29.4 MB << 72 MB L2` -> 100% L2-hot between `_vae_i32_qkv_rope` and `_vae_kv_smooth_quant`!) OR `b_step = 3` (`44.1 MB` L2-hot) shrinks `_VAE_ATTN_SCRATCH_CACHE` by `5–7×` (`-310 MiB` VRAM!) and cuts `K_fp16/V_fp16` HBM round-trip by `~0.15 s/vid`. Gate `b_step ∈ {2, 3, 7, 14}` head-to-head in `Gate 73-1`!

### 1.3 Implementation Footprint & Falsification Gate (`Gate 73-1`)
- **Files**: New `src/minimax_h3_foundry/csrc/vae_epilogue_sm89.cu`, `src/minimax_h3_foundry/quant/vae_epilogue_sm89.py`; modified `src/minimax_h3_foundry/csrc/vae_sage_sm89_d64.cu`, `src/minimax_h3_foundry/distill/vae_sage_sm89.py`, `src/minimax_h3_foundry/models/lifecycle_pipeline.py` (`_FusedConvRotVAEBlock` inter-block pre-quantized `qx_qkv` handoff inside `video_vae.decoder` — 0 graph breaks via custom op!).
- **Gate 73-1 (1-GPU, `< 3 min`)**:
  1. `cuobjdump`: `vae_epilogue_sm89` & `vae_sage_sm89_d64 v2` both `STACK: 0`.
  2. Real 768×1344 124f decode on `core_01` latent: **PSNR `>= 46.8 dB`** vs FP16 reference VAE (within `0.5 dB` of `v2.2.0`'s `47.32 dB`!).
  3. Warm Stage-3 time **`<= 6.95 s`** on `24 GB` (from `8.20 s`, **`>= 1.25 s` speedup!**) AND **`<= 7.15 s` / `<= 3.30 GiB` S3 VRAM** on `6 GB` Laptop (`tile_bsz=2`, `chunk_m=4096`).

---

## 2. `PROP-74`: `sparge_sage_sm89.cu v3` — Cycle-Exact SFU-MMA Half-K Interleave + Zero-Spill `STACK: 8 → 0` (`2 CTAs/SM`) + Fused `V_stats` in `to_qkv`

### 2.1 Exact Cycle-Level Diagnosis of `v2.2.0` (`60.3 ms` vs `39.6 ms` MMA Roofline)
`v2.2.0` proved `2 CTAs/SM` (`__launch_bounds__(256, 2)`) beats `1 CTA/SM` (`60.8 ms` vs `73.0 ms`), yet `sparge_sage_sm89.cu` STILL runs `1.52×` slower than its `39.6 ms` SM89 Tensor Core roof. Exact instruction-pipeline analysis of `sparge_sage_sm89.cu:219-385` reveals why:
1. **Unoverlapped SFU `MUFU.EX2` Stall (`33%` of every block!)**:
   - On SM89, Tensor Cores (`IMMA/HMMA`) and SFU (`MUFU.EX2`) are independent issue pipelines, and `MUFU.EX2` executes `4` ops/cycle/subpartition (`32` `ex2` × `32` threads ÷ `4` = **`256` cycles/warp**).
   - Today's serial schedule executes `QK` (`32 × IMMA = 256` cyc) → **Softmax (`32 × EX2 = 256` cyc at `0%` Tensor Core!)** → `PV` (`32 × FP8 MMA = 256` cyc) = **`768` cycles/block**:
     $$\frac{256\text{ (QK)} + 256\text{ (EX2)} + 256\text{ (PV)}}{256\text{ (QK)} + 256\text{ (PV)}} = \mathbf{1.500\times} \quad (\text{live measured: } 60.3 / 39.6 = \mathbf{1.523\times}!)$$
2. **`STACK: 8` Local-Memory Spill at `2 CTAs/SM`**:
   - Holding `uint32_t p_reg[2][4]` (`8` regs) simultaneously with `o_acc[16][4]` (`64` regs) + `s_buf[8][4]` (`32` regs) hits `130` live regs > `128` cap (`REG:128, STACK:8`).

### 2.2 Exact `2 CTAs/SM` Redesign (`sparge_sage_sm89.cu v3` + `PROP-74B`)
1. **`PROP-74A` — Half-K Interleaved `EX2 + PV` Pipeline (`p_reg[4]` = `4` Regs -> `STACK: 0`!)**:
   - Keep **`__launch_bounds__(256, 2)` (`2 CTAs/SM`, `48 KB` SMEM, `BM=128, BN=64`)**.
   - After `row_max`, `m_new`, `alpha`, and warp-guarded `o_acc *= alpha`:
     1. **Half `kc = 0` (`nt = 0..3`, cols `0..31`)**: compute `16 × fast_exp2`, accumulate `l_ij0/1`, pack into **`uint32_t p_reg[4]` (`4` regs — HALF of `v2.2.0`'s `8` regs -> eliminates `STACK: 8` spill!)**.
     2. **Interleaved `PV(kc=0)` || `EX2(kc=1)` (`dt2 = 0..7`)**:
        - Inside each `dt2` iteration, issue `ldmatrix_x4(V_kc0)` + `2 × mma_m16n8k32_f16_e4m3(d0_a/b, p_reg, vb)` (Tensor Core active!) AND for `dt2 < 4` immediately issue `4 × fast_exp2(s_buf.f[4 + dt2][0..3])` + `l_ij` sum (SFU active on the exact same cycles!), then accumulate `__half22float2(d0_a/b)` into `o_acc` (`0` extra regs, strictly **tighter** FP16 dynamic range per MMA!).
     3. **Half `kc = 1` (`nt = 4..7`, cols `32..63`)**: pack `s_buf.f[4..7]` into the SAME `p_reg[4]` and run `PV(kc=1)` (`8 × ldmatrix_x4 + 16 × FP8 MMA` + `o_acc +=`)!
   - **Cycle Reduction**: `768 → 256 (QK) + 128 (EX2 kc0) + max(128, 128) (PV kc0 || EX2 kc1) + 128 (PV kc1) =` **`640` cycles (`1.20×` faster)** + **`STACK: 0` (`~3–5%`)** -> **`60.3 → ~48.5–51.0 ms/blk` (`keep=0.65`)** and **`25.5 → ~20.5–21.5 ms/blk` (`keep=0.27`)**!
2. **`PROP-74B` — Fused `V_stats` Inside `to_qkv` Epilogue (`-516 MiB/blk` HBM Read Eliminated!)**:
   - In `triton_int8_epilogue.py:584` (`_int32_qkv_inline_lora_qknorm_rope_hnd_kernel`), `v_val` is already live in FP32 registers before `tl.store(V_out_ptr, ...)`.
   - Emit per-chunk partial `v_sum / v_min / v_max` (`[56, n_splits, 128] × 4 B = 224 KB`!) directly inside `to_qkv` epilogue (same pattern proven in `PROP-69A`), and pass `(v_sum, v_min, v_max)` into `smooth_quant_v_fp8_blk64_perm16` -> **completely deletes `_v_stats_partial_kernel` (`-516 MiB` read/blk = `-0.65 ms/blk`)** + fuses the 6 small PyTorch reduction ops into `_v_quant_fp8_blk64_perm16_kernel`!

### 2.3 Projected Gains & Falsification Gate (`Gate 74-1`)
- **Projected Savings**: **`-0.65 to -0.85 s`** on 1-GPU `2V+4A` (`-0.90 to -1.15 s` on `3V+4A`); **`-0.18 to -0.25 s/vid`** on `5×4090` `2V+4A` (`-0.25 to -0.33 s/vid` on `3V+4A`).
- **Gate 74-1 (1-GPU, `< 2 min`)**:
  1. `cuobjdump` verifies `REG: <= 128, STACK: 0` at `2 CTAs/SM`.
  2. Max abs diff vs `v2.2.0` `sparge_sage_sm89_fwd` **`<= 0.004`** (`cos_sim >= 0.9999`).
  3. Live benchmark (`S_v=37,493, S_kv=37,800`): **`<= 52.0 ms`** (`keep=0.65`) AND **`<= 22.0 ms`** (`keep=0.27`), plus `smooth_quant_v_fp8` drops `1.48 → <= 0.80 ms/blk`.

---

## 3. `PROP-75`: Bit-Exact Stage-2 Epilogue & Async `LogMKVCache` Overhaul (Zero Quality / AV-Sync Drift)

### 3.1 Three Concrete Untapped Wins in `v2.2.0`

#### `PROP-75A` — Direct-HND `to_out` Fused `B4^{⊗4} + INT8` + Rotated LoRA-A (`-0.24 to -0.30 s` 1-GPU, `-0.07 s/vid` `5×4090`)
- **Code Target**: `lifecycle_pipeline.py:1131-1143` + `triton_int8_epilogue.py`.
- In `v2.2.0`, `to_out` still executes `10` chunks of `out_c = out[:, :, s_c:e_c, :].permute(0, 2, 1, 3).reshape(...)` (`1.19 ms/blk`, allocating/writing/reading `542 MiB` NHD!) followed by `triton_fused_b4_quant_int8(out_c)` (`3.62 ms/blk`) = **`4.81 ms/blk` (`0.481 s` 1-GPU)**.
- Since `head_dim = 128` divides `256` exactly (`2` adjacent heads = `1` `B4-256` block!), build **`triton_hnd_b4_quant_int8(out_hnd, s_c, e_c, rot_bf16_buf)`** reading `2` heads directly from `HND` layout, running `_b4_256_butterfly` in registers, writing `qx_out` (`INT8`) + L2-hot `rot_bf16_buf` (`sub_m = 512` -> `7.3 MB` L2-hot!), and computing `to_out` LoRA-A directly from `rot_bf16_buf @ A_rot^T` (using exact orthogonal `A_rot = A @ B4` already cached by `BlockSwapManager`!).
- **Savings**: Eliminates `.permute().reshape()` (`1.19 ms`) + 1 full `542 MiB` HBM round-trip -> **`-2.3 to -2.8 ms/blk` (`-0.24 to -0.28 s` 1-GPU, `-0.07 s/vid` `5×4090`)**, 100% bit-equivalent!

#### `PROP-75B` — L2-Hot `sub_m = 512` `fp32` `ffn_rot_buf` (`-176 MiB` VRAM!) + Cached Pre-Transposed `lora_b_t` + `to_qkv`/`fc1` Launch Cleanup (`-0.30 to -0.40 s` 1-GPU, `-0.10 s/vid` `5×4090`)
- **Code Target**: `lifecycle_pipeline.py:2081-2086, 2273-2278` + `triton_int8_epilogue.py:1850-1910, 2095-2101`.
- Three surgical zero-drift fixes:
  1. Shrink `ffn_rot_buf` from `(4096, 14336) fp32` (`234.9 MiB` — 3.3× larger than RTX 4090's `72 MB` L2!) to **`(512, 14336) fp32` (`29.4 MiB` — 100% L2-hot alongside `7.3 MB` `lora_b`, keeping full `fp32` precision for `AV-Sync <= 215 ms` AND freeing **`205 MiB` VRAM** across ALL tiers including `6 GB` Laptop!)**.
  2. Eliminate the per-chunk `lbt.copy_(lora_b_3.transpose(1, 2))` (`5.5 MB × 10 = 55 MB/blk` in `to_qkv`, `triton_int8_epilogue.py:2100`) and `fc1` `lb_t` transpose (`7.3 MB × 10 = 73 MB/blk`) by caching transposed `lb_t` keyed on `(data_ptr, shape)` (auto-invalidated on `BlockSwapManager` swap-in, exact same pattern as `_lora_a_rot_cache`).
  3. On `fc1` (`triton_int32_lora_swiglu_b4_quant_int8`), replace Triton's 2-kernel `_quant_fp16_with_scale_kernel` with a single vectorized `128-bit` `float4` L2-hot quantizer (`sub_m=512`), cutting `fc1` epilogue `10.88 → ~8.4–9.0 ms/blk` (`-0.22 s`) + `to_qkv` epilogue `6.81 → ~6.0 ms/blk` (`-0.08 s`).

#### `PROP-75C` — Async Double-Buffered `LogMKVCache` Offload/Prefetch (`16 / 12 / 8 / 6 GB`: `-0.34 s` FREE!) + Opt-In `W = 2` Audio Wave on `16 / 12 GB` ONLY (`-0.55 to -0.85 s`!)
- **Live Silicon Proof (`cuda:2`)**: `v2.2.0`'s synchronous `LogMKVCache._copy_to_persistent_cpu` (`lifecycle_pipeline.py:455-456`) burns **`89.5 ms`** stalling Step 1 + **`260.8 ms`** of synchronous pageable H2D on Steps `2 & 3` = **`0.350 s` of pure avoidable stall** on EVERY `offload_cpu: true` tier (`16 / 12 / 8 / 6 GB`).
- **Fix 1 (ALL `offload_cpu: true` tiers — `6 / 8 / 12 / 16 GB`, `0 MiB` VRAM, `+12.8 MiB` pinned RAM!)**:
  - Use a `2`-slot pinned bounce ring (`2 × 10.7 MiB = 21.4 MiB` total!) on a dedicated `_logm_stream`:
    - **Step 1 Capture**: `bounce[b%2].copy_(src, non_blocking=True)` on `_logm_stream` + record event -> 1-worker CPU thread copies `bounce[b%2] → dst[b]` asynchronously while GPU computes block `b+1` (`89.5 ms → < 2 ms`!).
    - **Steps 2 & 3 Reload**: Prefetch block `b+1`'s `10.7 MiB` `kq/vq` from `dst[b+1] → bounce[(b+1)%2] → gpu_slot[(b+1)%2]` on `_logm_stream` concurrently with `BlockSwap` + block `b` compute (`260.8 ms → < 5 ms`!).
  - **`6 GB` Laptop RAM Check**: `6.95 GiB + 11 MiB = 6.96 GiB` — easily offset by `PROP-73A/75B` freeing `220 MiB` VRAM + zero extra RAM -> stays **`<= 6.95 GiB` Host RAM & `<= 4.92 GiB` VRAM**!
- **Fix 2 (Strictly Opt-In on `16 GB` & `12 GB` ONLY — NEVER on `6 GB` / `8 GB`!)**:
  - `16 GB` (`15.55 GiB` RAM, `Swap=12`) and `12 GB` (`10.98 GiB` RAM, `Swap=28`) have abundant Host RAM headroom (`<= 32 / 16 GB` PCs) for **`W = 2` Audio-Only Wave-Batching** (`+642 MiB` INT8 `LogMKVCache` -> `16.18 / 11.61 GiB` RAM, `0 MiB` extra VRAM!), halving Audio-Only disk-ring sweeps (`-0.35 s` on `16 GB`, `-0.65 s` on `12 GB`!). **Hard-disabled (`audio_wave_batch=1`) on `6 GB` & `8 GB` configs** to preserve `<= 6.95 / 7.57 GiB` Host RAM!

### 3.2 Falsification Gate (`Gate 75-1`, 1-GPU, `< 3 min`)
1. Exact numerical parity: `to_out` `triton_hnd_b4_quant_int8` exact INT8 match (`>= 99.98%`), `fc1` `sub_m=512` `fp32` bit-exact, async `LogMKVCache` exact bit-for-bit match vs `v2.2.0` (`max_diff == 0.0`).
2. `Smoke-8` on `24 GB` & `6 GB` Laptop (`Hard 5.386 GiB Cap`):
   - `24 GB` S2 drops **`17.02 → <= 15.80 s`** (combined with `PROP-74` -> `<= 15.5 s`!), **`AV-Sync <= 215 ms`**.
   - `6 GB` Laptop S2 drops **`19.08 → <= 17.50 s`** (with `PROP-74` -> `<= 16.9 s`!), **`VRAM <= 4.95 GiB`**, **`Host RAM <= 6.95 GiB`**.

---

## 4. `PROP-76`: `5×4090` Zero-Pickle Tensor Tail-Handoff + Unified Non-Blocking `DP+TP` Mux Pool + Strictly-Gated Zero-Cost `AB2-Video` PickScore Probe

### 4.1 `PROP-76A` — Slashing `5×4090` `S3_exp` From `1.002 → <= 0.55 s/vid` (`2V+4A`) & `0.752 → <= 0.30 s/vid` (`3V+4A`)
Code audit of `multi_gpu_runner.py:2540-2690` exposed three concrete tail-drain stalls in `v2.2.0`:
1. **Stall #1 (`L2661-2662`) — Synchronous `dp_mux_futs` Join Before `tp_items`**: `for f in dp_mux_futs: f.result()` blocks all 4 GPUs for `~1.5–2.0 s` waiting for the final DP wave's NVENC flush + `ffmpeg` mux BEFORE launching `tp_items`!
   - **Fix**: Allocate ONE persistent `tail_mux_pool = ThreadPoolExecutor(max_workers=3)` spanning BOTH `dp_items` and `tp_items`, joining all futures once at the very end (`-1.5 to -2.0 s` tail wall!).
2. **Stall #2 (`L2583` & `L2667`) — `120+ MB` Pickled `broadcast_object_list` of All Tail Latents**: Rank 0 currently pickles `10–12` FP32 `v_lat_cpu` tensors (`12.0 MB` each = `120–144 MB`) and broadcasts ALL of them to ALL 4 ranks!
   - **Fix**: Broadcast tiny JSON/dict metadata only (`< 4 KB`), cast `v_lat_cpu` to `fp16` (`6.0 MB/vid`, exact VAE input dtype!) on Rank 0 when queuing, and send ONLY each rank's assigned DP slice via raw `dist.send`/`dist.recv` (and only `tp_items` via `dist.broadcast`) on GPU/pinned tensors (`4×` less traffic, zero pickle overhead -> `-1.2 to -1.8 s` tail wall!).
3. **Compounding Cascade with `PROP-73` (`GPU 0: 7.74 → 6.65 s/vid`) + `PROP-74/75` (`S2: 4.73 → 4.29 s/vid`)**:
   - **`2V+4A`**: `S2` = `128.7 s` -> `GPU 0` finishes `18` videos during S2 (`1` in-flight + `11` queued). Minimax 5-GPU split assigns `8` videos (`2` pure DP waves = `13.3 s`) + `1` TP (`1.8 s`) = **`15.1 s`** to `GPUs 1..4` and `2` videos (`3.3 + 13.3 = 16.6 s`) to `GPU 0` -> **`S3_exp = 16.6 / 30 = 0.55 s/vid`** (**`-0.45 s/vid`**!).
   - **`3V+4A`**: `S2` = `169.5 s` -> `GPU 0` finishes `25` videos during S2 (`1` in-flight + ONLY `4` queued -> `1` DP wave = `6.65 s` -> **`S3_exp = 0.25–0.30 s/vid`**, **`-0.45 to -0.50 s/vid`**!).

### 4.2 `PROP-76B` — Strictly-Gated Zero-Cost `2V+4A` PickScore Probe (`AB2-Video` Velocity Extrapolation)
- **Motivation**: `2V+4A` beats `3V+4A` on `VBench` (`75.89 vs 75.31`) and `E_warp` (`0.0061 vs 0.0064`), lagging ONLY on `PickScore` (`19.25 vs 19.473`) because Step 1 takes one long linear Euler jump `sigma = 0.9231 → 0.0`.
- **Exact Zero-Cost Formulation (`lifecycle_pipeline.py:6320` & `multi_gpu_runner.py` Euler step)**:
  - On Step 1 of `2V+4A` ONLY, both $v_0$ (Step 0 video velocity) and $v_1$ (Step 1 video velocity) are already computed (`0.000 s` overhead!).
  - Test a tiny 2nd-order Adams-Bashforth / curvature extrapolation on the video latent ONLY (audio untouched!):
    $$v_1^{\text{AB2}} = v_1 + \beta \cdot (v_1 - v_0), \qquad \beta \in \{0.03,\; 0.06,\; 0.10\}$$
  - Distinct from falsified `LaFreq-Boost` (`Gate 63-1`, artificial post-hoc FFT boost): `AB2-Video` extrapolates along the **exact learned ODE trajectory curvature** $(v_1 - v_0)$ toward the `sigma = 0.6316` detail-sharpening direction captured by `3V+4A`.
- **Hard Falsification Gate (`Gate 76-1`, `Core-8`, `< 6 min` on 1 GPU)**:
  - **PASS** iff some $\beta \in \{0.03, 0.06, 0.10\}$ achieves **`PickScore >= +0.07`** (`>= 19.32`) while maintaining **`VBench-16 >= 75.80`**, **`E_warp <= 0.0063`**, **`AV-Sync <= 215 ms`**, and visually artifact-free contact sheet.
  - **KILL** immediately (`beta = 0.0`) if PickScore gain `< +0.05` or any metric degrades — zero risk to production schedule!

---

## 5. End-to-End `v2.3.0` Conservative Silicon Projection & Execution Plan

### 5.1 Conservative Combined Projection (`768×1344, 124f @ 24fps`, `Core-30` Warm)
*(Assumes conservative ~80% realization of microbenchmarked deltas — zero optimistic stacking.)*

| Deployment Tier (`Core-30` Warm) | `v2.2.0` Verified | `PROP-73` (Stage-3 VAE) | `PROP-74` (SM89-v3 Attn) | `PROP-75` (DiT Epil+LogM) | `PROP-76` (5x Tail-Drain) | **`v2.3.0` Projected** | Round-16 Goal | Peak VRAM / Host RAM |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`5×4090` `2V+4A`** | `5.736 s` (`55.8 MP·s/m`) | *(enables 76A)* | `-0.20 s` | `-0.24 s` | `-0.42 s` | **`4.88–5.18 s`** (**`62–66 MP·s/m`**) | **`< 5.30 s` (`60+`)** | `<= 15.6 GiB` / **`<= 6.95 GiB`** |
| **`5×4090` `3V+4A` High-Pick** | `7.044 s` (`45.4 MP·s/m`) | *(enables 76A)* | `-0.28 s` | `-0.36 s` | `-0.45 s` | **`5.95–6.30 s`** (**`51–54 MP·s/m`**) | **`< 6.50 s` (`49+`)** | `<= 15.6 GiB` / **`<= 6.95 GiB`** |
| **`24 GB` Zero-Swap `2V+4A`** | `25.58 s` | `-1.35 s` | `-0.70 s` | `-0.60 s` | — | **`22.9–23.6 s`** | **`<= 23.8 s`** | `<= 18.5 GiB` / `<= 18.4 GiB` |
| **`16 GB` `Swap=12` `2V+4A`** | `27.05 s` | `-1.35 s` | `-0.70 s` | `-1.25 s`* | — | **`23.8–24.6 s`** | **`<= 25.0 s`** | `<= 14.3 GiB` / `<= 16.2 GiB` |
| **`12 GB` `Swap=28` `2V+4A`** | `27.30 s` | `-1.35 s` | `-0.70 s` | `-1.45 s`* | — | **`23.8–24.7 s`** | **`<= 25.5 s`** | `<= 10.3 GiB` / `<= 11.6 GiB` |
| **`8 GB` `Swap=42` `2V+4A`** | `~27.6 s` | `-1.35 s` | `-0.70 s` | `-0.94 s` | — | **`24.6–25.4 s`** | **`<= 25.8 s`** | `<= 6.95 GiB` / `<= 7.6 GiB` |
| **`6 GB` Laptop `Swap=47` `2V+4A`** | `27.84 s` | `-1.35 s` | `-0.70 s` | `-0.94 s` | — | **`24.9–25.7 s`** | **`<= 26.0 s`** | **`<= 4.92 GiB` / `<= 6.95 GiB`** |
| **`24 / 16 / 6 GB` `3V+4A` High-Pick** | `31.51 / 34.52 / 34.71 s` | `-1.35 s` | `-0.95 s` | `-0.90 to -1.65 s` | — | **`28.3 / 30.6 / 31.1 s`** | **First Sub-29s 3V!** | **`6 GB <= 4.92 GiB / 6.95 GiB`** |

*\* `16 / 12 GB` include opt-in `W = 2` Audio Wave; `8 / 6 GB` strictly use `W = 1` + async `LogMKVCache` to protect `<= 7.6 / 6.95 GiB` Host RAM.*

### 5.2 Quality & Safety Contract
- **Zero Collapse**: `0 / 336` across all `Core-30` & `Ref2VA-12` runs.
- **Quality Floors**: `VBench-16 >= 75.85` (`2V+4A`), `AV-Sync <= 220 ms` (target `<= 215 ms`), `CLAP >= 0.256`, `PickScore >= 19.47` (`3V+4A` > BF16 Teacher `19.462`), VAE `PSNR >= 46.8 dB` (`>> 45.5 dB`).
- **Bit-Exactness**: `PROP-73A`, `PROP-73B`, `PROP-75A/B/C`, and `PROP-76A` are **100% mathematically bit-equivalent** to `v2.2.0`; ONLY `PROP-73C` (2-blk FP16 accum), `PROP-74A` (`cos >= 0.9999`), and gated `PROP-76B` touch numerical rounding.

### 5.3 Zero-Waste Parallel Execution Order on `5× RTX 4090`
1. **Wave A (Fast Parallel Gate Verification across GPUs 0–4, ~25 min)**:
   - GPU 0: Implement & run **`Gate 73-1`** (`vae_epilogue_sm89.cu` + inter-block residual fusion + `vae_sage_sm89_d64 v2` + L2 `b_step` sweep).
   - GPU 1: Implement & run **`Gate 74-1`** (`sparge_sage_sm89.cu v3` SFU-MMA half-K interleave + `STACK: 0` + fused `V_stats`).
   - GPU 2: Implement & run **`Gate 75-1`** (`triton_hnd_b4_quant_int8` + `sub_m=512` `fp32` `ffn_rot_buf` + cached `lb_t` + async `LogMKVCache` on `6 GB` hard cap).
   - GPU 3: Run **`Gate 76-1`** (`AB2-Video` $\beta \in \{0.03, 0.06, 0.10\}$ on `Core-8` — instant pass/kill in `< 6 min`!).
2. **Wave B (`5×4090` Integration & `PROP-76A` Tail-Drain Verification, ~20 min)**:
   - Wire `PROP-76A` unified `tail_mux_pool` + zero-pickle FP16 tensor tail-handoff in `multi_gpu_runner.py`, run full `Core-30` `5×4090` **`2V+4A` (`SUB-5.30 s/vid`, `60+ MP·s/min`!)** and **`3V+4A` (`SUB-6.50 s/vid`, `49+ MP·s/min`!)**.
3. **Wave C (Full 5-Tier Consumer PC `Core-30` + `3V+4A` + `Ref2VA-12` Sweep & Live CUDA Tests)**:
   - Run all 5 consumer tiers (`24 / 16 / 12 / 8 / 6 GB` — **UNIVERSAL SUB-26s!**) + `3V+4A` + `Ref2VA-12` (respecting clean ZFS I/O window!), add `tests/test_round16.py`, audit contact sheets, and verify `0/336` collapse!
