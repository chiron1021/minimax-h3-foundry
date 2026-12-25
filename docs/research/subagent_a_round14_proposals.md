# Round-14 (`v2.1.0`) Innovation Proposals (`PROP-65` – `PROP-68`) — Breaking `>= 50.0 MP·s/min` (`<= 6.40 s/vid` / `5.6 s` CUDA) on `5×4090`, `Sub-28s` `24 GB` / `Sub-29s` `16 GB`, Stage-3 `Sub-8.0s`, & Restoring `<= 235 ms` `AV-Sync`

> **Author**: Subagent A (Lead Innovation Architect) | **Date**: `2026-12-25`  
> **Baseline**: `v2.0.0` (`Round 13`, commit `0556c93`, `181/181` live CUDA tests, `0 / 336` ZERO collapse at `768×1344 124f @ 24fps`)  
> **Live Idle-GPU Forensics (`cuda:0`)**: Exact kernel-by-kernel profiling of `v2.0.0` `to_qkv`, `FFN`, `to_out`, `SpargeSage-H3` (`BM/BN/warps/stages/sorted`), dense `sageattn`, real Block-0 (`ring.bin`) numerical parity, and `5×4090` tail-drain telemetry.

---

## 0. Verified `v2.0.0` Baselines & Live Pre-Audit Pre-Falsifications

### Verified `v2.0.0` Ground-Truth Baselines (`N = 30 Core-30`, `768×1344 124f @ 24fps`)
| Tier / Profile | VRAM (`S2/S3`) | Host RAM | Warm E2E (`S1 / S2 / S3`) | Throughput | VBench-16 | PickScore | CLAP / SNR | AV-Sync | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5×4090` `2V+4A`** | `15.78G` | `6.95G` | **`6.6725 s`** (`0.002 / 5.720 / 0.951`) | **`47.95 MP·s/m`** | `75.72` | `19.221` | `0.2507 / 21.47` | **`247.3 ms`** | **`0/30`** |
| **`5×4090` `3V+4A` High-Pick** | `15.78G` | `6.95G` | **`8.1944 s`** (`0.001 / 7.515 / 0.678`) | `39.05 MP·s/m` | `75.44` | `19.454` | `0.2531 / 20.53` | `273.3 ms` | **`0/30`** |
| **`24 GB` Zero-Swap `2V+4A`** | `18.95G` (`19.0/5.25`) | `18.43G` | **`29.88 s`** (`0.35 / 20.60 / 9.20`) | `10.57 MP·s/m` | `75.72` | `19.260` | **`0.2619`**`/ 21.81` | `295.0 ms`* | **`0/30`** |
| **`16 / 12 / 8 / 6 GB` `2V+4A`** | `14.5 / 10.6 / 7.1 / 5.1G` | `15.5 / 11.0 / 7.6 / 6.95G` | **`31.02 / 30.97 / 32.55 / 33.08 s`** | `9.6–10.2 MP·s/m` | `75.69–75.72` | `19.254–19.260` | `0.2614 / 22.21` | `294.7 ms`* | **`0/30`** |
| **`24 / 16 / 6 GB` `3V+4A`** | `19.0 / 14.5 / 5.12G` | `18.4 / 15.5 / 6.95G` | **`36.63 / 37.73 / 38.04 s`** | `8.3–8.6 MP·s/m` | `75.33–75.34` | **`19.496`** | `0.2607 / 20.60` | `284–291 ms` | **`0/30`** |

*\*Regressed `+60 ms` from `v1.9.0`'s `233.3–235.0 ms`; diagnosed and targeted in `PROP-67A`.*

### Live Idle-GPU Pre-Falsifications (Conducted on `cuda:0` — DO NOT Implement!)
1. ❌ **Pure-Triton `SpargeSage-H3` `BLOCK_M=64` / `BLOCK_N=128` / Sorted `KV_IDX` / `num_stages=4`** (`cuda:0`, `H=56, S=37608, keep=0.65`):
   - Baseline `128×64 (4w/2s)` = `94.80 ms/blk`; `8w/3s` = **`93.91 ms/blk` (`-0.89 ms`)**; `4w/3s` = `117.79 ms` (`+23 ms`); `64×64 (4w/2s)` = `125.42 ms` (`+31 ms`); `64×128` = `139.14 ms`; `128×128 (8w/2s)` = `97.03 ms` (`+2.2 ms`); **sorting `KV_IDX`** = `+0.43 to +1.30 ms` SLOWER!
   - **Takeaway**: Pure Triton `_sparge_sage_fwd` is ALREADY within `1%` of Triton's PTX ceiling (`93.91 ms` vs `94.80 ms`); breaking past `~90 ms` requires **SM89 CUDA `mma.sync` (`PROP-65A`)**!
2. ❌ **ViT3D VAE `QKV / O` `ConvRot-INT8` or `FP8`** (already pre-falsified in R12 `task-389`: `ConvRot-INT8 Attn` is `0.75×` SLOWER `4.469 vs 3.331 ms/blk`; Rowwise FP8 is `1.09×` at `3.2×` worse error!). Keep ALL ViT3D VAE attention linears in `FP16` and optimize `QKV+QKNorm+3D-RoPE` graph fusion (`PROP-68A`) instead!
3. ❌ **All Rounds 1–13 Permanent Falsifications**: `LaFreq-Boost` (`Gate 63-1`), `sparge_interior_keep_mult < 0.77` (`Gate 58-1`), Step-0 interior sparsity (`Gate 42-2`), Triton `sparge_use_fp8_pv` (R3, register spill + 3-pass V), `Direct-INT8 fc1/to_qkv/to_out LoRA` (R11 `PROP-53C`), `W4P2 to_qkv` (R11 `54A`), VAE `tile_bsz=28` / `chunk_m=8192` / `reduce-overhead` / `SageAttn` / `320×320` / `FP16 residual` / `max-autotune`, non-`(12,13,13,12)` PP4 splits, NCCL `comm_stream`.

---

## 1. `PROP-65`: Native SM89 CUDA `mma.sync` `SpargeSage-H3` (`QK-INT8 + Overflow-Proof PV-FP8-FP16acc`, `660.6 TFLOPS`!) — Pushing `5×4090` to **`5.45 – 5.75 s/vid` (`56+ MP·s/min`)** & Single-GPU to **`Sub-26s`**

- **Target Tiers**: ALL 6 tiers (`5×4090` `2V+4A` & `3V+4A`, `24 / 16 / 12 / 8 / 6 GB` single-GPU, and `Ref2VA`).
- **Live Silicon Proof (`cuda:0`, `H = 56, S = 37,608, D = 128`)**:
  - `SpargeSage-H3` accounts for **`36%` of all Stage-2 compute**: `97.58 ms/blk` (`keep=0.65`) and `43.03 ms/blk` (`keep=0.27`) = **`7.25 s` on 1 GPU (`2V`)** / **`1.88 s/vid` on `5×4090` (`2V`)** / **`2.45 s/vid` (`3V`)**.
  - Sub-step breakdown measured on `cuda:0`: `kpool = 0.62 ms`, `build_idx = 0.96 ms`, `quant_qk = 1.75 ms`, **`_sparge_sage_fwd` Triton kernel = `94.80 ms` (`97.1%` of total!)**.
  - Installed `sageattention` in `/home/chikaitian/envs/minimax-h3` is pure-Triton `1.0.6` (`141.30 ms/blk` dense = `~210 TFLOPS`, zero CUDA `.so` extensions!), whereas `/usr/local/cuda/bin/nvcc` (`CUDA 12.1`) IS installed and SM89 RTX 4090 delivers **`660.6 TOPS` INT8 IMMA** + **`660.6 TFLOPS` FP8-E4M3 `f16`-acc** (`theoretical floor = 19.8 + 19.8 = 39.6 ms/blk` at `keep=0.65` vs Triton's `94.80 ms/blk`!).

### Exact SM89 Hardware Design (`PROP-65A` + Pure-Triton Fallback `PROP-65B`)
1. **`PROP-65A`: Custom SM89 CUDA Block-Sparse Attention Extension (`src/minimax_h3_foundry/csrc/sparge_sage_sm89.cu`, JIT-compiled once under `/home/chikaitian/.cache/torch_extensions/`)**:
   - **CTA & Warp Layout**: `CTA_Q = 128`, `CTA_K = 64`, `HEAD_DIM = 128`, `8` warps (`16` Q-rows/warp, `0` register spills, `<= 64 KB` shared memory for `2`-stage `cp.async.cg.shared.global` prefetching `K_int8[KV_IDX[idx+1]]` and `V_fp8[KV_IDX[idx+1]]`!).
   - **QK Stage (`660.6 TOPS`)**: `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` over `K_int8` (`[B, H, kv_len_pad, 128]`), rescaled by pre-multiplied scalar `qk_scale = q_scale * k_scale`.
   - **Overflow-Proof SM89 FP8 PV Stage (`660.6 TFLOPS`, `2.0×` FP16-acc!)**:
     - Why R3's Triton FP8 PV failed (`65.45 ms`): Triton emitted local-memory register spills for `tl.dot(fp8, tl.trans(v))` AND ran a 3-pass `V` quantizer (`1.6 GB` HBM).
     - In CUDA C++, **2-pass fused `V` quantization** (`v_mean` + `v_scale = amax / 32.0`) writes `V_fp8` directly in **per-block transposed `ldmatrix.x4` layout** `[B, H, n_k_blk, 128, 64]` (stride `1` along `BLOCK_N=64`!), while `p_fp8 = __nv_cvt_float_to_fp8(p * 16.0f, __NV_E4M3)` uses PTX `cvt.rn.satfinite.e4m3x2.f32`.
     - Exact overflow bound: `64 × 16 × 32 = 32,768 < 65,504` (`FP16` max) → mathematically guaranteed zero overflow in **`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`**! Accumulate each `64`-token `f16` MMA output into `acc_fp32` registers (`acc_fp32 = acc_fp32 * alpha + acc_fp16`), apply smooth-V epilogue `(acc_fp32 / l_i) * (v_scale / 16.0) + v_mean`.
   - **Zero-Mask Hot Loop**: Pad `K_int8` & `V_fp8` by `(-kv_len) % 64` (`<= 63` rows, `0.9 MiB`) and branch tail masking ONLY when `blk_n == num_k_blk - 1` (`0.2%` of iterations).
   - **100% Audio/Text Exempt**: `Zone-B1` (`[Text | Audio]` queries) runs in exact BF16/FP16 (`PROP-66A`) strictly BEFORE `smooth_k` and `V_fp8` (`0.000` audio drift!).
2. **`PROP-65B`: Pure-Triton Zero-Build Cleanups (`sparge_sage_triton.py:123-150, 886-887`)**:
   - Switch `num_warps=8, num_stages=3` (live-measured `-0.89 ms/blk` at `0.65`, `-0.68 ms/blk` at `0.27`), pre-multiply `qk_scale = q_scale * k_scale`, pad `K_int8/V_f16` to `% 64 == 0` to drop `valid_n` + `tl.where(p)` from `99.8%` of inner iterations (`~ -0.18 s` on 1 GPU, `-0.05 s/vid` on `5×4090`).

### Quantitative Impact (`PROP-65A`)
- `keep = 0.65`: `94.80 ms →` **`52 – 58 ms/blk`** (`1.63–1.82×` speedup, `~460 TFLOPS` SM89 — matching published SageAttention2 SM89!).
- `keep = 0.27`: `40.58 ms →` **`22 – 26 ms/blk`**.
- **End-to-End Delta (`PROP-65A` alone)**: Single-GPU `2V+4A`: **`-2.5 to -3.0 s`** | Single-GPU `3V+4A`: **`-3.2 to -3.8 s`** | `5×4090` `2V+4A`: **`-0.65 to -0.80 s/vid`** | `5×4090` `3V+4A`: **`-0.85 to -1.05 s/vid`**.
- **Falsification Gate (`Gate 65-1`, 10 min on `cuda:0`)**:
  - Microbench vs Triton `_sparge_sage_fwd` (`H=56, S=37608, D=128`): **PASS** iff `rel_err <= 0.025`, zero NaN/Inf, `keep=0.65 <= 65 ms/blk` (`>= 1.45×`), `keep=0.27 <= 29 ms/blk`.
  - `Core-8` (`24 GB`): **PASS** iff `ΔVBench >= -0.15`, `ΔPickScore >= -0.05`, `ΔCLAP >= -0.005`, `ΔAV-Sync <= +10 ms`, `0/8` collapse, warm E2E `<= 27.8 s`.

---

## 2. `PROP-66`: Eliminating `v2.0.0`'s Remaining `11.5 ms/blk` Non-Attention Stage-2 Overhead (`-1.15 s` `2V` / `-1.72 s` `3V` / `-0.30 s/vid` `5×4090`, Pure Triton, ZERO Quality Drift!)

- **Target Tiers**: ALL 6 tiers (`24 / 16 / 12 / 8 / 6 GB` + `5×4090` `PP4`, BOTH `2V+4A` and `3V+4A`, and `Ref2VA`).
- **Live `v2.0.0` Micro-Profile (`cuda:0`, `H = 56, S = 37,608, CM = 4096`)**:
  - `to_qkv` (`32.55 ms/blk`): `b4=1.95 + mm=15.26` + **`lora_scr=3.22 + fused_kern=7.69 + online_lse=4.43`** (`= 15.34 ms/blk`!)
  - `FFN` (`49.11 ms/blk`): `b4=1.99 + mm1=20.24 + la1=0.43` + **`sw_inline=11.72`** `+ mm2=10.59` + **`ep2=1.31 + lora2=1.79 + res=1.03`** (`= 4.13 ms/blk`!)
  - `to_out` (`11.75 ms/blk`): `b4=2.26 + mm=5.53` + **`ep=1.33 + lora=1.59 + res=1.03`** (`= 3.95 ms/blk`!)

### Exact 3-Part Pure-Triton Fusion Mechanism (Zero C++ Build, `0.000` Quality Regression!)
1. **`PROP-66A` (`to_qkv`: Single-Pass Mixed-Dtype `Zone-B1` Triton Kernel + Head-Tiled Inline `Block-Diag-3 LoRA`, `-6.0 to -7.2 ms/blk` = `-0.65 s / 2V`, `-0.98 s / 3V`, `-0.17 s/vid` `5×4090`!)**:
   - **Root Cause**: `fused_int8_to_qkv_qknorm_rope_hnd` (`lifecycle_pipeline.py:879-945`) currently:
     (a) writes `v_bf16_cur` (`538 MB/blk` extra HBM write inside `_int32_qkv_lora_qknorm_rope_hnd_kernel`, line `389`),
     (b) calls `_scaled_dot_product_flash_attention` **`10` separate times** + `10` FP32 `exp/log` LSE merges (**`4.43 ms/blk`** for ONLY `307` Text+Audio rows!), and
     (c) writes `lora_scr` (`[4096, 21504]`, `1.61 GB/blk` = **`3.22 ms/blk`**) before reading it back!
   - **Exact Fix**:
     - Disable `WRITE_V_BF16` (`-538 MB/blk` -> cuts `fused_kern` `7.69 → ~5.7 ms/blk`, `-2.0 ms/blk`!) and run **ONE single mixed-dtype Triton FlashAttn kernel `triton_zone_b1_bf16qk_fp16v_attn(q_ta, k_hnd, v_hnd)`** on the final `(q_ta [1, 56, 307, 128] bf16, k_hnd bf16, v_hnd fp16)` — casting `v.to(tl.float32)` in registers (`0` extra HBM bytes, **`~0.85 ms/blk` vs `4.43 ms/blk` = `-3.58 ms/blk`!**) AND eliminating the `10`-chunk LSE numerical drift caught in `PROP-67A`!
     - Inline `Block-Diag-3 LoRA` directly inside `_int32_qkv_lora_qknorm_rope_hnd_kernel`: pass tiny `h_all = x_2d @ la_c.T` (`[CM, 384]`, `3 MiB`, `0.35 ms/blk`) and `lb_c` (`[3, 7168, 128]`); each CTA `(BLOCK_S=16, pid_h)` loads ONLY its single head's `128×128` slice (`32 KB` SRAM-resident!) and computes `tl.dot(h_q/k/v[16, 128], lb_head[128, 128])` in Tensor Cores — freeing the `176 MiB` `lora_scratch` buffer and saving another **`-1.5 to -2.0 ms/blk`**!
2. **`PROP-66B` (`FFN` Coalesced `LB_T` `PROP-61A` Fix + Fused `Int32 + LoRA + Gate + Residual` In-Place on `fc2` & `to_out`, `-4.2 to -5.2 ms/blk` = `-0.47 s / 2V`, `-0.71 s / 3V`, `-0.12 s/vid` `5×4090`!)**:
   - **Coalesced `LB_T` in `_int32_lora_inline_swiglu_b4_fp16_amax_kernel` (`triton_int8_epilogue.py:250-253`)**: Currently `LB_ptr` is `[28672, 128]` row-major (`stride_lbn = 128`), causing uncoalesced transposed loads re-read `256` times per chunk (`17.3 GB/blk`!) at `M_blk=16, num_stages=1` (`11.72 ms/blk`!). Caching `lb_t = lb_c.t().contiguous()` (`[128, 28672]`, coalesced stride `1` along `cols_h`!) and tiling `M_blk = 32, R_sub = 32, num_warps = 8` (`<= 92 KB` SRAM, `2×` fewer `LB` reads!) cuts `sw_inline` **`11.72 → ~9.2 ms/blk` (`-2.5 ms/blk`)**!
   - **Fused `triton_int32_lora_gate_res_add_inplace` on `fc2` (`4.13 ms`) & `to_out` (`3.95 ms`)**: Precompute `lora_out = torch.mm(h, lb.t())` into ONE persistent `44 MiB` buffer (avoiding `addmm_` read-modify-write of `fc2_out`/`out_buf`!), then run a single pass `residual[s:e] += gate[idx] * (acc_i32 * xs * ws + bias + lora_out)` in-place (preserving exact audio span `[a0:a1)` via `Split-INT8 + AS-SVD` overwrite BEFORE residual add!). Eliminates `2 × 404 MB/blk` writes + `2 × 808 MB/blk` reads = **`-2.2 to -2.8 ms/blk` (`-0.25 s / 2V`, bit-exact `PSNR > 65 dB`!)**.
3. **`PROP-66C` (Mandatory Latent Bug Fix Caught in Audit)**:
   - Fix `_RowChunkedFFNWrapper.forward()` (`lifecycle_pipeline.py:2023-2131`) where lines `2043, 2125, 2131` reference undefined `ref_t`, `residual`, `gate_mlp`, `adaln_indices` (copy-pasted from `forward_residual_add()`); allocate `out = hidden_states.new_empty(...)` and write `out[0, s:e] = y_2d` cleanly.

- **Falsification Gate (`Gate 66-1`, 8 min on `cuda:0`)**:
  - Unit tests verifying `max_abs_err <= 1e-2` vs reference for `triton_zone_b1_bf16qk_fp16v_attn`, inline `to_qkv` LoRA, coalesced `LB_T` `PROP-61A`, and `triton_int32_lora_gate_res_add_inplace`; then `Core-8` (`24 GB`) **PASS** iff Stage-2 drops **`>= 0.90 s`** (`<= 19.7 s` warm S2), `0/8` collapse, zero visual/CLAP regression.

---

## 3. `PROP-67`: Forensic Cure of Single-GPU `AV-Sync` Regression (`295.0 → <= 235 ms`!) + `5×4090` Early Sub-Wave `GPU 0` Dispatch

- **Target Tiers**: ALL 5 consumer PC tiers (`24 / 16 / 12 / 8 / 6 GB` `AV-Sync` cure) + `5×4090` `PP4` (`S3_exp` reduction).

### `PROP-67A`: **Causal Isolation & Fix of the `v2.0.0` Single-GPU `AV-Sync` Shift (`233.3 → 295.0 ms`)**
- **Exact Forensic Findings (`task-459`, `task-478`, `task-482`)**:
  1. Real Block-0 (`ring.bin`) parity proved protected audio rows are bit-exact (`aud rel_err = 0.00025` FFN, `0.000023` QKV), ruling out any audio-slice overwrite bug.
  2. Per-prompt `Core-30` diff (`r12_24` vs `r13_24` vs `r13_5x4090`) proved **BOTH `24 GB` and `5×4090` shifted together on 10+ prompts** (`core_02/12/15/17/18/19/23/25`), while `5×4090` averaged `247.3 ms` ONLY because `4` prompts (`core_03/04/06/09`) had lower offset under `bs=2` wave-packed AO (`-45.7 ms` mean!).
  3. Live Block-0 parity exposed **two exact numerical perturbation sites in `v2.0.0`**:
     - **Site 1 (`Zone-B1` `10`-Chunk `online_lse`, `lifecycle_pipeline.py:879-891`)**: Measured **`out_ta rel_err = 0.01209` (`max_abs = 0.0625`)** on Block 0 — `Zone-B1` (`[Text | Audio]` queries attending to `Video` keys!) IS the exact Audio↔Video temporal synchronization cross-attention! `PROP-66A`'s **1-pass `triton_zone_b1_bf16qk_fp16v_attn`** eliminates the `10`-chunk `exp/log` LSE merge completely (`rel_err < 0.001`), curing Site 1 FOR FREE while saving `-3.58 ms/blk`!
     - **Site 2 (`rot_fp16` Staging in `PROP-61A` `triton_int8_epilogue.py:266` & `PROP-61C` `line 200`)**: Measured **`1.30%` video FFN divergence** (`rel_err = 0.01299` vs `v1.9.0`'s `0.69%`) where `FP16` flushes small post-SwiGLU values `< 6e-5` to subnormals/zero and risks `> 65,504` clipping in deep layers (`blocks 20..49`). Testing **`rot_buf = torch.bfloat16`** (same `2 B/elem`, `0` extra bandwidth, full `±3.4e38` FP32 exponent range!) vs `torch.float32` (`cm = 2048`, `56 MiB` L2-resident!) isolates whether `FP16` staging contributed to cross-layer drift.
- **Fast 4-Minute Causal Gate (`Gate 67-1` on `6` top-divergent prompts `core_04/09/12/15/17/23` + `core_01/02`, `24 GB`)**:
  - Run `2×2` ablation: `(single-pass Zone-B1 vs 10-chunk LSE) × (rot_buf bf16/fp32 vs fp16)` — **PASS** iff 8-prompt `AV-Sync` drops back to **`<= 240 ms`** (`-50+ ms` recovery) while retaining `v2.0.0`'s `+0.011 CLAP` & `PickScore >= 19.26` (`2V+4A`) / `19.49` (`3V+4A`)!

### `PROP-67B`: **`5×4090` Early Sub-Wave `GPU 0` Dispatch + `S3_exp` Shrink (`0.951 → ~0.62–0.70 s/vid`)**
- **Forensic Finding (`task-468` + `multi_gpu_runner.py:2420-2475`)**:
  - In `v2.0.0` `5×4090 2V+4A` (`6.6725 s`), `12` of `30` prompts were tail-drained (`3` full DP waves = `27.3 s + 1.2 s mux = 28.5 s = 0.951 s/vid`!) because `GPU 0` decoded `16` prompts during `S2` (`171.6 s`) and sat idle during `Wave 0`'s entire `flush_ao_wave` (`~25 s` cold startup!).
  - **Fix (`multi_gpu_runner.py:2448-2475`, ~12 lines)**: Push each `sub_d` (`2` videos) into `s3_task_q` immediately when `s_ao_d == steps - 1` inside the `sub_d` completion block (`line 2448`) instead of waiting for ALL sub-waves to finish (`line 2454`), AND combine with `PROP-68`'s faster Video VAE (`8.88 → ~7.7 s/vid`): `GPU 0` finishes `2–3` MORE videos during `S2` (`k_tot: 14 → 11–12`), so `PROP-62A` selects `8 DP + 2 TP` (`2.60 × 7.7 = 20.0 s = 0.67 s/vid`) instead of `3` full DP waves (`28.5 s = 0.951 s/vid`), saving **`-0.25 to -0.30 s/vid` FREE, bit-exact!**

---

## 4. `PROP-68`: Zero-Loss Stage-3 ViT3D Video VAE Fusion Suite (`9.20 → ~7.8 – 8.1 s` Single-GPU, `8.88 → ~7.7 s` `5×4090`, `PSNR >= 51 dB`!)

- **Target Tiers**: ALL 6 tiers (`24 / 16 / 12 / 8 / 6 GB` single-GPU + `5×4090` `GPU 0` & `4-GPU` DP/TP Tail-Drain + `Ref2VA`).
- **Live Measured Remaining Stage-3 Breakdown (`task-411` + `task-396`, `9.20 s` warm on `24 GB`)**:
  - `ConvRot-INT8 FFN`: `4.46 s` | `FP16 Attn QKV+Out`: `1.68 s` | `FlashAttn-2 SDPA`: `1.30 s` | **`Norm + QK-RMSNorm + 3D-RoPE (chunk/cat) + Residual/Scale + Stitch`: `1.09 s`** | **`Post/D2H/NVENC`: `0.67 s`** (`1.76 s` untapped without touching Attn FP16 weights!).

### Exact 3-Part Zero-Loss Mechanism (`PSNR >= 51 dB`, 0 Graph Breaks!)
1. **`PROP-68A` (Zero-Graph-Break Fused `FP16 QKV + QKNorm + 3D-RoPE -> HND` + Cached `(cos, sin)` on `AutoencoderKLMiniMaxH3.decoder`)**:
   - Unlike R6's falsified bare `FusedQKV` (which used `.split().contiguous()` and broke Inductor), concatenate `to_q/to_k/to_v` into ONE `Linear(2048, 6144)` (`FP16`) and pipe its output directly into our **already-existing `triton_qkv_qknorm_rope_hnd_fwd(head_dim=64)`** (`triton_int8_epilogue.py:1176`) registered as `@torch.library.custom_op("minimax_h3::vae_qkv_rope_hnd")` (0 graph breaks!), using **pre-cached `(cos_fp32, sin_fp32)`** computed ONCE for `(7, 16, 16)` (eliminating `14` `meshgrid+rope` calls and `3,024` `chunk/cat/permute` allocations per video!).
   - **Projected gain**: **`-0.55 to -0.75 s/vid`** (bit-exact `PSNR > 62 dB`).
2. **`PROP-68B` (Fused `norm2 -> B4 -> INT8` Front + `Int32 ep2 * scale2 + residual_fp32_add` Back inside `minimax_h3::convrot_int8_vae_ffn`)**:
   - Currently `MiniMaxH3VideoTransformerBlock.forward` (`autoencoder_kl_minimax_h3.py:395-396`) materializes `norm_hs` (`103 MB` FP16) before calling `convrot_int8_vae_ffn`, which writes `out_2d` (`103 MB` FP16), then `hidden_states + out_2d * scale2` reads+writes `206 MB` FP32 = **`207 GB/vid` wasted HBM traffic**!
   - Passing `(hidden_states_fp32, norm2.weight, scale2)` directly into `minimax_h3::convrot_int8_vae_ffn` fuses `norm2 + B4 + INT8 quant` at entry and `int32_dequant + bias + * scale2 + residual_fp32_add` at exit (`-0.35 to -0.50 s/vid`, `-103 MiB` peak Stage-3 VRAM, bit-exact `PSNR > 60 dB`!).
3. **`PROP-68C` (Zero-Copy `4`-Slot Pinned D2H Ring for `StreamingNVENCWriter`, `lifecycle_pipeline.py:2138`)**:
   - Eliminate `u8_out = slot_t[:n_f].clone()` (`384 MB/vid` CPU-to-CPU `memcpy` + malloc!) by expanding `_foundry_d2h_pin_slots` from `2 → 4` slots (`272 MiB` total, flat `O(1)`!) and passing a `(slot_idx, view)` token directly to `StreamingNVENCWriter` with a `free_slots` queue returning each slot once encoded (`-0.15 to -0.25 s/vid`, bit-exact `PSNR = inf dB`, `+0.13 GiB` RAM — `6 GB` Laptop stays `<= 7.1 GiB`!).

- **Total `PROP-68` Impact**: Single-GPU Stage 3 drops **`9.20 → ~7.8 – 8.1 s` (`-1.1 to -1.4 s`!)**; `6 GB` Stage 3 drops **`9.57 → ~8.3 – 8.5 s`**; `5×4090` `GPU 0` drops **`8.88 → ~7.6 – 7.8 s`** (cutting `S3_exp` by `-0.27 s/vid`!).
- **Falsification Gate (`Gate 68-1`, 6 min on `cuda:0`)**: Verify `torch.compile(vae.decoder, fullgraph=True)` has **0 graph breaks**, `PSNR >= 50.0 dB` vs FP16 reference on `smoke_01..04`, and `7`-clip compiled VAE drops **`<= 7.55 s`** (vs `v2.0.0`'s `8.53 s`, `>= -0.95 s` gain!).

---

## 5. Combined Round-14 (`v2.1.0`) Projections & Zero-Waste Execution Order

| Tier / Profile | `v2.0.0` Verified | `v2.1.0` Pure-Triton Floor (`PROP-66+67+68`) | `v2.1.0` Full (`+ PROP-65A` SM89 CUDA) |
|---|---:|---:|---:|
| **`5×4090` `2V+4A`** | `6.67 s` (`47.95 MP·s/m`) | **`6.10 – 6.25 s`** (**`51.2 – 52.5 MP·s/m`**!) | **`5.45 – 5.75 s`** (**`55.6 – 58.7 MP·s/m`**, `43×`!) |
| **`5×4090` `3V+4A` High-Pick** | `8.19 s` (`39.05 MP·s/m`) | **`7.50 – 7.70 s`** (**`41.5 – 42.7 MP·s/m`**!) | **`6.65 – 6.95 s`** (**`46.0 – 48.1 MP·s/m`**!) |
| **`24 GB` Zero-Swap `2V+4A`** | `29.88 s` warm | **`27.4 – 27.9 s`** warm | **`24.8 – 25.5 s`** warm |
| **`16 GB` `MixW4-FFN` `2V+4A`** | `31.02 s` warm | **`28.4 – 29.0 s`** warm (**SUB-30s `16 GB`!**) | **`25.8 – 26.5 s`** warm |
| **`12 / 8 / 6 GB` `2V+4A`** | `30.97 / 32.55 / 33.08 s` | **`28.4 / 29.9 / 30.4 s`** warm (`<= 7.1G` RAM!) | **`25.8 / 27.3 / 27.8 s`** warm |
| **`24 / 16 / 6 GB` `3V+4A`** | `36.63 / 37.73 / 38.04 s` | **`33.6 / 34.6 / 35.1 s`** (`PickScore >= 19.49`!) | **`30.2 / 31.2 / 31.8 s`** |
| **Single-GPU `AV-Sync`** | `294.7 ms` *(regressed)* | **`<= 235 – 245 ms`** *(cured!)* | **`<= 235 – 245 ms`** |
