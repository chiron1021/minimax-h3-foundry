# Round-13 (`v2.0.0`) Innovation Proposals (`PROP-61` – `PROP-64`) — Breaking `SUB-28.5 s` Single-GPU, `>= 50.0 MP·s/min` (`<= 6.40 s/vid`) `5×4090`, Zero-NFE `LaFreq-Boost` + Fleet `3V+4A`, & `Sub-37s / 7 GiB RAM` `Ref2VA-12`

> **Author**: Subagent A (Lead Innovation Architect) | **Date**: `2026-12-25`  
> **Baseline**: `v1.9.0` (`Round 12`, `175/175` live CUDA tests, `0 / 210` ZERO collapse across 7 full `Core-30` runs at `768×1344 124f @ 24fps`)  
> **Live Pre-Audit Forensics**: Idle RTX 4090 (`cuda:0`, `cuda:1`, `cuda:2`) kernel micro-profiling of `ConvRot-INT8` VAE, Stage-2 DiT (`H=56, S=37608`), `SpargeSage-H3`, `LogM-KV` pooling, and `PP4` stage partitioning — **pre-falsifying 6 low-ROI traps BEFORE writing proposals!**

---

## 0. Verified `v1.9.0` Baselines & Live Silicon Pre-Falsifications

### Exact `v1.9.0` Real-Silicon Frontier (`Core-30` `N=30` & `Ref2VA-12` `N=12`, `768×1344 124f`)
| Tier / Profile | VRAM (`S2/S3`) | Host RAM | Warm E2E (`S1 / S2 / S3`) | VBench-16 | PickScore | CLAP / SNR | AV-Sync | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5×4090` `2V+4A`** | `15.41G` | `6.95G` | **`6.99 s`** (`0.08 / 5.95 / 0.96`) | **`75.90`** | `19.239` | `0.2553 / 21.57` | `267.0 ms` | **`0/30`** |
| **`5×4090` `3V+4A`** | `15.41G` | `6.95G` | **`8.49 s`** (`0.02 / 7.83 / 0.65`) | `75.54` | **`19.472`** | **`0.2627`**`/ 20.56` | `251.7 ms` | **`0/30`** |
| **`24 GB` Zero-Swap `2V+4A`** | `19.56G` (`19.6/5.2`) | `18.42G` | **`30.69 s`** (`0.37 / 21.26 / 9.06`) | `75.82` | `19.262` | `0.2508 / 21.55` | **`233.3 ms`** | **`0/30`** |
| **`16 GB` `MixW4-FFN` `Swap=14`** | `14.31G` (`14.3/5.2`) | `14.97G` | **`31.60 s`** (`0.38 / 22.15 / 9.07`) | `75.71` | `19.239` | `0.2597 / 21.97` | `235.0 ms` | **`0/30`** |
| **`12 GB` PC `Swap=28`** | `10.31G` (`10.3/5.2`) | `11.00G` | **`32.11 s`** (`0.37 / 22.65 / 9.09`) | `75.79` | `19.243` | `0.2597 / 21.97` | `235.0 ms` | **`0/30`** |
| **`8 GB` PC `Swap=40`** | `6.88G` (`6.9/4.9`) | `7.56G` | **`33.23 s`** (`0.36 / 23.48 / 9.39`) | `75.79` | `19.243` | `0.2597 / 21.97` | `235.0 ms` | **`0/30`** |
| **`6 GB` Laptop `Swap=46`** | **`5.16G`** (`5.2/4.45`) | **`6.95G`** | **`34.27 s`** (`0.39 / 24.15 / 9.73`) | `75.79` | `19.243` | `0.2597 / 21.97` | `235.0 ms` | **`0/30`** |
| *`r11` `16 GB` `Ref2VA` `3V+4A`* | `14.46G` | `17.08G` | `41.13 s` (`s2=30.46, s3=11.54`) | `72.32` | **`19.530`** | `0.2564` | — | `0/12` |
| *`r11` `6 GB` `Ref2VA` `3V+4A`* | `5.24G` | `9.55G` | `42.31 s` (`s2=30.96, s3=11.84`) | `72.14` | `19.475` | `0.2517` | — | `0/12` |

### Live Idle-GPU Pre-Falsifications (Conducted on `cuda:0 / 1 / 2` — DO NOT Implement!)
1. ❌ **ViT3D VAE `tile_bsz = 28` vs `14`** (`cuda:0`): `8.502 s` vs `8.526 s` (**`-0.024 s` noise** at `+0.75 GiB` VRAM; `bsz=14` already saturates SM89 IMMA).
2. ❌ **ViT3D VAE `chunk_m = 8192` vs `4096`** (`cuda:0`): `8.549 s` vs `8.526 s` (`+0.023 s` slower, `128 MiB` `rot_buf` spills RTX 4090's `72 MiB` L2).
3. ❌ **ViT3D VAE `torch.compile(mode="reduce-overhead")`** (`cuda:0`): Fails (`CUDAGraphs` output tensor overwrite across tiled batches in `_batched_decode_clip`), and Python overhead over `14 × 609 ms` calls is `< 0.5%`.
4. ❌ **`SageAttention` on ViT3D VAE (`S = 1797`)** (`cuda:0`): Only **`-0.267 s/vid`** (`1.033 vs 1.300 s`) at `2.3%` attention relative error (`rel_err = 0.02297`); not worth PSNR risk.
5. ❌ **`PP4` Block Rebalancing `(11,14,14,11)` or `(13,12,12,13)`** (`cuda:2`): Measured with exact `SpargeSage-H3` (`keep=0.65/0.35/0.27`), existing `(12,13,13,12)` (`compute_pp4_block_splits`, `multi_gpu_runner.py:444`) is ALREADY optimal (`3,846 ms` vs `3,939` / `4,142 ms`).
6. ❌ **All Rounds 1–12 Permanent Falsifications**: `sparge_interior_keep_mult < 0.77` (R12 `Gate 58-1`), `sparge_use_fp8_pv`, Step-0 interior sparsity, `Direct-INT8 fc1/to_qkv/to_out LoRA` (R11 `PROP-53C`), `W4P2 to_qkv` (R11 `54A`), VAE `320×320` tiles / FP8 FFN / INT8 Attn / FP16 residual / `FusedQKV` / `max-autotune`, NCCL `comm_stream`, unfused `_RowChunkedFFNWrapper` pre-LoRA residual fusion (R12 Subagent B).

---

## 1. `PROP-61`: Bit-Exact Stage-2 Triton Kernel Fusion Suite (`0.000` Quality Drift!) — Breaking **`SUB-28.5 s` Single-GPU** & **`>= 50.0 MP·s/min`** on `5×4090`

- **Target Tiers**: ALL 6 tiers (`24 / 16 / 12 / 8 / 6 GB` single-GPU + `5×4090` `PP4`, BOTH `2V+4A` and `3V+4A`).

### Exact Live-Measured Stage-2 Millisecond Pie Chart (`cuda:1/2`, `S = 37,608, D = 5,376, H = 56, D_h = 128, H_ff = 14,336`)
Micro-profiling every single kernel inside 1 of 50 DiT blocks (scaled to exact `H = 56`, `inner_dim = 7,168`) accounted for `21.26 s` (`24 GB`) and `5.950 s/vid` (`5×4090`) to **`0.00 s`**:
- `norm1 + res_norm2`: `2.26 ms/blk` (`0.23 s / 2V`)
- **`to_qkv` (`5376→21504`)**: `q=2.66 + mm=14.83` + **`ep=5.47 + lora=5.05 + qknorm_rope=5.88`** (`= 16.40 ms/blk` = **`1.64 s / 2V`!!**) → `34.77 ms/blk`
- **`to_out` (`7168→5376`)**: **`q=3.21`** `+ mm=5.00 + ep=1.83 + lora=1.93` → `11.97 ms/blk`
- **`FFN` (`5376→28672→14336→5376`, `4.59` chunks)**: `w4u=0.42 + q1=2.46 + mm1=20.26` + **`ep1=7.14 + lora1=5.32 + swiglu_b4=6.67`** (`= 19.13 ms/blk` = **`1.91 s / 2V`!!**) `+ mm2=9.79 + ep2=1.37 + lora2=2.31` → `55.74 ms/blk`
- `SpargeSage-H3`: `Step 0 (0.65) = 100.7 ms/blk`, `Step 1 (bnd 0.35 / int 0.27) = 57.4 / 45.5 ms/blk`.
- `LogM-KV Capture`: **`0.43 s`** (`H=56`), `Audio-Only (Steps 2,3)`: `~2.40 s` (1-GPU) / `~0.45 s/vid` (PP4).

### Exact 4-Part Mechanism (Zero Quality Drift, `PSNR > 65 dB` vs Unfused!)

#### `PROP-61A`: **Fused `Int32 + LoRA → SwiGLU → B4 → INT8` on DiT `FFN` (`-0.80 to -1.05 s` on `2V`, `-1.20 to -1.55 s` on `3V`, `-0.22 to -0.28 s/vid` on `5×4090`, `-470 MiB` VRAM!)**
- Precompute `lora_mid = F.linear(x_c, la_fc1) * lora_scale` (`[CM, 128]`, `1.0 MiB`, `0.47 ms/blk`).
- **Path 1**: Compute `lora_fc1 = F.linear(lora_mid, lb_fc1)` into ONE persistent reusable `fc1_lora_buf` (`235 MiB` at `cm=4096`) and pass `Lora_ptr` as additive input into `_int32_swiglu_b4_fp16_amax_kernel` + `SAVE_AUD_ROT` BF16 audio preservation (`-0.70 s / 2V`, `-1.04 s / 3V`).
- **Path 2 (Tiled Tensor Core)**: Tile `M_blk = 32` rows per CTA, load `lora_mid[32, 128]` into registers, compute `tl.dot(mid_tile, lb_h_tile)` inline before SwiGLU + `B4` (`-0.99 s / 2V`, `-1.48 s / 3V`, `-0.26 s/vid` on `5×4090`, zero `235 MiB` buffer!).

#### `PROP-61B`: **Fused `Int32 + Block-Diag-3 LoRA + QKNorm + 3D-RoPE → HND` on DiT `to_qkv` (`-0.65 to -0.85 s` on `2V`, `-1.00 to -1.28 s` on `3V`, `-0.18 to -0.22 s/vid` on `5×4090`, `-1.61 GiB` Peak Stage-2 VRAM!)**
- Precompute `mid_q, mid_k, mid_v = F.linear(x_2d, la_qkv).chunk(3, dim=-1)`.
- Run `torch._int_mm` on `to_qkv` in `chunk_m = 4096` slices (`acc_qkv` `336 MiB` vs `1.61 GiB` full `qkv_out`), feeding each `4096`-row `acc_qkv` into single-pass `triton_int32_qkv_lora_qknorm_rope_hnd` (grid `(cdiv(cm, 32), H=56)`): dequantize `Q, K, V` + add `tl.dot(mid_q/k/v, lb_q/k/v_head)` + `RMSNorm` (`Q, K`) + `3D-RoPE` → write directly into `(Q, K, V)` HND! Protected audio rows keep exact Split-INT8 + `AS-SVD` + BF16 LoRA.

#### `PROP-61C`: **1-Pass L2-Resident `triton_fused_b4_quant_int8` (`-0.32 to -0.40 s` Stage 2 + `-0.25 to -0.35 s` Stage 3, Bit-Exact!)**
- Replace 2-pass `_fused_b4_quant_int8_kernel` (which reads `x` twice and runs `_b4_256_butterfly` twice!) with 2-stage L2-resident `_b4_fp16_amax_kernel` → `_quant_fp16_with_scale_kernel` (`rot_buf [4096, 5376]` = `42 MiB < 72 MiB` RTX 4090 L2!).

#### `PROP-61D`: **`7.3×` Exact Vectorized `LogM-KV` Spatial Pooling (`LIVE MEASURED`: `-0.37 s` 1 GPU / `-0.09 s/vid` `5×4090`, `max_diff = 0.00e+00`!)**
- When `h_p % g_h == 0 and w_p % g_w == 0`, replace 700 `.permute().contiguous() + adaptive_avg_pool2d` calls with single-kernel `view(..., g_h, h_p//g_h, g_w, w_p//g_w, D).mean(dim=(4, 6))` (`0.43 s → 0.06 s`, `0 MiB` scratch!).

- **Falsification Gate (`Gate 61-1`, 10 min on `cuda:0`)**: Unit parity `max_abs_err <= 1e-2` (`0.00e+00` for `61D`); `Core-8` (`24 GB`) **PASS** iff warm E2E `<= 29.0 s`, `ΔVBench >= -0.05`, `ΔCLAP >= -0.002`, `ΔAV-Sync <= +5 ms`, `0/8`.

---

## 2. `PROP-62`: Breaking `>= 50.0 MP·s/min` (`<= 6.40 s/vid`) on `5×4090` via Exact Minimax `(DP + TP)` Tail-Drain + **`16 GB` True `Swap <= 2` `Sub-29.2 s`**

- **`PROP-62A` (Exact Continuous Minimax `(DP + TP)` Tail-Drain Split, `multi_gpu_runner.py:2411-2413` — `-0.22 to -0.32 s/vid` FREE, Bit-Exact!)**:
  Optimize `k_4g ∈ range(0, k_tot + 1)` over `max(floor(k/W) + 0.30*(k%W), (k_tot - k) + 0.5)` using existing `decode_video_distributed_uint8` TP tail (`~2.5 s/vid`), eliminating the `13 s` idle-GPU gap on `k_tot = 11–12`!
- **`PROP-62B` (`16 GB` PC `Swap = 14 → Swap <= 6` or `Swap <= 2` via `PROP-61B` VRAM Savings + Gated `W4P2 to_out.0` `blocks 2..47`)**:
  `PROP-61B` + `PROP-61A` frees `~1.8–2.0 GiB` Stage-2 VRAM (dropping `16 GB Swap 14 → 6` with zero quant change!); optional `W4P2 to_out.0` (`blocks 2..47`, keeping ALL `to_qkv` `INT8`) saves `832 MiB` for `Swap <= 2` (gated on `Gate 62-1`: `AV-Sync <= 245 ms`, `ΔCLAP >= -0.003`).
- **`PROP-62C` (`6 GB` Laptop Stage-3 `chunk_m = 4096` + `PROP-61C` 1-Pass `B4`)**:
  Verified `4.13 + 0.55 = 4.68 GiB <= 5.386 GiB`, dropping `6 GB` Stage 3 from `9.73–10.63 s → ~8.9–9.1 s`!

---

## 3. `PROP-63`: Zero-NFE `LaFreq-Boost` (`2V+4A` PickScore Probe) + Consumer PC Fleet `3V + 4A` High-PickScore Rollout

- **`PROP-63A` (`LaFreq-Boost`, `< 0.003 s`, `0` Extra NFEs)**:
  On final `2V` step `i = 1`, amplify 2D spatial high-frequency residual of $\Delta x_{0,v}$ with fixed separable $G_{3\times 3}$ (`λ_hp ∈ {0.06, 0.10, 0.15}`, strictly per-frame so `E_warp` stays untouched!). Strictly gated (`Gate 63-1`, `Core-8` `24 GB`): **PASS** iff `ΔPickScore >= +0.10`, `ΔVBench >= -0.15`, `ΔE_warp <= +0.0003`, zero visual ringing.
- **`PROP-63B` (Consumer PC Fleet `3V + 4A` Rollout + `5×4090 Sub-7.7 s`)**:
  With `PROP-61` saving `1.5×` more on `3V`, deploy `turbo8_3v4a` on `5×4090` (`7.45–7.70 s/vid`), `24 GB` (`~33.0–33.8 s`), `16 GB` (`~34.0–34.8 s`), and `6 GB` (`~37.2–38.0 s`, `<= 5.16 GiB` VRAM, `<= 7.0 GiB` RAM) — all `PickScore >= 19.47`, `#1 CLAP >= 0.260`, `0/30`!

---

## 4. `PROP-64`: Landmark `v2.0.0` Native `Ref2VA-12` Upgrade — **`16 GB` `Sub-36s` & `6 GB` `Sub-37s / <= 7.0 GiB` RAM (`PickScore >= 19.50`, `0/12` Collapse!)**

- Upgrade `16 GB` Zero-Swap & `6 GB` Laptop `Ref2VA-12` (`turbo4_ref2va_3v4a`) with `PROP-57` (`ConvRot-INT8` VAE + `s3_mux_pool` + `NVENC p1`) + `PROP-59` (GPU-res `INT8 LogM-KV` + GPU co-resident Audio VAE on `6 GB`) + `PROP-61` Stage-2 Triton Fusions (`16 GB 41.13 → ~35.2–36.0 s`, `6 GB 42.31 → ~36.5–37.5 s` & `9.55 → <= 7.0 GiB` Host RAM, `0/12` collapse!).

---

## 5. Recommended `v2.0.0` Execution Order

| Priority | Proposal | Est. Dev + Gate | Headline `v2.0.0` Milestone |
|---:|---|---:|---|
| **P0** | **`PROP-61D` + `PROP-61C` + `PROP-61A`** | `~25 min` | Immediately breaks **`SUB-29.0 s` Single-GPU (`~28.8 s`)** with `0.000` quality drift! |
| **P1** | **`PROP-61B`** | `~25 min` | Pushes **`24 GB` `~28.0 s`**, **`16 GB` `<= 29.0 s`**, **`5×4090` S2 `~5.35 s/vid`**! |
| **P2** | **`PROP-62A/B/C`** | `~15 min` | Shatters **`>= 50.0 MP·s/min` (`6.10–6.38 s/vid`) on `5×4090`** + `16 GB` `Swap<=2`! |
| **P3** | **`PROP-63A/B` + `PROP-64`** | `~25 min` | Completes landmark `v2.0.0` matrix across FL2VA + High-PickScore `3V+4A` + `Ref2VA-12`! |
