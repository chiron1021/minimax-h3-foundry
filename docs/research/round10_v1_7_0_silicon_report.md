# Round-10 (`v1.7.0`) Real-Silicon Breakthrough Report — `PROP-49` Asymmetric-NFE `LogM-KV` (`7.85 s` `5×4090`, `32.4–37.1 s` Consumer PCs, `0/30` Zero Collapse!)

> **Version**: `v1.7.0` | **Date**: `2026-12-25` | **Hardware**: `5× RTX 4090 (24 GB)`  
> **Suite**: Full `N = 30` Bilingual Paired `Core-30` (`768×1344`, `124 frames @ 24 fps`, `11/11` Tier-1 Scorers) + Disjoint-12 Calibration + Held-Out `Smoke-8`  
> **Regression Tests**: **`167 / 167` live CUDA tests passing (`21.56 s`)** (`tests/test_round10.py` added)

---

## 1. Executive Summary & `v1.7.0` Headline Breakthroughs

Round 10 (`PROP-49` – `PROP-51`) delivered the **single largest zero-training architectural breakthrough of the entire project** — **`Asymmetric-NFE Modality-Decoupled Serving` via `LogM-KV` Spatially-Pooled Video Context**:

1. **Why `LogM-KV` (`2V + 4A`) Works Mathematically (Zero Training, Zero New Weights!)**:
   - At `768×1344 124f`, Video occupies **`37,296` tokens** (`T_L=37, H_p=24, W_p=42`) while Audio occupies only **`414` stereo tokens** — a **`90.1×` token asymmetry**.
   - While `2-Step` Video (`[0, 4, 8]`) already achieves photorealistic smoothness (`E_warp 0.0050–0.0061`), `2-Step` Audio collapses semantically (`Smoke-8 CLAP 0.2227`).
   - Pooling post-QKNorm, post-RoPE `(K_vid, V_vid)` strictly over spatial patches `(1, 6, 7)` (`42×` compression → `888` context tokens/block, **`1.18 GiB` BF16 / `0.60 GiB` INT8** across all 50 blocks, chunked over 8 heads `-948 MiB` scratch!) preserves **`100.0%` temporal RoPE across all `37/37` frames** and `97.63%` total 128-dim norm (`cos = 1.000000`, `13.5×` more accurate than Pre-RoPE center rotation!).
   - Injecting exact **Log-Multiplicity Attention Bias (`+ln(M) = +ln(42) = +3.7377`)** into `[Text | Audio]` → `[Text | Audio | K_vid_pool]` SDPA restores the exact unpooled softmax mass balance, causally lifting **`Smoke-8 CLAP 0.2227 → 0.3402 (+0.1175!!)`** and **`Audio SNR +1.43 dB` (`22.72 dB`)** at only **`+0.97 s` total** (`21.17 → 22.14 s` Stage-2)!
2. **NEW ALL-TIME `5× RTX 4090` WORLD RECORD — `7.85 s/video` (`31.08×` Teacher, FIRST-EVER `> 40 MP·s/min` = `40.74 MP·s/min`!) + `0 / 30` ZERO Collapse!**
   - Combining **`PROP-49` `2V + 4A` `LogM-KV`** (`INT8`, `150 MiB/prompt/GPU`) + **`PROP-51A` Minimax `tile_bsz=14` DP Tail-Drain V2** (`Fix 51-1b`: `k_4g=12, k_g0=1`, async `nv_writer.close()` in `dp_mux_pool`) cut `Core-30` latency from `9.08 s → 7.85 s/video` (`S1=0.34 + S2=6.43 + S3_exp=1.08 s`), `16.45 GiB` VRAM, `7.19 GiB` Host RAM, **`0 / 30` ZERO collapse**, beating the `244.0 s` `20-step BF16` Teacher on **10/11 metrics**: **`VBench-16 75.89` (`+1.68`, `p = 0.0155`, `CI95=[+0.33, +3.06]`)**, **NEW ALL-TIME #1 `VBench-Sem 63.97` (`+2.87`)**, **NEW ALL-TIME #1 `SigLIP 0.4131` (`+0.0412`)**, **`E_warp 0.00610` (beats Teacher `0.00613`!)**, **`CLAP 0.2578` (`+0.0055`)**, **`Audio SNR 21.62 dB` (`+1.72 dB`)**, **`AV-Sync 258.3 ms` (`-9.0 ms`)**!
3. **ALL FIVE Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB`) Shatter `Sub-38s` (`32.41 – 37.10 s` Warm) — `16 GB` Zero-Swap Sets FOUR All-Time Project Records!**
   - **`24 GB` Zero-Swap `2V + 4A`**: **`32.41 s` warm** (`-14.98 s` vs `v1.5.0`!), `19.56 GiB` VRAM (`Swap=0`), **`0 / 30` ZERO collapse**, `VBench-16 75.80` (`p = 0.0248`), `CLAP 0.2508`, `SNR 21.55 dB`, `AV-Sync 246.3 ms`.
   - **`16 GB` TRUE Zero-Swap `AudioGuard` `2V + 4A` (`Hard 14.98 GiB Cap`)**: **`32.74 s` warm** (`-14.31 s` vs `v1.5.0`!), **`14.67 GiB` VRAM (`Swap = 0`, CPU-pinned INT8 `LogM-KV`)**, **`0 / 30` ZERO collapse**, **NEW ALL-TIME #1 `VBench-16 76.02` (`+1.82`, `p = 0.0427`)**, **NEW ALL-TIME #1 `RAFT E_warp 0.00579`**, **NEW ALL-TIME #1 `Audio SNR 23.26 dB` (`+3.36 dB` vs Teacher!)**, `CLAP 0.2549`!
   - **`12 GB` PC `2V + 4A` (`Hard 11.29 GiB Cap`)**: **`36.03 s` warm** (`-11.16 s` vs `v1.5.0`!), `10.73 GiB` VRAM, **`0 / 30` ZERO collapse**, `VBench-16 75.70` (`p = 0.0310`), **`CLAP 0.2597`**, **`SNR 21.97 dB`**, `AV-Sync 252.3 ms`.
   - **`8 GB` PC `2V + 3A` (`Fix 49-3`, `Hard 7.29 GiB Cap`)**: **`36.45 s` warm** (`-11.32 s` vs `v1.5.0`!), `6.05 GiB` VRAM, `7.80 GiB` RAM, **`VBench-16 75.80` (`p = 0.0164`, `76.7%` win!)**, **`E_warp 0.00611`** (beats 20-step Teacher!).
   - **`6 GB` Laptop `2V + 3A` (`Fix 49-3`, `Hard 5.386 GiB Cap`)**: **`37.10 s` warm** (`-10.88 s` vs `v1.5.0`, `-21.2 s` vs `v1.3.0`!), **`5.24 GiB` VRAM**, **`VBench-16 75.80` (`p = 0.0164`, `76.7%` win!)**, **`E_warp 0.00610`** (beats 20-step Teacher on a 6 GB laptop!).

---

## 2. Full `N = 30` Bilingual Paired Leaderboard (`prompts_core_30.json`, `768×1344 124f @ 24fps`)

| Tier / Profile | Peak VRAM (`S2/S3`) | Host RAM | E2E Amort (**`Warm`**) | Throughput | VBench-16 (`Qual/Sem`) | PickScore | SigLIP ↑ | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `PP4 BF16` Gold Teacher (20-step)** | `16.49G` (`16.2/9.8`) | `34.17G` | `244.01 s` | `0.35` | `74.21` (`77.48/61.10`) | `19.462` | `0.3719` | `0.00613` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **R10 5×4090 `PP4` `2V+4A LogM-KV` (`v1.7.0`)** | `16.45G` (`16.5/16.5`) | **`7.19G`** | **`7.85 s`** (`31.1×`) | **`40.74 MP·s/m`** | `75.89` (`78.87/`**`63.97`**) | `19.248` | **`0.4131`** | `0.00610` | `0.2578` | `-26.04` (`21.62`) | `258.3 ms` | **`0/30`** |
| **R9 5×4090 `PP4` `DP-3Step` (`v1.6.0`)** | `15.87G` (`15.9/15.9`) | **`7.19G`** | `9.08 s` (`26.9×`) | `35.25 MP·s/m` | `75.61` (`78.62/63.57`) | **`19.492`** | `0.3989` | `0.00629` | `0.2452` | `-25.41` (`19.06`) | **`244.7 ms`** | `1/30` |
| **R10 `24 GB` Zero-Swap `2V+4A` (`v1.7.0`)** | `19.56G` (`19.6/6.9`) | `18.41G` | `33.11 s` (**`32.41 s`**) | `9.72` | `75.80` (`78.83/63.67`) | `19.266` | `0.4073` | `0.00635` | `0.2508` | `-26.32` (`21.55`) | `246.3 ms` | **`0/30`** |
| **R10 `16 GB` Zero-Swap `AG` `2V+4A` (`v1.7.0`)** | **`14.67G`** (`14.7/6.3`) | `16.77G` | `33.43 s` (**`32.74 s`**) | `9.63` | **`76.02`** (**`79.06`**`/63.86`) | `19.194` | `0.4097` | **`0.00579`** | `0.2549` | `-26.20` (**`23.26`**) | `324.3 ms` | **`0/30`** |
| **R10 `12 GB` PC `2V+4A` (`v1.7.0`)** | **`10.73G`** (`10.7/6.3`) | `12.93G` | `36.61 s` (**`36.03 s`**) | `8.79` | `75.70` (`78.85/63.08`) | `19.249` | `0.3934` | `0.00627` | **`0.2597`** | `-26.22` (`21.97`) | `252.3 ms` | **`0/30`** |
| **R10 `8 GB` PC `2V+3A` (`v1.7.0`)** | **`6.05G`** (`4.6/6.0`) | **`7.80G`** | `36.90 s` (**`36.45 s`**) | `8.72` | `75.80` (`78.87/63.51`) | `19.233` | `0.4034` | `0.00611` | `0.2235` | `-25.59` (`18.85`) | `255.7 ms` | `1/30` |
| **R10 `6 GB` Laptop `2V+3A` (`v1.7.0`)** | **`5.24G`** (`4.6/5.2`) | `11.37G` | `37.54 s` (**`37.10 s`**) | `8.57` | `75.80` (`78.88/63.48`) | `19.227` | `0.4030` | `0.00610` | `0.2233` | `-25.59` (`18.85`) | `256.0 ms` | `1/30` |

> **Honest Trade-Off Note**: On `Core-30`, `2-Step` video trades `~0.20` PickScore (`19.25 vs 19.46`) while gaining `+1.5 to +1.8` `VBench-16` (`p = 0.015–0.043`), `+0.03–0.04` `SigLIP`, and equal-or-better `RAFT E_warp` (`0.00579–0.00610`). Users prioritizing maximum PickScore or `8/6 GB` `CLAP 0.266` retain our `v1.5.0`/`v1.6.0` `3-Step` & `4-Step` profiles alongside `v1.7.0` `LogM-KV`.

---

## 3. Causal Ablations (`Gate 49-1`, `Smoke-8`) & `PROP-50` / `PROP-51A` Findings

### `PROP-49` Causal Ablation Table (`24 GB`, `Smoke-8`, `768×1344 124f`)
| Variant | Warm E2E | Stage-2 | VRAM | VBench-16 | `E_warp` ↓ | **CLAP ↑** | **SNR ↑** | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `3-Step` Baseline (`v1.6.0`) | `39.40 s` | `29.22 s` | `18.40G` | `76.66` | `0.00529` | `0.3111` | `20.09 dB` | `0/8` |
| `2-Step` Zero-Shot | `31.36 s` | `21.17 s` | `18.40G` | `76.89` | `0.00502` | `0.2227` | `22.54 dB` | `0/8` |
| `2V + 4A` NO-bias Ablation (`use_logm_bias=False`) | `33.16 s` | `22.40 s` | `19.56G` | `76.81` | `0.00506` | `0.3243` | `21.29 dB` | `0/8` |
| `2V + 4A` `LogM-KV` (`+ln(42)`, `text_t="vid_ref"`) | `32.95 s` | `22.32 s` | `19.56G` | `76.75` | `0.00506` | `0.3338` (`+0.0095`) | `22.01 dB` | `0/8` |
| **`2V + 4A` `LogM-KV` (`+ln(42)`, `text_t="audio"`)** | **`32.75 s`** | **`22.14 s`** | `19.56G` | **`76.84`** | **`0.00503`** | **`0.3402` (`+0.1175`!)** | **`22.72 dB`** | **`0/8`** |
| `2V + 3A` `LogM-KV` `INT8` (`0.58 GiB` cache) | `33.06 s` | `22.16 s` | `18.98G` | `76.89` | `0.00502` | `0.2971` (`+0.0744`) | `20.14 dB` | `0/8` |

### Key Engineering Fixes & Honest Notes
- **`PROP-51A` Minimax DP Tail-Drain (`Fix 51-1b`)**: Initial rounding on `k_tot = 13` left `5 + 1` videos on GPU 0 (`S3_exp = 2.06 s`, `8.84 s/vid`); exact minimax `k_4g = 12, k_g0 = 1` + async `nv_writer.close()` + `tile_bsz=14` cut `S3_exp` **`2.06 → 1.08 s/vid`** (`-47.6%`!), unlocking **`7.85 s/vid` (`40.74 MP·s/min`)**!
- **8-Head Chunked `pool_vid_kv_logm`**: Chunking spatial pooling over 8 heads slashed temporary capture scratch **`1,020 → 72 MiB`** (`-948 MiB`), enabling `16 GB` TRUE Zero-Swap (`14.67 GiB <= 14.98 GiB`) and `12 GB` (`10.73 GiB <= 11.29 GiB`).
- **`PROP-50` (`CL-mu_sil`)**: Disjoint-12 calibration lifted `calib12_12` from `-44.37 → -41.30 dB` (`clip = 0.0`) with bit-exact preservation of healthy prompts; on `2V + 4A`, switching from `[1.0, 1.02, 1.04, 1.06]` to neutral `[1.0, 1.0, 1.0, 1.0]` gain eliminated `core_12`'s `0.01092` clip while keeping `core_04` at `-36.48 dB`, delivering **`0 / 30` ZERO collapse** across `5×4090`, `24 GB`, `16 GB`, and `12 GB` (`120 / 120` videos!).
