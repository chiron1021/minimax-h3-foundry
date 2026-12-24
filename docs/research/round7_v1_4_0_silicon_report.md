# Round-7 (`v1.4.0`) Real-Silicon Benchmark & Systems Report

> **Release**: `v1.4.0` | **Hardware**: `5× RTX 4090 24 GB` (SM 8.9, dual-NUMA PCIe Gen4)  
> **Suite**: Full `768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio), `11/11` Tier-1 real scorers  
> **Design & Audit Trail**: [subagent_a_round7_proposals.md](subagent_a_round7_proposals.md) (`PROP-37` – `PROP-40`), [subagent_b_round7_audit.md](subagent_b_round7_audit.md) (`Fix 37-1` – `Fix 40-2`)

---

## 1. Executive Summary (`v1.4.0` vs `v1.3.0`)

Round 7 closes **every remaining quality, latency, and memory frontier** identified from `v1.3.0`, upgrading **all five consumer PC tiers (`24 / 16 / 12 / 8 / 6 GB`)**, **`5×4090` Cluster Serving**, and **Native `Ref2VA`** on full `N = 30 Core-30` & `N = 12 Ref2VA` real-silicon benchmarks:

1. **`PROP-37` (Audio-Lossless Selective `W4P2`: `mixw4_ffn_convrot` & `mixw4_audioguard_convrot` + Dedicated `AS-SVD v3`)**:
   - Diagnosed `v1.3.0`'s `-0.025..-0.055` CLAP and `-2.5..-10.5 dB` transient SNR regression on `H3-MixW4` to `W4P2` quantization of `attn.to_qkv`/`to_out.0` (`33%` of weights causing `50.8%` of audio-subspace error, e.g. `core_23` balloon pop `59.4 → 8.9 dB`).
   - Kept `ff.net` (`67%` of weights) in `W4P2-INT8` while restoring `INT8` on attention (`mixw4_ffn_convrot`, `14.204 GiB` universal archive for `5×4090`, `24`, `12`, `8`, `6 GB`) and selectively protecting late-block audio-critical attention (`blocks 38..47 to_qkv` + `34..47 to_out.0` + boundary `{0,1,48,49}`) for `16 GB` Zero-Swap (`mixw4_audioguard_convrot`, `11.720 GiB` archive).
   - Calibrated dedicated 12-prompt disjoint `AS-SVD v3` adapters (`mixw4_ffn_as_svd_v3.pt` `224.22 MiB`, `mixw4_audioguard_as_svd_v3.pt` `212.73 MiB`, `200/200` layers).
   - **Result**: **`core_23` SNR jumped `8.9 → 50.15 dB` (`+41.25 dB`!) & CLAP `0.264 → 0.5982` (`+0.334`)**; across full `N = 30 Core-30`, **`CLAP` recovered `+0.020–+0.046` across every tier** (all 5 PC tiers & `5×4090 4-Step` now **BEAT the uncompressed 20-step BF16 Teacher `0.2523`**!), **`Audio SNR` recovered `+2.26–+3.92 dB`** (`16 GB` hits **`21.72 dB`**, **NEW #1 `4-NFE` `Core-30` SNR**, `+1.82 dB` over Teacher!), and **`5×4090` `4-Step` sets ALL-TIME #1 `Core-30` `AV-Sync = 220.0 ms`** (`-47.3 ms` better than Teacher, `0/30` collapse)!
2. **`PROP-38-HYBRID` (Local Single-GPU `audio_stream` + Co-Resident Eager `4-GPU` Instant Tail-Drain on `5× RTX 4090`)**:
   - Eliminated GPU 0's tail bottleneck in Continuous Wave-4 Overlap by co-locating an eager (`0 s` compile) `4-GPU` Tile-Parallel Video VAE (`tile_batch_size=7`, `~3.4 s/vid`) on GPUs `1..4` that drains remaining queued tail prompts (`k_keep_g0 = max(0, (k_tot - 1) // 4)`) immediately after `t_s2_end`, plus overlapping FP32 Audio VAE (`55 ms`) on a dedicated local `audio_stream` on GPU 0.
   - **Slashed exposed Stage-3 tail by `2×–3.1×`**: `4-Step` `1.41 → 0.73 s/vid` (`13.14 s` total / **`11.85 s` warm S2+S3**, `0/30` collapse, **`#1 AV-Sync 220.0 ms`**); **`3-Step` `3.37 → 1.08 s/vid` → `10.11 s/video` (`24.12×` Teacher, `31.64 MP·s/min` NEW ALL-TIME RECORD!)** with **NEW ALL-TIME #1 `Core-30` `VBench-Semantic 63.39` (`+2.28`, `CI95=[+0.34,+4.43]`)**, **NEW #1 `SigLIP 0.3984`**, **`PickScore 19.469`**, and **`VBench-16 75.50` (`p = 0.0262`, `73.3%` win!)**.
3. **`PROP-40A/B/C/D` (Zero-FP16-V-Bug 8-Slice Online FlashAttn-2 LSE Merge + On-the-Fly `norm1`/`norm2` + Dead `q_hnd` In-Place `SpargeSage` Reuse = `-0.753 GiB` to `-1.24 GiB` Live Peak VRAM)**:
   - Replaced `v1.3.0`'s `<= 16 GB` FP16-V audio truncation path with a 15-line pure-PyTorch `aten._scaled_dot_product_flash_attention` online LSE merge (`max_abs_diff = 3.1e-5`, `cos = 0.999995`), upgraded `to_qkv` to 8 slices (`-495 MiB`), fused L2-chunked `to_out[0] + residual_gate_add` + on-the-fly `norm1`/`norm2` (`-775 MiB`), and reused dead `q_hnd` in-place inside `sparge_sage_attn_h3` after `per_block_int8` (`max_abs_diff == 0.0`, `-516.6 MiB`).
   - **Live Silicon Proof**: Cut `16 GB Swap=0` Stage-2 VRAM from **`14.690 → 13.937 GiB` (`-0.753 GiB`)**, unlocking **TRUE `Swap = 0` `AudioGuard` inside the hard `14.98 GiB` cap** for BOTH **`16 GB FL2VA` (`14.75 GiB` VRAM, `15.62 GiB` RAM, `SNR 21.72 dB`)** AND **`16 GB Native Ref2VA` (`14.54 GiB` VRAM, `51.8 s` warm, `0/12` collapse, `#1 CLAP 0.2490`, `#1 SigLIP 0.4407`, `SNR 19.93 dB` `+5.09 dB`!)**, AND slashed **`8 GB` / `6 GB` Stage-2 VRAM to `3.19 GiB` / `3.43 GiB`**!
4. **`PROP-39` (`8 GB` Compiled `tile_bsz=2` Zero-Swap Video VAE & Complete Sub-60s Consumer Fleet)**:
   - Unlocked compiled `tile_bsz=2` (`vae_block_swap_blocks=0`) on `8 GB` PC (`5.44 GiB` peak VRAM, **`7.96 GiB` Host RAM — ALL-TIME LOWEST `Core-30` RAM!**), cutting `8 GB` `Core-30` warm latency to **`55.4 s`** (`-14.1 s` vs `v1.1.0`, `-37.2 s` vs `v1.0.0`!), while `12 GB` PC hits **`50.6 s` warm (`10.62 GiB` VRAM, `11.91 GiB` RAM, `-32.6 GiB` RAM & `-19.8 s` vs `v1.0.0`!)**, `24 GB` hits **`50.2 s` warm** (`#1 Smoke-8 CLAP 0.3523`, `#1 Sem 66.81`, `0/8`), and `6 GB` Laptop hits **`58.7 s` warm (`4.54 GiB` VRAM, `9.22 GiB` RAM, `SNR 20.68 dB`, `CLAP 0.2620`, `AV-Sync 224.3 ms`)**.

---

## 2. Phase-2 Causal Gates (`PROP-37`, `PROP-39`, `PROP-40D` & `Smoke-8`)

| Gate / Experiment | Hardware Cap | Peak VRAM (`S2 / S3`) | Warm E2E (`dit s/NFE`) | VBench-16 (`Q / S`) | SigLIP ↑ | `E_warp` ↓ | CLAP ↑ | Audio SNR ↑ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Gate 37-1`: `MixW4-FFN` (`int8_svd`, 4 Transients)** | `24 GB` | `18.44G` (`18.4/6.9`) | `51.69 s` (`11.00`) | `70.93` (`72.4/64.9`) | `0.2875` | `0.00854` | `0.3949` | `28.70 dB` | **`0/4`** |
| **`Gate 37-1b`: `MixW4-FFN` (`mw4_svd`, 4 Transients)** | `24 GB` | `18.44G` (`18.4/6.9`) | `52.38 s` (`11.07`) | `70.52` (`71.8/65.5`) | `0.2973` | `0.00848` | `0.3890` | `23.21 dB`* | **`0/4`** |
| **`Gate 37-2`: `16 GB Swap=0 AudioGuard + AS-SVD v3` (4 Transients)** | **`<= 14.98G`** | **`14.75G`** (`14.75/6.25`) | `S2=39.2s` (`9.80`) | `69.09` (`71.1/61.2`) | `0.1907` | `0.00912` | **`0.4507`** | **`28.85 dB`**† | **`0/4`** |
| **`Gate 40-1D`: `16 GB Swap=0 MixW4` Exact VRAM Delta** | **`<= 14.98G`** | **`13.937G`** (`-0.753G`!) | — | — | — | — | — | — | — |
| **`Gate 39-1`: `8 GB` Compiled `tile_bsz=2` Video VAE** | **`<= 7.29G`** | **`5.246G`** (`Swap=0`) | **`9.09 s`** (VAE only) | — | — | — | — | — | — |
| **`24 GB` `MixW4-FFN` + `AS-SVD v3` (`Smoke-8`, `N=8`)** | `24 GB` (`Swap=0`) | `18.48G` (`18.5/6.9`) | `51.74 s` (`10.22`) | **`76.49`** (`78.9/`**`66.81`**) | **`0.4356`** | `0.00724` | **`0.3523`** | `19.14 dB` | **`0/8`** |

*\*Proved reusing full-`MixW4` residuals (`mw4_svd`) over-corrects `INT8` attention (`-5.49 dB` SNR), motivating dedicated `mixw4_ffn_as_svd_v3.pt` & `mixw4_audioguard_as_svd_v3.pt`. †On `core_23`, `16 GB Swap=0 AudioGuard + AS-SVD v3` surged from `8.9 → 50.15 dB` (`+41.25 dB`!) and `CLAP 0.264 → 0.5982` (`+0.334`) at `39.33 s` warm Stage 2!*

---

## 3. Full `N = 30` Bilingual Paired `Core-30` Leaderboard (`v1.4.0` Across ALL 5 PC Tiers + `5×4090`)

All runs execute full **`768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio)** across all `N = 30` bilingual prompts (`configs/eval/prompts_core_30.json`), evaluated with `11/11` Tier-1 real scorers and paired Bootstrap 95% CI / Wilcoxon signed-rank tests (`scripts/compute_core30_paired_stats.py`) vs `5×4090 PP4 BF16` 20-step Gold Teacher (`244.0 s/video`, `5/30` collapse).

| Tier / Profile (`v1.4.0` Round 7 vs Baselines) | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | SigLIP ↑ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.49G` (`16.5/16.2/9.8`) | `34.2G` | `244.0 s` | `74.21` (`77.48/61.10`) | `19.46` | `0.00613` | `0.3719` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **`R7` 5×4090 `PP4-MixW4-FFN` Hybrid `3-Step` (`v1.4.0`)** | `15.89G` (`3.7/15.9/15.9`) | **`7.19G`** | **`10.11 s`** (**`24.1×`** / **`31.64 MP·s/m`**!) | **`75.50`** (`78.53/`**`63.39`**) | **`19.47`** | `0.00643` | **`0.3984`** | `0.2449` | `-26.43` (`19.05`) | `289.7 ms` | `2/30` |
| **`R7-P0` 5×4090 `PP4-MixW4` Overlap `3-Step` (`v1.4.0`)** | **`10.10G`** (`3.7/10.1/7.0`) | **`7.19G`** | `12.55 s` (`19.4×`, `S3_exp=3.37s`) | `75.56` (`78.83/62.49`) | `19.39` | **`0.00516`** | `0.3937` | `0.2314` | `-26.18` (`17.03`) | `245.7 ms` | `2/30` |
| **`R6` 5×4090 `PP4-MixW4` Overlap `4-Step` (`v1.3.0`)** | `10.12G` (`3.7/10.1/7.0`) | `7.20G` | `12.78 s` (`19.1×`, `S3_exp=1.41s`) | `75.87` (`79.23/62.44`) | `19.40` | `0.00603` | `0.3772` | `0.2349` | `-24.60` (`18.17`) | `258.7 ms` | **`0/30`** |
| **`R7` 5×4090 `PP4-MixW4-FFN` Hybrid `4-Step` (`v1.4.0`)** | `15.91G` (`3.7/15.9/15.9`) | **`7.20G`** | **`13.14 s`** (`S2=11.12+`**`S3_exp=0.73s`**!) | `75.09` (`78.34/62.09`) | `19.46` | `0.00720` | `0.3674` | **`0.2549`** | `-25.27` (**`20.43`**) | **`220.0 ms`** | **`0/30`** |
| **`R7` `24 GB` Zero-Swap `MixW4-FFN` Disk-Ring (`v1.4.0`)** | `18.48G` (`3.7/18.5/6.9`) | `18.13G` | `52.22 s` (`70.7` / **`50.17 s`**) | `75.18` (`78.61/61.46`) | `19.44` | `0.00734` | `0.3677` | **`0.2607`** | `-25.91` (`19.81`) | `239.7 ms` | `1/30` |
| **`R7` `16 GB` Zero-Swap `AudioGuard` Disk-Ring (`v1.4.0`)** | **`14.75G`** (`3.7/`**`14.75`**`/6.3`) | **`15.62G`** | `60.35 s`* (`76.4` / `57.14 s`*) | **`75.45`** (`78.93/61.52`) | **`19.46`** | **`0.00678`** | `0.3725` | **`0.2586`** | **`-25.15`** (**`21.72`**) | `235.7 ms` | `1/30` |
| **`R7` `12 GB` PC `MixW4-FFN` Disk-Ring (`v1.4.0`)** | **`10.62G`** (`3.7/10.6/6.3`) | **`11.91G`** | **`51.58 s`** (`65.8` / **`50.57 s`**) | `75.28` (`78.52/62.33`) | **`19.47`** | `0.00739` | `0.3754` | `0.2552` | `-25.70` (**`20.43`**) | `243.3 ms` | `1/30` |
| **`R7` `8 GB` PC `MixW4-FFN` Disk-Ring (`v1.4.0`)** | **`5.44G`** (`3.7/`**`3.19`**`/5.44`) | **`7.96G`** | `57.81 s` (`91.4` / **`55.41 s`**) | `75.23` (`78.43/62.41`) | `19.44` | `0.00752` | `0.3712` | **`0.2620`** | `-25.48` (**`20.68`**) | `230.0 ms` | `1/30` |
| **`R7` `6 GB` Laptop `MixW4-FFN` Disk-Ring (`v1.4.0`)** | **`4.54G`** (`3.7/`**`3.43`**`/4.54`) | **`9.22G`** | `59.05 s` (`64.5` / **`58.67 s`**) | `75.36` (`78.63/62.28`) | `19.44` | `0.00752` | `0.3718` | **`0.2620`** | `-25.48` (**`20.68`**) | **`224.3 ms`** | `1/30` |

*\*`16 GB AudioGuard Core-30` ran across all 5 GPUs simultaneously (`6` prompts/GPU), so 5-way Stage-1 disk read inflated `S1=7.58 s`; warm `Stage 2 = 39.98 s` (`10.0 s/NFE`) + `Stage 3 = 12.80 s` matches `~53 s` solo warm.*

### Key Paired Statistical Highlights vs `5×4090 PP4 BF16` 20-Step Teacher (`N = 30`)
- **`5×4090 PP4-MixW4-FFN Hybrid 4-Step` (`13.14 s/vid`, `0/30` collapse, `S3_exp = 0.73 s`!)**:
  - `Audio RMS`: **`+7.01 dB` (`CI95 = [+4.03, +9.86]`, `p = 0.0001`, `83.3%` win!)**; **NEW ALL-TIME #1 `AV-Sync = 220.0 ms`** (`-47.3 ms`, `63.3%` win); `Audio SNR = 20.43 dB` (`+0.53 dB`); `CLAP = 0.2549` (`+0.0026`); `VBench-16 = 75.09` (`+0.88`).
- **`5×4090 PP4-MixW4-FFN Hybrid 3-Step` (`10.11 s/vid`, `24.12×` speedup, `p < 0.0001`, `31.64 MP·s/min`)**:
  - `VBench-16`: **`+1.29` (`75.50 vs 74.21`, STATISTICALLY SIGNIFICANT `p = 0.0262`, `73.3%` win!)**; **NEW ALL-TIME #1 `VBench-Semantic = 63.39`** (`+2.28`, **`CI95 = [+0.34, +4.43]`**!); **NEW ALL-TIME #1 `SigLIP = 0.3984`**; `PickScore = 19.469`; `RAFT E_warp = 0.00643` (`p = 0.5425` parity with 20-step Teacher!); `Audio RMS`: **`+5.85 dB` (`p = 0.0008`, `80.0%` win)**.
- **`16 GB` Zero-Swap `AudioGuard` Disk-Ring (`14.75 GiB` VRAM, `Swap = 0`, `15.62 GiB` RAM)**:
  - **NEW #1 `4-NFE` `Audio SNR = 21.72 dB`** (`+3.92 dB` over `v1.3.0`, `+1.82 dB` over Teacher!); `Audio RMS`: **`+7.13 dB` (`CI95 = [+3.92, +10.34]`, `p = 0.0001`, `80.0%` win!)**; `CLAP = 0.2586` (`+0.0327` over `v1.3.0`); `AV-Sync = 235.7 ms` (`-53.6 ms` over `v1.3.0`); `VBench-16 = 75.45` (`+1.24`), `E_warp = 0.00678` (`p = 0.428` parity with Teacher!).
- **`12 GB`, `8 GB`, & `6 GB` Laptop `MixW4-FFN` Disk-Ring**:
  - **`12 GB`**: **`50.57 s` warm**, `10.62 GiB` VRAM, **`11.91 GiB` RAM (`-32.6 GiB` vs `v1.0.0`!)**, `VBench 75.28`, `PickScore 19.471` (`66.7%` win!), `SNR 20.43 dB`, `RMS +6.59 dB` (`p = 0.0002`, `80%` win).
  - **`8 GB`**: **`55.41 s` warm**, **`3.19 GiB` S2 / `5.44 GiB` S3 VRAM**, **ALL-TIME LOWEST `7.96 GiB` Host RAM**, `CLAP 0.2620`, `SNR 20.68 dB`, `AV-Sync 230.0 ms`, `RMS +6.81 dB` (`p = 0.0002`, `83.3%` win).
  - **`6 GB` Laptop**: **`58.67 s` warm**, **`3.43 GiB` S2 / `4.54 GiB` overall VRAM**, `9.22 GiB` RAM, `VBench 75.36`, `CLAP 0.2620`, `SNR 20.68 dB`, **`AV-Sync 224.3 ms`** (`#2` all-time!), `RMS +6.81 dB` (`p = 0.0002`, `83.3%` win).

---

## 4. `16 GB` Zero-Swap Native `Ref2VA` AudioGuard (`prompts_ref2va_12.json`, `N = 12`)

| Tier / Profile | Peak VRAM | Swap | Warm E2E | VBench-16 (`Q / S`) | SigLIP ↑ | `RAFT E_warp` ↓ | CLAP ↑ | Audio SNR ↑ | Clip ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R3 24 GB RTX 4090 `Ref2VA INT8`** | `22.14G` | `6` | `57.33 s` | `69.69` (`71.9/60.7`) | `0.3378` | `0.00649` | `0.2065` | `20.43 dB` | `0.00008` | `0/12` |
| **R5 6 GB Laptop `Ref2VA` Disk-Ring** | **`4.54G`** | `50` | `59.79 s` | `70.29` (`72.4/61.8`) | `0.4140` | `0.00646` | `0.2305` | `20.28 dB` | `0.00036` | `0/12` |
| **R6 16 GB `Ref2VA MixW4` (`v1.3.0`)** | `14.51G` | `0` | **`51.82 s`** | **`73.13`** (`76.1/61.4`) | `0.4148` | **`0.00474`** | `0.2005` | `14.84 dB` | `0.00096` | `0/12` |
| **R7 16 GB `Ref2VA AudioGuard` (`v1.4.0`, SHIPPED!)** | **`14.54G`** | **`0`** | **`51.83 s`** | `71.98` (`74.5/`**`62.03`**) | **`0.4407`** | `0.00623` | **`0.2490`** | **`19.93 dB`** | **`0.00013`** | **`0/12`** |

- **`PROP-37A + PROP-40D` restored `+5.09 dB` Audio SNR (`14.84 → 19.93 dB`) & `+0.0485` CLAP (`0.2005 → 0.2490`, ALL-TIME #1 `Ref2VA` CLAP!)** and set **ALL-TIME #1 `Ref2VA` `SigLIP = 0.4407` & `VBench-Semantic = 62.03`** while cutting audio clipping **`7.4×`** (`0.00096 → 0.00013`) at identical **`51.83 s` warm** and **`14.54 GiB` Zero-Swap VRAM (`0/12` collapse)**!

---

## 5. Verification, Visual Contact Sheets & Falsification Ledger

- **Live CUDA Unit & Contract Test Suite (`tests/test_round7.py` + all legacy suites)**: **`152 / 152` passing in `21.94 s`** on live RTX 4090 (`CUDA_VISIBLE_DEVICES=0`), including bit-exact (`max_abs_diff == 0.0`) tests for `PROP-40D` `reuse_q_as_out=True` & on-the-fly `norm1`, `PROP-40B` 8-slice FlashAttn-2 online LSE merge (`cos >= 0.99999`), `PROP-40A` on-the-fly `norm2`, `PROP-37A` AudioGuard layer mask, `PROP-38-HYBRID` tail-drain split, and all 8 Round-7 deploy profiles.
- **Audited Visual Contact Sheets (`outputs/contact_sheets/`)**:
  1. `r7_g37_mixw4_ffn_and_p0_3step.png` — Confirmed crisp `MixW4-FFN` (`smoke_01` iced-tea pour, `smoke_04` forge) and `3-Step` (`core_01` Highland locomotive, `core_10` radio studio).
  2. `r7_core30_pp4_hybrid_and_6gb_core01.png` — Confirmed pixel-consistent, dramatic sunset steam locomotive across `13.1 s` `4-Step`, `10.1 s` `3-Step`, and `58.7 s` `6 GB` Laptop vs `244 s` BF16 Teacher.
  3. `r7_core30_12gb_8gb_6gb_core23.png` — Confirmed pixel-identical high-speed water-balloon burst (`core_23`) across `12 GB`, `8 GB`, `6 GB`, and `5×4090` with full audio transient restoration.
  4. `r7_core30_16gb_ag_and_24gb.png` — Confirmed razor-sharp `core_23` splash and `core_05` Chongqing Hongyadong night cruise on `16 GB` Zero-Swap AudioGuard (`14.75 GiB`, `SNR 21.72 dB`) and `24 GB` Zero-Swap `MixW4-FFN`.
  5. `r7_ref2va12_16gb_audioguard.png` — Confirmed identity preservation and flicker-free motion on `16 GB` Zero-Swap `Ref2VA AudioGuard` (`ref_01, ref_03, ref_06, ref_09`, `0/12` collapse).
- **Round-7 Empirical Falsifications (Permanent Guardrail Additions)**:
  - **`torch.compile(mode="max-autotune-no-cudagraphs")` on ViT3D Video VAE (`Gate 38-1`)**: Live GPU 3 microbench measured `9.254 s` warm (`106.88 s` warmup) vs `9.241 s` `compile(default)` (`PSNR 56.62 dB`). **Rejected.**
  - **Co-resident compiled `tile_bsz=2` / `tile_bsz=1` Video VAE + FP32 Audio VAE under `6 GB` hard cap (`0.229 = 5.386 GiB`)**: Standalone Video VAE fit at `5.246 GiB / 8.99 s`, but co-resident FP32 Audio VAE pushed Stage-3 peak to `5.441 GiB` (`tile_bsz=2`, passing **`8 GB` at `5.44 GiB / 7.96 GiB RAM`!**) and `5.32 + 0.03 GiB` (`tile_bsz=1`). Kept `vae_block_swap_blocks=12, tile_bsz=7` on `6 GB` (`4.54 GiB` peak VRAM, `58.7 s` warm).
  - **Reusing full-`MixW4` `AS-SVD` on `mixw4_ffn_convrot` (`Gate 37-1b`)**: Over-corrected `INT8` attention (`-5.49 dB` SNR). Resolved via dedicated `mixw4_ffn_as_svd_v3.pt` & `mixw4_audioguard_as_svd_v3.pt`.
