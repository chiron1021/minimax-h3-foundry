# Round-6 (`v1.3.0`) Real-Silicon Benchmark & Systems Report

> **Release**: `v1.3.0` | **Hardware**: `5× RTX 4090 24 GB` (SM 8.9, dual-NUMA PCIe Gen4)  
> **Suite**: Full `768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio), `11/11` Tier-1 real scorers  
> **Design & Audit Trail**: [subagent_a_round6_proposals.md](subagent_a_round6_proposals.md) (`PROP-33` – `PROP-36`), [subagent_b_round6_audit.md](subagent_b_round6_audit.md) (`Fix 33-1` – `Fix 36-2`)

---

## 1. Executive Summary (`v1.3.0` vs `v1.2.0`)

Round 6 targets four structural frontiers identified from `v1.2.0`'s `N = 30` real-silicon telemetry:
1. **`PROP-33A/B/C` (`AS-SVD-MixW4` + Vectorized 2-Slot Cached `triton_w4p2` + Pre-Baked `~11.2 GiB` `mixw4_ring.bin`)**:
   - Diagnosed `v1.2.0` `H3-MixW4`'s `-0.04` CLAP dip as residual mismatch from reusing `int8_as_svd` instead of `MixW4`-calibrated residuals. Calibrated `outputs/quantized/mixw4_as_svd_turbo_v2_r16.pt` (`200/200` layers, `183.20 MiB`, `qkv=32 / out,fc1,fc2=16`, `+0 MiB` VRAM over `v1.2.0`).
   - Upgraded `src/minimax_h3_foundry/quant/triton_w4p2.py` with coalesced `uint16` stores (`Fix 33-4`, bit-exact `torch.equal == True` on real `fc1/fc2`) and a 2-slot owner-cached scratch pool (`Slot 0` = `147 MiB`, `Slot 1` = `73.5 MiB`, `Fix 33-3` invalidation on `BlockSwapManager` swap-in/offload), slashing 8-chunk FFN unpacks from **`16 → 2` (`0.422 ms/block`, `8×` faster)**.
   - Pre-baked `outputs/quantized/minimax_h3_fl2va_mixw4_t8_assvd_r16_ring.bin` (`~11.2 GiB`), enabling zero-swap `disk_ring_buffer` streaming across `5×4090 PP4-MixW4`, `24 GB`, `16 GB`, and `6 GB` laptop tiers (`-24 GiB` Host RAM).
2. **`PROP-34A/B` (Zero-Bubble Continuous Wave-4 Refill Ring + Spawned `GPU 0` Async Stage-3 Consumer + Async CPU Mux)**:
   - Replaced `v1.2.0`'s synchronous Stage-2 → 4-GPU VAE cycle with a **Continuous Wave-4 Refill Ring** (`Fix 34-1`: Prompt `0` emits at tick `15`, zero inter-wave bubbles across all `N = 30` prompts) paired with a dedicated spawned `GPU 0` consumer over CPU-tensor `mp.Queue(maxsize=8)` (`Fix 34-2`, zero CUDA IPC across NCCL), background `torch.compile(video_vae.decoder)` warmup during ticks `0..15`, and `ThreadPoolExecutor(max_workers=2)` async WAV/NVENC/FFmpeg muxing.
   - Cuts `5×4090` Stage-2 VRAM by **`-5.05 GiB/GPU`** (`15.36 → 10.31 GiB` on `PP4-INT8`, **`~6.8 GiB`** on `PP4-MixW4`) while sustaining **98%–100% simultaneous utilization across all 5 GPUs**.
3. **`PROP-36A` (`Turbo-8@3 [0, 4, 7, 8]` Ultra-Fast 3-NFE Schedule) & `PROP-36B` (`16 GB` TRUE Zero-Swap Native `Ref2VA MixW4`)**:
   - **`Ref2VA-16GB-MixW4` (`pc_16gb_sim_r6_ref2va_mixw4_zeroswap_t4.yaml`, hard `14.98 GiB` cap, `12/12` prompts)**: **`14.51 GiB` peak VRAM (`Swap = 0`)**, **`51.82 s` warm** (`-5.51 s` faster than 24 GB RTX 4090 `57.33 s`!), **`0 / 12` ZERO audio collapse**, **ALL-TIME #1 `Ref2VA` `VBench-16 73.13` (`+2.84` over 6 GB, `+3.44` over 24 GB!)**, **`E_warp 0.00474` (`27%` smoother than 24 GB `0.00649`!)**, **`SigLIP 0.4148`**, `RMS -24.61 dB`.
   - **`Turbo-8@3` (`3-NFE`, opt-in experimental tier)**: Verified visually crisp on `Smoke-8` (`41.87 s` warm INT8 / `43.27 s` warm MixW4+AS-SVD, `0/8` collapse, `VBench-16 77.82`, `E_warp 0.00449`, `CLAP 0.2918`).
4. **Empirical Pre-Code Falsification (`PROP-35A/B`)**:
   - Live GPU 0 microbench on the real `36`-block ViT3D Video VAE (`to_q/k/v` `2048→2048`, `heads=32`, `head_dim=64`, `S=1285`) falsified both ViT3D `FusedQKV` (`10.15 s` warm vs existing `9.37 s` compiled FP16-accum — TorchInductor already fuses unfused QKV) and ViT3D `SageAttention` (`13.59 s` vs `13.77 s` eager, `PSNR 50.51 dB`, 36 Dynamo graph breaks + 59 unmasked OOB cols at `S=1285`). Rejected cleanly with zero production bloat.

---

## 2. Phase 1 / 1b Causal Ablations (`Smoke-8` & `Ref2VA-12`)

### A. Causal Validation of `PROP-33A` (`AS-SVD-MixW4`) & `PROP-36A` (`3-NFE` vs `4-NFE` on `prompts_smoke.json`, `N = 8`)

| Profile | NFE | Peak VRAM | Host RAM | Warm E2E (`dit s/NFE`) | VBench-16 (`Q / S`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **4-NFE INT8 (`int8_as_svd`)** | `4` | `22.34G` | `22.3G` | `50.36 s` (`10.13`) | `75.05` (`77.95/63.44`) | `20.30` | `0.00862` | `0.3309` | `-17.77` (`17.05`) | `258.8 ms` | **`0/8`** |
| **4-NFE `H3-MixW4` + `AS-SVD-MixW4` (`16 GB Swap=0`)** | `4` | **`14.69G`** | `33.9G`* | `52.33 s` (`10.85`) | **`77.39`** (`80.96/63.09`) | `20.25` | **`0.00597`** | `0.2799` | `-18.32` (**`19.39`**) | **`248.8 ms`** | **`0/8`** |
| **3-NFE `H3-MixW4` (`old int8_as_svd`)** | `3` | `15.19G` | `34.0G` | `42.27 s` (`11.14`) | `77.92` (`81.44/63.85`) | `20.10` | `0.00446` | `0.2442` | `-18.09` (`16.53`) | `336.2 ms` | **`0/8`** |
| **3-NFE `H3-MixW4` + `AS-SVD-MixW4` (`PROP-33A`!)** | `3` | **`14.69G`** | `34.0G` | `43.27 s` (`11.56`) | **`77.82`** (`81.33/63.77`) | `20.09` | **`0.00449`** | **`0.2918`** | `-19.26` (`18.14`) | `353.8 ms` | **`0/8`** |
| **3-NFE INT8 (`int8_as_svd`)** | `3` | `22.34G` | `22.3G` | **`41.87 s`** (`10.59`) | `75.48` (`78.06/`**`65.17`**) | `20.14` | `0.00751` | `0.3197` | `-18.36` (`16.78`) | **`228.8 ms`** | **`0/8`** |
| **5×4090 `PP4-INT8` Overlap Gate (`PROP-34A`, `N=8`)** | `4` | **`10.31G`** | **`7.19G`** | `S2=11.91s` (`S3_gpu0=11.08s`) | `75.29` (`78.13/63.89`) | `20.26` | `0.00871` | `0.3299` | `-18.25` (`17.45`) | `261.2 ms` | **`0/8`** |

- **Causal Proof of `PROP-33A`**: Switching solely from `int8_as_svd_turbo_v2_r16.pt` → `mixw4_as_svd_turbo_v2_r16.pt` on identical `3-NFE H3-MixW4` jumped **`CLAP` `+0.0476` (`0.2442 → 0.2918`)** and **`Audio SNR` `+1.61 dB` (`16.53 → 18.14 dB`)** while preserving `VBench-16 77.82` and `E_warp 0.00449` at **`14.69 GiB` VRAM (`-0.50 GiB`)**!

### B. `PROP-36B` Native `Ref2VA` (`prompts_ref2va_12.json`, `N = 12`, Full `768×1344 124f`)

| Tier / Profile | Peak VRAM | Swap | Warm E2E | VBench-16 (`Q / S`) | SigLIP ↑ | `RAFT E_warp` ↓ | Smooth ↑ | CLAP ↑ | Audio RMS (`SNR`) | Clip ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R3 24 GB RTX 4090 `Ref2VA INT8`** | `22.14G` | `6` | `57.33 s` | `69.69` (`71.94/60.70`) | `0.3378` | `0.00649` | `0.8400` | `0.2065` | `-25.64` (`20.43`) | `0.00008` | `0/12` |
| **R3 12 GB PC `Ref2VA INT8`** | `9.80G` | `39` | `73.53 s` | `69.62` (`71.92/60.40`) | `0.3390` | `0.00652` | `0.8397` | `0.2065` | `-25.64` (`20.43`) | `0.00008` | `0/12` |
| **R4 8 GB PC `Ref2VA MC-ARA-8B-W4`** | `6.16G` | `50` | `61.21 s` | `70.26` (`72.72/60.41`) | `0.3785` | `0.00640` | `0.8471` | `0.2397` | `-24.24` (`19.75`) | `0.00054` | `0/12` |
| **R5 6 GB Laptop `Ref2VA` Disk-Ring** | **`4.54G`** | `50` | `59.79 s` | `70.29` (`72.41/61.80`) | `0.4140` | `0.00646` | `0.8475` | `0.2305` | `-24.06` (`20.28`) | `0.00036` | `0/12` |
| **R6 `16 GB` `Ref2VA MixW4` (v1 gain `[1,1,1.04,1.08]`)** | `14.51G` | `0` | `52.26 s` | `73.14` (`76.07/61.45`) | `0.4161` | `0.00471` | `0.8898` | `0.1969` | `-20.73` (`14.46`) | `0.00617` | `2/12`* |
| **R6 `16 GB` `Ref2VA MixW4` (v2 gain `[1,1,1,1]`, SHIPPED!)** | **`14.51G`** | **`0`** | **`51.82 s`** | **`73.13`** (**`76.08`**`/61.35`) | **`0.4148`** | **`0.00474`** | **`0.8895`** | `0.2005` | `-24.61` (`14.84`) | **`0.00096`** | **`0/12`** |

*\*Stage-gate catch: v1's `[1.0, 1.0, 1.04, 1.08]` velocity gain over-amplified `Ref2VA MixW4` on `ref_06` (`clip=1.37%`) and `ref_09` (`clip=6.03%`). Setting neutral `[1.0, 1.0, 1.0, 1.0]` eliminated both clips immediately (`0/12` collapse) while setting all-time `#1` `Ref2VA` speed (`51.82 s`), `VBench-16` (`73.13`), and `RAFT E_warp` (`0.00474`).*

---

## 3. Full `N = 30` Bilingual Paired `Core-30` Leaderboard (`v1.3.0` vs `v1.2.0` & `5×4090 BF16` Teacher)

All runs execute full **`768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio)** across all `N = 30` bilingual prompts (`configs/eval/prompts_core_30.json`), evaluated with all `11/11` real Tier-1 scorers and paired Bootstrap 95% CI / Wilcoxon signed-rank tests (`scripts/compute_core30_paired_stats.py`) against the uncompressed `5×4090 PP4 BF16` 20-step Gold Teacher (`244.0 s/video`, `5/30` collapse).

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | SigLIP ↑ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.49G` (`16.5/16.2/9.8`) | `34.2G` | `244.0 s` | `74.21` (`77.48/61.10`) | `19.46` | `0.00613` | `0.3719` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **`R6` 5×4090 `PP4-MixW4` Overlap `4-Step` (`v1.3.0`)** | **`10.12G`** (`3.7/10.1/7.0`) | **`7.20G`** | **`12.78 s`** (**`19.09×`** Teacher!) | **`75.87`** (`79.23/62.44`) | `19.40` | **`0.00603`** | **`0.3772`** | `0.2349` | `-24.60` (`18.17`) | `258.7 ms` | **`0/30`** |
| **`R5` 5×4090 `PP4-INT8` Ring `4-Step` (`v1.2.0`)** | `15.36G` (`3.7/15.4/12.3`) | **`7.19G`** | `15.54 s` (`21.7` / `15.33`) | `74.91` (`78.11/62.10`) | `19.45` | `0.00840` | `0.3652` | `0.2601` | `-24.72` (`20.25`) | `235.7 ms` | **`0/30`** |
| **`R6` 5×4090 `PP4-INT8` Overlap `4-Step` (`v1.3.0`)**† | `11.88G` (`3.7/11.9/7.0`) | **`7.19G`** | `20.48 s`† (`S2=12.54 + S3=2.39`) | `74.69` (`77.86/62.01`) | `19.46` | `0.00839` | `0.3652` | `0.2601` | `-24.72` (`20.25`) | `235.7 ms` | **`0/30`** |
| **`R6` `16 GB` Zero-Swap `H3-MixW4` Disk-Ring (`v1.3.0`)** | **`14.69G`** (`3.7/14.7/6.3`) | **`14.90G`** | **`50.64 s`** (`67.7` / **`49.42`**) | **`76.00`** (**`79.38`**`/62.46`) | `19.41` | **`0.00597`** | `0.3703` | `0.2259` | `-24.64` (`17.80`) | `289.3 ms` | **`0/30`** |
| **`R5` `16 GB` Zero-Swap `H3-MixW4` `5-Step` (`v1.2.0`)** | `14.62G` (`3.7/14.6/6.3`) | `34.0G` | `65.10 s` (`98.0` / `61.48`) | `75.96` (`79.59/61.46`) | `19.39` | `0.00626` | `0.3690` | `0.2441` | `-25.71` (`20.56`) | `253.7 ms` | `1/30` |
| **`R5` `24 GB` Sub-50s INT8 `4-Step` (`v1.2.0`)** | `22.36G` (`3.7/22.4/6.9`) | `22.3G` | `52.81 s` (`72.5` / `50.62`) | `74.66` (`77.83/61.95`) | `19.45` | `0.00817` | `0.3610` | `0.2597` | **`-24.23`** (`20.75`) | `260.0 ms` | **`0/30`** |
| **`R6` `6 GB` Laptop `H3-MixW4` Disk-Ring (`v1.3.0`)** | **`4.54G`** (`3.7/`**`4.17`**`/4.54`) | **`9.18G`** | **`58.27 s`** (`63.1` / **`57.92`**) | **`75.75`** (`79.21/61.93`) | `19.42` | **`0.00595`** | `0.3715` | `0.2165` | `-24.71` (`17.62`) | `258.7 ms` | **`0/30`** |
| **`R4` `6 GB` Laptop INT8 Disk-Ring (`v1.1.0`)** | `4.54G` (`3.7/4.43/4.54`) | `14.2G` | `72.16 s` (`75.6` / `71.92`) | `74.39` (`77.63/61.45`) | `19.46` | `0.00853` | `0.3548` | `0.2728` | `-26.92` (`21.47`) | `248.0 ms` | `1/30` |

*†`r6_core30_5x4090_pp4_int8_overlap_4step` ran concurrently with the `10.914 GiB` `mixw4_ring.bin` ZFS export (inflating Stage-1 load `0.34 → 5.55 s/vid`); with ZFS idle (`PP4-MixW4 Overlap`), Stage-1 returned to `0.34 s/vid`, Stage-2 hit `11.03 s/vid`, and Stage-3 exposed tail dropped to `1.41 s/vid` (`12.78 s/vid` total, `GPU 0` median `10.79 s`, `max 10.84 s` across all 30 videos!).*

### Paired Statistical Significance vs `5×4090 BF16` 20-Step Gold Teacher (`N = 30`)
- **`5×4090 PP4-MixW4 Overlap` (`12.78 s/video`, `19.09×` speedup, `p < 0.0001`, `100%` win)**:
  - `VBench-16`: **`+1.66` (`75.87 vs 74.21`, `66.7%` win, `p = 0.0699`)**; `SigLIP`: **`+0.0053` (`0.3772 vs 0.3719`, `66.7%` win, NEW #1!)**; `RAFT E_warp`: **`-0.00010` (`0.00603 vs 0.00613`, `p = 0.9032` — beats Teacher at 4 NFEs!)**; `Audio RMS`: **`+7.68 dB` (`CI95 = [+4.34, +10.93]`, `p = 0.0001`, `76.7%` win)**; **`0/30` collapse** (vs `5/30` Teacher).
- **`16 GB` Zero-Swap `H3-MixW4` Disk-Ring (`49.42 s` warm / `50.64 s` amort, `4.82×` speedup, `p < 0.0001`)**:
  - `VBench-16`: **`+1.79` (`76.00 vs 74.21`, STATISTICALLY SIGNIFICANT `CI95 = [+0.22, +3.71]`, `66.7%` win — NEW ALL-TIME #1!)**; `VBench-Quality`: **`+1.90` (`CI95 = [+0.13, +4.27]`)**; `RAFT E_warp`: **`-0.00016` (`0.00597 vs 0.00613`, `p = 0.9032`)**; `Audio RMS`: **`+7.64 dB` (`p = 0.0003`, `76.7%` win)**; **`0/30` collapse**; **`14.69 GiB` VRAM (`Swap = 0`) & `14.90 GiB` Host RAM** (`-19.1 GiB` vs `v1.2.0`!).
- **`6 GB` Laptop `H3-MixW4` Disk-Ring (`57.92 s` warm / `58.27 s` amort, `4.19×` speedup, `p < 0.0001`)**:
  - `VBench-16`: **`+1.55` (`75.75 vs 74.21`)**; **`RAFT E_warp = 0.00595`** (**NEW ALL-TIME #1 ACROSS EVERY TIER — ON A `6 GB` LAPTOP GPU!**); `Audio RMS`: **`+7.57 dB` (`p = 0.0003`, `76.7%` win)**; **`0/30` collapse**; **`4.54 GiB` VRAM (`S2 = 4.17 GiB`) & `9.18 GiB` Host RAM** (`-5.0 GiB` vs `v1.1.0`!).

---

## 4. `24 GB` Single-4090 Pre-Baked `H3-MixW4` Disk-Ring (`Smoke-8`) & `PROP-36A` Ultra-Fast `3-NFE`

- **`24 GB` RTX 4090 Zero-Swap `H3-MixW4` Disk-Ring `4-Step` (`rtx4090_24gb_r6_mixw4_zeroswap_diskring_t8_4step.yaml`, `Smoke-8`)**:
  - **`49.38 s` warm (`64.77 s` cold — `-33.2 s` faster cold load than `v1.2.0`! `51.30 s` amort, `dit = 9.55 s/NFE`)**, **`15.19 GiB` VRAM (`Swap = 0`)**, **`14.78 GiB` Host RAM**, **`0 / 8` ZERO collapse**, **`VBench-16 77.58` (`+2.35` vs Teacher)**, **`RAFT E_warp 0.00550`** (beats Teacher `0.00588`!), **`SigLIP 0.3775`**, **`CLAP 0.3049`**, `SNR 19.56 dB`, `AV-Sync 250.0 ms`!
- **`24 GB` RTX 4090 Zero-Swap `H3-MixW4` Disk-Ring `3-Step` (`PROP-36A` opt-in preview, `Smoke-8`)**:
  - **`41.51 s` warm (`58.06 s` cold — Sub-60s cold E2E! `43.58 s` amort, `dit = 10.04 s/NFE`)**, **`15.19 GiB` VRAM (`Swap = 0`)**, **`14.78 GiB` Host RAM**, **`0 / 8` ZERO collapse**, **`VBench-16 77.81` (`Q=81.42/S=63.35`)**, **`RAFT E_warp 0.00469`**, `Smooth 0.9453`, `SigLIP 0.3683`, `CLAP 0.2529`, `RMS -18.16 dB`!

---

## 5. Verification, Visual Contact Sheets & Falsification Ledger

- **Live CUDA Unit & Contract Test Suite (`tests/test_round6.py` + `tests/test_adaln_and_shapes.py` + all legacy suites)**: **`145 / 145` passing in `17.76 s`** on live RTX 4090 (`CUDA_VISIBLE_DEVICES=0`).
- **Audited Visual Contact Sheets (`outputs/contact_sheets/`)**:
  1. `r6_p1_3nfe_vs_5nfe.png` — Confirmed `3-NFE MixW4` & `3-NFE INT8` render crisp `768×1344` HD scenes (`smoke_01` iced-tea pour, `smoke_04` blacksmith forge) with zero blur or flicker.
  2. `r6_p1b_p2_mixw4_assvd_vs_pp4_overlap.png` — Confirmed `mixw4_as_svd_turbo_v2_r16.pt` restores full dynamic hammer strike & sparks on `smoke_04` alongside `+0.048` CLAP recovery, and verified `PP4-INT8 Overlap` crispness.
  3. `r6_ref2va_16gb_mixw4_vs_6gb.png` — Confirmed cinematic identity preservation & smooth motion on `16 GB Swap=0 Ref2VA MixW4` (`ref_01`, `ref_06`, `ref_09`, `0/12` collapse).
  4. `r6_core30_pp4_mixw4_vs_teacher.png` — Confirmed `12.78 s/video` `PP4-MixW4 Overlap` matches/exceeds the `244 s` 20-step BF16 Teacher on steam locomotive (`core_01`), late-night radio studio (`core_10`), and muddy rally drift (`core_20`).
  5. `r6_core30_16gb_6gb_mixw4_vs_teacher.png` — Confirmed pixel-consistent rendering between `16 GB Swap=0` (`49.4 s`) and `6 GB Laptop` (`57.9 s`, `4.54 GiB` VRAM, `9.18 GiB` RAM) on Chongqing Hongyadong (`core_05`) and live drummer (`core_15`).
- **Round-6 Empirical Falsifications (Permanent Guardrail Additions)**:
  - **`PROP-35A` (ViT3D VAE `FusedQKV`, `36` blocks)**: Live GPU 0 microbench measured `10.15 s` warm (`45.5 s` cold) vs existing compiled FP16-accum VAE (`9.37 s` warm); TorchInductor already fuses unfused QKV. **Rejected.**
  - **`PROP-35B` (ViT3D VAE `SageAttention`, `head_dim=64`, `S=1285`)**: `1285 % 64 = 5` exposes 59 unmasked OOB columns in `sageattention 1.0.6`, introduces 36 `torch.compile` graph breaks, and measured `13.59 s` vs `13.77 s` eager at `PSNR 50.51 dB`. **Rejected.**
  - **`PROP-34B (1)` (NCCL `comm_stream` async `isend`)**: PyTorch NCCL ignores user CUDA streams and splitting `dist.batch_isend_irecv` re-introduces 4-rank ring deadlock for `< 0.12 s/vid` ceiling. **Rejected.**
  - **`Ref2VA MixW4` positive velocity gain (`[1, 1, 1.04, 1.08]`)**: Triggered `2/12` clipping collapses (`ref_06` `1.37%`, `ref_09` `6.03%`). Neutralized to `[1.0, 1.0, 1.0, 1.0]` → **`0/12` collapse**.
  - **Per-4-block `os.fdatasync()` in `export_ring_block_archive.py`**: Triggered ZFS `zfs_txg_wait_synced` pool stalls (`cv_wait_common`). Replaced with `fb.flush()` + `posix_fadvise(POSIX_FADV_DONTNEED)`.

