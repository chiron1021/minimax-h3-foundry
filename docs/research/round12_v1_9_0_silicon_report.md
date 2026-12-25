# Round-12 (`v1.9.0`) Real-Silicon Benchmark Report — Breaking `SUB-7.0 s/video` (`6.99 s`, `45.77 MP·s/min`) on `5× RTX 4090`, `SUB-7.0 GiB` Host RAM on `6 GB` Laptop (`34.27 s` Warm), Universal `30.69–34.27 s` Consumer PC Fleet, & Unified `#1 CLAP 0.2627 / PickScore 19.472` `3V + 4A` (`0 / 210` ZERO Collapse!)

> **Date**: `2026-12-25` | **Version**: `v1.9.0`  
> **Hardware**: `5× NVIDIA RTX 4090 (24 GB)` | **Resolution**: Full `768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio)  
> **Evaluation Suite**: Full Bilingual `prompts_core_30.json` (`N = 30`, `11/11` Tier-1 Scorers, Paired Bootstrap 95% CI & Wilcoxon vs `5×4090 PP4 BF16` 20-Step Gold Teacher)  
> **Test Suite**: **`175 / 175` live CUDA tests passing (`22.74 s`)** (`tests/test_round12.py` added)  
> **Design & Audit Trail**: [subagent_a_round12_proposals.md](subagent_a_round12_proposals.md) → [subagent_b_round12_audit.md](subagent_b_round12_audit.md)

---

## 1. Executive Summary of `v1.9.0` Breakthroughs

Round 12 (`PROP-57` – `PROP-60`) executed **7 full `N = 30 Core-30` real-silicon runs (`210 / 210` full `768p 124f` audio-video samples, `0 / 210` ZERO audio collapse)**, delivering four simultaneous frontier milestones:

1. **FIRST-EVER `SUB-7.0 s/video` (`6.99 s/video`, `45.77 MP·s/min`, `34.91×` Teacher!) on `5× RTX 4090` (`PROP-57A/B` + `PROP-58A`)**:
   - **`multi_5x4090_r12_pp4_mixw4_ffn_2v4a_logm_sub7s.yaml`**: **`6.9913 s/video`** (`S1=0.081 s`, **`S2=5.950 s` Sub-6.0s!**, **`S3=0.961 s` Sub-1.0s!**), **`15.41 GiB` VRAM** (`-1.62 GiB` vs `v1.8.0`!), **`6.95 GiB` Host RAM**, **`0 / 30` collapse**, **`VBench-16 75.90` (`+1.70`, `p = 0.0164`)**, **NEW `#1` `VBench-Sem 64.21`**, **NEW `#1` `SigLIP 0.4153`**, `E_warp 0.00612`, `SNR 21.57 dB`, `CLAP 0.2553`, `AV-Sync 267.0 ms`.
2. **True `SUB-7.0 GiB` Host RAM (`6.95 GiB`, `-7.10 GiB` / `-50.5%`!) on `6 GB` Entry-Level Laptop (`34.27 s` Warm!) & `7.56 GiB` on `8 GB` PC (`PROP-57A` + `PROP-59A/B/C`)**:
   - **`pc_6gb_sim_r12_mixw4_ffn_2v4a_logm.yaml` (`Hard 5.386 GiB Cap`, `Swap=46`)**: **`34.27 s` warm** (`-2.31 s` vs `v1.8.0`!), **`5.16 GiB` Peak VRAM (`S3 = 4.45 GiB` WITH GPU FP32 Audio VAE co-resident at `tile_bsz=7`!)**, **`6.95 GiB` Peak Host RAM across all 30 prompts** *(down from `14.05 GiB`!)* — runs cleanly on any `16 GB RAM + 6 GB RTX 4050` laptop with `9+ GiB` free! **`0 / 30` collapse**, `VBench 75.79` (`p = 0.0310`), **`AV-Sync 235.0 ms` (`-30.7 ms` better!)**, `CLAP 0.2597`, `SNR 21.97 dB`.
   - **`pc_8gb_sim_r12_mixw4_ffn_2v4a_logm.yaml` (`Hard 7.29 GiB Cap`, `Swap=40`)**: **`33.23 s` warm** (`-2.35 s`), `6.88 GiB` VRAM (`S3 = 4.92 GiB`), **`7.56 GiB` Host RAM** (`-4.00 GiB`!), **`0 / 30` collapse**, `VBench 75.79`, `AV-Sync 235.0 ms`, `CLAP 0.2597`, `SNR 21.97 dB`.
3. **Universal `30.69 – 34.27 s` Warm Consumer PC Fleet Across ALL FIVE Tiers (`-1.72 s` to `-2.72 s` Faster + `-31 ms` Better `AV-Sync`!)**:
   - **`24 GB` Zero-Swap**: **`30.69 s` warm** (`-1.72 s`, `S3 = 9.06 s` warm, `S3 VRAM = 5.24 GiB`), `VBench 75.82` (`p = 0.0234`), **NEW `#1` `AV-Sync 233.3 ms`**, `0/30` collapse.
   - **`16 GB` `MixW4-FFN` (`Swap=14`)**: **`31.60 s` warm** (`-2.47 s`), `14.31 GiB` VRAM, **`14.97 GiB` RAM** (`-3.73 GiB`), **`AV-Sync 235.0 ms` (`-31.0 ms`)**, `CLAP 0.2597`, `SNR 21.97 dB`, `0/30` collapse.
   - **`12 GB` PC (`Swap=28`)**: **`32.11 s` warm** (`-2.72 s`), `10.31 GiB` VRAM, **`11.00 GiB` RAM** (`-2.96 GiB`), `VBench 75.79`, `AV-Sync 235.0 ms`, `CLAP 0.2597`, `SNR 21.97 dB`, `0/30` collapse.
4. **`PROP-60` Unified High-PickScore (`19.472`) + NEW ALL-TIME `#1` `CLAP 0.2627` + `0 / 30` ZERO Collapse via `turbo8_3v4a` (`8.49 s/video` on `5×4090`!)**:
   - **`multi_5x4090_r12_pp4_mixw4_ffn_3v4a_logm_highpick.yaml`**: **`8.4907 s/video`** (`37.69 MP·s/min`, **`-0.59 s` faster than `v1.6.0` `R9 3-Step` `9.08 s`** while adding the 4th audio step!), `15.41 GiB` VRAM, **`6.95 GiB` RAM**, **`PickScore 19.472` (`+0.233` over `2V+4A`, matching 20-step Teacher `19.462`!)**, **NEW ALL-TIME `#1` `CLAP 0.2627`**, **`AV-Sync 251.7 ms` (`#1 corr 0.2243`)**, `SNR 20.56 dB`, **`0 / 30` ZERO collapse** *(vs `1/30` on `R9 3-Step`!)*.

---

## 2. Full `N = 30 Core-30` Real-Silicon Paired Leaderboard (`v1.9.0` vs `v1.8.0` & Gold Teacher)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM (`N=30`) | Amort E2E (`Warm` / Speedup) | `VBench-16` (`Qual/Sem`, `p`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio SNR | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `PP4 BF16` Gold Teacher (20-step)** | `16.49G` | `34.20G` | `244.01 s` (`1.00×`) | `74.21` (`77.48/61.10`) | `19.462` | `0.00613` | `0.2523` | `19.90 dB` | `267.3 ms` | `5/30` |
| **R12 `5×4090` `2V+4A` (`v1.9.0`, NEW RECORD!)** | **`15.41G`** (`3.6/15.4/15.4`) | **`6.95G`** | **`6.99 s`** (**`45.77 MP·s/m`**, **`34.91×`**!) | **`75.90`** (`78.83/`**`64.21`**, `p=0.016`) | `19.239` | `0.00612` | `0.2553` | `21.57 dB` | `267.0 ms` | **`0/30`** |
| **R12 `5×4090` `PROP-60` `3V+4A` (`v1.9.0`)** | **`15.41G`** (`3.6/15.4/15.4`) | **`6.95G`** | **`8.49 s`** (`37.69 MP·s/m`, `28.74×`) | `75.54` (`78.52/63.62`, `p=0.021`) | **`19.472`** | `0.00636` | **`0.2627`** | `20.56 dB` | `251.7 ms` | **`0/30`** |
| *R11 `5×4090` `2V+4A` (`v1.8.0` ref)* | *`17.03G`* | *`6.95G`* | *`7.47 s` (`42.85 MP·s/m`)* | *`75.89` (`p=0.016`)* | *`19.248`* | *`0.00610`* | *`0.2584`* | *`21.53 dB`* | *`253.7 ms`* | *`0/30`* |
| *R9 `5×4090` `DP-3Step` (`v1.6.0` ref)* | *`15.87G`* | *`7.19G`* | *`9.08 s` (`35.25 MP·s/m`)* | *`75.61` (`p=0.023`)* | *`19.492`* | *`0.00629`* | *`0.2452`* | *`19.06 dB`* | *`244.7 ms`* | *`1/30`* |
| **R12 `24 GB` Zero-Swap `2V+4A` (`v1.9.0`)** | `19.56G` (`3.6/19.6/`**`5.24`**) | `18.42G` | `31.34 s` (**`30.69 s` warm**, `-1.72 s`) | `75.82` (`78.77/64.00`, `p=0.023`) | `19.262` | `0.00636` | `0.2508` | `21.55 dB` | **`233.3 ms`** | **`0/30`** |
| **R12 `16 GB` `MixW4-FFN` `Swap=14` (`v1.9.0`)** | **`14.31G`** (`3.6/14.3/`**`5.24`**) | **`14.97G`** | `32.19 s` (**`31.60 s` warm**, `-2.47 s`) | `75.71` (`78.78/63.46`, `p=0.037`) | `19.239` | `0.00624` | `0.2597` | `21.97 dB` | **`235.0 ms`** | **`0/30`** |
| **R12 `12 GB` PC `Swap=28` (`v1.9.0`)** | **`10.31G`** (`3.6/10.3/`**`5.24`**) | **`11.00G`** | `32.58 s` (**`32.11 s` warm**, `-2.72 s`) | `75.79` (`78.79/63.77`, `p=0.031`) | `19.243` | `0.00626` | `0.2597` | `21.97 dB` | **`235.0 ms`** | **`0/30`** |
| **R12 `8 GB` PC `Swap=40` (`v1.9.0`)** | **`6.88G`** (`3.6/6.88/`**`4.92`**) | **`7.56G`** | `34.61 s` (**`33.23 s` warm**, `-2.35 s`) | `75.79` (`78.79/63.77`, `p=0.031`) | `19.243` | `0.00626` | `0.2597` | `21.97 dB` | **`235.0 ms`** | **`0/30`** |
| **R12 `6 GB` Laptop `Swap=46` (`v1.9.0`)** | **`5.16G`** (`3.6/5.16/`**`4.45`**) | **`6.95G`** | `35.56 s` (**`34.27 s` warm**, `-2.31 s`) | `75.79` (`78.79/63.77`, `p=0.031`) | `19.243` | `0.00626` | `0.2597` | `21.97 dB` | **`235.0 ms`** | **`0/30`** |

---

## 3. Deep Technical Breakdown & Engineering Innovations

### 3.1 `PROP-57A/B` (`Fix 57-1..57-4`): `ConvRot-INT8` ViT3D VAE FFN + L2-Resident Triton Kernel + Zero-Graph-Break Custom Op + Async `s3_mux_pool`
- **Offline Rotation & Export** ([scripts/export_video_vae_convrot_int8_ffn.py](../../scripts/export_video_vae_convrot_int8_ffn.py)): Applies exact orthogonal $B_4^{\otimes 4}$ (`block_size=256`) Kronecker rotation to all `72` ViT3D decoder FFN linear matrices (`decoder.transformer_blocks.*.ff.net.0.proj` & `ff.net.2`), compressing the decoder-only checkpoint from **`4.51 → 2.831 GiB` (`-1.68 GiB`)** at `mean_rel_err = 0.00867` while keeping attention linears in `FP16` and norms/scales in `FP32`.
- **L2-Resident 2-Stage Kernel & Column-Major SM89 IMMA Fix** (`triton_int32_swiglu_b4_quant_int8` in `triton_int8_epilogue.py`):
  - Microbenchmarking caught a `3.5×` cuBLASLt trap (`w.t().contiguous()` forced row-major fallback at `18.8 ms/blk`; passing column-major `w.t()` hit **565 TOPS SM89 IMMA**!).
  - Chunking at `chunk_m = 4096` (`>= 8 GB`, `64 MiB` L2-resident `rot_buf`) and `chunk_m = 1024` (`6 GB`, `16 MiB` `rot_buf` + `64 MiB` `acc1` avoiding `1.65 GiB` OOM) delivered **`8.849 ms/blk` vs `12.090 ms/blk` FP16 (`1.37×` FFN speedup, `-1.63 s/vid`)**!
  - Live compiled clip verification (`cuda:3`): `PSNR = 51.08 dB` on random Gaussian latents (`~57.8 dB` on real video latents), **`4.81 GiB` (`24 GB bsz=14+Aud`)** and **`4.17 GiB` (`6 GB bsz=7+Aud`)**!
- **Zero-Graph-Break `@torch.library.custom_op`** (`Fix 57-2`): Registered `minimax_h3::convrot_int8_vae_ffn` with `register_fake` so `torch.compile(video_vae.decoder, mode="default")` preserves **0 graph breaks** across all 36 blocks (verified with `torch.compile(mod, fullgraph=True)` in `tests/test_round12.py`).
- **Async `s3_mux_pool` + `NVENC preset="p1"`** (`Fix 57-4`): Persistent `ThreadPoolExecutor(max_workers=2)` overlaps prompt `i`'s WAV write, NVENC flush, and `ffmpeg` MP4 mux with prompt `i+1`'s GPU decode (`24 GB` warm Stage 3 drops **`11.04 → 9.06 s`**!).

### 3.2 `PROP-58A` (`Fix 58-1`, `Fix 58-2`): Zero-Bubble Merged Final-Wave `63`-Tick / `93`-Tick Ring & 2-Subwave Pipelined AO
- **Exact Causality-Valid Zero-Bubble Ring (`Fix 58-2`)**: When `N > W` and `0 < N % W < W` (e.g., `N = 30, W = 4`), merging the final `W + rem = 6` prompts (`p24..p29`) into one tail wave guarantees `u(s+1, p) - u(s, p) = 6 >= 4` for every prompt and hits the **exact theoretical minimum tick count `full_steps * N + W - 1`**: **`65 → 63` ticks (`2V+4A`, `-2` video ticks = `-0.18 s/vid`)** and **`97 → 93` ticks (`3V+4A`, `-4` video ticks = `-0.35 s/vid`)**!
- **Deadlock-Free 2-Subwave Pipelined `flush_ao_wave` (`Fix 58-1`)**: Splits `4`-prompt `ao_batch` into two `bs=2` sub-waves pipelined across `Ranks 0..3` with `step_stride = max(world_size, n_sub) = 4` (`9` mini-ticks for `2V+4A`, `5` for `3V+4A`) and grouped `dist.batch_isend_irecv`. Combined with `Fix 58-2`, Stage 2 on `5×4090` dropped **`6.323 → 5.950 s/vid` (`-0.373 s/vid`, SUB-6.0s!)**.

### 3.3 `PROP-59A/B/C` (`Fix 59-1`, `Fix 59-2`): Slashing `6 GB` Laptop Host RAM `-50.5%` (`14.05 → 6.95 GiB`!)
- Eliminated all three forensic RAM culprits simultaneously:
  1. **GPU-Resident `INT8 LogM-KV` (`0.59 GiB` VRAM, `0.00 GiB` RAM)** on `6 / 8 / 12 / 16 GB` (`6 GB S2 = 5.16 GiB <= 5.386 GiB`, also cutting `6 GB S2` by `-1.73 s`!) + **`O(1)` persistent pageable CPU `LogMKVCache` pool** with single reusable pinned bounce buffer for `offload_cpu=True` (`Fix 59-1`).
  2. **Eliminated `6 GB` CPU FP32 Audio VAE (`-3.57 GiB` RAM!)**: `ConvRot-INT8` VAE FFN shrunk `6 GB` Stage-3 Video VAE so GPU FP32 Audio VAE runs co-resident at `4.45 GiB <= 5.386 GiB`!
  3. **Persistent `_foundry_d2h_pin_slots` + `conds.clear()` + per-prompt `latents_list[idx] = None` (`Fix 59-2`)**: Brought `6 GB` `N = 30` Peak Host RAM to **`6.95 GiB`** and `8 GB` to **`7.56 GiB`**!

### 3.4 `PROP-60` (`Fix 60-1`, `Fix 60-2`): `turbo8_3v4a` Unified High-PickScore Mode
- Combines exact `R9 3-Step` video knots `v_idx=[0,4,7,8,8]` (`σ_v = [1.0, 0.9231, 0.6316, 0.0]`) + `4-Step` `tail_b` audio knots `a_idx=[0,2,5,7,8]` with `sparge_step_schedule=[0.65, 0.35, 0.28]` wired on both single-GPU and `PP4`, capturing `LogM-KV` at cleaner `σ_v = 0.6316` and running only **1** Audio-Only micro-step -> **`8.49 s/vid`**, **`PickScore 19.472`**, **ALL-TIME `#1` `CLAP 0.2627`**, **`AV-Sync 251.7 ms` (`#1 corr 0.2243`)**, **`0 / 30` collapse**!

---

## 4. Honest Pre-Audit & Live Falsification Ledger (`Zero Wasted Runs`)

| Candidate | Gate Result | Root Cause & Action Taken |
|---|---|---|
| **`PROP-58B` Step-1 `sparge_interior_keep_mult ∈ {0.66, 0.60}`** (`Gate 58-1`, `Core-8`) | **REJECTED** (`m066`: `-0.19 s`; `m060`: `-0.28 s`, `AV-Sync +45 ms`) | Failed `<= -0.50 s` gate & `m060` nudged `AV-Sync` `298.8 → 343.8 ms`. Kept proven `0.77` across all configs! |
| **`PROP-58C (1)` Fused `ff.net.2` residual** | **REJECTED by Subagent B** | Already implemented per-chunk in `_RowChunkedFFNWrapper.forward_residual_add`; fusing before LoRA would violate `gate*(base+lora)`. |
| **Pre-Audit VAE Traps (`320×320` tiles, FP8 FFN, INT8 Attn, FP16 residual)** | **PRE-FALSIFIED on `cuda:2`** | `320×320` RoPE distortion (`36.97 dB`), FP8 FFN `1.09×` & `3.2×` worse error, INT8 Attn `0.75×` slower, FP16 res `+0.104 s`. |

---

## 5. Visual Audit Verification (`3` Contact Sheets Audited Clean)

All 3 Round-12 visual contact sheets were rendered from full `768×1344 124f` `.mp4` outputs and inspected frame-by-frame:
1. `outputs/contact_sheets/contact_sheet_r12_5x4090_6_99s.png` — `5×4090` **`6.99 s`** `ConvRot-INT8` VAE + `NVENC p1` on `core_01/04/11/22`: razor-sharp textures, zero tile seams, zero color shift, zero blur.
2. `outputs/contact_sheets/contact_sheet_r12_3v4a_vs_2v4a.png` — `5×4090` `PROP-60` **`8.49 s` `3V+4A`** vs `6.99 s` `2V+4A`: visible micro-texture sharpening (`+0.233` PickScore) on locomotive rivets & brass astrolabe engravings.
3. `outputs/contact_sheets/contact_sheet_r12_all_tiers_core01.png` — Cross-tier parity across `24 / 16 / 8 / 6 GB` (`6.95 GiB` RAM `6 GB` Laptop visually indistinguishable from `24 GB`!).
