# Round-11 (`v1.8.0`) Real-Silicon Breakthrough Report — `7.47 s` (`42.85 MP·s/min`) `5×4090`, `25.9 GiB/s` `PROP-55A` 8-Slice `preadv` + GPU Slabs, Universal `0 / 180` ZERO-Collapse `2V + 4A` Fleet (`6 GB` Laptop `36.58 s`!), & Native `Ref2VA` `LogM-KV`

> **Version**: `v1.8.0` | **Date**: `2026-12-25` | **Hardware**: `5× RTX 4090 (24 GB)`  
> **Suite**: Full `N = 30` Bilingual Paired `Core-30` (`768×1344`, `124 frames @ 24 fps`, `11/11` Tier-1 Scorers) + Full `N = 12` Native `Ref2VA-12` + `Smoke-8` Causal Gates  
> **Regression Tests**: **`171 / 171` live CUDA tests passing (`21.56 s`)** (`tests/test_round11.py` added)

---

## 1. Executive Summary & `v1.8.0` Headline Breakthroughs

Round 11 (`PROP-53` – `PROP-56`) closed EVERY remaining systems, I/O, and audio-quality gap from `v1.7.0`, achieving **100% unified `0 / 30` ZERO-collapse FULL `2V + 4A` serving across ALL SIX hardware tiers (`180 / 180` `Core-30` videos — zero audio failures anywhere!)** while setting new all-time speed, RAM, and audio-fidelity records:

1. **NEW ALL-TIME `5× RTX 4090` WORLD RECORD — `7.47 s/video` (`42.85 MP·s/min`, `32.68×` BF16 Teacher, `6.95 GiB` Host RAM, `0 / 30` ZERO Collapse!)**:
   - **`PROP-53B` (Unified `GPU 0` Overlapped Stage-1→Stage-3 Worker, `Fix 51-2`)**: Spawns ONE persistent `GPU 0` worker at `t = 0` that encodes all `30` `MC-ARA-8B-W4` prompts concurrently while `GPUs 1..4` load their `ring.bin` shards + co-resident compiled DP Tail-Drain VAEs (`~9 s`), asserts `< 512 MiB` VRAM after unload, and immediately warms `GPU 0`'s Video VAE — slashing exposed Stage-1 **`0.34 → 0.035 s/video` (`-89.6%`!!)**!
   - **`PROP-53A` (Wave-Packed `bs = 4` `BF16 LogM-KV` Audio Micro-Steps + Grouped `batch_isend_irecv`)**: Packs each 4-prompt wave (`[Text_0..3 | Aud_0..3]`, `~1,920` rows) into ONE contiguous forward pass per audio step (sharing one read of the 50 DiT blocks, `4×` fewer W4P2 unpacks, and zero-dequant exact `BF16` `LogM-KV`), cutting `S2 6.43 → 6.32 s/vid` while improving **`CLAP 0.2578 → 0.2584`** and **`AV-Sync 258.3 → 253.7 ms`** (`VBench-16 75.89`, `p = 0.0155`, **#1 `Sem 63.97`**, **#1 `SigLIP 0.4131`**, **`E_warp 0.00610`** beating 20-step Teacher, **`6.95 GiB` Host RAM**!).
2. **`PROP-55A` (`25.89 GiB/s` 8-Slice Intra-Block Parallel `os.preadv` + Persistent 2-Slot GPU Byte Slabs — `13.1×` Disk-Ring I/O Speedup at `0 MiB` Extra RAM!)**:
   - Live ZFS profiling revealed single-threaded `os.preadv` with `POSIX_FADV_DONTNEED` was throttled to **`1.98 GiB/s` (`5.93 s / 50 blocks`)**. Splitting each `240–290 MiB` block into **`8` concurrent 4 KiB-aligned `os.preadv` slices** directly into the existing 2-slot pinned ring buffer jumped throughput **`13.1×` to `25.89 GiB/s` (`0.453 s / 50 blocks`)** with **`+0.00 MiB` extra Host RAM**!
   - Combined with **2 persistent GPU byte slabs (`_gpu_ring_slots`)** replacing `20 × 50 = 1,000` per-tensor `cudaMalloc`/H2D calls with **1 contiguous DMA copy/block**, ALL `BlockSwap` consumer PC tiers (`16 / 12 / 8 / 6 GB`) simultaneously got **FASTER** and upgraded to **FULL `2V + 4A` (`BF16` CPU-pinned `LogM-KV`) with `0 / 30` ZERO collapse**:
   - **`6 GB` Entry-Level Laptop (`Hard 5.386 GiB Cap`, `Swap = 46`)**: **`36.58 s` warm** (**`-0.52 s` FASTER than `v1.7.0`'s `2V+3A` `37.10 s` while running a FULL 4th audio step!!** `-11.4 s` vs `v1.5.0`, `-22.1 s` vs `v1.3.0`), **`5.24 GiB` VRAM (`S2 = 4.57 GiB`)**, **`0 / 30` ZERO collapse** *(was `1/30`!)*, **`CLAP 0.2602` (`+0.0369` jump!!)**, **`Audio SNR 21.97 dB` (`+3.12 dB` jump!!)**, `VBench-16 75.70` (`p = 0.0310`)!
   - **`8 GB` Consumer PC (`Hard 7.29 GiB Cap`, `Swap = 40`)**: **`35.58 s` warm** (`-0.87 s` faster than `v1.7.0`'s `2V+3A` `36.45 s` while adding the 4th audio step!), **`6.29 GiB` VRAM**, **`0 / 30` ZERO collapse** *(was `1/30`!)*, **NEW #1 `2V+4A` `CLAP 0.2607` (`+0.0372` jump!!)**, **`SNR 21.97 dB` (`+3.12 dB`!!)**, `VBench-16 75.68` (`p = 0.0364`)!
   - **`12 GB` Consumer PC (`Hard 11.29 GiB Cap`, `Swap = 26`)**: **`34.83 s` warm** (`-1.20 s` faster than `v1.7.0`'s `36.03 s`!), **`10.29 GiB` VRAM** (`-0.44 GiB` lower!), **`0 / 30` ZERO collapse**, **#1 `CLAP 0.2607`**, **`SNR 21.97 dB`**, `VBench-16 75.70` (`p = 0.0310`)!
   - **`16 GB` Consumer PC (`MixW4-FFN Swap = 12`, `Hard 14.98 GiB Cap`)**: **`34.07 s` warm**, **`14.29 GiB` VRAM**, **`0 / 30` ZERO collapse**, **curing `16 GB` `AudioGuard`'s `AV-Sync` anomaly (`324.3 → 266.0 ms`, `-58.3 ms`, beating 20-step Teacher!)** + **#1 `CLAP 0.2607`** & `SNR 21.97 dB` (coexisting alongside `v1.7.0`'s `32.74 s` `AudioGuard` Zero-Swap `#1 VBench 76.02 / #1 E_warp 0.00579 / #1 SNR 23.26 dB` profile!).
3. **`PROP-56` / `PROP-56B` (Native `Ref2VA` + `LogM-KV` Across `16 GB` Zero-Swap & `6 GB` Laptop)**:
   - Extended `LogMKVCache.store_block_from_packed()` (`Fix 56-1`) to handle non-contiguous `[Text | Cond-Ref-Video | Audio | Target-Video]` layouts, pooling BOTH reference-condition and target-video keys with exact `+ln(42)` bias.
   - Visual contact-sheet audit (`contact_sheet_r11_ref2va_logm.png`) caught subtle motion softness when running `2V` on the `4-Step` `Ref2VA` LoRA (`34.14 / 37.08 s`, `PickScore 18.97`), immediately motivating **`PROP-56B` `3V + 4A` (`turbo4_ref2va_3v4a`)** preserving `Turbo-4`'s `σ_v = 0.8000` sharpening knot!

---

## 2. Full `N = 30` Bilingual Paired Leaderboard (`prompts_core_30.json`, `768×1344 124f @ 24fps`)

| Tier / Profile | Peak VRAM (`S2/S3`) | Host RAM | E2E Amort (**`Warm`**) | Throughput | VBench-16 (`Qual/Sem`) | PickScore | SigLIP ↑ | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `PP4 BF16` Gold Teacher (20-step)** | `16.49G` (`16.2/9.8`) | `34.17G` | `244.01 s` | `0.35` | `74.21` (`77.48/61.10`) | `19.462` | `0.3719` | `0.00613` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **R11 5×4090 `PP4` `2V+4A` (`v1.8.0`, NEW #1)** | `17.03G` (`17.0/17.0`) | **`6.95G`** | **`7.47 s`** (`32.7×`) | **`42.85 MP·s/m`** | `75.89` (`78.87/`**`63.97`**) | `19.248` | **`0.4131`** | `0.00610` | `0.2584` | `-26.09` (`21.53`) | **`253.7 ms`** | **`0/30`** |
| **R10 5×4090 `PP4` `2V+4A` (`v1.7.0`)** | `16.45G` (`16.5/16.5`) | `7.19G` | `7.85 s` (`31.1×`) | `40.74 MP·s/m` | `75.89` (`78.87/63.97`) | `19.248` | `0.4131` | `0.00610` | `0.2578` | `-26.04` (`21.62`) | `258.3 ms` | **`0/30`** |
| **R10 `24 GB` Zero-Swap `2V+4A`** | `19.56G` (`19.6/6.9`) | `18.41G` | `33.11 s` (**`32.41 s`**) | `9.72` | `75.80` (`78.83/63.67`) | `19.266` | `0.4073` | `0.00635` | `0.2508` | `-26.32` (`21.55`) | **`246.3 ms`** | **`0/30`** |
| **R10 `16 GB` Zero-Swap `AG` `2V+4A`** | `14.67G` (`14.7/6.3`) | `16.77G` | `33.43 s` (**`32.74 s`**) | `9.63` | **`76.02`** (**`79.06`**`/63.86`) | `19.194` | `0.4097` | **`0.00579`** | `0.2549` | `-26.20` (**`23.26`**) | `324.3 ms` | **`0/30`** |
| **R11 `16 GB` `MixW4-FFN` `2V+4A` (`v1.8.0`)** | **`14.29G`** (`14.3/6.3`) | `18.70G` | `34.79 s` (**`34.07 s`**) | `9.27` | `75.74` (`78.84/63.33`) | `19.250` | `0.3975` | `0.00621` | **`0.2607`** | `-26.20` (`21.97`) | **`266.0 ms`** | **`0/30`** |
| **R11 `12 GB` PC `2V+4A` (`v1.8.0`)** | **`10.29G`** (`10.3/6.3`) | `13.96G` | `35.39 s` (**`34.83 s`**) | `9.09` | `75.70` (`78.85/63.08`) | `19.249` | `0.3934` | `0.00627` | **`0.2607`** | `-26.20` (`21.97`) | **`265.7 ms`** | **`0/30`** |
| **R11 `8 GB` PC FULL `2V+4A` (`v1.8.0`)** | **`6.29G`** (`6.3/6.1`) | **`11.56G`** | `38.78 s` (**`35.58 s`**) | `8.78` | `75.68` (`78.82/63.13`) | `19.246` | `0.3950` | `0.00625` | **`0.2607`** | `-26.20` (`21.97`) | **`265.7 ms`** | **`0/30`** |
| **R11 `6 GB` Laptop FULL `2V+4A` (`v1.8.0`)** | **`5.24G`** (`4.57/5.24`) | `14.05G` | `38.09 s` (**`36.58 s`**) | `8.59` | `75.70` (`78.85/63.08`) | `19.249` | `0.3934` | `0.00627` | **`0.2602`** | `-26.20` (`21.97`) | **`265.7 ms`** | **`0/30`** |

---

## 3. Native `Ref2VA-12` (`PROP-56B` `3V + 4A` `LogM-KV` Results, `prompts_ref2va_12.json`, `N = 12`)

| Tier / Profile | Peak VRAM (`S2/S3`) | Host RAM | Warm E2E (Delta vs `v1.6.0`) | VBench-16 | PickScore ↑ | SigLIP ↑ | `RAFT E_warp` ↓ | CLAP ↑ | SNR ↑ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R9 `16 GB` Zero-Swap `4-Step` (`v1.6.0`) | `14.46G` (`Swap=0`) | `15.50G` | `47.17 s` | `72.09` | `19.520` | **`0.4586`** | `0.00662` | `0.2451` | `19.89 dB` | **`0/12`** |
| **R11 `16 GB` Zero-Swap `3V+4A LogM-KV` (`v1.8.0`)** | **`14.46G`** (`Swap=0`) | `17.08G` | **`41.13 s`** (**`-6.04 s`**!) | **`72.32`** | **`19.530`** (#1!) | `0.4498` | **`0.00458`** (#1!) | **`0.2564`** | **`21.18 dB`** | **`0/12`** |
| R9 `6 GB` Laptop `4-Step` (`v1.6.0`) | `5.24G` (`S2=3.19G`) | **`7.51G`** | `47.94 s` | `72.34` | `19.512` | `0.4232` | `0.00600` | `0.2377` | `19.72 dB` | **`0/12`** |
| **R11 `6 GB` Laptop `3V+4A LogM-KV` (`v1.8.0`)** | **`5.24G`** (`S2=4.40G`) | `9.55G` | **`42.31 s`** (**`-5.63 s`**!) | `72.14` | `19.475` | **`0.4429`** (`+0.020`) | **`0.00489`** | **`0.2517`** | **`20.83 dB`** | **`0/12`** |
| *Rejected*: R11 `16G / 6G` `2V+4A` (`σ=0.923`) | `14.46 / 5.24G` | `17.1 / 9.7G` | `34.14 / 37.08 s` | `72.77 / 72.91` | `18.97 / 18.95` *(blur!)* | `0.430 / 0.444` | `0.00459` | `0.2691` | `21.33 dB` | `1/12` (`ref_12`) |

> **Visual Contact-Sheet Audit**: `contact_sheet_r11_ref2va_3v4a_sharp.png` visually confirmed that `2V+4A` on the `4-Step` `Ref2VA` LoRA produced visible motion blur on `ref_01` (rejected!), whereas **`PROP-56B` `3V+4A` (`turbo4_ref2va_3v4a`)** restored full 4-Step sharpness (`#1 PickScore 19.530`), eliminated `ref_12` collapse (**`0 / 12` ZERO collapse** on BOTH tiers!), and beat `v1.6.0` on speed (`-5.6 to -6.0 s`), `E_warp` (`-18% to -31%`), `CLAP` (`+0.011 to +0.014`), and `SNR` (`+1.1 to +1.3 dB`)!

---

## 4. Honest Scientific Falsifications & Causal Ablation Ledger (Round 11)

1. **`PROP-53C` (`Direct-INT8 fc1 / to_qkv / to_out LoRA`) — KILLED ON `Gate 53C-1` (`Smoke-8`, `24 GB`)**:
   - Measured `33.88 s` warm (`+1.13 s` SLOWER than BF16 LoRA `32.75 s`), `+175 MiB` HIGHER VRAM (`20.20 vs 20.03 GiB`), and severe attention LoRA error accumulation across 50 blocks (`SigLIP 0.44 → 0.300`, `PickScore 20.01 → 19.83`, `SNR 22.72 → 20.89 dB`). Reverted cleanly from `ptq_engine.py` before all production `Core-30` and `Ref2VA-12` runs.
2. **`PROP-54A-1` (`16 GB` `AudioGuard` `BF16` CPU-Pinned `LogM-KV` on Top-8 Divergent AV-Sync Prompts) — FALSIFIED**:
   - Switching `AudioGuard` `LogM-KV` from `INT8` to `BF16` left top-8 `AV-Sync` at `382.5 ms`, proving the shift originates from `W4P2 to_qkv` (not `INT8 LogM-KV` double-quantization). Pivoting to **`54A-2` (`16 GB MixW4-FFN Swap=12`, `INT8` Attention on all 50 blocks)** slashed top-8 `AV-Sync` by **`-218.8 ms` (`382.5 → 163.8 ms`)** and full `Core-30` `AV-Sync` from **`324.3 → 266.0 ms`** (`-58.3 ms`, beating Teacher!) with **`CLAP 0.2607`**.
3. **`PROP-54B-1` (`2V` Video Split Knot Sweep on `Smoke-8`, `24 GB`) — PROVED `K4 (0.9231)` ALREADY PARETO-OPTIMAL**:
   - Sweeping `σ_v1 ∈ {0.9231 [K4], 0.8889 [vs8], 0.8333 [vs5], 0.8000 [vs4]}` produced completely flat `PickScore` (`20.01 / 20.009 / 20.008 / 20.001`) while degrading `SigLIP` (`0.44 → 0.366`), `CLAP` (`0.340 → 0.326`), and `SNR` (`22.7 → 19.0 dB`). Confirmed `v_idx = [0, 4, 8]` (`σ_v1 = 0.9231`) is the exact Pareto optimum for `2V`.
4. **ZFS `os.preadv` Multi-Slice Scaling Microbenchmark (`11.72 GiB`, `50` blocks, `POSIX_FADV_DONTNEED`)**:
   - `1` slice: `5.929 s` (`1.98 GiB/s`) → `2` slices: `1.640 s` (`7.15 GiB/s`) → `4` slices: `0.812 s` (`14.43 GiB/s`) → **`8` slices: `0.453 s` (`25.89 GiB/s`, `13.1×` speedup, `0 MiB` extra RAM!)**.
5. **Visual Audit Catch on `Ref2VA` `2V` vs `3V + 4A`**:
   - Visual inspection of `contact_sheet_r11_ref2va_logm.png` caught motion blur on `ref_01` when running `2V` (`0.9231` or `0.8000`) on the `4-Step` `Ref2VA` LoRA (`PickScore 18.95–18.97`), immediately resolved via **`PROP-56B` `3V + 4A` (`turbo4_ref2va_3v4a`)**.
