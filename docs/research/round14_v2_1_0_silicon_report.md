# Round-14 (`v2.1.0`) Real-Silicon Engineering & Benchmark Report (`PROP-65` – `PROP-68`)

> **Release**: `v2.1.0` (`2026-12-25`)  
> **Hardware**: `5× NVIDIA GeForce RTX 4090 (24 GB SM89)` + Strict Simulated `16 / 12 / 8 / 6 GB` Consumer PC Caps  
> **Workload**: Full `768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + Audio) on `Core-30` (`FL2VA`) & `Ref2VA-12` (Native `Ref2VA`)  
> **Production Videos Verified**: **`336 / 336`** across `13` complete runs | **Audio Collapse Failures**: **`0 / 336`** | **Live CUDA Tests**: **`188 / 188` PASS (`25.91 s`)**

---

## 1. Executive Breakthroughs (`v2.1.0` vs `v2.0.0`)

1. **SHATTERED `50 MP·s/min` & `40×` Teacher on `5× RTX 4090` (`6.0982 s/video`, `52.47 MP·s/min`, `40.02×` Teacher!)**:
   - **`PP4` `2V+4A` (`Core-30`)**: **`6.0982 s/video`** *(was `6.6725 s` in `v2.0.0`, **`-0.574 s/video` / `+9.4%` faster**)*, **`S2 = 4.857 s`** *(sub-5.0 s DiT! `-0.863 s` / `-15.1%` vs `v2.0.0`!)*, `15.72 GiB` VRAM, `7.09 GiB` RAM, **`VBench-16 75.74` (`p = 0.0457`)**, **`CLAP 0.2634` (> Teacher `0.2523`!)**, **NEW ALL-TIME `#1 AV-Sync 232.3 ms` (`-35.0 ms` vs Teacher `267.3 ms`!)**, **`0 / 30` collapse**!
   - **`PP4` `3V+4A` High-PickScore (`Core-30`)**: **`7.4369 s/video` (`43.03 MP·s/min`, `32.81×` Teacher!)** *(was `8.1944 s`, **`-0.758 s/video` / `+10.2%` faster**)*, **`S2 = 6.484 s`**, **`6.95 GiB` RAM**, **beats the 33.1B BF16 Teacher on PickScore (`19.491 vs 19.462`, `60.0%` win rate), CLAP (`0.2653 vs 0.2523`, NEW ALL-TIME `#1`!), SigLIP (`0.3856 vs 0.3719`), VBench (`75.28 vs 74.21`), & AV-Sync (`267.0 vs 267.3 ms`)**, **`0 / 30` collapse**!
2. **FIRST-EVER `SUB-30s` `16 GB` (`28.49 s`) & `12 GB` (`29.19 s`) Consumer PCs + `SUB-5.0 GiB` VRAM `6 GB` Laptop (`4.95 GiB` VRAM, `6.95 GiB` RAM, `30.69 s`!)**:
   - **`24 GB` Zero-Swap `2V+4A`**: **`27.57 s` warm** *(`-2.31 s` vs `v2.0.0`'s `29.88 s`!)*, `18.73 GiB` VRAM *(`-0.22 GiB`)*, **`VBench 75.85` (`p = 0.0279`)**, **`SigLIP 0.4166`**, **`E_warp 0.00605` (beats Teacher `0.00613`!)**, **`AV-Sync 235.3 ms` (`-59.7 ms` vs `v2.0.0`, `-32.0 ms` vs Teacher!)**, **`0 / 30`**.
   - **`16 GB` `Swap=12` `2V+4A`**: **`28.49 s` warm** *(**FIRST-EVER SUB-30s `16 GB` PC!** `-2.53 s` vs `v2.0.0`)*, **`14.37 GiB` VRAM** (`<= 14.98 GiB`, `-0.16 GiB`), **`CLAP 0.2567 > Teacher`**, **`AV-Sync 235.3 ms`**, **`0 / 30`**.
   - **`12 GB` `Swap=28` `2V+4A`**: **`29.19 s` warm** *(**FIRST-EVER SUB-30s `12 GB` PC!** `-1.78 s` vs `v2.0.0`)*, **`10.39 GiB` VRAM** (`<= 10.98 GiB`, `-0.17 GiB`), **`10.98 GiB` RAM**, **`0 / 30`**.
   - **`8 GB` `Swap=42` `2V+4A`**: **`30.11 s` warm** *(`-2.44 s` vs `v2.0.0`)*, **`6.96 GiB` VRAM** *(**SUB-7.0 GiB!** `<= 7.29 GiB`, `-0.17 GiB`)*, **`7.57 GiB` RAM**, **`0 / 30`**.
   - **`6 GB` Laptop `Swap=47` `2V+4A`**: **`30.69 s` warm** *(`-2.39 s` vs `v2.0.0`)*, **`4.95 GiB` VRAM** *(**FIRST-EVER SUB-5.0 GiB VRAM ON 6 GB LAPTOP!** `-0.18 GiB`)*, **`6.95 GiB` RAM (`< 7.0 GiB`!)**, **`AV-Sync 235.3 ms`**, **`0 / 30`**.
3. **Sub-36s Teacher-Beating `3V+4A` High-PickScore Fleet (`34.00 / 34.96 / 35.54 s`) & Sub-37s Native `Ref2VA-12` (`34.88 / 35.24 / 36.38 s`)**:
   - `24 / 16 / 6 GB` `3V+4A` High-PickScore: **`34.00 / 34.96 / 35.54 s` warm** *(`-2.50 to -2.77 s` faster than `v2.0.0`!)*, **ALL THREE beat the 33.1B BF16 Teacher on PickScore (`19.471 vs 19.462`, `60.0%` win rate), VBench (`75.23 vs 74.21`), SigLIP (`0.3860 vs 0.3719`), and SNR (`20.32–20.33 vs 19.90 dB`)**, `6 GB` at **`4.96 GiB` VRAM / `6.95 GiB` RAM**, **`0 / 90` collapse**!
   - `24 / 16 / 6 GB` Native `Ref2VA-12`: **`34.88 / 35.24 / 36.38 s` warm** *(`-2.66 to -2.87 s` faster than `v2.0.0`!)*, **`VBench 72.24` (`+0.43`)**, **`PickScore 19.513` (`+0.029`)**, `6 GB` at **`4.93 GiB` VRAM / `6.95 GiB` RAM**, **`0 / 36` collapse**!

---

## 2. Architecture & Kernel Innovations Implemented (`PROP-65` – `PROP-68`)

| Proposal | Engineering Implementation | Gate / Silicon Proof |
|---|---|---|
| **`PROP-65A`** | Native SM89 CUDA `mma.sync` `SpargeSage-H3` ([sparge_sage_sm89.cu](../../src/minimax_h3_foundry/csrc/sparge_sage_sm89.cu), [sparge_sage_sm89.py](../../src/minimax_h3_foundry/distill/sparge_sage_sm89.py)): `660.6 TOPS` INT8 `QK` (`m16n8k32.s32.s8`) + **`660.6 TFLOPS` FP8-E4M3 `PV` (`m16n8k32.f16.e4m3`)**, overflow-proof `P*128 / V∈[-7.5,7.5]` (`64*128*7.5 = 61,440 < 65,504`), zero-shuffle 16-col bijective `V_fp8` quant (`1.47 ms`), `48 KB` XOR-swizzled `2`-stage `cp.async` (`2 CTAs/SM`), zero PyTorch C++ ABI dependency (`nvcc 12.1 -ptx` -> `.version 8.7` -> Triton `ptxas 12.8 -arch=sm_89` -> `cuModuleLoadData`), **`Fix 65-2`** early `v_hnd` storage release (`-258 MiB` net peak VRAM!). | **E2E `sparge_sage_attn_h3`**: `63.39 vs 96.46 ms` (`1.52×`, `-33.08 ms/blk`) @ `keep=0.65`, `28.83 vs 41.59 ms` (`1.44×`, `-12.77 ms/blk`) @ `keep=0.27`, `rel_err = 0.00155`. **Gate 65-1 A/B (`avsync8`)**: **`-2.52 s` warm (`28.08 vs 30.60 s`)**, `-200 MiB` VRAM, `AV-Sync 251.25 vs 277.5 ms`, `0/8` collapse! |
| **`PROP-65B`** | Pure-Triton fallback tuned to `num_warps=8, num_stages=3` for `HEAD_DIM=128` + direct `pad_to_block=True` in `fused_smooth_k_per_block_int8`. | `-0.89 / -0.68 ms/blk` on fallback path; zero `F.pad` copies. |
| **`PROP-66A/B/C`** | 1-pass exact mixed-dtype FlashAttn-2 `triton_zone_b1_bf16qk_fp16v_attn` (`Fix 66-1`), sequential `R_sub=32` inline `Block-Diag-3` LoRA `triton_int32_qkv_inline_lora_qknorm_rope_hnd` (`<= 24 KB` SRAM, `8.32 vs 10.91 ms/blk`, `-176 MiB` VRAM, `Fix 66-2`), coalesced `7.0 MiB` `LB_T` scratch (`Fix 66-3`), audio-skipping fused `fc2 / to_out` residual-add `triton_int32_lora_gate_res_add_inplace` (`Fix 66-4`), and `_RowChunkedFFNWrapper.forward()` fix (`PROP-66C`). | `100%` parity (`rel < 0.005`), bit-exact audio preservation, `-2.59 ms/blk` QKV & `-176 MiB` VRAM. |
| **`PROP-67A/B`** | **Causal AV-Sync Cure (`Fix 67-1`)**: Default `_get_rot_buf_dtype(is_dit=True)` to **`float32` for DiT** and `float16` for VAE; **`Fix 67-2`**: Early `sub_d` Stage-3 dispatch inside `s_ao_d == steps - 1` on `5×4090`. | **Gate 67-1 (`avsync8`)**: `AV-Sync 425.0 (fp16) → 330.0 (bf16) → 291.2 ms (fp32)` (`-133.8 ms`, beats Teacher `330 ms`!). **Full `Core-30`**: **`295.0 → 235.3 ms` (`-59.7 ms`!)** on Consumer PCs & **`232.3 ms`** on `5×4090`! |
| **`PROP-68A/B/C`** | ViT3D VAE `minimax_h3::vae_qkv_rope_hnd` custom op + cached `(cos, sin)` + `to_q` dtype stub (`Fix 68-1`), `minimax_h3::convrot_int8_vae_ffn_res` fusing FP32 `norm2` + `scale2` + residual (`Fix 68-2`), & `4`-slot zero-copy pinned D2H ring in `StreamingNVENCWriter` (`Fix 68-3`). | **Gate 68-1 (`GPU 3`)**: `torch.compile(fullgraph=True)` **`0` graph breaks**, **`54.90 dB` PSNR**, **`-0.400 s/vid`** faster (`11.012 → 10.612 s` 120f synthetic). |

---

## 3. Complete `v2.1.0` Real-Silicon Production Leaderboard (`13 / 13` Runs, `336 / 336` Videos, `0 / 336` Collapse!)

### A. Full `N = 30` Bilingual Paired `Core-30` (`768×1344`, `124f @ 24fps`, `11/11` Tier-1 Scorers)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | Throughput | VBench-16 (`Qual/Sem`, `p`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `PP4 BF16` Teacher (20-step)** | `16.49G` | `34.2G` | `244.0 s` | `1.31 MP·s/m` | `74.21` (`77.48/61.10`) | `19.462` | `0.00613` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **R14 5×4090 `PP4` `2V+4A` (`v2.1.0`, RECORD!)** | `15.72G` (`3.6/15.7/15.7`) | `7.09G` | **`6.10 s`** (**`40.0×`**!) | **`52.47 MP·s/m`** | `75.74` (`78.84/63.36`, `p=0.0457`) | `19.238` | `0.00625` | `0.2634` | `-26.11` (`20.22`) | **`232.3 ms`** | **`0/30`** |
| **R14 5×4090 `PP4` `3V+4A` High-Pick (`v2.1.0`)** | `15.72G` (`3.6/15.7/15.7`) | **`6.95G`** | **`7.44 s`** (**`32.8×`**!) | **`43.03 MP·s/m`** | `75.28` (`78.52/62.34`, `p=0.1419`) | **`19.491`** | `0.00643` | **`0.2653`** | `-26.82` (`19.46`) | `267.0 ms` | **`0/30`** |
| **R14 `24 GB` Zero-Swap `2V+4A` (`v2.1.0`)** | **`18.73G`** (`3.6/18.7/5.25`) | `18.44G` | **`28.18 s`** (`45.8` / **`27.57`**!) | `11.45 MP·s/m` | **`75.85`** (`78.78/64.14`, `p=0.0279`) | `19.227` | **`0.00605`** | `0.2523` | `-26.58` (`20.84`) | **`235.3 ms`** | **`0/30`** |
| **R14 `16 GB` `Swap=12` `2V+4A` (`v2.1.0`, SUB-30s!)** | **`14.37G`** (`3.6/14.4/5.25`) | `15.55G` | **`29.14 s`** (`47.7` / **`28.49`**!) | `11.08 MP·s/m` | **`75.85`** (`78.78/64.14`, `p=0.0279`) | `19.227` | **`0.00605`** | `0.2567` | `-26.54` (`20.79`) | **`235.3 ms`** | **`0/30`** |
| **R14 `12 GB` `Swap=28` `2V+4A` (`v2.1.0`, SUB-30s!)** | **`10.39G`** (`3.6/10.4/5.25`) | **`10.98G`** | **`29.69 s`** (`44.3` / **`29.19`**!) | `10.84 MP·s/m` | **`75.85`** (`78.78/64.14`, `p=0.0279`) | `19.227` | **`0.00605`** | `0.2567` | `-26.54` (`20.79`) | **`235.3 ms`** | **`0/30`** |
| **R14 `8 GB` `Swap=42` `2V+4A` (`v2.1.0`)** | **`6.96G`** (`3.6/6.96/4.93`) | **`7.57G`** | **`30.98 s`** (`56.1` / **`30.11`**!) | `10.46 MP·s/m` | **`75.85`** (`78.78/64.14`, `p=0.0279`) | `19.227` | **`0.00605`** | `0.2567` | `-26.54` (`20.79`) | **`235.3 ms`** | **`0/30`** |
| **R14 `6 GB` Laptop `Swap=47` `2V+4A` (`v2.1.0`)** | **`4.95G`** (`3.6/4.95/4.93`) | **`6.95G`** | **`31.53 s`** (`55.9` / **`30.69`**!) | `10.27 MP·s/m` | **`75.85`** (`78.78/64.14`, `p=0.0279`) | `19.227` | **`0.00605`** | `0.2567` | `-26.54` (`20.79`) | **`235.3 ms`** | **`0/30`** |
| **R14 `24 GB` Zero-Swap `3V+4A` High-Pick** | **`18.73G`** (`3.6/18.7/5.25`) | `18.44G` | **`34.75 s`** (`56.3` / **`34.00`**!) | `9.29 MP·s/m` | `75.23` (`78.37/62.67`, `p=0.1340`) | **`19.471`** | `0.00636` | `0.2476` | `-27.26` (`20.33`) | `284.3 ms` | **`0/30`** |
| **R14 `16 GB` `Swap=12` `3V+4A` High-Pick** | **`14.37G`** (`3.6/14.4/5.25`) | `15.55G` | **`35.64 s`** (`55.2` / **`34.96`**!) | `9.04 MP·s/m` | `75.23` (`78.37/62.67`, `p=0.1340`) | **`19.471`** | `0.00636` | `0.2478` | `-27.27` (`20.32`) | `284.3 ms` | **`0/30`** |
| **R14 `6 GB` Laptop `Swap=47` `3V+4A` High-Pick** | **`4.96G`** (`3.6/4.96/4.93`) | **`6.95G`** | **`35.95 s`** (`48.1` / **`35.54`**!) | `8.93 MP·s/m` | `75.23` (`78.37/62.67`, `p=0.1340`) | **`19.471`** | `0.00636` | `0.2478` | `-27.27` (`20.32`) | `284.3 ms` | **`0/30`** |

### B. Native `Ref2VA-12` (`prompts_ref2va_12.json`, `3V+4A` `LogM-KV`, `768×1344`, `124f @ 24fps`)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R14 `24 GB` Zero-Swap `Ref2VA-12`** | `16.03G` (`3.6/16.03/5.25`) | `15.50G` | `36.61 s` (`55.6` / **`34.88`**) | **`72.24`** (`74.75/62.22`) | **`19.513`** | `0.00493` | `0.2462` | `-28.26` (`21.11`) | `284.2 ms` | **`0/12`** |
| **R14 `16 GB` Zero-Swap `Ref2VA-12`** | **`14.54G`** (`3.6/14.54/5.25`) | `15.52G` | `36.95 s` (`55.8` / **`35.24`**) | **`72.24`** (`74.75/62.22`) | **`19.513`** | `0.00493` | `0.2470` | `-28.23` (`21.00`) | `285.8 ms` | **`0/12`** |
| **R14 `6 GB` Laptop `Ref2VA-12`** | **`4.93G`** (`3.6/4.86/4.93`) | **`6.95G`** | `37.49 s` (`49.8` / **`36.38`**) | **`72.24`** (`74.75/62.22`) | **`19.513`** | `0.00493` | `0.2470` | `-28.23` (`21.00`) | `285.8 ms` | **`0/12`** |

---

## 4. Visual Audit Verification (`3 / 3` Contact Sheets Audited Clean)

All three multi-tier visual contact sheets were rendered from real `v2.1.0` MP4 outputs and visually inspected:
- [contact_sheet_r14_all_tiers_v2_1_0.png](assets/contact_sheet_r14_all_tiers_v2_1_0.png) — `5×4090` (`6.10 s` / `7.44 s`) & `24 / 16 / 12 / 8 / 6 GB` `2V+4A` (`core_01`, `core_06`): razor-sharp cross-tier visual identity across all 6 hardware tiers down to `4.95 GiB` VRAM.
- [contact_sheet_r14_3v4a_highpick_v2_1_0.png](assets/contact_sheet_r14_3v4a_highpick_v2_1_0.png) — `5×4090 / 24 / 16 / 6 GB` `3V+4A` High-PickScore (`core_02`, `core_10`): clean textures, lighting, and facial stability with zero artifacts from SM89 FP8 PV or fused VAE kernels.
- [contact_sheet_r14_ref2va12_v2_1_0.png](assets/contact_sheet_r14_ref2va12_v2_1_0.png) — `24 / 16 / 6 GB` Native `Ref2VA-12` (`ref_01`, `ref_04`): locked reference identity and natural motion down to `4.93 GiB` VRAM / `6.95 GiB` RAM.
