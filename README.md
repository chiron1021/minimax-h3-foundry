# `minimax-h3-foundry`

> **MiniMax-H3 Quantization (PTQ/QAT), Step Distillation, Multi-GPU USP/PP4 Deployment & Reproducible Audio-Video Benchmarking**  
> **Repository**: [`chiron1021/minimax-h3-foundry`](https://github.com/chiron1021/minimax-h3-foundry) | **Version**: `v1.3.0` | **Local Path**: `/home/chikaitian/project/minimax-h3-foundry`

`minimax-h3-foundry` is an end-to-end engineering, quantization, distillation, and benchmarking suite for **MiniMax-H3 (`33.1B` joint video-audio DiT + `Qwen3-VL-32B` + Visual/Audio VAEs)** delivering **full `768×1344 124f @ 24fps` HD joint video + audio** across **ALL FIVE consumer PC GPU tiers (`24 / 16 / 12 / 8 / 6 GB`)** plus a **`12.78 s/video` `5× RTX 4090` Continuous Wave-4 Overlap Serving Engine**:
- **5× RTX 4090 `12.78 s/video` (`19.09×` Teacher!) `1+4 PP4-MixW4` Continuous Wave-4 Refill + Async `GPU 0` Stage-3 (`PROP-34A/B` + `PROP-33`, `v1.3.0`)**:
  - **`PP4-MixW4` Overlap `4-Step` (`N = 30 Core-30`)**: **`12.78 s/video`** (`S1=0.34 + S2=11.03 + S3_exp=1.41 s`, **`25.03 MP·s/min`**!), **`10.12 GiB/GPU` VRAM (`-5.24 GiB` vs `v1.2.0`, fits `12 GB` GPUs!)**, **`7.20 GiB` Host RAM**, **`0 / 30` ZERO audio collapse**, **`VBench-16 75.87` (`+1.66` vs Teacher)**, **`RAFT E_warp 0.00603` (beats 20-step BF16 Teacher `0.00613` at 4 steps!)**, **NEW ALL-TIME #1 `Core-30` `SigLIP 0.3772`**, `RMS -24.60 dB` (`p=0.0001`)!
  - **`PP4-INT8` Continuous Ring (`v1.2.0` / `v1.3.0`)**: **`15.3 s/video` warm** (`4-Step`, `0/30` collapse, `VBench 74.91`, `CLAP 0.2601`, `AV-Sync 235.7 ms`) & **`17.6 s/video` warm** (`5-Step`, `0/30` collapse, **#1 `AV-Sync 232.7 ms`**, `CLAP 0.2760`); plus `34.3 s` single-request `4×4090` INT8 Ulysses SP (`v1.1.0`).
- **24 GB Workstation / Consumer GPU (`RTX 4090 / 3090`)**:
  - **Round-6 Sub-50s Zero-Swap Pre-Baked `H3-MixW4` Disk-Ring (`PROP-33`, `v1.3.0`, `Smoke-8`)**: **`49.38 s` warm (`64.77 s` cold, `dit = 9.55 s/NFE`)**, **`15.19 GiB` VRAM (`Swap = 0`)**, **`14.78 GiB` Host RAM**, **`0 / 8` ZERO collapse**, **`VBench-16 77.58`**, **`E_warp 0.00550`**, **`CLAP 0.3049`**; plus **`41.51 s` warm** (`58.06 s` cold) opt-in `3-NFE` preview tier (`VBench 77.81`, `0/8` collapse)!
  - **Round-5 `Core-30` Sub-50s `0/30` Zero-Collapse INT8 (`v1.2.0`)**: **`50.6 s` warm** (`22.36 GiB` VRAM, `22.3 GiB` RAM, **`0/30` collapse**, **#1 `RMS -24.23 dB`**); plus `5-Step` (`59.0 s`, `#1 CLAP 0.2844`), native `32B` (`66.0 s`), & native `Ref2VA` (`57.3 s`).
- **`16 GB` Consumer PC Sub-50s TRUE Zero-Swap (`Swap = 0`) `H3-MixW4` Disk-Ring (`PROP-33` + `PROP-36B`, Hard `14.98 GiB` Cap, `v1.3.0`)**:
  - **T2VA `Core-30`**: **`49.42 s` warm (`SUB-50s`!! `50.64 s` amort, `67.67 s` cold — `-30.3 s` faster cold & `-12.1 s` faster warm than `v1.2.0`!)**, **`14.69 GiB` VRAM (`Swap = 0`)**, **`14.90 GiB` Host RAM (`-19.1 GiB` vs `v1.2.0` — fits `16 GB` RAM PCs!)**, **`0 / 30` ZERO collapse**, **NEW ALL-TIME #1 `Core-30` `VBench-16 76.00` (`+1.79`, `CI95=[+0.22,+3.71]`)**, **`RAFT E_warp 0.00597` (beats 20-step BF16 Teacher `0.00613`!)**, `RMS -24.64 dB` (`p=0.0003`)!
  - **Native `Ref2VA` (`12/12`, `PROP-36B`)**: **`14.51 GiB` VRAM (`Swap = 0`)**, **`51.82 s` warm** (`-5.5 s` faster than 24 GB!), **`0 / 12` ZERO collapse**, **ALL-TIME #1 `Ref2VA` `VBench-16 73.13` (`+3.44` vs 24 GB)** & **`E_warp 0.00474`**!
- **12 GB & 8 GB Consumer PCs (`RTX 4070 / 3060 12GB`, `RTX 4060 / 3070 8GB`)**: `12 GB` **`8.99 GiB` VRAM / `32.4 GiB` RAM / `69.5 s` warm** (+ `Ref2VA` `73.5 s`); `8 GB` **`5.24 GiB` VRAM / `10.16 GiB` (`7.92 GiB` solo) RAM / `69.5 s` warm** (+ `Ref2VA` `61.2 s`, `0/12`).
- **`6 GB` Entry-Level Laptop GPU + `16 GB` System RAM (`RTX 4050 / 3060 Mobile`, Hard `5.50 GiB` Cap)**:
  - **T2VA `Core-30` `H3-MixW4` Disk-Ring (`v1.3.0`)**: **`57.92 s` warm (`SUB-60s`!! `58.27 s` amort, `63.12 s` cold -> `-14.0 s` vs `v1.1.0`!)**, **`4.54 GiB` VRAM (`S2 = 4.17 GiB`)**, **`9.18 GiB` Host RAM** (`-5.0 GiB` vs `v1.1.0`!), **`0 / 30` ZERO collapse**, **`VBench-16 75.75` (`+1.55` vs Teacher)**, **NEW ALL-TIME #1 `Core-30` `RAFT E_warp 0.00595`** (beats 20-step BF16 Teacher on a `6 GB` laptop!), `RMS -24.71 dB` (`p=0.0003`)!
  - **Native `Ref2VA` (`12/12`, `v1.2.0`)**: **`4.54 GiB` VRAM (`S2=4.16 GiB`)**, **`59.8 s` warm (`SUB-60s`!)**, `VBench-16 70.29`, `E_warp 0.00646`, **`0 / 12` collapse**!

---

## 1. Key `v1.3.0` Publication-Grade `N = 30` Paired Results (`6 GB` Laptop `57.9 s` to `12.8 s` `5×4090`)

### Full `N = 30` Bilingual Paired Leaderboard (`prompts_core_30.json`, `768×1344`, `124f @ 24fps`, `11/11` Tier-1 Scorers)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**)* | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.49G` (`16.5/16.2/9.8`) | `34.2G` | `244.0 s` | `74.21` (`77.48/61.10`) | `19.46` | `0.00613` | `0.2523` | `-32.28` (`19.90`) | `267.3 ms` | `5/30` |
| **R6 5×4090 `PP4-MixW4` Overlap `4-Step` (`v1.3.0`)** | **`10.12G`** (`3.7/10.1/7.0`) | **`7.20G`** | **`12.8 s`** (**`19.1×`** Teacher!) | **`75.87`** (`79.23/62.44`) | `19.40` | **`0.00603`** | `0.2349` | `-24.60` (`18.17`) | `258.7 ms` | **`0/30`** |
| **R5 5×4090 `PP4-INT8` Ring `Turbo-8@4` (`v1.2.0`)** | `15.36G` (`3.7/15.4/12.3`) | **`7.19G`** | `15.5 s` (`21.7` / `15.3`) | `74.91` (`78.11/62.10`) | `19.45` | `0.00840` | `0.2601` | `-24.72` (`20.25`) | `235.7 ms` | **`0/30`** |
| **R5 5×4090 `PP4-INT8` Ring `Turbo-8@5` (`v1.2.0`)** | `15.37G` (`3.7/15.4/12.3`) | **`7.20G`** | `17.9 s` (`24.0` / `17.6`) | `74.78` (`78.15/61.30`) | `19.44` | `0.00873` | `0.2760` | `-25.04` (`20.56`) | **`232.7 ms`** | **`0/30`** |
| **R4 4×4090 INT8 Ulysses SP + 4-GPU VAE (`v1.1.0`)** | `21.61G` (`3.7/21.6/5.3`) | `43.4G` | `35.1 s` (`60.4` / `34.3`) | `74.49` (`77.44/`**`62.69`**) | **`19.49`** | `0.00670` | `0.2726` | `-27.04` (`21.14`) | `257.3 ms` | `1/30` |
| **R6 `16 GB` Zero-Swap `H3-MixW4` Disk-Ring (`v1.3.0`)** | **`14.69G`** (`3.7/14.7/6.3`) | **`14.9G`** | **`50.6 s`** (`67.7` / **`49.4`**) | **`76.00`** (**`79.38`**`/62.46`) | `19.41` | **`0.00597`** | `0.2259` | `-24.64` (`17.80`) | `289.3 ms` | **`0/30`** |
| **R5 `24 GB` Sub-50s INT8 `4-Step` (`v1.2.0`)** | `22.36G` (`3.7/22.4/6.9`) | `22.3G` | `52.8 s` (`72.5` / `50.6`) | `74.66` (`77.83/61.95`) | `19.45` | `0.00817` | `0.2597` | **`-24.23`** (`20.75`) | `260.0 ms` | **`0/30`** |
| **R6 `6 GB` Laptop `H3-MixW4` Disk-Ring (`v1.3.0`)** | **`4.54G`** (`3.7/`**`4.17`**`/4.54`) | **`9.18G`** | **`58.3 s`** (`63.1` / **`57.9`**) | **`75.75`** (`79.21/61.93`) | `19.42` | **`0.00595`** | `0.2165` | `-24.71` (`17.62`) | `258.7 ms` | **`0/30`** |
| **R4 `24 GB` Sub-60s Balanced-Gold (`v1.1.0`)** | `22.34G` (`3.7/22.3/7.6`) | `44.2G` | `62.1 s` (`80.5` / `60.8`; `59.0` R5) | `74.50` (`77.77/61.40`) | `19.44` | `0.00871` | **`0.2844`** | `-27.18` (`21.08`) | `238.0 ms` | `1/30` |
| **R3 12 GB PC Balanced-Gold (`Native 32B`, `v1.0.0`)** | `9.85G` (`8.6/9.8/7.0`) | `44.5G` | `70.7 s` (`79.2` / `70.4`) | `74.22` (`77.60/60.69`) | `19.47` | `0.00856` | `0.2735` | `-27.61` (**`22.46`**) | `263.3 ms` | `1/30` |
| **R3 8 GB PC Balanced-Gold (`ring_buffer`, `v1.0.0`)** | `6.16G` (`3.6/5.2/6.2`) | `33.9G`‡ | `92.6 s`† (`69.5 s` `v1.1.0` Disk-Ring) | `74.34` (`77.54/61.55`) | `19.47` | `0.00854` | `0.2748` | `-27.16` (`20.80`) | `245.0 ms` | `1/30` |

*\*Full `N = 30` paired Bootstrap 95% CI & Wilcoxon statistics (`12.78 s` `PP4-MixW4` Overlap `0/30`, `49.4 s` `16 GB` Zero-Swap `#1 VBench 76.00`, `57.9 s` `6 GB` Laptop `#1 E_warp 0.00595`, `51.8 s` `16 GB` Zero-Swap `Ref2VA` `0/12`, and `41.5 s` `3-NFE` preview) in [docs/research/round6_v1_3_0_silicon_report.md](docs/research/round6_v1_3_0_silicon_report.md) and [round5_v1_2_0_silicon_report.md](docs/research/round5_v1_2_0_silicon_report.md). ‡In `v1.1.0`, `8 GB` PC `disk_ring_buffer` slashes Host RAM from `33.9 → 10.16 GiB` (`7.92 GiB` 2-p), VRAM to `5.24 GiB`, and warm E2E to `69.5 s` (`0/8` collapse).*

### Full 8-Prompt Bilingual Paired Leaderboard (`prompts_smoke.json`, `768×1344`, `124f @ 24fps`, `11/11` Tier-1 Scorers)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.51G` (`16.5/16.2/10.3`) | `35.0G` | `240.5 s`* | `75.23` (`77.57/65.87`) | `20.12` | `0.00588` | `0.3474` | `-21.34` (`23.45`) | `277.5 ms` | `0/8` |
| **R3 24 GB Balanced-Gold `Turbo-8@5` + `AS-SVD v2` (#1)** | `22.30G` (`15.0/22.3/7.6`) | `44.0G` | `74.2 s` (`118.3` / **`67.9`**) | `76.29` (`78.76/66.40`) | **`20.33`** | **`0.00801`** | **`0.3486`** | `-19.61` (`22.54`) | `210.0 ms` | **`0/8`** |
| **R3 24 GB Sub-60s Fast `Turbo-4` (Full `32B`)** | `22.30G` (`15.0/22.3/7.6`) | `44.0G` | **`61.2 s`** (`80.0` / **`58.5`**) | `76.35` (`79.20/64.95`) | `19.92` | `0.01747` | `0.2899` | `-21.64` (`26.34`) | `231.2 ms` | **`0/8`** |
| **R3 24 GB Sub-55s `MC-ARA-8B-W4` + `Turbo-4`** | `22.30G` (`3.6/22.3/7.6`) | `43.9G` | **`58.4 s`** (`78.1` / **`55.6`**) | `75.62` (`79.20/61.31`) | `19.92` | `0.01090` | `0.3007` | `-23.26` (`25.89`) | `205.0 ms` | `1/8` |
| **R3 24 GB `MC-ARA-8B-W4` + `Turbo-8@5`** | `22.30G` (`3.6/22.3/7.6`) | `44.0G` | `80.0 s` (`129.5` / **`72.9`**) | `74.80` (`77.76/62.93`) | `20.29` | `0.00921` | **`0.3494`** | `-19.86` (`17.33`) | `225.0 ms` | **`0/8`** |
| **R3 16 GB Low-RAM `Turbo-8@5`** | **`12.96G`** (`8.6/13.0/7.0`) | **`46.0G`** | `75.8 s` (`88.9` / **`74.0`**) | `75.83` (`78.44/65.38`) | `20.28` | `0.00844` | `0.3373` | **`-19.19`** (`22.30`) | `201.2 ms` | **`0/8`** |
| **R3 12 GB Low-RAM `Turbo-8@5`** | **`9.85G`** (`8.6/9.8/7.0`) | **`44.2G`** | `74.9 s` (`86.3` / **`73.3`**) | `75.73` (`78.46/64.82`) | `20.28` | `0.00847` | `0.3373` | **`-19.19`** (`22.30`) | `202.5 ms` | **`0/8`** |
| **R3 12 GB Low-RAM Fast `Turbo-4` + `AS-SVD v2`** | **`9.85G`** (`8.6/9.8/7.0`) | **`44.2G`** | **`63.5 s`** (`71.1` / **`62.4`**) | **`76.37`** (`79.16/65.23`) | `19.92` | `0.01806` | `0.2873` | `-21.91` (**`27.14`**) | `282.5 ms` | **`0/8`** |
| **R3 8 GB PC Balanced-Gold `MC-ARA-8B-W4` + `Turbo-8@5`** | **`6.16G`** (`3.6/5.2/6.2`) | **`33.9G`** | **`79.0 s`** (`84.5` / **`78.3`**) | `74.22` (`77.62/60.65`) | **`20.13`** | `0.00970` | `0.3387` | `-19.78` (`17.48`) | **`112.5 ms`** | **`0/8`** |
| **R3 8 GB PC Fast `MC-ARA-8B-W4` + `Turbo-4`** | **`6.16G`** (`3.6/5.2/6.2`) | **`34.0G`** | **`70.0 s`** (`75.9` / **`69.2`**) | `75.28` (`78.85/60.98`) | `19.88` | `0.01057` | `0.2983` | `-23.47` (`25.71`) | `307.5 ms` | `1/8` |

*\*5×4090 PP4 Teacher amortizes `m_batch=4` across 4 DiT GPUs (`549.9 s` single cold). Full 30-prompt `prompts_core_30.json` (`24 GB 66.0 s` warm, `12 GB 70.4 s` warm, `1/30` collapse vs `7/30` on `Turbo-4`), 12-prompt native `Ref2VA` (`57.3 s` warm, `0/12` collapse), causal ablations & falsification ledger in [docs/research/round3_silicon_benchmark_report.md](docs/research/round3_silicon_benchmark_report.md), [round2_silicon_benchmark_report.md](docs/research/round2_silicon_benchmark_report.md), and [round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md).*

- **Key `v0.6.0` Round-3 Empirical Breakthroughs (`PROP-20` – `PROP-24`)**:
  - **`PROP-20A/B/D` (Sub-60s Single-4090 Kernels & Lossless `61.7 dB` FP16-Accum VAE)**: Fused Triton `RMSNorm+AdaLN` (`2.88×`, `16.88 → 5.86 ms/blk`), fused Triton `SwiGLU+B4+INT8` (`1.40×`, `-448 MiB`, exact BF16 audio preservation), and lossless `vae_fp16_accumulation=True` (`61.70 dB` PSNR, `13.57 → 9.37 s` compiled VAE, **`11.4 s` warm Stage 3** with async Audio VAE + NVENC).
  - **`PROP-21` (`MC-ARA v2` & `MC-ARA-8B-W4` `NF4`)**: `3,199` unique open-domain bilingual prompts (`50` domains, `320` OOD) + norm-preserving FP64 Ridge init + frozen BF16 `context_embedder+token_refiner` + CKA -> single-file `NF4` safetensors (`3.56 GiB` VRAM, `9.38 s` load via `init_empty_weights`), lifting `VBench-Semantic` `+5.37 pts` (`57.56 → 62.93`) and unlocking **`8 GB` PC Balanced-Gold (`0/8` collapse, `112.5 ms` AV-Sync, `33.9 GiB` Host RAM)**!
  - **`PROP-22` (2-Slot Ring-Buffer `BlockSwapManager`)**: Replaces `pinned_all` with a 2-slot `256`-byte-aligned pinned staging ring + `consume_input=True` + `malloc_trim(0)`, slashing Host RAM **`-10.7 GiB` on 12 GB (`54.9 → 44.2 GiB`)** and **`-23.4 GiB` on 8 GB (`57.3 → 33.9 GiB`)** with `max_abs_diff == 0.0`!
  - **`PROP-23` (`Turbo-8@5` + 12-Prompt `AS-SVD-Turbo v2` + RF Audio Anchor)**: Exact-knot `sig8[[0,2,4,6,7,8]]` + 12-prompt disjoint `AS-SVD-Turbo v2` lets a single RTX 4090 (`67.9 s` warm) beat the 5×4090 PP4 BF16 Teacher on every metric; **`121/121` CUDA unit & contract tests passing (`19.87 s`)**.

### Architecture & Infrastructure Invariants

- **Real Comfy-Org Checkpoint Parity**:
  - Verified Kronecker $B_4^{\otimes k}$ ConvRot orthogonal reconstruction against live `Comfy-Org/MiniMax-H3` checkpoints (`cos = 0.999905–0.999958` for `int8_convrot`, `cos = 0.999664–0.999719` for `w6a8_int8` `split_4_2_off`).
  - Verified `Qwen3-VL-32B NVFP4-AWQ` `[hi, lo]` nibble unpacking, CUTLASS `128×4` scale unswizzle, `int8_tensorwise` `embed_tokens`, and `pre_quant_scale` fusion (`cos = 0.9942–0.9956`), alongside distilled `MC-ARA-4B/8B` adapters (`val_cos = 0.9807 / 0.9843`).
  - Verified `AdalnTableModulation` + `TimestepPassthrough` forward pre-hooks for pruned `adaln_t_table` checkpoints (`33.1B -> 20.1B`) and `num_hidden_layers >= 51` VLM truncation guards.
- **Quantization (`AS-SVD` + PTQ/QAT) & Step Distillation (`SpargeSage-H3` / `FlexAttention` VEDA)**:
  - `PTQEngine` + `QuantizedLinear` supporting `bf16`, `pruned_bf16`, `int8_convrot` (with fused Triton INT8 quant/epilogue & zero-copy audio split), `fp8_scaled`, `w6a8`, `w4a8_convrot`, `w4a8_fwht32_svd`, `nf4`, and activation-aware **`AS-SVD-Turbo`** low-rank outlier compensation with FP32 `time_embedder`.
  - `TurboLoraLoader` supporting `4step` / `8step` / `ref2v` LoRAs across native fused `to_qkv` (`block_diag_3`) and `QuantizedLinear`, `turbo8_6step_tail` exact-knot schedule, `SpargeSage-H3` audio-exempt Triton sparse attention, `SageAttention2`, `FlexAttention VEDA`, and `EasyCache`.
- **Stage 1→2→3 Lifecycle, `1+4 PP4` / `USP` & Reproducible Eval**:
  - Strict Stage 1→2→3 GPU unload lifecycle (plus `--stage-batched` `BatchStageRunner`), pinned-memory async `BlockSwap`, decoder-only FP16 Video VAE + PyAV `h264_nvenc`, and strict FP32 Audio VAE (`wave.open` WAV writer avoiding ZFS `libsndfile` hang).
  - **`1+4` Zero-Swap `PP4` (`pipeline_4gpu`)** teacher + `1+4` Ulysses SP, contention-aware `GPUPool`, `BenchmarkSuite` (`11/11` Tier-1 visual & AV scorers), paired Bootstrap/Wilcoxon statistics, and `iterate optimize` loop.
  - All 4 ModelScope tiers (**`216.694 GB`**) prefetched & verified under `/home/chikaitian/`; **`113/113` tests passing** inside `/home/chikaitian/envs/minimax-h3` (`torch==2.9.1+cu130`, `diffusers==0.43.0`, `transformers==5.27.1`, `sageattention==1.0.6`, `triton==3.5.1`).

---

## 2. Repository Structure & Index

### Core Configuration & Entry Scripts

| Component | Path | Purpose |
|---|---|---|
| **Environment Bootstrap** | [configs/env_setup.sh](configs/env_setup.sh) | Redirects all caches/temp/Conda/Git dirs under `/home/chikaitian/` & sets domestic mirrors (`ModelScope`, `hf-mirror.com`, TUNA) |
| **Conda Setup Script** | [scripts/setup_env.sh](scripts/setup_env.sh) | Creates `/home/chikaitian/envs/minimax-h3` (Python 3.11, `torchao==0.14.1` pin, `diffusers>=0.43.0`, `modelscope>=1.40`) |
| **Weight Manifest & Downloader** | [configs/models_manifest.yaml](configs/models_manifest.yaml), [scripts/download_weights.py](scripts/download_weights.py) | Staged ModelScope manifest (`216.694 GB` across 4 tiers) & 12-stream direct domestic Range chunker |
| **Dual-Compute Plan Schema** | [configs/dual_compute_plan.yaml](configs/dual_compute_plan.yaml) | Plan 1 (Local 5× RTX 4090) vs Plan 2 (Unconstrained H100 cluster) resource & scope schema |
| **24 GB Deploy Profiles** | [rtx4090_24gb_r6_mixw4_zeroswap_diskring_t8_4step.yaml](configs/deploy/rtx4090_24gb_r6_mixw4_zeroswap_diskring_t8_4step.yaml), [rtx4090_24gb_r5_sub50s_gold_t8_4step.yaml](configs/deploy/rtx4090_24gb_r5_sub50s_gold_t8_4step.yaml), [rtx4090_24gb_r5_sub55s_gold_t8_5step.yaml](configs/deploy/rtx4090_24gb_r5_sub55s_gold_t8_5step.yaml), [rtx4090_24gb_r4_sub60s_gold_mcara8b_w4_t8_5step.yaml](configs/deploy/rtx4090_24gb_r4_sub60s_gold_mcara8b_w4_t8_5step.yaml), [rtx4090_24gb_r4_gold_32b_t8_5step.yaml](configs/deploy/rtx4090_24gb_r4_gold_32b_t8_5step.yaml), [rtx4090_24gb_r3_gold_turbo8_5step.yaml](configs/deploy/rtx4090_24gb_r3_gold_turbo8_5step.yaml), [rtx4090_24gb_r3_ref2va_int8_turbo4.yaml](configs/deploy/rtx4090_24gb_r3_ref2va_int8_turbo4.yaml), [rtx4090_24gb_int8.yaml](configs/deploy/rtx4090_24gb_int8.yaml) | Verified 24 GB Round-6 Sub-50s **`Swap=0` `H3-MixW4` Disk-Ring** (`49.4 s` warm, `15.2 GiB` VRAM, `14.8 GiB` RAM, `0/8`), Round-5 INT8 `Turbo-8@4` (`50.6 s`, `0/30`), `Swap=4` `5-Step` (`59.0 s`), Native `32B` (`66.0 s`), native `Ref2VA` (`57.3 s`), & 20-step `EasyCache` |
| **16 / 12 / 8 / `6 GB` PC Profiles** | [pc_16gb_sim_r6_mixw4_zeroswap_diskring_t8_4step.yaml](configs/deploy/pc_16gb_sim_r6_mixw4_zeroswap_diskring_t8_4step.yaml), [pc_16gb_sim_r6_ref2va_mixw4_zeroswap_t4.yaml](configs/deploy/pc_16gb_sim_r6_ref2va_mixw4_zeroswap_t4.yaml), [pc_16gb_sim_r5_mixw4_zeroswap_t8_5step.yaml](configs/deploy/pc_16gb_sim_r5_mixw4_zeroswap_t8_5step.yaml), [pc_16gb_sim_r5_mixw4_ffn_swap6_t8_5step.yaml](configs/deploy/pc_16gb_sim_r5_mixw4_ffn_swap6_t8_5step.yaml), [pc_12gb_sim_r4_diskring_gold_turbo8_5step.yaml](configs/deploy/pc_12gb_sim_r4_diskring_gold_turbo8_5step.yaml), [pc_12gb_sim_r3_ref2va_int8_turbo4.yaml](configs/deploy/pc_12gb_sim_r3_ref2va_int8_turbo4.yaml), [pc_8gb_sim_r4_diskring_mcara8b_w4_turbo8_5step.yaml](configs/deploy/pc_8gb_sim_r4_diskring_mcara8b_w4_turbo8_5step.yaml), [pc_8gb_sim_r3_ref2va_mcara8b_w4_turbo4.yaml](configs/deploy/pc_8gb_sim_r3_ref2va_mcara8b_w4_turbo4.yaml), [pc_6gb_sim_r6_mixw4_diskring_t8_4step.yaml](configs/deploy/pc_6gb_sim_r6_mixw4_diskring_t8_4step.yaml), [pc_6gb_sim_r4_mcara8b_w4_diskring_turbo8_5step.yaml](configs/deploy/pc_6gb_sim_r4_mcara8b_w4_diskring_turbo8_5step.yaml), [pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml](configs/deploy/pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml) | Verified Full-`768p` HD profiles across **16 GB Sub-50s Zero-Swap `H3-MixW4` (`14.69 GiB`, `14.9 GiB` RAM, `#1 VBench 76.00`, `0/30` + `51.8 s` `Ref2VA` `0/12`)**, **12 GB (`8.99 GiB` + `Ref2VA`)**, **8 GB (`5.24 GiB` + `Ref2VA`)**, and **`6 GB` Laptop Sub-60s `H3-MixW4` (`4.54 GiB` VRAM, `9.18 GiB` RAM, `#1 E_warp 0.00595`, `0/30` + `59.8 s` `Ref2VA`)** |
| **Multi-GPU Cluster Profiles** | [multi_5x4090_r6_pp4_mixw4_overlap_4step.yaml](configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_4step.yaml), [multi_5x4090_r6_pp4_mixw4_overlap_3step.yaml](configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_3step.yaml), [multi_5x4090_r6_pp4_int8_overlap_4step.yaml](configs/deploy/multi_5x4090_r6_pp4_int8_overlap_4step.yaml), [multi_5x4090_r5_pp4_int8_fast_t8_4step.yaml](configs/deploy/multi_5x4090_r5_pp4_int8_fast_t8_4step.yaml), [multi_5x4090_r5_pp4_int8_gold_t8_5step.yaml](configs/deploy/multi_5x4090_r5_pp4_int8_gold_t8_5step.yaml), [multi_5x4090_r4_int8_usp_gold_t8_5step.yaml](configs/deploy/multi_5x4090_r4_int8_usp_gold_t8_5step.yaml), [multi_5x4090_pp4_bf16.yaml](configs/deploy/multi_5x4090_pp4_bf16.yaml) | 5× RTX 4090 **`12.78 s/video` `PP4-MixW4` Continuous Wave-4 Overlap (`10.1 GiB/GPU`, `0/30`, `#1 SigLIP 0.3772`, `E_warp 0.00603`)**, `15.3 s` / `17.6 s` `PP4-INT8` Ring, `34.3 s` USP + BF16 Gold Teacher |
| **Build, Disk-Ring & Eval Tools** | [scripts/calibrate_audio_silence_anchor.py](scripts/calibrate_audio_silence_anchor.py), [scripts/export_ring_block_archive.py](scripts/export_ring_block_archive.py), [scripts/verify_disk_ring_parity.py](scripts/verify_disk_ring_parity.py), [scripts/calibrate_as_svd_turbo.py](scripts/calibrate_as_svd_turbo.py), [scripts/export_decoder_only_vae_fp16.py](scripts/export_decoder_only_vae_fp16.py), [scripts/generate_mc_ara_v2_corpus.py](scripts/generate_mc_ara_v2_corpus.py), [scripts/train_mc_ara.py](scripts/train_mc_ara.py), [scripts/export_mc_ara_w4.py](scripts/export_mc_ara_w4.py), [scripts/compute_core30_paired_stats.py](scripts/compute_core30_paired_stats.py), [scripts/run_v050_eval_summary.py](scripts/run_v050_eval_summary.py), [scripts/make_contact_sheet.py](scripts/make_contact_sheet.py) | `PROP-30B` Audio VAE `mu_sil` calibrator, `PROP-26` `disk_ring_buffer` exporter & parity verifier, `AS-SVD-Turbo v2`, FP16 decoder-only VAE, `MC-ARA v2/W4`, `N = 30` paired stats & contact sheets |
| **Prompt Manifests & Runners** | [prompts_smoke.json](configs/eval/prompts_smoke.json), [prompts_core_30.json](configs/eval/prompts_core_30.json), [prompts_ref2va_12.json](configs/eval/prompts_ref2va_12.json), [prompts_calib_disjoint_12.json](configs/eval/prompts_calib_disjoint_12.json), [prompts_r4_ewarp5.json](configs/eval/prompts_r4_ewarp5.json), [prompts_smoke_2.json](configs/eval/prompts_smoke_2.json), [scripts/run_baseline.sh](scripts/run_baseline.sh), [scripts/run_benchmark.sh](scripts/run_benchmark.sh), [scripts/run_iterate_optimize.sh](scripts/run_iterate_optimize.sh) | Bilingual `Core-30` / `Smoke-8` / `Ref2VA-12` / `E_warp-5` / 12-prompt calibration manifests & autonomous runners |
| **Package & Changelog** | [pyproject.toml](pyproject.toml), [CHANGELOG.md](CHANGELOG.md) | Editable Python package (`pythonpath = ["src"]`) & versioned history (`v0.1.0` -> `v1.3.0`) |

### `src/minimax_h3_foundry/` Package Modules

| Subpackage | Modules | Purpose |
|---|---|---|
| **Utils** | [env_guard.py](src/minimax_h3_foundry/utils/env_guard.py), [telemetry.py](src/minimax_h3_foundry/utils/telemetry.py), [gpu_pool.py](src/minimax_h3_foundry/utils/gpu_pool.py) | `/home/chikaitian/` compliance guard, cold/warm/amortized VRAM & RSS telemetry, contention-aware 5-GPU `GPUPool` |
| **Models** | [downloader.py](src/minimax_h3_foundry/models/downloader.py), [checkpoint_io.py](src/minimax_h3_foundry/models/checkpoint_io.py), [adaln_pruner.py](src/minimax_h3_foundry/models/adaln_pruner.py), [text_encoder_adapter.py](src/minimax_h3_foundry/models/text_encoder_adapter.py), [lifecycle_pipeline.py](src/minimax_h3_foundry/models/lifecycle_pipeline.py), [context_ir.py](src/minimax_h3_foundry/models/context_ir.py) | Zero-copy downloader, native fused `to_qkv` I/O, AdaLN pruning, `Qwen3-VL-32B` + `MC-ARA-4B/8B` adapter, Stage 1→2→3 lifecycle (`Turbo-8@6`, NVENC, sequential 8 GB VAE), opt-in Track-B `H3-Context-IR` |
| **Quant** | [convrot.py](src/minimax_h3_foundry/quant/convrot.py), [ptq_engine.py](src/minimax_h3_foundry/quant/ptq_engine.py), [triton_w4p2.py](src/minimax_h3_foundry/quant/triton_w4p2.py), [triton_int8_epilogue.py](src/minimax_h3_foundry/quant/triton_int8_epilogue.py), [qat_ste.py](src/minimax_h3_foundry/quant/qat_ste.py), [triton_w6a8.py](src/minimax_h3_foundry/quant/triton_w6a8.py) | Kronecker $B_4^{\otimes k}$ ConvRot, `W4P2-INT8` (`H3-MixW4` `0.51 B/param` -> cuBLAS INT8), INT8/FP8/W6A8/W4A8/NF4 PTQ, fused Triton INT8 quant/epilogue, zero-copy Split-INT8 audio GEMM, `AS-SVD-Turbo`, QAT-LoRA |
| **Distill** | [turbo_lora.py](src/minimax_h3_foundry/distill/turbo_lora.py), [sparge_sage_triton.py](src/minimax_h3_foundry/distill/sparge_sage_triton.py), [sparse_cache.py](src/minimax_h3_foundry/distill/sparse_cache.py), [ddmd_rcm_trainer.py](src/minimax_h3_foundry/distill/ddmd_rcm_trainer.py) | `4/8-step` & `ref2v` Turbo LoRA loader, pure-Triton audio-exempt `SpargeSage-H3`, SageAttn2 + VEDA + EasyCache guards, D-DMD trainer |
| **Deploy** | [single_gpu_runner.py](src/minimax_h3_foundry/deploy/single_gpu_runner.py), [multi_gpu_runner.py](src/minimax_h3_foundry/deploy/multi_gpu_runner.py) | 24/16/12/8 GB runners with `BlockSwap` + `BatchStageRunner` (`--stage-batched`), `1+4` PP4 & Ulysses SP |
| **Eval** | [visual_metrics.py](src/minimax_h3_foundry/eval/visual_metrics.py), [audio_av_metrics.py](src/minimax_h3_foundry/eval/audio_av_metrics.py), [stats_engine.py](src/minimax_h3_foundry/eval/stats_engine.py), [benchmark_suite.py](src/minimax_h3_foundry/eval/benchmark_suite.py), [iterate_optimize.py](src/minimax_h3_foundry/eval/iterate_optimize.py) | `11/11` Tier-1 visual & AV-sync metrics, paired Bootstrap 95% CI & Wilcoxon stats, resumable 5-GPU `BenchmarkSuite`, `iterate optimize` controller |

### Survey, Architecture, Transfer & Research Reports

| # | Document | Topic |
|---|---|---|
| **01** | [docs/01_minimax_h3_architecture_and_compute.md](docs/01_minimax_h3_architecture_and_compute.md) | MiniMax-H3 architecture breakdown (`20 NFEs` guidance-distilled contract), AdaLN pruning, & PC VRAM/compute ladder (`L0–L7`) |
| **02** | [docs/02_model_comparison_and_benchmarks.md](docs/02_model_comparison_and_benchmarks.md) | Comparison vs `Wan 2.2`, `LTX-2.x`, `HunyuanVideo 1.5`, `Step-Video-T2V` & AV benchmarks |
| **03** | [docs/03_papers_and_ecosystem_projects.md](docs/03_papers_and_ecosystem_projects.md) | MiniMax-H3 optimization ecosystem (`Comfy-Org`, `Unsloth`, `pi-H3`, `FastH3`, `VEDA`, `SageAttention`, `ConvRot`) |
| **04** | [docs/04_large_video_model_pc_deployment_lessons.md](docs/04_large_video_model_pc_deployment_lessons.md) | Six engineering pillars for 14B–33B+ video-audio models on consumer PCs |
| **05** | [docs/05_videomodel_hexareel_transfer_analysis.md](docs/05_videomodel_hexareel_transfer_analysis.md) | Technique extraction from `videomodel` + `HexaReel` Hexagon NPU / Adreno Vulkan architecture compatibility analysis |
| **06** | [docs/06_dual_compute_plan_4090_vs_h100.md](docs/06_dual_compute_plan_4090_vs_h100.md) | Quantitative Plan 1 (5× RTX 4090) vs Plan 2 (Unconstrained H100 cluster) VRAM, MFU, scaling & ROI projections |
| **Survey** | [docs/research/online_survey_2026.md](docs/research/online_survey_2026.md) | 2025–2026 online survey of AV/video models, quantization/sparsity/distillation papers, open-source engines & benchmarks |
| **Proposals** | [docs/research/subagent_a_proposals.md](docs/research/subagent_a_proposals.md), [subagent_a_stage0_v2_proposals.md](docs/research/subagent_a_stage0_v2_proposals.md), [subagent_a_round2_proposals.md](docs/research/subagent_a_round2_proposals.md), [subagent_a_round3_proposals.md](docs/research/subagent_a_round3_proposals.md), [subagent_a_round4_proposals.md](docs/research/subagent_a_round4_proposals.md), [subagent_a_round5_proposals.md](docs/research/subagent_a_round5_proposals.md), [subagent_a_round6_proposals.md](docs/research/subagent_a_round6_proposals.md) | Extra-high-reasoning `subagent A` structured innovation proposals (`PROP-01..PROP-36`) |
| **Gatekeeper** | [docs/research/subagent_b_feasibility.md](docs/research/subagent_b_feasibility.md), [subagent_b_stage0_v2_audit.md](docs/research/subagent_b_stage0_v2_audit.md), [subagent_b_round2_audit.md](docs/research/subagent_b_round2_audit.md), [subagent_b_round3_audit.md](docs/research/subagent_b_round3_audit.md), [subagent_b_round4_audit.md](docs/research/subagent_b_round4_audit.md), [subagent_b_round5_audit.md](docs/research/subagent_b_round5_audit.md), [subagent_b_round6_audit.md](docs/research/subagent_b_round6_audit.md) | `subagent B` VRAM/FLOPs/risk feasibility verdicts (`GO` / `CONDITIONAL` / `NO-GO`) and audit fixes |
| **Round-1 Report** | [docs/research/round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md) | Round-1 8-prompt paired leaderboard, 12/16/24 GB Full-768p breakthroughs, Amdahl profile & falsifications |
| **Round-2 Report** | [docs/research/round2_silicon_benchmark_report.md](docs/research/round2_silicon_benchmark_report.md) | Round-2 8-prompt paired leaderboard (`24/16/12/8 GB` Full-768p HD), `SpargeSage-H3`, `Turbo-8@6`, `MC-ARA-4B/8B` & falsifications |
| **Round-3 Report** | [docs/research/round3_silicon_benchmark_report.md](docs/research/round3_silicon_benchmark_report.md) | Round-3 (`v0.6.0`) Sub-60s Single-4090, `67.9 s` Teacher-Beating `Turbo-8@5` + `AS-SVD v2`, `33.9 GiB` 8 GB PC (`0/8` collapse), `MC-ARA-8B-W4` & Falsifications |
| **`v1.0.0` Report** | [docs/research/v1_0_0_publication_benchmark_report.md](docs/research/v1_0_0_publication_benchmark_report.md) | `v1.0.0` Publication Verification: Full `N = 30` Bilingual Paired Leaderboard (`24 / 16 / 12 / 8 GB` vs `5×4090 PP4 BF16` Gold Teacher, Bootstrap/Wilcoxon Stats) & `24/12 GB` Native `Ref2VA` |
| **`v1.1.0` Report** | [docs/research/round4_v1_1_0_silicon_report.md](docs/research/round4_v1_1_0_silicon_report.md) | `v1.1.0` Round-4 Breakthroughs: `6 GB` Laptop (`4.54 GiB` VRAM / `< 10 GiB` interactive RAM) `Core-30`, Sub-35s `4×4090` INT8 Ulysses SP + 4-GPU Tile-Parallel VAE, Sub-60s Single-4090 Balanced-Gold, `8 GB` `< 10.2 GiB` RAM `disk_ring_buffer` & `8 GB` `Ref2VA` |
| **`v1.2.0` Report** | [docs/research/round5_v1_2_0_silicon_report.md](docs/research/round5_v1_2_0_silicon_report.md) | `v1.2.0` Round-5 Breakthroughs: Sub-16s (`15.3 s`) & Sub-18s (`17.6 s`) `5×4090` `PP4-INT8` Continuous Ring (`0/30` collapse, `7.2 GiB` RAM), `16 GB` Zero-Swap `H3-MixW4` (`#1 VBench 75.96`, `#1 Turbo E_warp 0.00626`), Sub-50s `24 GB` `0/30` Zero-Collapse (`mu_sil` anchor), & Sub-60s `6 GB` Laptop Native `Ref2VA` |
| **`v1.3.0` Report** | [docs/research/round6_v1_3_0_silicon_report.md](docs/research/round6_v1_3_0_silicon_report.md) | **`v1.3.0` Round-6 Breakthroughs: `12.78 s/video` (`19.1×` Teacher) `5×4090` `PP4-MixW4` Continuous Wave-4 Overlap (`10.1 GiB/GPU`, `0/30`, `#1 SigLIP 0.3772`), Sub-50s `16 GB` Zero-Swap (`49.4 s`, `14.9 GiB` RAM, `#1 VBench 76.00`, `0/30`), Sub-60s `6 GB` Laptop (`57.9 s`, `4.54 GiB` VRAM, `9.18 GiB` RAM, `#1 E_warp 0.00595`, `0/30`), `51.8 s` `16 GB` Zero-Swap `Ref2VA` (`0/12`) & `41.5 s` `3-NFE` Preview** |

### Unit & Contract Test Suite (`145/145` Passing on Live CUDA)

- [tests/test_env_and_paths.py](tests/test_env_and_paths.py) — `/home/chikaitian/` storage compliance, domestic mirror & `.gitignore` checks
- [tests/test_adaln_and_shapes.py](tests/test_adaln_and_shapes.py) — AdaLN pruning, `adaln_t_table`, `turbo8_6step_tail`, `turbo8_5step_tail`, modality tags, `align_num_frames`, `audio_latent_num_frames`
- [tests/test_quant_convrot_ste.py](tests/test_quant_convrot_ste.py) — Kronecker ConvRot / FWHT orthogonality, LSQ grad scale, FP32 `temb`, `NVFP4-AWQ` unswizzle
- [tests/test_distill_and_cache.py](tests/test_distill_and_cache.py) — `TurboLoraLoader` fused projection patching, `<=4`-step cache guard, `VEDA` audio-token exemption, D-DMD smoke
- [tests/test_lifecycle_and_memcap.py](tests/test_lifecycle_and_memcap.py) — Stage 1→2→3 unload invariants, 16 GB `free_mib>=16384` cap, `BlockSwap`, `1+4` packed FP8 USP
- [tests/test_eval_stats_and_loop.py](tests/test_eval_stats_and_loop.py) — Paired Bootstrap 95% CI, Wilcoxon, JSON schema, `iterate optimize` accept/rollback convergence
- [tests/test_round2_wave_a.py](tests/test_round2_wave_a.py) — `SpargeSage-H3` Triton OOB tail masking & audio exemption, fused Triton INT8 quant/epilogue, contiguous audio split, `turbo8_6step_tail`
- [tests/test_mc_ara_and_batch_stage.py](tests/test_mc_ara_and_batch_stage.py) — `MultiLayerGatedAdapter`, `_Int8StudentLinear`, `BatchStageRunner` strict stage-unload contract & telemetry
- [tests/test_round3_phase1.py](tests/test_round3_phase1.py) — `PROP-20A/B/C/D` fused Triton `AdaLN` / `SwiGLU-B4-INT8` / `FP8-PV`, `PROP-21` norm-preserving `MC-ARA v2`, `PROP-22` bit-exact 2-slot `ring_buffer` `BlockSwap`, `PROP-23` `turbo8_5step_tail` exact knots
- [tests/test_round4.py](tests/test_round4.py) — `PROP-25A` exact token-space `t±1` temporal pinning, `PROP-26B/C` zero-copy `preadv` + streaming metadata parser, `PROP-27A` Line-815 `"b4_kronecker"` & `triton_qkv_qknorm_rope_hnd_fwd` parity, `PROP-28` bit-exact streaming `uint8` Video VAE & Round-4 deploy profile invariants
- [tests/test_round5.py](tests/test_round5.py) — `PROP-29` continuous ring tick scheduler (`step_stride=max(M, P)`), `PROP-30A/B` `turbo8_4step_tail` & silence-attractor anchor monotonicity, `PROP-31` `W4P2-INT8` Triton bit-exactness & BF16 LoRA preservation, `PROP-32A/B` fused FFN residual-add & exact-frame streaming NVENC callback, and Round-5 deploy profile invariants
- [tests/test_round6.py](tests/test_round6.py) — `PROP-33B` coalesced `uint16` `triton_w4p2` signed-nibble bit-exactness & 2-slot owner-cache invalidation (`Fix 33-3/4`), `PROP-34A` zero-bubble Continuous Wave-4 Refill Ring scheduler causality & early tick-15 emission (`Fix 34-1`), `PROP-36A` `turbo8_3step_tail` exact knots, and Round-6 deploy profile invariants

---

## 3. Quickstart

```bash
# 1. Load /home/chikaitian/ environment & domestic mirror settings
source /home/chikaitian/project/minimax-h3-foundry/configs/env_setup.sh

# 2. Run full unit & CUDA contract test suite (145/145)
/home/chikaitian/envs/minimax-h3/bin/python -m pytest tests/ -v

# 3. Run 5x RTX 4090 12.78 s/video PP4-MixW4 Continuous Wave-4 Overlap (10.1 GiB/GPU, 7.2 GiB RAM, 0/30 collapse)
/home/chikaitian/envs/minimax-h3/bin/python -m minimax_h3_foundry.eval.benchmark_suite \
  --profile configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_4step.yaml \
  --manifest configs/eval/prompts_core_30.json \
  --run-id core30_5x4090_pp4_mixw4_overlap --gpus 0,1,2,3,4

# 4. Run 16 GB Consumer PC Sub-50s TRUE Zero-Swap H3-MixW4 Disk-Ring (14.69 GiB VRAM, 14.9 GiB RAM, #1 VBench 76.00)
/home/chikaitian/envs/minimax-h3/bin/python -m minimax_h3_foundry.eval.benchmark_suite \
  --profile configs/deploy/pc_16gb_sim_r6_mixw4_zeroswap_diskring_t8_4step.yaml \
  --manifest configs/eval/prompts_core_30.json \
  --run-id core30_16gb_mixw4_zeroswap_diskring --gpus 0 --stage-batched

# 5. Run 6 GB Laptop Sub-60s H3-MixW4 Disk-Ring (4.54 GiB VRAM, 9.18 GiB RAM, #1 E_warp 0.00595, 0/30 collapse)
/home/chikaitian/envs/minimax-h3/bin/python -m minimax_h3_foundry.eval.benchmark_suite \
  --profile configs/deploy/pc_6gb_sim_r6_mixw4_diskring_t8_4step.yaml \
  --manifest configs/eval/prompts_core_30.json \
  --run-id core30_6gb_laptop_mixw4_diskring --gpus 0 --stage-batched

# 6. Generate leaderboard summary & verify zero broken README links
/home/chikaitian/envs/minimax-h3/bin/python scripts/run_v050_eval_summary.py --check-readme
```
