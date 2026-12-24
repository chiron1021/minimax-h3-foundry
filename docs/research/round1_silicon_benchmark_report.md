# Round-1 Real-Silicon Benchmark & Consumer PC Breakthrough Report (`v0.4.0`)

> **Date**: `2026-12-24` | **Hardware**: `5× NVIDIA RTX 4090 24 GB` (Host RAM `512 GB`, CUDA `13.0`, `torch 2.9.1+cu130`, `diffusers 0.43.0`, `sageattention 1.0.6`)  
> **Evaluation Suite**: `configs/eval/prompts_smoke.json` (8 bilingual English/Mandarin prompts covering foley physics, Mandarin speech, cello music, dynamic lighting, anime, and camera motion; `768×1344`, `124 frames @ 24fps` = `5.17s` joint stereo audio + HD video; **`11/11` Tier-1 offline scorers**, `missing_backbones: []`, paired 1,000-resample Bootstrap 95% CI & Wilcoxon signed-rank vs. `5×4090 1+4 PP4 BF16 Gold Teacher`).

---

## 1. Full 8-Prompt Bilingual Paired Leaderboard (`768×1344`, `124f @ 24fps`)

| System / Deployment Profile | Peak VRAM (Host RAM) | E2E Latency (vs. Teacher) | VBench-16 Total (Qual / Sem) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (SNR) | AV-Sync ↓ | Audio Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.24 GiB/GPU` (`~68 GiB`) | `240.5 s`* (`549.9 s` cold) | `75.23` (`77.57 / 65.87`) | `20.12` | `0.00588` | `0.3474` | `-21.34 dB` (`23.45`) | `277.5 ms` | `0 / 8` |
| **24 GB `INT8 Swap6` 20-step `EasyCache` (`rtx4090_24gb_int8`)** | `21.80 GiB` (`43.1 GiB`) | `360.7 s` (`15.69 s/NFE`) | `75.32` (`77.67 / 65.90`) | `20.11` | **`0.00579`** | `0.3336` | `-21.72 dB` (`23.66`) | `338.8 ms` | `0 / 8` |
| **24 GB `INT8 Swap9` + `Turbo-8` (`rtx4090_24gb_int8_turbo8`)** | `21.75 GiB` (`45.0 GiB`) | `211.6 s` (**`100%` win**) | `73.75` (`62.5%` win, `p=0.95`) | **`20.22`** (**`75%` win**) | `0.01092` | **`0.3635`** (**`62.5%` win**) | **`-18.78 dB`** (**`100%` win**) | `330.0 ms` | `0 / 8` |
| **24 GB `INT8 Swap9` + `Turbo-4` (`rtx4090_24gb_int8_turbo4`)** | `21.75 GiB` (`45.0 GiB`) | `142.3 s` (**`100%` win**) | `76.19` (`79.46 / 63.08`) | `19.86` | `0.01711` | `0.2818` | `-21.48 dB` (**`25.15`**) | `322.5 ms` | `0 / 8` |
| **16 GB PC `INT8 Swap30` + `Turbo-4` (`pc_16gb_sim_int8_768p_turbo4`)** | **`13.65 GiB`** (`54.4 GiB`) | **`139.1 s`** (**`100%` win**) | `76.15` (`79.47 / 62.90`) | `19.86` | `0.01708` | `0.2818` | `-21.48 dB` (**`25.15`**) | `322.5 ms` | `0 / 8` |
| **16 GB PC `W6A8 Swap26` + `AS-SVD-Turbo` + `Turbo-4`** | **`14.21 GiB`** (**`40.0 GiB`**) | `169.2 s` (**`100%` win**) | **`77.23`** (**`80.37 / 64.64`, `75%` win**) | `19.89` | `0.01656` | `0.2942` | `-21.68 dB` (`24.39`) | **`247.5 ms`** (**#1 overall!**) | `0 / 8` |

*\*5×4090 PP4 Teacher amortizes `m_batch=4` across 4 DiT GPUs (`240.5 s/prompt`); a single cold prompt takes `549.9 s`. All single-GPU runs execute strictly on 1× RTX 4090 under real or simulated (`set_per_process_memory_fraction`) consumer VRAM budgets.*

---

## 2. Consumer PC VRAM Frontier: Full `768×1344` HD Down to `12 GB` (`smoke_01` Gate)

By combining `PROP-09` (hoisted `token_refiner`, `8192`-row chunked SwiGLU FFN, zero-dequant fused `2*M_aud` Split-INT8 audio GEMM), `PROP-11` (native fused `attn.to_qkv` + exact block-diagonal `block_diag_3` QKV LoRA saving `0.940 GiB`), `BlockSwapManager` module-ID shadow restoration (fixing a `3.4 GiB` FFN leak), and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (reclaiming `2.3 GiB` fragmentation), **full `768×1344 124f` HD MiniMax-H3 runs losslessly all the way down to a `12 GB` consumer GPU (`RTX 4070 / 3060 12GB`)**:

| Consumer PC Tier (Strict Cap) | Profile | Peak VRAM (Stage 1 / 2 / 3) | Host RAM | E2E Latency | VBench-16 | PickScore | CLAP | Audio RMS | AV-Sync |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **24 GB (`RTX 4090`)** | `INT8 Swap9 Turbo-4` | `21.74 GiB` (`15.0 / 21.7 / 9.4`) | `43.9 GiB` | `142.2 s` | `88.14` | `20.30` | `0.3386` | `-30.06 dB` | `170 ms` |
| **16 GB (`<= 15.29 GiB`, `4080 / 5070 Ti`)** | `INT8 Swap30 Turbo-4` | **`13.64 GiB`** (`8.6 / 13.6 / 9.4`) | `53.3 GiB` | `153.2 s` | `88.16` | `20.31` | `0.3386` | `-30.06 dB` | `170 ms` |
| **16 GB (`<= 15.29 GiB`, `4080 / 5070 Ti`)** | `W6A8 Swap26 + AS-SVD + T4` | **`14.21 GiB`** (`8.6 / 14.2 / 9.4`) | **`39.5 GiB`** | `167.0 s` | **`88.59`** | **`20.52`** | **`0.3512`** | **`-29.84 dB`** | **`30 ms`** |
| **16 GB (`<= 15.29 GiB`, `4080 / 5070 Ti`)** | `INT8 Swap30 Turbo-8` | **`13.64 GiB`** (`8.6 / 13.6 / 9.4`) | `53.4 GiB` | `210.9 s` | `87.24` | **`20.64`** | **`0.5165`** | `-33.03 dB` | `500 ms` |
| **12 GB (`<= 11.29 GiB`, `4070 / 3060 12G`)** | `INT8 Swap38 Turbo-4` | **`10.56 GiB`** (`8.6 / 10.6 / 9.4`) | `54.5 GiB` | **`144.0 s`** | `88.14` | `20.29` | `0.3386` | `-30.06 dB` | `170 ms` |
| **12 GB (`<= 11.29 GiB`, `4070 / 3060 12G`)** | `W6A8 Swap36 + AS-SVD + T4` | **`11.10 GiB`** (`8.6 / 11.1 / 9.4`) | **`39.5 GiB`** | `180.3 s` | **`88.61`** | **`20.53`** | **`0.3512`** | **`-29.84 dB`** | **`30 ms`** |

- **99.7% Async PCIe Hiding**: Moving from `BlockSwap=9` (`24 GB`, `97.71 s` Stage-2) to `BlockSwap=38` (`12 GB`, `98.00 s` Stage-2) cuts peak VRAM by **`11.18 GiB` (`51.4%`)** for only **`+0.29 seconds`** of Stage-2 overhead!
- **`PROP-12 AS-SVD-Turbo` Causal Proof** (`183.2 MiB`, calibrated strictly on disjoint `core_01..04`): On held-out `smoke_01` (`16 GB 768p W6A8 Turbo-4`), `AS-SVD-Turbo` improved `VBench-16` (`87.69 → 88.59`), `CLAP` (`0.3262 → 0.3512`), `RMS` (`-30.69 → -29.84 dB`), `RAFT E_warp` (`0.00497 → 0.00442`), and `AV-Sync` (`190 → 30 ms`, `6.3×` tighter!) with zero speed penalty. Across all 8 prompts, it achieved the **#1 `VBench-16` (`77.23`, `+1.99` over BF16 Teacher)** and **#1 `AV-Sync` (`247.5 ms`, `-30 ms` tighter than BF16 Teacher)**.

---

## 3. Exact Measured Amdahl's Law Hardware Profile (`24 GB INT8 Swap9 Turbo-4`, `768×1344`, `124f`)

| Pipeline Stage / Operator | Measured Latency | Share | Key Round-2 Optimization Target |
|---|---:|---:|---|
| **Stage 1 (`Qwen3-VL-32B NVFP4-AWQ`)** | `11.9 – 14.5 s` | `8.5%` | `PROP-18` `MC-ARA-4B/8B` distillation (`→ 1.6–2.4 s`, unlocks `8 GB` PC!) |
| **Stage 2 Cold DiT Load** | `15.5 s` | `11.0%` | `PROP-17` pinned-RAM warm lifecycle cache (`→ < 1.2 s` warm) |
| **Stage 2 Compute — `SageAttention2` (`56×37800×128`)** | `7.30 s/NFE` (`146.0 ms/blk`) | **`48.7%` of NFE** | `PROP-15` `SpargeSage-H3` pure-Triton audio-exempt block-sparse (`→ ~3.5–4.1 s/NFE`) |
| **Stage 2 Compute — Chunked SwiGLU FFN + LoRA** | `4.59 s/NFE` (`91.8 ms/blk`) | `30.6%` of NFE | `PROP-15` contiguous split + fused Triton quant/rescale epilogue |
| **Stage 2 Compute — Fused `to_qkv` (`5376→21504`) + LoRA** | `2.13 s/NFE` (`42.6 ms/blk`) | `14.2%` of NFE | `PROP-15` fused Triton quant/epilogue |
| **Stage 2 Compute — `to_out` (`7168→5376`) + LoRA** | `0.93 s/NFE` (`18.7 ms/blk`) | `6.2%` of NFE | `PROP-15` fused Triton quant/epilogue |
| **Stage 2 Compute — `b4_kronecker` (`bs=256`, Tensor Core)** | `0.22 s/NFE` (`0.9–1.2 ms/blk`) | `1.5%` of NFE | Already hardware-saturated (`0.92 ms/blk`) |
| **Stage 3 — `load_vaes`** | `7.29 s` | `5.2%` | `PROP-17` decoder-only FP16 safetensors (`4.51 GiB`) + pinned cache |
| **Stage 3 — `video_vae_decode` (`36-layer ViT3D FP16`)** | `14.90 s` | `10.6%` | `PROP-17` FP16-acc + fused QKV + SageAttn + `overlap=32` |
| **Stage 3 — `audio_vae_decode` (`FP32`)** | `0.46 s` | `0.3%` | Side-stream overlap on `>= 16 GB` |
| **Stage 3 — `write_mp4` (CPU FP32 + `libx264`)** | `6.61 s` | `4.7%` | `PROP-17` GPU `uint8` + hardware `h264_nvenc` (`→ ~0.4 s`) |

---

## 4. Round-1 Empirical Falsification Ledger (Never Re-Introduce)

1. **`_Int8VAELinear` on ViT3D Video VAE Decoder**: Microbenchmarked at `3.67 s` vs. `1.62 s` FP16 (**`2.26×` SLOWER**) and `PSNR = 35.75 dB` (`< 40 dB` gate). Disabled (`vae_int8_decoder: false`).
2. **Naive `triton_w6a8 v1` (`64×128/4w`, `BLOCK_K=32`, FP32 scale in K-loop)**: Microbenchmarked across all 4 H3 shapes at `0.64×–0.92×` vs. cuBLAS BF16 + `9.6 s` CPU repack stall. Gated opt-in (`use_triton_w6a8: false`).
3. **Turbo LoRA Rank Truncation (`r=128 → 64`)**: Thin QR-SVD spectral analysis proved Comfy-Org Turbo-4/8 LoRAs are full-rank dense (`r=64` retains only `92.1%–93.9%` energy, min `80.5%`). Retained exact `r=128` `block_diag_3`.
4. **512p `turbo_4step_v1.0_768p` Audio Loudness Collapse (`-45.15 dB`)**: Controlled ablations proved the `-45 dB` drop at `512p` was caused by running the `768p`-trained 4-step LoRA out-of-resolution — running at native `768×1344` inside `16 GB` (`13.64–14.21 GiB`) immediately restored `-29.8 to -30.7 dB` (`+15 dB`, `0/8` collapse).
5. **Track-B `PROP-14` (`H3-Context-IR` `deterministic_template`)**: Boosted Mandarin speech (`smoke_02` CLAP `+0.062`, SNR `+7.0 dB`, AV-Sync `-50 ms`) but suppressed ambient foley (`smoke_01` RMS `-30.1 → -46.6 dB`). Kept strictly opt-in (`context_ir_mode: "none"` default).
