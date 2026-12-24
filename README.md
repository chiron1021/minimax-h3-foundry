# `minimax-h3-foundry`

> **MiniMax-H3 Quantization (PTQ/QAT), Step Distillation, Multi-GPU USP/PP4 Deployment & Reproducible Audio-Video Benchmarking**  
> **Repository**: [`chiron1021/minimax-h3-foundry`](https://github.com/chiron1021/minimax-h3-foundry) | **Version**: `v0.5.0` | **Local Path**: `/home/chikaitian/project/minimax-h3-foundry`

`minimax-h3-foundry` is an end-to-end engineering, quantization, distillation, and benchmarking suite for **MiniMax-H3 (`33.1B` joint video-audio DiT + `Qwen3-VL-32B` + Visual/Audio VAEs)** delivering **full `768×1344 124f @ 24fps` HD joint video + 44.1 kHz audio** across **ALL FOUR consumer PC GPU tiers**:
- **24 GB Workstation / Consumer GPU (`RTX 4090 / 3090`)**: **`63.9 s` warm (`66.6 s` amort, `3.61×` faster than 5×4090 BF16 Teacher)** with **`SpargeSage-H3`**, fused Triton INT8 epilogue, `INT8 AS-SVD-Turbo`, and opt-in `torch.compile` FP16 decoder-only VAE + `h264_nvenc` (**#1 `VBench-16 77.66`**).
- **16 GB & 12 GB Consumer PC Simulated Budgets (`RTX 4080 / 5070 Ti` `<= 15.29 GiB`, `RTX 4070 / 3060 12GB` `<= 11.29 GiB`)**: **`12.96 GiB` / `9.85 GiB` peak VRAM** — `Turbo-8@6 + INT8 AS-SVD + SpargeSage 0.35` runs in **`89.4 s` warm (`92.1 s` amort)** on a **12 GB GPU** while **BEATING the 5×4090 PP4 BF16 Teacher on 4/4 key metrics** (`VBench 75.61`, `PickScore 20.30`, **#1 `CLAP 0.3772`**, `AV-Sync 236.2 ms`, `0/8` collapse); `Turbo-4` hits **`68.1 s` warm** with **#1 `AV-Sync 220.0 ms`**!
- **8 GB Consumer PC UNLOCKED (`RTX 4060 / 3070 8GB`, strict `<= 7.49 GiB` cap)**: **`6.16 GiB` peak VRAM (`S1=5.2 / S2=5.2 / S3=6.2 GiB`)** at **full `768×1344 124f` HD** via **`MC-ARA-4B`** (`val_cos = 0.9807`), `BlockSwap=50`, `Fix 18-1` freed `video_embeds`, and sequential `Stage 3a/3b` — **`74.4 s` warm (`81.7 s` amort, `2.94×` faster than Teacher)** with `VBench-16 76.99` (`81.55` Quality), `RAFT E_warp 0.00744`, `CLAP 0.3262`, and `AV-Sync 275.0 ms`!
- **5× RTX 4090 Heterogeneous Cluster (`multi_5x4090`)**: `GPU 0` Encoder/Dual-VAE + `GPU 1..4` zero-swap `1+4` PP4 (`pipeline_4gpu`, `m_batch=4`) or `1+4` FP8/BF16 Ulysses Sequence Parallelism and 2-phase 5-GPU `GPUPool` + `BatchStageRunner` paired evaluation.

---

## 1. Key `v0.5.0` Breakthroughs & Round-2 Full 8-Prompt Paired Results

### Full 8-Prompt Bilingual Paired Leaderboard (`prompts_smoke.json`, `768×1344`, `124f @ 24fps`, `11/11` Tier-1 Scorers)

| Tier / Profile | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.51G` (`16.5/16.2/10.3`) | `35.0G` | `240.5 s`* | `75.23` (`77.57/65.87`) | `20.12` | `0.00588` | `0.3474` | `-21.34` (`23.45`) | `277.5 ms` | `0/8` |
| *R1 Ref*: 24 GB `INT8 Swap9` + `Turbo-4` | `21.75G` (`15.0/21.7/9.4`) | `45.0G` | `142.3 s` | `76.19` (`79.46/63.08`) | `19.86` | `0.01711` | `0.2818` | `-21.48` (`25.15`) | `322.5 ms` | `0/8` |
| **24 GB `INT8` + `Sparge 0.45` + `AS-SVD` + `Turbo-8@6`** | `21.14G` (`15.0/21.1/8.3`) | `44.4G` | `99.5 s` (`110.9` / **`95.7`**) | `75.97` (`78.37/66.35`) | **`20.31`** | **`0.00876`** | `0.3518` | `-19.47` (`20.78`) | `298.8 ms` | `0/8` |
| **16 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-8@6`** | `12.96G` (`8.6/13.0/7.0`) | `53.9G` | `98.5 s` (`115.2` / **`92.9`**) | `75.72` (`78.14/66.03`) | **`20.31`** | `0.00908` | **`0.3772`** | `-19.17` (`20.81`) | `236.2 ms` | `0/8` |
| **12 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-8@6`** | **`9.85G`** (`8.6/9.8/7.0`) | `54.9G` | `92.1 s` (`111.2` / **`89.4`**) | `75.61` (`78.08/65.74`) | `20.30` | `0.00900` | **`0.3772`** | `-19.17` (`20.81`) | `236.2 ms` | `0/8` |
| **24 GB `INT8` + `Sparge 0.35` + `AS-SVD` + `CompVAE` + `Turbo-4`** | `21.14G` (`15.0/21.1/7.6`) | `44.5G` | **`66.6 s`** (`85.2` / **`63.9`**) | **`77.66`** (`80.66/65.63`) | `19.97` | `0.01716` | `0.3092` | `-21.96` (**`25.96`**) | `248.8 ms` | `0/8` |
| **16 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-4`** | `12.96G` (`8.6/13.0/7.0`) | `53.8G` | `78.1 s` (`94.4` / **`72.7`**) | `77.62` (`80.65/65.52`) | `19.96` | `0.01717` | `0.3092` | `-21.96` (**`25.96`**) | `250.0 ms` | `0/8` |
| **12 GB PC `INT8` + `Sparge 0.35` + `Turbo-4`** | **`9.80G`** (`8.6/9.8/7.0`) | `54.7G` | `70.4 s` (`86.3` / **`68.1`**) | `77.41` (`80.39/65.49`) | `19.90` | `0.01719` | `0.2993` | `-21.99` (`25.89`) | **`220.0 ms`** | `0/8` |
| **16 GB PC `W6A8` + `Sparge 0.35` + `AS-SVD` + `Turbo-4`** | `13.46G` (`8.6/13.5/7.0`) | **`40.0G`** | `115.2 s` (`129.1` / `113.3`) | `77.08` (`80.28/64.28`) | `19.93` | `0.01713` | `0.2843` | `-20.72` (`24.76`) | `343.8 ms` | `0/8` |
| **8 GB PC `INT8 Swap50` + `Sparge 0.35` + `MC-ARA-4B` + `Turbo-4`** | **`6.16G`** (`5.2/5.2/6.2`) | `57.3G` | **`81.7 s`** (`103.6` / **`74.4`**) | `76.99` (`81.55/58.76`) | `19.92` | **`0.00744`** | `0.3262` | `-22.91` (`21.07`) | `275.0 ms` | `1/8`† |
| **24 GB `INT8` + `Sparge 0.35` + `AS-SVD` + `MC-ARA-8B` + `Turbo-8@6`** | `21.14G` (`16.9/21.1/8.3`) | `44.4G` | `96.5 s` (`110.0` / **`92.0`**) | `73.12` (`77.01/57.56`) | `19.81` | `0.00958` | `0.3418` | `-20.87` (`17.63`) | **`200.0 ms`** | `0/8` |

*\*5×4090 PP4 Teacher amortizes `m_batch=4` across 4 DiT GPUs (`549.9 s` single cold). †On `8 GB PC`, 7/8 prompts achieved loud, crisp audio (`-8.84` to `-27.31 dB`); only `smoke_01` ambient rain was quiet (`-48.43 dB`). Full causal ablations & falsification ledger in [docs/research/round2_silicon_benchmark_report.md](docs/research/round2_silicon_benchmark_report.md) and [docs/research/round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md).*

- **Key `v0.5.0` Round-2 Empirical Breakthroughs (`PROP-15` – `PROP-19`)**:
  - **`PROP-15` (`SpargeSage-H3` + Fused Triton INT8 Quant/Epilogue)**: Pure-Triton audio-exempt block-sparse attention (`step0=0.65 / steps1+=0.35`, 100% dense Text+Audio Zone B1/B2 protection) + fused Triton INT8 quant/rescale epilogue (`1.60×`) cut Stage-2 Turbo-4 from `92.5 s → 45.1 s` (**`2.05×` faster**) while raising `VBench-16` (`76.19 → 77.66`) and tightening `AV-Sync` (`322.5 → 248.8 ms`).
  - **`PROP-16` (`INT8 AS-SVD-Turbo` + `Turbo-8@6` Exact-Knot Tail Schedule)**: Disjoint `calib_01..06` `INT8 AS-SVD-Turbo` (`183.2 MiB`, causal `+0.010` CLAP / `+0.21` VBench at `0.0 s` overhead) + `sig8[[0,2,4,5,6,7,8]]` 6-step tail schedule lets a **12 GB consumer GPU (`9.85 GiB`)** beat the 5×4090 BF16 Teacher on `VBench`, `PickScore`, `CLAP` (**`0.3772`**), `RMS`, and `AV-Sync` at **`2.61×` speed**.
  - **`PROP-17` (Sub-20s Stage 3)**: FP16 decoder-only Video VAE (`accelerate.init_empty_weights(include_buffers=False)`, `-9.7 s` cold load, zero warnings) + GPU `uint8` D2H (`-3.9 GiB`) + PyAV `h264_nvenc` (`0.90 s`) + opt-in `torch.compile` VAE decoder (`17.14 s → 13.57 s`, **`15.0 s` warm Stage 3**).
  - **`PROP-18` (`MC-ARA-4B/8B` & `8 GB` Consumer PC Unlock)**: Distilled `Qwen3-VL-4B` (`val_cos = 0.9807`) and `Qwen3-VL-8B` (`val_cos = 0.9843`) multi-layer gated adapters on `1,200` disjoint bilingual+vision targets; combined with `Fix 18-1` freed `video_embeds` and sequential `Stage 3a/3b` to run **full `768×1344 124f` HD in `6.16 GiB` peak VRAM (`74.4 s` warm)**!
  - **`PROP-19` (`BatchStageRunner`) & `113/113` Tests Passing**: Stage-batched shard execution (`--stage-batched`) with strict `check_stage_released(..., strict=True)`, `cold / warm / amortized` telemetry, and **`113/113` unit & CUDA contract tests passing (`15.71 s`)**.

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
| **24 GB Deploy Profiles** | [rtx4090_24gb_int8_sparge35_assvd_compiled_turbo4.yaml](configs/deploy/rtx4090_24gb_int8_sparge35_assvd_compiled_turbo4.yaml), [rtx4090_24gb_int8_sparge35_assvd_turbo8_6step.yaml](configs/deploy/rtx4090_24gb_int8_sparge35_assvd_turbo8_6step.yaml), [rtx4090_24gb_int8_sparge_assvd_turbo8_6step_mcara8b.yaml](configs/deploy/rtx4090_24gb_int8_sparge_assvd_turbo8_6step_mcara8b.yaml), [rtx4090_24gb_int8.yaml](configs/deploy/rtx4090_24gb_int8.yaml) | Verified 24 GB Fast (`63.9 s` warm), Balanced-Gold (`Turbo-8@6`), `MC-ARA-8B`, and 20-step `EasyCache` profiles |
| **16 / 12 / 8 GB PC Profiles** | [pc_16gb_sim_int8_sparge_assvd_768p_turbo8_6step.yaml](configs/deploy/pc_16gb_sim_int8_sparge_assvd_768p_turbo8_6step.yaml), [pc_16gb_sim_int8_sparge_assvd_768p_turbo4.yaml](configs/deploy/pc_16gb_sim_int8_sparge_assvd_768p_turbo4.yaml), [pc_16gb_sim_w6a8_sparge35_assvd_768p_turbo4.yaml](configs/deploy/pc_16gb_sim_w6a8_sparge35_assvd_768p_turbo4.yaml), [pc_12gb_sim_int8_sparge35_assvd_768p_turbo8_6step.yaml](configs/deploy/pc_12gb_sim_int8_sparge35_assvd_768p_turbo8_6step.yaml), [pc_12gb_sim_int8_sparge_768p_turbo4.yaml](configs/deploy/pc_12gb_sim_int8_sparge_768p_turbo4.yaml), [pc_8gb_sim_int8_sparge_768p_turbo4_mcara4b.yaml](configs/deploy/pc_8gb_sim_int8_sparge_768p_turbo4_mcara4b.yaml) | Verified Full-`768p` HD profiles across **16 GB**, **12 GB**, and **8 GB (`6.16 GiB` peak!)** consumer PCs |
| **Multi-GPU Cluster Profiles** | [multi_5x4090_pp4_bf16.yaml](configs/deploy/multi_5x4090_pp4_bf16.yaml), [multi_5x4090_usp_bf16.yaml](configs/deploy/multi_5x4090_usp_bf16.yaml) | 5× RTX 4090 zero-swap `1+4 PP4` Gold Teacher & `1+4` Ulysses Sequence Parallelism |
| **Round-2 Build & Eval Tools** | [scripts/calibrate_as_svd_turbo.py](scripts/calibrate_as_svd_turbo.py), [scripts/export_decoder_only_vae_fp16.py](scripts/export_decoder_only_vae_fp16.py), [scripts/train_mc_ara.py](scripts/train_mc_ara.py), [scripts/run_v050_eval_summary.py](scripts/run_v050_eval_summary.py), [scripts/make_contact_sheet.py](scripts/make_contact_sheet.py) | Disjoint `INT8/W6A8 AS-SVD-Turbo` calibrator, FP16 decoder-only VAE exporter, `MC-ARA-4B/8B` trainer, leaderboard & visual contact sheets |
| **Prompt Manifests & Runners** | [prompts_smoke.json](configs/eval/prompts_smoke.json), [prompts_core_30.json](configs/eval/prompts_core_30.json), [prompts_ref2va_12.json](configs/eval/prompts_ref2va_12.json), [prompts_calib_disjoint.json](configs/eval/prompts_calib_disjoint.json), [scripts/run_baseline.sh](scripts/run_baseline.sh), [scripts/run_benchmark.sh](scripts/run_benchmark.sh), [scripts/run_iterate_optimize.sh](scripts/run_iterate_optimize.sh) | Bilingual T2VA/Ref2VA/disjoint calibration manifests & 5× RTX 4090 autonomous runners |
| **Package & Changelog** | [pyproject.toml](pyproject.toml), [CHANGELOG.md](CHANGELOG.md) | Editable Python package (`pythonpath = ["src"]`) & versioned history (`v0.1.0` -> `v0.5.0`) |

### `src/minimax_h3_foundry/` Package Modules

| Subpackage | Modules | Purpose |
|---|---|---|
| **Utils** | [env_guard.py](src/minimax_h3_foundry/utils/env_guard.py), [telemetry.py](src/minimax_h3_foundry/utils/telemetry.py), [gpu_pool.py](src/minimax_h3_foundry/utils/gpu_pool.py) | `/home/chikaitian/` compliance guard, cold/warm/amortized VRAM & RSS telemetry, contention-aware 5-GPU `GPUPool` |
| **Models** | [downloader.py](src/minimax_h3_foundry/models/downloader.py), [checkpoint_io.py](src/minimax_h3_foundry/models/checkpoint_io.py), [adaln_pruner.py](src/minimax_h3_foundry/models/adaln_pruner.py), [text_encoder_adapter.py](src/minimax_h3_foundry/models/text_encoder_adapter.py), [lifecycle_pipeline.py](src/minimax_h3_foundry/models/lifecycle_pipeline.py), [context_ir.py](src/minimax_h3_foundry/models/context_ir.py) | Zero-copy downloader, native fused `to_qkv` I/O, AdaLN pruning, `Qwen3-VL-32B` + `MC-ARA-4B/8B` adapter, Stage 1→2→3 lifecycle (`Turbo-8@6`, NVENC, sequential 8 GB VAE), opt-in Track-B `H3-Context-IR` |
| **Quant** | [convrot.py](src/minimax_h3_foundry/quant/convrot.py), [ptq_engine.py](src/minimax_h3_foundry/quant/ptq_engine.py), [triton_int8_epilogue.py](src/minimax_h3_foundry/quant/triton_int8_epilogue.py), [qat_ste.py](src/minimax_h3_foundry/quant/qat_ste.py), [triton_w6a8.py](src/minimax_h3_foundry/quant/triton_w6a8.py) | Kronecker $B_4^{\otimes k}$ ConvRot, INT8/FP8/W6A8/W4A8/NF4 PTQ, fused Triton INT8 quant/epilogue, zero-copy Split-INT8 audio GEMM, `AS-SVD-Turbo`, QAT-LoRA |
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
| **Proposals** | [docs/research/subagent_a_proposals.md](docs/research/subagent_a_proposals.md), [subagent_a_stage0_v2_proposals.md](docs/research/subagent_a_stage0_v2_proposals.md), [subagent_a_round2_proposals.md](docs/research/subagent_a_round2_proposals.md) | Extra-high-reasoning `subagent A` structured innovation proposals (`PROP-01..PROP-19`) |
| **Gatekeeper** | [docs/research/subagent_b_feasibility.md](docs/research/subagent_b_feasibility.md), [subagent_b_stage0_v2_audit.md](docs/research/subagent_b_stage0_v2_audit.md), [subagent_b_round2_audit.md](docs/research/subagent_b_round2_audit.md) | `subagent B` VRAM/FLOPs/risk feasibility verdicts (`GO` / `CONDITIONAL` / `NO-GO`) and audit fixes |
| **Round-1 Report** | [docs/research/round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md) | Round-1 8-prompt paired leaderboard, 12/16/24 GB Full-768p breakthroughs, Amdahl profile & falsifications |
| **Round-2 Report** | [docs/research/round2_silicon_benchmark_report.md](docs/research/round2_silicon_benchmark_report.md) | **Round-2 8-prompt paired leaderboard (`24/16/12/8 GB` Full-768p HD), `SpargeSage-H3`, `Turbo-8@6`, `MC-ARA-4B/8B` & falsifications** |

### Unit & Contract Test Suite (`113/113` Passing)

- [tests/test_env_and_paths.py](tests/test_env_and_paths.py) — `/home/chikaitian/` storage compliance, domestic mirror & `.gitignore` checks
- [tests/test_adaln_and_shapes.py](tests/test_adaln_and_shapes.py) — AdaLN pruning, `adaln_t_table`, `turbo8_6step_tail`, modality tags, `align_num_frames`, `audio_latent_num_frames`
- [tests/test_quant_convrot_ste.py](tests/test_quant_convrot_ste.py) — Kronecker ConvRot / FWHT orthogonality, LSQ grad scale, FP32 `temb`, `NVFP4-AWQ` unswizzle
- [tests/test_distill_and_cache.py](tests/test_distill_and_cache.py) — `TurboLoraLoader` fused projection patching, `<=4`-step cache guard, `VEDA` audio-token exemption, D-DMD smoke
- [tests/test_lifecycle_and_memcap.py](tests/test_lifecycle_and_memcap.py) — Stage 1→2→3 unload invariants, 16 GB `free_mib>=16384` cap, `BlockSwap`, `1+4` USP
- [tests/test_eval_stats_and_loop.py](tests/test_eval_stats_and_loop.py) — Paired Bootstrap 95% CI, Wilcoxon, JSON schema, `iterate optimize` accept/rollback convergence
- [tests/test_round2_wave_a.py](tests/test_round2_wave_a.py) — `SpargeSage-H3` Triton OOB tail masking & audio exemption, fused Triton INT8 quant/epilogue, contiguous audio split, `turbo8_6step_tail`
- [tests/test_mc_ara_and_batch_stage.py](tests/test_mc_ara_and_batch_stage.py) — `MultiLayerGatedAdapter`, `_Int8StudentLinear`, `BatchStageRunner` strict stage-unload contract & telemetry

---

## 3. Quickstart

```bash
# 1. Load /home/chikaitian/ environment & domestic mirror settings
source /home/chikaitian/project/minimax-h3-foundry/configs/env_setup.sh

# 2. Run full unit & CUDA contract test suite (113/113)
/home/chikaitian/envs/minimax-h3/bin/python -m pytest tests/ -v

# 3. Run Round-2 stage-batched benchmark on 24 / 16 / 12 / 8 GB profiles
/home/chikaitian/envs/minimax-h3/bin/python -m minimax_h3_foundry.eval.benchmark_suite \
  --profile configs/deploy/pc_12gb_sim_int8_sparge35_assvd_768p_turbo8_6step.yaml \
  --manifest configs/eval/prompts_core_30.json \
  --run-id core30_12gb_balanced_gold \
  --gpus 0,1,2,3,4 --stage-batched

# 4. Generate leaderboard summary & verify zero broken README links
/home/chikaitian/envs/minimax-h3/bin/python scripts/run_v050_eval_summary.py --check-readme
```
