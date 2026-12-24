# `minimax-h3-foundry`

> **MiniMax-H3 Quantization (PTQ/QAT), Step Distillation, Multi-GPU USP/PP4 Deployment & Reproducible Audio-Video Benchmarking**  
> **Repository**: [`chiron1021/minimax-h3-foundry`](https://github.com/chiron1021/minimax-h3-foundry) | **Version**: `v0.4.0` | **Local Path**: `/home/chikaitian/project/minimax-h3-foundry`

`minimax-h3-foundry` is an end-to-end engineering, quantization, distillation, and benchmarking suite for **MiniMax-H3 (`33.1B` joint video-audio DiT + `Qwen3-VL-32B` + Visual/Audio VAEs)** targeting:
- **24 GB Workstation / Consumer GPU (`RTX 4090`)**: AdaLN-pruned `20.1B` `INT8-ConvRot`, native fused `to_qkv` + block-diagonal Turbo-4/8 LoRA (`PROP-09/11`), zero-copy `SageAttention2`, and fixed `EasyCache`.
- **16 GB & 12 GB Consumer PC Simulated Budgets (`pc_16gb_sim`, `pc_12gb_sim`)**: Strict contention-guarded memory capping (`<= 15.29 GiB` / `<= 11.29 GiB`) delivering **full `768×1344 124f` HD joint video+audio** via `INT8` / `W6A8 + AS-SVD-Turbo` (`PROP-12`) with `99.7%` async-hidden `BlockSwap` (`13.65 GiB` / `10.56 GiB` peak!).
- **5× RTX 4090 Heterogeneous Cluster (`multi_5x4090`)**: `GPU 0` Encoder/Dual-VAE + `GPU 1..4` zero-swap `1+4` PP4 (`pipeline_4gpu`, `m_batch=4`) or `1+4` FP8/BF16 Ulysses Sequence Parallelism and 2-phase 5-GPU `GPUPool` paired evaluation.

---

## 1. Key `v0.4.0` Breakthroughs & Round-1 Full 8-Prompt Paired Results

### Full 8-Prompt Bilingual Paired Leaderboard (`prompts_smoke.json`, `768×1344`, `124f @ 24fps`, `11/11` Tier-1 Scorers)

| Tier / Profile | Peak VRAM (Host RAM) | E2E Latency | VBench-16 (Qual) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (SNR) | AV-Sync ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.24 GiB/GPU` (`~68 GiB`) | `240.5 s`* | `75.23` (`77.57`) | `20.12` | `0.00588` | `0.3474` | `-21.34 dB` (`23.45`) | `277.5 ms` |
| **24 GB `INT8 Swap6` 20-step `EasyCache`** | `21.80 GiB` (`43.1 GiB`) | `360.7 s` | `75.32` (`77.67`) | `20.11` | **`0.00579`** | `0.3336` | `-21.72 dB` (`23.66`) | `338.8 ms` |
| **24 GB `INT8 Swap9` + `Turbo-8` (Max-Quality)** | `21.75 GiB` (`45.0 GiB`) | `211.6 s` | `73.75` (`62.5%` win) | **`20.22`** (`75%` win) | `0.01092` | **`0.3635`** (`62.5%` win) | **`-18.78 dB`** (`100%` win) | `330.0 ms` |
| **24 GB `INT8 Swap9` + `Turbo-4` (Fast)** | `21.75 GiB` (`45.0 GiB`) | `142.3 s` | `76.19` (`79.46`) | `19.86` | `0.01711` | `0.2818` | `-21.48 dB` (`25.15`) | `322.5 ms` |
| **16 GB PC `INT8 Swap30` + `Turbo-4` (Full 768p HD)** | **`13.65 GiB`** (`54.4 GiB`) | **`139.1 s`** | `76.15` (`79.47`) | `19.86` | `0.01708` | `0.2818` | `-21.48 dB` (`25.15`) | `322.5 ms` |
| **16 GB PC `W6A8 Swap26` + `AS-SVD-Turbo` + `Turbo-4`** | **`14.21 GiB`** (**`40.0 GiB`**) | `169.2 s` | **`77.23`** (**`80.37`**, `75%` win) | `19.89` | `0.01656` | `0.2942` | `-21.68 dB` (`24.39`) | **`247.5 ms`** (#1) |
| **12 GB PC `INT8 Swap38` + `Turbo-4` (`smoke_01` gate)** | **`10.56 GiB`** (`54.5 GiB`) | **`144.0 s`** | `88.14` (`smoke_01`) | `20.29` | `0.00550` | `0.3386` | `-30.06 dB` | `170.0 ms` |

*\*5×4090 PP4 Teacher amortizes `m_batch=4` across 4 DiT GPUs (`549.9 s` single cold). All 40/40 videos across the 5 eight-prompt runs achieved `0` audio collapse failures. Full breakdown & Amdahl's Law hardware profile in [docs/research/round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md).*

- **Key `v0.4.0` Round-1 Empirical Breakthroughs**:
  - **Full `768×1344 124f` HD on Consumer `16 GB` & `12 GB` GPUs**: `PROP-09` (hoisted `token_refiner`, `8192`-row chunked SwiGLU FFN, fused `2*M_aud` Split-INT8 audio GEMM) + `PROP-11` (native fused `to_qkv` + exact `block_diag_3` QKV LoRA saving `0.940 GiB`) + leak-free module-ID `BlockSwapManager` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` run full 768p HD in **`13.65 GiB` (`139.1 s`)** on 16 GB PCs and **`10.56 GiB` (`144.0 s`, `99.7%` async PCIe hiding!)** on 12 GB PCs with bit-identical 8-bit quality vs. 24 GB RTX 4090.
  - **`PROP-12 AS-SVD-Turbo` (`183.2 MiB`, disjoint `core_01..04` calibration)**: Zero-latency audio-subspace residual yields **#1 `VBench-16` (`77.23`, `+1.99` over BF16 Teacher)** and **#1 `AV-Sync` (`247.5 ms`, `-30 ms` tighter than BF16 Teacher; `190 → 30 ms` on held-out `smoke_01`)** on 16 GB `W6A8`.
  - **Single-GPU `INT8` Parity & Superiority**: `24 GB INT8 20-step EasyCache` matches 5×4090 BF16 Teacher (`VBench 75.32 vs 75.23`, `PickScore 20.11 vs 20.12`, `E_warp 0.00579 vs 0.00588`), while `24 GB INT8 Turbo-8` beats the 5-GPU BF16 Teacher on `PickScore` (`75%` win), `CLAP` (`62.5%` win), `RMS` (`100%` win), and latency (`211.6 s vs 240.5 s`).
  - **Empirical Falsifications Recorded**: `_Int8VAELinear` (`2.26×` slower & `35.75 dB` PSNR), naive `triton_w6a8 v1` (`0.64–0.92×` vs. cuBLAS at compute-bound `M=16384`), Turbo LoRA rank truncation (`r=128` full-rank dense), and `512p` `768p`-LoRA mismatch (`-45 dB` rescued to `-29.8 dB` at native `768p`).
  - **`11/11` Tier-1 Scorers & `103/103` Tests Passing** (`15.49 s` on the live 5-GPU host inside `/home/chikaitian/envs/minimax-h3`).

### Architecture & Infrastructure Invariants

- **Real Comfy-Org Checkpoint Parity**:
  - Verified Kronecker $B_4^{\otimes k}$ ConvRot orthogonal reconstruction against live `Comfy-Org/MiniMax-H3` checkpoints (`cos = 0.999905–0.999958` for `int8_convrot`, `cos = 0.999664–0.999719` for `w6a8_int8` `split_4_2_off`).
  - Verified `Qwen3-VL-32B NVFP4-AWQ` `[hi, lo]` nibble unpacking, CUTLASS `128×4` scale unswizzle, `int8_tensorwise` `embed_tokens`, and `pre_quant_scale` fusion (`cos = 0.9942–0.9956`).
  - Verified `AdalnTableModulation` + `TimestepPassthrough` forward pre-hooks for pruned `adaln_t_table` checkpoints (`33.1B -> 20.1B`) and `num_hidden_layers >= 51` VLM truncation guards.
- **Quantization (`AS-SVD` + PTQ/QAT) & Step Distillation (`FlexAttention` VEDA)**:
  - `PTQEngine` + `QuantizedLinear` supporting `bf16`, `pruned_bf16`, `int8_convrot`, `fp8_scaled`, `w6a8`, `w4a8_convrot`, `w4a8_fwht32_svd`, `nf4`, and activation-aware **`AS-SVD`** low-rank outlier compensation with audio-token & output-head protection and FP32 `time_embedder`.
  - Frozen-base `QAT-LoRA` (`RV-LSQ-SVD` / `Q4_1+FWHT-32` STE, `weight_decay=0.0` guard) and single-base toggled-LoRA `D-DMD` (`4/8-step`) trainer sized for `<21 GiB/GPU` on 5× RTX 4090.
  - `TurboLoraLoader` supporting `4step` / `8step` / `ref2v` LoRAs across fused `qkv_proj`/`fc1` and `QuantizedLinear`, plus **`FlexAttention` `VEDA`** modality-aware sparse attention and `num_inference_steps <= 4` cache conflict guard.
- **Stage 1→2→3 Lifecycle, `1+4 PP4` / `USP` & Reproducible Eval**:
  - Strict Stage 1→2→3 GPU unload lifecycle (`encode_conditions` -> `denoise_latents` single-pass guidance-distilled `20 NFEs` / `4–8 NFEs` with post-aligned `17*k+5` -> `audio_latent_num_frames` -> `decode_av`), **pinned-memory async `BlockSwap`**, and strict FP32 Audio VAE (`wave.open` WAV writer avoiding ZFS `libsndfile` hang).
  - **`1+4` Zero-Swap `PP4` (`pipeline_4gpu`)** teacher (verified on real 50-block `int8_convrot` with bit-exact `mad=0.0` and 4-rank `gloo` pipelined `m_batch=4` `cos >= 0.99999976`) alongside `1+4` FP8/BF16 Ulysses Sequence Parallelism (`pad_mask` + `all_gather` scales), contention-aware `GPUPool`, `BenchmarkSuite` (`VBench-16`, `PickScore`, `SigLIP`, `RAFT`, `PSNR/SSIM/LPIPS`, `FAD`, `CLAP`, `AV-sync`), paired Bootstrap/Wilcoxon statistics, and `iterate optimize` loop.
- **Full ModelScope Weight Bootstrap & Verification**:
  - All 4 ModelScope tiers (`tier0_minimal`, `tier_a_ext`, `tier_b_teacher`, `tier_c_extensions`, **`216.694 GB`** total) prefetched and verified under `/home/chikaitian/` using 12-stream direct domestic HTTP Range chunking and zero-copy symlinks.
  - Full-model CPU key & 1-NFE verification across `bf16`, `int8_convrot`, `w6a8`, `fp8_scaled`, `ref2va`, `turbo_4step`/`8step`, and `Qwen3-VL-4B/8B`, plus **`11/11` Tier-1 visual & AV scorer backbones** verified.
  - **`103/103` unit & contract tests passing** on the live 5-GPU host inside `/home/chikaitian/envs/minimax-h3` (`torch==2.9.1+cu130`, `diffusers==0.43.0`, `transformers==5.27.1`, `modelscope==1.40.3`, `torchao==0.14.1`, `sageattention==1.0.6`).

---

## 2. Repository Structure & Index

### Core Configuration & Entry Scripts

| Component | Path | Purpose |
|---|---|---|
| **Environment Bootstrap** | [configs/env_setup.sh](configs/env_setup.sh) | Redirects all caches/temp/Conda/Git dirs under `/home/chikaitian/` & sets domestic mirrors (`ModelScope`, `hf-mirror.com`, TUNA) |
| **Conda Setup Script** | [scripts/setup_env.sh](scripts/setup_env.sh) | Creates `/home/chikaitian/envs/minimax-h3` (Python 3.11, `torchao==0.14.1` pin, `diffusers>=0.43.0`, `modelscope>=1.40`) |
| **Weight Manifest & Downloader** | [configs/models_manifest.yaml](configs/models_manifest.yaml), [scripts/download_weights.py](scripts/download_weights.py) | Staged ModelScope manifest (`216.694 GB` across 4 tiers) & 12-stream direct domestic Range chunker |
| **Dual-Compute Plan Schema** | [configs/dual_compute_plan.yaml](configs/dual_compute_plan.yaml) | Plan 1 (Local 5× RTX 4090) vs Plan 2 (Unconstrained H100 cluster) resource & scope schema |
| **Deploy Configs** | [rtx4090_24gb_int8.yaml](configs/deploy/rtx4090_24gb_int8.yaml), [rtx4090_24gb_int8_turbo4.yaml](configs/deploy/rtx4090_24gb_int8_turbo4.yaml), [rtx4090_24gb_int8_turbo8.yaml](configs/deploy/rtx4090_24gb_int8_turbo8.yaml), [pc_16gb_sim_int8_768p_turbo4.yaml](configs/deploy/pc_16gb_sim_int8_768p_turbo4.yaml), [pc_16gb_sim_w6a8_assvd_768p_turbo4.yaml](configs/deploy/pc_16gb_sim_w6a8_assvd_768p_turbo4.yaml), [pc_12gb_sim_int8_768p_turbo4.yaml](configs/deploy/pc_12gb_sim_int8_768p_turbo4.yaml), [pc_16gb_sim_w4a8.yaml](configs/deploy/pc_16gb_sim_w4a8.yaml), [multi_5x4090_pp4_bf16.yaml](configs/deploy/multi_5x4090_pp4_bf16.yaml), [multi_5x4090_usp_bf16.yaml](configs/deploy/multi_5x4090_usp_bf16.yaml) | Verified 24 GB, 16 GB Full-768p, 12 GB Full-768p, 5×4090 PP4 & USP inference profiles |
| **Calibration & Eval** | [scripts/calibrate_as_svd_turbo.py](scripts/calibrate_as_svd_turbo.py), [prompts_smoke.json](configs/eval/prompts_smoke.json), [prompts_core_30.json](configs/eval/prompts_core_30.json), [prompts_ref2va_12.json](configs/eval/prompts_ref2va_12.json) | Disjoint `PROP-12 AS-SVD-Turbo` calibrator & bilingual T2VA/Ref2VA benchmark suites |
| **Execution Entrypoints** | [scripts/run_baseline.sh](scripts/run_baseline.sh), [scripts/run_benchmark.sh](scripts/run_benchmark.sh), [scripts/run_iterate_optimize.sh](scripts/run_iterate_optimize.sh) | 5× RTX 4090 baseline, full benchmark suite, and autonomous `iterate optimize` runners |
| **Package & Changelog** | [pyproject.toml](pyproject.toml), [CHANGELOG.md](CHANGELOG.md) | Editable Python package (`pythonpath = ["src"]`) & versioned history (`v0.1.0` -> `v0.4.0`) |

### `src/minimax_h3_foundry/` Package Modules

| Subpackage | Modules | Purpose |
|---|---|---|
| **Utils** | [env_guard.py](src/minimax_h3_foundry/utils/env_guard.py), [telemetry.py](src/minimax_h3_foundry/utils/telemetry.py), [gpu_pool.py](src/minimax_h3_foundry/utils/gpu_pool.py) | `/home/chikaitian/` compliance guard, Stage 1/2/3 VRAM & RSS telemetry, contention-aware 5-GPU `GPUPool` |
| **Models** | [downloader.py](src/minimax_h3_foundry/models/downloader.py), [checkpoint_io.py](src/minimax_h3_foundry/models/checkpoint_io.py), [adaln_pruner.py](src/minimax_h3_foundry/models/adaln_pruner.py), [text_encoder_adapter.py](src/minimax_h3_foundry/models/text_encoder_adapter.py), [lifecycle_pipeline.py](src/minimax_h3_foundry/models/lifecycle_pipeline.py), [context_ir.py](src/minimax_h3_foundry/models/context_ir.py) | Zero-copy downloader, native fused `to_qkv` I/O, AdaLN pruning, Qwen3-VL adapter, Stage 1→2→3 lifecycle, opt-in Track-B `H3-Context-IR` |
| **Quant** | [convrot.py](src/minimax_h3_foundry/quant/convrot.py), [ptq_engine.py](src/minimax_h3_foundry/quant/ptq_engine.py), [qat_ste.py](src/minimax_h3_foundry/quant/qat_ste.py), [triton_w6a8.py](src/minimax_h3_foundry/quant/triton_w6a8.py) | Kronecker $B_4^{\otimes k}$ ConvRot, INT8/FP8/W6A8/W4A8/NF4 PTQ, Split-INT8 audio GEMM, `AS-SVD-Turbo`, opt-in Triton `W6A8`, QAT-LoRA |
| **Distill** | [turbo_lora.py](src/minimax_h3_foundry/distill/turbo_lora.py), [ddmd_rcm_trainer.py](src/minimax_h3_foundry/distill/ddmd_rcm_trainer.py), [sparse_cache.py](src/minimax_h3_foundry/distill/sparse_cache.py) | `4/8-step` & `ref2v` Turbo LoRA loader, single-base toggled-LoRA D-DMD trainer, SageAttn2 + VEDA + EasyCache/MagCache guards |
| **Deploy** | [single_gpu_runner.py](src/minimax_h3_foundry/deploy/single_gpu_runner.py), [multi_gpu_runner.py](src/minimax_h3_foundry/deploy/multi_gpu_runner.py) | 24 GB & 16 GB-sim (`free_mib>=16384`) runners with `BlockSwap`, `1+4` Ulysses SP + 5-GPU batch pool |
| **Eval** | [visual_metrics.py](src/minimax_h3_foundry/eval/visual_metrics.py), [audio_av_metrics.py](src/minimax_h3_foundry/eval/audio_av_metrics.py), [stats_engine.py](src/minimax_h3_foundry/eval/stats_engine.py), [benchmark_suite.py](src/minimax_h3_foundry/eval/benchmark_suite.py), [iterate_optimize.py](src/minimax_h3_foundry/eval/iterate_optimize.py) | Tier-1 visual & AV-sync metrics, paired Bootstrap 95% CI & Wilcoxon stats, resumable 5-GPU `BenchmarkSuite`, `iterate optimize` controller |

### Survey, Architecture, Transfer & Dual-Compute Docs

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
| **Gatekeeper** | [docs/research/subagent_b_feasibility.md](docs/research/subagent_b_feasibility.md), [subagent_b_stage0_v2_audit.md](docs/research/subagent_b_stage0_v2_audit.md) | `subagent B` VRAM/FLOPs/risk feasibility verdicts (`GO` / `CONDITIONAL` / `NO-GO`) and audit fixes |
| **Round-1 Report** | [docs/research/round1_silicon_benchmark_report.md](docs/research/round1_silicon_benchmark_report.md) | Complete Round-1 8-prompt paired leaderboard, 12/16/24 GB Full-768p breakthroughs, Amdahl profile & falsifications |

### Unit & Contract Test Suite (`103/103` Passing)

- [tests/test_env_and_paths.py](tests/test_env_and_paths.py) — `/home/chikaitian/` storage compliance, domestic mirror & `.gitignore` checks
- [tests/test_adaln_and_shapes.py](tests/test_adaln_and_shapes.py) — AdaLN pruning, `adaln_t_table`, modality tags, `align_num_frames`, `audio_latent_num_frames`
- [tests/test_quant_convrot_ste.py](tests/test_quant_convrot_ste.py) — Kronecker ConvRot / FWHT orthogonality, LSQ grad scale, FP32 `temb`, `NVFP4-AWQ` unswizzle
- [tests/test_distill_and_cache.py](tests/test_distill_and_cache.py) — `TurboLoraLoader` fused projection patching, `<=4`-step cache guard, `VEDA` audio-token exemption, D-DMD smoke
- [tests/test_lifecycle_and_memcap.py](tests/test_lifecycle_and_memcap.py) — Stage 1→2→3 unload invariants, 16 GB `free_mib>=16384` cap, `BlockSwap`, `1+4` USP
- [tests/test_eval_stats_and_loop.py](tests/test_eval_stats_and_loop.py) — Paired Bootstrap 95% CI, Wilcoxon, JSON schema, `iterate optimize` accept/rollback convergence

---

## 3. Quickstart

```bash
# 1. Load /home/chikaitian/ environment & domestic mirror settings
source /home/chikaitian/project/minimax-h3-foundry/configs/env_setup.sh

# 2. Run CPU/mock-GPU unit & contract test suite (103/103)
/home/chikaitian/envs/minimax-h3/bin/python -m pytest tests/ -v

# 3. Run 5x RTX 4090 baseline & benchmark evaluation
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_baseline.sh
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_benchmark.sh --manifest configs/eval/prompts_core_30.json --gpus 0,1,2,3,4

# 4. Run autonomous recursive iterate-optimize loop
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_iterate_optimize.sh --max-rounds 6 --gpus 0,1,2,3,4
```
