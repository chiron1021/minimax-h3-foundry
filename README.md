# `minimax-h3-foundry`

> **MiniMax-H3 Quantization (PTQ/QAT), Step Distillation, Multi-GPU USP Deployment & Reproducible Audio-Video Benchmarking**  
> **Repository**: [`chiron1021/minimax-h3-foundry`](https://github.com/chiron1021/minimax-h3-foundry) | **Version**: `v0.3.3` | **Local Path**: `/home/chikaitian/project/minimax-h3-foundry`

`minimax-h3-foundry` is an end-to-end engineering, quantization, distillation, and benchmarking suite for **MiniMax-H3 (`33.1B` joint video-audio DiT + `Qwen3-VL-32B` + Visual/Audio VAEs)** targeting:
- **24 GB Workstation / Consumer GPU (`RTX 4090`)**: AdaLN-pruned `20.1B` `INT8-ConvRot` / `FP8`, `SageAttention2`, `EasyCache` / `4–8 step Turbo` distillation.
- **16 GB PC Simulated Budget (`pc_16gb_sim`)**: Contention-guarded memory capping (`free_mib >= 16384`, `<= 15,966 MiB`) with `W6A8` / `W4A8-ConvRot` / `QAT-LoRA (RV-LSQ-SVD)`, CPU-first `BlockSwap`, and Tiled VAE.
- **5× RTX 4090 Heterogeneous Cluster (`multi_5x4090`)**: `GPU 0` Encoder/Dual-VAE + `GPU 1..4` zero-swap `1+4` PP4 (`pipeline_4gpu`, `m_batch=4`) or `1+4` FP8/BF16 Ulysses Sequence Parallelism (`pad_mask` + `all_gather` scales) and contention-aware 5-GPU `GPUPool` evaluation.

---

## 1. Key `v0.3.3` Engineering Highlights & Verified Stage-0 Real-Silicon Results

### Stage-0 Real-Silicon Gate (`5× RTX 4090`, `smoke_01`, `124 frames @ 24fps` Joint Video+Audio)

| Tier / Profile | Resolution / Steps | Peak VRAM | E2E Latency (`s/NFE`) | VBench-16 | PickScore | SigLIP | CLAP | Audio RMS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Official Cloud Ref** (`MiniMax-H3` API) | `1344×768` / cloud | — | ~93s | `87.76` | `20.00` | `0.9911` | `0.1583` | `-17.05 dB` |
| **5×4090 Zero-Swap `1+4 PP4 BF16 Teacher`** | `1344×768` / 20 | **`16.18 GiB/GPU`** | `549.9s` (`23.34`) | `86.54` | `20.23` | `0.9897` | `0.4106` | `-37.90 dB` |
| **24 GB `INT8-ConvRot` (Baseline)** | `1344×768` / 20 | `18.04 GiB` | `415.7s` (`18.45`) | `86.63` | `20.10` | `0.9926` | `0.2914` | `-39.65 dB` |
| **24 GB `INT8` + Fixed `EasyCache` + `SageAttn2`** | `1344×768` / 20 | `18.09 GiB` | `376.8s` (`16.35`) | `86.80` | `20.06` | `0.9918` | `0.2248` | `-40.43 dB` |
| **24 GB `INT8` + Buffer-Resident Turbo 8-step + `SageAttn2`** | `1344×768` / 8 | `19.26 GiB` | `217.9s` (`21.35`*) | `86.92` | **`20.67`** | `0.9638` | **`0.4997`** | `-31.13 dB` |
| **24 GB `INT8` + Buffer-Resident Turbo 4-step + `SageAttn2`** | `1344×768` / 4 | `19.26 GiB` | **`148.8s`** (`25.48`*) | **`87.82`** | `20.48` | `0.9935` | `0.3674` | **`-28.03 dB`** |
| **16 GB-Sim `W6A8` (Baseline)** | `864×512` / 20 | **`13.55 GiB`** | `289.3s` (`10.41`) | `88.22` | `20.39` | `0.9918` | `0.4665` | `-43.80 dB` |
| **16 GB-Sim `W6A8` + Buffer-Resident Turbo 8-step + `SageAttn2`** | `864×512` / 8 | **`13.72 GiB`** | `133.6s` (`12.17`) | `87.80` | `20.35` | `0.9874` | **`0.4882`** | `-35.48 dB` |
| **16 GB-Sim `W6A8` + Buffer-Resident Turbo 4-step + `SageAttn2`** | `864×512` / 4 | **`13.72 GiB`** | **`90.3s`** (`14.21`*) | **`89.02`** | `20.42` | **`0.9959`** | `0.2758` | `-44.65 dB` |

*\*Includes one-time 21 GB / 16 GB DiT safetensors checkpoint load inside Stage-2 telemetry; amortized across batches.*

- **Key Stage-0 Empirical Findings**:
  - **`INT8-ConvRot` beats `FP8-Scaled` on RTX 4090**: `18.45` vs `20.24 s/NFE` (+10% faster) and `VBench-16 86.63` vs `85.79` due to GeForce Ada halving FP8 FP32-acc throughput while keeping full `660.6 TOPS` INT8.
  - **Quantization-Floor Law for Distillation LoRAs**: Naive ConvRot-basis fusion of low-magnitude (`~0.2%`) Turbo LoRAs into `INT8` weights (`0.5 LSB ≈ 0.39%`) destroys the distilled ODE delta (`cos = 0.006`); storing LoRAs in GPU/BlockSwap-resident BF16 buffers with in-place `addmm_` preserves exact BF16 LoRA quality while eliminating 350 per-step CPU→GPU PCIe stalls.
  - **`SageAttention 1.0.6` & `EasyCache` Verified**: Zero-copy contiguous `[Text|Audio]` prefix slicing gives `1.73×` attention kernel speedup (`cos = 0.99991`); Fixed `EasyCache` (0th-order velocity hold + accumulated drift cap + final-2-step protection) achieves `PSNR 18.15 dB / SSIM 0.8749` vs `BF16` Teacher with zero clipping.
  - **PCIe Falsifications**: `FlexAttention VEDA` (`19.70 s/NFE`, `21.22 GiB`) and `Dual-Spectrum Audio Micro-Pass` (`>600s` due to `13.3 GB/step` activation swap) are Pareto-dominated on PCIe-bound 24 GB GPUs at `5s` (`25k` tokens).
  - **`11/11` Tier-1 Scorers & `98/98` Tests Passing**: Fixed `OWLv2` 16-token truncation (`missing_backbones: []`) and cross-resolution `512p`-vs-`768p` PSNR/SSIM evaluation.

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
  - **`98/98` unit & contract tests passing** on the live 5-GPU host inside `/home/chikaitian/envs/minimax-h3` (`torch==2.9.1+cu130`, `diffusers==0.43.0`, `transformers==5.27.1`, `modelscope==1.40.3`, `torchao==0.14.1`, `sageattention==1.0.6`).

---

## 2. Repository Structure & Index

### Core Configuration & Entry Scripts

| Component | Path | Purpose |
|---|---|---|
| **Environment Bootstrap** | [configs/env_setup.sh](configs/env_setup.sh) | Redirects all caches/temp/Conda/Git dirs under `/home/chikaitian/` & sets domestic mirrors (`ModelScope`, `hf-mirror.com`, TUNA) |
| **Conda Setup Script** | [scripts/setup_env.sh](scripts/setup_env.sh) | Creates `/home/chikaitian/envs/minimax-h3` (Python 3.11, `torchao==0.14.1` pin, `diffusers>=0.43.0`, `modelscope>=1.40`) |
| **Weight Manifest & Downloader** | [configs/models_manifest.yaml](configs/models_manifest.yaml), [scripts/download_weights.py](scripts/download_weights.py) | Staged ModelScope manifest (`216.694 GB` across 4 tiers) & 12-stream direct domestic Range chunker |
| **Dual-Compute Plan Schema** | [configs/dual_compute_plan.yaml](configs/dual_compute_plan.yaml) | Plan 1 (Local 5× RTX 4090) vs Plan 2 (Unconstrained H100 cluster) resource & scope schema |
| **Deploy Configs** | [configs/deploy/rtx4090_24gb_int8.yaml](configs/deploy/rtx4090_24gb_int8.yaml), [pc_16gb_sim_w4a8.yaml](configs/deploy/pc_16gb_sim_w4a8.yaml), [multi_5x4090_pp4_bf16.yaml](configs/deploy/multi_5x4090_pp4_bf16.yaml), [multi_5x4090_usp_bf16.yaml](configs/deploy/multi_5x4090_usp_bf16.yaml) | Single-GPU 24 GB, simulated 16 GB, 5×4090 zero-swap PP4, and 5×4090 USP inference profiles |
| **Eval Prompt Suites** | [configs/eval/prompts_smoke.json](configs/eval/prompts_smoke.json), [prompts_core_30.json](configs/eval/prompts_core_30.json), [prompts_ref2va_12.json](configs/eval/prompts_ref2va_12.json) | Bilingual T2VA / speech / foley / physics / multi-reference AV benchmark prompts |
| **Execution Entrypoints** | [scripts/run_baseline.sh](scripts/run_baseline.sh), [scripts/run_benchmark.sh](scripts/run_benchmark.sh), [scripts/run_iterate_optimize.sh](scripts/run_iterate_optimize.sh) | 5× RTX 4090 baseline, full benchmark suite, and autonomous `iterate optimize` runners |
| **Package & Changelog** | [pyproject.toml](pyproject.toml), [CHANGELOG.md](CHANGELOG.md) | Editable Python package (`pythonpath = ["src"]`) & versioned history (`v0.1.0` -> `v0.3.3`) |

### `src/minimax_h3_foundry/` Package Modules

| Subpackage | Modules | Purpose |
|---|---|---|
| **Utils** | [env_guard.py](src/minimax_h3_foundry/utils/env_guard.py), [telemetry.py](src/minimax_h3_foundry/utils/telemetry.py), [gpu_pool.py](src/minimax_h3_foundry/utils/gpu_pool.py) | `/home/chikaitian/` compliance guard, Stage 1/2/3 VRAM & RSS telemetry, contention-aware 5-GPU `GPUPool` |
| **Models** | [downloader.py](src/minimax_h3_foundry/models/downloader.py), [checkpoint_io.py](src/minimax_h3_foundry/models/checkpoint_io.py), [adaln_pruner.py](src/minimax_h3_foundry/models/adaln_pruner.py), [text_encoder_adapter.py](src/minimax_h3_foundry/models/text_encoder_adapter.py), [lifecycle_pipeline.py](src/minimax_h3_foundry/models/lifecycle_pipeline.py) | Zero-copy ModelScope downloader, dual Comfy-Org/Diffusers I/O, AdaLN LUT pruning, Qwen3-VL `nvfp4_awq`/4B/8B adapter, Stage 1→2→3 lifecycle |
| **Quant** | [convrot.py](src/minimax_h3_foundry/quant/convrot.py), [ptq_engine.py](src/minimax_h3_foundry/quant/ptq_engine.py), [qat_ste.py](src/minimax_h3_foundry/quant/qat_ste.py) | Kronecker $B_4^{\otimes k}$ ConvRot & FWHT-32 rotation, INT8/FP8/W6A8/W4A8/NF4 PTQ, frozen-base `RV-LSQ-SVD` QAT-LoRA |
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
| **Proposals** | [docs/research/subagent_a_proposals.md](docs/research/subagent_a_proposals.md) | Extra-high-reasoning `subagent A` structured innovation proposals across Quant, Distill, Attn & Deploy |
| **Gatekeeper** | [docs/research/subagent_b_feasibility.md](docs/research/subagent_b_feasibility.md) | `subagent B` VRAM/FLOPs/risk feasibility verdicts (`GO` / `CONDITIONAL` / `NO-GO`) and minimal ablation specs |

### Unit & Contract Test Suite (`98/98` Passing)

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

# 2. Run CPU/mock-GPU unit & contract test suite (98/98)
/home/chikaitian/envs/minimax-h3/bin/python -m pytest tests/ -v

# 3. Run 5x RTX 4090 baseline & benchmark evaluation
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_baseline.sh
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_benchmark.sh --manifest configs/eval/prompts_core_30.json --gpus 0,1,2,3,4

# 4. Run autonomous recursive iterate-optimize loop
bash /home/chikaitian/project/minimax-h3-foundry/scripts/run_iterate_optimize.sh --max-rounds 6 --gpus 0,1,2,3,4
```
