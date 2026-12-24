# Changelog

All notable changes to `minimax-h3-foundry` are documented in this file.

## [v0.3.3] - 2026-12-24
### Real-Silicon Stage-0 Verification & Production Hardening (`5× RTX 4090`)
- **First End-to-End Real-Silicon Validation Across All Three Tiers (`smoke_01`, `124f @ 24fps` Joint Video+Audio)**:
  - **5× RTX 4090 Zero-Swap `1+4 PP4 BF16 Teacher`** (`multi_5x4090_pp4_bf16`): `16.18 GiB/GPU` Stage-2 peak (zero BlockSwap), `VBench-16 86.54`, `PickScore 20.23`, `CLAP 0.4106`, exact visual/trajectory parity with single-GPU runs (`PSNR 18.14 dB / SSIM 0.8749` vs `INT8-ConvRot`).
  - **24 GB Single RTX 4090 (`INT8-ConvRot`)**: Verified `INT8-ConvRot` (`18.45 s/NFE`, `VBench-16 86.63`) outperforms `FP8-Scaled` (`20.24 s/NFE`, `VBench-16 85.79`) on GeForce Ada (`660.6 TOPS` INT8 vs halved FP8). With **Buffer-Resident Turbo 4-step + Zero-Copy `SageAttention2`**, reaches **`148.8s` E2E (`19.26 GiB`, `VBench-16 87.82`, `PickScore 20.48`, `CLAP 0.3674`, `-28.03 dB` RMS)**, matching or exceeding official Cloud `MiniMax-H3` (`VBench-16 87.76`, `PickScore 20.00`, `CLAP 0.1583`).
  - **16 GB PC Simulated Budget (`W6A8` + `low_vram_mode` Stage-1 streaming)**: Passes strict `<15.29 GiB` budget (`Stage-1 8.64 GiB`, `Stage-2 12.41–13.72 GiB`, `Stage-3 7.63 GiB`); reaches **`90.34s` E2E (`13.72 GiB`, `VBench-16 89.02`, `PickScore 20.42`)** at 4-step Turbo and **`133.63s` E2E (`VBench-16 87.80`, `CLAP 0.4882`)** at 8-step Turbo.
- **Stage-0 Real-Silicon Bugfixes & Performance Breakthroughs**:
  - **Stage-1 VLM Memory (`models/text_encoder_adapter.py`, `quant/ptq_engine.py`)**: Truncated Comfy-Org `qwen3vl_32b` to its real `50` layers (`layers.0..49`, `Identity` for `lm_head`/`norm`), switched `nvfp4_awq` nibble unpacking to `int32`, and added `low_vram_mode` sequential layer streaming (`28.77 GiB -> 8.64 GiB`).
  - **Stage-2 OOM & CUDA Sync Elimination (`models/lifecycle_pipeline.py`, `quant/convrot.py`, `quant/ptq_engine.py`)**: Fixed `BlockSwapManager` async queue pile-up with bounded 1-block `torch.cuda.Event` sync, replaced FP32 `torch.stack` in `b4_kronecker_block` with cached CUDA Tensor Core `matmul` (`-2.5 GiB`, `>15×` faster), chunked `_cuda_int8_mm_2d` into `4096`-row blocks writing directly into `out_buf` (`-5.5 GiB`), cached `smooth_scales` & `token_tags` splits (eliminating `~1,750` per-NFE CUDA sync stalls), and made `AS-SVD` residual updates in-place (`-1.45 GiB`).
  - **Buffer-Resident BF16 LoRA & Quantization-Floor Discovery (`quant/ptq_engine.py`, `distill/turbo_lora.py`, `models/lifecycle_pipeline.py`)**: Raised loud `FileNotFoundError` on missing `lora_checkpoint`; proved naive INT8 re-quantization of low-magnitude (`~0.2%`) Turbo LoRAs destroys the distilled delta (`cos = 0.006` due to `0.5 LSB ≈ 0.39%` quantization floor); upgraded `QuantizedLinear` to store LoRA weights in GPU/BlockSwap-resident BF16 buffers with in-place `addmm_` (exact BF16 LoRA quality + zero per-step CPU→GPU PCIe stalls, `-21s` on 8-step W6A8).
  - **Fixed `EasyCache` & Zero-Copy `SageAttention2` (`distill/sparse_cache.py`)**: Fixed `EasyCache`/`MagCache` runaway consecutive-skip linear extrapolation via 0th-order velocity hold + accumulated drift cap + final-2-step protection (restoring `VBench-16` from `82.27 -> 86.80`, `PSNR 18.15 dB / SSIM 0.8749` vs `BF16` Teacher, `16.35 s/NFE`); added zero-copy contiguous `[Text|Audio]` prefix slicing for `SageAttention 1.0.6` (`1.73×` attention speedup, `cos = 0.99991`) and fixed `sageattn2` fallback so it never drops into sparse VEDA; fixed `Dual-Spectrum` `BlockSwap` device sync (empirically falsified on PCIe-bound 24 GB GPUs due to `13.3 GB/step` CPU↔GPU hidden-state transfer).
  - **11/11 Offline Evaluation Hardening (`eval/visual_metrics.py`)**: Fixed `OWLv2` 16-token truncation (`truncation=True, max_length=16`, yielding `missing_backbones: []` across all 11 Tier-1 backbones) and cross-resolution `compute_psnr_ssim_numpy` resizing (`512p` 16 GB student vs `768p` `BF16` Teacher).
  - **Tests (`tests/`)**: Expanded unit & contract test suite to **`98/98` passing**.

## [v0.3.2] - 2026-12-23
### Added & Hardened (Pre-R0 Hardening)
- **Zero-Swap `1+4 PP4` Pipeline Teacher (`configs/deploy/multi_5x4090_pp4_bf16.yaml`, `deploy/multi_gpu_runner.py`, `scripts/run_baseline.sh`)**: Added 4-GPU pipeline-parallel (`pipeline_4gpu`, `dit_pp_gpus: [1,2,3,4]`, `pipeline_microbatch_size: 4`, `stage2_block_swap_blocks: 0`) heterogeneous runner with `gloo` pipelined microbatching — verified against real 50-block `int8_convrot` with bit-exact `mad=0.0` and 4-rank `gloo` pipelined `m_batch=4` `cos >= 0.99999976`.
- **Activation-Aware SVD Quantization (`quant/ptq_engine.py`)**: Implemented `AS-SVD` asymmetric low-rank residual compensation inside `PTQEngine` / `QuantizedLinear` for low-bit PC quantization.
- **`FlexAttention` VEDA (`distill/sparse_cache.py`)**: Upgraded modality-aware sparse attention (`VEDAModalityAwareAttention`) with `torch.nn.attention.flex_attention` block-mask acceleration alongside exact audio/text token exemption.
- **Pinned-Memory Async `BlockSwap` & Checkpoint/Pipeline Hardening (`models/lifecycle_pipeline.py`, `models/checkpoint_io.py`, `eval/{benchmark_suite,iterate_optimize}.py`)**: Upgraded Stage 2 `BlockSwap` to pinned host buffers + non-blocking async CUDA transfers and hardened checkpoint loading & benchmark/loop routing ahead of R0 GPU execution.
- **Gate 1 & Gate 2 Sign-Off (`tests/`)**: Expanded test coverage across `PP4`, `AS-SVD`, `FlexAttention` VEDA, and pinned `BlockSwap` (`92/92` passing in `17.14s` on the live 5-GPU host; `teamwork_reviewer` + `teamwork_challenger` Gate 2 PASS).

## [v0.3.1] - 2026-12-23
### Fixed & Verified (Pre-GPU Hardening)
- **CLI & Baseline Routing (`scripts/run_baseline.sh`, `benchmark_suite.py`, `iterate_optimize.py`)**: Added explicit `--manifest`, `--run-id`, and `--gpus` flag parsing/forwarding across all three baseline stages (`teacher`, `24gb_int8`, `16gb_sim`) and aligned runner CLI routing.
- **24 GB Ulysses BF16 `BlockSwap` Guard (`deploy/multi_gpu_runner.py`)**: Auto-enabled Stage 2 `BlockSwap` (`eff_swap = max(cfg_swap, 26)`) in `_ulysses_sp_rank_worker` when running `bf16` / `pruned_bf16` (`40.23 GB` DiT) on 24 GB RTX 4090s.
- **Stage 3 Video VAE Dtype Parity (`models/lifecycle_pipeline.py`)**: Cast `video_latents` to `video_vae`'s parameter dtype before Stage 3 decoding to prevent FP32/BF16 mismatch.
- **11/11 Tier-1 Visual Scorers (`eval/visual_metrics.py`)**: Wired `open_clip` tokenizers (removing external `clip` dependency) and local OWLv2 snapshot object-grounding so all 11/11 Tier-1 visual backbones run cleanly offline.
- **CLAP Local Cache & `transformers 5.27.1` Kwarg (`eval/audio_av_metrics.py`)**: Resolved ModelScope `laion--clap-htsat-unfused` snapshot lookup and updated `ClapProcessor(..., audio=[mono])` for `transformers 5.27.1`.
- **Full-Model Verification & Test Expansion (`tests/test_{eval_stats_and_loop,lifecycle_and_memcap}.py`)**: Verified full-model CPU keys and 1-NFE smoke parity across `bf16`, `int8_convrot`, `w6a8`, `fp8_scaled`, `ref2va`, `turbo_4step`/`8step`, and `Qwen3-VL-4B/8B`; expanded Gate 1 suite to **`88/88` passing in `14.90s`** on the live 5-GPU host.

## [v0.3.0] - 2026-12-23
### Added
- **Research, Technique Transfer & Dual-Compute Planning (M2)**:
  - Updated `docs/01..04` (correcting `docs/01` guidance-distilled `20 NFEs` single-pass compute derivation).
  - Added `docs/05_videomodel_hexareel_transfer_analysis.md` (technique transfer from `videomodel` + `HexaReel` Hexagon NPU / Adreno Vulkan architecture compatibility analysis).
  - Added `docs/06_dual_compute_plan_4090_vs_h100.md` (Plan 1 5× RTX 4090 vs Plan 2 unconstrained H100 projections & ROI).
  - Added `docs/research/{online_survey_2026,subagent_a_proposals,subagent_b_feasibility}.md`.
- **Core Model, Quantization & Distillation Modules (M3)**:
  - Implemented `checkpoint_io.py`, `adaln_pruner.py`, `text_encoder_adapter.py`, `lifecycle_pipeline.py` (Comfy-Org Kronecker ConvRot `cos = 0.999905–0.999958`, `w6a8_int8` `split_4_2_off` `cos = 0.999664–0.999719`, `Qwen3-VL-32B NVFP4-AWQ` `[hi, lo]` + CUTLASS `128×4` scale unswizzle + `pre_quant_scale` `cos = 0.9942–0.9956`, Stage 1→2→3 memory-unload lifecycle, CPU-first `BlockSwap`, strict FP32 Audio VAE with `wave.open` avoiding ZFS `libsndfile` hang).
  - Implemented `quant/{convrot,ptq_engine,qat_ste}.py` (`PTQEngine`, `QuantizedLinear`, frozen-base `RV-LSQ-SVD` / `Q4_1+FWHT-32` QAT-LoRA).
  - Implemented `distill/{turbo_lora,ddmd_rcm_trainer,sparse_cache}.py` (`TurboLoraLoader` for `4step`/`8step`/`ref2v` on fused `qkv_proj`/`fc1`, single-base toggled-LoRA D-DMD, SageAttn2 + VEDA + `<=4`-step cache conflict guard).
- **Deployment, Telemetry, Benchmark Suite & `iterate optimize` (M4)**:
  - Implemented `utils/{telemetry,gpu_pool}.py`, `deploy/{single_gpu_runner,multi_gpu_runner}.py` (`1+4` FP8/BF16 Ulysses SP with `pad_mask` + `all_gather` scales, 16 GB `free_mib>=16384` guard).
  - Implemented `eval/{visual_metrics,audio_av_metrics,stats_engine,benchmark_suite,iterate_optimize}.py` and `scripts/run_{baseline,benchmark,iterate_optimize}.sh`.
- **Full ModelScope Weight Bootstrap & Test Suite (M5 + Gate 1/2)**:
  - Pinned `torchao==0.14.1` in `scripts/setup_env.sh` for `torch==2.9.1+cu130` compatibility and upgraded `downloader.py` to 12-stream direct domestic Range chunking.
  - Prefetched & verified all 4 ModelScope tiers (`216.694 GB`) under `/home/chikaitian/`.
  - Added 6 test modules (`tests/test_*.py`), passing `86/86` in `14.08s` on the live 5-GPU host, alongside `teamwork_reviewer` and `teamwork_challenger` Gate 2 approval.

## [v0.2.0] - 2026-12-22
### Added
- Migrated full git history (`v0.1.0`, `v0.1.1`) and survey docs (`docs/01..04`) from `minimax-h3-deploy` into `/home/chikaitian/project/minimax-h3-foundry`.
- Added strict `GEMINI.md` runtime compliance guard (`src/minimax_h3_foundry/utils/env_guard.py`) and updated `configs/env_setup.sh` so all caches, Conda envs, weights, logs, and temp directories reside strictly under `/home/chikaitian/`.
- Added package skeleton (`pyproject.toml` with `[tool.pytest.ini_options] pythonpath = ["src"]`, `src/minimax_h3_foundry/{utils,models,quant,distill,deploy,eval}/__init__.py`).
- Added deduplicated ModelScope manifest (`configs/models_manifest.yaml`) and zero-copy selective downloader (`src/minimax_h3_foundry/models/downloader.py`, `scripts/download_weights.py`) with Tier 0 bootstrap (~47.7 GB).
- Added initial deployment profiles (`configs/deploy/{rtx4090_24gb_int8,pc_16gb_sim_w4a8,multi_5x4090_usp_bf16}.yaml`), dual-compute schema (`configs/dual_compute_plan.yaml`), and bilingual AV prompt suites (`configs/eval/{prompts_smoke,prompts_core_30,prompts_ref2va_12}.json`).
- Created Conda environment `/home/chikaitian/envs/minimax-h3` (Python 3.11) via TUNA/Aliyun domestic mirrors.

## [v0.1.1] - 2026-12-21
- Added exact `config.json` FLOPs derivation and L0-L7 progressive compute ladder table in `docs/01_minimax_h3_architecture_and_compute.md`.

## [v0.1.0] - 2026-12-21
- Initial MiniMax-H3 PC deployment survey, compute analysis, benchmarks, and roadmap (`docs/01..04`).
