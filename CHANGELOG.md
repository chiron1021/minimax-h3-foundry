# Changelog

All notable changes to `minimax-h3-foundry` are documented in this file.

## [v0.5.0] - 2026-12-24
### Round-2 Silicon Optimization (`PROP-15` – `PROP-19`): `2×–3.6×` Faster Full-768p HD & `8 GB` Consumer PC Unlock
- **Full 8-Prompt Bilingual Paired Leaderboard Across ALL FOUR Consumer PC Tiers (`prompts_smoke.json`, `768×1344 124f @ 24fps`, `11/11` Tier-1 Scorers)**:
  - **24 GB RTX 4090 Fast Serving (`SpargeSage 0.35 + INT8 AS-SVD + Compiled VAE + Turbo-4`)**: `21.14 GiB`, **`66.6 s` amortized (`63.9 s` warm, `3.61×` faster than 5×4090 BF16 Teacher!)**, **all-time #1 `VBench-16 77.66` (`80.66 / 65.63`)**, **`SNR 25.96 dB`**, `AV-Sync 248.8 ms`, `0/8` collapse.
  - **12 GB Consumer PC Balanced-Gold (`RTX 4070 / 3060 12GB`, `<= 11.29 GiB`, `INT8 + SpargeSage 0.35 + AS-SVD + Turbo-8@6`)**: **`9.85 GiB` peak VRAM**, **`92.1 s` amortized (`89.4 s` warm, `2.61×` faster than Teacher)** — **beats the 5×4090 BF16 Teacher on 4/4 key metrics**: `VBench 75.61 vs 75.23`, `PickScore 20.30 vs 20.12` (`75%` win), **all-time #1 `CLAP 0.3772 vs 0.3474` (`+0.030`, `75%` win)**, `Audio RMS -19.17 vs -21.34 dB` (`p=0.0156`), and `AV-Sync 236.2 vs 277.5 ms` (`0/8` collapse).
  - **12 GB Consumer PC Fast (`INT8 + SpargeSage 0.35 + Turbo-4`)**: **`9.80 GiB` peak VRAM**, **`70.4 s` amortized (`68.1 s` warm)**, `VBench 77.41`, **all-time #1 `AV-Sync 220.0 ms` (`-57.5 ms` vs Teacher)**, `0/8` collapse.
  - **16 GB Consumer PC (`RTX 4080 / 5070 Ti`, `<= 15.29 GiB`)**: **`12.96 GiB` peak** — `98.5 s` amort (`92.9 s` warm, `CLAP 0.3772`, `PickScore 20.31`) on `Turbo-8@6`; `78.1 s` amort (`72.7 s` warm, `VBench 77.62`, `SNR 25.96 dB`) on `Turbo-4`; `115.2 s` (`40.0 GiB` Host RAM) on `W6A8`.
  - **8 GB Consumer PC UNLOCKED (`RTX 4060 / 3070 8GB`, strict `<= 7.49 GiB` cap, Full `768×1344 124f` HD!)**: **`6.16 GiB` peak VRAM (`S1=5.2 / S2=5.2 / S3=6.2 GiB`)**, **`81.7 s` amortized (`74.4 s` warm, `2.94×` faster than Teacher!)**, **`VBench-16 76.99` (`81.55` Quality)**, `PickScore 19.92`, **`RAFT E_warp 0.00744`**, `CLAP 0.3262`, `AV-Sync 275.0 ms` (`7/8` loud & crisp; `1/8` quiet ambient rain on `smoke_01`).
  - **24 GB `MC-ARA-8B` + `Turbo-8@6` (`r2_smoke8_24gb_t8_6step_mcara8b_bf16`)**: **`96.5 s` amort (`92.0 s` warm)**, **all-time #1 `AV-Sync 200.0 ms` (`-77.5 ms` vs Teacher)**, `CLAP 0.3418`, `RMS -20.87 dB`, `0/8` collapse (diagnosing a `~7–8 pt` VBench-Semantic gap vs native `32B` NVFP4-AWQ targeted in Round 3).
- **Round-2 Kernel, Calibration, VAE & Distillation Modules**:
  - **`PROP-15` (`distill/sparge_sage_triton.py`, `quant/triton_int8_epilogue.py`, `quant/ptq_engine.py`, `distill/sparse_cache.py`)**: Pure-Triton audio-exempt block-sparse `SpargeSage-H3` with OOB tail masking & step-adaptive keep ratio (`0.65 / 0.35`), fused Triton dynamic per-row INT8 quantization + INT32 rescale epilogue (`1.60×` verified), and zero-copy contiguous `[0:a0]/[a1:S]` audio GEMM slicing.
  - **`PROP-16` (`models/lifecycle_pipeline.py`, `scripts/calibrate_as_svd_turbo.py`)**: Exact-knot `turbo8_6step_tail` schedule (`sig8[[0,2,4,5,6,7,8]]`) and disjoint-prompt (`calib_01..06`) `INT8 AS-SVD-Turbo` (`183.2 MiB`, causal `+0.010` CLAP / `+0.21` VBench at `0.0 s` overhead).
  - **`PROP-17` (`scripts/export_decoder_only_vae_fp16.py`, `models/lifecycle_pipeline.py`)**: Decoder-only FP16 Video VAE export preserving exact FP32 `_keep_in_fp32_modules` loaded via `accelerate.init_empty_weights(include_buffers=False)` (`-9.7 s` cold load, zero warnings), GPU-side `uint8` D2H (`-3.9 GiB`), PyAV hardware `h264_nvenc` (`0.90 s`), and opt-in `torch.compile` Video VAE decoder (`17.14 s → 13.57 s`, `1.26×` warm speedup).
  - **`PROP-18` (`scripts/train_mc_ara.py`, `models/text_encoder_adapter.py`, `models/lifecycle_pipeline.py`)**: `MultiLayerGatedAdapter` (`layers (24, 28, 32, 35) -> 5120`) + rank-32 LoRA trained on `1,200` disjoint bilingual+vision `32B` targets (`MC-ARA-4B val_cos=0.9807`, `MC-ARA-8B val_cos=0.9843`), `_Int8StudentLinear`, `Fix 18-1` freed `video_embeds` (`-765 MiB`), and strict sequential `Stage 3a -> evict -> Stage 3b` at `vram_cap_mib <= 9000`.
  - **`PROP-19` (`deploy/single_gpu_runner.py`, `eval/benchmark_suite.py`, `utils/telemetry.py`, `scripts/run_v050_eval_summary.py`, `scripts/make_contact_sheet.py`)**: Stage-batched `BatchStageRunner` (`--stage-batched`), strict `check_stage_released(..., strict=True)`, `cold_e2e_s` / `warm_steady_e2e_s` / `batch_amortized_e2e_s` telemetry, contact sheet & leaderboard tooling, and Round-2 benchmark report (`docs/research/round2_silicon_benchmark_report.md`).
  - **Tests (`tests/test_round2_wave_a.py`, `tests/test_mc_ara_and_batch_stage.py`, `tests/test_adaln_and_shapes.py`)**: Expanded unit & contract test suite to **`113/113` passing (`15.71 s` on live CUDA)**.

## [v0.4.0] - 2026-12-24
### Round-1 Full 8-Prompt Bilingual Paired Benchmarks & 16 GB / 12 GB Full-768p HD Breakthrough
- **Full 8-Prompt Bilingual Paired Leaderboard (`prompts_smoke.json`, `768×1344 124f @ 24fps`, `11/11` Tier-1 Scorers, `0/40` Audio Collapse)**:
  - **5× RTX 4090 `1+4 PP4 BF16` Gold Teacher**: `16.24 GiB/GPU`, `240.5 s/prompt` (`m_batch=4`), `VBench-16 75.23`, `PickScore 20.12`, `CLAP 0.3474`, `RMS -21.34 dB`, `AV-Sync 277.5 ms`.
  - **24 GB `INT8 Swap6` 20-step `EasyCache` (`rtx4090_24gb_int8`)**: `21.80 GiB`, `360.7 s`, **statistical parity with 5×4090 BF16 Teacher** (`VBench 75.32`, `PickScore 20.11`, `RAFT E_warp 0.00579`, `CLAP 0.3336`, `SNR 23.66 dB`).
  - **24 GB `INT8 Swap9` + `Turbo-8` (`rtx4090_24gb_int8_turbo8`)**: `21.75 GiB`, **`211.6 s` (`100%` win rate)** — **beats 5×4090 BF16 Teacher** on `PickScore` (`20.22`, `75%` win), `CLAP` (`0.3635`, `62.5%` win), and `Audio RMS` (`-18.78 dB`, `100%` win, `p=0.0078`).
  - **16 GB PC Simulated (`<= 15.29 GiB`) Full `768×1344` HD `INT8 Swap30 + Turbo-4` (`pc_16gb_sim_int8_768p_turbo4`)**: **`13.65 GiB` peak**, **`139.1 s` (`100%` win)**, **`VBench 76.15` (`+0.92` vs Teacher)**, `SNR 25.15 dB`, bit-identical to 24 GB RTX 4090.
  - **16 GB PC Simulated (`<= 15.29 GiB`) Full `768×1344` HD `W6A8 Swap26 + PROP-12 AS-SVD-Turbo + Turbo-4` (`pc_16gb_sim_w6a8_assvd_768p_turbo4`)**: **`14.21 GiB` peak (`40.0 GiB` Host RAM)**, `169.2 s`, **#1 `VBench-16` (`77.23`, `+1.99`, `75%` win)** and **#1 `AV-Sync` (`247.5 ms`, `-30 ms` tighter than BF16 Teacher)** across all 8 prompts.
  - **12 GB Consumer PC Simulated (`<= 11.29 GiB`, `RTX 4070 / 3060 12GB`) Full `768×1344` HD (`pc_12gb_sim_int8_768p_turbo4`, `smoke_01` gate)**: **`10.56 GiB` peak VRAM**, **`144.0 s` E2E (`99.7%` async PCIe hiding across 38 swapped blocks, only `+0.29 s` Stage-2 delta vs 24 GB!)**, `VBench 88.14`, `RMS -30.06 dB`, `CLAP 0.3386`; `12 GB W6A8 + AS-SVD-Turbo` reaches `11.10 GiB` VRAM / `39.5 GiB` Host RAM / `30 ms` AV-Sync.
- **Round-1 Architecture & Systems Optimizations (`PROP-09` – `PROP-14`)**:
  - **`PROP-09` (`lifecycle_pipeline.py`, `ptq_engine.py`, `configs/env_setup.sh`)**: Hoisted `token_refiner` pre-loop with CPU eviction (`-1.49 GiB`), `8192`-row chunked SwiGLU FFN preserving `active_token_tags_context` (`-2.76 GiB`), zero-dequant fused `2*M_aud` Split-INT8 audio GEMM (`-180.9 GB/step` HBM traffic, `3.45e-5` rel-L2), and exported `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (`-2.3 GiB` fragmentation).
  - **`PROP-11` (`checkpoint_io.py`, `turbo_lora.py`, `ptq_engine.py`, `lifecycle_pipeline.py`)**: Native fused `attn.to_qkv` (`keep_fused_qkv=True`, eliminating `100` redundant ConvRot/quant passes/step) + exact block-diagonal `block_diag_3` QKV LoRA (`-0.940 GiB` VRAM, `3×` fewer QKV B-proj FLOPs, zero error).
  - **`PROP-12` (`scripts/calibrate_as_svd_turbo.py`, `ptq_engine.py`)**: Disjoint-prompt closed-form `AS-SVD-Turbo` calibrator (`r=32` QKV / `r=16` others, `183.2 MiB`), upgraded with `bfloat16` activation capture + scaled `svd_lowrank` + `NaN`/`Inf` sanitization (immune to cuSOLVER/SLASCL overflow).
  - **`PROP-13` & Harness Hardening (`lifecycle_pipeline.py`, `benchmark_suite.py`, `models/context_ir.py`, `quant/triton_w6a8.py`)**: Decoupled Stage-1 `low_vram_mode` from `stage2_block_swap_blocks` (`-4.1 s` Stage-1 on 24 GB), stripped unused `0.672 GiB` FP32 Video VAE encoder, fixed `BlockSwapManager` module-ID CPU shadow restoration across `_RowChunkedFFNWrapper` (`-3.4 GiB` leak fix), upgraded `_benchmark_shard_worker` & PP4 runner to 2-phase generate-all-then-score (eliminating 16 GB/12 GB evaluator self-contention), added opt-in Track-B `H3ContextIRCompiler`, and recorded empirical Round-1 falsifications (`_Int8VAELinear`, `triton_w6a8 v1`, Turbo LoRA rank truncation) + full Amdahl's Law profile in `docs/research/round1_silicon_benchmark_report.md`.
  - **Round-2 Autonomous Research Planning (`docs/research/subagent_a_round2_proposals.md`)**: Completed `Subagent A (XHigh)` Amdahl-grounded Round-2 proposals (`PROP-15`–`PROP-19`) targeting `SpargeSage-H3`, fused `torch._int_mm` epilogues, `INT8 AS-SVD-Turbo` + `Turbo-8@6`, Sub-10s Stage-3 (`h264_nvenc`), and `MC-ARA-4B/8B` (`8 GB` PC unlock).
  - **Tests (`tests/`)**: Expanded unit & contract test suite to **`103/103` passing** (`15.49 s`).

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
