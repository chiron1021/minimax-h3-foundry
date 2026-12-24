# MiniMax-H3 Foundry: Subagent B Round-2 Adversarial Feasibility & Math Audit (`PROP-15` – `PROP-19`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Document**: `/home/chikaitian/project/minimax-h3-foundry/docs/research/subagent_a_round2_proposals.md`  
> **Audit Ground Truth**: Live codebase inspection (`src/minimax_h3_foundry/**`, `scripts/calibrate_as_svd_turbo.py`), installed runtime packages (`sageattention 1.0.6`, `diffusers 0.43.0`, `PyAV 18.1.1`, `imageio_ffmpeg`), live checkpoint metadata (`models/**`), live `h264_nvenc` / `compute_shifted_sigmas` execution, and empirical Round-1 hardware telemetry (`outputs/benchmarks/r1_gate_*`).

---

## Executive Verdict Matrix

| Proposal | Verdict | Primary Risk Caught by Audit | Key Mandatory Fixes |
|---|---|---|---|
| **PROP-15** | **CONDITIONAL GO** | Unmasked OOB tail `qk==0` in `sageattention` (`37800 % 64 = 40`); nonlinear SwiGLU + LoRA/AS-SVD ordering; `ta_len` diagonal offset | `15-1` – `15-5` |
| **PROP-16** | **CONDITIONAL GO** | `AB2-Flow` `1.875×` (`Turbo-8@6`) / `3.25×` (`Turbo-4`) final-step amplification on step-distilled LoRA; `calibrate_as_svd_turbo.py` hook-loss & INT8 OOM | `16-1` – `16-4` |
| **PROP-17** | **CONDITIONAL GO** | `AutoencoderKLMiniMaxH3` hardcodes `get_parameter_dtype(self.attn.to_q)`; `h264_nvenc` fails at `<160px` & in `imageio_ffmpeg`; 5-worker pinned RAM (`215–275 GiB`) & 32/64 GB PC OOM; VAE `SageAttn` attacks only `7.3%` FLOPs | `17-1` – `17-5` |
| **PROP-18** | **CONDITIONAL GO** | **Empirical VRAM proof**: `Swap=48` at `768p` hits `6.75 GiB` alloc / **`7.55–8.05 GiB` reserved (`> 7.5 GiB` OOM!)**; Stage-3 FP32 renorm hits `7.4–8.8 GiB`; `ConditioningAdapter.out_norm` (`RMSNorm`) breaks pre-norm `hidden_states[50]` scale | `18-1` – `18-5` |
| **PROP-19** | **CONDITIONAL GO** | `hoist_token_refiner` crashes on Prompt #2 of Phase 2 (`cpu` vs `cuda` mismatch); Cold vs Warm telemetry contamination; shard crash safety | `19-1` – `19-4` |

---

## 1. Audit of `PROP-15`: `SpargeSage-H3` + Fused `torch._int_mm` Quant/SwiGLU Epilogue

**Verdict**: **CONDITIONAL GO** (Highest ROI proposal in Round-2; mathematically sound once the 5 kernel/ordering defects below are fixed before coding).

### Mandatory Engineering Fixes (`PROP-15`)
- **Fix 15-1 (`sparge_sage_triton.py`)**: In sparse `_attn_fwd_inner`, compute `valid_n = (start_n + offs_n) < kv_len`, pass `other=0` to `K`/`V` loads, and mask `qk = tl.where(valid_n[None, :], qk, -1.0e9)` strictly before `tl.max(qk, 1)` (upstream `attn_qk_int8_per_block.py:15-19` leaves OOB `qk == 0`, which corrupts softmax when `blk_n=590` is visited out-of-order!). Index `K`/`V`/`K_scale` from immutable base pointers using `tl.int64` `blk_n`. Add `ta_len` offset when computing self & `±1` frame diagonal KV block indices, divide the tail `K_pool` block by its true length (`kv_len - 64*(n_blk-1)`), and assert `keep_k >= n_ta_blk + local_band_width`.
- **Fix 15-2 (`sparge_sage_triton.py`)**: Execute exact BF16 `F.scaled_dot_product_attention(q[:, :, :ta_len], k, v)` BEFORE in-place `k -= k.mean(dim=2, keepdim=True)`. Write sparse video attention directly into a pre-allocated `out[:, :, ta_len:]` slice (eliminating `o_vid` `510 MiB` duplicate allocation — also required by `PROP-18` Fix 18-1).
- **Fix 15-3 (`triton_int8_epilogue.py` & `ptq_engine.py`)**: Ship `triton_dynamic_row_quant_int8` (preserving `M >= 24` and `M % 8 == 0` zero-padding for `torch._int_mm`) + `triton_int32_rescale_epilogue` inside `_cuda_int8_mm_2d()` first as a bit-exact drop-in across `to_qkv`, `to_out`, `fc1`, `fc2`. Never apply LoRA or `AS-SVD` after nonlinear `SwiGLU`.
- **Fix 15-4 (`ptq_engine.py`)**: Extend `_get_cached_audio_split()` to cache `(is_contiguous_audio, a0, a1)`. Guard `a0 > 0` before slicing `[:a0]`, guard `a1 < S` before slicing `[a1:]`, preserve `M >= 24` padding on short prefix/suffix slices, and retain `index_select`/`index_copy_` fallback when `not is_contiguous_audio`.
- **Fix 15-5 (Unit Test Gate)**: Add unit tests covering: (a) `kv_len = 37800` with `blk_n = 590` placed at `kv_indices[..., 0]` verifying `max_abs_err < 1e-3` vs dense; (b) fused quant/epilogue bit-exact parity; (c) audio split with `a0=0`, `a1=S`, `a0=5`, and non-contiguous tags.

---

## 2. Audit of `PROP-16`: `INT8 AS-SVD-Turbo` + `Turbo-8@6` Exact-Knot Schedule + `AB2-Flow`

**Verdict**: **CONDITIONAL GO** (Exact knots verified 100% against `compute_shifted_sigmas(8, 12.0/3.0)`).

### Mandatory Engineering Fixes (`PROP-16`)
- **Fix 16-1 (`lifecycle_pipeline.py` & `turbo_lora.py`)**: Construct `turbo8_6step_tail` by exact tensor indexing `sig8[[0, 2, 4, 5, 6, 7, 8]]` (paired strictly with 8-step Turbo LoRA, NOT 4-step!).
- **Fix 16-2 (`lifecycle_pipeline.py`)**: Default `multistep_ab2_beta: float = 0.0` (OFF; final-step ratio is `1.875×` on `Turbo-8@6` and `3.25×` on `Turbo-4`). If ablated, cap effective extrapolation `<= 0.20` (video) / `<= 0.15` (audio).
- **Fix 16-3 (`scripts/calibrate_as_svd_turbo.py`)**: Add `unload_after: bool = True` option to `denoise_latents()` so calibration passes `unload_after=False` and keeps forward hooks active across all calibration prompts; add `--quant-mode int8_convrot` and auto-set `stage2_block_swap_blocks = 10` for `int8_convrot`.
- **Fix 16-4 (Calibration Hygiene)**: Use dedicated `configs/eval/prompts_calib_disjoint.json` asserting zero ID and text overlap with `prompts_smoke.json`, `prompts_core_30.json`, and `prompts_ref2va_12.json`.

---

## 3. Audit of `PROP-17`: Sub-10s Stage-3 & Warm Pinned-RAM Lifecycle

**Verdict**: **CONDITIONAL GO**

### Mandatory Engineering Fixes (`PROP-17`)
- **Fix 17-1 (`_write_video_mp4` & `decode_av`)**: Perform pixel denormalization and `uint8` conversion in-place in FP16 on GPU (`-3.9 GiB` Stage-3 transient VRAM, `4×` less D2H). Enable PyAV `h264_nvenc` strictly when `H >= 160 and W >= 160`, passing `"gpu": str(device_index)`, with automatic fallback to multithreaded PyAV `libx264` (`threads="16", preset="veryfast", crf="18"`). Never use `imageio_ffmpeg` for NVENC (`rc=218`).
- **Fix 17-2 (`AutoencoderKLMiniMaxH3`)**: Drop `SageAttention` from the VAE decoder (`7.3%` FLOPs, high PSNR risk). Never delete `attn.to_q` (`autoencoder_kl_minimax_h3.py:392` hardcodes `get_parameter_dtype(self.attn.to_q)`), and note head dim attribute is `dim_head=64`.
- **Fix 17-3 (FP16-Acc Safety Scope)**: Wrap `allow_fp16_reduced_precision_reduction = True` in strict `try/finally` around `video_vae.decode()` ONLY; gate on zero `NaN/Inf`, `PSNR >= 42.0 dB`, `LPIPS <= 0.008`.
- **Fix 17-4 (`overlap=32` Gate & Batching)**: Independently gate `tile_sample_min_overlap=32` (`28→24` tiles, `PSNR >= 42 dB` + seam check); adjust `vae_tile_batch_size` to `12` (`24 GB`), `4` (`16 GB`), `2` (`12 GB`), `1` (`8 GB`).
- **Fix 17-5 (`keep_pinned_cpu_cache` Guard)**: Default `keep_pinned_cpu_cache: bool = False` (preventing `215–275 GiB` pinned RAM across 5 workers and OOM on 32/64 GB PCs).

---

## 4. Audit of `PROP-18`: `MC-ARA-4B/8B` + `8 GB Consumer PC` Full-768p HD

**Verdict**: **CONDITIONAL GO** (Empirical telemetry calibration proved `Swap=48` at `768p` hits `6.75 GiB` alloc / `7.55–8.05 GiB` reserved -> OOM on 8 GB without Fix `18-1` & `18-2`!).

### Mandatory Engineering Fixes (`PROP-18`)
- **Fix 18-1 (`8 GB` Stage-2 Full-768p Unlock)**: Require `stage2_block_swap_blocks: 50` (`0` resident, `-790 MiB`) + free leaked `video_embeds` FP32 local after `index_copy` (`-765 MiB`) + zero-copy `SpargeSage` output & early `v` release (`-1,027 MiB`) -> `~4.3 GiB` alloc / `~5.3 GiB` reserved; retain `512×864 124f` (`~4.9 GiB` reserved) as safe fallback if needed.
- **Fix 18-2 (`8 GB` Stage-3 Sequential + In-Place FP16)**: Strict sequential `Stage 3a` (`video_vae.decoder`, `B_tile=1`, in-place FP16 -> `uint8`, `<= 5.8 GiB`) -> evict -> `Stage 3b` (`AudioVAE` FP32, `~1.1 GiB`).
- **Fix 18-3 (`text_encoder_adapter.py`)**: Remove `self.out_norm = nn.RMSNorm(5120)` from `ConditioningAdapter` (`text_encoder_adapter.py:125,144`) so pre-norm `hidden_states[50]` per-token norm variance (`10×–50×`) is preserved!
- **Fix 18-4 (`scripts/train_mc_ara.py`)**: Include `>= 100` keyframe-conditioned vision prompts alongside `2,000` bilingual text prompts (strictly disjoint from all eval suites).
- **Fix 18-5 (Quantization & Gate)**: Quantize `MC-ARA-4B` to **INT8 (`~4.1 GiB`)** first (fits `8 GB` Stage-1 cleanly with `2.7 GiB` margin!) and `MC-ARA-8B` to **INT8 (`~8.2 GiB`)** before INT4; gate on `cos >= 0.990 (8B) / >= 0.985 (4B)` + E2E DiT parity.

---

## 5. Audit of `PROP-19`: `BatchStageRunner` & `prompts_core_30`

**Verdict**: **CONDITIONAL GO**

### Mandatory Engineering Fixes (`PROP-19`)
- **Fix 19-1 (`lifecycle_pipeline.py`)**: Before running `hoist_token_refiner`, ensure `orig_context_embedder` and `orig_token_refiner` are moved back to `self.device` (or run on CPU) so Prompt #2+ in Phase 2 never crashes with CPU/CUDA device mismatch; reset `BlockSwapManager` streams/events between prompts.
- **Fix 19-2 (`BatchStageRunner`)**: Enforce `check_stage_released(..., max_allowed_allocated_mib=512.0, strict=True)` between Phases 1→2, 2→3 (and 3a→3b on `<= 8 GB`).
- **Fix 19-3 (`telemetry.py` & `benchmark_suite.py`)**: Emit separate `cold_e2e_s`, `warm_steady_e2e_s`, and `batch_amortized_e2e_s` fields, and flush per-worker JSONL incrementally for crash resilience.
- **Fix 19-4 (Zero-Leakage Guard)**: Shared `assert_calib_disjoint()` checking both IDs and normalized prompt text against `prompts_smoke`, `prompts_core_30`, and `prompts_ref2va_12`.
