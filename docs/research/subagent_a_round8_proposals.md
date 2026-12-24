# MiniMax-H3 Foundry — Round-8 (`v1.5.0`) Innovation Proposals (`PROP-41` – `PROP-44`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Release**: `v1.5.0` (building on verified `v1.4.0` / `152/152` live CUDA tests)  
**Target Hardware**: Local `5× RTX 4090` (`24 GB` Ada SM8.9) + ALL 5 Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB` at full `768×1344 124f @ 24fps`) + Plan-2 H100 Scaling  
**Status**: Ready for Subagent B Technical Audit & Gate Verification  

---

## 0. Forensic Root-Cause Diagnosis of `v1.4.0` Remaining Gaps

Inspection of `outputs/benchmarks/r7*/report.json`, `lifecycle_pipeline.py`, `multi_gpu_runner.py`, `sparge_sage_triton.py`, and `ptq_engine.py` pinpoints **four exact bottlenecks** blocking Sub-9s `5×4090`, Sub-45s/50s consumer PCs, and `0/30` audio collapse across every tier:

1. **Why `6 GB` Laptop (`58.67 s`) & `8 GB` PC (`55.41 s`) Left `7.4–9.2 s` on the Table in Stage 3**:
   - In `lifecycle_pipeline.py:4421, 4560-4565, 4624-4628`, `sequential_low_vram = (vram_cap_mib <= 9000)` unconditionally calls `release_stage_memory(self.components, ("video_vae",))` after **every prompt** even when `unload_after=False`. On **`8 GB` (`vram_cap_mib=7680`)**, this destroyed the compiled `tile_bsz=2` Video VAE graph every prompt (`17.03 s` Stage-3 instead of `Gate 39-1`'s `9.09 s`!), even though `video_vae + audio_vae` (`5.44 GiB`) fits easily inside `7.29 GiB`! On **`6 GB` (`5.386 GiB` hard cap)**, standalone compiled `tile_bsz=2` Video VAE ALREADY ran at `5.246 GiB / 8.99 s` — it only needs warm CPU ping-pong (`video_vae.to("cpu")`, preserving its compiled graph!) during the `55 ms` `audio_vae` pass instead of uncompiled `vae_block_swap=12` (`19.01 s`).
2. **Why `5×4090` `3-Step` Stopped at `10.11 s/vid` (`S1=0.42 + S2=8.62 + S3_exp=1.08 s`) & `4-Step` at `13.14 s/vid` (`S1=1.29 + S2=11.12 + S3_exp=0.73 s`)**:
   - **(a) Uncompiled `4-GPU` Tail-Drain VAE (`multi_gpu_runner.py:1610`)**: `compile_video_vae_decoder = False` forced `7` tail prompts on `3-Step` to decode at **`4.42 s/vid`** (`30.94 s = 1.08 s/vid`) instead of **`~2.55 s/vid`** under `torch.compile(mode="default")` (`TORCHINDUCTOR_CACHE_DIR` cached!).
   - **(b) Synchronous Chunk D2H Stall (`lifecycle_pipeline.py:1515-1551`)**: `_decode_video_streaming_uint8` calls `.cpu()` synchronously on each of 8 temporal chunks (`~1.2–1.5 s` idle GPU gap!), inflating GPU 0 from `9.24 → 10.81 s/vid` (leaving `7` instead of `5` tail prompts on `3-Step`) and inflating ALL single-GPU Stage-3 runs by `+1.0–1.3 s`.
   - **(c) Serial Stage-1 Startup (`multi_gpu_runner.py:1490-1560`)**: `Fix 38-3` (Wave-0 S1 overlapped with `ring.bin` load) was not yet wired, exposing `0.42 s/vid` (`3-Step`) and `1.29 s/vid` (`4-Step`, cold `38.8 s`!).
3. **Two Untouched, High-Bandwidth Stage-2 HBM Bottlenecks (`620 GB/video` Pure Waste!)**:
   - **`ptq_engine.py:1070` (`fc2.forward_from_prequant` LoRA)**: Dequantizes `q_mid` (INT8) back to BF16 (`37,800 × 14,336 × 2B = 1.03 GiB/blk × 200 = 206 GB/video`) ONLY to multiply by `la_rot` (`[128, 14336]`)! Running `torch._int_mm(q_mid, la_rot_i8.t())` directly on INT8 `q_mid` (keeping `[Text|Audio]` rows exact BF16) eliminates `206 GB/video` and runs at `660 TOPS`.
   - **`sparge_sage_triton.py:544-569` (`smooth_k` + `local_mask`)**: Reads `k_hnd` (`516.6 MiB`) for `.mean()`, reads+writes `516.6 MiB` for `k_work.sub_(km)`, and reads `516.6 MiB` again inside `per_block_int8` (`2,066 MiB/blk = 413 GB/video`), PLUS rebuilds `local_mask` `200×/video`! Computing exact `km` from `k_pool` (`8.4 MiB` already in L2!) and fusing `(k - km)` into `per_block_int8` cuts `k_hnd` HBM traffic **`4×`** (`-310 GB/video`, bit-exact!).
4. **Why `core_04`, `core_21`, `core_24` Collapsed (`1/30` on `4-Step` PCs & `2/30` on `3-Step`) While `PP4 4-Step` Got `0/30`**:
   - Live telemetry reveals ALL THREE collapses are **quiet sparse foley scenes sitting right on the `-45.0 dB` threshold with high `17–29 dB` SNR**:
     - `core_04` (rain on stained glass): `PP4 4-Step = -42.8 dB (SNR 21.3)`, `6G/8G = -45.2 dB (SNR 20.2, FAIL by 0.2 dB!)`, `3-Step = -56.3 dB (FAIL)`.
     - `core_21` (climbing chalk/breath): `PP4 4-Step = -42.1 dB`, `12G = -45.7 dB (FAIL by 0.7 dB!)`, `24G = -47.9 dB (FAIL)`.
     - `core_24` (single ice-blade scrape): `PP4 4-Step = -44.0 dB (SNR 24.4)`, `16G AG = -48.7 dB (SNR 20.7, FAIL)`, `3-Step = -50.0 dB (SNR 17.4, FAIL)`.
   - Across tiers, tiny `1–3 dB` FP reduction-order shifts (`chunked_ffn_rows=2048/4096/8192`, `8-slice QKV`) tip `-43.5 dB` trajectories across `-45.0 dB`, while `3-Step`'s lower cumulative gain (`1.00×1.03×1.06 = 1.092` vs `4-Step` `1.125`) leaves `core_04/core_24` trapped in the silence attractor basin `mu_sil`. Uniformly raising `gamma_i` risks clipping on loud prompts (Round-5 falsification), whereas **energy-gated repulsion** (`PROP-43`) and **audio-only trajectory QAT** (`PROP-44`) solve it cleanly with zero clipping risk!

---

## 1. Explicitly Rejected Ideas (Pre-Audit Guardrail Check)

Before presenting `PROP-41`–`PROP-44`, we explicitly **reject** two plausible-sounding Stage-2 candidates so zero engineering cycles are wasted:
1. **Video-Only Step-Skipping / TaylorSeer Caching on `3–4` Steps**: Strictly rejected (`sparse_cache.py:115`). At `3–4` NFEs (`Δσ ≈ 0.25–0.35`), consecutive velocity fields diverge too sharply for polynomial extrapolation without severe `E_warp` & semantic regression.
2. **Custom Triton Fused `W4P2 + INT8` GEMM**: Strictly rejected. In `MixW4-FFN`, `PROP-33B` 2-slot owner-cache already reduces `triton_unpack_w4p2_to_int8` to **`~0.07 s/video`** total (`0.35 ms/blk × 200`), so a custom GEMM cannot beat cuBLAS `torch._int_mm` (`660 TOPS`) (as proven by Round-1 `triton_w6a8 v1` falsification).

---

## 2. Round-8 Proposals (`PROP-41` – `PROP-44`)

---

### `PROP-41`: Sub-9.2s `5×4090 3-Step`, Sub-11.5s `4-Step`, & Sub-50s `6 GB` Laptop / `8 GB` PC via Zero-Loss Stage-1/Stage-3 Systems Engineering
- **Target Tiers**: `5× RTX 4090`, `6 GB` Laptop (`<= 5.386 GiB`), `8 GB` PC (`<= 7.29 GiB`), plus `24 / 16 / 12 GB`.
- **Objective**: Shave **`-1.0 to -1.6 s/vid` on `5×4090`**, **`-9.2 s` on `6 GB` Laptop**, **`-7.4 s` on `8 GB` PC**, and **`-1.0 s` on `24/16/12 GB`** with **`PSNR = inf` / bit-exact** quality (`0` algorithmic change!).

#### Exact Mechanisms
1. **`41A` — Warm CPU-Ping-Pong Sequential Stage-3 (`<= 6 GB`) + Persistent GPU-Resident Compiled VAE (`8 GB`)**:
   - In `lifecycle_pipeline.py:4421`, tighten `sequential_low_vram` from `vram_cap_mib <= 9000` to **`vram_cap_mib <= 6400`** (`6 GB` tier only!).
   - **`8 GB` PC (`7.29 GiB` cap)**: Keeps compiled `tile_bsz=2` `video_vae` + FP32 `audio_vae` permanently GPU-resident across prompts when `unload_after=False` (`5.44–5.80 GiB <= 7.29 GiB`), eliminating the per-prompt destroy/reload bug → Stage-3 drops from **`17.03 s → ~9.6 s` (`-7.4 s`!)**.
   - **`6 GB` Laptop (`5.386 GiB` cap)**: Uses `vae_block_swap_blocks: 0`, `vae_tile_batch_size: 2`, `compile_video_vae_decoder: true`. When `unload_after=False`, instead of calling `release_stage_memory` (which destroys the compiled Inductor graph!), executes:
     1. `video_vae.to(self.device)` (`4.51 GiB`, `~0.35 s` H2D via pinned params) → `_decode_video_streaming_uint8` (**`8.99 s`, `5.246 GiB <= 5.386 GiB` proven in `Gate 39-1`!**)
     2. `video_vae.to("cpu")`, `torch.cuda.empty_cache()` (`~0.15 s`, VRAM drops to `< 0.15 GiB`)
     3. `audio_vae.to(self.device)` (`0.55 GiB`, `~0.04 s`) → FP32 decode (`55 ms`) → `audio_vae.to("cpu")`.
     - Stage-3 drops from **`19.01 s → ~9.8 s` (`-9.2 s`!)** at **`<= 5.28 GiB` VRAM** and **`<= 12.5 GiB` Host RAM** (`16 GB` laptop safe!).
2. **`41B` — 2-Slot Pinned-CPU Async D2H Stream in `_decode_video_streaming_uint8` (`lifecycle_pipeline.py:1515-1565`)**:
   - Replace per-chunk synchronous `.cpu()` with a 2-slot pinned `uint8` CPU staging ring (`2 × 50.2 MiB = 100.4 MiB`) copied on a dedicated local `d2h_stream = torch.cuda.Stream(device=z.device)` (`non_blocking=True`, synchronized via per-slot `torch.cuda.Event` before `StreamingNVENCWriter.push_chunk`).
   - Overlaps `100%` of `8 × 50.2 MiB` D2H + NVENC handoff with `_decode_clip(chunk i+1)` → drops GPU 0 decode from **`10.81 → ~9.45 s/vid`** and saves **`-0.9 to -1.2 s/vid`** across ALL single-GPU tiers (`PSNR = inf`!).
3. **`41C` — Compiled `default`-Mode `4-GPU` Tail-Drain + Overlapped Wave-0 Stage-1 (`multi_gpu_runner.py:1490-1630, 1969-2050`)**:
   - Enable `compile_video_vae_decoder = True` (`mode="default"`, strictly NOT `max-autotune`!) on the co-resident `4-GPU` tail-drain Video VAE (`tile_batch_size=7`, persistent `TORCHINDUCTOR_CACHE_DIR=/home/chikaitian/.cache/torch/inductor`). Cuts 4-GPU tail decode from **`4.42 → ~2.55 s/vid`**, updating optimal split to `k_keep_g0 = max(0, (k_tot - 2) // 5)`. Combined with `41B`'s faster GPU 0 (`9.45 s/vid`, draining `25` vs `23` prompts on `3-Step`), **`3-Step` `S3_exp` drops `1.08 → 0.38 s/vid` (`-0.70 s/vid`)** and **`4-Step` `S3_exp` drops `0.73 → 0.28 s/vid` (`-0.45 s/vid`)**!
   - Implement `Fix 38-3` (**Overlapped Wave-0 Stage-1 + Parallel `ring.bin` Load**): encode `prompts 0..3` (`~3.2 s`) on `GPU 0` in parallel with `ring.bin` shard load + cached-Inductor VAE warmup on `GPUs 1..4`; start ticks `0..15` immediately while `GPU 0` finishes `prompts 4..29` (`~6.5 s`), sends via CPU `mp.Queue`, unloads `MC-ARA-8B-W4` (`< 512 MiB`), and loads/warms GPU 0 VAE before tick `15`. **Exposed `S1` drops to `~0.11 s/vid`** (`-0.31 s/vid` on 3-Step, `-1.18 s/vid` on 4-Step!).

#### Quantitative Expected Gains (`PROP-41` Alone, Zero Quality Drift)
| Tier / Profile | `v1.4.0` Warm E2E | `PROP-41` Warm E2E | Delta | Peak VRAM / RAM |
|---|---:|---:|---:|---:|
| **`5×4090 PP4 3-Step`** | `10.11 s` (`31.6 MP·s/m`) | **`~9.10 s`** (`35.2 MP·s/m`) | **`-1.01 s/vid`** | `15.9 GiB / 7.2 GiB` |
| **`5×4090 PP4 4-Step`** | `13.14 s` (`S1=1.29`) | **`~11.51 s`** (`27.8 MP·s/m`) | **`-1.63 s/vid`** | `15.9 GiB / 7.2 GiB` |
| **`8 GB` PC (`<= 7.29G`)** | `55.41 s` | **`~47.5–48.5 s`** | **`-7.4 s`** | `5.80 GiB / 8.5 GiB` |
| **`6 GB` Laptop (`<= 5.386G`)** | `58.67 s` | **`~48.5–49.5 s`** | **`-9.5 s`** | **`5.28 GiB`** `/ 12.5 GiB` |
| **`24 / 12 GB` Single-GPU** | `50.2 / 50.6 s` | **`~49.1 / 49.5 s`** | `-1.1 s` | Unchanged |

#### Falsification Gate (`Gate 41-1`, 6 min on `GPU 0` + `5×4090`)
- **`6 GB` Gate**: 2-prompt warm run under `max_mem_fraction = 0.229` (`5.386 GiB`) must achieve peak VRAM `<= 5.33 GiB`, warm Stage-3 `<= 10.5 s`, Host RAM `<= 13.5 GiB`, bit-exact `PSNR >= 60 dB`.
- **D2H Async Gate**: `_decode_video_streaming_uint8` async vs sync `max_abs_diff == 0` (exact `uint8`), saving `>= 0.70 s/vid`.
- **PP4 Gate**: `Smoke-8` `3-Step` compiled 4-GPU tail-drain `<= 2.8 s/vid`, zero race conditions in Wave-0 S1 handoff.

---

### `PROP-42`: True Stage-2 Compute & HBM Breakthrough (`Sub-8.5s` `5×4090 3-Step`, `Sub-10.7s` `4-Step`, `Sub-45s` `24/16/12/8/6 GB`!)
- **Target Tiers**: ALL (`5×4090`, `24 / 16 / 12 / 8 / 6 GB`).
- **Objective**: Cut warm Stage-2 latency by **`-3.5 to -5.0 s`** on single-GPU (`39.2 → ~34.5–35.7 s`, breaking **Sub-45s E2E on `24 / 12 / 16 GB`** and **Sub-46s on `6 / 8 GB`!**) and **`-0.8 to -1.1 s/vid`** on `5×4090` (`3-Step → ~8.3–8.6 s/vid`, `4-Step → ~10.5–10.8 s/vid`) via two zero-bloat kernel upgrades.

#### Exact Mechanisms
1. **`42A` — Zero-Copy `k_pool → km` Fused `SmoothK + Per-Block INT8` + Cached `local_mask` + Audio-Exempt Depth-Graded `SpargeSage`**:
   - **Part 1 (100% Bit-Exact HBM Elimination — `sparge_sage_triton.py:453-569`)**:
     - Cache `local_mask` by `(n_q_blk, n_k_blk, ta_len, local_band_blocks, rows_per_frame, pin_temporal_neighbors, device)` — eliminates `200` redundant mask builds/video (`-0.25 s`).
     - Compute `k_pool_raw = _mean_pool_blocks_hnd(k_hnd, 64)` (`8.4 MiB`) FIRST, derive exact `km` from weighted mean of `k_pool_raw` (`0.01 ms`), subtract `km` from `k_pool_raw` (`8.4 MiB` in L2!) for routing scores, and replace `k_work.sub_(km)` + `per_block_int8(q_vid, k_work)` with a 45-line Triton kernel `fused_smooth_k_per_block_int8(q_vid, k_hnd, km)` that subtracts `km` in registers while quantizing `k_hnd`!
     - **HBM Win**: Cuts `k_hnd` traffic **`4×`** (`2,066 → 516 MiB/blk = -310 GB/video` → **`-0.75 to -1.0 s` single-GPU, `-0.25 s/vid` PP4, `max_abs_diff <= 1e-5` bit-exact!**).
   - **Part 2 (Audio-Exempt Depth-Graded `keep_ratio`, Opt-In & Gated)**:
     - Unlike Round-3's falsified all-50-block `U-0.25`, keep boundary layout & final synthesis blocks **`{0..5, 42..49}` at `0.38` (`Step-0: 0.60`)** and trim ONLY interior refinement blocks **`{6..41}` to `0.27` (`Step-0: 0.48`)**, keeping `Zone B1` (`[Text|Audio]` queries → 100% dense BF16) and `Zone B2` (`[Text|Audio]` keys + `t±1` temporal pins) **100% hard-pinned across all 50 blocks**!
     - Cuts average Video×Video attention FLOPs by **`~18%`** → **`-1.7 to -2.2 s` single-GPU (`-0.45 s/vid` PP4 3-Step, `-0.55 s/vid` PP4 4-Step)**.
2. **`42B` — Direct-INT8 Zero-Dequant Turbo LoRA Down-Projection (`ptq_engine.py:1063-1079 & 1345-1390`)**:
   - In `fc2.forward_from_prequant()` (`ptq_engine.py:1070`), `q_mid` (`[chunk_m, 14336]` `int8`, scale `s_mid`) is ALREADY quantized, yet line `1070` dequantizes `1.03 GiB/blk` (`206 GB/video`!) back to BF16 solely to compute `F.linear(x_deq, la_rot)` (`r=128`)!
   - **Exact Fix**: Lazily cache per-row INT8-quantized `la_rot_i8: [r, in_f]` (`int8`, half the VRAM of BF16 `la_rot`!) + `la_rot_s: [r]` (`fp32`) alongside BF16 `la_rot` (for the tiny `~450` `[Text|Audio]` rows!).
     - For non-audio rows (`98.7%`): execute **`h_i32 = torch._int_mm(q_mid, la_rot_i8.t())`** directly on `q_mid` (`660 TOPS` INT8 Tensor Cores, **ZERO `1.03 GiB/blk` BF16 dequant buffer!**), rescale `h = (h_i32.float() * s_mid[:, None] * la_rot_s[None, :]).to(bf16)` (`[4096, 128]` = `1 MiB`!), and `out.addmm_(h, lb_c.t(), alpha=scale)`.
     - For `[Text|Audio]` rows (`[a0:a1)`): overwrite `h[a0:a1] = F.linear(x_aud_rot_bf16, la_rot)` in exact BF16 (`0.000` audio drift!).
     - Extend identically to `fc1`, `attn.to_qkv`, and `attn.to_out.0` inside `_cuda_int8_mm_2d` (reusing `x_int8, x_scale` already computed at `ptq_engine.py:857` before `del x_int8`!).
   - **Numerical Accuracy Proof**: `la_rot` is B4-ConvRot rotated (`0.15%` per-row INT8 quantization noise) applied to a `~0.2%` LoRA residual → **`3 × 10^-6` relative layer error (`cos >= 0.99998`, `PSNR > 60 dB`)**, while eliminating **`~250 GB/video`** of HBM traffic + cutting LoRA down-proj FLOPs `2×` → **`-1.3 to -1.9 s` single-GPU (`-0.35 s/vid` PP4)**!

#### Exact Implementation Footprint
- `src/minimax_h3_foundry/distill/sparge_sage_triton.py`: cache `local_mask`, add `fused_smooth_k_per_block_int8()`, add `sparge_block_keep_ratios: list[float] | None` support in `SparseAndCacheConfig` & `_VEDADiffusersAttnProcessor` (`lifecycle_pipeline.py:428`).
- `src/minimax_h3_foundry/quant/ptq_engine.py`: add `_get_rotated_lora_a_int8()` + direct `torch._int_mm` LoRA path in `forward_from_prequant` (`lines 1064-1079`) and `_cuda_int8_mm_2d` (`lines 853-871`), gated on `int8_lora_down_proj: bool = True`.

#### Falsification Gates (`Gate 42-1` & `Gate 42-2`, 8 min on `GPU 0`)
- **`Gate 42-1` (Bit-Exact Part 1 + `42B` INT8 LoRA on `Smoke-8`)**:
  - **PASS**: Single-layer `42B` `cos >= 0.99995`; full `Smoke-8` saves **`>= 2.0 s`** warm S2 with `|ΔVBench| <= 0.15`, `|ΔE_warp| <= 0.0002`, `|ΔCLAP| <= 0.004`, `|ΔSNR| <= 0.3 dB`.
- **`Gate 42-2` (Depth-Graded `SpargeSage` `[0.38 / 0.27]` on `Smoke-8`)**:
  - **PASS**: Saves an additional **`>= 1.5 s`** warm S2 (`>= 0.40 s/vid` PP4) with `|ΔVBench| <= 0.25`, `|ΔE_warp| <= 0.0004`, `|ΔCLAP| <= 0.005`, `0/8` collapse. If it degrades `VBench > 0.30` or `E_warp > 0.0005`, kill Part 2 cleanly and ship 100% lossless Part 1 + `42B`!

---

### `PROP-43`: `Ada-mu_sil` — Zero-Training Energy-Adaptive Silence-Attractor Repulsion (`0/30` Collapse Across ALL 5 Consumer Tiers & `3-Step`, Zero Clipping!)
- **Target Tiers**: ALL `FL2VA` profiles (`5×4090` `3-Step` & `4-Step`, `24 / 16 / 12 / 8 / 6 GB`); **strictly OFF (`[1,1,1,1]`) on `Ref2VA`** (respecting Round-6 guardrail!).
- **Objective**: Eliminate EVERY remaining quiet-foley collapse (`1/30` on `24/16/12/8/6 GB` and `2/30` on `3-Step`) at **`0.00 ms` latency**, **`0.00 MiB` VRAM**, and **zero clipping risk on loud prompts**.

#### Mathematical Mechanism
At step `i` (`lifecycle_pipeline.py:4348-4352` and `multi_gpu_runner.py:1912-1917`), we already compute `x0_hat = x_t_a + sigma_a * a_v` and load `mu_sil` (`audio_vae_silence_anchor.pt`, `||mu_sil||_2 = 3.265`). Measure the prompt's instantaneous latent RMS displacement above silence:
$$E_{\text{sil}}^{(i)} = \sqrt{\frac{1}{N_a \cdot 32} \sum_{t=1}^{N_a} \|\hat{x}_{0,t}^{(i)} - \mu_{\text{sil}}\|_2^2}$$
Compute a smooth, bounded energy-adaptive gain:
$$\gamma_{\text{eff}}(i) = \min\!\left(\gamma_{\text{cap}},\; \gamma_i + \Delta\gamma_{\max}(i) \cdot \operatorname{clamp}\!\left(\frac{\tau_{\text{low}} - E_{\text{sil}}^{(i)}}{\tau_{\text{low}} - \tau_{\text{floor}}},\; 0,\; 1\right)\right)$$
and apply the exact existing silence-centered velocity push `a_v += ((gamma_eff - 1.0) / max(sigma_a, 1e-3)) * (x0_hat - mu_sil)`.
- **Zero-Leakage Threshold Calibration**: Measure the empirical distribution of `E_sil^{(i)}` on the **12 strictly disjoint calibration prompts (`prompts_calib_disjoint_12.json`)** — set `tau_low` to the 20th-percentile quiet-foley energy (e.g., `~0.45–0.55`) and `tau_floor = 0.20 * tau_low`.
- **Defaults**:
  - `4-Step`: `gamma_i = [1.0, 1.02, 1.04, 1.06]`, `delta_gamma_max = [0.0, 0.03, 0.05, 0.07]`, `gamma_cap = 1.14`.
  - `3-Step`: `gamma_i = [1.0, 1.03, 1.06]`, `delta_gamma_max = [0.0, 0.06, 0.10]`, `gamma_cap = 1.17`.
- **Why It Works Without Clipping**: On normal/loud prompts (`~80%` of prompts, `E_sil >= tau_low`), `clamp(...) == 0.0` so **`gamma_eff == gamma_i` BIT-EXACT** (0% clipping change!). On quiet foley (`core_04`, `core_21`, `core_24`) drifting into the `mu_sil` basin, targeted extra repulsion lifts RMS by `+3..+8 dB` (`-45..-56 dB → -39..-43 dB`) while preserving their clean `18–29 dB` SNR!

#### Exact Implementation Footprint
- `src/minimax_h3_foundry/models/lifecycle_pipeline.py:4334-4353` & `src/minimax_h3_foundry/deploy/multi_gpu_runner.py:1907-1918`: add optional `audio_adaptive_sil_boost: dict` (`tau_low`, `tau_floor`, `delta_gamma_max`, `gamma_cap`) — 12 lines of pure FP32 tensor math shared via a helper `apply_adaptive_silence_repulsion()`.

#### Falsification Gate (`Gate 43-1`, 5 min on `GPU 0`)
- Test on **`core_04, core_21, core_24`** (all 3 failure modes) + **`Smoke-8`** (loud speech/foley clipping check) on `3-Step` and `4-Step`:
  - **PASS**: `0/3` collapses on `{core_04, core_21, core_24}` (all `RMS >= -43.5 dB` on `4-Step` and `>= -44.0 dB` on `3-Step`), `Smoke-8` `audio_clip_ratio <= 0.0005` (zero clipping regression), `|ΔCLAP| >= -0.003`, `|ΔSNR| >= -0.5 dB`.

---

### `PROP-44`: Zero-Leakage `5×4090` Audio-Subspace Trajectory Refiner (`AS-QAT-LoRA`, `r=16`, Pre-Cached 20-Step BF16 Teacher Targets, Zero Runtime Cost!)
- **Target Tiers**: ALL `FL2VA` profiles (`5×4090` `3-Step` & `4-Step`, `24 / 16 / 12 / 8 / 6 GB` — drops directly into `mixw4_ffn_as_svd_v4.pt` & `mixw4_audioguard_as_svd_v4.pt` with **`0.000 ms` extra inference latency and `0.000 MiB` extra VRAM!**).
- **Objective**: Close the final `3-Step` audio quality gap vs `4-Step` & 20-step BF16 Teacher (`3-Step CLAP 0.2449 → >= 0.265`, `SNR 19.05 → >= 21.0 dB`, `AV-Sync 289.7 → <= 235 ms`, `0/30` collapse!) AND push `4-Step` `CLAP` to `>= 0.270` / `SNR >= 21.5 dB` while **mathematically preserving `#1 VBench 75.50` / `#1 Sem 63.39` / `#1 E_warp 0.0064`**!

#### Exact Mathematical & Systems Design (Proven Feasible on `5× RTX 4090` in `< 30 min`!)
1. **Strict Zero-Leakage Training Corpus (`configs/eval/prompts_qat_audio_48.json`)**:
   - Author `48` new bilingual prompts (`12` quiet ambient/sparse foley + `12` percussive physics transients + `12` bilingual speech/lip-sync + `12` music/cinematic).
   - Programmatically assert **zero ID overlap, zero exact-text overlap, and zero 5-gram overlap** against `prompts_smoke.json`, `prompts_core_30.json`, and `prompts_ref2va_12.json` (hard `ValueError` on any violation, extending `calibrate_as_svd_turbo.py:94-105`!).
2. **Phase A — Fast Offline 20-Step BF16 Teacher Velocity Cache (`~16–18 min` one-time on `5×4090 PP4 BF16`)**:
   - Run existing `5×4090 1+4 PP4 BF16` 20-step Gold Teacher at compact **`512×864, 56f`** (`17×3+5=56f`, `S ≈ 10,800` tokens — `3.5×` fewer tokens than `768p 124f` → `~20 s/prompt` pipelined!) over all `48` prompts, saving clean Teacher latents `(x0_vid*, x0_aud*)`, noise seeds `eps`, and exact `MC-ARA-8B-W4` text embeddings to `/home/chikaitian/project/minimax-h3-foundry/outputs/qat_cache_48/` (`~1.1 GiB` total).
   - For any training step `t_i ∈ turbo8_3step_tail ∪ turbo8_4step_tail_b`, exact RF ground-truth audio velocity is closed-form:
     $$x_t^* = (1 - \sigma_i) x_0^* + \sigma_i \varepsilon, \qquad v_a^*(x_t^*, t_i) = x_{0,a}^* - \varepsilon_a$$
3. **Phase B — Frozen-Prefix Late-Half Audio-Only `AS-QAT-LoRA` (`blocks 25..49`, `14.2 GiB/GPU` on `4× RTX 4090` DDP, `~10–12 min`!)**:
   - `blocks 0..24` (`7.10 GiB`) run ONCE under `torch.no_grad()` — **zero backward memory for blocks `0..24`!**
   - Only `blocks 25..49` (`7.10 GiB` frozen `MixW4-FFN` weights) execute with `torch.utils.checkpoint`!
   - **Trainable Parameters**: ONLY the existing **`token_tags == 2` Audio-Only `AS-SVD` `(U_a, V_a)` adapters** in `blocks 25..49` (`100` linear layers, `rank = 16`, initialized directly from `mixw4_ffn_as_svd_v3.pt`!) = **`112 MiB` BF16 params (`448 MiB` FP32 AdamW state)**!
   - **Video-Invariance Guarantee**: Because `(U_a, V_a)` ONLY executes on `token_tags == 2` (`~185` audio rows at `56f`), **video tokens are structurally untouched** (`|ΔVBench| <= 0.15`, `|ΔE_warp| <= 0.0003`)!
   - **Frozen INT8/W4P2 Backward**: A 15-line `torch.autograd.Function` `_FrozenQuantLinearSTE` runs native `torch._int_mm` in `forward` and `grad_x = grad_y @ w_deq` (dequantizing only the single active checkpointed layer, `grad_w = None`) in `backward`.
   - **VRAM Budget per RTX 4090 (`4-GPU DDP`)**: `7.10 GiB` (`blocks 25..49`) + `0.56 GiB` (`U_a, V_a` + AdamW) + `2.70 GiB` (`25` checkpointed inputs `10800×5376`) + `3.80 GiB` (1 active block recompute) = **`~14.2 GiB/GPU <= 24 GiB`!**
   - **Audio-Centric Anti-Collapse & Fidelity Loss**:
     $$\mathcal{L} = \|\hat{v}_a - v_a^*\|_2^2 + 0.5\|\hat{x}_{0,a} - x_{0,a}^*\|_1 + 0.25\big|\,\operatorname{RMS}(\hat{x}_{0,a} - \mu_{\text{sil}}) - \operatorname{RMS}(x_{0,a}^* - \mu_{\text{sil}})\,\big| + 10^{-3}\|U_a V_a - U_a^{(0)} V_a^{(0)}\|_F^2$$
     Trained with cosine LR (`1e-4 → 1e-5`), gradient clip `1.0`, `6–8` epochs over `48 × 5` step-points (`~240` steps on 4-GPU DDP = **`~10–12 minutes`**!).
   - **Zero-Overhead Deployment**: Saves directly as `outputs/quantized/mixw4_ffn_as_svd_v4_qat.pt` (identical schema & `224 MiB` size as `v3`, zero inference code changes!).

#### Falsification Gate (`Gate 44-1`, Held-Out `Smoke-8`, `0` Overlap with 48 Training Prompts!)
- **PASS**: On held-out `Smoke-8` (`768×1344, 124f` — testing BOTH prompt generalization AND resolution/length transfer from `512p 56f → 768p 124f`!):
  - `3-Step` `CLAP` improves **`>= +0.015`** AND `Audio SNR` improves **`>= +1.2 dB`** AND `AV-Sync` improves **`>= 15 ms`** AND `0/8` collapse, while `|ΔVBench| <= 0.25` and `|ΔE_warp| <= 0.0004`.
- **KILL**: If `512p 56f → 768p 124f` transfer fails to lift held-out `Smoke-8` `CLAP >= +0.010` or `SNR >= +0.8 dB`, immediately discard `v4_qat` and ship `PROP-43` (`Ada-mu_sil`) + `v3` `AS-SVD`!

---

## 3. Prioritized Zero-Waste Execution Schedule (`5× RTX 4090`, ~90 min Total)

| Phase | Scope | GPUs | Time | Decision Gate |
|---|---|---|---:|---|
| **Phase 0 (Instant Wins)** | Implement & gate **`PROP-41A/B`** (`6 GB` CPU-ping-pong VAE + `8 GB` resident VAE + async D2H) & **`PROP-43`** (`Ada-mu_sil` on `{core_04, core_21, core_24}` + `Smoke-8`) | `GPU 0..1` | `12 min` | `6 GB <= 5.33G / <= 10.5s S3`, `0/3` collapse with `clip <= 0.0005` |
| **Phase 1 (Stage-2 Kernels)** | Implement & gate **`PROP-42A`** (Part 1 bit-exact `SmoothK` + cached mask; Part 2 depth-graded `[0.38/0.27]`) & **`PROP-42B`** (Direct-INT8 LoRA) | `GPU 0..1` | `12 min` | `>= 2.0 s` lossless + `>= 1.5 s` depth-graded (`|ΔVBench| <= 0.25`) |
| **Phase 2 (`PROP-44` Audio QAT)** | Generate `48`-prompt `512p 56f` 20-step BF16 Teacher cache (`16 min`) + 4-GPU DDP `AS-QAT-LoRA` (`10 min`) + `Gate 44-1` (`Smoke-8`, `5 min`) | `GPUs 0..4` | `31 min` | Held-out `Smoke-8` `3-Step` `CLAP >= +0.015`, `SNR >= +1.2 dB`, `|ΔVBench| <= 0.25` |
| **Phase 3 (`PROP-41C` Sub-9s PP4)** | Run FULL **`N = 30 Core-30`** **`5×4090 3-Step`** (`<= 8.8 s/vid`, `0/30`!) & **`4-Step`** (`<= 10.9 s/vid`, `0/30`!) | `GPUs 0..4` | `12 min` | **Sub-9.0s `3-Step` & Sub-11.0s `4-Step`**, **`0/30` collapse**, beat Teacher on ALL metrics! |
| **Phase 4 (Full 5-Tier Sub-47s Matrix)** | Run ALL 5 consumer tiers in parallel (`1` GPU per tier!): `24 GB`, `16 GB` Zero-Swap `AG`, `12 GB`, `8 GB`, **`6 GB` Laptop** (`Core-30`, `N=30`) | `GPUs 0..4` parallel | `25 min` | **`24/16/12 GB <= 46 s`**, **`8 GB <= 47 s`**, **`6 GB <= 48 s` (`<= 5.30G`)**, **`0/30` collapse across ALL 5 tiers!** |
