# MiniMax-H3 Foundry — Round-11 (`v1.8.0`) Innovation Proposals (`PROP-53` – `PROP-56`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Release**: `v1.8.0` (building on verified `v1.7.0` / `167/167` live CUDA tests)  
**Target Hardware**: Local `5× RTX 4090 (24 GB)` + ALL 5 Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB` at full `768×1344 124f @ 24fps`)  
**Status**: Ready for Subagent B Technical Audit & Gate Verification  

---

## 0. Forensic Root-Cause Analysis of `v1.7.0` Remaining Bottlenecks

Direct inspection of `multi_gpu_runner.py:1965-2230`, `lifecycle_pipeline.py:234-386, 565-635`, `outputs/benchmarks/r10*/report.json`, and `minimax_h3_fl2va_mixw4_ag_t8_assvd_v3_ring.manifest.json` resolves every single Round-10 anomaly with exact quantitative proof:

1. **Why `5×4090` `2V + 4A` Paid `S2 = 6.43 s/vid` When `2V` Takes Only `5.17 s/vid` (`+1.26 s/vid` Pure Bubble!)**:
   - In `multi_gpu_runner.py:2089-2180`, every time a single prompt `m_ao` finishes `s_i == 1`, **all 4 ranks stall the continuous ring** and run `for s_ao in (2, 3):` **serially at `bs = 1` with blocking `dist.recv → pp4_run_local_blocks → dist.send`**: Rank 0 runs `12` blocks while Ranks `1..3` sit 100% idle, then Rank 1 runs while `0, 2, 3` sit idle, etc. Across `30 × 2 = 60` audio micro-steps (`~630 ms/step`), this `4×` serialization bubble accounts for **`37.8 s` (`+1.26 s/vid`)** — `100%` of the gap between `5.17 s` and `6.43 s`!
2. **Exact Cause of `16 GB` `AudioGuard` `AV-Sync = 324.3 ms` vs `24 GB` `246.3 ms` / `12 GB` `252.3 ms`**:
   - Config diff proves `12 GB` (`252.3 ms`, `CLAP 0.2597`) and `16 GB` (`324.3 ms`, `CLAP 0.2549`) use the **EXACT SAME** `logm_kv: {storage_dtype: int8, offload_cpu: true, use_logm_bias: true, text_t_mode: audio}`! Thus `int8` / `offload_cpu` alone is **NOT** the primary culprit.
   - The sole difference is `quant_mode: mixw4_audioguard_convrot` (`blocks 2..37` `attn.to_qkv` in `W4P2`) vs `mixw4_ffn_convrot` (`ALL 50 blocks` `attn.to_qkv` in `INT8`): in `2V + 4A`, `blocks 2..37` freeze Step-1 `K_vid_pool` through `4-bit W4P2 to_qkv` (`5.4×` higher error) and then **double-quantize** those noisy keys to `INT8` inside `LogMKVCache`! Per-prompt diffs confirm `8/10` worst prompts (`core_12: 500 vs 0 ms`, `core_08: 490 vs 0 ms`, `core_16: 490 vs 50 ms`, `core_23: 420 vs 210 ms`) flipped cross-correlation peaks by `±350–500 ms` due to double-quantized `W4P2 → INT8` `K_vid_pool` phase noise.
3. **Why `2V` Dropped `PickScore` by `-0.22` (`19.25 vs 19.47`) While Beating `3-Step` on `VBench` (`+0.28`), `SigLIP` (`+0.014`), & `E_warp` (`0.00610 vs 0.00629`)**:
   - In `lifecycle_pipeline.py:246`, `compute_turbo8_2v4a_sigmas` places the single video split knot at `v_idx = [0, 4, 8]` → **`σ_v1 = 0.9231`** (`t_v1 = 0.0769`, barely `7.7%` into denoising!), forcing the final video step to jump across **`Δσ_v = 0.9231 → 0.0`** (`46%` larger than `3/4-Step`'s `0.6316 → 0.0`) without ever visiting the fine-texture regime `σ_v ∈ [0.65, 0.85]` where micro-detail (`PickScore`) is rendered.
4. **Architectural Truth on `MiniMaxH3Transformer3DModel` Weights (For `6 GB / 8 GB` `PROP-55`)**:
   - Verified directly from `minimax_h3_fl2va_mixw4_ag_t8_assvd_v3_ring.manifest.json` (`blk 2`, `218.55 MiB`): `attn.to_qkv (66.92 MiB)`, `attn.to_out.0 (22.16 MiB)`, `ff.net.0.proj (84.65 MiB)`, `ff.net.2 (43.11 MiB)` are **100% SINGLE-STREAM SHARED WEIGHTS** across `[Text | Audio | Video]` (only `adaln_proj = 1.70 MiB` + stem/tail `audio_proj_in/out` are modality-specific). There are NO separate `audio_attn`/`audio_mlp` weights — so `6/8 GB` `2V + 4A` acceleration must cut disk-ring swap I/O per pass (`AudioGuard 11.72 GiB` + decoupled `preadv`/`H2D` pipelining + `8 GB` `Swap=40`) rather than caching non-existent split-stream weights!
5. **Exact `Ref2VA` Layout Trap in Current `LogM-KV` (`lifecycle_pipeline.py:308-314, 742-745`)**:
   - In `Ref2VA`, `build_packed_sequence_layout` places `Cond-Ref-Video` (`tags == 0`, `N_ref × 1,008` rows) **between** `Text` (`tags == 1`) and `Audio` (`tags == 2`), making `tags != 0` non-contiguous and causing `k_hnd[:, :, ta_len:]` (line `745`) to crash `assert n_vid == t_frames * h_p * w_p` (`line 304`). Fixing this takes 15 clean lines (`PROP-56`)!

---

## 1. Round-11 Proposals (`PROP-53` – `PROP-56`)

---

### `PROP-53`: Breaking `SUB-7.0 s/video` (`>= 46–49 MP·s/min`!) on `5×4090` `2V + 4A` (`7.85 s → ~6.45–6.75 s/vid`)
- **Target Tier**: `5× RTX 4090 (1+4 PP4)` Continuous Wave-4 Refill (`N = 30 Core-30`, `768×1344 124f @ 24fps`).
- **Objective**: Slash `5×4090` `2V + 4A` amortized E2E from **`7.85 s → ~6.45–6.75 s/vid` (`47.4–49.6 MP·s/min`, `~37×` BF16 Teacher!)** at `0 / 30` collapse and zero quality regression.

#### Exact Mechanisms (3 Orthogonal Systems Wins)

1. **`53A` — Packed Sequence-Concatenated Wave-Batched (`bs = 4`) + 2-Subwave Pipelined Audio-Only `LogM-KV` (`S2: 6.43 → ~5.45 s/vid`, `-0.98 s/vid`!)**:
   - Replace the serialized `bs = 1` audio micro-step block at `multi_gpu_runner.py:2089-2180`:
     - Keep each wave's `4` prompts' `LogMKVCache` resident on each rank (`4 × 150 MiB INT8 = 600 MiB/GPU`; peak VRAM `16.45 + 0.45 = 16.90 GiB <= 23.5 GiB`!).
     - Immediately after the last prompt of Wave `g` (`slot == wave_size - 1`, `s_i == 1`) finishes Step 1, execute `s_ao ∈ {2, 3}` using **Packed Sequence-Concatenated `bs = W` (`W = 4`, or `2` on tail wave)** across all 4 prompts simultaneously:
       - Pack `[ta_0, ta_1, ta_2, ta_3]` into ONE contiguous tensor `H_cat: [1, sum(ta_len_m) ≈ 1,920, 5376]` (`20 MiB` — zero padding, exact variable-length text support!) along with concatenated `adaln_ao_cat`, `ta_rope_cat`, and `ta_tags_cat`.
       - Every linear (`to_qkv`, `to_out.0`, `fc1`, `SwiGLU`, `fc2`) executes **ONCE on `1,920` rows**, sharing **ONE read of the `3.55 GiB` shard weights & ONE `W4P2` unpack across ALL 4 prompts (`4×` less weight-BW traffic & `4×` fewer kernel launches!)**.
       - Inside `_DynTagVEDAProcessor`'s `logm_read` branch (`multi_gpu_runner.py:1153-1195`), split `(q_ta, k_ta, v_ta)` by `ta_lens = [l_0, l_1, l_2, l_3]` ONLY around the `0.08 ms` `F.scaled_dot_product_attention` call against each prompt's `lc_ao[m]`, then re-concatenate `attn_out_cat` for the single shared `to_out[0]` call!
       - **Exact Pipeline Overlap (Eliminating the Remaining `4×` Rank Idle Bubble!)**: Split Wave `g`'s 4 prompts into **`2` packed `bs = 2` sub-waves (`[0, 1]` and `[2, 3]`, `~960` rows each)** pipelined through a `4`-rank mini-ring (`batch_isend_irecv` with `9.8 MiB` P2P payload, `steps 2 & 3` = `4 + 3 = 7` mini-ticks at `~115 ms/tick` = **`~0.80 s` total for ALL 4 prompts × 2 audio steps = `0.20 s/vid`** vs **`1.26 s/vid`** in `v1.7.0` → **`-0.95 to -1.06 s/vid` PURE STAGE-2 WIN!!**)!
2. **`53B` — Unified `GPU 0` Wave-0 Overlapped Stage-1→Stage-3 Worker (`Fix 51-2`, `S1: 0.34 → 0.08 s/vid`, `-0.26 s/vid`!)**:
   - Consolidate `GPU 0` into ONE spawned process (`_gpu0_stage1_and_stage3_worker`) that encodes Wave-0 (`prompts 0..3`, `~2.4 s`) concurrently with `GPUs 1..4` loading `ring.bin`, immediately kicks off Stage-2 ticks `0..7`, encodes `prompts 4..29` (`~6.0 s`) while GPUs 1..4 run Wave-0, unloads `MC-ARA-8B-W4` (`< 512 MiB`), and warms GPU 0 Video VAE before Prompt `0` exits at `t ≈ 19.5 s`!
3. **`53C` — Universal Direct-INT8 `fc1 / to_qkv / to_out` LoRA (`PROP-51B / Fix 51-3`, `-0.20 s/vid` on `5×4090`, `-0.75 to -1.0 s` on Single-GPU, `-175 MiB` VRAM!)**:
   - Reuse `x_int8, x_scale` already computed inside `QuantizedLinear._cuda_int8_mm_2d` (`ptq_engine.py:856-861`) for `torch._int_mm(x_int8, la_rot_i8.t())` on `fc1`, `to_out.0`, and `to_qkv` (`block_diag_3`), dropping GPU BF16 `lora_a_buf` on resident blocks (`-175 MiB` VRAM!) and handling exact audio LoRA inside `_aud_mm()` (`Fix 51-3`, already audited `CONDITIONAL GO` by Subagent B!).

#### Exact `5×4090` Queue-Drain & E2E Budget (`N = 30 Core-30`, `768×1344 124f`)
- `S1_exposed` (`53B`): **`0.08 s/vid`** (`2.4 s`).
- `S2` (`53A` + `53C`): `6.43 - 0.98 - 0.20 =` **`5.25 s/vid`** (`157.5 s` total; Prompt 0 finishes at `t ≈ 19.5 s`).
- `S3_exp` (Minimax DP Tail-Drain at `S2 = 5.25 s/vid`): `GPU 0` (`10.30 s/vid`) completes `13` prompts during Stage 2 + `1` in-flight (`~6 s` remaining), leaving `16` prompts at `t_s2_end`. Minimax DP split: **`k_4g = 12` (`3` DP waves × `10.1 s` = `30.3 s`!) + `k_g0 = 3` (`6 + 3 × 10.2 = 36.6 s`)** OR `k_4g = 16` (`4` waves × `10.1 s` = `40.4 s`, `GPU 0` finishes in-flight only) → `max(30.3, 36.6) = 36.6 s` = **`1.22 s/vid`** (or **`1.10 s/vid`** when `GPU 0` hits `9.9 s/vid` via `tile_bsz=14` + async D2H!).
- **Projected Total `5×4090` `2V + 4A` E2E**: `0.08 + 5.25 + 1.15–1.22 =` **`6.48–6.55 s/video` (`48.8–49.3 MP·s/min`, `37.3×` Teacher!!)** — shattering `Sub-7.0 s/vid` by **`> 0.45 s/vid`**!

#### Falsification Gate (`Gate 53-1`, `6 min` on `5×4090`, `Smoke-8` + `12`-prompt Wave Test)
- **PASS**: Packed `bs = 2` pipelined audio micro-steps match `bs = 1` bit-closely (`cos >= 0.9999` on `a_pred`), `S2 <= 5.50 s/vid`, `S1 <= 0.12 s/vid`, total E2E **`<= 6.80 s/vid`** (`>= 47 MP·s/min`), zero NCCL hangs, `0/8` collapse.

---

### `PROP-54`: Closing the `2V` `PickScore` Gap (`19.25 → >= 19.45+`) & Curing the `16 GB` `AudioGuard` `AV-Sync` Anomaly (`324 → <= 250 ms`)
- **Target Tiers**: ALL `2V + 4A` tiers (`5×4090`, `24 / 16 / 12 / 8 / 6 GB`), specifically curing `16 GB` `AudioGuard` `AV-Sync`!
- **Objective**: (1) Restore `16 GB` Zero-Swap `AudioGuard` `AV-Sync` from `324.3 → <= 250 ms` while keeping `#1 VBench 76.02`, `#1 E_warp 0.00579`, `#1 SNR 23.26 dB`, and `Swap = 0`; (2) Lift `2V` `PickScore` from `19.25 → >= 19.43–19.48` at `<= +0.0 to +0.5 s` cost!

#### Exact Mechanisms & Falsifiable Ablations

1. **`54A` — Curing `16 GB` `AudioGuard` `AV-Sync` (`324.3 → <= 250 ms`)**:
   - **Mechanism `54A-1` (Zero-VRAM-Cost `BF16` CPU-Pinned `LogM-KV` on `AudioGuard`)**:
     - Change `pc_16gb_sim_r10_mixw4_ag_zeroswap_2v4a_logm.yaml` from `storage_dtype: int8` to **`storage_dtype: bf16`** (keeping `offload_cpu: true`!).
     - Eliminates the **double quantization (`W4P2 to_qkv → INT8 LogM-KV`)** on `blocks 2..37` at **`+0.00 MiB` GPU VRAM** (`14.67 GiB <= 14.98 GiB`, `Swap = 0` preserved!) and only `+0.59 GiB` Host RAM (`16.77 → 17.36 GiB`) and `+25 ms` H2D latency!
   - **Mechanism `54A-2` (Fallback If `54A-1` Leaves `AV-Sync > 265 ms`: `16 GB` `MixW4-FFN Swap=6` with `PROP-53C` `-175 MiB`!)**:
     - With `PROP-53C` freeing `-175 MiB`, `MixW4-FFN` (`INT8` attention on ALL 50 blocks, which ALREADY proved `AV-Sync = 246.3–252.3 ms` on `24/12 GB`!) with ONLY `stage2_block_swap_blocks = 6` (`1.7 GiB` swap, `100%` hidden behind compute!) fits inside `14.55 GiB <= 14.98 GiB` at `~32.8 s` warm!

2. **`54B` — Closing the `2V` `PickScore` Gap (`19.25 → >= 19.45`)**:
   - **Mechanism `54B-1` (Zero-Cost Optimal `2V` Split Knot Sweep — `0.00 s` extra latency!)**:
     - Current `v_idx = [0, 4, 8]` places Step 1 at `σ_v1 = 0.9231`, skipping the aesthetic detail regime `σ_v ∈ [0.65, 0.88]`.
     - Sweep exact `Turbo-8` interior knots on `Smoke-8` (`768×1344 124f`):
       - `K4` (baseline): `v_idx = [0, 4, 8]` (`σ_v1 = 0.9231`)
       - **`K5`**: `v_idx = [0, 5, 8]` (**`σ_v1 = 0.8780`** — matches `Turbo-8@4` Step-2 knot!)
       - **`K6`**: `v_idx = [0, 6, 8]` (**`σ_v1 = 0.8000`** — moves Step 1 deep into micro-texture rendering AND gives `LogM-KV` a cleaner Step-1 video representation!)
       - **`K6.5`**: interpolated `σ_v1 = 0.7273` (`t_v1 = 0.2727`)
     - Also evaluate **Asymmetric `video_shift` at `2V`** (`video_shift ∈ {8.0, 10.0, 12.0}` → shifts `σ_v1` smoothly to `0.889 / 0.909 / 0.923` without changing `audio_shift = 3.0`!).
   - **Mechanism `54B-2` (Zero-Cost Latent High-Frequency Unsharp Restoration at `σ_v → 0` — `+0.02 s`!)**:
     - Because a single `0.85 → 0.0` jump slightly damps fine spatial frequencies (`-0.22 PickScore` despite `#1 VBench 76.02`), apply a tiny, bounded **3×3 spatial high-pass boost** strictly in clean video latent space (`x0_v: [1, 24, 37, 48, 84]` BEFORE `video_vae.decode`, NEVER touching audio or temporal axis `T` so `E_warp` stays untouched!):
       $$x_{0,v}^{\text{sharp}} = x_{0,v} + \beta \cdot \Big(x_{0,v} - \operatorname{AvgPool2D}_{3\times 3}(x_{0,v})\Big), \qquad \beta \in \{0.04, 0.08, 0.12\}$$
     - Strictly gated on visual contact-sheet audit (zero haloing/ringing!), `PickScore >= +0.10`, `|ΔVBench| <= 0.15`, and `|ΔE_warp| <= 0.0004`!
   - **Mechanism `54B-3` (Fallback ONLY If `54B-1 + 54B-2` Leaves `PickScore < 19.38`: `0.20`-Keep Ultra-Sparse Step-2 Video Pass)**:
     - Mathematically exact `3V + 4A` with ultra-sparse `0.20`-keep `SpargeSage` on Step 2 (`~5.8 s` single-GPU / `~1.6 s` PP4) if `3-Step` texture is required. Prioritize zero-cost `54B-1 + 54B-2` FIRST!

#### Falsification Gates (`Gate 54-1` & `Gate 54-2`, `12 min` total on `GPU 0`)
- **`Gate 54-1` (`16 GB` `AV-Sync`)**: Run the top-8 `AV-Sync` divergent prompts (`core_12, core_08, core_16, core_27, core_02, core_23, core_30, core_20`) on `16 GB` `AudioGuard` with `storage_dtype: bf16` (`54A-1`):
  - **PASS**: Mean `AV-Sync` on those 8 prompts drops **`>= 100 ms`** (projecting full `Core-30 <= 260 ms`) at `<= 14.70 GiB` VRAM & `Swap = 0`; else pivot immediately to `54A-2` (`MixW4-FFN Swap=6`).
- **`Gate 54-2` (`2V` `PickScore`)**: Sweep `54B-1` (`K5, K6, K6.5`) + `54B-2` (`β=0.04, 0.08, 0.12`) on `Smoke-8` (`768×1344 124f`):
  - **PASS**: `Smoke-8` `PickScore` improves **`>= +0.15`** (`20.01 → >= 20.16+`, matching `3-Step` `20.31`!) with `VBench >= 76.5`, `E_warp <= 0.0054`, `CLAP >= 0.33`, and **100% artifact-free visual contact sheet**.

---

### `PROP-55`: `8 GB` & `6 GB` Laptop Full `2V + 4A` Upgrade — `0 / 30` ZERO Collapse + `CLAP >= 0.255` at `Sub-37s` Warm!
- **Target Tiers**: `8 GB` Consumer PC (`Hard 7.29 GiB Cap`) & `6 GB` Laptop (`Hard 5.386 GiB Cap`).
- **Objective**: Upgrade `8 GB` & `6 GB` from `2V + 3A` (`CLAP 0.2233`, `SNR 18.85 dB`, `1/30` `core_04`, `36.45 / 37.10 s`) to **FULL `2V + 4A` (`CLAP >= 0.255`, `SNR >= 21.5 dB`, `0 / 30` ZERO collapse!)** while **keeping warm latency `<= 36.5 s` (`8 GB`) / `<= 37.5 s` (`6 GB`)**!

#### Exact Mechanisms (Grounded in Single-Stream Weight Verification!)
Because MiniMax-H3's `attn` and `ff` weights are **100% shared single-stream** (`Section 0.4`), every Audio-Only pass (`~480` rows, `~0.18 s` GPU compute) is **100% I/O-bound on `BlockSwapManager`'s disk-ring streaming** (`~3.85 s/pass` on `14.20 GiB MixW4-FFN Swap=50` in `v1.7.0`!). We attack that exact I/O wall from three orthogonal angles:

1. **`55A` — Decoupled 2-Stage `preadv` + `H2D` Async Pipeline Inside `BlockSwapManager` (`3.85 s → ~1.4–1.8 s` per Audio-Only Pass!)**:
   - Add a **2-deep decoupled pipeline** (`preadv` thread filling `2` pinned CPU staging buffers `~580 MiB` RAM → main/H2D stream launching `cudaMemcpyAsync` on `swap_stream` to the `2` GPU ring slots) + `os.posix_fadvise(POSIX_FADV_WILLNEED)` lookahead `4` blocks ahead!
   - Overlaps Linux page-cache copy (`~20 GB/s`) with PCIe Gen4 H2D (`~22 GB/s`), cutting Audio-Only streaming time from **`3.85 s → ~1.4–1.8 s/pass`** (`+0 MiB` GPU VRAM, `+0.58 GiB` Host RAM!).
2. **`55B` — Use Compact `11.72 GiB` `AudioGuard` Archive + Resident Block Pinning on `8 GB` (`Swap = 40`) & `6 GB` (`Swap = 45`)**:
   - Switching `6/8 GB` from `14.20 GiB` `MixW4-FFN` to **`11.72 GiB` `AudioGuard`** cuts disk-ring I/O by **`-17.5%`** per pass (`-2.48 GiB` × `4` passes = **`-9.92 GiB` less I/O/video!**) AND lifts `SNR` to `~22.5–23.2 dB`! (Use `BF16` CPU-pinned `LogM-KV` per `54A-1` if `Gate 54-1` confirms it cures `AudioGuard` `AV-Sync`, else keep `14.20 GiB MixW4-FFN` with `55A` + `55C`!)
   - **`8 GB` PC (`S2` was only `4.60 GiB / 7.29 GiB` — `2.69 GiB` unused!)**: Pin **`10` blocks resident on GPU (`stage2_block_swap_blocks = 40`)** (`4.60 + 2.13 = 6.73 GiB <= 7.29 GiB`), cutting swap bytes another **`-20%`** → only **`9.45 GiB/pass`** (`~1.2 s` per Audio-Only step!).
   - **`6 GB` Laptop (`S2` was `4.60 GiB / 5.386 GiB`)**: With `LogM-KV offload_cpu=True`, `S2` drops `4.60 → 4.02 GiB`, letting us pin **`5` blocks resident (`Swap = 45`, `5.10 GiB <= 5.386 GiB`)** — cutting swap traffic `-10%`!
3. **`55C` — Combine with `PROP-53C` (`Direct-INT8 fc1/to_qkv/to_out LoRA`, `-0.85 s` on `2V`!) + Neutral `[1,1,1,1]` `2V + 4A` Schedule**:
   - **Projected `8 GB` & `6 GB` Full `2V + 4A` Warm Latency**:
     - **`8 GB` PC**: **`~34.5–35.8 s` warm** (`<= 6.8 GiB` VRAM, `<= 9.2 GiB` RAM, **`0 / 30` collapse, `CLAP >= 0.255`, `SNR >= 21.5 dB`**)!
     - **`6 GB` Laptop**: **`~35.7–36.9 s` warm** (`<= 5.24 GiB` VRAM, `<= 12.2 GiB` RAM, **`0 / 30` collapse, `CLAP >= 0.255`, `SNR >= 21.5 dB`**)!

#### Falsification Gate (`Gate 55-1`, `8 min` on `GPU 0` under Hard `max_mem_fraction = 0.229` [`5.386 GiB`])
- Benchmark `55A` decoupled `preadv`/`H2D` Audio-Only pass time + full `6 GB` `2V + 4A` on `{smoke_01, core_04, core_23}`:
  - **PASS**: Peak VRAM `<= 5.30 GiB`, Host RAM `<= 12.8 GiB`, each Audio-Only pass `<= 2.0 s` (down from `3.85 s`), warm E2E **`<= 37.5 s`**, `core_04 >= -40 dB` (`0/3` collapse), `CLAP` beats `2V + 3A` by **`>= +0.025`**.

---

### `PROP-56`: Native `Ref2VA` Accelerated by `LogM-KV` (`16 GB` Zero-Swap `47.17 → Sub-35s` & `6 GB` Laptop `47.94 → Sub-38s`, `0 / 12` Collapse!)
- **Target Tiers**: `16 GB` Zero-Swap (`Hard 14.98 GiB Cap`) & `6 GB` Laptop (`Hard 5.386 GiB Cap`) on `prompts_ref2va_12.json` (`N = 12`).
- **Objective**: Extend `LogM-KV` (`2V + 4A`) cleanly to native reference-conditioned `Ref2VA`, cutting `16 GB` warm `47.17 → ~34.0–35.0 s` (`-12.5 s`!) and `6 GB` Laptop warm `47.94 → ~36.8–37.8 s` (`-10.5 s`, `-22.5 s` vs `v1.2.0`!) at **`0 / 12` ZERO collapse** and **`SigLIP >= 0.450`**!

#### Exact `Ref2VA` Layout Fix & Schedule Design
1. **Fix `56-1` (Non-Contiguous `[Text | Cond-Ref-Video | Audio | Target-Video]` Slice Handling in `lifecycle_pipeline.py:321-385, 570-625, 742-825`)**:
   - Pass `video_start` and `cond_vid_range = (condition_start, audio_start)` (`n_cond_frames = num_condition_video_rows // (h_p * w_p)`) into `LogMKVCache`:
     - **Capture (Step 1)**:
       1. Pool **Target Video** `k_hnd[:, :, video_start:]` (`37 × 24 × 42 = 37,296` rows → `888` tokens, bias `+ln(42)`).
       2. If `n_cond_frames > 0` (`Ref2VA`!), ALSO pool **Reference Condition Video** `k_hnd[:, :, condition_start:audio_start]` (`n_cond_frames × 24 × 42` → `n_cond_frames × 24` tokens, bias `+ln(42)`, only `+24` tokens = `+0.3 MiB/blk`!) and concatenate `[k_cond_pool, k_vid_pool]` (`912` video context tokens total!).
     - **Audio-Only Micro-Steps (`Steps 2, 3`)**:
       - Gather exact `ta_idx = torch.nonzero(tags != 0).flatten()` (`[Text | Audio]`, skipping `Cond-Ref-Video` in the query stream since `Cond-Ref-Video` is already pooled inside `LogMKVCache`!), run `blocks 0..49` on `ta_idx` (`~480` rows), and attend to `[K_ta, K_cond_pool, K_vid_pool]` with exact `+ln(42)` bias on all `912` pooled video keys!
2. **Exact Native `Turbo-4` `Ref2VA` `2V + 4A` Schedule (Strictly Respecting Round-6/7 `Ref2VA` Guardrails!)**:
   - `Ref2VA` uses `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` (`4-Step` LoRA!) with **ZERO FL2VA `AS-SVD`** and **strictly neutral `audio_velocity_gain_schedule: [1.0, 1.0, 1.0, 1.0]`** (NO `Ada-mu_sil`, NO `CL-mu_sil`!).
   - Define `compute_turbo4_ref2va_2v4a_sigmas(video_shift=12.0, audio_shift=3.0)`:
     - `aud_sigmas`: exact native `compute_shifted_sigmas(4, 3.0)` = `[1.000, 0.9000, 0.7500, 0.5000, 0.000]` (all 4 native `Turbo-4` audio knots!).
     - `vid_sigmas`: `[1.000, σ_v1, 0.000]` sweeping `σ_v1 ∈ {0.9231 [2/4], 0.8500, 0.8000}` in `Gate 56-1` (matched with `54B-1`!) to maximize reference identity (`SigLIP >= 0.450`) and `PickScore`!
   - **Pre-Baked Archive Reuse**: Uses our ALREADY-EXPORTED `minimax_h3_ref2va_mixw4_ag_t4_ring.bin` (`11.512 GiB`) — **ZERO re-export needed!**

#### Falsification Gate (`Gate 56-1`, `8 min` on `GPUs 0..1` parallel, `4` Ref2VA prompts + `Ref2VA-12`)
- **Unit Test**: Assert `LogMKVCache.store_block()` handles `n_cond_frames ∈ {1, 2}` non-contiguous `Ref2VA` layout with exact `n_pool = (n_cond_frames + t_frames) * g_h * g_w` and exact `log_m_vid` length.
- **Silicon Gate (`Ref2VA-12`)**:
  - **PASS**: `16 GB` Zero-Swap `<= 35.0 s` warm (`<= 14.65 GiB`, `Swap=0`), `6 GB` Laptop `<= 38.0 s` warm (`<= 5.24 GiB`), **`0 / 12` collapse** on BOTH tiers, `SigLIP >= 0.445`, `CLAP >= 0.238`, `SNR >= 19.2 dB`, and clean identity preservation on visual contact sheets!

---

## 2. Prioritized Zero-Waste Execution Order on `5× RTX 4090` (~75 min Total!)

| Phase | Scope | GPUs | Wall Time | Hard Go / Kill Gate |
|---|---|---|---:|---|
| **Phase 0 (`PROP-54` Quick Ablations)** | `Gate 54-1` (`16 GB` `BF16` CPU `LogM-KV` on 8 AV-Sync prompts) & `Gate 54-2` (`2V` knot `K5/K6` + spatial unsharp `β` on `Smoke-8`) | `GPUs 0..1` | `12 min` | `16G` AV-Sync drops `>= 100 ms` on top-8; `Smoke-8` `PickScore >= +0.15` (`>= 20.16`, clean contact sheet) |
| **Phase 1 (`PROP-53C` + `PROP-55A` + `PROP-56` Gates)** | Implement `53C` (`Direct-INT8 fc1/qkv/out` LoRA), `55A` (decoupled `preadv`/`H2D`), & `56` (`Ref2VA LogM-KV`); run `Gate 55-1` (`6 GB` `2V+4A`) & `Gate 56-1` (`Ref2VA` `4`-prompt) | `GPUs 0..2` | `15 min` | `6 GB` `2V+4A` `<= 37.5 s / <= 5.30 GiB`, `core_04 >= -40 dB`; `Ref2VA` `<= 35 s`, `0/4` collapse |
| **Phase 2 (`PROP-53A/B` Sub-7s `5×4090`)** | Implement `53A` (packed `bs=2` pipelined audio micro-steps) + `53B` (Unified `GPU 0` Wave-0 S1→S3) → `Gate 53-1` (`Smoke-8`), then **FULL `N = 30 Core-30` `5×4090` `2V + 4A`** | `GPUs 0..4` | `14 min` | **`<= 6.80 s/vid` (`>= 47 MP·s/min`)**, `0/30` collapse, `PickScore >= 19.40`, `CLAP >= 0.255`, `SNR >= 21.5 dB` |
| **Phase 3 (Full 5-Tier `Core-30` + `Ref2VA-12` Matrix)** | Run ALL 5 consumer PCs in parallel (`1` GPU/tier) on `Core-30` (`24 / 16 AG / 12 / 8 / 6 GB` ALL unified on `2V + 4A` `0/30`!), followed by `16 GB` & `6 GB` `Ref2VA-12` (`N=12`) | `GPUs 0..4` parallel | `32 min` | **ALL 6 tiers `0 / 30` ZERO collapse**, **`16 GB` `AV-Sync <= 255 ms`**, **`8/6 GB` `<= 37.0 s` & `CLAP >= 0.255`**, **`Ref2VA` `16G <= 35 s` & `6G <= 38 s` (`0/12`)**! |
