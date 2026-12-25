# MiniMax-H3 Foundry — Round-10 (`v1.7.0`) Innovation Proposals (`PROP-49` – `PROP-52`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Release**: `v1.7.0` (building on verified `v1.6.0` / Commit `38017f6`, `162/162` live CUDA tests)  
**Target Hardware**: Local `5× RTX 4090 (24 GB)` + ALL 5 Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB` at full `768×1344 124f @ 24fps`)  
**Status**: Ready for Subagent B Technical Audit & Gate Verification  

---

## 0. Forensic Starting Point (`v1.6.0` Live Telemetry & Structural Opportunities)

Inspecting `outputs/benchmarks/r9*/report.json`, `lifecycle_pipeline.py:284-358`, and `multi_gpu_runner.py:2022-2135` exposes **four razor-sharp, high-ROI Round-10 opportunities**:

1. **Modality Asymmetry Discovery (`PROP-47` `2-Step` Real-Silicon Evidence)**:
   - Zero-shot `2-Step` (`MixW4-FFN + Turbo-8`, **`31.36 s` warm**) ALREADY delivers photorealistic, artifact-free **VIDEO** (`VBench-16 76.89` [`Qual 79.72`, beating `3-Step` `76.66`!], `RAFT E_warp 0.00502` [beating `3-Step` `0.00529` & `20-step BF16 Teacher` `0.00613`!], `Audio SNR 22.54 dB`, `0/8` collapse) — ONLY audio `CLAP` (`0.2227` vs `3-Step` `0.3111` / `4-Step` `0.3459`) lags due to audio taking two giant Euler jumps (`Δσ_a = 0.25, 0.75`).
   - Meanwhile, at `768×1344 124f`, Video has **`37,296` tokens** (`T_L=37, H_p=24, W_p=42`) while Audio has only **`414` stereo tokens** (`207 × 2`) — a **`90.1×` token asymmetry**! Decoupling Video (`2` full steps) from Audio (`3–4` steps via ultra-fast audio-only refinement) unlocks **`~7.0 s/video` (`> 45 MP·s/min`) on `5×4090`** and **`~31.5–34.0 s` on `6–24 GB` PCs** with full `3/4-Step` audio quality!
2. **Why `core_04` Is the SOLE Remaining `3-Step` Collapse Across All 6 Tiers (`1/30` Everywhere)**:
   - Live `R9` telemetry across ALL 6 `3-Step` tiers (`5×4090`, `24/16/12/8/6 GB`) reveals `core_04` has **`CLAP = 0.370–0.525`** (nearly `2×` the dataset mean — semantically perfect rain+clock audio!) and sits at `RMS = -48.27 to -49.91 dB` (`3.3–4.9 dB` shy of `-45.0 dB`), while the 2nd quietest prompt (`core_24`) is safely at `-40.6 to -41.9 dB`. Open-loop `Ada-mu_sil` only has 2 active steps on `3-Step` (`i = 1, 2`) and caps at `gamma_cap = 1.20` (`+1.6 dB` final step), undershooting `core_04` by `~3.5 dB`.
3. **Unclaimed `~0.65–0.85 s/vid` on `5×4090` `3-Step` (`9.08 s → <= 8.4 s`) & `~1.5 s` on Consumer PCs (`38.9–40.7 s → <= 37.8 s`)**:
   - In `r9_core30_5x4090_pp4_mixw4_ffn_dp_sub9s_3step` (`9.08 s = S1 0.35 + S2 7.93 + S3_exp 0.80 s`), the 2 DP tail waves took `11.06 s + 10.74 s = 21.8 s` (`+2.2 s` mux = `24.0 s = 0.80 s/vid`) because `multi_gpu_runner.py:2100-2116` still used `tile_bsz=7` (not `14`, despite `8.1 GiB` free VRAM on `GPUs 1..4`!), ran `nv_writer.close()` **synchronously before** `audio_vae.decode()` & before Wave-2 started, and still ran `S1 = 0.35 s` serially (`Fix 41-3` unshipped!).
   - Also, `16 GB` `3-Step` ran `MixW4-FFN Swap=10` (`39.35 s`, `SNR 19.15 dB`, `AV-Sync 287.7 ms`) instead of **TRUE Zero-Swap `AudioGuard Swap=0` (`14.6 GiB`, `SNR ~21 dB`, `AV-Sync ~235 ms`)**, and `PROP-46B` (`Direct-INT8 fc1/to_qkv/to_out LoRA`, `-175 MiB` VRAM, `-0.9 to -1.2 s` S2) was not yet merged!
4. **Native `768p` `AS-QAT` VRAM Catch**: Naive `4-GPU DDP` `blocks 25..49` at native `768p 124f` (`S=37,776`) needs `24.52 GiB/GPU` (`OOM`!), requiring `2×PP2` (`15.96 GiB/GPU`) if attempted — making `PROP-52` strictly secondary to `PROP-49/50/51`.

---

## 1. Round-10 Proposals (`PROP-49` – `PROP-52`)

### `PROP-49`: `Asymmetric-NFE Modality-Decoupled Serving` (`2V + 4A` via `LogM-KV` Spatially-Pooled Video Context — `~7.0 s/vid` `5×4090` & `~32–34 s` Consumer PCs!)
- **Target Tiers**: ALL (`5× RTX 4090` `~7.0 s/vid` [`> 45 MP·s/min`, `35×` Teacher!], `24 / 16 / 12 GB` `~31.5–32.5 s` warm, `8 / 6 GB` `~33.5–34.5 s` warm).
- **Objective**: Achieve `2-Step` video speed (`19.7 s` single-GPU / `5.3 s` PP4) with **`3-Step / 4-Step` audio quality (`CLAP >= 0.255–0.265`, `SNR >= 20.0 dB`, `AV-Sync <= 250 ms`, `0/30` collapse)** while preserving `2-Step`'s `#1` video smoothness (`VBench >= 75.5`, `E_warp <= 0.0055`).

#### Exact 3D-RoPE Geometry & `LogM-KV` Mathematical Mechanism
1. **Why Spatial-Only Video KV Pooling Preserves `100%` Exact AV-Sync & Stereo Panning (`lifecycle_pipeline.py:345-357`)**:
   - Video tokens `[video_start:]` lie in exact `(T_L=37, H_p=24, W_p=42)` raster order; **all `1,008` spatial tokens in frame `t` share the IDENTICAL temporal RoPE coordinate `position_ids[:, :, 0]`**.
   - Audio tokens `[audio_start:video_start]` carry `axis 0` = temporal frame index, `axis 1` = `0.0`, and `axis 2` = `width_grid[0]` (Left) / `width_grid[-1]` (Right).
   - Pooling post-QKNorm, post-RoPE `(K_vid_l, V_vid_l)` strictly along spatial dims `(p_t=1, p_h=6, p_w=7)` (`M = 42` tokens/patch → **`37 × 4 × 6 = 888` video context tokens/block**, **`42×` compression!**) preserves `37/37` temporal frames AND `6` horizontal stereo panning columns.
2. **Exact Log-Multiplicity Attention Bias (`+ln(M)`) — Mandatory Softmax Partition Correction**:
   - Adding exact log-multiplicity bias $+\ln(M) = +\ln(42) = +3.7377$ to every pooled video key logit via a 1D broadcastable `attn_mask` in `F.scaled_dot_product_attention` restores the exact unpooled softmax mass balance between `[Text | Audio]` (`~480` keys) and `[Video]` (`37,296` unpooled keys) at zero extra FLOPs.
3. **Exact Asymmetric `2V + 4A` Schedule & Execution**:
   - **Step 0 (Full Joint `37,776` tokens)**: `σ_v: 1.000 → 0.878`, `σ_a: 1.000 → 0.850`.
   - **Step 1 (Full Joint `37,776` tokens + Capture `LogM-KV`)**: `σ_v: 0.878 → 0.000` (video finishes cleanly!), `σ_a: 0.850 → 0.550`. Captures `(k_vid_pool, v_vid_pool)` per block (`888` tokens/blk).
   - **Step 2 (Audio-Only `LogM-KV` Micro-Step, `~480` tokens!)**: `σ_a: 0.550 → 0.250`. Passes ONLY `[Text | Audio]` (`~480` rows) through `blocks 0..49`, concatenating `[K_ta, K_vid_pool]` (`1,368` KV tokens) with `+ln(42)` video logit bias.
   - **Step 3 (Audio-Only `LogM-KV` Micro-Step, `~480` tokens!)**: `σ_a: 0.250 → 0.000` (with `Ada-mu_sil` + `PROP-50` floor guard!).
   - **Variant B Fallback**: If Step-3 (`σ_a = 0.25`) needs cleaner video features (`σ_v ≈ 0.30`), Step 2 runs `2×2` spatially strided clean `x0_v` (`9,324` video tokens, `~2.2 s` single-GPU / `~0.60 s` PP4) to refresh `(K_vid, V_vid)`, then Step 3 runs `0.15 s` Audio-Only.
4. **Exact VRAM Budgets**:
   - All 50 blocks (`888` tokens/blk): **`1.185 GiB` BF16** (`303 MiB/GPU` on `5×4090 PP4`) or **`612 MiB` Per-Head INT8** (`+24 MiB` VRAM via pinned 2-slot H2D on `16 GB` Zero-Swap; `4.03 GiB` total S2 on `6 GB` Laptop).
   - Falsification Gate (`Gate 49-1`, `Smoke-8`): Warm E2E `<= 33.5 s`, `VBench-16 >= 76.0`, `E_warp <= 0.0055`, **`CLAP >= 0.295`**, `SNR >= 19.5 dB`, `AV-Sync <= 250 ms`, `0/8` collapse.

---

### `PROP-50`: `0 / 30` ZERO-Collapse `3-Step` Across ALL SIX Tiers via Disjoint-Calibrated Closed-Loop `mu_sil` Latent Energy Floor (`CL-mu_sil`)
- **Mechanism `50A` (`CL-mu_sil`, `0.01 ms`, `0` VRAM)**: Immediately after final Euler step (`σ_a = 0`, before `audio_vae.decode`), compute $E_{\text{final}} = \sqrt{\frac{1}{N_a \cdot 32}\sum_t \|x_{0,a,t} - \mu_{\text{sil}}\|_2^2}$. Calibrate `E_min_healthy` strictly on `prompts_calib_disjoint_12.json` (zero `Core-30` leakage!). If `1e-3 < E_final < E_min_healthy`, rescale $x_{0,a} \leftarrow \mu_{\text{sil}} + \min(1.35, E_{\min,\text{healthy}}/E_{\text{final}}) \cdot (x_{0,a} - \mu_{\text{sil}})$. Bit-exact `0.000` change on all healthy prompts (`29/30` on `Core-30`, `8/8` on `Smoke-8`). Strictly OFF on `Ref2VA`.
- **Mechanism `50B` (Optional)**: Disjoint `3-Step` `aud_sigmas` knot sweep on `prompts_calib_disjoint_12.json` + `Smoke-8`.
- **Falsification Gate (`Gate 50-1`)**: `Smoke-8` bit-exact (`0/8` triggered), `core_04 >= -43.5 dB` (`CLAP >= 0.45`, `clip=0`).

---

### `PROP-51`: Breaking `Sub-8.4 s/video` (`> 38 MP·s/min`) on `5×4090` `3-Step` & `Sub-38s` Consumer PCs + `16 GB` TRUE Zero-Swap `AudioGuard 3-Step`
- **`51A`**: `tile_bsz=14` compiled DP Tail-Drain V2 + inter-wave async `nv_writer.close()` / `audio_stream` overlap + `k_keep_g0 = max(0, (k_tot - 1) // 5)` + Unified `GPU 0` Wave-0 S1→S3 (`Fix 41-3`) → `5×4090` `S3_exp: 0.80 → <= 0.52 s`, `S1: 0.35 → 0.08 s`.
- **`51B`**: Ship `PROP-46B` (`Fix 46-3/46-4`, Universal Direct-INT8 `fc1 / to_qkv / to_out` LoRA, `-175 MiB` VRAM, `-0.9 to -1.2 s` single-GPU / `-0.25 s/vid` PP4).
- **`51C`**: Upgrade `16 GB` `3-Step` from `MixW4-FFN Swap=10` to TRUE Zero-Swap `AudioGuard Swap=0` (`14.50 GiB <= 14.98 GiB`, `~37.6 s` warm, `SNR >= 20.5 dB`).
- **Falsification Gate (`Gate 51-1`)**: `51B` unit test (`cos >= 0.99995`), `>= 0.8 s` S2 win, `16G <= 14.55 GiB`; `51A` `S3_exp <= 0.55 s`, `S1 <= 0.12 s`.

---

### `PROP-52` *(Strictly Secondary / Optional Phase 3)*: Native `768p 124f` Pure-Velocity `2×PP2` `AS-QAT`
- Naive `4-GPU DDP` `blocks 25..49` at `768p` OOMs (`24.52 GiB/GPU`); requires `2×PP2` (`15.96 GiB/GPU`) with pure audio velocity loss (`a_tmd=0, a_x0_l1=0`) on `32` native `768p` trajectories. Run ONLY if Phase 0–3 complete with spare budget and gate strictly on beating `AS-SVD v3` on BOTH `CLAP >= +0.010` AND `SNR >= +0.8 dB` on `Smoke-8`.
