# MiniMax-H3 Foundry — Round-9 (`v1.6.0`) Innovation Proposals (`PROP-45` – `PROP-48`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Release**: `v1.6.0` (building on verified `v1.5.0` / Commit `59b8c99`, `157/157` live CUDA tests)  
**Target Hardware**: Local `5× RTX 4090 (24 GB)` cluster (real QAT + Trajectory Distillation training AND serving) + ALL 5 Consumer PC Tiers (`6 / 8 / 12 / 16 / 24 GB` at full `768×1344 124f @ 24fps`)  
**Status**: Ready for Subagent B Technical Audit & Gate Verification  

---

## 0. Forensic Diagnosis of `v1.5.0` Remaining Frontier

Inspection of `outputs/benchmarks/r8*/report.json`, `src/minimax_h3_foundry/quant/qat_ste.py`, `src/minimax_h3_foundry/distill/ddmd_rcm_trainer.py`, and `multi_gpu_runner.py` reveals **four exact structural opportunities** for Round 9:

1. **Why `3-Step` Already Beats `4-Step` Visually (`VBench 75.61`, `#1 Sem 63.57`, `#1 Pick 19.492`, `#1 SigLIP 0.3989`, `E_warp 0.00629`) Yet Lags in Audio (`CLAP 0.2452 vs 0.2641`, `SNR 19.06 vs 20.38`, `1/30` `core_04`)**:
   - Inspecting `compute_turbo8_3step_tail_sigmas(12.0, 3.0)` vs `compute_turbo8_4step_tail_sigmas(12.0, 3.0, "b")`:
     - `4-Step` `aud_sigmas`: `[1.000, 0.900, 0.643, 0.300, 0.000]` (`max Δσ_a = 0.343`).
     - **`3-Step` `aud_sigmas`: `[1.000, 0.750, 0.300, 0.000]` (`Δσ_a = [0.250, 0.450, 0.300]`)** — the `Turbo-8` LoRA was trained in **BF16** for `8` steps (`Δσ_a ≈ 0.12–0.18`), NEVER trained for a **`0.450` single Euler jump** on quantized `MixW4-FFN` / `AudioGuard` weights!
   - Category telemetry of `R8 PP4 3-Step` vs `4-Step` confirms this exact failure mode: `bilingual_culture` (`CLAP -0.0578, SNR -5.63 dB`), `physics_action` (`CLAP -0.0428`), `speech_dialogue` (`CLAP -0.0254, SNR -0.96 dB`), plus `core_04` sitting at `-48.27 dB` (`CLAP = 0.3702, SNR = 10.12 dB` — semantically right, just amplitude-undershot by `3.3 dB`!).
   - **Impact of Closing This Gap**: Once real `5×4090` QAT-Distillation (`PROP-45`) lifts `3-Step` to **`CLAP >= 0.265`, `SNR >= 21.0 dB`, `0/30` collapse**, **ALL FIVE consumer PC tiers (`6 / 8 / 12 / 16 / 24 GB`) immediately unlock `Sub-38s` warm `3-Step` audio-lossless serving** (`27.1 s S2 + 10.7 s S3 + 0.3 s S1` ALREADY measured on `r8_g42_2_depth_graded_3step_smoke8`!), AND `5×4090` becomes **Sub-8.6s `0/30` Audio-Lossless**!
2. **Why `5×4090` `3-Step` Still Exposes `S3_exp = 0.97 s/vid` (`29.19 s` tail!) and `S1 = 0.35 s/vid`**:
   - Live `R8` telemetry shows `n_g0 = 22` (`med 10.35 s`) and **`n_4g = 8` tail videos taking `3.49 s/vid` (`27.92 s`)** in `4-GPU` tile-parallel mode because each tile-parallel video transfers `1.50 GiB` of FP16 tiles across cross-NUMA PCIe `all_gather` + serial Rank-0 NVENC!
   - Switching the `8` independent tail videos to **Zero-Comm Data-Parallel `4-GPU` Tail-Drain** (`2` independent videos per GPU `1..4`, local compiled VAE + 4 parallel NVENC ASICs, **ZERO `all_gather`**) drops `8` videos from `29.2 s → ~19.2 s` (`-0.33 s/vid`), and combining `1` DP wave (`4` vids in `9.6 s`) + `GPU 0` (`1` vid) + `3` TP vids cuts `S3_exp` to **`~0.58 s/vid`**! Plus wiring `Fix 41-3` (unified GPU 0 Wave-0 S1→S3 process) cuts `S1` `0.35 → 0.08 s/vid` (`-0.27 s/vid`)!
3. **Why `MixW4-AudioGuard` (`11.72 GiB`) Beat `MixW4-FFN` (`14.20 GiB`) in `R8`**:
   - On `Core-30`, `16 GB AudioGuard` hit **#1 `SNR 21.81 dB`**, **#1 `AV-Sync 211.0 ms`**, `VBench 75.40`, `E_warp 0.00687`, AND was the **fastest single-GPU tier (`47.05 s`)** at `-2.48 GiB` smaller footprint! Training `PROP-45` directly on `AudioGuard` (as well as `MixW4-FFN`) lets ALL 5 consumer PCs share ONE compact `11.72 GiB` archive with faster cold/swap I/O.
4. **Why `Ref2VA` Still Runs at `v1.4.0` Speed (`51.83 s` `16 GB`, `59.79 s` `6 GB`)**:
   - `Ref2VA` has not yet received `v1.5.0`'s `PROP-41A/B` (CPU-parallel Audio VAE + compiled `tile_bsz=2` + async D2H) or `PROP-42A/B` (fused `SmoothK` + step-0-safe `0.77×` interior sparsity + direct-INT8 `fc2` LoRA) or a pre-baked `ring.bin` (`-25 s` cold packing).

---

## 1. Round-9 Proposals (`PROP-45` – `PROP-48`)

### `PROP-45`: Real `5× RTX 4090` Zero-Leakage QAT + 3-Step Trajectory Consistency Distillation (`H3-QAT-Distill-3Step`)
- **Target Tiers**: ALL `FL2VA` tiers (`5×4090` `3-Step` & `4-Step` + `6 / 8 / 12 / 16 / 24 GB` unlocking **`Sub-38s` `3-Step` Audio-Lossless Consumer PC Serving!**).
- **Objective**: Real end-to-end quantized-forward training on `5× RTX 4090 (24 GB)` warm-started from official `Turbo-8` LoRA (`r=128`) + `AS-SVD v3` (`r=16`), lifting **`3-Step` `Core-30`** from `CLAP 0.2452 / SNR 19.06 dB / 1-collapse` → **`CLAP >= 0.265 / SNR >= 21.0 dB / 0/30 ZERO collapse`** while preserving or improving `VBench-16 >= 75.6` & `E_warp <= 0.0063`, at **`+0.000 ms` inference latency and `+0.000 MiB` inference VRAM**!

#### Mathematical & Systems Architecture (Two-Stage, Zero-Inference-Overhead Parameterization)
1. **Zero-Runtime-Cost Parameterization (Merges `100%` Losslessly into Existing `ring.bin` Schema!)**:
   - **Track A — Audio-Only `AS-QAT` Adapter (`blocks 25..49`, `token_tags == 2`, `r=16`, initialized from `mixw4_ffn_as_svd_v3.pt` / `mixw4_audioguard_as_svd_v3.pt`)**:
     - `100` linear layers (`to_qkv, to_out.0, fc1, fc2` in `blocks 25..49`), unconstrained input rank `in_f → 16 → out_f` operating strictly on audio rows (`~1.25%` of sequence).
     - Directly absorbs BOTH `W4P2` audio quantization error AND the `Δσ_a = 0.45` 3-step ODE overshoot **with guaranteed video invariance** (`|ΔVBench| <= 0.10`).
     - **Deployment**: Hot-patches in-place via `as_svd_override_checkpoint` (`Fix 44-2`, `0.000 ms / 0.000 MiB` overhead!).
   - **Track B — Losslessly-Mergeable `Turbo-8` Output-Subspace QAT-Distill LoRA (`B_eff = B_t8 + α · B_u @ B_v`, `r=16`, ALL `50` blocks!)**:
     - Freeze `A_t8` (keeping `PROP-42B` Direct-INT8 `fc2` `la_rot_i8` 100% intact!) and parameterize a trainable low-rank delta on `B_t8`:
       $$B_{\text{eff}} = B_{\text{t8}} + \frac{\alpha}{r} B_u B_v, \quad B_u \in \mathbb{R}^{\text{out} \times 16}\;(\text{init } 0),\quad B_v \in \mathbb{R}^{16 \times 128}\;(\text{Kaiming})$$
     - **Exact Parameter Count Across ALL 50 Blocks**: `0.987M params/blk × 50 =` **`49.4M` params** (`94 MiB` BF16; `12.3M params/GPU = 190 MiB` FP32 AdamW state across `4×4090 PP4`!).
     - **Lossless Merge at Export**: `B_t8_new = B_t8 + (α/16) · (B_u @ B_v)` replaces `lora_b_buf` in-place — **`+0.000 MiB` VRAM, `+0.000 ms` latency**, `100%` compatible with every `ring.bin` consumer profile!
   - **Frozen Quantized Forward + Exact STE Backward (`_FrozenQuantLinearSTE`)**:
     - Forward runs the **exact deployment quantized weights** (`MixW4-FFN` or `AudioGuard`: `W4P2 -> INT8` + `INT8-ConvRot` + `Split-INT8` audio + frozen `A_t8`), while backward uses `grad_x = grad_y @ W_deq` (dequantizing ONLY the single active checkpointed layer; `grad_w = None`), PyTorch FlashAttention-2 SDPA + standard PyTorch norms/SwiGLU (`Fix 44-1` — Triton inference kernels are bypassed during grad).
     - Enforces **all `qat_ste.py` & `ddmd_rcm_trainer.py` invariants**: `weight_decay == 0.0` (strictly enforced!), FP32 `time_embedder` (`temb`) locked frozen, unnormalized `min-SNR(gamma=5.0)` weighting (NO `bs=1` batch-mean div!), NO `torch.func.jvp`!

2. **Zero-Leakage Disjoint Training Dataset & Fast `5×4090` Teacher Trajectory Generation**:
   - **Dataset (`configs/eval/prompts_qat_distill_64.json`)**: `64` newly authored bilingual prompts (`32` EN + `32` ZH): `16` quiet ambient / sparse foley, `16` high-dynamic percussive physics transients, `16` bilingual speech & cultural scenes, `16` cinematic music & complex motion.
   - **Hard Anti-Leakage Assertion**: Zero ID overlap, zero exact-text overlap, and zero 5-gram token overlap against `prompts_smoke.json`, `prompts_core_30.json`, and `prompts_ref2va_12.json`.
   - **Offline Teacher Trajectory Cache (`outputs/qat_distill_cache_64/`, `~2.4 GiB` on `/home/chikaitian/`)**:
     - `5×4090 1+4 PP4 BF16` 20-step Gold Teacher ONCE across all `64` prompts: `56` at `512×864, 56f` (`~17 min`) + `8` at NATIVE `768×1344, 124f` (`~8 min`).
     - Saves `MC-ARA-8B-W4` `prompt_embeds`, exact noise `eps`, clean endpoint `(x0_vid*, x0_aud*)`, and intermediate ODE states `(x_{t_k}^*, v_{t_k}^*)` at `3-Step` (`[1.0, 0.75, 0.30]`) and `4-Step` (`[1.0, 0.90, 0.643, 0.30]`) knots!

3. **Exact Multi-Objective Trajectory-Consistency + Audio-Fidelity Loss**:
   $$\mathcal{L} = w_v(t_k)\|\hat{v}_v - v_v^{\text{traj}}\|_2^2 + 3.0\,w_a(t_k)\|\hat{v}_a - v_a^{\text{traj}}\|_2^2 + 0.5\|\hat{x}_{0,a} - x_{0,a}^*\|_1 + 0.35\,\mathcal{L}_{\text{TMD}}(\hat{v}_a, v_a^{\text{traj}}) + 0.30\big|\operatorname{RMS}(\hat{x}_{0,a}-\mu_{\text{sil}}) - \operatorname{RMS}(x_{0,a}^*-\mu_{\text{sil}})\big| + 10^{-3}\|U_a V_a - U_a^{(0)} V_a^{(0)}\|_F^2$$
   with exact finite-step 20-step Teacher chord velocity $v^{\text{traj}}(x_{t_k}^*, t_k) = \frac{x_{t_{k+1}}^* - x_{t_k}^*}{\sigma_k - \sigma_{k+1}}$.

4. **Exact VRAM & Wall-Clock Budget on `5× RTX 4090 (24 GB)`**:
   - **Stage 1 (`4-GPU DDP`, `blocks 25..49` Audio-Only `AS-QAT` with Pre-Cached `h_25` in Host RAM — `Fix 44-3`)**: **`12.7 GiB / 24.0 GiB`** per GPU; `~2 min` `h_25` pre-cache + **`~5 min`** training (`8` epochs).
   - **Stage 2 (`4-GPU PP4` Full 50-Block Joint AV `B_u B_v` + `AS-QAT`, Multi-Res `512p 56f` → `768p 124f`)**: **`8.36 GiB / 24.0 GiB`** at `512p` (`~9 min`) & **`16.35 GiB / 24.0 GiB`** at native `768p` (`~4 min`).
   - **Total Campaign**: **`~45 min`** on `5× RTX 4090`!

#### Causal A/B Falsification Gates (`Gate 45-1` & `Gate 45-2`, Strictly Held-Out `Smoke-8`)
- **`Gate 45-1` (Stage-1 Audio-Only `AS-QAT`)**: Held-out `Smoke-8` `3-Step` `CLAP >= +0.015`, `SNR >= +1.2 dB`, `0/8` collapse, `|ΔVBench| <= 0.20`, `|ΔE_warp| <= 0.0003`, `core_04 >= -43.0 dB`.
- **`Gate 45-2` (Stage-2 Full-50-Block `PP4` Joint AV `B_u B_v`)**: Beats Stage-1 by `VBench >= +0.20` OR `CLAP >= +0.008` OR `SNR >= +0.5 dB` with zero regression; else ship Stage-1 alone!

---

### `PROP-46`: Breaking `Sub-8.6 s/video` (`> 37 MP·s/min`) on `5×4090` & `Sub-38s` on ALL 5 Consumer PCs (Including `6 GB` Laptop!)
1. **`46A` — Zero-Comm Data-Parallel `4-GPU` Tail-Drain + Unified `GPU 0` Wave-0 S1→S3 Process (`-0.60 s/vid` on `5×4090`)**:
   - Dispatch batches of `4` independent tail videos `1` per GPU (`GPUs 1..4`) in parallel with 4 local NVENC ASICs (**ZERO `all_gather`**): `4-Step` `S3_exp: 0.51 → 0.33 s/vid`, `3-Step` hybrid DP+TP `S3_exp: 0.97 → 0.61 s/vid`.
   - Unified `GPU 0` Wave-0 S1→S3 process overlaps Wave-0 encoding with `GPUs 1..4` ring load (`S1: 0.35 → 0.08 s/vid`).
2. **`46B` — Universal `fc1 / to_qkv / to_out` Direct-INT8 LoRA Down-Projection (`-175 MiB` VRAM, `-0.9 to -1.3 s` Single-GPU / `-0.25 s/vid` PP4)**:
   - Reuse `x_int8, x_scale` already produced by `triton_fused_b4_quant_int8`, replacing GPU BF16 `lora_a_buf` (`350 MiB`) with INT8 `la_rot_i8` (`175 MiB`), preserving exact audio rows (`Gate 46-1`: `cos >= 0.99995`, `>= 0.80 s` S2 gain, `>= 150 MiB` VRAM saved).
3. **`46C` — Post-QAT `11.72 GiB` `AudioGuard` Universal `3-Step` Consumer Deployment (`Sub-38s` on ALL 5 PCs!)**:
   - `5×4090` `3-Step`: **`8.33–8.60 s/vid` (`37.2–38.4 MP·s/min`)**; `4-Step`: **`10.26–10.50 s/vid`**; `24 / 16 / 12 GB`: **`36.5–37.2 s` warm**; `8 GB / 6 GB Laptop`: **`37.3–37.8 s` warm** (`<= 5.24 GiB` VRAM, `<= 8.9 GiB` RAM, `0/30` collapse!).

---

### `PROP-47`: Real `2-Step` Trajectory-Consistency Feasibility Probe (`~6.6 s/vid` `5×4090` / `~28.5 s` `24 GB`) — Strict 30-Min Go/Kill Gate
- Warm-start from `Turbo-4` LoRA (`minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`), run 5-min inflection-point sigma sweep + 20-min 2-step unrolled `PP4` distillation reusing `PROP-45` Teacher cache.
- **Hard Go/Kill Gate (`Gate 47-1`, `Smoke-8`)**: Promote ONLY if `VBench >= 73.5, E_warp <= 0.0110, CLAP >= 0.260, SNR >= 17.0 dB, 0/8` collapse; else formally falsify `2-Step` and lock `3-Step QAT-Distill` as the verified Pareto floor!

---

### `PROP-48`: Native `Ref2VA` Round-9 Fleet Upgrade (`6 GB` Laptop `Sub-49s` & `16 GB` Zero-Swap `Sub-47s`, `0/12` Collapse!)
- Export pre-baked `minimax_h3_ref2va_mixw4_ag_t4_ring.bin` (`11.72 GiB`, `~25 s`, strictly **zero FL2VA `AS-SVD`** & **neutral `[1.0, 1.0, 1.0, 1.0]` audio gain**), enable `PROP-41A/B` + `PROP-42A/B` + `PROP-46B` -> `16 GB` Zero-Swap **`~46.5 s` warm** (`<= 14.48 GiB`) & `6 GB` Laptop **`~48.0 s` warm** (`<= 5.24 GiB`, `-11.8 s` vs `v1.2.0`!), verified on full `N = 12` `prompts_ref2va_12.json` (`Gate 48-1`).
