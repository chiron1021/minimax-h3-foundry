# MiniMax-H3 Foundry: High-Leverage Technical Proposals (`PROP-01` – `PROP-07`)

> **Author**: Subagent A (Extra-High-Reasoning Innovation Synthesizer)  
> **Project**: `minimax-h3-foundry`  
> **Scope**: Cross-synthesis of MiniMax-H3 verified architecture (`diffusers 0.43.0` source audit + `spec_audit_report.md`), 2025–2026 video/audio diffusion literature ([`online_survey_2026.md`](./online_survey_2026.md)), and internal lab algorithmic/systems assets (`videomodel v2.14.0` & `HexaReel v1.8.1-universal`, synthesized in [05. Transfer Analysis](../05_videomodel_hexareel_transfer_analysis.md)).  
> **Compute Targets**: **Plan 1** = Local Workstation (`5× RTX 4090 24GB`, Ada Lovelace, PCIe 4.0, no NVLink, no native NVFP4 Tensor Cores, `1 TiB` Host RAM, `16 GB` PC simulation via guarded memory fraction) vs. **Plan 2** = Unconstrained Cluster (`8×–64× H100 80GB SXM` NVLink / Blackwell B200 NVFP4; see [06. Dual-Compute Plan](../06_dual_compute_plan_4090_vs_h100.md)).
>
> **Feasibility Audit Notice**: All proposals below were subsequently audited on-host by Subagent B in [`subagent_b_feasibility.md`](./subagent_b_feasibility.md), which issued verdicts (`GO` / `CONDITIONAL` / split `NO-GO`) and corrected **6 critical quantitative items**: (1) `MA-W4A8` `Q4_1 g32` + `10%` INT8 weights actually total `14.08 GB` (`13.11 GiB`), requiring `g=128` / `Q4_K` (`~4.5 bpw`) + `<= 5%` INT8 (`11.94 GB`) to fit `16 GB` without BlockSwap; (2) `Dual-Spectrum` cannot cache `K_vid, V_vid` across 50 layers (`46.68 GB` BF16 OOM) and must recompute layer-by-layer (`0.93 GB` transient); (3) cross-NUMA `SYS` (`QPI/UPI`) limits `1+4` BF16 Ulysses CP scaling at `768p 5s` to `~1.8×–2.4×` (`~2.4×–2.9×` with FP8 All-to-All) rather than `3.1×–3.5×`; (4) `AdaLN-MSVD` requires Tier B+ unpruned weights containing `time_embedder` (absent in `Comfy-Org` `adaln_t_table` checkpoints); (5) continuous `rCM` must use 2-point finite differences rather than `torch.func.jvp` under FSDP/FlashAttn; and (6) `Visual-DWD` on 256 synthetic `480p` clips is `NO-GO` for `768p` production quality (kept as `480p` PoC only).

---

## 0. Verified MiniMax-H3 Architectural Ground-Truth Ledger (Code-Audited Constraints)

Before detailing the 7 proposals, all designs below are anchored to **code-verified** facts from `diffusers 0.43.0` (`transformer_minimax_h3.py`, `modular_pipeline.py`, `denoise.py`, `autoencoder_kl_minimax_h3.py`, `autoencoder_kl_minimax_h3_audio.py`) and `spec_audit_report.md`, correcting earlier approximate estimates in [01. MiniMax-H3 Architecture & Compute](../01_minimax_h3_architecture_and_compute.md):

1. **Guidance-Distilled Single-Pass Denoising (`20 NFEs`, NOT `40 NFEs`)**: `MiniMaxH3LoopDenoiser` runs **1 forward pass per step** (no negative prompt, no CFG guider). Exact 1-NFE FLOPs = $2 \times 20.1\text{B} \cdot N + 50 \times 4 \times 7168 \cdot N^2 = 40.2\times 10^9 N + 1.4336\times 10^6 N^2$.
2. **Exact Packed Sequence Geometry & Severe Modality Imbalance**:
   - Frame alignment `align_num_frames(f, 17, 5)` snaps `5s @ 24fps` (`120f`) to **`124` frames** (`5.167 s`), producing `37` video latent frames (`5×7 + 2`) and **`207 × 2 = 414` stereo audio tokens** (`audio_latent_num_frames(124, 24, 40) = 207` per channel, packed as two channel-major mono blocks). Hardcoding `seconds * 40` causes a **`167 ms` AV drift**.
   - At `768p 5s` (`1280×704`, `22×40 = 880` tokens/latent-frame): $N_{\text{vid}} = 32,560$ (**`98.4%`**), $N_{\text{aud}} = 414$ (**`1.25%`**), $N_{\text{txt}} \approx 126\text{–}256$ (**`0.4–0.8%`**), $N \approx 33,100$. Attention is **`54.1%` of 1-NFE FLOPs** (`1.571 / 2.902 PFLOPs`; **`58.04 PFLOPs`** for 20 NFEs) and rises to **`77.3%` at `15s`** ($N \approx 95,566$, `338.7 PFLOPs` / 20 NFEs).
   - At `480p 5s` (`864×480`, `15×27 = 405` tokens/frame): $N \approx 15,600$, `0.976 PFLOPs/NFE` (`19.52 PFLOPs` / 20 NFEs).
3. **Dual-Flow Schedule Mismatch Inside Shared Weights**: Every block processes `token_tags ∈ {0=video, 1=text, 2=audio}` through the **exact same Linear weights**, differentiated **only** by `adaln_proj.linear` (`2688 → 96768`, `13.01B` across 50 layers = `39.3%` of `33.1B`), while **Video uses `shift = 12.0`** and **Audio uses `shift = 3.0`** inside the same forward pass! Combined with H3's baseline **27.4% Audio Disambiguation Reasoning (ADR)** vs. **56.0% VDR** (`arXiv:2609.18323`), any modality-blind quantization, sparsity, or caching disproportionately destroys the `1.25%` audio stream.
4. **Hidden Dimension Divisibility & Parallelism Geometry**:
   - Main DiT GEMMs: `hidden_size = 5376` (`42×128`), `inner_dim = 56 × 128 = 7168` (`56×128`), `ffn_dim = 14336` (`112×128`), `text_dim = 5120` (`40×128`), `time_embed_dim = 2688` (`21×128`) — **100% divisible by both `32` and `128`** (unlike SANA-2B's `0/40 mod-128` pitfall). Patch/audio heads (`96`, `32`) are divisible by `32`.
   - `num_attention_heads = 56 = 2^3 × 7`: divides cleanly by Ulysses Context Parallel degrees `{2, 4, 7, 8}`, **not `5`**.
5. **Hidden Component Costs & Compatibility Traps**:
   - **Visual VAE Decoder** (`AutoencoderKLMiniMaxH3`) is a **36-layer non-causal ViT3D** (`4.85 GiB` FP16 / `9.70 GiB` FP32, spatial tiling `256×256` enabled by default), NOT a `1–2 GB` lightweight CNN.
   - **Audio VAE** (`0.564 GiB` FP32) uses BigVGAN `SnakeBeta` (`(exp(beta)+1e-9)^-1 * sin(exp(alpha)*x)^2`), which overflows FP16 (`65,504`) and loses phase precision under quantization — **must remain FP32**.
   - **Text Encoder (`Qwen3-VL-32B`)** requires `num_hidden_layers >= 51` (not `50`!) to satisfy `encoders.py:63-70` (`hidden_states[50]` pre-norm).
   - **`Comfy-Org` Checkpoints** replace `time_embedder` with discrete `adaln_t_table` + `.comfy_quant` metadata, which `diffusers 0.43.0` explicitly rejects (`single_file_utils.py:4327`).

---

## Executive Portfolio & Orthogonal Synergy Map

| ID | Title | Target Pillar | Primary Bottleneck Attacked | Plan 1 (5× 4090 / 16GB PC) Leverage | Key Non-Orthogonal Guardrail |
|---|---|---|---|---|---|
| **PROP-01** | **MA-ConvRot-FWHT32 & AdaLN-MSVD** | `Quant` | `66.2 GB` DiT VRAM + Audio PTQ SNR collapse + `FL2VA`/`Ref2VA` duplication | `20.3 GB` (24GB INT8) / `11.4 GB` (16GB W4A8; see [Subagent B `g=128` fix](./subagent_b_feasibility.md#critical-quantitative-corrections-to-subagent-as-draft-must-fix-before-m2-commit)), continuous $t$, `<0.31 GB` `FL2VA↔Ref2VA` hot-swap | Pair `W4A8` with `PROP-02` QAT before stacking aggressive layer/step cuts |
| **PROP-02** | **DF-QALoRA (Gated Block-AP + E2E-QP + FraQAT)** | `QAT` | `W4A8` hand/physics (`VBench-2.0`) & AV-sync degradation; 24GB OOM in full QAT | `<20.5 GiB/GPU` QAT on 5× 4090; `+0 MB` merged group-32 QA-LoRA | Requires frozen `qweight` in Stage 2 (`wd=0.0`) & decoupled AdamW LRs |
| **PROP-03** | **H3-OmniTurbo (Tri-Role Nested D-DMD/rCM + Visual DWD)** | `Distill` | `20 NFEs` (`58 PFLOPs`) + `4.85 GiB` 36L ViT3D Visual VAE bottleneck | `<20.8 GiB/GPU` single-base LoRA-toggled training; `4/8-NFE` Pareto + FP32 AudioVAE | **Do NOT stack `Dual-Spectrum` caching onto `<= 4 NFE` checkpoints** |
| **PROP-04** | **AP-VEDA-Sage & Dual-Spectrum Caching** | `Sparse-Attn` | `54%–77%` $O(N^2)$ attention FLOPs + Audio ADR/shift=3 cache/sparsity damage | Native Ada `SageAttn2++` (`INT4 QK/FP8 PV`) on video only; 100% dense FP8/BF16 audio/text | Cache only at `12–20 NFE`; `AP-VEDA-Sage` composes cleanly at ALL NFE counts |
| **PROP-05** | **MC-ARA 32B→4B/8B Conditioner & Unified Comfy/Diffusers Bridge** | `Deploy / Quant` | `50 GB` 51L Qwen3-VL encoder + `Comfy-Org`/`diffusers` fracture + `167 ms` AV drift | `5.2 GB` (8B) / `3.8 GB` (4B) encoder; `cu124/128/130` fallback; exact frame alignment | Audit `ADR` & `OpenS2V NexusScore` before replacing 32B in high-rigor eval |
| **PROP-06** | **PCIe `1+4` Stage-Split + Modality-Balanced Ulysses CP & Elastic 16GB BlockSwap** | `Deploy` | PCIe 4.0 TP All-Reduce wall + live shared-host VRAM contention + 16GB Stage-2/3 OOM | Unlocks lossless `Pruned BF16` teacher on 5× 4090; multi-GPU speedup (see [Subagent B NUMA `SYS` revision](./subagent_b_feasibility.md#critical-quantitative-corrections-to-subagent-as-draft-must-fix-before-m2-commit)); `<15.2 GB` 16GB PC | Avoid 50-layer TP on PCIe 4.0; never hardcode `mem_fraction(0.65)` without free-VRAM check |
| **PROP-07** | **Edge-H3 NPU Blueprint (Architecture Analysis Only)** | `Edge-Compat` | `<= 8–12 GB` edge RAM, HMX FP16 `65,504` overflow, `QNN-Static` limits, ViT3D/Conv3d VAE | Design guardrails for future `<= 3B` distilled student (not executed on local NPU) | Requires student distillation on Plan 2 H100 cluster before NPU deployment |

---

## PROP-01: Modality-Decoupled Rotational Quantization (`MA-ConvRot-FWHT32`) & Continuous Input-Manifold AdaLN Factorization (`AdaLN-MSVD`)

- **ID**: `PROP-01`
- **Title**: Modality-Decoupled Rotational Quantization (`MA-ConvRot-FWHT32`) & Continuous Input-Manifold AdaLN Factorization (`AdaLN-MSVD`)
- **Target Pillar**: `Quant`

### Core Hypothesis & Novel Mechanism
MiniMax-H3 exhibits two structural vulnerabilities that standard PTQ (`INT8-ConvRot`, `W4A8`, `Comfy-Org` pre-pruned weights) mishandles:
1. **98:1 Modality Dominance in Shared-Weight Quantization**: Because `video` (`tag=0`, `98.4%` of rows, `shift=12.0`), `audio` (`tag=2`, `1.25%` of rows, `shift=3.0`), and `text` (`tag=1`, `0.6%` of rows, `t=0`) share every attention/FFN weight matrix (`5376`, `7168`, `14336` — all divisible by `32` and `128`), standard AWQ/SmoothQuant channel saliences and per-tensor/dynamic activation scales are `~98%` governed by high-noise video activations. Consequently, the `414` stereo audio tokens suffer severe quantization noise, directly worsening MiniMax-H3's weakest benchmark dimension (**27.4% ADR** in `arXiv:2609.18323`).
2. **Discrete LUT Schedule Lock-In (`adaln_t_table`)**: `Comfy-Org`'s AdaLN pruning deletes `time_embedder` and stores a fixed-timestep lookup table `adaln_t_table`, breaking `diffusers 0.43.0` (`single_file_utils.py:4327`), preventing continuous arbitrary-timestep sampling (`rCM`, `4/8-NFE` shifted grids), and forcing separate full checkpoints for `FL2VA` and `Ref2VA`.

**Novel Fusion (`videomodel` + `ConvRot` + `ViDiT-Q` + `DiRotQ`)**:
1. **Exact Input-Manifold SVD for AdaLN (`AdaLN-MSVD`)**: Across all 50 blocks, `adaln_proj.linear` ($W_\ell \in \mathbb{R}^{96768 \times 2688}$) multiplies the **same** smooth 1D trajectory $\phi(t) = \text{SiLU}(\text{time\_embedder}(\text{time\_proj}(t))) \in \mathbb{R}^{2688}$ for $t \in [0, 1]$. Sampling $\Phi = [\phi(t_1), \dots, \phi(t_{1024})] \in \mathbb{R}^{2688 \times 1024}$ across densely spaced $t \in [0,1]$ (covering both `shift=12.0` and `shift=3.0` curves plus $t=0$) and computing its truncated SVD $\Phi \approx U_r \Sigma_r V_r^T$ ($r \in \{32, 64\}$) lets us fold $U_r$ offline into every block: $\tilde{W}_\ell = W_\ell U_r \in \mathbb{R}^{96768 \times r}$. At inference for **any continuous $t \in [0, 1]$**, we run FP32 `time_embedder` (honoring `diffusers`' FP32 contract!), project $z(t) = U_r^T \phi(t) \in \mathbb{R}^r$ once per step (`172K` FLOPs), and compute $\tilde{W}_\ell z(t) + b_\ell$. Total AdaLN storage drops from **`26.02 GB` (BF16) to `0.31 GB` ($r=32$ BF16) / `0.62 GB` ($r=64$ BF16)** (`42×–84×` compression) with provable error bound $\|W_\ell\|_2 \sigma_{r+1}(\Phi) \approx 0$ — and **hot-swapping `FL2VA ↔ Ref2VA` requires swapping only a `0.31 GB` $\Delta \tilde{W}$ adapter** on a single shared 20.1B quantized trunk!
2. **Modality-Stratified Activation Scaling + `FWHT-32` / `ConvRot` Weight Rotation**: Port `videomodel`'s proven **`Q4_1` (asymmetric g32) + `FWHT-32` (`+0 MB`, statistically beating `SVD-r32` at $p_w=0.0204$) + 1-second AWQ/SmoothQuant calibration** (`week04_quant_lib.py`) and fuse with **`ConvRot` (`arXiv:2512.03673`)** and **`ViDiT-Q` dynamic token-group scaling (`arXiv:2406.02540`)**:
   - **Calibration Reweighting**: Collect modality-stratified activation statistics over 16–32 teacher prompts and weight AWQ/SmoothQuant channel saliences **`0.45 Video + 0.35 Audio + 0.20 Text`** (instead of `98.4% / 1.25% / 0.6%`), preventing video outliers from masking audio-critical channels.
   - **Zero-Weight-Overhead Per-Modality Activation Scales**: Keep one rotated weight tensor $W_q H_{32}$ (for `W4A8` Marlin/Triton or `W8A8` `INT8-ConvRot`), but compute **3 separate dynamic activation scales** $(s_{\text{vid}}, s_{\text{txt}}, s_{\text{aud}})$ grouped by `token_tags` inside the fused online `FWHT-32` activation quantizer epilogue (reordering rows contiguously by modality as in `PROP-04` so each slice is a single contiguous GEMM tile!).
   - **Mixed-Precision Protection**: Borrow `videomodel`'s `TempINT8` sensitivity principle — keep top-10% audio-gradient-sensitive attention projections (`to_v`, `to_out` in early/late blocks `0–4, 45–49`) at `INT8/FP8` inside `W4A8` (`16 GB` tier), and lock `proj_in/out`, `audio_proj_in/out`, `time_embedder`, `norm_q/k`, and `AudioVAE` in FP32.

### Expected Quantitative Delta
*(Note: Subagent B's audit in [`subagent_b_feasibility.md`](./subagent_b_feasibility.md) established that `Q4_1 g=32` + `10%` INT8 actually weighs `14.08 GB` (`13.11 GiB`), so hitting `~11.4–11.9 GB` without BlockSwap requires `g=128` / `Q4_K` `4.5 bpw` + `<= 5%` INT8, and `AdaLN-MSVD` requires Tier B+ unpruned weights containing `time_embedder`.)*
- **VRAM**:
  - DiT weights: `66.2 GB (raw BF16)` → `40.5 GB (AdaLN-MSVD BF16)` → **`20.3 GB` (`24 GB` tier `MA-INT8-ConvRot`)** → **`11.4 GB` (`16 GB` tier `MA-W4A8-FWHT32` + 10% sensitive INT8; revised to `11.94 GB` via `g=128` + 5% INT8)**.
  - Dual `FL2VA + Ref2VA` resident overhead: `132.4 GB` → **`20.6 GB` (`MA-INT8` shared trunk + `0.31 GB` AdaLN-MSVD delta)** (`6.4×` reduction).
- **Latency (`768p 5s`, `1× RTX 4090`, 20 NFEs, before sparse/distill)**:
  - `MA-INT8-ConvRot` leverages Ada INT8/FP8 Tensor Cores (`330–660 TOPS`): **`~1.55×–1.75×` speedup** over offloaded/sharded BF16 GEMMs (`+0.7%` overhead for online `FWHT-32` + 3-slice modality scaling).
  - `MA-W4A8-FWHT32` via Marlin/Triton fused dequant on `16 GB` PC eliminates PCIe block-swapping (`MFU 15% → 38%`): **`2.4×–3.2×` speedup** over offloaded INT8 on `16 GB` VRAM.
- **Quality (AV-Sync / ADR / VBench)**:
  - `AdaLN-MSVD` ($r=64$): relative output L2 error `< 1e-4` vs. unpruned BF16 (`0.00%` VBench/ADR loss across *any* timestep schedule).
  - `MA-INT8-ConvRot`: `< 0.5%` VBench-16/2.0 delta, `< 0.8 pp` ADR drop, `< 5 ms` AV-sync delta vs. BF16.
  - `MA-W4A8-FWHT32` (PTQ alone): reduces audio FAD degradation by `45%–60%` and ADR drop from `~5–8 pp` (naive uniform W4A8) down to **`~1.5–2.5 pp`** (further closed to `<0.5 pp` by `PROP-02` QAT).

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Run full SVD of `time_embedder` manifold (`< 5 s` on 1 GPU) and `AdaLN-MSVD` projection of official `FL2VA` & `Ref2VA` checkpoints (`~3 min` streaming block-by-block from `1 TiB` Host RAM); run `1–10 s` modality-stratified AWQ+SmoothQuant+`FWHT-32` calibration over 32 teacher-cached trajectories; implement Triton fused `FWHT-32` + 3-modality-scale `W8A8`/`W4A8` linear kernels targeting Ada `sm_89`.
- **Plan 2 (Unconstrained H100/B200 Cluster)**: Extend modality-stratified rotation to **PCA-subspace `DiRotQ` (`arXiv:2605.16732`)** and **Blackwell native `NVFP4`** (`6Bit-Diffusion` dynamic NVFP4/INT8 routing, `arXiv:2603.18742`) across a 512-prompt multi-domain calibration corpus; automatically search per-block `(W4/W6/W8)` bitwidths via `Q-DiT` evolutionary search (`arXiv:2406.17343`) directly optimizing a joint `VBench-2.0 + VABench + ADR` objective.

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/quant/adaln_msvd.py`: Exact `AdaLN-MSVD` projector, `FL2VA↔Ref2VA` delta serializer, and singular-value decay profiler (`r ∈ {16, 32, 48, 64}`).
  - `src/minimax_h3_foundry/quant/modality_rot_ptq.py`: Modality-stratified AWQ/SmoothQuant calibrator (`0.45/0.35/0.20` vs. uniform), Triton `FWHT-32` + 3-scale `MA-INT8`/`MA-W4A8` kernels.
  - Controlled paired ablation (`N=30` core + `N=60` ADR/AV-sync prompts, matched seeds, Bootstrap 95% CI + Wilcoxon): `Naive W4A8` vs. `FWHT-32 W4A8` vs. `MA-W4A8-FWHT32` vs. `MA-INT8-ConvRot` vs. `Pruned BF16`.
- **Minimal Falsification Test (`< 15 min` on 1× RTX 4090)**:
  1. **AdaLN-MSVD gate**: Compute `max_t ||adaln_msvd(t) - adaln_orig(t)||_2 / ||adaln_orig(t)||_2` across 200 random off-grid continuous $t \in [0,1]$ on Blocks `0, 24, 49`. **Falsified if** relative L2 error `> 1e-3` at $r=64$ (or if `FL2VA` vs. `Ref2VA` non-AdaLN trunk weight L2 diff exceeds `1%`).
  2. **Modality-Scale gate**: Run 1 single `480p 5s` step through Block `0..49` measuring `audio_output` cosine similarity & relative-L2 error against BF16 teacher for `Naive W4A8` vs. `MA-W4A8-FWHT32`. **Falsified if** modality-stratified scaling fails to cut `audio_output` relative-L2 error by `>= 25%` without degrading `video_output` L2 error by `> 5%`.

---

## PROP-02: Dual-Flow Modality-Coupled LoRA-QAT (`DF-QALoRA`: Gated Block-AP + E2E-QP + FraQAT Fractional Bits)

- **ID**: `PROP-02`
- **Title**: Dual-Flow Modality-Coupled LoRA-QAT (`DF-QALoRA`: Gated Block-AP + E2E-QP + FraQAT Fractional Bits)
- **Target Pillar**: `QAT`

### Core Hypothesis & Novel Mechanism
At `W4A8` (`11.4 GB` DiT, essential for `16 GB` PCs like RTX 5070 Ti / 4080), pure PTQ exhibits unavoidable degradation in human hands/physics (`VBench-2.0`) and 32 kHz stereo vocal naturalness (`VABench` / `ADR`). However, applying standard QAT to 20.1B MiniMax-H3 on `5× RTX 4090` fails on **four** independent fronts:
1. **VRAM Wall (Spec Audit Gap 2.2)**: Full-parameter QAT with FP32 AdamW states requires `~64 GB/GPU` across 5 GPUs → immediate OOM.
2. **Flow-Matching Target Variance (`videomodel` Failure Mode A)**: Pure FM target variance (`~0.16`) swamps the `W4A8` quantization residual (`~0.001`), driving trajectory drift (`LPIPS = 0.403`).
3. **STE Bin-Flipping & AdamW LSQ Cancellation (`videomodel` Failure Modes B & C)**: `weight_decay > 0` causes INT4 bin oscillation, while AdamW's `m_t / sqrt(v_t)` algebraically cancels uniform `_LSQGradScaleFn` gradient scaling.
4. **Dual-Schedule Imbalance (`shift_v = 12.0` vs. `shift_a = 3.0`)**: A single scalar SNR weight or video-dominated MSE loss leaves audio velocities under-trained (`1.25%` of tokens).

**Novel Fusion (`videomodel Co-Design QAT` + `EfficientQAT` + `QA-LoRA / EfficientDM` + `FraQAT`)**:
1. **Stage 1 — Dual-Modality Gated Block-AP with Fractional-Bit Annealing (`FraQAT`, `arXiv:2510.14823`)**:
   - Port `videomodel`'s `run_stage1_block_ap` (`EfficientQAT`, `arXiv:2407.11062`) to run sequentially on **one MiniMax-H3 block at a time** (peak memory `< 9 GB` on a single 4090! Can run 5 disjoint block ranges in parallel across 5 GPUs via cached teacher block inputs!).
   - Optimize per-group (`g=32`) `(scale d, min m)` + **group-aligned `QA-LoRA` (`arXiv:2309.14717`)** (`B` operates on `Cin/32` group sums so `A @ B` **merges losslessly into the `Q4_1` zero-point `m` with `+0.0 MB` inference overhead!**) while smoothly annealing bitwidth `8.0 → 6.0 → 4.5 → 4.0` (`FraQAT`) to suppress bin-flip shock.
   - **Strict Dual-Modality Gate**: Accept block $\ell$'s update **if and only if** `mse_vid_after < mse_vid_before` **AND** `mse_aud_after <= 1.02 * mse_aud_before` (rolling back any block that trades audio fidelity for video MSE).
2. **Stage 2 — Memory-Safe E2E-QP on 5× RTX 4090 (`< 20.5 GiB/GPU`)**:
   - **Freeze integer `qweight` nibbles completely** (sharded via FSDP `FULL_SHARD`: only `~2.3 GB/GPU` for `W4A8` weights!), and train **only** continuous `(d, m)` grids, group-aligned `QA-LoRA`, `AdaLN-MSVD` factors, and FP32 `audio_proj_in/out` (`< 2.5%` trainable params total!) using **strictly `weight_decay = 0.0`** and **decoupled per-role AdamW LRs** directly adapted from `videomodel/build_codesign_param_groups` (`q4_scale=1.5e-6`, `q4_w_min=3.0e-6`, `q8_scale=3.75e-7`, `qa_lora=2.5e-5`, `audio_heads_fp32=8e-6`).
   - **Dual-Flow On-Manifold Control-Variate + Audio-Video TMD Loss** (data-free / teacher-synthesized trajectories per `EfficientDM`, `arXiv:2310.03270`, avoiding multi-TB external downloads!):
     $$\mathcal{L} = w_{\text{snr}}(\sigma_v)\,\mathcal{L}_{\text{cv}}^{\text{vid}} + \lambda_a\,w_{\text{snr}}(\sigma_a)\,\mathcal{L}_{\text{cv}}^{\text{aud}} + w_{\text{tmd}}\left(\mathcal{L}_{\text{TMD}}^{\text{vid}} + \lambda_a\,\mathcal{L}_{\text{TMD}}^{\text{aud}}\right) + w_{\text{fm}}\,\mathcal{L}_{\text{fm}}$$
     where $\sigma_v$ is sampled with `shift=12.0`, $\sigma_a$ with `shift=3.0`, **separate min-SNR ($\gamma=5.0$) weights WITHOUT `bs=1` batch-mean normalization** (critical `videomodel` fix!), $\lambda_a \in [1.5, 3.0]$ equalizes audio gradient norm against video, `w_fm = 0.002`, and $\mathcal{L}_{\text{TMD}}^{\text{aud}}$ matches adjacent-latent-frame audio velocity differences $\Delta_t v_{\text{aud}}$ (`40 Hz` temporal envelope fidelity!).
   - **Offline Teacher Velocity Bank (`480p`, `39f` aligned = `12` video latents / `65×2` audio latents, `N ≈ 5,150`)**: Precompute 128–256 teacher trajectories `(z_t^v, z_t^a, v_teacher^v, v_teacher^a)` using `PROP-06`'s `1+4` BF16 pipeline so Stage 2 needs **zero live teacher GPU memory** (`< 18–20.5 GiB/GPU` peak with gradient checkpointing!).

### Expected Quantitative Delta
- **VRAM**: Inference DiT remains **`11.4 GB`** (`+0.0 MB` overhead after group-wise `QA-LoRA` fold into `Q4_1` `m`!); QAT training peak **`<= 20.5 GiB/GPU`** across `5× RTX 4090` (vs. `64 GB/GPU` OOM for full-param QAT).
- **Latency**: **`+0.0%` runtime overhead** over `PROP-01` `MA-W4A8-FWHT32` (zero unmerged SVD/LoRA branch cycles, replicating `videomodel`'s zero-overhead `Q4_1+FWHT-32` win over `SVD-r32`).
- **Quality (AV-Sync / VBench-2.0 / ADR)**: Closes **`75%–85%`** of the PTQ `W4A8 → BF16` quality gap: VBench-16/2.0 within **`0.3%–0.5%`** of BF16, `LPIPS <= 0.14` vs. BF16 teacher (matched seed), AV-sync offset **`< 15 ms`**, and ADR within **`<= 0.8 pp`** of BF16 (recovering `4–6 pp` over naive PTQ W4A8).

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Data-free / teacher-synthesized `128–256` trajectories (`480p 39f`, `~15 GB` disk on `/home/chikaitian`) → Stage 1 Gated Block-AP (`~2.5 h` across 5 GPUs) → Stage 2 frozen-`qweight` E2E-QP + mergeable `QA-LoRA` (`~6–10 h`, `2,000` steps, `< 20.5 GiB/GPU`).
- **Plan 2 (Unconstrained H100 Cluster — `8×–32× H100 80GB`)**: Unlock full-resolution **`768p 124f–243f`** (`5–10s`) real AV corpora (`OpenVidHD` + `VGGSound` + multilingual stereo dialogue, strictly zero-leakage deduplicated against VBench/VABench/ADR per `videomodel/cleaning_rules.md`), live BF16 teacher + full-parameter Stage-2 STE (lifting the `QA-LoRA` rank constraint) + joint `W4A4` / `NVFP4` QAT co-trained with `SLA2-QAT` (`arXiv:2602.12675`).

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/quant/df_qalora_trainer.py`: Stage-1 `Gated Block-AP` with `FraQAT` schedule + Stage-2 `E2E-QP` (`wd=0.0`, decoupled LR groups, dual-SNR `shift=12/3` without `bs=1` norm, audio+video `TMD`, lossless `QA-LoRA → Q4_1 m` merger).
  - Ablation matrix (`480p` & `768p` eval): `PTQ MA-W4A8` vs. `Stage-1 Block-AP only` vs. `Stage-1 + Stage-2 E2E-QP (video loss only)` vs. `Full DF-QALoRA (dual-SNR + audio TMD)`.
- **Minimal Falsification Test (`< 30 min` on 1×–2× RTX 4090)**:
  1. Run Stage-1 `Gated Block-AP` on 4 representative blocks (`Blocks 0, 16, 33, 49`) over 16 cached `480p 39f` trajectories, then fold `QA-LoRA` into `m`. **Falsified if** `< 3/4` blocks pass the dual gate (`mse_vid_after < mse_vid_before` AND `mse_aud_after <= 1.02 * mse_aud_before`) OR if folded-vs-unfolded output diverges by `> 1e-4` rel-L2.
  2. Run 100 steps of Stage-2 `E2E-QP` on 5× 4090 checking peak `torch.cuda.max_memory_allocated()`. **Falsified if** peak VRAM `> 21.5 GiB/GPU` OR if validation `cv_loss_aud` increases while `cv_loss_vid` drops.

---

## PROP-03: Single-Base Tri-Role Nested D-DMD + rCM & Modality-Split Visual-DWD Decoding (`H3-OmniTurbo`)

- **ID**: `PROP-03`
- **Title**: Single-Base Tri-Role Nested D-DMD + rCM with Contrastive AV Surrogate & Visual-DWD Decoding (`H3-OmniTurbo`)
- **Target Pillar**: `Distill`

### Core Hypothesis & Novel Mechanism
MiniMax-H3's `20 NFEs` (`58.04 PFLOPs` at `768p 5s`) plus its heavy **`4.85 GiB` 36-layer ViT3D Visual VAE** dominate wall-clock latency (`3–7 min` on 1× 4090). Existing few-step H3 LoRAs (`TaoMate-H3` 3-step, `Turbo`) suffer three structural failures:
1. **Motion Collapse vs. Vocal Degradation Pareto**: As rigorously proved in `videomodel` (`VBench-256`), aggressive `4-NFE` distillation boosts static VBench Total (`81.41%`) while cutting optical-flow motion amplitude (`Flow5`) in half (`4.74 px` vs. `10.57 px`), whereas `8-NFE` preserves `92.5%` motion (`9.77 px`) and wins FVD/PickScore. On MiniMax-H3, coarse 4-step jumps also smear `shift=3.0` audio transients.
2. **3-Model D-DMD OOM Wall (Spec Audit Gap 2.2)**: Standard `D-DMD` requires Generator + Frozen Teacher + Fake-Score Critic (`3 × 20.1B` → `> 24 GB/GPU` on 5× 4090 before activations → OOM).
3. **No CFG to Bake, Missing AV-Binding Signal**: Because H3 is already guidance-distilled (`cfg=1.0`, no negative prompt), `videomodel`'s CFG-baking `g_ca` term disappears — yet H3's `27.4%` ADR proves its **cross-modal audio-visual binding** is under-amplified!

**Novel Fusion (`videomodel Nested Grid + 1-Teacher-2-Role D-DMD` + `TurboDiffusion rCM` + `pi-Flow / DWD`)**:
1. **Single-Base Tri-Role LoRA Engine (`< 20.8 GiB/GPU` on 5× 4090)**: Extend `videomodel`'s `1-teacher-2-role` LoRA trick to **3 roles on ONE frozen sharded base backbone** (`W4A8`/`INT8` or FSDP-sharded `Pruned BF16` = `~4.0–8.0 GB/GPU`!):
   - `LoRA_off` = Frozen 20-NFE Teacher (`v_real`)
   - `LoRA_student` (`r=32`, dual-modality target `to_q/k/v/out, ff`) = Few-Step Student Generator
   - `LoRA_critic` (`r=16`, `K=5:1` TTUR, `lr=1e-4`) = Fake-Score Estimator (`v_fake`)
   This cuts multi-model weight memory by **`3×`**, fitting `D-DMD + rCM` comfortably inside `24 GB` per RTX 4090!
2. **Dual-Schedule Nested Trajectory Grid (`{4, 8}-NFE` Honest Pareto) + rCM Consistency**:
   - Precompute nested 20-step teacher trajectories (`shift_v=12.0`, `shift_a=3.0`) so `{4-NFE: [0,5,10,15,20]}` and `{8-NFE: [0,2,5,7,10,12,15,17,20]}` align strictly on exact dual-schedule knots (Stage 1: Multi-Horizon Chord + `rCM` score-regularized continuous-time consistency `arXiv:2512.16093` — implemented via 2-point finite differences under FSDP/FlashAttn per [Subagent B audit](./subagent_b_feasibility.md#critical-quantitative-corrections-to-subagent-as-draft-must-fix-before-m2-commit) — + spatial HF loss `0.15` + video/audio `TMD`; Stage 2: Dedicated `8-NFE Polish` removing multi-horizon blur; Stage 3: Q-Aware `4-NFE` D-DMD).
3. **Cross-Modal Contrastive Audio-Visual Guidance Surrogate (Replacing CFG `g_ca`)**:
   - Since H3 has no text CFG, define a novel **AV-Contrastive Guidance Term** inside the D-DMD gradient:
     $$g_{\text{av-ca}} = v_{\text{real}}(x_v, x_a, c) - v_{\text{real}}(x_v, \tilde{x}_a^{\text{shift}}, c)$$
     where $\tilde{x}_a^{\text{shift}}$ is a temporally shifted (`±0.5–1.5 s`) or batch-mismatched audio latent! Adding $\alpha_{\text{av}} g_{\text{av-ca}}$ ($\alpha_{\text{av}} \in [0.3, 0.8]$, gated to mid-noise $\tau \in [0.2, 0.8]$) actively steers the 4/8-NFE student *toward* tight audio-visual causal alignment (directly targeting ADR & lip-sync!) at zero extra inference cost!
4. **Modality-Split Final-Step Decoding (Visual `DWD` Bypass + Protected FP32 `AudioVAE`)**:
   - Inspired by **`pi-H3` (`DWD`, `arXiv:2611.22287`)**, attach an optional lightweight final-step linear/2-block pixel prediction head (`~120M` params) that maps the final `norm_out` video tokens directly to `16×16×4` RGB patches (bypassing the `4.85 GiB` 36-layer ViT3D Visual VAE for `16 GB` PC fast-preview / `4-NFE` interactive mode — gated in Plan 1 to `480p` PoC only per [Subagent B](./subagent_b_feasibility.md#prop-03-h3-omniturbo-tri-role-nested-d-dmdrcm--visual-dwd)), while **keeping the `0.564 GiB` FP32 BigVGAN `AudioVAE` untouched** for lossless 32 kHz stereo.

### Expected Quantitative Delta
- **VRAM**:
  - Training (`5× RTX 4090`): **`<= 20.8 GiB/GPU`** (`480p 39f` latents, gradient checkpointing + Tri-Role shared base) vs. `> 28 GiB/GPU` OOM for naive 3-model D-DMD.
  - Inference (`16 GB` PC with Visual-DWD PoC mode): Eliminates **`4.85 GiB` Stage-3 Visual VAE weights + `2–5 GB` tiled ViT3D activation spike**, keeping total Stage-3 VRAM **`< 1.8 GB`** (`AudioVAE FP32` + DWD head).
- **Latency (`768p 5s`, `1× RTX 4090`, on top of `PROP-01`)**:
  - `20 NFEs → 8 NFEs`: **`2.5×` DiT speedup** (`58.04 → 23.22 PFLOPs`); **`4 NFEs`: `5.0×` DiT speedup** (`11.61 PFLOPs`).
  - With Visual-DWD bypass: removes **`8–18 s`** of tiled 36-layer ViT3D decode (net **`~42–55 s` for `768p 5s` @ 4-NFE** on 1× 4090 / `16 GB` PC before `PROP-04` sparsity, and **`~20–32 s`** with `PROP-04`!).
- **Quality (Honest Pareto Frontier)**:
  - **`H3-OmniTurbo 8-NFE`**: Retains **`>= 92%`** of 20-NFE `Flow5` dynamic motion, matches BF16 FVD/VBench-2.0 within `0.5%`, and improves ADR by **`+1.5–3.0 pp`** over plain Turbo LoRA via the AV-Contrastive surrogate.
  - **`H3-OmniTurbo 4-NFE (+ optional DWD)`**: Reduces temporal warping error `E_warp` by **`~20%`** (matching `DWD`'s `-23%` Wan-2.1 benchmark), targets `<= 1.0%` VBench Total delta with explicit motion-vs-speed disclosure (`Flow5` tradeoff logged honestly).

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Precompute 256 nested 20-step teacher trajectories (`480p 39f`) using `PROP-06` `1+4` BF16 pipeline; train `LoRA_student` (`r=32`) + `LoRA_critic` (`r=16`) via Stage 1 Chord/rCM → Stage 2 `8-NFE Polish` → Stage 3 `4-NFE` Tri-Role D-DMD + AV-Contrastive surrogate (`~16–24 h` total on 5× 4090). Evaluate Visual-DWD head on `480p` (`16×16×4` patch regression against Visual VAE teacher pixels) as a compact PoC.
- **Plan 2 (Unconstrained H100 Cluster — `16×–64× H100 80GB`)**: Full-parameter (non-LoRA) `pi-Flow v2` + `rCM` + `D-DMD` distillation at native **`768p` (`5–15s`)** across `100K+` curated AV clips; co-train a high-frequency `768p` DWD perceptual+LPIPS+GAN pixel head (`arXiv:2611.22287`) and a causal streaming `Self-Forcing` (`arXiv:2506.08009`) / `CausVid` (`arXiv:2412.07772`) variant for infinite-horizon interactive generation.

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/distill/nested_trajectory_cache.py`: Exact `(shift_v=12.0, shift_a=3.0)` 20-step teacher trajectory dumper with aligned frames (`17k+5`).
  - `src/minimax_h3_foundry/distill/tri_role_ddmd_rcm.py`: Single-base LoRA-toggled Trainer (`LoRA_off / LoRA_student / LoRA_critic`), AV-Contrastive surrogate `g_av-ca`, and `{4, 8}-NFE` Pareto evaluator (`VBench-16/2.0`, `Flow5`, `E_warp`, `AV-Sync`, `ADR`).
  - `src/minimax_h3_foundry/distill/visual_dwd_head.py`: Optional `norm_out → pixel` linear/2-block DWD head trained against `AutoencoderKLMiniMaxH3.decode()` targets (`480p` PoC in Plan 1).
- **Minimal Falsification Test (`< 45 min` on 5× RTX 4090)**:
  1. **Memory & Gradient Sanity**: Run 50 TTUR (`5:1`) Tri-Role D-DMD iterations on `480p 39f` latents across 5× 4090. **Falsified if** peak VRAM `> 21.5 GiB/GPU` OR if `||g_av-ca||_2` on audio-visual event prompts (e.g., hand clap, door slam, speech) is indistinguishable (`< 2×` ratio) from silent/ambient prompts.
  2. **8-NFE Collapse Check**: After 500 Chord+rCM steps on `8-NFE`, compare against zero-shot 8-step baseline on 16 paired prompts. **Falsified if** `8-NFE` student fails to beat zero-shot 8-step by `>= +3.0%` VBench Quality or `>= -0.05` LPIPS vs. 20-step teacher while preserving `>= 80%` `Flow5`.

---

## PROP-04: Audio-Protected Modality-Aware Sparse-Quantized Attention (`AP-VEDA-Sage`) & Dual-Rate Decoupled Spectral Caching (`Dual-Spectrum`)

- **ID**: `PROP-04`
- **Title**: Audio-Protected Modality-Aware Sparse-Quantized Attention (`AP-VEDA-Sage`) & Dual-Rate Decoupled Spectral Caching (`Dual-Spectrum`)
- **Target Pillar**: `Sparse-Attn`

### Core Hypothesis & Novel Mechanism
In MiniMax-H3, full non-causal 3D+Audio self-attention accounts for **`54.1%` of FLOPs at `768p 5s`** ($N \approx 33,100$) and **`77.3%` at `15s`** ($N \approx 95,566$), making attention the single largest compute wall on `RTX 4090`. Yet plugging in generic video sparse attention (`SpargeAttn`, `Radial`) or generic feature caching (`EasyCache`, `MagCache`, `Spectrum`) breaks MiniMax-H3 in **three non-obvious ways**:
1. **Cross-Modal Attention Starvation**: Audio (`414` tokens = `1.25%`) + Text (`~200` tokens = `0.6%`) represent `< 1.9%` of rows and **`< 3.7%` of attention matrix entries ($N^2$)**, yet carry 100% of speech/sound-source binding. Generic block sparsity prunes lower-energy video→audio tiles and destroys H3's `27.4%` ADR; generic `SageAttention2++` (`INT4 QK`) injects 4-bit dot-product noise into sensitive audio-text-video cross-modal softmax logits!
2. **Unpadded Sequence Tail Waste (`transformer_minimax_h3.py:392` + `HexaReel` Alignment Lesson)**: Diffusers passes unpadded sequence length $N$ (e.g., `33,100`), causing partial warp/CTA tiles (`N % 64 != 0`, `N % 128 != 0`) across 50 attention layers — the GPU analogue of `HexaReel`'s `N % 32` HMX misalignment penalty.
3. **Dual-Rate Caching Blindness (`shift_v = 12.0` vs. `shift_a = 3.0`)**: Existing feature caches monitor `||h(t) - h(t-1)||` over the full packed sequence (`98.4%` video). When video velocities plateau at high/low noise, the cache skips the step **even though `shift=3.0` audio velocities are changing rapidly**, causing vocal warbling and lip-sync lag!

**Novel Fusion (`VEDA` + `Spark-H3` + `SageAttention2++` + `Radial` + `Spectrum` + `HexaReel N%32/64 Tile Alignment`)**:
1. **Tile-Aligned Block-Partitioned Modality Packing**: Before Block 0, stably sort/pack the sequence into contiguous `64`-aligned modality regions `[Text (pad→64) | Audio (pad→64) | Video (pad→128)]` (passing exact zero-mask on `< 64` pad tail, zero semantic change since attention is permutation-equivariant with `position_ids` & `adaln_indices`!). Every GEMM and Triton/CUDA attention CTA now lands cleanly on **`64/128`-token Tensor Core boundaries**!
2. **Two-Zone Precision & Sparsity Attention (`AP-VEDA-Sage`)**:
   - **Zone A — Pure Video↔Video Submatrix (`96.3%` of $N^2$ FLOPs)**: Execute **`VEDA` (`arXiv:2605.30325`) / `Spark-H3` (`arXiv:2611.24256`)** adaptive block-sparse selection (`65%–80%` tile sparsity at `5s`, `85%–90%` via **`Radial Attention`** $O(n\log n)$ energy-decay prior `arXiv:2506.19852` at `10–15s`) fused inside Ada Lovelace's optimal **`SageAttention2++` (`INT4 QK + FP8 PV`, `arXiv:2505.21136`)** kernel!
   - **Zone B — Audio/Text Border (`[Text, Audio] × All` and `All × [Text, Audio]`, only `3.7%` of $N^2$ FLOPs!)**: Force **100% Dense (zero pruning)** AND **Higher-Precision Attention (`FP8/BF16 QK + BF16 PV`)**, merged with Zone A via standard FlashAttention online log-sum-exp (`m_i, l_i`) accumulation! Zero approximation on audio-visual causal links, at `< 4%` extra compute!
3. **Dual-Rate Modality-Decoupled Spectral Caching (`Dual-Spectrum`, strictly for `12–20 NFE` regime — auto-disabled for `<= 6 NFE`!)**:
   - Port **`Spectrum` (`arXiv:2603.01623`, Chebyshev + Ridge spectral forecasting)** + **`EasyCache` (`arXiv:2507.02860`)** with **two independent monitors**: $\delta_{\text{vid}}(i)$ on video rows (`shift=12.0`) and $\delta_{\text{aud}}(i)$ on audio rows (`shift=3.0`).
   - When **both** are stable: full Chebyshev forecast skip (`0%` compute).
   - **Novel Micro-Pass Mode**: When video is stable ($\delta_{\text{vid}} < \tau_v$) **but audio is volatile** ($\delta_{\text{aud}} \ge \tau_a$), reuse forecasted video hidden states + video `K_vid, V_vid` and run the block **only on the `< 2%` `[Text | Audio]` rows** (FFN on `~600` rows + dense attention of `600` queries against `K, V`) — preserving full 20-step acoustic precision! *(Subagent B correction: storing `K_vid, V_vid` across 50 layers requires `46.68 GB` BF16 OOM; therefore `K_vid, V_vid` MUST be recomputed layer-by-layer from forecasted `h_vid` and discarded immediately at `~8%` block cost / `0.93 GB` transient peak rather than cached across layers.)*

### Expected Quantitative Delta
- **VRAM**:
  - `AP-VEDA-Sage` adds **`~0.1–0.3 GB`** for block-importance pooling buffers (training-free mode) and cuts long-video (`15s`) attention scratch cleanly to $O(N)$.
  - `Dual-Spectrum` Chebyshev buffer stores last `K=3` step residuals in pinned Host RAM or `< 0.8 GB` GPU scratch (`33K × 5376 × 2B = 355 MB` per state).
- **Latency (`1× RTX 4090`, Ada Lovelace)**:
  - `AP-VEDA-Sage` (`75%` video tile sparsity + `SageAttn2++`): **`2.6×–3.4×` attention kernel speedup** at `768p 5s` (`5.0×–7.5×` at `15s`) → **`1.65×–2.05×` E2E speedup** (orthogonally composable with BOTH `PROP-01` and `PROP-03` `4/8-NFE`!).
  - `+ Dual-Spectrum` (at `20 NFEs` high-fidelity mode, skipping `~35%–45%` full video steps with Audio Micro-Pass): additional **`1.45×–1.65×` E2E speedup** → combined **`2.4×–3.3×` training-free speedup** at 20 NFEs (`768p 5s`: `~350 s → ~110–145 s` on 1× 4090!; revised to `~2.2×–2.8×` with layer-wise K/V recompute in [Subagent B](./subagent_b_feasibility.md#prop-04-ap-veda-sage--dual-spectrum-caching)).
- **Quality (AV-Sync / ADR / VBench)**:
  - Zero-shot `AP-VEDA-Sage` (training-free): `<= 0.5 pp` ADR delta and `< 5 ms` AV-sync shift (vs. **`4–8 pp` ADR degradation** and lip-sync jitter when uniform sparsity/INT4-QK is applied to audio tokens!).
  - `Dual-Spectrum` with Audio Micro-Pass cuts audio FAD drift by **`> 65%`** compared to single-threshold `EasyCache` / `Spectrum` at matched step-skip ratio.

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Implement training-free `AP-VEDA-Sage` (pooled-tile importance + radial prior + Triton `SageAttn2++` Video zone + FlashAttn-2 BF16 Audio/Text zone fused via online LSE) and `Dual-Spectrum` Audio Micro-Pass directly as a pluggable `MiniMaxH3AttnProcessor` (`transformer_minimax_h3.py:161` explicitly supports custom processors!). Profile on `5s`, `10s`, and `15s` `768p` clips across `4/8/20 NFEs`.
- **Plan 2 (Unconstrained H100/B200 Cluster)**: Train **distilled FP8 tile predictors (`VEDA`, `arXiv:2605.30325`)** + **trainable Sparse-Linear Attention routers (`SLA2-QAT`, `arXiv:2602.12675`)** on `768p 5–15s` pushing video sparsity to **`88%–92%`** (`JetDiffusion`-class `8–20×` attention speedup with Blackwell `SageAttention3 FP4` `arXiv:2505.11594`) while retaining 100% dense Audio/Text protection.

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/deploy/ap_veda_sage_processor.py`: Custom `MiniMaxH3AttnProcessor` implementing `64/128`-aligned modality packing, `Zone A (VEDA/Spark-H3 + SageAttn2++)` + `Zone B (Dense BF16 Audio/Text)` online-LSE fusion.
  - `src/minimax_h3_foundry/deploy/dual_spectrum_cache.py`: Dual-monitor (`δ_vid`, `δ_aud`) Chebyshev spectral forecaster + layer-wise Audio Micro-Pass, hard-gated off when `num_inference_steps <= 6`.
  - Controlled ablation (`768p 5s & 10s`): `Full FlashAttn-2` vs. `Uniform SageAttn2` vs. `Uniform VEDA` vs. `AP-VEDA-Sage`, and `Single-Threshold Spectrum` vs. `Dual-Spectrum (Audio Micro-Pass)`.
- **Minimal Falsification Test (`< 20 min` on 1× RTX 4090)**:
  1. **Kernel Exactness & Speedup**: At `768p 5s` ($N=33,100$), benchmark 1 layer of `AP-VEDA-Sage` (`75%` video sparsity) vs. FlashAttn-2 BF16. **Falsified if** attention latency speedup `< 2.0×` OR if `audio_rows` attention output relative-L2 error vs. dense BF16 exceeds `0.02` (must be `<= 0.015` due to dense Zone B!).
  2. **Dual-Rate Cache Proof**: Log `||v_vid(i) - v_vid(i-1)||` and `||v_aud(i) - v_aud(i-1)||` across all 20 steps on 10 speech/SFX prompts. **Falsified if** video and audio velocity derivatives peak at identical steps (Spearman $\rho > 0.90$) — i.e., if `shift=12` vs `shift=3` does not actually produce asynchronous step volatility!

---

## PROP-05: Modality-Contrastive 51L-32B→4B/8B Conditioner Distillation (`MC-ARA`) & Unified `Comfy-Org`/Diffusers Quantized Runtime Bridge

- **ID**: `PROP-05`
- **Title**: Modality-Contrastive 51L-32B→4B/8B Conditioner Distillation (`MC-ARA`) & Unified `Comfy-Org`/Diffusers Quantized Runtime Bridge
- **Target Pillar**: `Deploy / Quant`

### Core Hypothesis & Novel Mechanism
Two severe Stage-1 / interoperability walls block both `16 GB` PC deployment and clean research benchmarking (exposed directly by `spec_audit_report.md` Gaps `1.1`, `1.2`, `1.3`, `1.5`, `2.3`):
1. **50 GB Stage-1 Conditioner Wall + Semantic-Audio Drift in 4B/8B Replacements**: `Qwen3-VL-32B` truncated to **51 layers** (minimum valid count in `encoders.py:63-70` to emit pre-norm `hidden_states[50]`, NOT 50!) consumes **`~50 GB` BF16 / `~16–27 GB` INT8**. Existing community `4B/8B` replacements (`ClipProj`, `SearchingMan ARA`) fit simple ridge regression on generic T2V text captions — losing fine acoustic event cues (`ADR` / `AVIR`), Chinese idiom nuance, and **`Ref2VA` visual patch embeddings (`OpenS2V-Eval`)**.
2. **Ecosystem Fragmentation (`Comfy-Org` vs. `diffusers 0.43.0`) & Silent Engineering Bugs**: `Comfy-Org` pre-pruned `int8_convrot`/`fp8_scaled`/`w6a8` checkpoints (which are hosted on ModelScope domestic mirrors!) are rejected by `diffusers 0.43.0` (`adaln_t_table`, `.comfy_quant`, single-file `video_vae_fp16` & `qwen3vl_nvfp4_awq`), `cu130` `comfy-kitchen` mismatches local `nvcc 12.1` / `cu124`, and naive duration arithmetic (`seconds * 40`) injects a `167 ms` AV desynchronization on `align_num_frames(17k+5)`.

**Novel Fusion (`HexaReel Contract C1 + Stage-1 Q4_K_M cos >= 0.993 Gate` + `ClipProj/ARA` + `EfficientQAT`)**:
1. **Modality-Contrastive Conditioning Adapter (`MC-ARA`, `Qwen3-VL-8B/4B → 32B hidden_states[50]`)**:
   - Train a compact 2-layer SwiGLU+Residual projection adapter (`~45M` params, dynamic `config.hidden_size → 5120`, e.g., `4096`/`2560 → 5120`) mapping `Qwen3-VL-8B` (or `4B`) intermediate hidden states onto `Qwen3-VL-32B hidden_states[50]` (51-layer pre-norm teacher!).
   - **Key Novelty vs. Plain Ridge `ClipProj`**: Combine (a) token-wise cosine + L2 + centered-CKA alignment loss, (b) **3× Acoustic-Causal & Visual-Reference Token Upweighting** (explicitly upweighting sound/dialogue/action tokens from ADR/VABench-style prompts AND vision-encoder patch tokens for `I2VA`/`Ref2VA`), and (c) **QAT-Aware `Q4_K_M`/AWQ-INT4 Student Conditioning** (`HexaReel` Stage-1 lesson: quantize the 8B/4B trunk to `~5.2 GB / ~3.8 GB` while enforcing strict **`cos >= 0.990`** acceptance gate, `eval_stage1_gemma2_q4_ablation.py` pattern!).
2. **Unified Zero-Copy `Comfy-Org` ↔ `Diffusers` Checkpoint & Runtime Bridge (Contract H3-C1)**:
   - Implement a single canonical loader (`checkpoint_io.py`) supporting:
     - **Path A (Diffusers-native)**: `MiniMax/MiniMax-H3` sharded weights + `PROP-01` `AdaLN-MSVD` continuous pruning + FP32 `time_embedder`.
     - **Path B (`Comfy-Org` single-file)**: Transparently ingest `adaln_t_table` (with cubic Hermite interpolation when arbitrary distilled timesteps fall off the table grid!) + `.comfy_quant` (`int8_convrot`, `fp8_scaled`, `w6a8`) via Triton/PyTorch native INT8/FP8 kernels when `cu130`/`comfy-kitchen` is absent (resolving Gap 1.5!), plus exact key-remapping for `video_vae_fp16.safetensors` & `audio_vae_fp32.safetensors` (or preferring Diffusers-native `audio_vae` `0.564 GiB`).
   - Enforce **`Contract H3-C1` Metadata & Frame-Duration Lock**: Embed rotation/quant/schedule metadata inside checkpoints (mirroring `HexaReel`'s `sana.*` GGUF v2 contract) and derive `audio_latent_num_frames(align_num_frames(f, 17, 5), 24, 40)` strictly post-alignment (eliminating the `167 ms` drift!).

### Expected Quantitative Delta
- **VRAM**: Stage-1 Conditioner drops from `50 GB` (51L 32B BF16) / `16–27 GB` (32B INT8) → **`5.2 GB` (`8B Q4 + MC-ARA`)** or **`3.8 GB` (`4B Q4 + MC-ARA`)** (`3×–10×` VRAM cut; fits `16 GB` PC with zero CPU swap!).
- **Latency**: Stage-1 prompt+image encoding drops from **`12–18 s`** (32B offloaded/INT8) → **`1.5–2.5 s`** (`8B/4B` resident), saving `~10–15 s` on every single generation!
- **Quality (Alignment / ADR / Ref2VA)**:
  - Achieves **`cos >= 0.990`** (`8B MC-ARA`) / **`>= 0.985`** (`4B MC-ARA`) against `Qwen3-VL-32B hidden_states[50]`.
  - Cuts `ADR` & `OpenS2V-Eval NexusScore` drop by **`>= 50%`** relative to linear `ClipProj` (`<= 1.2 pp` ADR delta on `8B MC-ARA`), and eliminates **`167 ms` AV-sync offset** via post-alignment audio latent sizing.

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Extract `Qwen3-VL-32B` (51-layer) `hidden_states[50]` features once over `4,000–8,000` bilingual T2VA/I2VA/Ref2VA/ADR-style prompts (`~45 min` on 4 GPUs via `1+4` / sharded 32B, cached to `/home/chikaitian` disk); train `8B` and `4B` `MC-ARA` adapters + light LoRA (`r=16` on last 6 layers) in **`< 2 h`** on `2× RTX 4090`; deliver the full `Comfy-Org` ↔ `Diffusers` unified bridge + Triton fallback kernels.
- **Plan 2 (Unconstrained H100 Cluster — `8× H100 80GB`)**: Run **end-to-end DiT-gradient-guided conditioner distillation** (backpropagating DiT velocity MSE through `token_refiner` into `Qwen3-VL-4B/8B + MC-ARA` on `100K` multimodal T2VA/Ref2VA clips!) plus `BitDistill` (`arXiv:2510.13998`) sub-4-bit encoder compression for ultra-compact `<= 2.5 GB` deployment.

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/models/checkpoint_io.py`: Unified `Diffusers` + `Comfy-Org` (`adaln_t_table`, `.comfy_quant`, single-file VAE) loader with Triton `cu124`/`cu128` kernel fallback and `Contract H3-C1` schema validator.
  - `src/minimax_h3_foundry/models/mc_ara_encoder.py`: 51-layer `Qwen3-VL-32B` safe truncator + `8B/4B MC-ARA` trainer & `Q4` calibration gate (`cos >= 0.990`).
  - Paired evaluation (`32B 51L BF16` vs. `32B INT8` vs. `8B Linear ClipProj` vs. `8B MC-ARA` vs. `4B MC-ARA`) on `VBench-Sem`, `OpenS2V-Eval` subset, and `ADR` implicit-prompt subset.
- **Minimal Falsification Test (`< 20 min` on 1×–2× RTX 4090)**:
  1. **Unified Bridge Smoke**: Load a `Comfy-Org` `pruned` checkpoint + `audio_vae_fp32` via `checkpoint_io.py` on `torch 2.6.0+cu124` (no `cu130` required) and verify 1-step forward parity against reference outputs + `audio_latent_num_frames(align_num_frames(120,17,5)) == 207`. **Falsified if** load raises `ValueError`, audio length != `207`, or numerical error `> 1e-2` rel-L2.
  2. **MC-ARA Signal Test**: Train `MC-ARA` vs. plain ridge regression on 500 multimodal prompts and measure held-out cosine similarity on acoustic-causal & visual-reference tokens. **Falsified if** `8B MC-ARA` fails to reach `cos >= 0.985` OR fails to beat plain linear `ClipProj` by `>= +0.015` cosine on visual-reference + acoustic tokens.

---

## PROP-06: PCIe-Optimal `1+4` Heterogeneous Stage-Split + Modality-Balanced Ulysses Context Parallel (`5× RTX 4090`), Contention-Safe `16 GB` PC BlockSwap, & H100 Scaling

- **ID**: `PROP-06`
- **Title**: PCIe-Optimal `1+4` Heterogeneous Stage-Split + Modality-Balanced Ulysses Context Parallel (`5× RTX 4090`), Contention-Safe `16 GB` PC BlockSwap, & Dual-Compute H100 Scaling
- **Target Pillar**: `Deploy`

### Core Hypothesis & Novel Mechanism
Deploying and benchmarking a 33.1B+32B Omni-DiT across both a **5× RTX 4090 PCIe 4.0 workstation** and a **16 GB single consumer PC** faces three severe systems traps:
1. **PCIe 4.0 Tensor-Parallel Cliff**: `MiniMaxH3Transformer3DModel._tp_plan` executes `100+` All-Reduces per NFE (`to_out`, `ff.net.2`, `adaln_proj`). Over PCIe 4.0 x16 (`~25 GB/s` unidirectional, no NVLink), TP scales poorly (`< 1.6×` on 4 GPUs). Meanwhile, `num_attention_heads = 56` divides cleanly by **`4`** (`14 heads/rank`) and **`2`** (`28 heads/rank`), **NOT `5`**!
2. **Modality-Skewed Context Parallel Imbalance**: `transformer_minimax_h3.py`'s `_cp_plan` shards the packed sequence contiguously along `dim=1`. When combined with `PROP-04`'s `AP-VEDA-Sage` (where `[Text | Audio]` are 100% dense while `Video` is `75%` sparse!), contiguous sharding dumps all dense `[Text | Audio]` tokens onto **Rank 0**, creating a straggler bottleneck! Furthermore, unpadded $N$ breaks fixed `cp_degree` divisibility.
3. **Live Shared-Host Contention & 16 GB Stage-2/3 OOM (Spec Audit Gap 2.1)**: On shared servers where `10–12.8 GiB` may be externally occupied per GPU, naive `mem_used < 1024 MiB` finds 0 GPUs and hardcoded `set_per_process_memory_fraction(0.65)` OOM-crashes! On a true `16 GB` PC, holding `11.4 GB` W4A8 DiT + `2–4 GB` activations + transitioning to the `4.85 GiB` 36-layer ViT3D Visual VAE causes hard OOM without strict eviction and pinned-RAM asynchronous prefetch.

**Novel Fusion (`videomodel gpu_dispatcher.py` + `HexaReel` 3-Stage Lifecycle & `MemAvailable` Guards + `xDiT / diffusers _cp_plan` Ulysses-Ring SP)**:
1. **Asymmetric `1 + 4` Workstation Topology (`5× RTX 4090`, Zero-Offload Research & Teacher Engine)**:
   - **GPU 0 (Stage 1 & Stage 3 Specialist)**: Permanently hosts `Qwen3-VL-32B` 51L INT8/AWQ (`~16 GB`, or `8B MC-ARA` `5.2 GB`) + `Visual VAE FP16` (`4.85 GB`, swapped/co-resident with `8B`) + `Audio VAE FP32` (`0.564 GB`), achieving **zero stage-transition reload overhead** (`~10–15 s` saved per video!).
   - **GPUs 1–4 (4-Way Modality-Balanced Ulysses Context Parallel, `56 / 4 = 14 heads/rank`)**:
     - Pad `Video` tokens to a multiple of `64 × 4 = 256` and replicate the tiny `~600` `[Text | Audio]` tokens (or distribute them round-robin across ranks before Ulysses All-to-All!) so **every GPU holds identical dense/sparse workload** under `PROP-04` `AP-VEDA-Sage`!
     - Because `4` GPUs carry `96 GB` aggregate VRAM, GPUs 1–4 run **either** (a) **Lossless `AdaLN-MSVD BF16` / `Pruned BF16` Teacher (`40.2–40.5 GB` FSDP-sharded = `~10.1 GB/GPU` weights + `~6 GB/GPU` activations)** to generate ground-truth BF16 teacher trajectories & baselines on 24GB cards (!), **or** (b) **`MA-INT8` (`5.1 GB/GPU` sharded / `20.3 GB` replicated)** for **`15s 768p`** ($N \approx 95,566$) zero-offload interactive generation!
2. **Contention-Aware Elastic Scheduler (`gpu_pool.py` v2 + `gpu_dispatcher.py`)**:
   - Upgrade `videomodel`'s `fcntl` DAG queue + 5s double-poll probe to inspect **both** `torch.cuda.mem_get_info` (`free_mib`) and `nvidia-smi` utilization: dynamically dispatch **`1+4` (5 idle GPUs)**, **`1+2` (3 idle GPUs, `28 heads/rank`)**, **`4× Data-Parallel Eval Pool`** (4 concurrent prompts for `VBench/VABench/ADR` sweeps), or **partial-GPU safe mode** (explicitly guarding `pc_16gb_sim` with `require free_mib >= 16384` rather than blind `set_per_process_memory_fraction(0.65)`!).
3. **16 GB Single-PC Async Pinned-RAM Lifecycle Engine**:
   - Strict 3-stage sequential residency (ported from `HexaReel`'s `keepDitLoaded=false`): Stage 1 (`MC-ARA 8B/4B` `3.8–5.2 GB` → evict + `empty_cache`) → Stage 2 (`MA-W4A8-FWHT32` `11.4–11.9 GB` resident, OR `2-Stream Async BlockSwap` prefetching blocks `b+1` from pinned Host RAM when `10–15s` activations push VRAM above `14.5 GB`) → Stage 3 (evict DiT → `AudioVAE FP32 0.56 GB` + either `Visual-DWD <1.2 GB` [PoC only] OR spatially-and-temporally tiled `ViT3D Visual VAE FP16` with `256×256` spatial tiles + `17f` chunk streaming keeping peak `< 14.8 GB`!).
4. **Dual-Compute H100 Scaling Mapping (Plan 2)**:
   - On `8× H100 80GB SXM` (`900 GB/s` NVLink, `36×` PCIe 4.0 bandwidth), switch from `1+4` PCIe Ulysses to **`CP8` (`56/8 = 7 heads/rank`, zero-overhead NVLink All-to-All) or `2D Hybrid TP2 × CP4`** with **FP8 TransformerEngine + FlashAttention-3**, keeping `Qwen3-VL-32B BF16` + `Pruned BF16/FP8 DiT` + `Dual VAE` 100% resident across NVLink with **`< 8 s`** `768p 5s` latency (`8-NFE`) and **`< 4 s`** (`4-NFE`).

### Expected Quantitative Delta
*(Note: Subagent B's topology check via `nvidia-smi topo -m` revealed cross-socket NUMA `SYS` links between `GPU 0..2` and `GPU 3..4`, revising `768p 5s` `1+4` BF16 scaling from `3.1×–3.5×` to `~1.8×–2.4×`, or `~2.4×–2.9×` with FP8 All-to-All; see [`subagent_b_feasibility.md`](./subagent_b_feasibility.md#critical-quantitative-corrections-to-subagent-as-draft-must-fix-before-m2-commit).)*
- **VRAM**:
  - `5× RTX 4090` (`1+4` mode): Runs **unquantized `AdaLN-MSVD / Pruned BF16` teacher** at `<= 18.5 GiB/GPU` (previously impossible on 24GB single GPUs!) and `15s 768p` `MA-INT8` at `<= 19.5 GiB/GPU`.
  - `16 GB` PC simulation: Guaranteed peak VRAM **`<= 15.2 GB`** across all 3 stages (zero Stage-3 ViT3D OOMs; zero shared-host false-OOM crashes).
- **Latency (`768p 5s`)**:
  - `1+4` `5× RTX 4090` vs. `1× RTX 4090`: **`3.1×–3.5×` multi-GPU scaling** (theoretical PCIe-x16 target; **`~1.8×–2.4×` BF16 / `~2.4×–2.9×` FP8 All-to-All** after NUMA `SYS` correction, vs. `~1.5×` for naive PCIe TP):
    - `20-NFE` `MA-INT8 + AP-VEDA-Sage + Dual-Spectrum`: **`~32–44 s`** (theoretical; `~45–60 s` under `SYS` BF16) vs. `~110–145 s` on 1× 4090.
    - `8-NFE` `H3-OmniTurbo + AP-VEDA-Sage`: **`~18–25 s`** (`~65–85 s` on 1× 4090).
    - `4-NFE` `H3-OmniTurbo + AP-VEDA-Sage + DWD`: **`~9–13 s`** (`~25–38 s` on 1× 4090; **`~35–55 s` on 16 GB PC**).
  - `8× H100 SXM` (Plan 2): **`~4–9 s`** (`4/8-NFE` `768p 5s`), **`~15–22 s`** (`20-NFE` full quality).
- **Quality**: **`0.00%` quality loss** from `1+4` Ulysses CP (`cos >= 0.9999` vs. single-GPU execution) and unlocks bit-exact BF16 teacher reference videos for paired Wilcoxon/Bootstrap scoring.

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090`)**: Build & benchmark `1+4` Heterogeneous Stage-Split + Modality-Balanced Ulysses CP (`torch.distributed` NCCL over PCIe, plus `FP8` All-to-All & `1+2` intra-`PIX` fallback), `gpu_pool.py` v2 contention-safe scheduler, and `16 GB` single-GPU async BlockSwap + tiled Stage-3 pipeline. Run full `N=30..256` paired evaluation sweeps via `4× DP` pool.
- **Plan 2 (Unconstrained H100 Cluster — `8×–64× H100 80GB SXM`)**: Deploy `vLLM-Omni` / `SGLang-Diffusion` serving stack with `CP8` / `TP2×CP4` over NVLink, continuous batching (`JetDiffusion` scheduling), FP8 TransformerEngine + FlashAttn-3, and `FSDP2 + CP` multi-node training for `PROP-02`/`PROP-03`/`PROP-05`.

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments**:
  - `src/minimax_h3_foundry/deploy/ulysses_hetero_engine.py`: `1+4` / `1+2` Stage-Split + Modality-Balanced Ulysses CP (`56/cp` heads, `64*cp` pad, replicated/balanced audio-text routing).
  - `src/minimax_h3_foundry/deploy/lifecycle_16gb.py`: Strict 3-stage lifecycle manager + 2-stream pinned-RAM BlockSwap + adaptive ViT3D tiled decoder + `free_mib` contention guard.
  - `src/minimax_h3_foundry/utils/gpu_pool.py`: Double-poll VRAM/utilization allocator with elastic topology fallback.
  - Scaling sweep: `1× 4090` vs. `1+2` vs. `1+4` Ulysses vs. `4× PCIe TP` (`768p 5s & 10s`), measuring latency, communication % (`NCCL All-to-All` vs. `All-Reduce`), and peak VRAM per GPU.
- **Minimal Falsification Test (`< 20 min` on 5× RTX 4090)**:
  1. **PCIe Ulysses vs. TP Scaling Proof**: Benchmark 2 NFE steps of `768p 5s` (`N=33,100`) on 4× RTX 4090 comparing Modality-Balanced Ulysses CP (`_cp_plan`) against Tensor Parallel (`_tp_plan`). **Falsified if** Ulysses CP fails to beat PCIe TP by `>= 1.5×` throughput OR fails to achieve `>= 2.0×` (`>= 2.4×` with FP8 All-to-All) speedup over 1× 4090, OR if Ulysses output deviates from single-GPU BF16 by `> 1e-3` rel-L2.
  2. **16 GB Hard-Cap Proof**: Run full 3-stage `480p & 768p 5s` pipeline inside a guarded `16.0 GiB` process cap (`free_mib >= 16384`). **Falsified if** peak `torch.cuda.max_memory_allocated()` exceeds `15.5 GiB` in any stage.

---

## PROP-07: Edge/NPU-Ready Omni-AV Student Architecture Design Blueprint (Architecture Analysis Only)

- **ID**: `PROP-07`
- **Title**: Edge/NPU-Ready MiniMax-H3 Student Architecture Blueprint (`Edge-H3`: HMX-Aligned Hybrid Attention, `deep_prescale`, `O(1)` Streaming `TAE-H3`, & Dynamic GGUF v2 Contract)
- **Target Pillar**: `Edge-Compat` *(Architecture Design & Analytical Feasibility Proposal ONLY — explicitly NOT executed on local NPU hardware)*

### Core Hypothesis & Novel Mechanism
A direct `20.1B` MiniMax-H3 DiT + `4.85 GiB` 36-layer ViT3D Visual VAE + `32B` VLM cannot run on `8–16 GB` mobile/edge NPUs (Qualcomm Hexagon HTP v79/v81, Apple Neural Engine, NPU-class AI PCs). Yet naive edge porting fails for **five concrete micro-architectural reasons** empirically uncovered in `HexaReel (v1.8.1-universal)` and `videomodel (v2.14.0)`:
1. **`QNN-Static` Sharding Collapse**: Static NPU compilation sharded SANA-2B into 18 `EPContext` graphs, hitting Qualcomm's `12–13` context cap, inflating workspace RAM to `6.87–7.04 GiB`, rejecting `> 5D` tensors (`Error 3110`), and silently falling back from per-channel to per-tensor quantization.
2. **HMX `N % 32` Unaligned Kernel Penalty**: Unpadded token lengths drop Hexagon HMX `MUL_MAT` from `HTP_MM_KERNEL_HMX_F16_BATCHED` down to slow scalar `hvx-flat` (`5.10×` slower!).
3. **FP16 `65,504` Accumulator Overflow**: Deep DiT blocks + `RMSNorm` ($x^2 > 65,504$) + MiniMax-H3 AudioVAE's `SnakeBeta` (`exp(alpha), exp(beta)`) immediately overflow FP16 HMX accumulators to `NaN`.
4. **$O(N^2)$ Scratch & `Conv3d` / ViT3D VAE Wall**: Full 3D self-attention and a `4.85 GiB` 36-layer ViT3D (or `Conv3d`) decoder blow past mobile `<= 9 GiB` total device RAM (`HexaReel LOW_RAM_THRESHOLD_BYTES`).
5. **Hidden `ION/DMA-BUF` Memory Blindness & Thermal Drift**: Mobile `PSS` misses NPU buffers; USB charging distorts thermal/power profiles.

**Novel Co-Design Blueprint (Fusing `HexaReel` NPU Laws + `MiniMax-H3` Omni-Modal Anatomy + `SANA-Video` / `SLA` / `TAEW2.1`)**:
Define **5 mandatory architectural constraints** for any future distilled `Edge-H3` student (`~2.5B–3.2B` Omni-DiT distilled from the 20.1B H3 teacher on Plan 2 H100s) so `minimax-h3-foundry`'s quantization, metadata, and distillation pipelines remain **100% forward-compatible** with edge NPUs:
1. **Hardware-Exact Channel & Token Geometry (`Cin % 128 == 0`, `N % 32 == 0`)**:
   - Design the distilled `Edge-H3` student with `hidden_size = 2560` (`20×128`), `heads = 20 × head_dim 128`, `ffn_dim = 6400` (`50×128`), `num_layers = 24`, `audio_in = 32`, `video_patch = 96` — guaranteeing **`100%` divisibility by `32` (`QK4_1=32`, `FWHT-32`) and `128`** (eliminating SANA-2B's `0/40 mod-128` pitfall!).
   - Enforce **`N_pad = ceil(N / 32) * 32`** zero-padding along the packed sequence axis (and per-modality block boundaries matching `PROP-04`) so `K^T V` and projections hit `HTP_MM_KERNEL_HMX_F16_BATCHED` (`-97.6%` `hvx-flat` cycles, `5.10×` `MUL_MAT` speedup in `HexaReel`).
2. **Hybrid 2-Pass Linear-Video + Dense-Audio Omni-Attention (`O(N)` Complexity, `O(1)` Streaming Scratch)**:
   - Replace quadratic Video↔Video attention in the edge student with **`videomodel`'s Exact 2-Pass Linear Attention** (Pass 1 accumulates additive global state `S_total, K_sum` costing **`~24 MB`** across 24 layers; Pass 2 computes exact bidirectional global video attention with `cos = 0.999955` vs. full sequence, eliminating `Chunk-AR`'s `+9.5` VBench drop and `2.745` seam spikes!).
   - Keep the tiny `414`-token **Audio + Text cross-modal bridge full exact attention**: cost is $O(N_{\text{vid}} \cdot (N_{\text{aud}} + N_{\text{txt}}))$ — **strictly linear in video duration $N_{\text{vid}}$** while preserving 100% dense audio-visual causal grounding (ADR protection)!
3. **Zero-Cost Static Weight Prescaling (`deep_prescale`) & Bounded Audio Vocoder**:
   - Bake `HexaReel`'s zero-runtime-op **`deep_prescale = 1/64`** offline into deep student blocks (`block_idx >= 14`) and `1/8` into text/audio projection bridges (plus proportional `adaln_proj` `shift` rescaling per [Subagent B](./subagent_b_feasibility.md#prop-07-edge-h3-npu-architecture-blueprint-architecture-analysis-only)), plus FP32-accumulated `RMSNorm` variance scaling, guaranteeing `max |x| < 180` (`x^2 < 32,400 < 65,504` FP16 ceiling) with **0 NaN overflows**.
   - Replace BigVGAN's unbounded `exp(alpha)/exp(beta)` `SnakeBeta` with a bounded-activation (`clamped-α Snake` or `SiLU`-gated anti-aliased `Conv1d`) edge audio decoder (`~80–120 MiB`), OR execute a compact FP32 CPU audio decoder (`< 0.15 GiB`, `< 0.8 s` for 5s 32 kHz stereo on ARMv9 big cores!).
4. **`0 Conv3d` Streaming Visual Decoder (`TAE-H3`) or `DWD` Pixel Head**:
   - Replace the `4.85 GiB` 36-layer ViT3D Visual VAE with a distilled **`TAE-H3` (`~30–45 MiB` FP16, `0 Conv3d`, `7/16` sparse Winograd + strip-fused 2D/factorized temporal `O(1)` streaming decoder** modeled directly on `HexaReel`'s `TAEW2.1`: `0 MiB` memory growth from `49f → 81f`, `58–71 dB` PSNR!) OR `PROP-03`'s final-step **`DWD`** head.
5. **Single Dynamic GGUF v2 (`Contract H3-Edge-C1`) + Mobile Telemetry Guardrails**:
   - Export all quantized/distilled checkpoints via a unified dynamic GGUF v2 graph (`ggml_gallocr` shared scratch `<= 750 MiB`, `Q4_1 + FWHT-32` at `5.0 bpw` + `AdaLN-MSVD` `r=32` = `~1.95 GiB` for a 3B student, `<= 256 MiB` Vulkan chunking + `subgroupShuffleXor` `FWHT-32` fallback for older Adreno GPUs, strict 3-stage sequential unload `keepDitLoaded=false` for `<= 9 GiB` devices), audited via **`/proc/meminfo MemAvailable` delta** (catching hidden `ION/DMA-BUF`) and **Wi-Fi ADB ABBA matched-temperature** runs.

### Expected Quantitative Delta (Analytical Target Envelope — Architecture Analysis)
- **Storage & Memory Footprint (`Edge-H3` 3B Student vs. Full MiniMax-H3 `132 GB` BF16)**:
  - Stage 1 (`Qwen3-VL-2B/4B Q4_K_M + MC-ARA`): **`~1.6–2.4 GiB`** (unloaded after Stage 1).
  - Stage 2 (`Edge-H3 3B` `Q4_1 + FWHT-32` + `AdaLN-MSVD`): **`~1.95 GiB`** weights + **`<= 750 MiB`** `ggml_gallocr` shared scratch (`O(1)` streaming `5s → 15s`, `9×` smaller workspace than `QNN-Static`!).
  - Stage 3 (`TAE-H3` `~40 MiB` + Edge Audio Decoder `~120 MiB`): **`< 0.4 GiB`** peak.
  - Total Disk Footprint: **`~3.7–4.5 GiB`** (`30×` smaller than full H3; fits `12 GB` flagship phones & `16 GB` NPU laptops under strict 3-stage lifecycle!).
- **Latency & Numerical Stability (Analytical Projection on Hexagon HTP v81 / `4-NFE` `480p 5s`)**:
  - `N % 32` HMX alignment + `2-Pass` linear-video / dense-audio hybrid: **`~2.1×` E2E NPU speedup** over unaligned attention, targeting **`~25–45 s` @ `4-NFE` `480p 5s` stereo** (`cfg=1.0` baked).
  - `deep_prescale` + bounded audio vocoder: **`0` FP16 NaN overflows** (vs. `100%` NaN failure without prescaling on deep blocks/SnakeBeta).
- **Quality (Target Distillation Retention)**: Target `>= 93%` of teacher `VBench-16` (`>= 80%` Total), `>= 55 dB` `TAE-H3` latent-to-pixel PSNR, and `< 25 ms` AV-sync via dense linear-complexity audio bridge.

### Plan 1 (5× RTX 4090) vs. Plan 2 (Unconstrained H100 Cluster) Split
- **Plan 1 (`5× RTX 4090` — Analysis & Proxy Verification Only, NO NPU Execution)**:
  - Author the complete `Edge-H3` architecture specification, `Contract H3-Edge-C1` GGUF v2 schema, and **GPU-side FP16 dynamic-range / `deep_prescale` + `N % 32` divisibility + `SnakeBeta` overflow audit scripts** directly against MiniMax-H3 activations on RTX 4090 (verifying *where* H3 blocks exceed `65,504` in FP16 and validating offline static `deep_prescale` equivalence to `0` error in PyTorch!).
- **Plan 2 (Unconstrained H100 Cluster — `32×–64× H100 80GB`)**:
  - Execute full **cross-architecture progressive distillation** from the 20.1B H3 teacher → 3B `Edge-H3` Hybrid Linear-Video / Dense-Audio student + `TAE-H3` (`0 Conv3d` Winograd decoder) + `Bounded-Snake` Edge Audio Decoder, export bit-exact `Q4_1 + FWHT-32` GGUF v2, and hand off to `HexaReel` Hexagon HTP v81 / Adreno Vulkan hardware profiling loops (`hexagon-sim`, ABBA Wi-Fi ADB).

### Required Code/Experiments & Minimal Falsification Test
- **Code/Experiments (Plan 1 Analysis & Guardrail Verification)**:
  - `docs/edge_h3_npu_blueprint.md` (planned spec; see also [05. Transfer Analysis](../05_videomodel_hexareel_transfer_analysis.md)): Full micro-architectural specification, `Contract H3-Edge-C1` GGUF KV schema, memory/bandwidth budget tables (`8 GB / 12 GB / 16 GB` edge tiers), and `QNN-Static` vs. Dynamic GGUF tradeoff proofs.
  - `scripts/audit_h3_fp16_range_and_alignment.py`: Analytical proxy script running on 1× RTX 4090 to profile per-block max activation magnitude `max(|x|)` and `max(x^2)` across all 50 H3 DiT blocks + 36 ViT3D VAE blocks + BigVGAN `SnakeBeta` layers, and verify zero-drift offline `deep_prescale` algebraic equivalence + `mod 32 / 128` tensor audit.
- **Minimal Falsification Test (`< 10 min` on 1× RTX 4090 — Pure Analytical Proxy, No NPU Needed)**:
  1. **FP16 Overflow & `deep_prescale` Equivalence Check**: Run 1 forward pass of H3 DiT + AudioVAE in FP32 vs. simulated FP16 accumulator clamping (`65,504`). **Falsified if** (a) zero blocks/layers ever approach FP16 overflow (`max(x^2) < 10,000` everywhere — meaning `deep_prescale` is unnecessary), OR (b) applying offline static `deep_prescale` to overflow-prone blocks changes FP32 outputs by `> 1e-4` rel-L2.
  2. **Linear-Video + Dense-Audio Complexity Audit**: Verify analytically and via PyTorch shape/FLOPs profiler that replacing Video↔Video $O(N_v^2)$ with 2-Pass Linear Attention while retaining exact `[Text, Audio] ↔ All` attention cuts `15s 768p` attention FLOPs by `>= 85%` and keeps peak intermediate state `< 50 MB`. **Falsified if** cross-modal dense bridge exceeds `15%` of total student attention FLOPs.

---

## Cross-Proposal Composition: Concrete End-to-End Target Stacks

| Target Hardware Profile | Active Proposal Stack | DiT / Peak VRAM | `768p 5s` Est. Latency | Key Quality / System Guarantee |
|---|---|---|---|---|
| **A. Lossless Teacher Baseline (`5× RTX 4090`, `1+4` Mode)** | `PROP-01` (`AdaLN-MSVD BF16` only) + `PROP-05` (51L 32B INT8 + Aligned Frames) + `PROP-06` (`1+4` Ulysses CP) | `10.1 GB/GPU` weights<br>`<= 18.5 GiB/GPU` peak | **`~75–95 s`** (`20 NFE` BF16; see [Subagent B `SYS` comms note](./subagent_b_feasibility.md#prop-06-pcie-14-stage-split-modality-balanced-ulysses-cp-elastic-gpu_pool--16-gb-blockswap)) | **Bit-exact BF16 teacher baseline** on 24GB GPUs; powers `PROP-02`/`03` trajectory generation & paired stats |
| **B. High-Fidelity 24 GB Workstation (`1× RTX 4090`)** | `PROP-01` (`MA-INT8-ConvRot` + `AdaLN-MSVD`) + `PROP-04` (`AP-VEDA-Sage` + `Dual-Spectrum`) + `PROP-05` (Unified Bridge) | `20.3 GB` DiT<br>`<= 23.2 GiB` peak | **`~110–145 s`** (`20 NFE`)<br>**`~32–44 s`** (`1+4` 5× 4090) | `< 0.5%` VBench-2.0 delta, `< 0.8 pp` ADR drop, `< 5 ms` AV-sync; lossless `FL2VA↔Ref2VA` hot-swap (`+0.31 GB`) |
| **C. Balanced Fast 24 GB (`1× / 5× RTX 4090`)** | `PROP-01` (`MA-INT8`) + `PROP-03` (`H3-OmniTurbo 8-NFE`) + `PROP-04` (`AP-VEDA-Sage`, **cache OFF**) + `PROP-06` | `20.3 GB` (1×) or<br>`<= 16 GiB/GPU` (`1+4`) | **`~65–85 s`** (`1× 4090`)<br>**`~18–25 s`** (`1+4` 5× 4090) | **`>= 92%` teacher motion (`Flow5`)**, improved ADR via AV-Contrastive surrogate, FP32 32 kHz stereo |
| **D. 16 GB Consumer PC (`RTX 5070 Ti / 4080` or `4090` 16GB Sim)** | `PROP-01` (`MA-W4A8-FWHT32` `g=128`) + `PROP-02` (`DF-QALoRA` merged `+0 MB`) + `PROP-03` (`4-NFE` + Tiled ViT3D VAE) + `PROP-04` (`AP-VEDA-Sage`, **cache OFF**) + `PROP-05` (`8B/4B MC-ARA` `3.8–5.2 GB`) + `PROP-06` (3-stage lifecycle) | `11.4–11.9 GB` DiT<br>**`<= 15.2 GiB` peak** | **`~35–55 s`** (`768p 5s`)<br>**`~15–22 s`** (`480p 5s`) | Zero OOM on `16 GB` VRAM; recovers `> 80%` PTQ W4A8 quality gap; FP32 `AudioVAE` strictly protected |
| **E. Unconstrained Cluster (`8× H100 80GB SXM`, Plan 2)** | Full-param `PROP-02` (`W4A4/NVFP4`) + `PROP-03` (768p `pi-Flow/rCM` + DWD) + `PROP-04` (Distilled `VEDA`/`SLA2-QAT`) + `PROP-06` (`CP8`/`TP2×CP4` NVLink + FP8 TE + FA3) | Fully resident across NVLink (zero offload) | **`~4–9 s`** (`4/8-NFE`)<br>**`~15–22 s`** (`20-NFE`) | Production-grade interactive throughput + trains `PROP-07` (`Edge-H3` 3B student) for future NPU deployment |
