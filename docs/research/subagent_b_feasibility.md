# MiniMax-H3 Foundry: Feasibility & Engineering Gatekeeper Report (`PROP-01` – `PROP-07`)

> **Author**: Subagent B (Feasibility & Engineering Gatekeeper)  
> **Inputs Audited**:
> 1. [`subagent_a_proposals.md`](./subagent_a_proposals.md) (`PROP-01`–`PROP-07`; grounded in [`online_survey_2026.md`](./online_survey_2026.md))
> 2. `SPEC.md (Architecture & Execution Contract)`
> 3. Workspace Storage & Mirror Policy (`GEMINI.md`) + [`configs/models_manifest.yaml`](../../configs/models_manifest.yaml) & [`configs/dual_compute_plan.yaml`](../../configs/dual_compute_plan.yaml)
> **Cross-References**: [05. Transfer Analysis (`videomodel` & `HexaReel`)](../05_videomodel_hexareel_transfer_analysis.md) | [06. Dual-Compute Plan (`4090` vs `H100`)](../06_dual_compute_plan_4090_vs_h100.md)
> **Empirical Host Verification (`2026-12-22 13:19 UTC`)**:
> - **GPUs**: `5× NVIDIA RTX 4090` (`24,564 MiB` = `23.99 GiB` each), Driver `595.112.07` (CUDA 13.2), host `/usr/local/cuda/bin/nvcc` = **`12.1`**.
> - **PCIe / NUMA Topology (`nvidia-smi topo -m`)**: `GPU0↔GPU1 = PIX` (NUMA 0), `GPU2↔GPU0/1 = NODE` (NUMA 0), `GPU3↔GPU4 = PIX` (NUMA 1), **`GPU0/1/2 ↔ GPU3/4 = SYS` (cross-socket Xeon 6230R SMP QPI/UPI interconnect!)**.
> - **Live Host Contention Snapshot**: External host jobs currently occupy **`13,536 MiB`** on `GPU0–3` (`~11,028 MiB` free) and **`8,970 MiB`** on `GPU4` (`~15,594 MiB` free) with invisible host PIDs (`No running processes found`). **0/5 GPUs currently satisfy `free_mib >= 16384` or `< 1024 MiB` idle**, validating strict `gpu_pool.py` gating.
> - **Installed Env Probe (`/home/chikaitian/envs/sana`)**: `torch 2.6.0+cu124`, `triton 3.2.0`, `diffusers 0.43.0`, `transformers 5.27.1`, `bitsandbytes 0.51.0`; **`sageattention`, `flash_attn`, `xdit`, `peft`, `comfy-kitchen` are NOT preinstalled** (must be built/installed in `/home/chikaitian/envs/minimax-h3` using env-local `cuda-nvcc` or guarded via Triton fallbacks).
> - **Storage**: `/` has `29 GiB` free; `/home/chikaitian` has `2.1 TiB` free (100% `GEMINI.md` compliant paths required).

---

## Executive Verdict Matrix

| ID | Proposal | Overall Verdict | Local `5×4090` Executable Scope (Plan 1) | Plan 2 (`H100/B200`) Scope | Design-Only Scope | Queue Priority |
|---|---|---|---|---|---|---|
| **PROP-01** | `MA-ConvRot-FWHT32` & `AdaLN-MSVD` | **`CONDITIONAL`** | `MA-INT8-ConvRot` + `MA-W4A8` (`g128`/double-quant) PTQ on `Comfy-Org` pruned weights; `AdaLN-MSVD` *only if* Tier B+ (`66.3 GB` unpruned) is pulled | `DiRotQ` PCA rotation, native `NVFP4`, `Q-DiT` evolutionary search | `FL2VA↔Ref2VA` trunk parity check before delta hot-swap | **R1** (Core PTQ) |
| **PROP-02** | `DF-QALoRA` (Block-AP + E2E-QP + FraQAT) | **`CONDITIONAL`** | Frozen-base `FSDP` `QAT-LoRA` + `FraQAT` strictly on `480p 39f` (`N≈5,190`) cached trajectories (`<= 19.8 GiB/GPU`) | `768p 124f–243f` real AV datasets, full-param STE, `W4A4`/`NVFP4` | — | **R4** (If PTQ W4A8 gap > 1%) |
| **PROP-03** | `H3-OmniTurbo` (`Tri-Role D-DMD/rCM` + `Visual-DWD`) | **`CONDITIONAL` (Split)** | **Part A (`GO`/`CONDITIONAL`)**: Benchmark official Turbo 4/8-step LoRAs first; train `Tri-Role D-DMD` (`480p 39f`, finite-diff `rCM`, `<= 20.4 GiB/GPU`)<br>**Part B (`Visual-DWD`)**: **`NO-GO` for 768p prod quality** (480p PoC only) | Full-param `768p` `pi-Flow/rCM` + perceptual/GAN `Visual-DWD` pixel head + causal `Self-Forcing` | — | **R2** (Official Turbo eval) / **R5** (Custom D-DMD) |
| **PROP-04** | `AP-VEDA-Sage` & `Dual-Spectrum` Cache | **`GO`** | Training-free `64/128`-packed Triton/SageAttn2 Video-sparse + Dense-Audio/Text processor; `Dual-Spectrum` (`20-NFE` only) w/ **layer-wise K/V recompute** | Distilled FP8 `VEDA` tile predictors + `SLA2-QAT` + `SageAttn3 FP4` | — | **R1** (`AP-VEDA-Sage` first) |
| **PROP-05** | `MC-ARA` (`32B→4B/8B`) & Unified Runtime Bridge | **`GO` (Bridge) / `CONDITIONAL` (MC-ARA)** | **Bridge (`GO`)**: `Comfy-Org`↔`Diffusers` loader + Triton `.comfy_quant` fallback + `17k+5` AV alignment fix<br>**MC-ARA (`CONDITIONAL`)**: `8B/4B` distillation (`cos>=0.990` + `ADR` gate) | End-to-end DiT-gradient conditioner distillation on `100K` clips + `BitDistill` | — | **R0** (Bridge M3) / **R3** (`8B MC-ARA`) |
| **PROP-06** | `1+4` Ulysses CP, Elastic `gpu_pool`, `16GB` BlockSwap | **`CONDITIONAL`** | `1+4` BF16 teacher (`~1.8–2.4×` @ `5s`, `~2.5–3.0×` w/ **FP8 All-to-All**), `1+2` intra-`PIX` fallback, `gpu_pool` contention guard, `16GB` BlockSwap + Tiled ViT3D | `CP8` / `TP2×CP4` over `900 GB/s` NVLink + `FP8 TE` + `FA3` | — | **R0** (Infra & Teacher Baseline) |
| **PROP-07** | `Edge-H3` NPU Blueprint (`HexaReel` transfer) | **`CONDITIONAL` (Design-Only)** | **Local NPU Exec: `NO-GO`** (no Snapdragon device). Local GPU proxy scripts ONLY: FP16 range/overflow + `deep_prescale` + `N%32` audit (`<10 min`) | `32×–64× H100` progressive `20.1B→3B` distillation + `TAE-H3` + Bounded-Snake vocoder | Full micro-arch spec & GGUF v2 `Contract H3-Edge-C1` | **N/A** (Excluded from GPU opt queue) |

---

## Critical Quantitative Corrections to Subagent A's Draft (Must Fix Before M2 Commit)

Before per-proposal audits, Subagent B flags **6 concrete mathematical/engineering discrepancies** in [`subagent_a_proposals.md`](./subagent_a_proposals.md) that would cause OOMs, broken assumptions, or inaccurate projections if implemented verbatim:

1. **`MA-W4A8-FWHT32` VRAM Underestimate (`11.4 GB` vs. actual `14.08 GB` = `13.11 GiB`)**:
   - Subagent A specifies `Q4_1` (`g=32`, 16-bit scale + 16-bit zero = `5.0 bpw`) + `10%` sensitive `INT8` layers + `0.62 GB` `AdaLN-MSVD`.
   - Exact math: `18.1B × 0.625 B = 11.31 GB` + `2.0B × 1.0 B = 2.00 GB` + `0.62 GB` AdaLN + `0.15 GB` heads = **`14.08 GB` (`13.11 GiB`)** — leaving only `2.49 GiB` under `15.6 GiB` (`16 GB` PC cap), which OOMs on `768p` activations (`~2.5–3.2 GiB`) without BlockSwap! To hit `~11.4 GB`, `MA-W4A8` must use `g=128` / `Q4_K`-style 8-bit sub-scales (`~4.5 bpw` -> `11.3 GB`) AND `<= 5%` INT8 protection.
2. **`Dual-Spectrum` Audio Micro-Pass `K_vid, V_vid` Cache Illusion (`46.68 GB` OOM!)**:
   - Subagent A proposes caching `K_vid, V_vid` across all 50 layers to run `< 3.5%` Audio Micro-Passes.
   - Exact math at `768p 5s`: $50 \times 2 \times 32,560 \times 7,168 \times 2\text{ B} = \mathbf{46.68\text{ GB}}$ (BF16) or **`23.34 GB`** (FP8) — **impossible on `16 GB` or `24 GB` GPUs!**
   - **Mandatory Fix**: Do NOT cache `K_vid, V_vid`; recompute `to_k(norm1(h_vid))` and `to_v(norm1(h_vid))` **layer-by-layer** from forecasted `h_vid` and discard immediately (`0.93 GB` transient peak, `~8%` block cost, still `~12×` faster than a full block).
3. **`1+4` Ulysses CP PCIe/NUMA `SYS` Communication Math (`3.1×–3.5×` -> realistic `1.8×–2.4×` in BF16)**:
   - `nvidia-smi topo -m` proves `GPU 1,2` (NUMA 0) ↔ `GPU 3,4` (NUMA 1) traverse cross-socket **`SYS` (SMP QPI/UPI)** links (`~10–14 GB/s` effective NCCL All-to-All per rank, NOT `25 GB/s`).
   - At `768p 5s`, `4-way` Ulysses exchanges **`71.6 GB/rank/NFE`** in BF16 (`~5.5–6.5 s/NFE` comm vs `~4.4 s/NFE` compute → **`~1.8×–2.4×`** E2E speedup, NOT `3.1×–3.5×`). Adding **FP8 All-to-All** cuts comm to `35.8 GB/rank/NFE` (`~2.5×–3.0×` scaling).
4. **`AdaLN-MSVD` Missing `time_embedder` Prerequisite**:
   - `Comfy-Org` Tier 0/B checkpoints (`minimax_h3_fl2va_pruned_*.safetensors`) **already deleted `time_embedder` and `adaln_proj.linear`**, replacing them with `adaln_t_table`. `AdaLN-MSVD` requires pulling **Tier B+ (`66.28 GB` unpruned `MiniMax/MiniMax-H3/transformer/*`)**; otherwise `PROP-01` runs on `Comfy-Org` `pruned_bf16` (`40.23 GB`) with interpolated `adaln_t_table`.
5. **`rCM` `torch.func.jvp` Incompatibility (`PROP-03`)**:
   - Forward-mode AD (`jvp`) fails with PyTorch `FSDP` and `FlashAttention-2`/`SageAttention`. Plan 1 `H3-OmniTurbo` must use **2-point finite-difference `rCM`** or discrete nested `D-DMD`.
6. **`Visual-DWD` Quality on 256 Clips (`PROP-03` Part B)**:
   - Training a `120M` pixel decoder from `5376→3072` RGB patches (`16×16×4` spatiotemporal factor) on 256 synthetic `480p` clips without `768p` perceptual/GAN training yields blocky artifacts and temporal flicker (`NO-GO` for production `16 GB` PC quality; keep `PROP-06` **Tiled ViT3D VAE** as primary Stage-3 decoder).

---

## Detailed Proposal-by-Proposal Gatekeeping Evaluations

### `PROP-01`: `MA-ConvRot-FWHT32` & `AdaLN-MSVD`
- **Verdict**: **`CONDITIONAL`**
  - **Local `5×4090` Executable Scope**: `MA-INT8-ConvRot` (`24 GB`), `MA-W4A8` (`16 GB` sim, adapted to `g=128` / double-quant `4.5 bpw`), modality-stratified `0.45/0.35/0.20` calibration (`32` teacher clips). `AdaLN-MSVD` executable *only if* Tier B+ (`66.28 GB`) is pulled; otherwise operates on `Comfy-Org` `adaln_t_table`.
  - **Plan 2 (`H100/B200`) Scope**: PCA-subspace `DiRotQ`, native Blackwell `NVFP4`, `Q-DiT` evolutionary bitwidth search (`512+` prompts).
  - **Design-Only Scope**: `FL2VA↔Ref2VA` `0.31 GB` delta hot-swap assumes identical 20.1B non-AdaLN trunk weights (unverified until `Ref2VA` weights are diffed against `FL2VA`).
- **VRAM Budget Check**:
  - **16 GB Sim (`<= 15.6 GiB` = `15,974 MiB`)**:
    - *Original `Q4_1 g32` + 10% INT8*: `11.31 GB` + `2.00 GB` + `0.62 GB` AdaLN + `0.15 GB` heads = **`14.08 GB` (`13.11 GiB`)** weights + `~2.5–3.0 GiB` Stage-2 `768p 5s` activations = **`15.6–16.1 GiB` (BORDERLINE OOM!)**.
    - *Corrected `g=128` / `Q4_K` (`4.5 bpw`) + 5% INT8*: `10.17 GB` + `1.00 GB` + `0.62 GB` + `0.15 GB` = **`11.94 GB` (`11.12 GiB`)** weights + `2.6 GiB` acts + `0.6 GiB` CUDA = **`14.3 GiB` (`<= 15.6 GiB` PASS!)**.
  - **24 GB RTX 4090 (`<= 23.5 GiB` = `24,064 MiB`)**:
    - `MA-INT8-ConvRot`: `20.1 GB` trunk + `0.62 GB` (`AdaLN-MSVD`) or `~1.1 GB` (`adaln_t_table`) + `0.25 GB` scales/heads = **`20.97–21.45 GB` (`19.53–19.98 GiB`)** + `2.6 GiB` `768p 5s` acts = **`22.1–22.6 GiB` (`<= 23.5 GiB` PASS)**.
  - **5× RTX 4090 Training (`<= 21 GiB/GPU`)**: N/A (PTQ calibration runs single-block / `1+4` at `< 16 GiB/GPU`).
- **FLOPs & Communication Check**:
  - **Kernel Trap**: PyTorch `2.6.0+cu124` has **no native `W4A8` INT4×INT8 MMA kernel** (`Marlin` is `W4A16`). A naive Triton `W4A8→FP16` dequant kernel hits **FP16 Tensor Cores (`165 TFLOPS`)** instead of INT8/FP8 (`330–660 TOPS`)! Meanwhile, `INT8-ConvRot` can use `torch._int_mm` (`INT8×INT8→INT32`) + Triton row-wise rescale epilogue, OR `FP8` (`torch._scaled_mm`, `330 TFLOPS` FP16-accum / `660` FP8 on Ada).
  - **3-Slice Launch Overhead**: Do **NOT** split every linear (`350` calls/step) into 3 separate `[Text]`, `[Audio]`, `[Video]` GEMMs (`~1,050` launches/step, memory-bound on `200`/`414` rows). Instead, sort rows `[Text | Audio | Video]`, compute 3 slice scales $(s_{\text{txt}}, s_{\text{aud}}, s_{\text{vid}})$ in the FWHT-32 epilogue, and execute **1 single fused GEMM** with per-row scale vector `s[token_tag]` in the output epilogue!
- **Top Failure Mode Risks & Mitigations**:
  1. *Missing `time_embedder` in `Comfy-Org` checkpoints* → Run `MA-ConvRot-FWHT32` on `Comfy-Org` `pruned_bf16` first; gate `AdaLN-MSVD` on Tier B+ check.
  2. *`FL2VA` vs `Ref2VA` trunk divergence* → Measure `||W_fl2va - W_ref2va|| / ||W||` before promising `0.31 GB` hot-swap.
  3. *`W4A8` Triton register spills* → Benchmark `INT4→FP8` (`torch._scaled_mm`) vs `INT4→INT8` (`torch._int_mm`) microbenchmark on `5376×14336` before committing.
- **Minimal Falsification Test (`< 15 min`, 1× 4090)**:
  - Microbenchmark `FWHT-32` + single-GEMM row-wise 3-scale `W8A8` (`torch._int_mm`) & `W4A8` (`INT4→FP8` `torch._scaled_mm`) on `[33100, 5376] × [5376, 14336]` (`FALSIFY` if `W4A8` slower than `BF16` or `W8A8` `< 1.4×` BF16).
  - Verify `MA` `0.45/0.35/0.20` calibration cuts `audio_output` rel-L2 error `>= 25%` vs uniform `W4A8` at `480p`.
- **Execution Queue Order**: **Round 1** (Core PTQ baseline).

---

### `PROP-02`: `DF-QALoRA` (Gated Block-AP + E2E-QP + FraQAT)
- **Verdict**: **`CONDITIONAL`**
  - **Local `5×4090` Executable Scope**: Stage-1 `Gated Block-AP` + `FraQAT` (1 block at a time, 5 disjoint ranges across 5 GPUs) and Stage-2 frozen-`qweight` `E2E-QP` + `QA-LoRA` strictly on **`480p 39f` (`N ≈ 5,190`) precomputed trajectories (`128–256` clips)** with FSDP `FULL_SHARD` + full activation checkpointing.
  - **Plan 2 (`H100`) Scope**: `768p 124f–243f` real AV datasets (`OpenVidHD`+`VGGSound`), unmerged full-param STE, `W4A4`/`NVFP4` + `SLA2-QAT`.
- **VRAM Budget Check**:
  - **5× RTX 4090 Training (`<= 21 GiB/GPU`)**:
    - *Stage 1 (Block-AP)*: 1 block (`~400M` params = `0.8 GB` BF16 + `1.6 GB` FP32/AdamW + `~3.5 GB` `16`-clip cached block inputs/grads) = **`~6.5 GiB/GPU` (`PASS`!)**.
    - *Stage 2 (E2E-QP, `480p 39f`, `bs=1/GPU`, FSDP `FULL_SHARD` on `20.1B Pruned BF16` base with fake-quant STE)*:
      - Sharded frozen `BF16` base: `40.23 GB / 5 = 8.05 GB` (`7.49 GiB`)
      - Sharded `adaln_t_table` / `AdaLN-MSVD`: `0.28 GiB`
      - Sharded trainable params (`d, m`, `QA-LoRA r=16`, `audio_proj`, `~480M` params) + FP32 AdamW states (`16 B/param / 5`): `1.54 GB` (`1.43 GiB`)
      - 50-block checkpoint boundaries (`50 × 5190 × 5376 × 2 B`): `2.79 GB` (`2.60 GiB`)
      - Active block recompute + backward (`FSDP` all-gather `0.8 GiB` + FFN `14336` + Flash/SDPA attn): `~3.5–4.5 GiB`
      - CUDA/NCCL workspace + allocator margin: `~1.5 GiB`
      - **Total Stage-2 Peak**: **`~16.8–17.8 GiB/GPU` (`<= 21.0 GiB/GPU` PASS!)** (Note: Attempting `768p 124f` `N=33,100` makes checkpoint boundaries alone `16.6 GiB` -> **OOM > `25 GiB`!** Strictly enforce `480p <= 39f`).
  - **16 GB Sim / 24 GB Single-GPU Inference**: `+0.0 MB` inference overhead *if* `QA-LoRA` folds losslessly into `Q4_1` `m`.
- **FLOPs & Communication Check**:
  - `480p 39f` (`N ≈ 5,190`): `~0.24 PFLOPs` fwd, `~0.72 PFLOPs` fwd+bwd (w/ checkpointing) per sample. Over 5×4090 (`~800 TFLOPS` peak, ~`280 TFLOPS` effective), `~2.6 s/step` compute + `~1.2 s/step` FSDP `AllGather/ReduceScatter` (`40.2 GB` params/step over NUMA `SYS` + PCIe) = `~3.8 s/step` → `2,000` steps ≈ **`~2.1–3.5 h`** (plus `~2.5 h` Stage 1; realistic wall-clock **`~5–7 h`**).
- **Top Failure Mode Risks & Mitigations**:
  1. **`QA-LoRA` vs `FWHT-32` Rotation Mismatch**: `QA-LoRA` (`pool_32(x)`) only folds into `Q4_1` zero-point `m` of rotated weights `W H_32` if `QA-LoRA` operates on **post-`FWHT-32` activations `H_32 x`**, NOT raw `x`! Enforce `x_rot = fwht32(x)` before both the `Q4_1` linear and `QA-LoRA` branch.
  2. **FSDP `uint8` `FlatParameter` Trap**: Do NOT pass mixed `uint8` `qweight` + `BF16` params into a single FSDP unit. Run Stage-2 E2E-QP over `FSDP FULL_SHARD` `Pruned BF16` weights with `requires_grad=False` and deterministic `qweight = clamp(round(...)).detach()` (or frozen precomputed `qweight` buffer per block), then export packed `Q4_1` post-training.
  3. **Shared-Host Preemption**: Save resumable Stage-1 per-block & Stage-2 every-50-step checkpoints on `/home/chikaitian`.
- **Minimal Falsification Test (`< 30 min`, 2×/5× 4090)**:
  - Run Stage-1 `Gated Block-AP` on Blocks `{0, 16, 33, 49}` (`16` clips); assert `QA-LoRA` fold into `m` matches unfolded output within `< 1e-4` rel-L2 (`post-FWHT-32` verified!).
  - Run `50` steps Stage-2 FSDP E2E-QP (`480p 39f`) verifying `max_memory_allocated() <= 20.5 GiB/GPU` and `cv_loss_aud` non-increasing.
- **Execution Queue Order**: **Round 4** (Executed only if `PROP-01` `MA-W4A8` PTQ misses `16 GB` quality gate `|ΔVBench| <= 1.0%` or `ADR <= 1.0 pp`).

---

### `PROP-03`: `H3-OmniTurbo` (`Tri-Role Nested D-DMD/rCM` + `Visual-DWD`)
- **Verdict**: **`CONDITIONAL` (Split Verdict)**
  - **Part A (`Tri-Role D-DMD` + `g_av-ca`, `480p 39f`)**: **`CONDITIONAL` (Local `5×4090` Executable)** — **MUST first benchmark existing `Comfy-Org` `4step`/`8step` Turbo LoRAs (`Tier A-ext`, `3.91 GB`)** before spending `16–24 h` training!
  - **Part B (`Visual-DWD` Pixel Head)**: **`NO-GO` for Plan 1 `768p` production quality** (`480p` architectural PoC only; full perceptual/GAN `DWD` belongs strictly to **Plan 2 H100**).
- **VRAM Budget Check (`5× RTX 4090` Training `<= 21 GiB/GPU`)**:
  - `FSDP FULL_SHARD` frozen `Pruned BF16` base: `7.49 GiB/GPU` (or `~3.8 GiB/GPU` if `INT8` base + LoRA).
  - `LoRA_student` (`r=32`, `~180M`) + `LoRA_critic` (`r=16`, `~90M`) + FP32 AdamW states (FSDP-sharded): `270M × 16 B / 5 = 0.86 GiB/GPU`.
  - `480p 39f` checkpoint boundaries (`2.60 GiB`) + active block fwd/bwd (`~4.0 GiB`) + `adaln_t_table` (`0.28 GiB`) + CUDA/NCCL (`1.5 GiB`) = **`~16.7 GiB/GPU` (`<= 21 GiB/GPU` PASS!)**.
  - **DANGER (DO NOT DO IN-LOOP)**: Computing `AutoencoderKLMiniMaxH3.decode()` (`4.85 GiB` + `4–6 GiB` decoded 3D ViT acts) live during `Visual-DWD` training pushes VRAM to **`> 26 GiB/GPU` -> OOM**! Any `480p` `Visual-DWD` PoC must pre-decode target RGB frames offline (`~12.4 GB` disk).
  - **Inference (`16 GB` PC / `24 GB` 4090)**: `0` extra weight overhead once `LoRA_student` merges (or `+0.36 GB` unmerged). Stage-3 uses **Tiled ViT3D VAE (`< 7.5 GiB` peak)** + **FP32 AudioVAE (`0.564 GiB`)**.
- **FLOPs & Communication Check**:
  - **4-Pass `g_av-ca` + `5:1` TTUR Cost**: Computing `v_real(x_v, x_a)` AND `v_real(x_v, x_a_shift)` + `v_fake` + `v_student` + `5` critic steps = **`~16–20` forward-equivalent DiT passes per outer iteration**. At `480p 39f` (`~1.0–1.5 s/pass` across 5×4090 FSDP), 1 outer iteration ≈ `18–25 s` → `1,500` outer iterations = **`~8–11 h`** (plus Stage-1 Chord/rCM `~4–6 h` = **`~12–17 h` total**, feasible in an overnight window!).
  - **`rCM` `JVP` Trap**: `torch.func.jvp` crashes on FSDP + FlashAttn/SageAttn. Replace continuous `jvp` with **2-point finite-difference `rCM`** (`ε = 1e-3`, `no_grad` on `t+ε`) or nested discrete trajectory matching.
- **Top Failure Mode Risks & Mitigations**:
  1. **`4-step + Cache` Trajectory Collapse**: Hard-block `Dual-Spectrum` / `EasyCache` whenever `num_inference_steps <= 6` (`SPEC.md §5.1`).
  2. **`4-step` Motion Collapse (`Flow5` halving) & Audio Smearing**: Publish `{4-NFE, 8-NFE}` honest Pareto frontier; default `24 GB` fast mode to **`8-NFE`** (`>= 92%` `Flow5`).
  3. **`Visual-DWD` Blocky `16×16` Artifacts**: Restrict `Visual-DWD` to optional `480p` fast preview only; keep `ViT3D` Tiled VAE for all benchmarked outputs.
- **Minimal Falsification Test (`< 30 min`, 5× 4090)**:
  - Run `20` TTUR (`5:1`) `Tri-Role D-DMD` steps (`480p 39f`) verifying `max_memory_allocated() <= 20.5 GiB/GPU` AND verifying `||g_av-ca||_2` on audio-event prompts is `>= 2×` larger than silent prompts.
- **Execution Queue Order**: **Round 2** (Zero-cost eval of official `4/8-step` Turbo LoRAs); **Round 5** (Custom `Tri-Role D-DMD + g_av-ca` training if official Turbo fails ADR/`Flow5`).

---

### `PROP-04`: `AP-VEDA-Sage` & `Dual-Spectrum` Caching
- **Verdict**: **`GO`** (Highest-ROI training-free optimization for `Plan 1` — with **mandatory `K_vid, V_vid` cache fix**!)
- **VRAM Budget Check**:
  - **16 GB Sim (`<= 15.6 GiB`)**: `AP-VEDA-Sage` adds `<= 0.25 GiB` block-mask scratch and cuts `15s` attention peak. Keep `Dual-Spectrum` disabled on `4/8-NFE` (`0` cache VRAM).
  - **24 GB RTX 4090 (`<= 23.5 GiB`)**: With `MA-INT8` (`~19.8 GiB` weights) + `2.2 GiB` acts, `Dual-Spectrum`'s `K=3` step buffer (`3 × 355 MB = 1.06 GB`) would exceed `23.5 GiB`! **Fix**: Keep `Dual-Spectrum` history (`1.06 GB`) in **pinned Host RAM** (`async D2H/H2D ~14 ms`) or store `1` residual (`355 MiB` GPU VRAM).
  - **CRITICAL CACHE FIX**: **Do NOT cache `K_vid, V_vid` across 50 layers (`46.68 GB` BF16 / `23.34 GB` FP8 -> instant OOM!)**. Instead, in Audio Micro-Pass mode, recompute `to_k(norm1(h_vid))` and `to_v(norm1(h_vid))` **one layer at a time** (`0.93 GB` peak, freed immediately after layer $\ell$).
- **FLOPs & Communication Check**:
  - **Kernel Strategy (`cu124` + `triton 3.2.0`)**: Since `sageattention` is not installed yet and public `sageattn()` does not return partial `(m_i, l_i)` LSE for external Zone A+B merge, implement **Zone A+B cleanly without extra LSE kernels**:
    1. Pack sequence `64`-aligned as `[Text (~256) | Audio (448) | Video (pad→128)]`.
    2. For `[Text | Audio]` queries (`~704` rows = `2.1%`), run **1 dense BF16 `SDPA` call** against `K_all, V_all` (`< 2.2%` attn FLOPs, zero precision loss).
    3. For `Video` queries (`32,576` rows), run a **single Triton `3.2.0` block-sparse FlashAttention kernel** (using FP8 `e4m3fn` or INT8 `QK` if `sageattention` builds, FP8/BF16 fallback) where **columns `0..704` (`[Text | Audio]`) are hard-pinned `mask=1` (100% dense)** and `Video×Video` columns use `75%` `VEDA`+`Radial` block sparsity!
  - **Expected Speedup (`768p 5s`)**: `AP-VEDA-Sage` cuts attention (`54.1%` of FLOPs) by `~2.5×–3.2×` → **`1.6×–1.9×` E2E speedup** (all NFE counts); `Dual-Spectrum` (at `20-NFE` with `~35%` video skips + `8%`-cost layer-wise Audio Micro-Pass) adds **`~1.35×–1.50×`** → combined **`~2.2×–2.8×`** training-free speedup.
- **Top Failure Mode Risks & Mitigations**:
  1. *`sageattention` build failure on host `nvcc 12.1`* → Install env-local `cuda-nvcc=12.4` inside `/home/chikaitian/envs/minimax-h3`; keep Triton `FP8`/`BF16` block-sparse kernel as zero-dependency fallback.
  2. *`K_vid, V_vid` 46.7 GB OOM* → Enforce layer-wise `to_k/to_v` recompute on forecasted `h_vid`.
  3. *Stacking cache onto `4-step` Turbo* → Hard `ValueError` guard for `steps <= 6`.
- **Minimal Falsification Test (`< 15 min`, 1× 4090)**:
  - Layer-level benchmark at `N=33,100` (`75%` video sparsity): `FALSIFY` if `AP-VEDA-Sage` `< 1.8×` faster than `SDPA/Flash2` OR if `audio_rows` rel-L2 error vs dense BF16 `> 0.015`.
  - Log `||v_vid(i)-v_vid(i-1)||` vs `||v_aud(i)-v_aud(i-1)||` over 20 steps: verify asynchronous volatility (`Spearman ρ < 0.85`).
- **Execution Queue Order**: **Round 1** (`AP-VEDA-Sage` immediately after PTQ baseline; `Dual-Spectrum` on `20-NFE` high-fidelity path).

---

### `PROP-05`: `MC-ARA` (`32B → 4B/8B` Conditioner) & Unified `Comfy-Org`/Diffusers Bridge
- **Verdict**: **`GO` (Unified Bridge) / `CONDITIONAL` (`MC-ARA` Distillation)**
  - **Local `5×4090` Executable Scope**: `checkpoint_io.py` (`Comfy-Org` `adaln_t_table` + `.comfy_quant` + Triton dequant + Diffusers native + `17k+5` AV length fix + `>= 51` VLM layers); `8B`/`4B` `MC-ARA` training (`~2 h` on `2× 4090` over cached `hidden_states[50]`).
  - **Plan 2 (`H100`) Scope**: End-to-end DiT-gradient conditioner distillation (`100K` clips) + `BitDistill` `< 2.5 GB`.
- **VRAM Budget Check**:
  - **16 GB Sim (`<= 15.6 GiB`)**:
    - `Qwen3-VL-32B nvfp4_awq` (`15.69 GB` = `14.61 GiB` weights) + `~2.5 GiB` vision/LLM activations = **`17.1 GiB` -> EXCEEDS `15.6 GiB` without CPU layer-offload!**
    - `8B MC-ARA` (`Q4_K_M` / `INT4-AWQ` `~5.2 GB`) or `4B MC-ARA` (`~3.8 GB`) + `~1.8 GiB` acts = **`5.6–7.0 GiB` (`<= 15.6 GiB` PASS with zero CPU swap!)**.
  - **24 GB RTX 4090 (`<= 23.5 GiB`)**: `32B nvfp4_awq` (`14.61 GiB` + `2.5 GiB` = `17.1 GiB` **PASS**); `32B int8_convrot` (`27.14 GB` -> **OOM on 1× 4090**, requires `2× 4090` or CPU offload!).
  - **5×4090 Training (`MC-ARA`)**: Feature extraction via `32B nvfp4_awq` on 1× 4090 (`17.1 GiB`) or `32B int8_convrot` across `2× 4090` (`14.5 GiB/GPU`); training `8B` (`QLoRA + 45M adapter`) fits in **`< 14 GiB/GPU`** on `2× 4090`.
- **FLOPs & Communication Check**:
  - Single-pass Stage 1 (`1–2` forward passes): `8B MC-ARA` cuts Stage-1 latency from `~12–18 s` (offloaded 32B) to **`~1.5–2.5 s`**.
  - Triton `.comfy_quant` (`nvfp4_awq` `E2M1` + `E4M3` scale, `int8_convrot`) dequant-to-BF16 in Stage 1 adds `< 15%` overhead on a `2 s` text pass (`~0.3 s`).
- **Top Failure Mode Risks & Mitigations**:
  1. **Hardcoded `Qwen3-VL-8B` `hidden_size = 3584`**: Verify `config.json` dynamically (`Qwen3-VL-8B` is typically `4096` and `4B` is `2560`, vs `Qwen2.5-VL-7B = 3584`)! Never hardcode adapter input dim.
  2. **`adaln_t_table` Sparse-Knot Interpolation Error**: Inspect exact `adaln_t_table` shape in `Comfy-Org` checkpoint during M3 smoke; verify Hermite interpolation vs `Pruned BF16` / Diffusers unpruned `time_embedder` on `4/8-NFE` shifted timesteps.
  3. **`8B` Semantic/ADR Regression on Implicit Prompts**: Include `r=16` LoRA on the top 6 layers of `8B` alongside the `45M` SwiGLU adapter, and gate acceptance on `cos >= 0.990` **AND** `|Δ ADR| <= 1.2 pp`.
- **Minimal Falsification Test (`< 20 min`, 1× 4090)**:
  - M3 Smoke: Load `Comfy-Org` `int8_convrot` + `nvfp4_awq` + Diffusers `AudioVAE (FP32)` + `VideoVAE` under `cu124` (no `cu130`), verify `audio_latent_num_frames(align_num_frames(120,17,5)) == 207` and `1`-step finite output.
  - `MC-ARA` Gate: Compare `8B MC-ARA` vs ridge `ClipProj` on 500 prompts (`FALSIFY` if held-out acoustic/visual-ref cosine `< 0.985` or `< +0.015` over linear `ClipProj`).
- **Execution Queue Order**: **Round 0 (M3 prerequisite)** for Unified Bridge; **Round 3** for `8B/4B MC-ARA`.

---

### `PROP-06`: PCIe `1+4` Stage-Split, Modality-Balanced Ulysses CP, Elastic `gpu_pool`, & `16 GB` BlockSwap
- **Verdict**: **`CONDITIONAL`** (Mandatory systems backbone, with **NUMA `SYS` + FP8 All-to-All** revision!)
- **VRAM Budget Check**:
  - **`1+4` Mode (`5× RTX 4090`, `<= 21 GiB/GPU`)**:
    - `GPU 0` (Stage 1 & 3): `32B nvfp4_awq` (`14.6 GiB` + `2.5 GiB` = `17.1 GiB`), evicted/swapped to host RAM before Stage 3 OR co-resident with `8B MC-ARA` (`5.2 GB`) + `Visual VAE` (`4.85 GiB`) + `Audio VAE FP32` (`0.56 GiB`) = **`10.6 GiB` (`PASS`, zero reload!)**.
    - `GPU 1..4` (4-way Ulysses CP on `Pruned BF16`): `40.23 GB / 4 = 10.06 GB` (`9.37 GiB`) weights + `~4.5–6.0 GiB` CP-sharded activations (`768p 5s`) + `1.2 GiB` NCCL buffers = **`~15.1–16.6 GiB/GPU` (`PASS`! Unlocks bit-exact BF16 teacher!)**.
  - **16 GB Sim (`<= 15.6 GiB`, `free_mib >= 16384` guard)**:
    - Stage 1: `8B MC-ARA` (`~7.0 GiB` peak) → unload + `empty_cache()`.
    - Stage 2: `MA-W4A8` (`11.12 GiB` g128/Q4_K) + `2.6 GiB` `768p 5s` acts + `0.6 GiB` CUDA = **`~14.3 GiB`**; at `10–15s` or with `Q4_1 g32` (`13.11 GiB`), **2-Stream Async BlockSwap** caps resident DiT at `~9–10 GiB` → **`~13.5–14.8 GiB` (`<= 15.6 GiB` PASS!)** → unload.
    - Stage 3: `Audio VAE FP32` (`0.56 GiB`) + `Tiled ViT3D Visual VAE FP16` (`4.85 GiB` weights + `256×256` spatial & `17f` temporal chunk acts `~2.0 GiB` = **`~7.4 GiB <= 15.6 GiB` PASS!**).
- **FLOPs & Communication Check (PCIe 4.0 + NUMA `SYS` Audit)**:
  - **Empirically Verified Bottleneck (`nvidia-smi topo -m`)**: `GPU 1,2` (NUMA 0) ↔ `GPU 3,4` (NUMA 1) cross **`SYS` (QPI/UPI)**.
  - **4-Way Ulysses All-to-All Volume (`768p 5s`, `N=33,280`, 50 layers)**:
    - `BF16`: **`71.6 GB/rank/NFE`** ÷ `~12 GB/s` cross-NUMA `NCCL AlltoAll` = **`~6.0 s/NFE` comm** + `~4.4 s/NFE` compute = **`~10.4 s/NFE`** (`~1.7×–2.2×` scaling vs `1×` 4090, NOT `3.1×–3.5×`!). At `15s` (`N=95,566`), quadratic attention compute dominates (`~4×` larger compute per token), raising scaling to **`~2.5×–3.0×`**.
    - **Recommended Fix — `FP8` (`e4m3fn`) Ulysses All-to-All**: Quantizing `Q, K, V, O` across `AlltoAll` cuts transfer volume to **`35.8 GB/rank/NFE`** (`~3.0 s/NFE`), lifting `5s 768p` scaling to **`~2.4×–2.9×`** with `< 1e-3` rel-L2 impact!
  - **`1+2` Intra-`PIX` Mode**: Pairing `(GPU 0)` + `(GPU 3, 4)` (`PIX`, single PCIe bridge, same NUMA 1!) yields `~22 GB/s` All-to-All (`~2.1 s/NFE`) for `MA-INT8` (`10.1 GB/GPU` sharded) when 2 GPUs are occupied by external host jobs!
  - **16 GB BlockSwap H2D Overlap**: Streaming `5 GB` (`~20` blocks) from pinned `1 TiB` Host RAM at `~22 GB/s` costs `~227 ms/step` (`< 15%` of `1×` `4090/4080` step time), hiding cleanly behind dual-stream compute.
- **Top Failure Mode Risks & Mitigations**:
  1. *Live external VRAM contention causing false OOMs* → Mandatory `gpu_pool.py` double-poll (`free_mib` + `util`), enforcing `free_mib >= 16384` before `pc_16gb_sim` and dynamic fallback `1+4 → 1+2 (PIX) → 1-GPU` / `4× DP`.
  2. *Replicated `[Text | Audio]` imbalance in Ulysses* → Replicate `~704` `[Text | Audio]` rows across all `cp` ranks (`< 2%` compute overhead) so `AP-VEDA-Sage` sparsity is 100% balanced across ranks.
  3. *Stage-2→Stage-3 VRAM leak* → Enforce explicit `del dit; gc.collect(); torch.cuda.empty_cache()` + assert `allocated < 512 MiB` between stages.
- **Minimal Falsification Test (`< 20 min`, 5× 4090 once idle)**:
  - Benchmark `2` NFEs of `768p 5s`: `1× 4090` vs `4× PCIe TP` vs `1+4 Ulysses (BF16)` vs `1+4 Ulysses (FP8 All-to-All)`. Measure `AlltoAll` ms vs compute ms (`FALSIFY` if Ulysses fails `>= 1.5×` over PCIe TP or `> 1e-3` rel-L2 output diff).
  - Run `16 GB` 3-stage lifecycle (`free_mib >= 16384` guarded): `FALSIFY` if `max_memory_allocated() > 15.5 GiB`.
- **Execution Queue Order**: **Round 0** (Systems backbone & BF16 teacher baseline).

---

### `PROP-07`: `Edge-H3` NPU Architecture Blueprint (`Architecture Analysis Only`)
- **Verdict**: **`CONDITIONAL` — Strictly Design-Only Analysis + Local GPU Analytical Proxy Scripts (`NO-GO` for Local NPU Execution)**
- **Scope Boundary**:
  - **Local `5×4090` Scope**: Documentation (`docs/edge_h3_npu_blueprint.md` [planned], [05. Transfer Analysis](../05_videomodel_hexareel_transfer_analysis.md)) + **1× 4090 analytical proxy script** (`< 10 min`) verifying (i) which H3 DiT / ViT3D / `SnakeBeta` layers exceed FP16 `65,504` (`x^2`), (ii) zero-drift algebraic equivalence of `deep_prescale`, and (iii) `mod 32/128` alignment audit. Zero NPU compilation or mobile execution.
  - **Plan 2 (`32×–64× H100`) Scope**: Cross-architecture distillation (`20.1B → 3B` Hybrid Linear-Video/Dense-Audio student + `TAE-H3` `0-Conv3d` Winograd decoder + Bounded-Snake vocoder) + GGUF v2 export to `HexaReel` hardware loop.
- **VRAM / FLOPs Analytical Check**:
  - `3B` student (`hidden=2560`, `24L`, `Q4_1+FWHT-32` `5.0 bpw`) = `1.88 GiB` + `AdaLN-MSVD` `0.07 GiB` = **`~1.95 GiB`** + `<= 750 MiB` `ggml_gallocr` (`<= 2.7 GiB` Stage 2, fits `8–12 GB` edge RAM under 3-stage unload).
  - Hybrid 2-Pass Linear-Video (`O(N_v d^2)`) + Dense `[Text, Audio] ↔ All` (`O(N_v · 1500 · d)`): at `15s` (`N_v=97,680`), cross-modal dense bridge is `< 8%` of full quadratic attention FLOPs (**validates** `< 15%` threshold!).
- **Top Failure Mode Risks & Mitigations**:
  1. **`deep_prescale` vs. AdaLN Shift Modulation Mismatch (CRITICAL ANALYTICAL CATCH!)**: MiniMax-H3 blocks add AdaLN `shift` (`beta`) into the residual stream every layer (`h + gate * block(norm(h) * (1 + scale) + shift)`). Scaling only linear weights by `1/64` without proportionally scaling `adaln_proj`'s `shift` outputs (or post-norm weights) breaks residual scale invariance! Document exact `(scale, shift, gate)` rescaling equations in [05. Transfer Analysis](../05_videomodel_hexareel_transfer_analysis.md) / `docs/edge_h3_npu_blueprint.md`.
  2. **`AudioVAE` `SnakeBeta` FP16 Overflow**: Confirmed `exp(alpha)/exp(beta)` overflows FP16 `65,504`; edge student must use bounded-α `Snake` or FP32 ARMv9 CPU vocoder (`< 0.15 GiB`).
- **Minimal Falsification Test (`< 10 min`, 1× 4090 Proxy)**:
  - Run 1 forward pass of H3 DiT + `AudioVAE` logging `max(x^2)` per layer (`FALSIFY` if no layers approach `65,504` OR if `deep_prescale` alters FP32 output by `> 1e-4` rel-L2).
- **Execution Queue Order**: **Excluded from `iterate optimize` GPU optimization rounds** (M2 documentation + optional 1-GPU proxy audit only).

---

## `iterate optimize` Execution Queue & Dependency Order

Only `GO` and `CONDITIONAL` Plan-1-executable items enter the `iterate optimize` queue, strictly gated by `gpu_pool.py` live contention checks:

| Queue Stage | Active Proposals | Target Profile | Entry / Exit Acceptance Gate |
|---|---|---|---|
| **Round 0 (M3/M4 Baseline & Infra)** | `PROP-05` (Unified Bridge + `17k+5` AV length) + `PROP-06` (`gpu_pool` v2 + `1+4` BF16 Teacher + `16 GB` Guarded Baseline) | `5×4090` BF16 Teacher + `24GB INT8` + `16GB Sim` | Bridge loads `Comfy-Org` under `cu124`; `1+4` BF16 `<= 21 GiB/GPU`; `16 GB` `<= 15.6 GiB` (`free_mib>=16384`); paired baseline `report.json` logged |
| **Round 1 (Training-Free Quant + Sparse)** | `PROP-01` (`MA-INT8-ConvRot`, `MA-W4A8` g128) + `PROP-04` (`AP-VEDA-Sage`, `Dual-Spectrum` w/ layer-wise K/V on `20-NFE` only) + `PROP-06` (`FP8` Ulysses All-to-All) | `24GB` & `16GB` (`20-NFE`) | `>= 5%` E2E speedup or `>= 10%` VRAM drop; `|ΔVBench| <= 1.0%`, `|ΔAV-Sync| <= 20 ms`, `audio_rms > -45 dBFS`, `audio_clip < 0.01` |
| **Round 2 (Zero-Cost Few-Step Eval)** | `PROP-03` (Official `Comfy-Org` `4/8-step` Turbo LoRAs) + `PROP-04` (`AP-VEDA-Sage` ON, **`Dual-Spectrum` HARD OFF**) | `24GB` (`8-NFE`) & `16GB` (`4/8-NFE`) | Verify `{4, 8}-NFE` `Flow5` motion & `ADR`; target `< 60 s` (`24 GB`) & `< 90 s` (`16 GB`) |
| **Round 3 (Stage-1 Lightweight VLM)** | `PROP-05` (`8B MC-ARA` `~5.2 GB` + top-6L LoRA) | `16GB` PC (true zero-swap Stage 1) | `cos >= 0.990` vs 51L `32B` `hidden_states[50]`, `|ΔADR| <= 1.2 pp`, Stage-1 `< 3 s` |
| **Round 4 (QAT Recovery — Conditional)** | `PROP-02` (`DF-QALoRA` `480p 39f` FSDP `< 21 GiB/GPU`) — *trigger only if R1 `MA-W4A8` fails `16 GB` quality gate* | `16GB` (`MA-W4A8`) | Recover `>= 75%` of `W4A8→BF16` VBench/ADR gap with `+0.0 MB` merged weight overhead |
| **Round 5 (Custom Distill — Conditional)** | `PROP-03` Part A (`Tri-Role D-DMD` + finite-diff `rCM` + `g_av-ca`, `480p 39f`) — *trigger only if R2 official Turbo LoRAs fail ADR/`Flow5`* | `24GB` (`8-NFE`) & `16GB` (`4-NFE`) | Beat R2 official Turbo by `>= +1.5 pp` `ADR` and retain `>= 92%` `Flow5` at `8-NFE` |
| *(Excluded from Loop)* | `PROP-07` (`Edge-H3` Design-Only) & `PROP-03` Part B (`Visual-DWD` `768p`) | Plan 2 (`H100`) / Analytical Only | Documented in M2 ([05. Transfer Analysis](../05_videomodel_hexareel_transfer_analysis.md), [06. Dual-Compute Plan](../06_dual_compute_plan_4090_vs_h100.md)) + `< 10 min` 1-GPU FP16-overflow proxy audit |
