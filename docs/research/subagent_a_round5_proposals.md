# Round-5 Innovation Proposals (`PROP-29` – `PROP-32`): Sub-18s/video `1+4 PP4-INT8` Pipelining, Zero-Collapse 4-Step Audio Rescue, `W4P2-INT8` Zero-Swap `16 GB` PC & Sub-55s Single-4090 + `6 GB` `Ref2VA` (`v1.2.0`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Version**: `v1.2.0` (`minimax-h3-foundry`, building on `v1.1.0` `dc211e9`)  
**Audit Target**: Subagent B (Falsification & Systems Audit)  
**Baseline Anchor**: Verified `v1.1.0` real-silicon `N = 30` `Core-30` (`768×1344 124f @ 24fps`, `11/11` scorers, `128/128` passing CUDA tests) across ALL FIVE consumer tiers (`24 / 16 / 12 / 8 / 6 GB`) + `4×4090` INT8 Ulysses SP (`34.3 s` warm, `E_warp 0.00670` `p=0.37` parity with 20-step BF16 Teacher).

---

## 0. Verified `v1.1.0` Hardware Laws & Active Falsification Guardrail

Round-4 (`v1.1.0`) established exact hardware limits on `5× RTX 4090 (SM 8.9, dual-NUMA PCIe Gen4)`:
- **`4×4090` INT8 Ulysses SP**: `34.27 s` warm (`S1 = 0.30 s + S2 = 29.71 s [5.94 s/NFE] + S3 = 4.25 s`), where `200` cross-NUMA FP8 All-to-Alls impose a hard **`~3.0 s/NFE` (`56%` of Stage 2)** wire floor, whereas `4×4090 PP4` 3-hop P2P transfers only `3 × 387.5 MiB = 1.16 GB/NFE` (**`~97.7 ms/NFE` — `31×` less communication**).
- **`24 GB` Single-4090 Balanced-Gold (`Turbo-8@5`)**: `59.5 s` solo / `60.8 s` Core-30 warm (`S1 = 0.58 s + S2 = 47.73 s [9.55 s/NFE] + S3 = 11.30 s`), `#1 VBench 74.50`, `#1 CLAP 0.2844`, `#1 AV-Sync 238.0 ms`, `1/30` collapse.
- **`6 GB` Laptop (`RTX 4050/3060 Mobile`)**: `4.54 GiB` VRAM, `9.36 GiB` solo (`14.21 GiB` batch) Host RAM, `71.9 s` warm, beats `5×4090 BF16` Teacher (`RMS -26.92 dB`, `p=0.0028`, `1/30` collapse).
- **`Turbo-4` (`4 NFEs`)**: `VBench 75.91 (+1.71 vs Teacher!)`, `E_warp 0.00767`, `~49 s` warm with `PROP-27A` — ONLY remaining flaw is **`7/30` quiet-audio collapses** vs `1/30` on `Turbo-8@5`.

### Permanently Falsified Methods (Strictly NOT Re-Proposed)
Tensorwise FP8 Video VAE (`39.46 dB`), eager unrotated `_Int8VAELinear` (`35.75 dB`), `SpargeSage` FP8-PV & dynamic `CDF tau` (`65.5 / 102.9 ms/blk`), non-SwiGLU CUDA-core `B4+INT8`, `U-0.25` mid-step `SpargeSage` (`+148 ms` AV-Sync), naive `< 1%` AdaLN-only `FL2VA↔Ref2VA` hot-swap, `tile_overlap=32` (`35.94 dB`), `allow_fp16_reduced_precision_reduction`, `FlexAttention VEDA`, `Dual-Spectrum` 50-layer CPU↔GPU activation swap, LoRA rank truncation `r=128→64`, inner-loop `v.to(tl.float16)` in `_sparge_sage_fwd`, and `triton_w6a8 v1` FP32-in-K-loop `BLOCK_K=32` GEMM.

---

## PROP-29: Sub-18s/video `5× RTX 4090` `1+4 PP4-INT8` Continuous Ring Pipelining + Co-Resident `4-GPU` Tile-Parallel VAE

- **Target Tier**: `5× RTX 4090` Workstation / Batch-Serving Cluster (`GPU 0`: Stage-1 `MC-ARA-8B-W4`/32B + Audio VAE + NVENC; `GPU 1..4`: `12+13+13+12` zero-swap INT8 DiT + co-resident FP16 Video VAE).
- **Goal**: Smash past `4×4090` Ulysses SP's `34.3 s` cross-NUMA wire floor by **`~2.0×`**, achieving **`16.9–18.1 s/video` amortized throughput** at identical **`Turbo-8@5` Balanced-Gold quality** (`~5.1 GiB/GPU` DiT weights, `< 24 GiB` cluster Host RAM, `< 3 s` cold startup!).

### Exact Mathematical & Systems Mechanism

#### Part 29-A: Selective `ring.bin` Shard Loading + Co-Resident Stage-3 Video VAE (`~13.5 GiB/GPU`, `0.0 s` Reload!)
In `multi_gpu_runner.py:748-757`, legacy `_pp4_rank_worker` loads the *entire* transformer on CPU on ALL 4 ranks (`4 × 20 GiB = 80 GiB` Host RAM!) before slicing `blocks[start:end]`, then unloads Stage 2 and runs Stage 3 sequentially on GPU 0 alone (`11.3 s/video`!).
- **Fix (`partition_transformer_from_ring_archive`)**:
  1. Reuse our verified `outputs/quantized/minimax_h3_fl2va_int8_t8_assvd_v2_ring.bin` (`19.464 GiB`, `PROP-26`)! Each DiT rank `r ∈ {0,1,2,3}` reads **ONLY its own `12` or `13` blocks** (`~5.1 GiB`!) via `os.preadv` straight to `cuda:{dit_gpus[r]}` -> total cluster Host RAM `< 24 GiB` and cold DiT load drops from `~22 s -> ~2.2 s`!
  2. Wire ALL `v1.1.0` Stage-2 kernels onto each shard: `PROP-20A` fused `AdaLN+RMSNorm`, `PROP-20B/27A` fused `SwiGLU+B4+INT8`, `PROP-27A` fused `triton_qkv_qknorm_rope_hnd_fwd`, `PROP-25A` `t±1` `SpargeSage 0.65/0.35`, `Turbo-8@5` knots `[0, 2, 4, 6, 7, 8]`, and `RF Audio Anchor [1.0, 1.0, 1.0, 1.02, 1.05]`.
  3. **Co-Resident Video VAE on `GPU 1..4`**: Each DiT GPU uses only `5.1 GiB` (INT8 shard) + `~3.2 GiB` (activations) = `8.3 GiB`! Keeping `video_vae_decoder_fp16.safetensors` (`4.51 GiB`, compiled with `vae_fp16_accumulation=True`, `B_tile = 7`) **permanently co-resident** on `GPU 1..4` totals only **`~13.8 GiB/GPU`** (`> 10 GiB` free VRAM!) — **eliminating `100%` of Stage-2 <-> Stage-3 weight reload overhead** and enabling immediate `4-GPU` tile-parallel VAE decoding (`~3.1–3.8 s/video`)!

#### Part 29-B: Continuous Inter-Step Ring Pipelining (`0` Inter-Step Bubbles!)
In legacy `multi_gpu_runner.py:854-1003`, rank 0 pushes all `M` microbatches in `Phase A` and blocks in `Phase B` before starting step `i+1`, wasting `(P - 1) = 3` stage slots **every single NFE** (`3 × 5 = 15` wasted slots = `43%` bubble tax at `M = 4`!).
- **Fix (Continuous Ring Schedule over `S = 5` steps, `P = 4` stages, `M ∈ {4, 8}` microbatches)**:
  - Pre-broadcast static per-microbatch `rotary_emb`, `adaln_indices`, and `token_tags` **ONCE before step 0** (eliminating `35 MB/hop × 20` redundant metadata sends!).
  - On every hop `r -> r+1`, transfer ONLY `h: (1, 37800, 5376)` BF16 (`387.5 MiB`) via non-blocking `dist.isend` / `dist.irecv` on a dedicated NCCL stream overlapped with compute!
  - As soon as rank `3` finishes `(step s, mb m)`, it immediately `dist.isend`s the tiny `12.6 MiB` `(v_pred, a_pred)` back to rank `0` (`< 1 ms`), which applies the Euler step (`0.1 ms`) and **immediately injects `(step s+1, mb m)` into rank `0` without draining the pipeline**!
  - **Exact Zero-Inter-Step-Bubble Slot Formula**:
    $$\text{Total stage-slots} = S \cdot M + (P - 1) \implies \begin{cases} M = 4:\; (5 \cdot 4 + 3) / 4 = 5.75\text{ slots/video} & (\text{vs } 8.75\text{ legacy, } -34\%!) \\ M = 8:\; (5 \cdot 8 + 3) / 8 = 5.375\text{ slots/video} & (\text{only } 7.5\%\text{ total bubble!}) \end{cases}$$

### Exact VRAM, Bandwidth & Latency Budget (`PROP-29`)
- Single-4090 zero-swap `50`-block compute = `9.1 s/NFE` -> `13`-block bottleneck stage $T_{\text{stage}} = \frac{13}{50} \times 9.1 = 2.36\text{ s}$ (`182 ms/blk`).
- Async P2P hop (`387.5 MiB` @ `14 GB/s` cross-NUMA PCIe Gen4): `27.7 ms/hop` (`~97 ms` unhidden sum across 3 hops, mostly overlapped with compute).

| Metric (`768×1344 124f`, `Turbo-8@5` Balanced-Gold) | `5×4090` PP4 BF16 Teacher (`v1.0.0`) | `4×4090` INT8 USP (`v1.1.0`) | **`PROP-29` `1+4 PP4-INT8` (`M=4` / `M=8`)** |
|---|---:|---:|---:|
| Peak VRAM per DiT GPU (`GPU 1..4`) | `16.2 GiB` | `21.61 GiB` (`Swap=1`) | **`~13.8 GiB`** (Zero-Swap + Co-Resident VAE!) |
| Total Cluster Host RAM | `34.2 GiB` | `43.4 GiB` | **`<= 22.0 GiB`** (selective `ring.bin` load!) |
| Stage-1 Amort (`GPU 0` `MC-ARA-8B-W4`) | `15.35 s` | `0.30 s` | **`0.25 s`** (overlapped with Wave `k-1` Stage 3!) |
| Stage-2 Amort (`GPU 1..4`, `5 NFEs`) | `206.6 s` | `29.71 s` (`3.0 s/NFE` wire floor) | **`13.9 s` (`M=4`) / `13.0 s` (`M=8`)** (`97 ms` P2P!) |
| Stage-3 Amort (`4-GPU` Co-Res VAE + `GPU 0` Audio/NVENC) | `22.0 s` | `4.25 s` | **`3.6–3.9 s`** (zero reload + GPU 0 async Audio/NVENC!) |
| **Total Amortized Throughput (s / video)** | `244.0 s` | `34.27 s` | **`17.8 s` (`M=4`) / `16.9 s` (`M=8`, `14.4×` Teacher!)** |
| Quality (`VBench` / `CLAP` / `RMS` / `Collapse`) | `74.21 / 0.252 / -32.3 / 5/30` | `74.49 / 0.273 / -27.0 / 1/30` | **Bit-identical to `1×4090` `Turbo-8@5` (`74.50 / 0.284 / 1/30`)** |

### Implementation Contract & Falsification Gate
- **Files & Signatures**:
  - `src/minimax_h3_foundry/deploy/multi_gpu_runner.py`: add `partition_transformer_from_ring_archive(ring_bin_path, rank, world_size, device)`, `_pp4_int8_ring_rank_worker(...)` (continuous inter-step ring schedule + co-resident `decode_video_distributed_uint8`), and `MultiGPURunner.run_pp4_int8_pipelined(prompts, microbatch_size=4|8)`.
  - `configs/deploy/multi_5x4090_pp4_int8_gold_turbo8_5step.yaml`.
- **Subagent B Falsification Gate (`4`-prompt wave `smoke_01..04` + `8`-prompt wave `smoke_01..08`)**:
  1. Bit-exact parity: `cos_video >= 0.9999` and `cos_audio >= 0.9999` vs single-GPU `24 GB` `Turbo-8@5` on identical seeds!
  2. Hard Throughput Gate: `M=4` amortized `<= 19.5 s/video` AND `M=8` amortized `<= 18.0 s/video` (with `<= 15.5 GiB` VRAM/GPU, zero deadlocks across multi-wave runs).

---

## PROP-30: Zero-Collapse `4-Step` Audio-Rescued Balanced-Gold (`7/30 -> <= 1/30` Collapse, Sub-50s Single-4090 & Sub-28s `4×4090` USP)

- **Target Tiers**: ALL tiers (`1×4090`, `4×4090` USP, `1+4 PP4-INT8`, `16 / 12 / 8 / 6 GB`).
- **Goal**: Cut `4-NFE` quiet-audio collapse on `Core-30` from **`7/30 -> <= 1/30`** while matching or beating `Turbo-8@5`'s `CLAP`/`RMS`/`AV-Sync` at **`-20%` fewer DiT NFEs** (`~48.5 s` single-4090, `~27.8 s` `4×4090` USP, `~14.2 s/vid` `PP4-INT8`!).

### Forensic Root-Cause Proof of `Turbo-4`'s `7/30` Audio Collapses
Inspection of all 30 prompts in `r3_core30_24gb_sub60s_turbo4_sparge35`, `r2_core30_16gb_int8_sparge35_assvd_turbo4`, and `r3_core30_24gb_gold_t8_5step_assvd_v2` proved **three exact causes**:
1. **Origin-Centered RF Gain Bug (`lifecycle_pipeline.py:2819`)**: `AutoencoderKLMiniMaxH3Audio` has a non-zero `latents_mean` ($\|\mu\|_2 = 1.401$, range `[-0.37, +0.59]`), meaning digital silence sits at a **non-zero silence attractor $\mu_{\text{sil}} \neq 0$** in normalized latent space! Applying `x0_hat -> gamma * x0_hat` around `0` pushed ALL 7 collapsed prompts **`-0.37 to -1.48 dB` QUIETER** (`core_05`: `-55.62 -> -57.10 dB`, `core_30`: `-48.77 -> -49.62 dB`)!
2. **Missing High-SNR Audio Knot `7` (`σ_a = 0.30`)**: `Turbo-4` jumps straight across `σ_a = 0.50 -> 0.0` (`50%` of waveform noise in one Euler jump), whereas `Turbo-8@5` includes knot `7` (`σ_a = 0.30`), rescuing **6 out of 7** collapses (`core_05` `+26.8 dB`, `core_30` `+18.8 dB`, `core_04` `+16.1 dB`, `core_02` `+14.5 dB`, `core_26` `+11.1 dB`, `core_21` `+4.3 dB`)!
3. **Orthogonal LoRA Manifolds**: Measured `cos(Turbo-4_LoRA, Turbo-8_LoRA) = 0.0011` (`624` common keys). `minimax_h3_fl2v_turbo_4step_v1.0_768p` achieves higher visual `VBench` (`75.91`, `+1.71` vs Teacher) and tighter `E_warp` (`0.00767`) but under-predicts audio velocity amplitude (`-2.17 dB` quieter even on non-collapsed prompts!).

### Three-Tier Progressive Rescue (Strictly Gated Training-Free First!)

#### Mechanism 30-A (Zero-Training, 0 min): `turbo8_4step_tail` Exact-Knot 4-NFE Schedule (`[0, 3, 6, 7, 8]` & `[0, 2, 5, 7, 8]`)
Slice `Turbo-8`'s exact training knots to **4 NFEs** while **strictly preserving knot `7` (`σ_a = 0.30`, `σ_v = 0.6316`)**:
- **Preset `turbo8_4step_tail_a` (`idx = [0, 3, 6, 7, 8]`)**: `σ_v = [1.0, 0.9524, 0.8000, 0.6316, 0.0]`, **`σ_a = [1.0, 0.8333, 0.5000, 0.3000, 0.0]`**!
- **Preset `turbo8_4step_tail_b` (`idx = [0, 2, 5, 7, 8]`)**: `σ_v = [1.0, 0.9730, 0.8780, 0.6316, 0.0]`, **`σ_a = [1.0, 0.9000, 0.6429, 0.3000, 0.0]`**!
- Runs on **100% exact in-distribution `Turbo-8` LoRA + `AS-SVD-Turbo v2`** (`0` training minutes, `-20%` Stage-2 NFEs!). Because `σ_a = 0.30 -> 0.0` is preserved identically to `Turbo-8@5`, it directly inherits `Turbo-8@5`'s `1/30` collapse resistance!

#### Mechanism 30-B (Zero-Training, 1-Second Calibration): Silence-Attractor-Centered RF Audio Anchor (`lifecycle_pipeline.py:2814-2820`)
1. Calibrate the exact 32-dim normalized silence vector $\mu_{\text{sil}} \in \mathbb{R}^{32}$ ONCE by encoding 5.17 s of zero stereo waveform (`torch.zeros(2, 1, 165333)`) through `AutoencoderKLMiniMaxH3Audio.encoder` and normalizing with `(z - a_mean) / a_std` (`< 1 s`, save as 32-float constant in `outputs/quantized/audio_vae_silence_anchor.pt`).
2. Replace naive origin-centered gain with **silence-centered contrast expansion** on predicted clean audio $\hat{x}_0 = x_{t,a} + \sigma_a v_a$:
   $$\hat{x}_0^{\text{resc}} = \mu_{\text{sil}} + \gamma_i \big(\hat{x}_0 - \mu_{\text{sil}}\big) \implies v_a^{\text{resc}} = v_a + \frac{\gamma_i - 1}{\sigma_a}\big(\hat{x}_0 - \mu_{\text{sil}}\big)$$
   **Guaranteed monotonic**: pushes audio latents strictly away from the Audio VAE silence basin without altering silence-floor bias or injecting noise!

#### Mechanism 30-C (Fast `<= 20 min` 4×4090 Audio-Only Subspace Distillation — `AS-Distill-T4`, `0.00 ms` Runtime Overhead!)
*Trigger ONLY if we want official `Turbo-4` LoRA's `+1.71` `VBench` (`75.91`) + `0.00767` `E_warp` WITH `<= 1/30` collapse!*
- **Zero-Video-Drift Architectural Guarantee**: `QuantizedLinear._apply_as_svd_residual()` (`ptq_engine.py:1252-1290`) ALREADY executes `(as_svd_u [out, 16], as_svd_v [16, in])` **exclusively on `token_tags == 2` (`414` audio tokens)**!
- Freeze 100% of DiT weights and `Turbo-4` LoRA; optimize ONLY the `200`-layer audio-only `(as_svd_u, as_svd_v)` buffers (`192 MiB`, initialized from `int8_as_svd_turbo_v2_r16.pt`) + a tiny `audio_proj_out` bias/linear residual (`172K` params) via 4-step trajectory-matching against cached `Turbo-8@5` clean audio latent targets `a_lat_teacher` on `120` disjoint bilingual audio prompts (`prompts_calib_disjoint` + `mc_ara_v2_corpus` quiet-foley/ambient subset — `~18 min` across `4× RTX 4090`!).
- **Runtime Cost**: **`0.00 ms` extra latency, `0.00 MiB` extra VRAM** (drop-in replacement for `as_svd_checkpoint`!), **bit-exact `0.0` drift on video pixels** (`VBench 75.91` preserved!), while rescuing `Turbo-4` audio collapses from `7/30 -> <= 1/30`!

### Quantitative Projections (`PROP-30`)
| Configuration (`Core-30`, `4 NFEs`!) | Single-4090 Warm | `4×4090` USP Warm | `1+4 PP4-INT8` (`M=8`) | `VBench-16` | `CLAP` ↑ | `Audio RMS` | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1.0.0` `Turbo-4` Baseline | `56.6 s` | `~29 s` | `~15 s` | `75.91` | `0.2547` | `-32.47 dB` | **`7/30`** |
| **`30-A+B` `Turbo-8@4_tail` (Zero-Train!)** | **`49.5 s`** | **`28.2 s`** | **`14.2 s/vid`** | **`>= 74.3`** | **`>= 0.270`** | **`~-27.5 dB`** | **`<= 1–2/30`** |
| **`30-B+C` `Turbo-4` + `AS-Distill-T4`** | **`49.5 s`** | **`28.2 s`** | **`14.2 s/vid`** | **`75.91`** | **`>= 0.275`** | **`~-27.5 dB`** | **`<= 1/30`** |

### Implementation Contract & Falsification Gate
- **Files & Signatures**:
  - `src/minimax_h3_foundry/models/lifecycle_pipeline.py`: add `compute_turbo8_4step_tail_sigmas(variant="a"|"b")` and silence-centered anchor `audio_silence_anchor_path` in `denoise_latents()` (`lines 2814-2820`).
  - `scripts/calibrate_audio_silence_anchor.py` (`< 5 s`), `scripts/distill_as_svd_turbo4.py` (opt-in `30-C`).
- **Subagent B 7-Prompt Collapse Falsification Gate (`core_02, 04, 05, 21, 26, 28, 30` — the EXACT 7 failed prompts, `< 6 min` on 1 GPU!)**:
  - **PASS**: Must rescue **`>= 5/6`** non-silent collapses (total `<= 2/7`, targeting `1/7` matching `Turbo-8@5` on `core_28` only!), lift mean RMS on those 7 prompts by **`>= +8.0 dB`**, keep `Audio SNR >= 20.0 dB`, and keep `VBench` within `±0.5` of `Turbo-8@5` (`30-A`) or bit-identical to `Turbo-4` (`30-C`).

---

## PROP-31: `H3-MixW4` (`W4P2-INT8` Pow2-Group-Scale `INT4 -> Exact cuBLAS INT8`) Half-Footprint DiT — Zero-Swap `16 GB` PC & `1.8×` Smaller Laptop Disk/PCIe

- **Target Tiers**: `16 GB` PC (`RTX 4080 / 5070 Ti` -> **100% Zero-Swap!**), `12 GB` PC (`Swap 38 -> 16`), `8 GB / 6 GB` Laptops (`ring.bin` `19.5 -> 11.5 GiB`, `1.8×` less NVMe/PCIe traffic!).
- **Goal**: Shrink DiT checkpoint & GPU weight footprint from **`21.5 GiB -> ~11.4 GiB`** (`-47%`) while running at **`>= 98%` of native cuBLAS `torch._int_mm` INT8 speed (`660 TOPS`)** — completely avoiding Round-1's `triton_w6a8 v1` Triton-GEMM slowdown — with **`<= 0.5` VBench drop** and **`<= 1/30` audio collapse**!

### Exact Mathematical & Hardware Mechanism

#### Part 31-A: Why `W4P2-INT8` (Pow2-Group-Scale `INT4 -> Exact INT8`) Beats Custom Triton `W4A8` GEMM on Ada SM 8.9
Round-1 proved that custom Triton `W6A8` GEMM (`triton_w6a8.py:110-124`) ran `0.64–0.92×` *slower* than cuBLAS at compute-bound `M = 4096..37800` because `FP32` group-scale multiplies inside the K-loop stall Tensor Core pipelines.
- **Exact Algebraic Breakthrough (`W4P2-INT8`)**:
  For every `B_4^{\otimes 4}`-rotated row (`block_size = 256`, which already equalizes intra-row variance to within `~1.5–2.5×`!), quantize each group of `g = 128` weights using:
  - One per-row FP16 channel scale $s_{\text{row}} = \frac{\max_j |W_{i,j}|}{120.0}$ (matching exact `INT8` dynamic range `[-120, +120]`).
  - One **2-bit power-of-two shift exponent** $e_{i,g} \in \{0, 1, 2, 3\}$ chosen per `g = 128` group such that:
    $$e_{i,g} = \max\Big(0, \, \min\Big(3, \; \left\lfloor \log_2 \frac{\max_{k \in g} |W_{i,k}|}{7.5 \cdot s_{\text{row}}} \right\rfloor + 1\Big)\Big) \quad \text{so} \quad q_{i,k} = \text{clip}\!\left(\text{round}\!\left(\frac{W_{i,k}}{s_{\text{row}} \cdot 2^{e_{i,g}}}\right), -7, 7\right)$$
  - **LOSSLESS BIT-SHIFT UNPACK TO EXACT `torch.int8`**:
    $$W^{\text{int8}}_{i,k} = q_{i,k} \ll e_{i,g} \in [-56, +56] \subseteq [-127, +127] \quad \text{(or } e \in \{0,1,2,3,4\} \text{ with } 2.5\text{b / } [-112, +112]\text{)}$$
  - **Runtime Execution (15-line Triton Unpack + 100% Native cuBLAS `torch._int_mm`!)**:
    1. A single memory-bound Triton kernel `triton_unpack_w4p2_to_int8(q4_packed, shift_u8, scratch_int8)` reads `0.516 bytes/param` (`74 MiB` for `fc1`, `37 MiB` for `fc2`, `55 MiB` for `qkv`) and writes `scratch_int8` (`<= 147 MiB` **single statically pre-allocated reusable GPU scratch buffer** across all 50 blocks!).
    2. At RTX 4090 `900 GB/s` HBM bandwidth: `fc1` unpack takes **`0.24 ms`**, `fc2` **`0.12 ms`**, `qkv` **`0.18 ms`** -> **total unpack across all 45 W4 blocks = `~25 ms/NFE` (`0.12 s` across 5 NFEs!!)**!
    3. Immediately invokes **100% unmodified cuBLAS `torch._int_mm(x_int8, scratch_int8.t())` (`660 TOPS`!)** — **100% compatible with our verified `triton_fused_swiglu_b4_quant_int8`, `triton_int32_rescale_epilogue`, and `2*M_aud` Split-INT8 audio protection!!**

#### Part 31-B: Sensitivity-Aware `H3-MixW4` Bit Allocation (`11.39 GiB` GPU Weights -> Zero-Swap `16 GB`!)
Using exact measured DiT byte counts (`fc1=7.18G, fc2=3.59G, qkv=5.39G, out=1.80G, refiner=1.44G [CPU-hoisted], adaln+heads=0.14G`):
- **All `50` `FFN` (`fc1, fc2`)**: `W4P2-INT8` (`4.125 bits/w`) = **`5.56 GiB`**.
- **Boundary Blocks (`0..4` & `45..49`, `10/50` blocks) `Attn` (`qkv, out`)**: Exact **`INT8-ConvRot`** = **`1.44 GiB`** (protects input patch mixing & final pixel/audio projection!).
- **Interior Blocks (`5..44`, `40/50` blocks) `Attn` (`qkv, out`)**: `W4P2-INT8` = **`2.96 GiB`**.
- **Standalone Per-Row `INT8` Turbo-8 LoRA**: `1.82 GiB ->` **`0.91 GiB`** (`< 0.001%` total layer error, `cos > 0.9999`!).
- **Calibrated `AS-SVD-MixW4` (`r=32` on `qkv/fc1`, `r=16` on `out/fc2`, audio-only `token_tags == 2`)**: **`0.38 GiB`**.
- **`adaln + heads` + `0.15 GiB` static unpack scratch**: **`0.29 GiB`**.
- **TOTAL GPU RESIDENT WEIGHTS (`H3-MixW4`)**: **`11.54 GiB`** + `2.45 GiB` activations (with `chunk_qkv_halves` + fused `SwiGLU+B4`) = **`13.99 GiB` Peak VRAM** (**`1.30 GiB` BELOW the `15.29 GiB` `16 GB` PC cap — 100% ZERO-SWAP!!**).

### Quantitative Projections (`PROP-31`)
| Tier | `v1.1.0` INT8 (`19.5 GiB`) | **`PROP-31` `H3-MixW4` (`11.5 GiB`)** | Net Improvement |
|---|---:|---:|---|
| **`16 GB` PC (`RTX 4080/5070 Ti`)** | `Swap=30`, `~70 s` warm | **`Swap=0` (Zero-Swap!), `~14.0 GiB` VRAM, `~58–60 s` warm** | **Zero PCIe swap (`-11 s`!)** |
| **`12 GB` PC (`RTX 4070 / 3060 12G`)** | `Swap=38`, `~69.5 s` warm | **`Swap=16`, `~9.2 GiB` VRAM, `~62 s` warm** | `-58%` swapped blocks |
| **`6 GB / 8 GB` Laptop (`disk_ring`)** | `19.46 GiB` `ring.bin` (`430 MiB/blk`) | **`~11.5 GiB` `ring.bin` (`230 MiB/blk`)** | **`1.87×` smaller disk & `1.87×` less SSD/PCIe BW (hides on `1.5 GB/s` SSDs!)** |
| **Quality (`Core-30` vs INT8 `Turbo-8@5`)** | `VBench 74.50, CLAP 0.284, 1/30` | **`VBench >= 74.0 (Δ <= 0.5), CLAP >= 0.275, <= 1/30` collapse** | Near-lossless `4.6`-bit avg |

### Implementation Contract & Falsification Gate
- **Files & Signatures**:
  - `src/minimax_h3_foundry/quant/triton_w4p2.py`: `pack_w4p2_int8(w_bf16_rot, group_size=128)` + `triton_unpack_w4p2_to_int8(q4, shifts, scratch_out)` (`uint8` packed 2 nibbles/byte + `uint8` 4 shifts/byte).
  - `scripts/export_mixw4_checkpoint.py`: offline `< 90 s` converter from `minimax_h3_fl2va_pruned_bf16.safetensors` -> `outputs/quantized/minimax_h3_fl2va_mixw4_convrot.safetensors` + `AS-SVD-MixW4` (`calibrate_as_svd_turbo.py --quant-mode mixw4`).
  - `src/minimax_h3_foundry/quant/ptq_engine.py`: `mode="w4p2_convrot"` using shared per-device `_get_w4p2_scratch(device, max_elems)` + native `_cuda_int8_mm_2d()`.
- **Subagent B Falsification Gate (Layer Microbench + `Smoke-8` on `16 GB` hard cap `15.29 GiB`)**:
  1. Layer microbenchmark: `triton_unpack_w4p2_to_int8` + `torch._int_mm` on `(4096, 5376) × (5376, 28672)` must run within **`<= 1.05×`** of native `INT8` `torch._int_mm` AND achieve per-layer output `cos >= 0.992` (FFN) / `>= 0.995` (with `AS-SVD-r32` on audio rows!).
  2. `Smoke-8` `16 GB` Zero-Swap Gate (`Swap=0`, `max_mem_fraction=0.635`): peak VRAM **`<= 14.8 GiB`**, `VBench` drop **`<= 0.50`** vs `INT8` `Turbo-8@5`, `CLAP` within `±0.015`, **`0/8` collapse**! (If interior Attn W4 drops `VBench > 0.50`, automatically fall back to **FFN-Only W4P2 + All-Attn INT8 (`13.8 GiB` weights, `Swap=6` on `16 GB`, `-7.5 GiB` on `6/8 GB` disk!)**.)

---

## PROP-32: Sub-55s Single-4090 L2-Resident `fc2` Fusion + Async Chunk-NVENC + `6 GB` Laptop Native `Ref2VA`

- **Target Tiers**: Single `24 GB` RTX 4090 (interactive creator) AND `6 GB` Laptop GPU (`Ref2VA`).
- **Goal**:
  1. Push Single-RTX-4090 Balanced-Gold `Turbo-8@5` from **`59.5 s -> ~55.0 s` solo warm** (and **`~45.5 s`** paired with `PROP-30` 4-step!).
  2. Unlock **full `768×1344 124f` HD Native `Ref2VA` on `6 GB` Laptops (`<= 4.65 GiB` VRAM, `<= 10 GiB` Host RAM, `0/12` collapse)**, completing the universal `24 / 16 / 12 / 8 / 6 GB` matrix for BOTH `FL2VA/T2VA` AND `Ref2VA`!

### Exact Systems Mechanism

#### Part 32-A: L2-Resident Chunked `fc2 -> Residual-Gate` + Inter-Block Fused `Gate + Next-Block norm1-AdaLN` (Single-GPU Stage 2)
1. **L2-Cache-Resident Chunked `fc2` Residual Update (`-387.5 MiB` Peak VRAM & `-1.2 s` on `T8@5`!)**:
   - Pass `(residual, gate_mlp, adaln_indices)` directly into `_RowChunkedFFNWrapper.forward_residual_add(...)` so each `4096`-row chunk `y_2d` (`42 MiB < 72 MiB` L2!) is **immediately accumulated into `residual[0, s:e]` while 100% L2-resident**, eliminating the `387.5 MiB` `ff_out` tensor completely and dropping `24 GB` `BlockSwap` from `5 -> 4` blocks!
2. **Inter-Block Fused `fc2-Residual + Next-Block norm1-AdaLN`**: Fuse block `ell`'s residual update directly with block `ell+1`'s `norm1` sum-of-squares across adjacent non-swapped blocks — saving `~38 GB/NFE` of HBM reads!

#### Part 32-B: Pipelined Streaming Chunk-`uint8` -> Background `h264_nvenc` ASIC Overlap (`Stage 3: 11.30 s -> ~9.8 s`)
- Open a persistent `av.open(..., "w")` `h264_nvenc` stream (`StreamingNVENCWriter`) on a 1-worker background thread before chunk `0` starts decoding.
- Push each finalized `17`-frame `uint8` chunk (`50 MiB`) into a bounded `queue.Queue(maxsize=2)` so NVENC runs **100% concurrently** on the dedicated video-encode ASIC while the ViT3D Video VAE decodes the next chunk, and run FP32 `audio_vae.decode()` (`0.55 s`) concurrently while chunk `6` flushes -> **Stage 3 drops `11.30 s -> ~9.8–10.0 s` (`-1.4 s` saved, bit-exact `PSNR = ∞ dB`!)**.

#### Part 32-C: `6 GB` Laptop Native `Ref2VA` (`disk_ring_buffer` + `VAEBlockSwap=12`, `<= 4.65 GiB` VRAM, `<= 10 GiB` Host RAM!)
- Export `outputs/quantized/minimax_h3_ref2va_int8_t4_ring.bin` (`19.46 GiB`, one-time `< 25 s`) from `minimax_h3_ref2va_pruned_int8_convrot.safetensors` + `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` via `scripts/export_ring_block_archive.py`.
- Wire `configs/deploy/pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml` (`vram_cap_mib: 5632`, `max_mem_fraction: 0.229`, `host_ram_mode: disk_ring_buffer`, `stage2_block_swap_blocks: 50`, `chunk_qkv_halves: true`, `vae_block_swap_blocks: 12`, `vae_tile_batch_size: 7`, `vae_streaming_uint8: true`).
- Exact VRAM budget: Stage-1 (`MC-ARA-8B-W4` visual) = **`4.09 GiB`**, Stage-2 (`Ref2VA` `Swap=50` + L2-chunked `fc2`) = **`~4.35 GiB`**, Stage-3 (`VAEBlockSwap=12`) = **`4.54 GiB`** -> **Overall `<= 4.65 GiB` VRAM (`> 1.35 GiB` below `6 GB`), `<= 10 GiB` Host RAM, `~58 s` warm, `0/12` collapse**!

### Implementation Contract & Falsification Gate (`PROP-32`)
- **Files & Signatures**:
  - `src/minimax_h3_foundry/models/lifecycle_pipeline.py`: `_RowChunkedFFNWrapper.forward_residual_add(...)`, `StreamingNVENCWriter` wired into `_decode_video_streaming_uint8()`.
  - `configs/deploy/pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml`.
- **Subagent B Falsification Gate**:
  1. Single-4090 `smoke_01` (`Turbo-8@5`): `cos >= 0.99999` bit-exact vs `v1.1.0`, Stage-2 `-1.5 to -2.3 s`, Stage-3 `<= 10.1 s` (solo warm E2E **`<= 56.0 s`**!).
  2. `6 GB` Laptop `Ref2VA` (`prompts_ref2va_12.json`, hard `max_mem_fraction=0.229`): peak VRAM **`<= 4.85 GiB`**, Host RAM **`<= 12 GiB`**, **`0/12` collapse**, bit-identical `VBench / CLAP / E_warp` to `8 GB` `Ref2VA` (`70.26 / 0.2397 / 0.00640`).

---

## Prioritized Zero-Waste Execution Order on `5× RTX 4090` (`v1.2.0`)

| Phase | Proposals | Dev + GPU Wall-Clock | Hard Go/No-Go Gate Before Proceeding |
|---|---|---:|---|
| **Phase 1 (Zero-Train Audio Rescue + Sub-55s Single-GPU + `6 GB` `Ref2VA`)** | **`PROP-30A/B`** (`turbo8_4step_tail` + silence-centered anchor) + **`PROP-32A/B/C`** (L2-chunked `fc2` + `StreamingNVENC` + `6 GB` `Ref2VA`) | `~1.0 hr` dev + `15 min` GPU gate | 7-prompt collapse gate rescues `>= 5/6` non-silent collapses (`RMS >= +8 dB`); `1×4090 T8@5 <= 56 s` solo warm; `6 GB Ref2VA <= 4.85 GiB` VRAM & `0/12` collapse |
| **Phase 2 (Sub-18s/vid `1+4 PP4-INT8` Pipelined Engine)** | **`PROP-29`** (selective `ring.bin` load + continuous inter-step ring schedule + co-resident `4-GPU` tile-parallel VAE) | `~1.5 hr` dev + `15 min` GPU gate | `cos >= 0.9999` vs `1×4090`, `M=4 <= 19.5 s/vid`, `M=8 <= 18.0 s/vid`, `<= 15.5 GiB/GPU`, `<= 24 GiB` cluster Host RAM |
| **Phase 3 (`H3-MixW4` Zero-Swap `16 GB` PC + Optional `30-C`)** | **`PROP-31`** (`triton_w4p2` Pow2-scale `INT4 -> cuBLAS INT8` + `H3-MixW4` export + `AS-SVD-MixW4`) + opt-in **`PROP-30C`** (`AS-Distill-T4` if `30-A` trails `Turbo-4` VBench) | `~1.5 hr` dev + `25 min` export/gate | Unpack+`_int_mm <= 1.05×` INT8; `16 GB Swap=0 <= 14.8 GiB` VRAM; `Smoke-8` `ΔVBench <= 0.50`, `0/8` collapse |
| **Phase 4 (`v1.2.0` Full `N = 30` Paired Verification & Release)** | `Core-30` paired vs cached `5×4090 BF16` Teacher for: (1) `5×4090 1+4 PP4-INT8` (`~17 s/vid`, `~9 min` wall!), (2) `4-Step` Audio-Rescued (`1×4090 ~46 s`, `4×4090 USP ~28 s`), (3) `16 GB` Zero-Swap `H3-MixW4`, (4) `6 GB` Laptop `Ref2VA-12` + `pytest` + `v1.2.0` GitHub Release | `~35 min` total wall-clock | All gates passed, `>= 135` CUDA tests green, updated `README.md` + `round5_v1_2_0_silicon_report.md` published! |
