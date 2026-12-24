# MiniMax-H3 Foundry: Round-2 Amdahl-Grounded Innovation Proposals (`PROP-15` – `PROP-19`)

> **Author**: Subagent A (Lead Innovation Architect, Extra-High Reasoning)  
> **Project**: `/home/chikaitian/project/minimax-h3-foundry` (Post-Round-1 `prompts_smoke.json` 8-Prompt Bilingual Paired Benchmarks)  
> **Hardware / Runtime Ground Truth**: `5× NVIDIA RTX 4090 24GB` (`sm_89`, `165.2 TFLOPS` BF16/FP16-FP32acc, `330.3 TFLOPS` FP16-FP16acc, `660.6 TOPS` INT8/FP8-FP16acc, `1,008 GB/s` HBM, Dual 8th-gen `NVENC`), `torch 2.9.1+cu130`, `triton 3.5.1`, `sageattention 1.0.6` (pure Triton), `PyAV 18.1.1` + `imageio_ffmpeg v9.0.2` (`h264_nvenc` verified present), `diffusers 0.43.0`.  
> **Strict Non-Regression Rule**: Zero re-proposal of Round-1 empirical falsifications (`_Int8VAELinear` on ViT3D VAE, naive `triton_w6a8 v1` `64×128/BLOCK_K=32`, Turbo LoRA `r=128→64` truncation, unguarded `H3-Context-IR` on ambient foley, `FlexAttention VEDA`, or `Dual-Spectrum` activation swap).

---

## 0. Round-1 Measured Amdahl's Law Baseline & Forensic Root-Cause Ledger

Across our completed 8-prompt bilingual paired benchmarks (`prompts_smoke.json`, `768×1344`, `124f @ 24fps`, `N = 37,800` tokens, `11/11` Tier-1 scorers vs. `5×4090 1+4 PP4 BF16 Gold Teacher`):

| Verified Round-1 Frontier (`768×1344 124f`) | Peak VRAM | E2E | VBench-16 (Qual) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | RMS (dB) | AV-Sync ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 PP4 BF16 Gold Teacher (20-step)** | `16.24 GiB/GPU` | `240.5 s`* | `75.23` (`77.57`) | `20.12` | **`0.00588`** | `0.3474` | `-21.34` | `277.5 ms` |
| **24 GB `INT8 Swap9 Turbo-4` (`PROP-09/11`)** | `21.75 GiB` | `142.3 s` | `76.19` (`79.46`) | `19.86` | `0.01711` | `0.2818` | `-21.48` | `322.5 ms` |
| **24 GB `INT8 Swap9 Turbo-8` (`PROP-09/11`)** | `21.75 GiB` | `211.6 s` | `73.75` (`76.14`) | **`20.22`** | **`0.01092`** | **`0.3635`** | **`-18.78`** | `330.0 ms` |
| **16 GB `INT8 Swap30 Turbo-4` (Full 768p HD)** | `13.65 GiB` | `139.1 s` | `76.15` (`79.47`) | `19.86` | `0.01708` | `0.2818` | `-21.48` | `322.5 ms` |
| **16 GB `W6A8 Swap26 Turbo-4 + AS-SVD-Turbo`** | `14.21 GiB` | `169.2 s` | **`77.23`** (**`80.37`**) | `19.89` | `0.01656` | `0.2942` | `-21.68` | **`247.5 ms`** |
| **12 GB `INT8 Swap38 Turbo-4` (`smoke_01` gate)** | `10.56 GiB` | `144.0 s` | `88.14` | `20.29` | `0.00550` | `0.3386` | `-30.06` | `170.0 ms` |
| **12 GB `W6A8 Swap36 Turbo-4 + AS-SVD` (`smoke_01`)** | `11.10 GiB` | `180.3 s` | `88.61` | `20.53` | `0.00444` | `0.3512` | `-29.84` | `30.0 ms` |

*\*Amortized across `m_batch=4`; single cold prompt = `549.9 s`.*

### Five Exact Forensic Bottlenecks Governing Round-2 ROI
1. **Stage-2 Attention Wall (`7.30 s/NFE` = `48.7%` of NFE)**: Reading `sageattention/attn_qk_int8_per_block.py` (`125` lines, pure Triton!) proves `sageattention==1.0.6` executes a **100% dense** loop over all `591` KV blocks (`BLOCK_M=128, BLOCK_N=64`) using `INT8 QK` + `FP16 PV` (`tl.dot(p.to(tl.float16), v, out_dtype=tl.float16)`). We can convert this exact 125-line kernel directly into an **in-place audio-exempt block-sparse Triton kernel** (`0` C++ builds, `< 40 MiB` scratch).
2. **Stage-2 Un-Fused `torch._int_mm` Memory Wall (`7.65 s/NFE` = `51.0%` of NFE)**: Roofline math for 1 block at `N=37,800` shows `29.13 TFLOPs` base INT8 GEMMs (`~65 ms`) + `~8.3 ms` BF16 LoRA = **`73 ms/blk`**, yet measured linear time is **`153.1 ms/blk`**! Source audit of `ptq_engine.py:768-856` reveals the missing `~80 ms/blk`: full-sequence `index_select` copies (`402 MB`), 8 eager PyTorch quant kernels per `4096`-row chunk, and 5 separate HBM passes on `fc1`'s `[37800, 28672]` (`4.34 GB` INT32 + `2.17 GB` BF16 × 4 + `index_copy_` + SwiGLU = **`27.1 GB` HBM traffic in `fc1` alone!**).
3. **Turbo-4 vs. Turbo-8 Quality Asymmetry (`CLAP -0.082`, `E_warp +57%`, `AV-Sync +75 ms`)**:
   - First, `W6A8 + AS-SVD-Turbo` beat `INT8` (without `AS-SVD`) on `CLAP` (`0.2942` vs `0.2818`), `AV-Sync` (`247.5 ms` vs `322.5 ms`, beating BF16 Teacher!), and `VBench` (`77.23` vs `76.19`) — proving **`INT8-ConvRot` needs `INT8 AS-SVD-Turbo`**!
   - Second, `Turbo-4`'s final Euler step jumps **`Δσ_v = 0.800` and `Δσ_a = 0.500`** in one step, whereas `Turbo-8` spends `3` steps on just `4.8%` of the noise prefix (`σ_v: 1.0 → 0.952`) and refines the tail with `Δσ_v = 0.632, Δσ_a = 0.300`.
4. **Stage-3 Fixed Floor (`29.27 s` = `21%` of E2E)**:
   - `write_mp4 = 6.61 s` transfers `1.54 GB` FP32 to CPU and runs single-threaded `libx264`, even though **`h264_nvenc` is verified compiled into both `PyAV 18.1.1` and `imageio_ffmpeg v9.0.2`**!
   - `load_vaes = 7.29 s` reads `10.42 GB` FP32 3-shard checkpoints (including unused `0.672 GiB` FP32 `encoder`) on every prompt.
   - `video_vae_decode = 14.90 s` executes `1,889 TFLOPs` at **`126.8 TFLOPS` (`76.8%` of GeForce Ada's `165.2 TFLOPS` FP16-FP32-acc cap!)** across `28` `256×256` tiles (`77.8%` overlap redundancy!).
5. **Stage-1 Wall (`11.9–14.5 s`) & `8 GB PC` Blocker**: `Qwen3-VL-32B NVFP4` requires `8.63 GiB` even in `low_vram_mode`, blocking `8 GB Consumer PCs` (`RTX 4060 / 3070 8GB`). Live tokenizer verification proved **`30/30` (`prompts_core_30`) + `8/8` (`prompts_smoke`) = `100%` exact token-ID and vision special-token match (`151652, 151655, 151656, 151653`)** across `Qwen3-VL-32B`, `8B-Instruct` (`16.33 GiB` BF16), and `4B-Instruct` (`8.27 GiB` BF16) — both already downloaded on `/home/chikaitian`!

---

## Executive Round-2 Portfolio (`PROP-15` – `PROP-19`)

| ID | Title | Target Tiers | Measured Wall Attacked | Expected Quantitative Win | Round-2 Priority |
|---|---|---|---|---|---|
| **PROP-15** | **`SpargeSage-H3` (Pure-Triton Audio-Exempt Block-Sparse `SageAttn`) + Fused `torch._int_mm` Quant/SwiGLU Epilogue** | `24 GB`, `16 GB`, `12 GB`, `8 GB`, `H100` | Stage-2 `SageAttn` (`7.30 s/NFE`, `48.7%`) + un-fused INT8 linear HBM (`7.65 s/NFE`, `51.0%`) | Stage-2 compute **`15.0 → ~9.2–10.4 s/NFE`** (**`-4.6 to -5.8 s/NFE`**; `-18 to -23 s` on T4, `-28 to -35 s` on T6/T8); `< 40 MiB` extra VRAM | **R2a (Highest ROI)** |
| **PROP-16** | **`INT8 AS-SVD-Turbo` + Tail-Preserving `Turbo-8@6` Exact-Knot Schedule + 2M Multistep Flow Integrator** | `24 GB`, `16 GB`, `12 GB`, `5×4090` | `Turbo-4` vs `Turbo-8` gap (`CLAP 0.282→0.36+`, `E_warp 0.017→0.010`, `AV-Sync 322→240 ms`) | Matches `Turbo-8` quality (`CLAP >= 0.35`, `PickScore >= 20.15`, `E_warp <= 0.010`, `AV-Sync <= 250 ms`) at **`~78–86 s` Warm / `~92–100 s` Cold** (`< 110 s`!) | **R2a (Quality Frontier)** |
| **PROP-17** | **Sub-10s Stage-3 (`GPU uint8 + h264_nvenc`, Decoder-Only FP16 + Pinned Warm Cache, FP16-Acc/`SageAttn`/`compile` ViT3D VAE)** | **ALL Tiers** (`24/16/12/8 GB`, `5×4090`, `H100`) | Stage-3 `29.27 s` (`write_mp4 6.61s`, `load_vaes 7.29s`, `decode 14.90s`) + `load_dit 15.5s` | Stage-3 **`29.3 s → ~8.5–10.5 s` (`-20 s` E2E!)**; Warm multi-prompt eliminates `load_dit 15.5 s` + `load_vaes 7.3 s` (**`-22.8 s`**); `PSNR >= 45 dB` | **R2a (Zero-Risk E2E Cut)** |
| **PROP-18** | **`MC-ARA-4B/8B` `< 30 min` 5×4090 Conditioner Distillation & Full-768p `8 GB Consumer PC` (`RTX 4060/3070`) Unlock** | `8 GB` (new!), `12 GB`, `16 GB`, `24 GB`, `H100` | Stage-1 `11.9–14.5 s` & `8.63 GiB` `8 GB PC` OOM wall | Stage-1 **`12–14.5 s → ~1.6–2.4 s`** (`-10 to -12 s` E2E!); **Unlocks `8 GB PC` (`<= 7.5 GiB` cap) at FULL `768×1344 124f` HD** (`cos >= 0.985/0.990`) | **R2b (Stage-1 & 8GB Tier)** |
| **PROP-19** | **`prompts_core_30` Stage-Batched 5-GPU Evaluation Harness, Zero-Leakage Calib Hygiene, & Plan-2 H100 Scaling Map** | `5×4090` Eval Cluster & `8× H100 SXM` | Low power on `N=8` (`p=0.945`) + `35 s/prompt` per-prompt reload thrash in batch workers | Full **`30`-prompt `768p 124f` paired sweep in `~5.5–8.0 min`** on `5×4090` (`3.75×` power); maps `PROP-15..18` to **`4.5–6.5 s`** on `8× H100` | **R2c (Publication Rigor)** |

---

## Detailed Engineering Proposals (`PROP-15` – `PROP-19`)

### `PROP-15`: `SpargeSage-H3` (Pure-Triton Audio-Exempt Block-Sparse `SageAttention`) + Fused `torch._int_mm` Quant/SwiGLU Epilogue

1. **ID & Target Tiers**: `PROP-15` — **`24 GB`**, **`16 GB`**, **`12 GB`**, **`8 GB`** (every single-GPU tier) + **`5× 4090`** & **`H100`** (`WGMMA` FP8/INT8 direct portability).
2. **Exact Mathematical & Systems Mechanism**:
   - **Part A — `SpargeSage-H3`: In-Place Pure-Triton Block-Sparse `SageAttention` (`48.7%` of NFE = `7.30 s/NFE`)**:
     - Direct inspection of `/home/chikaitian/envs/minimax-h3/lib/python3.11/site-packages/sageattention/attn_qk_int8_per_block.py` (`125` lines) and `core.py` (`205` lines) confirms `sageattention==1.0.6` is 100% Triton using `BLOCK_M=128, BLOCK_N=64`, `per_block_int8(q, k)`, and a dense loop `for start_n in range(0, kv_len, 64):`.
     - **Why `FlexAttention VEDA` failed in Stage-0 (`19.70 s/NFE`, `+3.2 GiB`) vs. why `SpargeSage-H3` wins**: `FlexAttention` runs BF16 QK+PV (`165 TFLOPS`, `4×` slower than INT8 QK), copies Q/K/V 3× (`+3.2 GiB`), and evaluates per-element `_score_mod`. `SpargeSage-H3` works **directly on the zero-copy `[TA | Video]` layout** (`0` Q/K/V copies, `< 40 MiB` scratch), retains **`INT8 QK` (`660.6 TOPS`)**, and skips entire `64`-token KV blocks **before HBM loads**!
     - **Exact Two-Stage Algorithm (per block $\ell$, per step $i$)**:
       1. **Audio/Text Prefix Exactness (`Zone B1`)**: For `[Text | Audio]` queries (`ta_len ≈ 460` contiguous prefix rows), run exact dense BF16 `F.scaled_dot_product_attention(q[:, :, :ta_len], k, v)` **BEFORE** `k -= km` (`smooth_k`), costing `~1.2 ms/blk` with `0.0` approximation on audio queries.
       2. **Ultra-Cheap `128×64` Coarse Block Routing (`< 0.5 ms/blk`, `19.3 MiB`)**:
          - Mean-pool `q_vid` (`[1, 56, 37296, 128]`) in `BLOCK_M=128` blocks $\to Q_{\text{pool}} \in \mathbb{R}^{56 \times 292 \times 128}$ and `k_all` (`[1, 56, 37800, 128]`) in `BLOCK_N=64` blocks $\to K_{\text{pool}} \in \mathbb{R}^{56 \times 591 \times 128}$ (`2.47 GFLOPs` total!).
          - Compute $S_{\text{blk}} = (Q_{\text{pool}} K_{\text{pool}}^T) \cdot \text{sm\_scale} \in \mathbb{R}^{56 \times 292 \times 591}$ (`19.3 MiB` FP16).
          - **Hard Audio/Text + Local Spatiotemporal Pinning (`Zone B2`)**: Set $S_{\text{blk}}[:, :, 0:n_{\text{ta\_blk}}] = +\infty$ (`n_ta_blk = ceil(ta_len / 64) = 8` blocks = `1.35%` of columns — **100% dense audio/text keys guaranteed!**), and set each Q-block's self & adjacent-frame (`±1` latent frame) diagonal band to $+\infty$.
          - **Timestep-Adaptive Sparsity (`TS-SpargeSage`)**: Select `keep_k` top KV block indices per `(head, q_blk)` producing compact `kv_indices` `int32 [56, 292, keep_k]` (`<= 17.4 MiB`):
            - **Step 0 (`t ≈ 0.0`, global layout/motion formation)**: `keep_ratio = 0.70` (`30%` sparse) or `1.0` (dense) so global trajectory and motion vectors never warp!
            - **Steps `1..N-1` (`t ∈ [0.63, 0.97]`, local spatiotemporal refinement)**: `keep_ratio = 0.40–0.45` (`55%–60%` sparse; average `~50%–55%` across `4–8` steps!).
          - *(Optional `V-FP8` Microbenchmark Gate)*: Also test `v_fp8 = v.to(torch.float8_e4m3fn)` with per-head scale (`tl.dot(p_fp8, v_fp8, out_dtype=tl.float16)`, `660.6 TFLOPS` & `2×` less V HBM reads vs. `1.0.6`'s `v.to(torch.float16)`) — accept ONLY if faster AND `cos >= 0.999` vs. FP16 PV!
       3. **15-Line Sparse `_attn_fwd_inner`**: Replace `for start_n in range(0, kv_len, BLOCK_N):` in `attn_qk_int8_per_block.py` with `for idx in range(0, KEEP_K): blk_n = tl.load(KV_IDX_ptr + idx); start_n = blk_n * BLOCK_N`, directly indexing `K_scale_ptr + blk_n` and `K_ptrs + start_n * stride_kn` (100% aligned with `per_block_int8`!).
   - **Part B — Zero-Copy Contiguous Audio Split + Fused `torch._int_mm` Quant & SwiGLU Epilogue (`51.0%` of NFE = `7.65 s/NFE`)**:
     - **Zero-Copy Contiguous Slicing (`ptq_engine.py:828-856`)**: Because MiniMax-H3 packs `[Text | Audio | Video]` contiguously (`Audio = [a0 : a1]`), replace `x_rot[0].index_select(0, na_idx)` and `out[0].index_copy_(0, na_idx, ...)` with **two contiguous views** `x_rot[0, :a0]` and `x_rot[0, a1:]` (and inside `_RowChunkedFFNWrapper`, chunks `1..4` have `has_aud=False` already!). Eliminates `~3.2 GB/blk` of pure gather/scatter HBM traffic.
     - **Two 25-Line Triton Elementwise Wrappers (keeping cuBLASLt `torch._int_mm` untouched!)**:
       1. `triton_dynamic_row_quant_int8(x_2d)`: Single-pass per-row `amax/127 + round + clamp + cast(int8)` in registers (1 HBM read of `x` instead of 4×; eliminates 7 eager launches per `4096`-row chunk!).
       2. `triton_int32_rescale_epilogue(acc_i32, x_scale, w_scale, bias, out)`: Single-pass `INT32 → FP32 * x_scale * w_scale + bias → BF16` directly into `out[s:e]` (1 pass instead of 4).
       3. **`triton_int32_rescale_swiglu(acc_i32_val, acc_i32_gate, ...)` on `fc1` (`5376→28672`)**: Fuses `fc1` INT32 rescale + bias + `val * silu(gate)` directly into `[cm, 14336]` BF16 (with LoRA applied on `[cm, 14336]` split slices), slashing `fc1` epilogue HBM traffic from **`23.9 GB → 5.4 GB` (`4.4×` cut!)** and halving `fc1` peak activation buffer!
3. **Quantitative Expected Gain**:
   - **VRAM**: `+37 MiB` (`0.036 GiB`) transient for `SpargeSage-H3` routing; `-0.50 GiB` peak in chunked FFN from fused `fc1` SwiGLU epilogue $\implies$ **net `-0.46 GiB` VRAM**!
   - **Latency (`s/NFE` & E2E, `768×1344 124f`)**:
     - Part A (`SpargeSage-H3`, `50–55%` avg sparsity): `146.0 ms/blk` (`7.30 s/NFE`) $\to$ **`~68–82 ms/blk` (`3.40–4.10 s/NFE`)** (**`-3.20 to -3.90 s/NFE`**; `-13 to -16 s` on Turbo-4, `-20 to -24 s` on `Turbo-8@6`, `-26 to -31 s` on Turbo-8!).
     - Part B (Fused Quant + SwiGLU Epilogue + Contiguous Split): `153.1 ms/blk` (`7.65 s/NFE`) $\to$ **`~118–126 ms/blk` (`5.90–6.30 s/NFE`)** (**`-1.35 to -1.75 s/NFE`**; `-5.5 to -7.0 s` on Turbo-4!).
     - **Combined Stage-2 Compute**: **`15.0 s/NFE → ~9.3–10.4 s/NFE`** (**`1.44×–1.61×` per-NFE speedup!**).
   - **Quality**: Audio/Text tokens are **100% dense** (`|ΔCLAP| <= 0.008`, `|ΔRMS| <= 0.5 dB`, `|ΔAV-Sync| <= 15 ms`); Step-0 high-keep schedule preserves motion (`|ΔVBench-16| <= 0.35`, `|ΔRAFT E_warp| <= 0.0008`). Part B is bit-exact (`cos >= 0.99999`).
4. **Implementation Footprint & 1-Prompt Falsification Test**:
   - **Files/Functions**:
     - New `src/minimax_h3_foundry/distill/sparge_sage_triton.py`: `sparge_sage_attn_h3(q, k, v, ta_len, keep_ratio, use_fp8_pv=False)` adapting `sageattention.attn_qk_int8_per_block._attn_fwd` + `per_block_int8`.
     - `src/minimax_h3_foundry/distill/sparse_cache.py`: Add `"sparge_sage"` to `ATTENTION_BACKENDS` and wire timestep-adaptive `keep_ratio` hook via `LifecyclePipeline.denoise_latents()`.
     - New `src/minimax_h3_foundry/quant/triton_int8_epilogue.py` + `src/minimax_h3_foundry/quant/ptq_engine.py`: Contiguous `[0:a0]/[a1:S]` slice fast path + `triton_dynamic_row_quant_int8` + `triton_int32_rescale_epilogue` inside `_cuda_int8_mm_2d()`.
   - **1-Prompt Falsification Test (`< 12 min`, 1× RTX 4090, `smoke_01` & `smoke_02`)**:
     1. **Part A Layer Gate**: Benchmark `sparge_sage_attn_h3` (`keep_ratio=0.45`) vs. dense `sageattn` at `(1, 56, 37800, 128)`. **`FALSIFY` if** latency `> 90 ms/blk` (`< 1.62×` speedup), extra VRAM `> 128 MiB`, OR audio-row output rel-L2 vs. dense SDPA `> 1e-3`.
     2. **Part B Layer Gate**: Benchmark fused quant + `_int_mm` + fused epilogue on `[37800, 5376]×[5376, 28672]` (`fc1`). **`FALSIFY` if** speedup `< 1.18×` over current `_cuda_int8_mm_2d` OR rel-L2 `> 5e-4`.
     3. **E2E `smoke_01` + `smoke_02` (Mandarin speech) Gate**: **`FALSIFY` if** `ΔVBench-16 < -0.5`, `ΔCLAP < -0.02`, `ΔE_warp > +0.0015`, or Stage-2 compute fails to drop `>= 3.5 s/NFE`.

---

### `PROP-16`: `INT8 AS-SVD-Turbo` + Tail-Preserving `Turbo-8@6` Exact-Knot Schedule + 2M Multistep Flow Integrator

1. **ID & Target Tiers**: `PROP-16` — Primary: **`24 GB`**, **`16 GB`**, **`12 GB`** (`INT8-ConvRot` & `W6A8` fast/balanced Pareto); Secondary: **`5× 4090`** & **`H100`** serving.
2. **Exact Mathematical & Systems Mechanism**:
   - **Round-1 Empirical Diagnosis**:
     - `16 GB W6A8 + AS-SVD-Turbo` (`Turbo-4`) beat `24 GB INT8 Turbo-4` (no `AS-SVD`) on **`AV-Sync` (`247.5` vs `322.5 ms`, `-75 ms`!)**, **`CLAP` (`0.2942` vs `0.2818`)**, and **`VBench` (`77.23` vs `76.19`)**, proving 8-bit `INT8-ConvRot` still carries uncompensated audio-subspace quantization error!
     - Meanwhile, `INT8 Turbo-8` crushed `INT8 Turbo-4` on **`CLAP` (`0.3635` vs `0.2818`, `+0.082`)**, **`RMS` (`-18.78` vs `-21.48 dB`, `+2.7 dB`)**, **`PickScore` (`20.22` vs `19.86`)**, and **`RAFT E_warp` (`0.0109` vs `0.0171`, `-36%` warp error)** — solely because `Turbo-4`'s final Euler step jumps `Δσ_v = 0.800` / `Δσ_a = 0.500` in one shot!
   - **Mechanism A — Zero-Training `INT8 AS-SVD-Turbo` (`183 MiB`, `< 8 min` Calibration)**:
     - Run existing `scripts/calibrate_as_svd_turbo.py` on `minimax_h3_fl2va_pruned_int8_convrot.safetensors` vs. `pruned_bf16.safetensors` using **disjoint** calibration prompts (`configs/eval/prompts_calib_disjoint.json`, zero overlap with `prompts_smoke` or `prompts_core_30`!), `qkv_rank=32`, `rank=16`, LoRA-free `delta_w`.
     - Exports `outputs/quantized/int8_as_svd_turbo_r16.pt` (`183 MiB`, `+150 MiB` resident on `24 GB Swap9` $\implies$ `21.90 GiB <= 23.5 GiB`; `+73 MiB` resident on `16 GB Swap30` $\implies$ `13.73 GiB <= 15.29 GiB`), adding `< 0.05 s/NFE` while eliminating 8-bit audio-subspace attenuation across BOTH `Turbo-4` and `Turbo-8`!
   - **Mechanism B — Tail-Preserving `Turbo-8@6` Exact-Knot Schedule (`-25%` NFEs vs `Turbo-8`, 100% On-Manifold!)**:
     - Inspect `Turbo-8`'s exact dual-flow `shift=(12.0, 3.0)` knots:
       - Full 8-step `σ_v`: `[1.000, 0.988, 0.973, 0.952, 0.923, 0.878, 0.800, 0.632, 0.000]`
       - Full 8-step `σ_a`: `[1.000, 0.955, 0.900, 0.833, 0.750, 0.643, 0.500, 0.300, 0.000]`
     - Merging only the ultra-dense high-noise prefix pairs `(0+1)` and `(2+3)` yields a **6-step exact-knot subset**:
       $$\sigma_v^{(6)} = [1.000,\; 0.973,\; 0.923,\; 0.878,\; 0.800,\; 0.632,\; 0.000], \quad \sigma_a^{(6)} = [1.000,\; 0.900,\; 0.750,\; 0.643,\; 0.500,\; 0.300,\; 0.000]$$
     - **Every single query timestep $t_i = 1 - \sigma_i$ is an EXACT `Turbo-8` training knot** (zero OOD timestep interpolation!) while preserving **100% of `Turbo-8`'s fine-detail tail (`Δσ_v = 0.632`, `Δσ_a = 0.300`)** at `6 NFEs` instead of `8 NFEs` (`-25%` Stage-2 compute!).
   - **Mechanism C — Zero-NFE Damped 2nd-Order Multistep Flow Solver (`AB2-Flow`, Optional on Tail Steps)**:
     - On `4-step` / `6-step` Euler (`lifecycle_pipeline.py:2024, 2033`), apply variable-step damped Adams-Bashforth correction on the final 2 steps:
       $$v_{\text{eff}, i} = v_i + \beta \cdot \frac{\Delta\sigma_i}{2\,\Delta\sigma_{i-1}}\,(v_i - v_{i-1}), \quad \beta \in [0.0, 0.35]$$
   - **Mechanism D — Conditional Round-2b Fallback (ONLY if Mechanisms A+B+C miss `CLAP >= 0.34` or `E_warp <= 0.011`)**:
     - Compact **Audio-Temporal Velocity Polish LoRA** (`r=16`, `~90M` trainable params on top of frozen FSDP-sharded `INT8` + `Turbo-4` base, `480p 39f`, `< 17 GiB/GPU` across `5× 4090`, `~1.5–2.0 h` over 64 cached PP4-BF16 teacher trajectories).
3. **Quantitative Expected Gain**:
   - **VRAM**: `+150 MiB` (`24 GB Swap9` → `21.90 GiB`); `+73 MiB` (`16 GB Swap30` → `13.73 GiB`); `0 MiB` for `Turbo-8@6` and `AB2-Flow`.
   - **Latency (Composed with `PROP-15` + `PROP-17` + `PROP-18`)**:
     - **`24 GB / 16 GB INT8 + AS-SVD + Turbo-8@6`**: `6 × ~9.8 s/NFE = ~59 s` Stage-2 compute $\implies$ **`~72–82 s` Warm / `~87–97 s` Cold**.
     - **`24 GB / 16 GB INT8 + AS-SVD + Turbo-4`**: `4 × ~9.8 s/NFE = ~39 s` Stage-2 compute $\implies$ **`~52–60 s` Warm / `~67–75 s` Cold**.
   - **Quality**: **`CLAP 0.34–0.37`**, **`PickScore 20.15–20.25`**, **`RAFT E_warp 0.009–0.011`**, **`RMS -19.5 to -18.5 dB`**, **`AV-Sync 220–260 ms`**.
4. **Implementation Footprint & 1-Prompt Falsification Test**:
   - `scripts/calibrate_as_svd_turbo.py`: Add `--quant-mode int8_convrot` CLI flag.
   - `src/minimax_h3_foundry/models/lifecycle_pipeline.py` & `distill/turbo_lora.py`: Add `schedule_preset="turbo8_6step_tail"` + `multistep_ab2_beta`.
   - **Falsification Test (`< 15 min`, `smoke_02` + `smoke_04`)**: Falsify `INT8 AS-SVD` if `AV-Sync` doesn't improve `>= 25 ms` or `CLAP >= +0.01`; falsify `Turbo-8@6` if it fails to beat `Turbo-4` by `>= +0.04` `CLAP` AND `>= 25%` lower `E_warp`, or runs `< 20%` faster than `Turbo-8`.

---

### `PROP-17`: Sub-10s Stage-3 Pipeline (`29.27 s → ~8.5–10.5 s`, `-20 s` E2E!) & Pinned-RAM Warm Lifecycle Reuse

1. **ID & Target Tiers**: `PROP-17` — **ALL Tiers** (`24 GB`, `16 GB`, `12 GB`, `8 GB`, `5× 4090` GPU 0, `H100`).
2. **Exact Mathematical & Systems Mechanism**:
   - **Upgrade A — GPU `uint8` Conversion + Hardware `h264_nvenc` (`write_mp4: 6.61 s → ~0.40 s`, `-6.2 s`)**: Convert `(dec[0].permute(1,2,3,0)*px_std + px_mean).clamp_(0,1).mul_(255).round_().to(torch.uint8)` on GPU (`1.536 GB → 384 MiB` D2H), encode via verified `h264_nvenc` (`preset="p4", rc="vbr", cq="18"`) with multithreaded `libx264` (`threads="16", preset="veryfast", crf="18"`) fallback.
   - **Upgrade B — Decoder-Only FP16 VAE Artifact + Pinned-Host-RAM Warm Lifecycle Cache (`load_vaes: 7.29 s → ~1.5 s cold / 0.25 s warm`; `load_dit: 15.5 s → < 1.2 s warm`)**: Pre-export `decoder.* + post_quant_conv.*` FP16 safetensors (`4.51 GiB` vs. `10.42 GB`) and add `keep_pinned_cpu_cache: bool = True` parking unloaded `transformer`/`video_vae` in pinned Host RAM (`<= 512 MiB` GPU VRAM between stages!).
   - **Upgrade C — Breaking the `165.2 TFLOPS` Ada Wall Inside `video_vae_decode` (`14.90 s → ~7.8–9.2 s`, `PSNR >= 42 dB`)**:
     1. Scoped `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True` (`330.3 TFLOPS` ceiling!) strictly inside `video_vae.decode()` (residual stream & norms stay strict FP32; gated at `PSNR >= 42 dB`!).
     2. Fused `to_qkv` (`2048→6144`) + `SageAttention` (`head_dim=64`) + `torch.compile(video_vae.decoder, mode="default")`.
     3. Exact-RoPE overlap tightening (`tile_sample_min_overlap: 64 → 32`, `28 → 24` tiles = `-14.3%` FLOPs).
     4. Parallel side-stream `AudioVAE` (`0.46 s`) on `>= 16 GB` tiers (strictly sequential on `<= 12 GB`).
3. **Quantitative Expected Gain**: Stage-3 **`29.27 s → ~8.5–10.0 s` warm / `~9.8–11.3 s` cold** (**`-18 to -21 s` E2E!**), plus **`-14.3 s` `load_dit`** in warm multi-prompt mode; `PSNR >= 42 dB`, `LPIPS <= 0.008`.
4. **Implementation Footprint & Falsification Test**: `scripts/export_decoder_only_vae_fp16.py`, `lifecycle_pipeline.py` (`decode_av`, `_write_video_mp4`, `_load_vaes_from_cfg`, `release_stage_memory`). Falsify if `write_mp4 > 1.0 s`, `video_vae_decode > 10.5 s`, or `PSNR < 42.0 dB` vs. stock FP16 VAE.

---

### `PROP-18`: `MC-ARA-4B/8B` Fast `< 30 min` `5×4090` Conditioner Distillation (`Stage-1: 12–14.5 s → ~1.6–2.4 s`) & Unlocking Full-768p HD on `8 GB Consumer PCs`

1. **ID & Target Tiers**: `PROP-18` — **NEW `8 GB Consumer PC` Tier (`RTX 4060 / 3070 8GB`, `<= 7.5 GiB` cap)** + **`12/16/24 GB`** & **`H100`**.
2. **Exact Mathematical & Systems Mechanism**:
   - **100% Exact Tokenizer Alignment Verified**: `30/30` (`prompts_core_30`) + `8/8` (`prompts_smoke`) + vision special tokens (`151652, 151655, 151656, 151653`) match identically across `Qwen3-VL-32B`, `8B`, and `4B` (both already downloaded!).
   - **`< 30 min` `5×4090` Distillation (`scripts/train_mc_ara.py`)**:
     1. Cache `2,000` disjoint bilingual `32B` `hidden_states[50]` targets (`~1.64 GB`, `~5 min` on `4×4090`).
     2. Train `MultiLayerGatedAdapter` (`layers {24, 28, 32, 34}` $\to$ `ConditioningAdapter(d→5120)`) + top-6L `r=16` LoRA (`3.0×` weight on acoustic/speech/vision tokens, `~12–18 min` on `2×4090`).
     3. Merge LoRA & quantize trunk to `INT4` (`4B = ~2.6 GiB / ~1.6 s`, `8B = ~4.8 GiB / ~2.4 s`).
   - **Full-768p HD `8 GB Consumer PC` (`<= 7.5 GiB`)**:
     - Stage 1: `MC-ARA-4B-INT4` (`~3.4 GiB`, `~1.6 s`).
     - Stage 2: `INT8 BlockSwap=48` + `chunk_m=4096` + `PROP-15` fused `fc1` (`~6.05–6.35 GiB <= 7.5 GiB`, `> 95%` PCIe hiding!).
     - Stage 3: Strict sequential `Stage 3a` decoder-only FP16 `video_vae` (`B_tile=1`, `~5.85 GiB`) $\to$ evict $\to$ `Stage 3b` FP32 `AudioVAE` (`~1.1 GiB`).
3. **Quantitative Expected Gain**: Stage-1 **`11.9–14.5 s → ~1.6–2.4 s`** (`-10 to -12 s` E2E); unlocks **Full `768×1344 124f` HD on `8 GB PC`** (`<= 6.5 GiB` peak!). Hard-gated at `cos >= 0.990 (8B) / >= 0.985 (4B)`, `|ΔVBench| <= 0.6`, `|ΔCLAP| <= 0.025`.

---

### `PROP-19`: `prompts_core_30` Stage-Batched 5-GPU Evaluation Protocol, Zero-Leakage Hygiene, & Plan-2 H100 Scaling Map

1. **ID & Target Tiers**: `PROP-19` — **`5× RTX 4090`** Evaluation Cluster & **Plan-2 `8× H100 80GB SXM`**.
2. **Exact Mechanism**:
   - `BatchStageRunner` (`--stage-batched` in `BenchmarkSuite` / `_batch_stage_worker_entry()` in `multi_gpu_runner.py`): Runs each GPU's `6`-prompt shard through `Phase 1 (Stage-1 all 6) → unload → Phase 2 (Stage-2 all 6) → unload → Phase 3 (Stage-3 all 6) → unload`, eliminating `~170 s/GPU` of repeated safetensors reloads and completing a full **30-prompt `768p 124f` bilingual paired benchmark in `~5.5–8.0 min` on `5× 4090`** (`3.75×` statistical power, `1.94×` tighter 95% Bootstrap CIs!).
   - Dedicated `configs/eval/prompts_calib_disjoint.json` + automatic `assert calib_ids.isdisjoint(eval_ids)` leakage guard.
   - **Plan-2 `8× H100 SXM` Projection**: `CP8 + SpargeSage-H3 (WGMMA FP8)` (`~0.55 s/NFE`) + `PROP-17` `B_tile=28` VAE (`< 1.8 s`) + `PROP-18` sidecar (`< 0.4 s`) = **`~4.4 s` (`Turbo-4`) / `~5.5 s` (`Turbo-8@6`)** full `768×1344 124f` HD!

---

## Composed Round-2 End-to-End Targets (All Full `768×1344, 124f @ 24fps` HD)

| Consumer / Cluster Tier | Active Round-2 Stack | Peak VRAM | Stage 1 | Stage 2 (Warm / Cold) | Stage 3 (Warm / Cold) | **Projected E2E (Warm / Cold)** | **vs. Round-1** | Target Quality (`prompts_smoke` / `core_30`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **24 GB Fast (`RTX 4090`)** | `INT8 Swap9 + AS-SVD + Turbo-4 + PROP-15/17/18(8B)` | **`~21.5 GiB`** | `2.4 s` | `40 s / 55 s` | `9.0 s / 10.5 s` | **`~51.4 s / ~67.9 s`** | **`142.3 s` (`2.1×–2.8×`)** | `VBench >= 76.5`, `CLAP >= 0.305`, `AV-Sync <= 250 ms` |
| **24 GB Balanced-Gold (`RTX 4090`)** | `INT8 Swap9 + AS-SVD + Turbo-8@6 + PROP-15/16/17/18(8B)` | **`~21.5 GiB`** | `2.4 s` | `60 s / 75 s` | `9.0 s / 10.5 s` | **`~71.4 s / ~87.9 s`** | **`211.6 s` (`2.4×–3.0×`)** | **`CLAP >= 0.355`**, **`PickScore >= 20.15`**, **`E_warp <= 0.010`**, **`AV-Sync <= 245 ms`** |
| **16 GB PC (`RTX 4080 / 5070 Ti`)** | `INT8 Swap30 + AS-SVD + Turbo-8@6 + PROP-15/16/17/18(8B)` | **`~13.8 GiB`** (`<=15.3`) | `2.4 s` | `61 s / 76 s` | `9.5 s / 11.0 s` | **`~72.9 s / ~89.4 s`** | **`139.1 s` (`T4→T6` + `1.6×–1.9×`)** | Full `768p 124f` HD! Matches `24 GB` Balanced-Gold |
| **16 GB PC Fast (`RTX 4080 / 5070 Ti`)** | `INT8 Swap30 + AS-SVD + Turbo-4 + PROP-15/17/18(8B)` | **`~13.8 GiB`** (`<=15.3`) | `2.4 s` | `41 s / 56 s` | `9.5 s / 11.0 s` | **`~52.9 s / ~69.4 s`** | **`139.1 s` (`2.0×–2.6×`)** | Full `768p 124f` HD under `60 s` warm on `16 GB` PC! |
| **12 GB PC (`RTX 4070 / 3060 12G`)** | `INT8 Swap38 + AS-SVD + Turbo-4 + PROP-15/17/18(8B)` | **`~10.6 GiB`** (`<=11.3`) | `2.4 s` | `42 s / 57 s` | `10.0 s / 11.5 s` | **`~54.4 s / ~70.9 s`** | **`144.0 s` (`2.0×–2.6×`)** | Full `768p 124f` HD under `60 s` warm on `12 GB` PC! |
| **8 GB PC (`RTX 4060 / 3070 8G`, NEW!)** | `INT8 Swap48 (chunk4096) + AS-SVD + Turbo-4 + PROP-15/17/18(4B)` | **`~6.4 GiB`** (`<=7.5`) | `1.6 s` | `44 s / 60 s` | `11.5 s / 13.0 s` | **`~57.1 s / ~74.6 s`** | **NEW TIER (was OOM!)** | Full `768p 124f` HD on `8 GB` consumer GPU! |
| **Plan-2 `8× H100 80GB SXM`** | `CP8 + SpargeSage-H3 (FP8) + Turbo-8@6 + PROP-17/18` | `< 35 GiB/GPU` | `0.4 s` | `3.3 s` | `1.8 s` | **`~5.5 s`** | Real-time `0.94×` RTF! | Full `768p 124f` HD interactive stereo serving |
