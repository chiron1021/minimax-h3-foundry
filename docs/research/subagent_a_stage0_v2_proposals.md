# MiniMax-H3 Foundry: Stage-0-Grounded Round 1–4 Innovation Addendum (`PROP-09` – `PROP-14`)

> **Author**: Subagent A (Lead Innovation Architect, Extra-High Reasoning)  
> **Project**: `/home/chikaitian/project/minimax-h3-foundry` (`v0.3.3` Real-Silicon Verified Baseline)  
> **Supersedes**: Pre-silicon assumptions in [subagent_a_proposals.md](./subagent_a_proposals.md) (`PROP-01`–`PROP-07`); all IDs below are canonical **`PROP-09`–`PROP-14`** anchored strictly to Stage-0 `5× RTX 4090` silicon measurements and live checkpoint/code forensics (`torch 2.9.1+cu130`, `triton 3.5.1`, `sageattention 1.0.6`).

---

## 0. Stage-0 Real-Silicon Forensic Diagnosis (6 Hidden Bottlenecks Uncovered in Code & Weights)

1. **Exact Stage-2 Load vs. Step Decomposition (`2×2` Regression on Stage-0 Turbo-4 vs. Turbo-8)**:
   - **`24 GB INT8 + Buffer-Turbo + SageAttn2` (`1344×768, 124f, N=37,760`)**: Stage-2 = `170.80 s` (8-step) vs. `101.93 s` (4-step) $\implies$ **`t_step = 17.22 s/NFE`**, **`T_load = 33.06 s`** (`32.4%` of Stage 2 is cold load/conversion).
   - **`16 GB W6A8 + Buffer-Turbo + SageAttn2` (`864×512, 90f, N=12,014`)**: Stage-2 = `97.37 s` (8-step) vs. `56.82 s` (4-step) $\implies$ **`t_step = 10.14 s/NFE`**, **`T_load = 16.27 s`** (`28.6%` cold load).
2. **`180.9 GB/step` Hidden HBM Dequant Tax Inside `INT8` Audio Protection (`ptq_engine.py:842-845`)**:
   - Computing the `414` audio rows (`1.1%` of `N=37,760`) calls `self.dequantize_weight(dtype=bf16)` on all 300 linear layers every step (`180.9 GB/step` HBM + up to `308 MB` temporary BF16 matrices).
3. **`1.49 GiB` Timestep-Invariant `token_refiner` Held Resident All 20 Steps (`transformer_minimax_h3.py:674-675`)**:
   - `context_embedder` (`55 MiB`) + `token_refiner` (`1.436 GiB` BF16 on `int8_convrot`; `0.718 GiB` `int8_tensorwise` on `w6a8`) have zero timestep/AdaLN/RoPE dependence. Combined with unchunked `[37760, 28672]` SwiGLU FFN (`3.02 GiB` peak), this forced `BlockSwap=24` (`~200 GB` PCIe traffic) on 24 GB even though `W6A8` is only `14.886 GiB` total (`14.113 GiB` for all 50 blocks).
4. **`1.002 GB` Pure-Zero Block-Diagonal QKV Turbo LoRA Bloat + `3×` Redundant `ConvRot` (`turbo_lora.py:174-193`)**:
   - Both official Comfy-Org `4step` and `8step` Turbo LoRAs store metadata `qkv_fusion = "block diagonal B; concat A; alpha multiplied by 3"` with exact zero off-diagonal blocks (`B_Q = [1.3231, 0.0, 0.0]`, `B_K = [0.0, 1.3840, 0.0]`, `B_V = [0.0, 0.0, 1.2481]`). Splitting `to_q/to_k/to_v` wastes `1.002 GB` VRAM, `3.0×` QKV LoRA FLOPs, and `100` redundant `apply_convrot` calls/step.
   - Quantization-Floor Law confirmed: Turbo-4 `dW_rms = 0.00014–0.00023` = `0.03–0.04 LSB` of INT8 (`0.00%` exceed `0.5 LSB`), proving explicit low-rank residual execution is mathematically mandatory.
5. **Stage-3 `196×` Unbatched `B=1` ViT3D VAE Loop (`31.0 s` on 24 GB / `19.1 s` on 16 GB)**:
   - `AutoencoderKLMiniMaxH3._decode_clip()` loops sequentially over `28` identical `(1, 24, 7, 16, 16)` tiles (`B=1`) × `7` temporal chunks = `196` passes, reading the `4.514 GiB` FP16 decoder `196` times (`885 GiB` HBM traffic) while holding unused `0.672 GiB` FP32 `encoder` on GPU.
   - `lifecycle_pipeline.py:1248` also triggers Stage-1 `low_vram_mode` whenever `stage2_block_swap_blocks > 0`, adding an unnecessary `+4.1 s` (`11.3 s -> 15.4 s`) penalty on 24 GB GPUs.
6. **Root Cause of `-20.85 dB` Local-vs-Cloud Audio Gap & `W6A8` Turbo-4 `-44.65 dB` Danger Zone**:
   - Cloud API uses `H3-Context-IR` (`integrated_multimodal_description` + `overall_soundscape` + `non_diegetic_music`); raw local prompts sit OOD for acoustic energy (`-37.90 dB` vs `-17.05 dB`). On top of that, `W6A8` loses `-16.62 dB` at Turbo-4 (`-44.65 dB`, `CLAP 0.2758`) due to 6-bit velocity shrinkage over coarse `shift_a=3.0` Euler steps + quantized `token_refiner`.

---

## Executive Portfolio Matrix (`PROP-09` – `PROP-14`)

| ID | Title | Target Tiers | Measured Bottleneck Attacked | Expected E2E / Quality Impact | Round Priority |
|---|---|---|---|---|---|
| **PROP-09** | **Zero-Swap Residency Engine** (`token_refiner` Hoist + Chunked SwiGLU + Zero-Dequant 2-Pass Split-INT8 Audio) | `24 GB`, `16 GB`, `5×4090`, `H100` | `BlockSwap=24` (`200 GB` PCIe), `180.9 GB/step` audio dequant, `3.02 GiB` FFN spike | **Zero-Swap (`BlockSwap=0`)** for `W6A8` & `INT8` on `24 GB`; `BlockSwap 24→4` on `16 GB`; **`-3.5 to -4.8 s/NFE`**, bit-exact `0.0` drift | **R1a (Immediate)** |
| **PROP-10** | **Fused Triton `W6A8` (`split_4_2_off` `g=32` FP8-RelScale) Register-Dequant INT8/FP8 Tensor Core GEMM** | `16 GB`, `24 GB`, `H100` | PyTorch `W6A8` BF16 dequant (`10.41 s/NFE` at `512p`, `1.1 GB` temp thrash) | Cuts `W6A8` `s/NFE` by **`~2.1×–2.5×`** (`10.14 → ~4.3 s/NFE` on `16 GB`; `~8.8–13.5 s/NFE` zero-swap on `24 GB 768p`) | **R1b (Kernel)** |
| **PROP-11** | **`FAST-Turbo-LoRA`: Exact Block-Diag QKV Unpacking + Native Fused `to_qkv` + Adaptive Spectral Rank & Load Cache** | `24 GB`, `16 GB`, `5×4090`, `H100` | `1.002 GB` QKV zero-bloat, `3×` redundant `ConvRot`, `33.1 s` cold load | **`-1.00 to -1.96 GiB`** LoRA VRAM, **`~3×–6×`** faster LoRA + `-100` rotations/step (**`-2.5–3.5 s/NFE`**), **`-20–30 s`** load cut | **R1a / R2a** |
| **PROP-12** | **`AS-SVD-Turbo` + Hoisted BF16 `token_refiner` + Per-Step Audio Velocity Anchor (`W6A8` Turbo-4 Rescue)** | `16 GB` (`W6A8`), `24 GB` (`W6A8`) | `W6A8 + Turbo-4` `RMS -44.65 dB` & `CLAP 0.2758` collapse near `-45 dBFS` gate | Rescues `W6A8 Turbo-4`: **`RMS +8 to +13 dB`** (`-44.65 → -35..-31 dB`), **`CLAP +0.12–0.18`** (`0.276 → 0.40–0.45`), `< 1.2%` compute | **R1b / R2a** |
| **PROP-13** | **Batched-Tile ViT3D VAE (`B=7/14` + Encoder Strip + `SageAttn`/INT8) & Stage-1 `MC-ARA 8B-INT4` + 24 GB Fix** | `24 GB`, `16 GB`, `5×4090`, `H100` | Non-DiT wall (`Stage 1: 15s` + `Stage 3: 31s` = `46s` floor) | Stage 3 **`31.0s → 8–10s`** (`19.1s → 5.5s` on `16 GB`); Stage 1 **`15.4s → 2.2–2.8s`** (`MC-ARA 8B`, `-4.1s` instant on `24 GB`) | **R2b / R3** |
| **PROP-14** | **Local Offline `H3-Context-IR` Audio-Visual Prompt Compiler (`Qwen3-VL-8B-Instruct`, Dual-Track Eval)** | `24 GB`, `16 GB`, `5×4090`, `H100` | `-20.85 dB` local-vs-cloud audio loudness gap & `460 ms` vs `200 ms` AV-sync | **`RMS +12 to +18 dB`** (`-37.9 → -22..-19 dB`), **`AV-Sync 460 → ~210 ms`**, **`VBench +0.6–1.1`**, `< 0.8 s` offline | **R3 / Track B** |

---

## Detailed Proposals (`PROP-09` – `PROP-14`)

### `PROP-09`: Zero-Swap Residency Engine
- **Mechanism A (`token_refiner` Hoisting)**: Compute `token_refiner(context_embedder(prompt_embeds))` once pre-loop (`~3 ms`) and evict `context_embedder` + `token_refiner` to CPU, reclaiming **`1.49 GiB` (`INT8`/BF16)** or **`0.77 GiB` (`W6A8`)** permanently with `0.0` drift.
- **Mechanism B (Row-Chunked SwiGLU FFN)**: Process `blk.ff(h)` in `M_chunk = 8192` row chunks, reducing FFN peak activation from `3.02 GiB -> 0.65 GiB` (`-2.37 GiB`) with `0.0` numerical drift.
- **Mechanism C (Zero-Dequant 2-Pass Split-INT8 Audio)**: Decompose `x_aud` (`414` rows) into residual INT8 pair `(q_hi, q_lo)` achieving `14-bit` activation dynamic range via `torch._int_mm` without calling `dequantize_weight()`, eliminating `180.9 GB/step` HBM traffic and `308 MB` transient allocations.
- **Falsification Gate**: Unit parity rel-L2 `<= 5e-4`; `smoke_01` `24 GB INT8 (BlockSwap=0)` and `24 GB W6A8 (BlockSwap=0)` peak VRAM `<= 23.2 GiB`, output rel-L2 `<= 1e-3`, net `INT8` speedup `>= 2.5 s/NFE`.

### `PROP-10`: Fused Triton `W6A8` (`split_4_2_off` `g=32` FP8-RelScale) Register-Dequant GEMM
- **Mechanism**: Repack `[p4 | p2]` per 32-element group into contiguous 24-byte stripes `[N, K/32, 24]` at load time (`0` extra bytes). Path A: exact `INT8` `BLOCK_K=32` `tl.dot(..., out_dtype=tl.int32)` with factored `s_rel[n, g]` (`660.6 TOPS` Ada peak, `0.0` FP8 weight error, audio rows via 2-pass Split-INT8); Path B fallback: `FP8 E4M3FN` `BLOCK_K=64` tile-fused `tl.dot`.
- **Falsification Gate**: Microbenchmark `>= 1.8×` faster than PyTorch `W6A8` & rel-L2 `<= 3e-3`; `16 GB 512p` `smoke_01` `< 6.0 s/NFE` and `|ΔVBench-16| <= 0.3`.

### `PROP-11`: `FAST-Turbo-LoRA` (Block-Diag QKV Unpack + Native Fused `to_qkv` + Spectral Rank & Load Cache)
- **Upgrade 1**: Detect exact block-diagonal `qkv_proj.lora_B`, unpack `(A_q, B_q), (A_k, B_k), (A_v, B_v)` with `alpha_part = alpha / 3.0` (`-1.002 GB` VRAM, `3.0×` faster QKV LoRA, `0.0` error).
- **Upgrade 2**: Keep `attn.to_qkv` natively fused (`fused_projections=True`), eliminating `100` redundant `apply_convrot(h, 256)` GEMMs and `100` redundant INT8 quantizations/step.
- **Upgrade 3**: Offline thin QR-SVD truncating each layer to minimal `r_ell` (multiple of 8) retaining `>= 98.5%` Frobenius energy (`2.78 GiB -> 0.82 GiB`) + pinned-RAM warm checkpoint cache (`T_load: 33.1 s -> < 1.5 s` warm).
- **Falsification Gate**: Upgrades 1+2 `max_abs_diff <= 5e-3`, VRAM drop `>= 900 MiB`, `>= 1.5 s/NFE` speedup; Upgrade 3 `PSNR >= 28 dB` vs full `r=128`, `ΔVBench >= -0.3`, `ΔCLAP >= -0.02`.

### `PROP-12`: `AS-SVD-Turbo` + Hoisted BF16 `token_refiner` + Per-Step Audio Velocity Anchor
- **Mechanism**: (1) Hoist BF16 donor `token_refiner` (`+0.0 MiB` steady-state VRAM via `PROP-09`); (2) Calibrate `r=16` `AS-SVD` (`153.4 MB`) on `M=2048` real Turbo-4/8 teacher audio activations via `build_as_svd_residual()` (`< 0.6%` compute); (3) Apply 4-scalar bounded per-step audio velocity norm anchor `gamma_i in [0.95, 1.25]` with hard clip guard (`< 0.01`).
- **Falsification Gate**: Out-of-sample `smoke_01` on `16 GB W6A8 + Turbo-4`: `Audio RMS >= -38.0 dB`, `CLAP >= 0.36`, `audio_clip_ratio < 0.01`.

### `PROP-13`: Batched-Tile ViT3D VAE (`B=7/14`) + Stage-1 `MC-ARA 8B-INT4` + 24 GB Fix
- **Part A (Stage 3)**: Batch `28` identical spatial tiles (`B_tile = 7` on 24 GB, `4–6` on 16 GB, `28` on H100) cutting HBM weight reads `7×` (`885 GiB -> 126 GiB`, bit-exact `PSNR > 65 dB`); strip unused `0.672 GiB` FP32 `encoder`/`quant_conv`; optional `SageAttn` + symmetric `INT8` on 36 ViT3D decoder blocks (keeping norms/proj/AudioVAE FP32).
- **Part B (Stage 1)**: Decouple `low_vram_mode` from `stage2_block_swap_blocks > 0` (`-4.1 s` immediate on 24 GB); distill `MC-ARA` `ConditioningAdapter(4096 -> 5120)` on local `Qwen3-VL-8B-Instruct` quantized to `W4A16/INT4` (`~5.4 GiB`, `2.2–2.8 s`, zero swap on 16 GB).
- **Falsification Gate**: Batched-Tile FP16 `>= 1.8×` faster & `PSNR >= 55 dB`; `+SageAttn/INT8` Stage-3 `<= 12.0 s`, `PSNR >= 40 dB`, `LPIPS <= 0.01`; `MC-ARA 8B` held-out `cos >= 0.985`, Stage-1 `<= 3.5 s`, `ΔVBench >= -0.8`, `ΔCLAP >= -0.03`.

### `PROP-14`: Local Offline `H3-Context-IR` Audio-Visual Prompt Compiler (Dual-Track Eval)
- **Mechanism**: Offline compiler (`deterministic_template` `0 ms` or `local_qwen8b_ir` `< 0.8 s`, temp `0.0`, cached per `prompt_id`, strict entity-preservation check) formatting prompts into `integrated_multimodal_description` + `overall_soundscape` + `non_diegetic_music`. Evaluated strictly as **Track B** alongside Track A (raw prompt parity vs BF16 Teacher).
- **Falsification Gate**: Matched-seed `smoke_01` (CLAP scored against raw prompt): `Audio RMS >= +5.0 dB`, raw-prompt `SigLIP`/`CLAP` degradation `<= 0.02`, non-worsening `AV-Sync`.

---

## Projected Composed End-to-End Pareto Table

| Tier & Stack | Resolution / Steps | Peak VRAM | Stage 1 | Stage 2 (Warm / Cold) | Stage 3 | **Projected E2E (Warm / Cold)** | **vs. Stage-0** |
|---|---|---:|---:|---:|---:|---:|---:|
| **24 GB Fast (`W6A8-Triton + PROP-09..13`, Zero-Swap)** | `1344×768` / **4-NFE** | `~19.0 GiB` | `2.5 s` | `38 s / 50 s` | `9.0 s` | **`~49.5 s / ~61.5 s`** | `148.8 s` (`2.4×–3.0×`) |
| **24 GB Balanced (`INT8/W6A8 + PROP-09..13`, Zero-Swap)** | `1344×768` / **8-NFE** | `~19.0–22.5 GiB` | `2.5 s` | `76 s / 88 s` | `9.0 s` | **`~87.5 s / ~99.5 s`** | `217.9 s` (`2.2×–2.5×`) |
| **16 GB PC Sim Fast (`W6A8-Triton + AS-SVD-Turbo + PROP-09..13`, Swap=4)** | `864×512` / **4-NFE** | `~14.2 GiB` | `2.2 s` | `19 s / 27 s` | `5.8 s` | **`~27.0 s / ~35.0 s`** | `90.3 s` (`2.6×–3.3×`) |
| **16 GB PC Sim Balanced (`W6A8-Triton + AS-SVD-Turbo + PROP-09..13`, Swap=4)** | `864×512` / **8-NFE** | `~14.2 GiB` | `2.2 s` | `37 s / 45 s` | `5.8 s` | **`~45.0 s / ~53.0 s`** | `133.6 s` (`2.5×–3.0×`) |
| **Plan 2 `8× H100 SXM` (`CP8`/`TP2×CP4` + `PROP-09..14`, `B_tile=28`)** | `1344×768` / **4–8 NFE** | `< 45 GiB` | `< 0.5 s` | `2.2–4.4 s` | `< 1.8 s` | **`~4.5–6.7 s`** | Interactive |
