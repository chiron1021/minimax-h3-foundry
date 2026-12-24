# MiniMax-H3 Foundry: Subagent B Round-5 Adversarial Audit (`PROP-29` – `PROP-32`, `v1.2.0`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Document**: `/home/chikaitian/project/minimax-h3-foundry/docs/research/subagent_a_round5_proposals.md`  
> **Verification Ground Truth**: Live source audit (`lifecycle_pipeline.py`, `multi_gpu_runner.py`, `scripts/export_ring_block_archive.py`), installed `AutoencoderKLMiniMaxH3Audio` (`diffusers==0.43.0`), exact `compute_shifted_sigmas(8, 12.0/3.0)` knot checks, and live `W4P2-INT8` quantization tests on real MiniMax-H3 `blocks.10.mlp.fc1` `B_4`-rotated weights.

---

## Executive Verdict Matrix

| Proposal | Verdict | Primary Audit Catch | Mandatory Fixes |
|---|---|---|---|
| **PROP-29** (`1+4 PP4-INT8` Ring Pipelining + Co-Res `4-GPU` VAE) | **CONDITIONAL** | 4-cycle NCCL deadlock risk + tail-wave `M < P` (`30 % 4 = 2`); `token_refiner` (`1.44 GiB`) CPU hoist; per-shard `propagate_adaln_timestep` | `Fix 29-1` – `29-3` |
| **PROP-30A/B** (`turbo8_4step_tail` + Silence-Attractor RF Anchor) | **GO** | Flow sign `+` verified exact; `1/σ_a` is `3.33×` stronger at `σ_a=0.30` (keep `gamma <= 1.12`); `.mode()[..., 8:-8]` `mu_sil` calibration; update `test_adaln_and_shapes.py` | `Fix 30-1` – `30-2` |
| **PROP-30C** (`AS-Distill-T4`) | **CONDITIONAL (DEFER)** | `torch._int_mm` has no autograd backward; defer strictly unless `30-A + 30-B` misses the 7-prompt collapse gate | `Fix 30-3` |
| **PROP-31** (`H3-MixW4` `W4P2-INT8` Zero-Swap `16 GB`) | **CONDITIONAL** | **Live real-weight catch**: `denom=120` with `e∈{0..3}, q∈[-7,7]` clips `5.52%` of weights! Switch to `e∈{0..4}, q∈[-8,7]` + offline MSE `s_row` search (`g=64/128`); **drop INT8 LoRA** (exact BF16 LoRA `1.24 GiB` still fits `Swap=0`!) | `Fix 31-1` – `31-3` |
| **PROP-32A** (`fc2` L2 Residual + Inter-Block `norm1` Fusion) | **Item 1 `GO` / Item 2 `NO-GO`** | `forward_residual_add` (`-387.5 MiB`) is clean & bit-exact; inter-block `norm1` fusion breaks `BlockSwap`/`PP4` hooks for only `~0.21 s` gain | `Fix 32-1` |
| **PROP-32B** (`StreamingNVENCWriter`) | **CONDITIONAL** | Compatible with `torch.compile(vae.decoder)`; **CRITICAL `pad_frames` bug**: must precompute `target_total_frames` and trim final chunk BEFORE NVENC encode | `Fix 32-2` |
| **PROP-32C** (`6 GB` Laptop Native `Ref2VA`) | **GO** | Weights & `export_ring_block_archive.py` verified compatible; `chunk_qkv_halves` + `forward_residual_add` keeps `S ≈ 39.8k` safely `<= 4.65 GiB` | `Fix 32-3` |

---

## 1. Audit of `PROP-29`: `1+4 PP4-INT8` Continuous Ring Pipelining + Co-Resident `4-GPU` VAE (**CONDITIONAL**)

### 1.1 NCCL Deadlock & Tail-Wave Proof
- **Deadlock Hazard**: Issuing blocking `dist.send(h, dst=1)` on Rank `0` concurrently with blocking `dist.send(pred, dst=0)` on Rank `3` forms a 4-cycle deadlock (`0->1->2->3->0`) whenever `M >= P = 4`.
- **Tail-Wave Hazard (`30 % 4 = 2`, `30 % 8 = 6`)**: On `Core-30`, the final wave has `M < P` (`M = 2`), where `(step - 1, mb)` has NOT yet exited Rank `3` when naive tick `step * M + mb` starts on Rank `0`!
- **Deadlock-Free Schedule**: Use tick stride `step_stride = max(M, P)` (`4` for `M <= 4`, `8` for `M = 8`). Item `(step, mb)` enters Rank `0` at tick `tau = step * step_stride + mb` and exits Rank `3` at `tau + (P - 1) <= (step + 1) * step_stride + mb - 1` ALWAYS. Execute ALL inter-rank P2P sends/recvs (`0->1`, `1->2`, `2->3`, `3->0`) at each tick boundary inside a **single `dist.batch_isend_irecv(ops)`** call (`ncclGroupStart/End`), guaranteeing **0 deadlocks** and **0 inter-step bubbles** for `M >= 4`.

### 1.2 Exact Co-Resident VRAM & Selective `ring.bin` Audit
- **VRAM per DiT GPU (`GPU 1..4`)**: `13` INT8+LoRA+AS-SVD blocks (`5.06 GiB`) + co-resident FP16 Video VAE (`4.51 GiB`) + Stage-2 activations (`~2.8 GiB`, or `1.9 GiB` during Stage-3 `B_tile=7`) + `M=8` static/latent states (`~0.35 GiB`) + NCCL/ctx (`~0.6 GiB`) = **`~13.3–14.2 GiB` alloc / `<= 15.5 GiB` reserved** (`> 8.5 GiB` headroom on 24 GB 4090) — **PROVIDED `token_refiner` (`1.44 GiB`) is run once per wave and hoisted to CPU!**
- **Selective `ring.bin` Loading**: Verified `export_ring_block_archive.py` stores per-block `AdalnTableModulation` (`table`, `t_grid`, `linear`), `QuantizedLinear`, `Turbo-8` LoRA, and `AS-SVD v2` self-contained inside each block's record in `*_ring.bin`. Only Rank `0` loads stem (`proj_in`, `audio_proj_in`, `context_embedder`, `token_refiner`, `rope`), and only Rank `3` loads tail (`PrunedSafeAdaLayerNormOut`, `proj_out`, `audio_proj_out`).

### Mandatory Fixes (`PROP-29`)
- **Fix 29-1 (`multi_gpu_runner.py`)**: Schedule continuous ticks with `step_stride = max(M, P)` and group ALL `0->1`, `1->2`, `2->3`, `3->0` P2P transfers at each tick boundary into one `dist.batch_isend_irecv(ops)` call (zero deadlock, handles tail waves `M < 4`).
- **Fix 29-2 (`multi_gpu_runner.py`)**: Precompute `token_refiner(context_embedder(prompt_embeds))` for all `M` microbatches on Rank `0` once per wave and move `token_refiner` to CPU before the denoising ticks (`-1.44 GiB` Rank 0 VRAM).
- **Fix 29-3 (`partition_transformer_from_ring_archive`)**: Stream ONLY `blocks[start:end)` via `os.preadv` straight to `cuda:{dit_gpus[r]}`, load stem ONLY on Rank `0` and tail ONLY on Rank `world_size - 1`, call `propagate_adaln_timestep(shard.blocks, unique_t, shard.norm_out)` per tick, and wire `_patch_fused_adaln_transformer_blocks`, `_RowChunkedFFNWrapper` (`PROP-20B/27A`), and `t±1` `SpargeSage-H3` onto every shard.

---

## 2. Audit of `PROP-30`: Zero-Collapse `4-Step` Audio Rescue (`30-A/B` **GO**, `30-C` **DEFER**)

### 2.1 Exact Sign & Knot Verification
- **Flow-Matching Sign Convention (VERIFIED CORRECT)**: In `lifecycle_pipeline.py:3761-3777`, `dt_a = aud_sigmas[i] - aud_sigmas[i+1] > 0` (positive!) and `aud_rows = x_t_a + dt_a * a_v`, so velocity points noise-to-clean ($v = x_0 - \epsilon$) and **$\hat{x}_0 = x_{t,a} + \sigma_a v_a$ (PLUS sign — Subagent A's sign is 100% exact!)**.
- **Scaling Magnitude Catch (`1 / σ_a`)**: Subagent A's $v_a^{\text{resc}} = v_a + \frac{\gamma_i - 1}{\sigma_a}(\hat{x}_0 - \mu_{\text{sil}})$ produces exact convex interpolation toward $\hat{x}_0^{\text{resc}} = \mu_{\text{sil}} + \gamma_i(\hat{x}_0 - \mu_{\text{sil}})$ on the final step ($\Delta\sigma_a = \sigma_a$), which is **`3.33×` stronger at `σ_a = 0.30`** than Round-2's `v_signal_only`! Keep `gamma_i` conservative (`[1.0, 1.0, 1.04, 1.08]`, hard cap `<= 1.25`) and guard `sigma_a >= 1e-3`.
- **Exact Knots Verified Live**:
  - `turbo8_4step_tail_a` (`[0, 3, 6, 7, 8]`): `sv = [1.0, 0.952381, 0.800000, 0.631579, 0.0]`, `sa = [1.0, 0.833333, 0.500000, 0.300000, 0.0]`.
  - `turbo8_4step_tail_b` (`[0, 2, 5, 7, 8]`): `sv = [1.0, 0.972973, 0.878049, 0.631579, 0.0]`, `sa = [1.0, 0.900000, 0.642857, 0.300000, 0.0]`.

### Mandatory Fixes (`PROP-30`)
- **Fix 30-1 (`scripts/calibrate_audio_silence_anchor.py` & `lifecycle_pipeline.py`)**: Encode `torch.zeros(2, 1, 165333)` through `AutoencoderKLMiniMaxH3Audio.encode(...).latent_dist.mode()` (deterministic mode, NOT `.sample()`!), discard 8 edge frames (`[..., 8:-8]`) to avoid Conv1d padding transients, normalize with `(z - latents_mean) / latents_std`, and average over `(0, 2)` to obtain `mu_sil: (32,)`. Broadcast as `(1, 1, 32)` with `sigma_a >= 1e-3` guard and `gamma_i` clamped to `[0.95, 1.25]`.
- **Fix 30-2 (`tests/test_adaln_and_shapes.py`)**: Update deploy YAML contract test to accept `schedule_preset in ("turbo8_4step_tail_a", "turbo8_4step_tail_b")` with `steps == 4` and `"8step" in str(lora).lower()`.
- **Fix 30-3 (`PROP-30C` Gate)**: Defer `AS-Distill-T4` strictly unless `30-A + 30-B` misses the 7-prompt collapse gate (`<= 2/7`). If ever triggered, train via single-step velocity matching at `512p 39f` with custom backward/STE on `QuantizedLinear` (since `torch._int_mm` has no autograd backward).

---

## 3. Audit of `PROP-31`: `H3-MixW4` (`W4P2-INT8`) Zero-Swap `16 GB` PC (**CONDITIONAL**)

### 3.1 Live Quantization Test on Real MiniMax-H3 `blocks.10.mlp.fc1` (`B_4`-Rotated)
Testing Subagent A's exact formula against real `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (`blocks.10.mlp.fc1.weight`, `1024 × 5376`) immediately exposed a **scale/clipping bug**:

| `W4P2` Variant (`g = 128`) | `max\|int8\|` | Clipped Weights | `W_relL2` ↓ | `W_cos` ↑ | `Y_cos` ↑ |
|---|---:|---:|---:|---:|---:|
| Subagent A (`denom=120, e∈{0..3}, q∈[-7,7]`) — **BUGGY** | `56` | **`5.520%`** | `0.1624` | `0.98830` | `0.98810` |
| Fixed 2-bit shift (`denom=56, e∈{0..3}, q∈[-7,7]`) | `56` | `0.000%` | `0.1584` | `0.98786` | `0.98759` |
| **Fixed 3-bit shift (`denom=120, e∈{0..4}, q∈[-8,7]`)** | **`128`** | **`0.002%`** | **`0.1488`** | **`0.98925`** | **`0.98920`** |
| Reference ideal FP16-scale INT4 (`g = 128`) | N/A | `0.000%` | `0.1172` | `0.99342` | `0.99322` |

- **Why Standalone INT8 LoRA Is Unnecessary**: Unpacked block-diagonal GPU BF16 LoRA across all 50 DiT blocks is only **`1.24 GiB`**. Keeping exact BF16 LoRA puts total `H3-MixW4` GPU weights at **`11.87 GiB`** + `2.1 GiB` activations (`chunk_qkv_halves=True`) = **`13.97 GiB` alloc / `<= 15.0 GiB` reserved (`Swap=0` STILL FITS `15.29 GiB`!)** with zero LoRA drift and 100% compatibility with `fc2` `lora_a_rot_buf`!

### Mandatory Fixes (`PROP-31`)
- **Fix 31-1 (`triton_w4p2.py`)**: Replace `denom=120, e∈{0..3}, q∈[-7,7]` with **`e ∈ {0,1,2,3,4}` (3-bit shift), signed 4-bit `q ∈ [-8, 7]`, `s_row = max|W| / 120.0` (clamped `q << e ∈ [-128, +112]`)**, PLUS offline per-row 3-point MSE scale search `s_row * {0.85, 1.0, 1.15}` during export. Test `g = 64` vs `g = 128` on the layer gate (`Y_cos >= 0.991`).
- **Fix 31-2 (Keep Exact BF16 LoRA)**: Drop standalone per-row INT8 LoRA; retain exact BF16 `lora_a_buf` / `lora_b_buf` (`1.24 GiB` GPU, preserving `fc2` `lora_a_rot_buf` fusion).
- **Fix 31-3 (Automatic Quality Fallback)**: Enforce the `Smoke-8` `16 GB` `Swap=0` gate (`ΔVBench <= 0.50`, `0/8` collapse); if interior Attn W4P2 breaches `ΔVBench > 0.50`, automatically fall back to **FFN-Only W4P2 + All-Attn INT8** (`13.8 GiB` weights, `Swap=6` on `16 GB`).

---

## 4. Audit of `PROP-32`: L2 `fc2` Residual + `StreamingNVENCWriter` + `6 GB` `Ref2VA`

- **`32-A` Item 1 (`_RowChunkedFFNWrapper.forward_residual_add`) — GO**: Eliminating `387.5 MiB` `ff_out` via L2-resident chunk accumulation into `residual[0, s:e]` is bit-exact and BlockSwap-safe (`Fix 32-1`: ship Item 1 ONLY).
- **`32-A` Item 2 (Inter-block fused `fc2-res + next norm1`) — NO-GO**: Violates `BlockSwapManager` hook boundaries and `PP4` stage partitioning for only `~0.21 s` theoretical gain (`38 GB / 900 GB/s`); discard cleanly.
- **`32-B` (`StreamingNVENCWriter`) — CONDITIONAL**:
  - Verified `_decode_video_streaming_uint8()` (`lifecycle_pipeline.py:1211-1274`) calls `video_vae._decode_clip()` -> `video_vae.decoder(...)`, which IS **100% compatible with `torch.compile(video_vae.decoder)`** on `24 GB`!
  - **Fix 32-2 (CRITICAL `pad_frames` Truncation Bug)**: `_decode_video_streaming_uint8()` trims `pad_frames` AFTER the chunk loop (`lines 1264-1272`). Precompute exact `target_total_frames = total_raw_frames - pad_frames` upfront and slice each chunk to `chunk[:max(0, target_total_frames - frames_emitted)]` BEFORE pushing to `StreamingNVENCWriter`! Enforce `h >= 160 & w >= 160`, pass `gpu=str(gpu_index)`, re-raise worker exceptions on `.close()`, and only overlap `audio_vae.decode()` when `vram_cap_mib > 9000`.
- **`32-C` (`6 GB` Laptop Native `Ref2VA`) — GO**:
  - Verified `minimax_h3_ref2va_pruned_int8_convrot.safetensors`, `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors`, and `scripts/export_ring_block_archive.py` are ready.
  - **Fix 32-3**: Keep `chunk_qkv_halves: true`, `vae_block_swap_blocks: 12`, `vae_streaming_uint8: true`, and `forward_residual_add` enabled in `pc_6gb_sim_r5_ref2va_diskring_mcara8b_w4_turbo4.yaml` so longer `Ref2VA` sequences (`S ≈ 38.8k–39.8k`) stay strictly `<= 4.65 GiB` VRAM & `<= 12 GiB` Host RAM under `max_mem_fraction: 0.229`.
