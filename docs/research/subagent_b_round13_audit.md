# Subagent B — Round-13 (`v2.0.0` Major Milestone) Adversarial Feasibility, Kernel Math & Code-Line Audit (`PROP-61` – `PROP-64`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round13_proposals.md` (`PROP-61` – `PROP-64`)  
> **Audited Codebase**: `v1.9.0` (`src/minimax_h3_foundry/`, `triton_int8_epilogue.py`, `ptq_engine.py`, `lifecycle_pipeline.py`, `multi_gpu_runner.py`)

---

## Executive Verdict Table

| Sub-Proposal | Component | Verdict | Key Finding / Mandatory Action |
|---|---|---|---|
| **`PROP-61A`** | Fused `Int32 + LoRA → SwiGLU → B4 → INT8` (DiT `FFN`) | **`APPROVE WITH FIXES`** | Avoid `M_blk=32` register spill (live bench verified `M_blk=16, R_sub=32, num_stages=1` hits **`12.20 ms/blk`** at `cm=4096` with `0 MiB` `fc1_lora_buf`, OR Path 1 fallback for non-32 ranks) + exact 414-row audio `Split-INT8 + AS-SVD + BF16 LoRA` (`Fix 61-1`). |
| **`PROP-61B`** | Fused `Int32 + Block-Diag-3 LoRA + QKNorm + RoPE → HND` (`to_qkv`) | **`APPROVE WITH FIXES`** | Output reusable `56 MiB` `v_slice_bf16` per slice for `Zone-B1` online LSE (`Fix 61-2`); use Path 1 (`168 MiB` cuBLAS LoRA) + exact `[0:ta_len)` pass; note `16 GB` saves `~424 MiB` total, NOT `1.8 GiB` (`Fix 61-3`). |
| **`PROP-61C`** | 1-Pass L2-Resident `triton_fused_b4_quant_int8` | **`APPROVE WITH FIXES`** | Chunk `2048/4096` to keep `rot_buf <= 56 MiB`, clear scratch in `release_stage_memory()`, keep `m_pad` zero rows (`Fix 61-4`). |
| **`PROP-61D`** | `7.3×` Vectorized `pool_vid_kv_logm` | **`APPROVE`** | Exact `max_diff == 0.0`, `0 MiB` scratch, `-0.37 s` 1-GPU / `-0.09 s/vid` PP4 (`Fix 61-5`). |
| **`PROP-62A`** | Continuous Minimax `(DP + TP)` Tail-Drain Split | **`APPROVE WITH FIXES`** | **Pre-warm BOTH `tile_bsz=14` AND `tile_bsz=7`** at startup to avoid `+18 s` Inductor compile stall on `tp_items` (`Fix 62-1`). |
| **`PROP-62B`** | `16 GB` `Swap` Reduction + Gated `W4P2 to_out.0` | **`APPROVE WITH FIXES`** | Realistic target: `Swap 14 → 12` (`61A+61B`) or **`Swap = 8–9`** with gated `W4P2 to_out.0` (`-832 MiB`, `Fix 62-2`). |
| **`PROP-62C`** | `6 GB` Stage-3 `chunk_m = 4096` + `61C` | **`APPROVE`** | `~4.61–4.70 GiB <= 5.386 GiB` (`~815 MiB` headroom, `Fix 62-3`). |
| **`PROP-63A`** | Zero-NFE `LaFreq-Boost` | **`APPROVE WITH FIXES`** | Use exact sign `x0_hat = x_t + sigma * v`, `mode="replicate"` padding, apply directly to final `video_latents` (`Fix 63-1`). |
| **`PROP-63B`** | Fleet `3V + 4A` Rollout | **`APPROVE`** | Zero risk (`5×4090 ~7.6 s`, `24 GB ~33.5 s`, `PickScore >= 19.47`, `0/30`). |
| **`PROP-64`** | Native `Ref2VA-12` `v2.0.0` Upgrade | **`APPROVE WITH FIXES`** | `6 GB` S2 peaks `~5.22 GiB` (`Swap=47` fallback `5.00 GiB` if `> 5.30 GiB`, `Fix 64-1`); zero FL2VA `AS-SVD` & neutral `[1,1,1,1]` gain. |

---

## 1. Detailed Audit of `PROP-61` (Bit-Exact Stage-2 Triton Kernel Fusion Suite)

### 1.1 `PROP-61A` (DiT `FFN`: `Int32 + LoRA → SwiGLU → B4 → INT8`) — `Fix 61-1`
- **`Fix 61-1a`**: Avoid `M_blk=32` SM89 SRAM overflow (`282 KB > 101 KB`); use live-verified `M_blk=16, R_sub=32, num_stages=1` (`12.20 ms/blk` at `cm=4096`, `0 MiB` `fc1_lora_buf`) when `R % 32 == 0`, with Path 1 fallback (`cm=2048`, `56 MiB` L2-resident `rot_fp16`) for general ranks.
- **`Fix 61-1b`**: Preserve 100% exact `Split-INT8 + AS-SVD v3 + BF16 LoRA` on protected chunk-0 audio rows `[loc_a0:loc_a1)` via a tiny `~414`-row exact pass (`< 0.08 ms`), feeding exact `aud_rot_bf16` into `fc2.forward_from_prequant(...)` and overwriting `q_mid[a0:a1], s_mid[a0:a1]`.

### 1.2 `PROP-61B` (DiT `to_qkv`: `Int32 + Block-Diag-3 LoRA + QKNorm + 3D-RoPE → HND`) — `Fix 61-2`, `Fix 61-3`
- **`Fix 61-2`**: When `use_direct_fp16_v=True`, write reusable `56 MiB` `v_slice_bf16` (`[1, 56, 4096, 128]`) alongside `v_hnd[:, :, s0:s1]` (`fp16`) for exact `Zone-B1` online FlashAttention-2 LSE.
- **`Fix 61-3`**: Compute `[0:ta_len)` via exact `_aud_mm() + block_diag_3_lora` (`< 0.08 ms`); use Path 1 (`168 MiB` reusable cuBLAS LoRA buffer) on video slices to avoid QKNorm+RoPE register spilling. Note `16 GB` (`chunk_qkv_halves=True`) saves `~424 MiB` total (not `1.8 GiB`).

### 1.3 `PROP-61C` & `PROP-61D` — `Fix 61-4`, `Fix 61-5`
- **`Fix 61-4`**: Chunk internally at `2048` (`K >= 7168`) or `4096` (`K <= 5376`) keeping `rot_buf <= 56 MiB < 72 MiB` L2, clear caches in `release_stage_memory()`, and preserve zero-padded rows `[m_orig:m_pad]`.
- **`Fix 61-5`**: Zero-copy `view(..., g_h, h_p//g_h, g_w, w_p//g_w, D).mean(dim=(4, 6))` when divisible (`max_diff == 0.0`, `0 MiB` scratch), keeping `adaptive_avg_pool2d` fallback.

---

## 2. Detailed Audit of `PROP-62`, `PROP-63`, & `PROP-64`

- **`PROP-62A` (`Fix 62-1`)**: Pre-warm **BOTH** `tile_bsz=14` AND `tile_bsz=7` at startup in `multi_gpu_runner.py` so `tp_items` (`tile_batch_size=7`) hits 0-second Inductor cache instead of stalling `+15–20 s`.
- **`PROP-62B` (`Fix 62-2`)**: `61A+61B` drops `16 GB` `Swap 14 → 12`; gated `W4P2 to_out.0` (`blocks 2..47`, `-832 MiB`) drops `16 GB` to `Swap = 8–9`.
- **`PROP-62C` (`Fix 62-3`)**: `chunk_m = 4096` on `6 GB` Stage 3 peaks at `~4.61–4.70 GiB <= 5.386 GiB`.
- **`PROP-63A` (`Fix 63-1`)**: Exact MiniMax-H3 sign `x0_hat = x_t + sigma * v`, `mode="replicate"` padding on separable `[0.25, 0.5, 0.25]` 2D blur applied directly to final unpatchified `video_latents`.
- **`PROP-63B`**: **`APPROVE`** (`5×4090 ~7.55–7.80 s`, `24 GB ~33.5 s`, `PickScore >= 19.47`, `0/30`).
- **`PROP-64` (`Fix 64-1`)**: `6 GB` `Ref2VA` S2 peaks at `~5.22 GiB` (`Swap=47` fallback `5.00 GiB` if `> 5.30 GiB`).

---

## 3. Revised Realistic `v2.0.0` Targets & Execution Order

| Tier / Profile | `v1.9.0` Baseline | Revised `v2.0.0` Target | Peak VRAM / RAM |
|---|---:|---:|---:|
| **`5×4090` `2V + 4A`** | `6.99 s` (`45.8 MP·s/m`) | **`6.15 – 6.35 s`** (**`50.4 – 52.0 MP·s/m`!**) | `14.1 GiB / 7.0 GiB` |
| **`5×4090` `3V + 4A`** | `8.49 s` (`37.7 MP·s/m`) | **`7.55 – 7.80 s`** (`PickScore >= 19.47`, `0/30`) | `14.1 GiB / 7.0 GiB` |
| **`24 GB` Zero-Swap `2V + 4A`** | `30.69 s` | **`28.3 – 28.8 s`** (**SUB-29s!**) | `18.3 GiB / 16.5 GiB` |
| **`16 GB` `MixW4-FFN` `2V + 4A`** | `31.60 s` (`Swap=14`) | **`29.0 – 29.7 s`** (**SUB-30s!**) | `14.3 GiB / 14.5 GiB` |
| **`6 GB` Laptop `2V + 4A`** | `34.27 s` | **`31.5 – 32.2 s`** (`0/30` collapse!) | **`5.16 GiB / 6.95 GiB`** |
| **`Ref2VA-12` `16 GB` / `6 GB`** | `41.13 / 42.31 s` | **`~35.5 / ~36.8 s`** (`PickScore >= 19.50`, `0/12`) | `14.4 / 5.22 GiB` (`<= 7.0 GiB` RAM) |
