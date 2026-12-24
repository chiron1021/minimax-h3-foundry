# MiniMax-H3 Foundry — Subagent B Feasibility Gatekeeper & Quantitative Audit Report (`PROP-09` – `PROP-14`)

> **Auditor**: Subagent B (Feasibility Gatekeeper & Quantitative Auditor)  
> **Scope**: Line-by-line code, weight-header, and silicon-math audit of [subagent_a_stage0_v2_proposals.md](./subagent_a_stage0_v2_proposals.md) (`PROP-09`–`PROP-14`) against `ptq_engine.py`, `turbo_lora.py`, `checkpoint_io.py`, `lifecycle_pipeline.py`, `text_encoder_adapter.py`, `sparse_cache.py`, Diffusers `transformer_minimax_h3.py` & `autoencoder_kl_minimax_h3.py`, and live `Comfy-Org` / `MiniMax-H3` checkpoints on `torch 2.9.1+cu130` / `triton 3.5.1` / `RTX 4090 (sm_89)`.

---

## 1. Executive Verdict Summary

| Proposal | Verdict | Summary of Audit Findings |
|---|---|---|
| **PROP-09** (`token_refiner` Hoist + Chunked SwiGLU + 2-Pass Split-INT8 Audio) | **CONDITIONAL (GO with 5 mandatory fixes)** | Core mechanisms verified on `cuda:0`, **BUT**: (1) Chunked SwiGLU silently disables audio protection & AS-SVD on all 100 FFN layers unless `active_token_tags_context(tags[s:e])` wraps each chunk; (2) `24 GB INT8 + Turbo LoRA` CANNOT fit `BlockSwap=0` (`24.16 GiB > 23.99 GiB` -> use `BlockSwap=4..6`); (3) Fused `2*M_aud` single `torch._int_mm` cuts audio weight HBM reads another `2×` (`180.9 -> 18.4 GB/step`); (4) Unit gate `<= 5e-4` must compare against FP32 exact ref (`3.45e-5` measured; Split-INT8 is 1.7× more accurate than BF16 dequant!). |
| **PROP-10** (Fused Triton `W6A8` `g=32` FP8-RelScale GEMM) | **CONDITIONAL (GO Path A; NO-GO Path B FP8)** | Exact `w6a8_int8` layout verified (`g=32`, `w_s_rel` `F8_E4M3` in `[0.875, 4.500]`, zero zeros). **Path B (FP8 E4M3FN) DISQUALIFIED**: `2.67%` rel-L2 error (`8.9×` over `3e-3` gate). **Path A (`INT8 tl.dot`, `BLOCK_K=32`) is GO** with coalesced `[K/32, 24, N]` + `[K/32, N]` repacking and register-safe tiles (`<= 64` elems/thread). |
| **PROP-11** (`FAST-Turbo-LoRA` + Native Fused `to_qkv` + Rank Truncation & Cache) | **CONDITIONAL (GO with 5 mandatory fixes)** | Verified across all 52 `qkv_proj` layers in all 3 Turbo LoRAs: off-diagonal `B` blocks are exact bitwise `0.0`, layout `stacked`, `alpha_part = alpha / 3.0` exact. Unpacked 50-block LoRA is `2.20 -> 1.26 GiB` (`-0.940 GiB`). Must use `block_diag_3` LoRA mode on fused `to_qkv`, add `v = v.contiguous()` immediately after `.chunk(3, dim=-1)` (prevents `+1.01 GiB` pin leak), install `to_qkv` at load time (`del to_q, to_k, to_v`), and report Cold vs Warm E2E separately. |
| **PROP-12** (`AS-SVD-Turbo` + Hoisted BF16 `token_refiner` + Audio Velocity Anchor) | **CONDITIONAL (GO with 3 critical fixes)** | (1) `16 GB Swap=4` peaks at `16.82–17.23 GiB -> OOM` under `15.29 GiB` cap -> use **`BlockSwap=10..12`** (`8..10` w/ Upgrade 3) and hoist `token_refiner` **before** staging blocks; (2) Naive `v *= gamma` injects `-(gamma-1)*eps` broadband white noise -> use signal-only **`v_corr = gamma * x0_hat - eps_hat`**; (3) Disjoint calibration set (zero `smoke_01` leakage) and exclude LoRA from `delta_w`. |
| **PROP-13** (Stage-3 Batched-Tile ViT3D VAE + Encoder Strip + Stage-1 Fix & `MC-ARA 8B`) | **GO (Part A & Stage-1 fix) / CONDITIONAL (MC-ARA 8B)** | `_decode_clip()` is 100% stateless across spatial tiles (`28` at `768p`, `15` at `512p`). Safe tile batches: **`B_tile=14/28`** (`10.1/12.1 GiB`) on 24 GB and **`B_tile=5/15`** (`7.6/9.1 GiB`) on 16 GB. FP16 batching floors at `~13–15 s` (`1,889 TFLOPs`); symmetric **INT8 `torch._int_mm` on 36 ViT3D Linears** (with `float16` dtype anchor on `attn.to_q`) reaches `8–9 s`. Stage-1 `low_vram_mode` bug confirmed (`-4.1 s` on 24 GB). `Qwen3-VL-8B` tokenizer/preprocessor 100% identical to 32B (ablate layer `28` vs `34`). |
| **PROP-14** (`H3-Context-IR` Offline Audio-Visual Prompt Compiler) | **CONDITIONAL (GO as Track B only)** | Default `prompt_compiler_mode="none"`, score Track-B CLAP/SigLIP against **raw prompt**, cap IR `<= 220` tokens, run `local_qwen8b_ir` strictly offline into JSON cache (never inline BF16 8B in Stage 1). |

---

## 2. Mandatory Engineering Corrections Before Implementation

1. **`PROP-09` Fixes (`9A-1`, `9B-1`, `9B-2`, `9C-1..3`)**:
   - Single-call fused `2*M_aud` `torch._int_mm` (padded to multiple of `8 >= 24`, strict FP32 scales with `clamp(min=1e-12)`).
   - Hoist `token_refiner` **after** LoRA attachment (and **before** staging `transformer_blocks` on 16 GB) using `_HoistedTextEmbedBypass` with a `bfloat16` dtype anchor.
   - Wrap every `M_chunk=8192` SwiGLU chunk inside `with active_token_tags_context(tags[s:e] if tags is not None else None):`.
   - Validated `BlockSwap`: `24 GB W6A8 -> 0`, `24 GB INT8 (20-step) -> 0`, `24 GB INT8 + Turbo LoRA -> 4..6`, `16 GB W6A8 + Turbo LoRA -> 10..12`.
2. **`PROP-10` Fixes (`10-1..3`)**:
   - Drop Path B (`FP8`, `2.67%` rel-L2 error). Implement Path A (`INT8 BLOCK_K=32`) with coalesced **`[K/32, 24, N]` + `[K/32, N]`** repacking, autotune tiles `<= 64` elems/thread, fused Split-INT8 audio dispatch, and `_w6a8_repacked` support in `dequantize_weight()`.
3. **`PROP-11` Fixes (`11-1..5`)**:
   - Install native fused `attn.to_qkv` at load time (`del to_q, to_k, to_v`, `fused_projections=True`, never Diffusers `fuse_projections()`).
   - Immediately call `v = v.contiguous()` after `to_qkv(h).chunk(3, dim=-1)` in all attention processors (fixes `+1.01 GiB` pin leak).
   - Add `block_diag_3` LoRA residual mode (`A_cat [384, 5376]`, `B_3 [3, 7168, 128]`) so fused `to_qkv` gets BOTH `-0.940 GiB` / `3×` B speedup AND `-100` ConvRot/step.
   - Guard `fused_projections` in `_run_audio_micro_pass_step` and `apply_as_svd_residuals()`.
4. **`PROP-12` Fixes (`12-1..3`)**:
   - Safe `16 GB` `BlockSwap=10..12` + pre-block-stage `token_refiner` hoist.
   - Signal-only Rectified-Flow anchor: `v_corr = gamma_i * x0_hat - eps_hat` (`gamma_i in [0.95, 1.18]`), calibrated on disjoint prompts (zero `smoke_01` leakage); keep `delta_w` LoRA-free in `build_as_svd_residual`.
5. **`PROP-13` Fixes (`13-1..3`)**:
   - Strip unused `0.672 GiB` FP32 `encoder` + `quant_conv`; batch spatial tiles (`B_tile=14/28` on 24 GB, `5/15` on 16 GB).
   - Add symmetric INT8 `torch._int_mm` on 36 ViT3D decoder linears with `float16` dtype anchor on `attn.to_q` (`PSNR >= 40 dB`, `LPIPS <= 0.01`).
   - Decouple Stage-1 `low_vram_mode` from `stage2_block_swap_blocks > 0` (`lifecycle_pipeline.py:1248`, instant `-4.1 s` on 24 GB).
6. **`PROP-14` Fixes (`14-1..2`)**:
   - Default `prompt_compiler_mode="none"`; strict Track-A/B separation; score Track-B CLAP/SigLIP on raw prompt; offline JSON cache (`<= 220` tokens).

---

## 3. Corrected Realistic Composed Pareto Projections

| Tier & Stack | Corrected `BlockSwap` | Corrected Peak VRAM | Stage 1 | Stage 2 (Warm / Cold) | Stage 3 | **Realistic E2E (Warm / Cold)** |
|---|---:|---:|---:|---:|---:|---:|
| **24 GB Fast (`W6A8-Triton + PROP-09..13`)** | **`0`** | `~20.0 GiB` | `11.3 s` (`2.5 s` w/ R3) | `~36 s / ~48 s` | `~9.0 s` | **`~56 s / ~68 s`** (`~47.5 s` w/ R3) |
| **24 GB Balanced (`INT8 + Turbo-8 + PROP-09,11,13`)** | **`4–6`** | `~21.5 GiB` | `11.3 s` (`2.5 s` w/ R3) | `~74 s / ~89 s` | `~9.0 s` | **`~94 s / ~109 s`** (`~85.5 s` w/ R3) |
| **16 GB PC Sim Fast (`W6A8-Triton + AS-SVD-Turbo + PROP-09..13`)** | **`10–12`** | `~14.8 GiB` | `15.4 s` (`2.2 s` w/ R3) | `~20 s / ~29 s` | `~5.8 s` | **`~41 s / ~50 s`** (`~28.0 s` w/ R3) |
| **16 GB PC Sim Balanced (`W6A8-Triton + AS-SVD-Turbo + PROP-09..13`)** | **`10–12`** | `~14.8 GiB` | `15.4 s` (`2.2 s` w/ R3) | `~39 s / ~48 s` | `~5.8 s` | **`~60 s / ~69 s`** (`~47.0 s` w/ R3) |
