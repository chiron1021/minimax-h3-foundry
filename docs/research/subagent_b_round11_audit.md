# Subagent B — Round-11 (`v1.8.0`) Adversarial Feasibility, Math, NCCL & Code-Line Audit (`PROP-53` – `PROP-56`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round11_proposals.md` (`PROP-53` – `PROP-56`)  
> **Audited Codebase**: `v1.7.0` (`src/minimax_h3_foundry/`, `configs/deploy/*r10*`, `outputs/benchmarks/r10*`)

---

## Executive Verdict Table

| Proposal | Component | Verdict | Key Finding / Mandatory Fix |
|---|---|---|---|
| **`PROP-53A`** | Packed `bs=2` Pipelined Audio-Only `LogM-KV` (`5×4090`) | **`CONDITIONAL GO`** | `AdaLN` prompt-independence verified; **MUST use `step_stride=4` (`9` mini-ticks `0..8`, NOT `7`!)** + grouped `batch_isend_irecv` (`Fix 53-3`), handle tail wave `2`/`1` (`Fix 53-2`), and unit-test `ta_tags_cat` parity (`Fix 53-1`). |
| **`PROP-53B`** | Unified `GPU 0` Wave-0 Overlapped S1→S3 | **`GO`** | Single spawned `GPU 0` owner, `< 512 MiB` assert before S3 VAE load, `n_jobs <= 4` bypass. |
| **`PROP-53C`** | Universal Direct-INT8 `fc1 / to_qkv / to_out` LoRA | **`CONDITIONAL GO`** | Enforces `Fix 51-3` (`_aud_mm()` LoRA, no double-LoRA, resident-only BF16 `lora_a_buf` drop, `BlockSwap` cache clear). |
| **`PROP-54A`** | Cure `16 GB` `AudioGuard` `AV-Sync` | **`GO`** | `bf16` + `offload_cpu: true` uses `-60 MiB` LESS transient GPU VRAM than `int8` (`24.3` vs `85 MiB`); gate `54A-1` first with `54A-2` (`MixW4-FFN Swap=6/10`) fallback (`Fix 54-1`). |
| **`PROP-54B`** | `2V` `PickScore` (`K5/K6` + Latent Unsharp) | **`CONDITIONAL GO`** | `K5=0.8780` & `K6=0.8000` are exact `Turbo-8` knots (`Fix 54-2`); **`54B-2` MUST use `mode="replicate"` padding** (never zero-padded `avg_pool2d`) + conservative `β ∈ {0.02, 0.04, 0.06}` (`Fix 54-3`). |
| **`PROP-55`** | `8 GB` & `6 GB` Full `2V + 4A` | **`CONDITIONAL GO`** | `BlockSwapManager` already has 2-slot pinned ring + `ThreadPoolExecutor(1)` + `WILLNEED`; `3.85 s/pass` is `POSIX_FADV_DONTNEED` ZFS `preadv` (`~3.7 GiB/s`). Probe `io_workers=2` ZFS gain (`Fix 55-1`) & cap `6 GB` at **`Swap=46` (`4.99 GiB`, not `Swap=45` `5.21 GiB`)** (`Fix 55-2`). |
| **`PROP-56`** | Native `Ref2VA` + `LogM-KV` (`16 GB` & `6 GB`) | **`GO`** | `Cond-Ref-Video` has uniform scalar `anchor_time` (`100%` temporal RoPE preservation!); fix non-contiguous `is_prefix == False` capture slice (`Fix 56-1`) & test exact `Turbo-4` knots `{0.9231, 0.8000}` (`Fix 56-2`). |

---

## 1. Detailed Audit of `PROP-53` (`5×4090` Sub-7.0s `2V + 4A`)

### 1.1 `PROP-53A` — `AdaLN` Verification & CRITICAL Mini-Ring Bug Catch
- **`AdaLN` Prompt-Independence Verified (`multi_gpu_runner.py:2110-2143`, `lifecycle_pipeline.py:4668-4678`)**:
  - `temb_ao` depends **strictly on `(t_txt_ao, t_a_ao)`** (ZERO prompt-content dependence), and `adaln_ao = tidx_ao * 3 + ta_tags_ao` indexes strictly by `(timestep_idx, modality_tag)`.
  - Since all prompts in packed sub-wave `[m0, m1]` execute at the exact same `(s_ao, t_txt_ao, t_a_ao)`, packing `H_cat: [1, L_0 + L_1, 5376]` with concatenated `ta_rope_cat`, `ta_tags_cat`, and `adaln_ao_cat` is **100% mathematically exact** through all linear, norm, RoPE, and SwiGLU layers, splitting ONLY inside `_DynTagVEDAProcessor` (`multi_gpu_runner.py:1185-1195`) around `F.scaled_dot_product_attention`.
- **`Fix 53-1` (Non-Contiguous `ta_tags_cat` Parity Unit Test)**:
  - Concatenating `[Text_0, Aud_0, Text_1, Aud_1]` yields tag pattern `[1..1, 2..2, 1..1, 2..2]` (`tags != 0` is 100% contiguous, whereas `tags == 2` is non-contiguous). Verify packed `bs=2` vs `bs=1` achieves `cos >= 0.9999` under BOTH `protect_text_and_audio=True` and `False`.
- **`Fix 53-2` (Tail Waves `N=30` & `N=1` + Zero Extra Shape Sync)**:
  - All 4 ranks ALREADY hold `static_mb[m]["tags"]` from the pre-Stage-2 broadcast (`multi_gpu_runner.py:1693`), so all ranks deterministically agree on `ta_len[m]` and `subwaves` with **zero extra collective**.
  - Handle arbitrary wave size `W`: `W == 4 → [[m0, m1], [m2, m3]]`, `W == 3 → [[m0, m1], [m2]]`, `W == 2 → [[m0, m1]]`, `W == 1 → [[m0]]`.
- **`Fix 53-3` (CRITICAL — Mini-Ring Must Use `step_stride = 4`, `9` Mini-Ticks `0..8`, NOT `7`!)**:
  - Because `n_subwaves = 2 < world_size = 4`, `sw_0` enters Rank 0 at `mtau = 0`, finishes Rank 3 at `mtau = 3`, and sends `a_pred(s_ao=2)` back to Rank 0 at the end of `mtau = 3`.
  - Therefore `sw_0` **CANNOT start `s_ao = 3` until `mtau = 4`** (`step_stride = max(world_size, n_subwaves) = 4`, total `4 + 1 + 4 = 9` mini-ticks `0..8`, NOT `7`!). Using `step_stride = 2` (`7` ticks) would start `s_ao = 3` at `mtau = 2` before `s_ao = 2` finishes Rank 2 -> **deadlock / silent corruption**!
  - Execute ALL cross-rank sends/recvs at each mini-tick boundary inside ONE grouped **`dist.batch_isend_irecv(ops)`** (`Fix 29-1`, zero deadlock). Projected audio-only time: `9 × ~115 ms = ~1.03 s` per 4 prompts = **`0.26 s/vid`** (down from `1.26 s/vid` -> **`-1.00 s/vid`**!).

### 1.2 `PROP-53B` & `PROP-53C`
- **`53B` (`GO`)**: Unified spawned `GPU 0` Wave-0 S1→S3 worker (`Fix 51-2`), `< 512 MiB` assert before S3 VAE load, `n_jobs <= 4` bypass (`-0.26 s/vid`).
- **`53C` (`CONDITIONAL GO`)**: Universal Direct-INT8 `fc1 / to_qkv / to_out` LoRA enforcing `Fix 51-3` (apply LoRA inside `_aud_mm()`, suppress outer `_apply_lora_residuals_inplace()`, drop GPU BF16 `lora_a_buf` ONLY on resident blocks, clear `_lora_a_rot_i8_cache` in `BlockSwapManager._restore_cpu_shadow()`).

---

## 2. Detailed Audit of `PROP-54` (`16 GB` `AV-Sync` & `2V` `PickScore`)

- **`54A` (`GO`, `Fix 54-1`)**:
  - Inspected `LogMKVCache.fetch_block()` (`lifecycle_pipeline.py:374-383`): `storage_dtype: bf16, offload_cpu: true` allocates ONLY `24.3 MiB` transient GPU VRAM per block vs `85 MiB` for `int8` (which unpacks to `fp32` intermediates) -> **saves `-60 MiB` transient GPU VRAM** and avoids dequant overhead (`<= 14.67 GiB <= 14.98 GiB`, `Swap=0` preserved!).
  - Scientific caution: if `W4P2 to_qkv` error alone (even without `INT8 LogM-KV`) keeps `AV-Sync > 265 ms` on the top-8 prompts in `Gate 54-1`, immediately pivot to `54A-2` (`MixW4-FFN Swap=6/10`).
- **`54B-1` (`GO`, `Fix 54-2`)**:
  - Verified live: `K5 = 0.8780` (`v_idx=[0,5,8]`) and `K6 = 0.8000` (`v_idx=[0,6,8]`) are **exact native `Turbo-8` knots**. Sweep `K5` & `K6` on `Smoke-8` watching Step-0 motion (`E_warp` / `VBench`, since `K6` increases Step-0 jump `2.6×`).
- **`54B-2` (`CONDITIONAL GO`, `Fix 54-3` — Border Artifact Caught!)**:
  - Because `AutoencoderKLMiniMaxH3` compresses `16×16` pixels per latent cell, `F.avg_pool2d(..., padding=1)`'s default **zero-padding** subtracts `0` on all 4 borders, producing a **16-pixel colored border halo** around the frame!
  - **Mandatory**: Use `F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)`, keep `β ∈ {0.02, 0.04, 0.06}`, run ONLY if `54B-1` alone falls short of `PickScore >= 20.16`, and audit zoomed border/edge contact sheets!

---

## 3. Detailed Audit of `PROP-55` (`8 GB` & `6 GB` Full `2V + 4A`)

### 3.1 Code-Line Reality Audit of `BlockSwapManager` (`lifecycle_pipeline.py:2679-2995`)
- **`BlockSwapManager` ALREADY HAS**: 2-slot pinned CPU staging ring (`_ring_slots`, `580 MiB`), background `ThreadPoolExecutor(max_workers=1)`, async `_copy_stream`, AND `POSIX_FADV_WILLNEED` lookahead (`line 2700`)!
- **Real Root Cause of `3.85 s/pass`**: Line `2697` executes `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` to hold Host RAM `<= 12 GiB`, forcing every pass to re-read `14.20 GiB` from ZFS at **`~3.7 GiB/s` (`62–75 ms/blk` `preadv`)**, whereas PCIe Gen4 `H2D` is only **`11–13 ms/blk`** (`6×` faster) and Audio-Only GPU compute is **`~3.5 ms/blk`**.
- **`Fix 55-1` (Honest I/O Speedup Plan)**:
  1. Decoupling `preadv` from `H2D` (3-slot ring, `+290 MiB` RAM) hides `11–13 ms/blk` `H2D` = **`~0.5 s/pass`**.
  2. Before modifying `BlockSwapManager`, run a 3-second microbenchmark testing whether `io_workers=2` concurrent `os.preadv` threads increases ZFS throughput beyond `3.7 GiB/s` (if yes, `2` I/O threads + `3` pinned slots can genuinely approach `~1.8–2.2 s/pass`!).
  3. Switching to `11.72 GiB` `AudioGuard` (`-17.5%` bytes) + `8 GB Swap=40` (`-20%` blocks = `~2.1–2.4 s/pass`) cleanly brings `8 GB` `2V + 4A` to **`~35–36.5 s` warm**!
- **`Fix 55-2` (`6 GB` VRAM & RAM Margin Catch!)**:
  - Verified live from `pc_6gb_sim_r10_mixw4_ffn_2v3a_logm.yaml`: `r10` `6 GB` (`4,694.6 MiB` S2 peak) had **`offload_cpu: false`** (`~600 MiB` `LogM-KV` on GPU!).
  - Enabling `offload_cpu: true` drops `Swap=50` S2 peak to `~4,095 MiB` (`4.00 GiB`). Pinning `5` blocks (`Swap=45`: `2×290 + 3×218.6 = +1,236 MiB`) hits `5,331 MiB` (`5.21 GiB`), leaving **only `184 MiB` margin** below `5.386 GiB` (`5,515 MiB`)!
  - **Mandatory**: Use **`stage2_block_swap_blocks = 46`** (`4` resident blocks = `4.99 GiB`, **`403 MiB` headroom**) on `6 GB` first (Host RAM: `11.37 + 0.28 + 0.60/1.18 = 12.25–12.83 GiB <= 13.0 GiB`!).

---

## 4. Detailed Audit of `PROP-56` (`Ref2VA` + `LogM-KV`) — **`GO`**

- **RoPE & `AdaLN` Verified Safe (`lifecycle_pipeline.py:320-368, 4731-4732`)**:
  - Every spatial token in a `Cond-Ref-Video` frame shares the **identical scalar `anchor_time`** on RoPE axis 0 and identical `frame_grid` on axes 1–2 -> Post-RoPE `6×7` pooling preserves **`100.00%`** of temporal RoPE and **`97.63%`** of 128-dim norm!
  - `Cond-Ref-Video` uses `tags == 0` with `t_cond = max(t_v, KEYFRAME_NOISE_AUG)` already applied during Step 1 capture; Steps 2 & 3 pass only `ta_indices = torch.nonzero(tags != 0).flatten()` (`[Text | Audio]`), already supported by `_run_audio_only_logm_step` (`line 4646`).
- **`Fix 56-1` (Non-Contiguous Capture Slice)**: In `_VEDADiffusersAttnProcessor` (`lifecycle_pipeline.py:742-745`), do NOT slice `k_hnd[:, :, ta_len:]` when `not is_prefix` (`Ref2VA` has `Cond-Ref-Video` between `Text` and `Audio`!). Pass `(condition_start, audio_start, video_start, n_cond_frames)` into `LogMKVCache.store_block()`, pool `k_hnd[:, :, condition_start:audio_start]` (`n_cond_frames × 24`) and `k_hnd[:, :, video_start:]` (`t_frames × 24`), and concatenate `[k_cond_pool, k_vid_pool]` with `log_m_vid = log_m_frame.repeat(n_cond_frames + t_frames)`.
- **`Fix 56-2` (Exact Native `Turbo-4` Knots)**: Verified `compute_shifted_sigmas(4, 12.0) = [1.0, 0.9730, 0.9231, 0.8000, 0.0]` and `compute_shifted_sigmas(4, 3.0) = [1.0, 0.9000, 0.7500, 0.5000, 0.0]`. Sweep exact native knots `σ_v1 ∈ {0.9231, 0.8000}` first in `Gate 56-1`, keeping **zero FL2VA `AS-SVD`** and **neutral `[1.0, 1.0, 1.0, 1.0]` audio gain**!
