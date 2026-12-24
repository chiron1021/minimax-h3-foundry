# Subagent B — Round-8 (`v1.5.0`) Adversarial Feasibility, Math & Code-Line Audit (`PROP-41` – `PROP-44`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round8_proposals.md` (`PROP-41` – `PROP-44`)  
> **Audited Codebase**: `v1.4.0` (`src/minimax_h3_foundry/`, `sageattention==1.0.6`, `torch==2.9.1+cu130`, `diffusers==0.43.0`)  
> **Live Probes**: Verified directly on local `5× RTX 4090` / `104-core` CPU host

---

## Executive Verdict Table

| Proposal | Component | Verdict | Key Finding / Mandatory Fix |
|---|---|---|---|
| **`PROP-41A`** | `8 GB` Resident Compiled VAE + `6 GB` Stage-3 | **`CONDITIONAL GO`** | Fix `sequential_low_vram` (`<= 6400`). On `6 GB`, run **CPU FP32 `audio_vae` (`1.63–2.42 s`) in parallel with GPU-resident compiled `video_vae` (`8.99 s`)** — strictly beats risky `video_vae.to("cpu")` ping-pong (`Fix 41-1`). |
| **`PROP-41B`** | 2-Slot Pinned Async D2H (`_decode_video_streaming_uint8`) | **`CONDITIONAL GO`** | Prevent `StreamingNVENCWriter` numpy-view aliasing race with `.numpy().copy()` after event sync; realistic win `~0.3–0.8 s` (`Fix 41-2`). |
| **`PROP-41C`** | Compiled `default` `4-GPU` Tail-Drain + Overlapped Wave-0 S1 | **`CONDITIONAL GO`** | Warm Inductor cache under `/home/chikaitian/`; unify `GPU 0` into ONE process for S1→unload→S3 (`Fix 41-3`). |
| **`PROP-42A (1)`** | Cached `local_mask` + `k_pool→km` + `fused_smooth_k_per_block_int8` | **`CONDITIONAL GO`** | Weighted `km` for uneven `kv_len % 64`; mask `x - km` BEFORE `tl.max`; preserve `sm_scale * 1.44269504` on Q (`Fix 42-1`). |
| **`PROP-42A (2)`** | Depth-Graded `SpargeSage` `[0.38 / 0.27]` | **`CONDITIONAL GO`** | Strictly opt-in & gated on `Gate 42-2` for both `3-Step` and `4-Step` (`Fix 42-2`). |
| **`PROP-42B`** | Direct-INT8 LoRA Down-Proj | **`CONDITIONAL GO`** | Scope to `fc2` ONLY & drop `175 MiB` BF16 `_lora_a_rot_cache` via $K^2=I$ on audio rows -> **saves `-87.5 MiB` VRAM** instead of `+612.5 MiB` `16 GB` OOM (`Fix 42-3`, `Fix 42-4`). |
| **`PROP-43`** | `Ada-mu_sil` Adaptive Silence Repulsion | **`GO`** | RF sign verified exact; calibrate per-step `tau_low[i]` on disjoint-12 & share across all 3 Euler sites (`Fix 43-1`, `Fix 43-2`). |
| **`PROP-44`** | `AS-QAT-LoRA` (48-Prompt Teacher Cache) | **`CONDITIONAL GO`** | Use FlashAttn-2 + autograd on `blocks 25..49` (`Fix 44-1`); add `as_svd_override_checkpoint` to ring loader (`Fix 44-2`); pre-cache frozen `h_25` in Host RAM (`Fix 44-3`). |

---

## 1. Detailed Audit of `PROP-41` (`41A` `6/8 GB` Stage-3, `41B` Async D2H, `41C` `5×4090` Tail-Drain + Wave-0 S1)

### 1.1 `PROP-41A` — Verified Bug & Superior Zero-Ping-Pong Fix (`Fix 41-1`)
- Verified `src/minimax_h3_foundry/models/lifecycle_pipeline.py:4421, 4560-4565, 4624-4628`:
  - `sequential_low_vram = self.config.vram_cap_mib <= 9000 and self.device.type == "cuda"` unconditionally evicts `video_vae` at line `4564` and both VAEs at line `4628` even when `unload_after=False`, destroying `8 GB`'s compiled `tile_bsz=2` graph every prompt (`17.03 s → ~9.6 s` once fixed!).
- **Why `video_vae.to("cpu")` Ping-Pong on `6 GB` Should Be Replaced**:
  - Moving a `torch.compile`'d `video_vae.decoder` between CPU and CUDA risks Dynamo parameter/device guard invalidation, transient duplicate allocation during `.to()`, `+0.6–0.8 s` PCIe bounce, and `+4.51 GiB` Host RAM!
  - **Live CPU Benchmark**: Measured `AutoencoderKLMiniMaxH3Audio.decode` FP32 on CPU = **`1.63–2.42 s`** with **`0.00 MiB` GPU VRAM**.
- **`Fix 41-1` (CPU-Parallel `audio_vae` on `<= 6 GB`)**:
  1. Tighten `sequential_low_vram` from `<= 9000` to `<= 6400` (`8 GB` keeps compiled `tile_bsz=2` `video_vae` + FP32 `audio_vae` permanently GPU-resident at `~5.6 GiB <= 7.29 GiB`).
  2. On `6 GB` (`vram_cap_mib <= 6400`), keep compiled `tile_bsz=2` `video_vae` **permanently GPU-resident** (`5.246 GiB <= 5.386 GiB`, `8.99 s`, ZERO `.to("cpu")`!) and run FP32 **`audio_vae` on CPU in a 1-worker background `ThreadPoolExecutor` overlapped with `_decode_video_streaming_uint8()`**:
     - Exposed audio decode time: **`0.00 s`** (`1.63–2.42 s` completely hidden inside `8.99 s` GPU decode).
     - Extra GPU VRAM: **`0.00 MiB`**.
     - Host RAM saved vs ping-pong: **`-4.0 GiB`**.
     - Respect `unload_after=False` at lines `4560` and `4624` so the compiled graph persists across prompts!

### 1.2 `PROP-41B` — Async Pinned D2H Race Guard (`Fix 41-2`)
- Inspected `lifecycle_pipeline.py:1623-1632` (`StreamingNVENCWriter.push_chunk`) & `1684-1705` (`_decode_video_streaming_uint8`):
  - **DATA-RACE HAZARD**: Passing a raw `.numpy()` view of pinned staging slot `s` allows chunk `i + 2` to overwrite slot `s` before NVENC finishes encoding chunk `i`.
- **`Fix 41-2`**: Use a 2-slot pinned `uint8` ring (`2 × 50.2 MiB`) + local `d2h_stream = torch.cuda.Stream(device=z.device)` + `d2h_done_events[2]`:
  1. `d2h_stream.wait_stream(torch.cuda.current_stream(z.device))` before `slot[s][:n_f].copy_(u8_gpu, non_blocking=True)` and record `d2h_done_events[s]`.
  2. Before pushing slot `prev_s` to `chunk_callback`, call `d2h_done_events[prev_s].synchronize()` and pass `slot[prev_s][:prev_n].numpy().copy()` (`< 2 ms` CPU memcpy -> **100% zero-race with `StreamingNVENCWriter`**!).
  3. Drain final in-flight slot after the chunk loop exits. Verify `max_abs_diff == 0` (`uint8` bit-exact).

### 1.3 `PROP-41C` — Compiled `4-GPU` Tail-Drain & Race-Free Wave-0 S1 (`Fix 41-3`)
- **VRAM Check**: `mixw4_ffn` shard (`~10.9 GiB`) + compiled `4-GPU` `tile_bsz=7` Video VAE (`4.51 + ~2.6 GiB`) = **`~18.0 GiB <= 23.5 GiB`**.
- **`Fix 41-3`**:
  1. Ensure `TORCHINDUCTOR_CACHE_DIR=/home/chikaitian/.cache/torch/inductor` is active in all 4 rank workers (`multi_gpu_runner.py:1610`), warm up a dummy `tile_bsz=7` `_decode_clip` once so cold compile (`18–25 s`) is pre-cached, and update tail split at line `1971` to `k_keep_g0 = max(0, (k_tot - 2) // 5)`.
  2. For Wave-0 overlapped Stage-1 (`Fix 38-3`), **consolidate `GPU 0` into ONE spawned process** (`_gpu0_stage1_and_stage3_worker`) so two processes NEVER hold `MC-ARA-8B-W4` and `Video VAE` simultaneously on `GPU 0`.

---

## 2. Detailed Audit of `PROP-42` (`42A` Fused `SmoothK` + Depth-Graded `SpargeSage`, `42B` Direct-INT8 LoRA)

### 2.1 `PROP-42A` — Exactness Traps in `k_pool → km` & `fused_smooth_k_per_block_int8` (`Fix 42-1`, `Fix 42-2`)
- **`Fix 42-1` (Three Mandatory Bit-Exact Invariants)**:
  1. **Uneven Tail Weighted Mean (`rem = kv_len % 64 != 0`)**: Derive exact `km` in `fp32` weighted by `(block_n, rem) / kv_len`.
  2. **OOB Tail Masking AFTER `x - km` Subtraction**: In `fused_smooth_k_per_block_int8`, MUST do `x = tl.where(mask_n, x - km_vec[None, :], 0.0)` BEFORE `tl.max(tl.abs(x))` so padded OOB lanes never become `-km`.
  3. **Exact `sageattention` Q-Scaling & Rounding**: Preserve `sm_scale * 1.44269504` (`log2(e)`) on Q and symmetric rounding; never mutate `k_hnd` in-place.
- **`Fix 42-2` (`42A Part 2` Depth-Graded `[0.38 / 0.27]`)**: Keep strictly opt-in behind `sparge_block_keep_ratios` (default OFF) and enforce `Gate 42-2` on BOTH `3-Step` and `4-Step`.

### 2.2 `PROP-42B` — `+612.5 MiB` `16 GB` OOM Trap Caught & Exact `-87.5 MiB` Fix (`Fix 42-3`, `Fix 42-4`)
- **`Fix 42-3` (Scope to `fc2` + Eliminate `175 MiB` BF16 Cache via $K^2 = I$)**:
  1. Apply `42B` to `fc2.forward_from_prequant()` ONLY (where `206 GB/vid` BF16 dequant lives).
  2. REPLACE `fc2`'s permanent `175 MiB` BF16 `self._lora_a_rot_cache` with permanent `la_rot_i8` (`87.5 MiB`) + `la_rot_s` (`25 KiB`).
  3. For the `~450` protected `[Text|Audio]` rows (`x_aud_rot_bf16`): since $K = B_4^{\otimes 4}$ satisfies $K^T = K, K^2 = I$, apply `apply_convrot(x_aud_rot_bf16)` (`< 0.02 ms`) and run exact BF16 `F.linear(x_aud_unrot, self.lora_a_buf)` -> **NET `-87.5 MiB` VRAM SAVED**!
- **`Fix 42-4`**: Guard `torch._int_mm` with `r % 8 == 0 and (e - s) >= 17 and self.in_features % 8 == 0` and clear `_lora_a_rot_i8_cache` inside `BlockSwapManager._restore_cpu_shadow()`.

---

## 3. Detailed Audit of `PROP-43` (`Ada-mu_sil` Adaptive Silence Repulsion) — **`GO`**
- RF sign (`x0_hat = x_t_a + sigma_a * a_v`) verified exact across all 3 Euler sites (`lifecycle_pipeline.py:4349`, `multi_gpu_runner.py:1913, 2353`).
- **`Fix 43-1`**: Calibrate per-step `tau_low[i]` on `prompts_calib_disjoint_12.json` with `E_sil < 1e-4` guard.
- **`Fix 43-2`**: Share one `apply_adaptive_silence_repulsion()` helper across all 3 Euler sites.

---

## 4. Detailed Audit of `PROP-44` (`AS-QAT-LoRA`) — **`CONDITIONAL GO`**
- **`Fix 44-1`**: `blocks 25..49` MUST use PyTorch FlashAttention-2 SDPA + standard PyTorch `norm1/norm2/SwiGLU` + `_FrozenQuantLinearSTE` during training (Triton kernels have no `backward()`).
- **`Fix 44-2`**: Add `as_svd_override_checkpoint` hot-patch hook in `_load_transformer_from_ring_archive()` (plus fast `patch_ring_archive_as_svd.py`) to avoid `20–40 min` full `ring.bin` re-export.
- **`Fix 44-3`**: Pre-cache frozen `blocks 0..24` outputs `h_25` in Host RAM (`~15.1 GiB` at `512×864 56f`, `S ≈ 6,300` tokens), dropping training VRAM `21.3 → ~13.0 GiB/GPU` and training time `2×` (`~4–5 min` on 4-GPU DDP!).
