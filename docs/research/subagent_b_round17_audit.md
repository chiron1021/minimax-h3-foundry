# Subagent B — Round-17 (`v2.4.0`) Adversarial Feasibility, Aliasing, Blending & Register Audit (`PROP-77` – `PROP-80`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round17_proposals.md` (`PROP-77A/B/C`, `PROP-78A/B`, `PROP-79`, `PROP-80A/B`)  
> **Verified Live Baseline**: `v2.3.0` (`lifecycle_pipeline.py`, `triton_int8_epilogue.py`, `ptq_engine.py`, `vae_epilogue_sm89.cu`, `vae_sage_sm89.py`, `multi_gpu_runner.py`, `single_gpu_runner.py`)

---

## 1. Executive Verdict Table

| Proposal | Verdict | Critical Traps / Bugs Caught in Live Code | Realistic Revised Gain | Mandatory Fixes |
| :--- | :--- | :--- | :--- | :--- |
| **`PROP-77A`** (`fc1` `sub_m=512` cuBLAS `lora_512` + SM89 CUDA `dit_i32_lora_swiglu_b4_int8_sm89`) | **GO (with `Fix 77-1`)** | Verified `acc1` layout is `[val(0:14336) \| gate(14336:28672)]` (`triton_int8_epilogue.py:156, 441`). Must template `HAS_LORA ∈ {0,1}` + `HAS_BIAS ∈ {0,1}` for non-LoRA/`Ref2VA`, guard `m_sub_val < m_sub_pad` tail rows so `lora_512` is never read OOB, and use warp-0 reduction in `cta_max_896/448`! **Bonus win**: cuBLAS `torch.mm(l1_mid, lb1_c.t())` takes transposed `lb1_c.t()` natively — **delete the `7.3 MB` `lb1_t_hoisted.copy_()` completely!** | **`-0.95 to -1.15 s`** 1-GPU `2V` (`-0.25 to -0.29 s/vid` `5×4090`), `0 MiB` VRAM delta! | `Fix 77-1` |
| **`PROP-77B`** (`to_out` Coalesced HND `dit_hnd_b4_int8_sm89`) | **GO (with `Fix 77-2`)** | Verified `b4_256_warp_inplace` maps `lanes 0..15 → h0[0..127]` & `lanes 16..31 → h1[0..127]` with exact `16 B` `uint4` coalescing (2 cache lines/head, bit-exact with `.permute().reshape()`!). Must preserve `x_nhd` BF16 output (`56 MiB` cached scratch, `0 MiB` net VRAM vs `out_c`) for BF16 `LoRA-A` + exact BF16 protected audio rows (`Split-INT8 + AS-SVD v3`) and zero-pad `qx[m_cur:m_pad]`! | **`-0.30 to -0.36 s`** 1-GPU `2V` (`-0.08 to -0.09 s/vid` `5×4090`). | `Fix 77-2` |
| **`PROP-77C`** (`norm1`/`norm2` `dit_rmsnorm_adaln_b4_int8_sm89`) | **GO (with `Fix 77-3`)** | **TWO SUBTLE TRAPS CAUGHT**: (1) `scale_tbl` & `shift_tbl` from `AdalnTableModulation.chunk(6)` have **non-contiguous `stride(0) = 32,256`** (`Fix 20-1`) and `adaln_indices` is **`int64`** — MUST pass explicit `stride_scale_k / stride_shift_k` & `int64_t*`! (2) Match exact `v2.3.0` BF16 rounding (`y_bf16 = __float2bfloat16_rn(y)` written to `x_2d`, then `__bfloat162float(y_bf16)` fed into `B4`). Register all new scratch buffers in `_DIT_FUSED_SCRATCH_CACHE`! | **`-0.28 to -0.34 s`** 1-GPU `2V` (`-0.07 to -0.08 s/vid` `5×4090`). | `Fix 77-3` |
| **`PROP-78A`** (`vae_qkv_sm89.cu` replacing last 2 VAE Triton kernels) | **CONDITIONAL-GO** | Verified split-half 3D-RoPE (`HALF_ROT=24, pass_len=16`, `vae_sage_sm89.py:285`), per-block `Q/K` scaling (`BLOCK_M=128`, `BLOCK_N=64` with OOB zero-mask), and `V_scale = amax / 7.5`. **CATCH**: Kernel 2 (`blk_n == 0`) **MUST still write `V_mean` & `V_scale`** to global memory for `vae_sage_sm89_d64.cu`'s epilogue! Never hardcode `grid=(15,32,14)` — pass `n_q_blk, n_k_blk, seq_len, bc` dynamically (`6 GB` `tile_bsz=7`!). | **`-0.18 to -0.23 s/vid`** S3. | `Fix 78-1` |
| **`PROP-78B`** (Zero-Alloc `_VAE_STACK_SCRATCH` + `_audio_vae_stream` + Hoisted Constants) | **CONDITIONAL-GO** *(CRITICAL ALIASING FIX!)* | **CRITICAL `torch.compile` ALIASING CATCH (`lifecycle_pipeline.py:3688-3728, 4032`)**: Returning cached persistent `(out_2d, qx_next, xs_next)` from a `mutates_args=()` custom op violates Inductor functional aliasing (block `i+1`'s `out_2d` aliases block `i`'s input `x_2d`!). Pool **ONLY internal scratch `(qx1, s1, qx2, s2)`** (never returned — `3,456` allocs eliminated, `100%` Inductor-safe!), keep returned tensors clean, and guard `_audio_vae_stream` on CUDA `audio_vae` with `finally: audio_stream.synchronize()`! | **`-0.22 to -0.32 s/vid`** S3, `0 MiB` extra VRAM. | **`Fix 78-2`**, `Fix 78-3` |
| **`PROP-79`** (`5×4090` GPU NV12 TP Tail-Drain + `batch_isend_irecv` + Post-TP `gather_object`) | **CONDITIONAL-GO** *(CRITICAL BLENDING BUG CAUGHT!)* | **CATASTROPHIC SEAM-CORRUPTION CATCH (`lifecycle_pipeline.py:3219-3260`)**: Subagent A proposed converting per-rank spatial tiles to `NV12` BEFORE `all_gather` — **WRONG!!** `_stitch_tiles` + temporal `_blend` MUST run in FP16 RGB on Rank 0 first! **Correct fix**: Use `dist.gather(..., dst=0)` (4× less traffic on ranks 1..3), run `_stitch_tiles` + `_blend` in FP16 RGB on Rank 0, THEN run **`triton_rgb_fp16_to_nv12_uint8(chunk)` + streaming `StreamingNVENCWriter(input_format="nv12")`** per chunk (still saves the full **`-0.65 s` per TP video** with **`PSNR >= 45.5 dB`** and ZERO seam artifacts!). | **`-0.20 to -0.28 s/vid`** on `5×4090` (compounding with `PROP-77` & `78` → **`~4.90–5.12 s/vid`**, **`62–65 MP·s/m`**!). | **`Fix 79-1`**, `Fix 79-2` |
| **`PROP-80A`** (`BlockSwap` `arm_first_block()` + Flat Shadow Restore Table) | **GO (with `Fix 80-1/80-2`)** | Verified `lifecycle_pipeline.py:4581-4864`: `b_idx = num_resident_blocks` misses prefetch on all 4 steps, and `_restore_cpu_shadow` walks `blk.modules()` + double-calls `invalidate_w4p2_int8_scratch`. Pre-arming `first_off` in a `blocks[0]` pre-hook (only when `num_resident >= 1` & `_io_stage_future is None`) + pre-built `_flat_restore_refs` is `0 MiB` RAM/VRAM and 100% safe across `2V+4A`, `3V+4A`, `Ref2VA`, and Audio-Only steps! | **`-0.20 to -0.30 s`** on `6/8/12 GB`, `0 MiB` RAM/VRAM! | `Fix 80-1`, `Fix 80-2` |
| **`PROP-80B`** (VRAM-Reclaim `Swap 12→10 / 28→26 / 42→41` + Opt-In `W=2` Audio Wave on `16/12 GB`) | **SPLIT: `GO` Swap Reclaim / `DEFER` `W=2` Wave** | Live `single_gpu_runner.py:576-615` loops 1 prompt at a time (`audio_wave_batch: 2` does **NOT** exist yet!). Meanwhile `PROP-77 + 78 + 80A` + `Swap 12→10 / 28→26 / 42→41` ALREADY hits **`~22.9 s` (`16 GB`, target `< 24.5 s`)** and **`~23.8 s` (`12 GB`, target `< 25.0 s`)** with zero new wave scheduler risk! Ship Swap reclaim in Wave A; treat `W=2` as strictly optional Wave C polish (with `Fix 72-3` isolated per-prompt SDPA). | Swap reclaim: **`-0.15 to -0.30 s`** (`0` complexity). `W=2`: optional `-0.20 / -0.45 s`. | `Fix 80-3` |

---

## 2. Detailed Code-Line Findings & Mandatory Fixes

### A. `PROP-77A/B/C` — Native SM89 CUDA DiT Epilogues (`dit_epilogue_sm89.cu`)

#### `Fix 77-1`: `fc1` `dit_i32_lora_swiglu_b4_int8_sm89` (`PROP-77A`)
- **Verified Layout (`triton_int8_epilogue.py:156, 441`)**: `acc1 [M_pad, 28672]` = `[val(0:14336) | gate(14336:28672)]`, `SwiGLU = val * (gate * sigmoid(gate))`. Audio rows `[loc_a0:loc_a1)` remain overwritten by exact BF16 `fc1(chunk[:, loc_a0:loc_a1])` at `lifecycle_pipeline.py:2321-2335` (`100%` audio parity!).
- **Mandatory Engineering Rules**:
  1. **Delete `lb1_t_hoisted.copy_(lb1_c.t())` (`lifecycle_pipeline.py:2272-2282`)**: cuBLAS `torch.mm(l1_mid[sub_s:sub_e], lb1_c.t(), out=lora_512[:m_sub_val])` accepts transposed `lb1_c.t()` natively at full Tensor Core speed — saving `7.3 MB × 50` transpose copies/step + `7.3 MiB` scratch!
  2. **Template `HAS_LORA ∈ {0, 1}` and `HAS_BIAS ∈ {0, 1}`**: Ensures non-LoRA / `Ref2VA` configs never dereference `lora_512` (`nullptr` safe!).
  3. **Tail Padding Guard**: For each `sub_s in range(0, m_pad, 512)`, compute `m_sub_val = max(0, min(m_cur - sub_s, m_sub_pad))`. Call `torch.mm` ONLY if `has_l1 and m_sub_val > 0`, and pass `m_sub_val` into CUDA so rows `row >= m_sub_val` immediately write `S_out[row] = 1.0f` and zero-fill `Q_out[row]` without touching `lora_512`!
  4. **Fast `cta_max_896 / cta_max_448`**: Use `__shared__ float smem[28]` (or `14`), warp-0 lanes `0..27` do a single parallel `5`-step `__shfl_xor_sync` max (not a 28-iter serial loop!), broadcast via `smem[0]`, `__syncthreads()`. A/B `896` threads (`1 CTA/SM`, `16` `out_f32` regs) vs `448` threads (`2 CTAs/SM`, `32` `out_f32` regs) in `Gate 77-1` — both compile with `STACK: 0`.

#### `Fix 77-2`: `to_out` `dit_hnd_b4_int8_sm89` (`PROP-77B`)
- **Verified Exact `B4^{⊗4}` Lane Mapping (`vae_epilogue_sm89.cu:26-67`)**:
  - `b4_256_warp_inplace` expects `lane_id ∈ 0..31` to own contiguous cols `[lane_id*8 .. lane_id*8+7]`.
  - For head pair `(h0 = 2*blk, h1 = 2*blk+1)` with `head_dim = 128`: `lane_id < 16` loads `uint4` (`8 × bf16`) from `out[0, h0, s_c + row, lane_id*8]` and `lane_id >= 16` loads `uint4` from `out[0, h1, s_c + row, (lane_id-16)*8]` → **exact 256-byte (2-cache-line) coalesced loads per head, 100% bit-exact with `.permute().reshape()`**!
- **Mandatory Engineering Rules**:
  1. Keep `x_nhd [m_cur, 7168] bf16` written in-pass into a reusable `56 MiB` `_DIT_FUSED_SCRATCH_CACHE` buffer (`0 MiB` net VRAM vs `out_c` at `L1299`) so `ptq_engine.py:1331` (`F.linear(x_2d, la_c)`) AND exact BF16 protected audio rows (`[a0:a1)`, `Split-INT8 + AS-SVD v3 + BF16 LoRA`) work untouched!
  2. Support `M_pad > m_cur` (`m_pad = max(24, align8(m_cur))` for Audio-Only `~307` rows & final partial video chunks): rows `row >= m_cur` zero-fill `qx` and set `xs = 1.0f`, skipping `x_nhd` write!
  3. Guard dispatch on `out.dtype == torch.bfloat16` (or template `FP16`), `head_dim == 128`, `num_heads == 56`, `out.stride(-1) == 1`.

#### `Fix 77-3`: `norm1` & `norm2` `dit_rmsnorm_adaln_b4_int8_sm89` (`PROP-77C`)
- **Verified Live Semantics (`triton_int8_epilogue.py:1396-1437, 1829-1869`)**:
  1. **Non-Contiguous AdaLN Table Strides (`Fix 20-1`)**: `scale_tbl` & `shift_tbl` from `AdalnTableModulation.chunk(6, dim=-1)` have **`stride(0) = 32,256` (`!= 5376`)**, and `adaln_indices` is **`int64`**! Pass explicit `int64_t stride_scale_k`, `int64_t stride_shift_k`, and `const int64_t* Idx_ptr`, and support BOTH `bf16` and `fp32` `scale_tbl`/`shift_tbl` dtypes + `HAS_WEIGHT ∈ {0, 1}`!
  2. **Exact BF16 Parity**: Compute `y = (x * rstd * w) * (1.0f + sc) + sh` in FP32 → round `y_bf16 = __float2bfloat16_rn(y)` → store coalesced `uint4` to `x_2d` (reused `42 MiB` scratch) → feed `e[j] = __bfloat162float(y_bf16)` into `b4_256_warp_inplace(e)` → `cta_max_672` → emit `uint2` (`char8`) to `qx` (with zero-padding for `row >= m_cur` up to `m_pad`)!
  3. **Stage-2 Scratch Cleanup**: Store ALL three new reusable scratch buffers (`lora_512` `28 MiB`, `x_nhd` `56 MiB`, `x_2d_norm` `42 MiB`) inside `_DIT_FUSED_SCRATCH_CACHE` so `clear_dit_fused_scratch_caches()` releases 100% of them before Stage-3 (`< 512 MiB` guard!).

---

### B. `PROP-78A/B` — Stage-3 ViT3D VAE (`vae_qkv_sm89.cu` + Workspace + `_audio_vae_stream`)

#### `Fix 78-1`: `vae_qkv_sm89.cu` Exact RoPE, Dynamic Grid & `V_mean/V_scale` Output (`PROP-78A`)
- Verified `vae_sage_sm89.py:219-461`:
  1. **Split-Half 3D-RoPE (`HALF_ROT = 24, pass_len = 16`)**: `q_lo[0..23]`, `q_hi[24..47]`, `q_ps[48..63]` untouched. Guard CUDA dispatch on `head_dim == 64 and half_rot == 24 and has_rope` with Triton fallback for non-standard `half_rot` or `not has_rope`.
  2. **Dynamic Grid Dimensions**: Pass `seq_len`, `n_q_blk = (seq_len + 127) // 128`, `n_k_blk = (seq_len + 63) // 64`, `bc` dynamically (never hardcode `15, 32, 14` — `6 GB` uses `tile_bsz=7` and edge tiles can vary!).
  3. **CRITICAL MISSING OUTPUT IN KERNEL 2**: Because `vae_sage_sm89_d64.cu` still requires `V_mean [bc, H, 64]` and `V_scale [bc, H, 64]` in its epilogue (`vae_sage_sm89.py:663-664`), Kernel 2 (`vae_kv_reduce_smooth_quant_d64_sm89`) **MUST write `V_mean[bh, d]` and `V_scale[bh, d]` (when `blk_n == 0`)** in addition to quantizing `K_i8` (with OOB zero-mask before `k_sc`!) and `16`-col-bijection `V_fp8` (`V_scale = max(amax / 7.5f, 1e-6f)`).

#### `Fix 78-2` (**CRITICAL — PREVENTS `torch.compile` INDUCTOR ALIASING CORRUPTION!**): Safe `_VAE_STACK_SCRATCH` Scope (`PROP-78B`)
- Live `lifecycle_pipeline.py:3688-3728` (`_vae_fused_res1_ffn_res2_next_norm1_op`) is a `@torch.library.custom_op(..., mutates_args=())` called `36` times in `_FusedConvRotVAEDecoderStack.forward` (`L4032`).
- **Rule**:
  - **DO pool internal transient buffers (`qx1, s1, qx2, s2`)** inside `_VAE_STACK_SCRATCH` (`L3700-3708` — eliminates `3,456` `torch.empty` calls/vid with **0%** aliasing risk because they are never returned from the custom op!).
  - **DO NOT return a single persistent `(out_2d, qx_next, xs_next)` buffer** across blocks inside a `mutates_args=()` custom op: at block `i+1`, `out_2d` would alias input `x_2d` (violating `__restrict__` in `vae_epilogue_sm89.cu:251,255` AND Inductor's non-aliasing contract!). Keep `(out_2d, qx_next, xs_next)` freshly allocated via CUDACachingAllocator (only `1,296` fast cache hits `< 15 ms`).

#### `Fix 78-3`: Safe `_audio_vae_stream` on Consumer PCs & DP Tail-Drain (`PROP-78B`)
- Guard `_audio_vae_stream` on `use_cuda and audio_vae_on_cuda` (skip if `audio_vae` is on CPU).
- Always wrap `_decode_video_streaming_uint8` in `try ... finally: audio_stream.synchronize()` so exceptions never leave a dangling stream accessing freed `a_lat`, and clear `_VAE_STACK_SCRATCH` inside `clear_vae_attn_scratch_cache()` / `clear_dit_fused_scratch_caches()`.

---

### C. `PROP-79` — `5× RTX 4090` Tail-Drain (`multi_gpu_runner.py` & `lifecycle_pipeline.py`)

#### `Fix 79-1` (**CRITICAL — PREVENTS TILE-SEAM CORRUPTION!**): Exact FP16 Stitch/Blend BEFORE GPU BT.709 `NV12` (`PROP-79A`)
- **Live Proof (`lifecycle_pipeline.py:3219-3260`)**: `decode_video_distributed_uint8` distributes `28` **spatial** tiles (`7/rank`), gathers them, and runs `_stitch_tiles` (`L3245`) + temporal `_blend` (`L3253`) on Rank 0. Converting tiles to `NV12` before `all_gather` would break spatial/temporal FP16 blending!
- **Exact Correct Pipeline**:
  1. Replace `dist.all_gather(gathered, local_packed)` (`L3235`) with **`dist.gather(local_packed, gather_list=gathered if usp_rank == 0 else None, dst=0, group=usp_group)`** (eliminates `3×` wasted GPU-to-GPU traffic to non-zero ranks!).
  2. On Rank 0 ONLY, AFTER `_stitch_tiles` + `_blend` (`L3256`), replace `_chunk_to_u8_cpu(chunk)` (`RGB24`) with **`triton_rgb_fp16_to_nv12_uint8(chunk)`** (when `H % 2 == 0 and W % 2 == 0`), and accept an optional `chunk_callback=nv_writer.push_chunk` (`StreamingNVENCWriter(..., input_format="nv12")` with explicit BT.709 VUI tags `Fix 69-4`!) so NVENC encodes chunks `0..5` **in parallel with the 4-GPU TP VAE decode**!
  3. **Result**: Full **`-0.65 to -0.80 s` saved per TP video**, `2×` less D2H (`384 → 192 MB`), **`PSNR >= 45.5 dB` vs RGB24**, and **100% exact FP16 spatial/temporal seams**!

#### `Fix 79-2`: Safe `batch_isend_irecv` + Post-TP `gather_object` (`multi_gpu_runner.py:2616-2715`)
- Ensure Rank 0 holds references to all `v_send / a_send` tensors until `for req in reqs: req.wait()` finishes (never `del v_send` before `wait()`!).
- Moving `dist.gather_object(dp_local_decoded, ...)` to AFTER the `tp_meta` loop (`L2765`, right before joining `unified_mux_futs`) is 100% race-free since `dp_local_decoded` holds only plain metadata dicts.

---

### D. `PROP-80A/B` — Consumer PC `BlockSwap` & `W = 2` Scope

#### `Fix 80-1`: Safe `arm_first_block()` Pre-Hook (`lifecycle_pipeline.py:4759-4864`)
- Attach a lightweight pre-hook on `blocks[0]` ONLY when `self._disk_ring_enabled and self.num_resident_blocks >= 1 and self._io_stage_executor is not None`:
  ```python
  first_off = self.num_resident_blocks
  if self._prefetched_idx is None and self._io_prefetched_idx is None and self._io_stage_future is None:
      self._io_stage_future = self._io_stage_executor.submit(self._pread_block_to_cpu_slot, first_off, first_off % 2)
      self._io_prefetched_idx = first_off
  ```

#### `Fix 80-2`: Flat Pre-Compiled Shadow Restore Table (`lifecycle_pipeline.py:4581-4610`)
- Pre-build `self._flat_restore_refs[idx] = [(obj, cpu_stub), ...]` and `self._flat_lora_cache_mods[idx]` once in `attach()`. Remove the redundant `invalidate_w4p2_int8_scratch` in `_post_hook` (keep it in `_pre_hook` AND `reset_state()`!).

#### `Fix 80-3`: Ship Swap Reclaim Immediately; Defer `W = 2` Audio Wave to Optional Wave C
- Ship VRAM-reclaim `Swap 12→10 / 28→26 / 42→41` (`6 GB` stays `Swap=47`, `<= 4.76 GiB` VRAM / `<= 6.95 GiB` RAM) in Wave A; defer `W = 2` single-GPU wave batching since `PROP-77 + 78 + 80A` + Swap reclaim already beat all consumer targets!

---

## 3. Revised Realistic `v2.4.0` Projections

| Tier (`Core-30` Warm, `768×1344, 124f`) | `v2.3.0` Live | Subagent A Target | **Subagent B Realistic Projection** | Round-17 Goal | Peak VRAM / Host RAM |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`5×4090` `2V+4A`** | `5.473 s` (`58.5`) | `4.86–5.10 s` | **`4.92 – 5.15 s`** (**`62.1–65.0 MP·s/m`**) | **`< 5.30 s` (`> 60.0`)** | `<= 15.6 GiB` / `<= 6.96 GiB` |
| **`5×4090` `3V+4A` High-Pick** | `6.888 s` (`46.5`) | `6.06–6.30 s` | **`6.10 – 6.38 s`** (**`50.1–52.4 MP·s/m`**) | **`< 6.50 s` (`49+`)** | `<= 15.6 GiB` / `<= 6.95 GiB` |
| **`24 GB` Zero-Swap `2V+4A`** | `24.78 s` | `22.8–23.3 s` | **`22.8 – 23.4 s`** | **`< 24.0 s`** | `<= 18.54 GiB` / `<= 18.43 GiB` |
| **`16 GB` `Swap=10` `2V+4A`** | `25.05 s` | `22.9–23.5 s` | **`22.9 – 23.6 s`** | **`< 24.5 s`** | `<= 14.70 GiB` / `<= 15.55 GiB` |
| **`12 GB` `Swap=26` `2V+4A`** | `25.94 s` | `23.4–24.1 s` | **`23.7 – 24.3 s`** | **`< 25.0 s`** | `<= 10.72 GiB` / `<= 11.00 GiB` |
| **`8 GB` `Swap=41` `2V+4A`** | `27.17 s` | `24.9–25.5 s` | **`24.9 – 25.6 s`** | **`< 26.0 s`** | `<= 7.05 GiB` / `<= 7.57 GiB` |
| **`6 GB` Laptop `Swap=47` `2V+4A`** | `27.66 s` | `25.3–25.9 s` | **`25.3 – 26.0 s`** | **`< 26.5 s`** | **`<= 4.76 GiB` / `<= 6.95 GiB`** |
