# Subagent B — Round-16 (`v2.3.0`) Adversarial Feasibility, Register/SM, Aliasing & Exactness Audit (`PROP-73` – `PROP-76`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round16_proposals.md` (`PROP-73A/B/C`, `PROP-74A/B`, `PROP-75A/B/C`, `PROP-76A/B`)  
> **Verified Live Baseline**: `v2.2.0` (`c9056ac`: `sparge_sage_sm89.cu`, `vae_sage_sm89_d64.cu`, `vae_sage_sm89.py`, `convrot.py`, `triton_int8_epilogue.py`, `lifecycle_pipeline.py`, `multi_gpu_runner.py`)

---

## 1. Executive Verdict Table

| Proposal | Verdict | Critical Traps / Bugs Caught in Live Code | Realistic Revised Gain | Mandatory Fixes |
| :--- | :--- | :--- | :--- | :--- |
| **`PROP-73A`** (`vae_epilogue_sm89.cu` Single-Pass `SwiGLU+B4+INT8`) | **GO (with `Fix 73-1`)** | Verified `B4^{⊗4}` (`convrot.py:101-109`) factors cleanly into `2` in-thread + `2` warp stages using **3 `__shfl_xor_sync` (`^d1`, `^d2`, `^(d1\|d2)` since `3-q == q^3`)** — bit-exact, `0` SMEM, `~56 regs/thread`, `STACK: 0`, 100% coalesced `int4`/`char4`! Must guard `k_mid % 2048 == 0` with Triton fallback. | **`-0.38 to -0.46 s/vid`** S3, `-16.8 MiB` VRAM, bit-exact. | `Fix 73-1` |
| **`PROP-73B`** (Inter-Block FP32 Res + `RMSNorm+B4+INT8`) | **CONDITIONAL-GO** | **TWO TRAPS CAUGHT**: (1) `diffusers` runs `for blk in self.transformer_blocks: h = blk(h, rope)` — returning a tuple `(h, qx, xs)` breaks block 35 and stashing on `self` breaks `torch.compile(fullgraph=True)`! Must wrap the decoder block-stack in `_FusedConvRotVAEDecoderStack`. (2) `qx_qkv_next` is `49.1 MiB` (not `103 MB`!), safe on `6 GB` (`24.6 MiB` at `tile_bsz=7`), and must slice `[b0*S : b1*S]` to interoperate with `PROP-73C` `b_step`! | **`-0.50 to -0.65 s/vid`** S3, bit-exact. | `Fix 73-2` |
| **`PROP-73C`** (`vae_sage_sm89_d64 v2` + L2 `b_step`) | **CONDITIONAL-GO** | `pv_h2[4][4]` is **`16` `uint32` regs** (not `8` as stated in line 78!), giving `92 + 16 = 108 <= 128` regs → still fits `2 CTAs/SM` with `STACK: 0`! Must enforce **`Fix 70-2` flush-before-rescale invariant** and test `b_step ∈ {2, 7, 14}` (evenly dividing `14` avoids duplicate scratch cache keys). | **`-0.20 to -0.32 s/vid`** S3, **`-300 MiB`** scratch VRAM. | `Fix 73-3` |
| **`PROP-74A`** (`sparge_sage_sm89.cu v3` Half-K `PV\|\|EX2`, `STACK: 0`) | **CONDITIONAL-GO** | **HIDDEN FMA COST CAUGHT**: Splitting `PV` into `kc=0` + `kc=1` loops doubles `__half22float2` + `o_acc +=` (`+96` FP32/H2F ops/blk = `~24` cyc/warp), eating ~20% of the `128`-cyc SFU overlap! Net realistic speedup is **`12–16%` (`60.3 → 51–53 ms`, not `48.5 ms`)**. Exact `l_ij0/1` warp-shuffle math verified clean. | **`-0.38 to -0.55 s`** 1-GPU (`-0.11 to -0.16 s/vid` `5×4090`). | `Fix 74-1` |
| **`PROP-74B`** (Fused `V_stats` in DiT `to_qkv`) | **CONDITIONAL-GO** | **CALL-SITE TRAP**: `to_qkv` runs in **8 slices** (`chunk_qkv_halves=True` on `<= 16 GB`, `L1162`), on **Audio-Only** steps (no `SpargeSage`), and on **`Ref2VA`**. Must make `v_stats_out` strictly opt-in on full joint-AV `SpargeSage` steps and align `qkv_step` to a multiple of `BLOCK_S` (`16`)! | **`-0.06 to -0.10 s`** 1-GPU (`-0.02 s/vid` `5×4090`). | `Fix 74-2` |
| **`PROP-75A`** (`to_out` Direct-HND `B4+INT8` + `A_rot`) | **CONDITIONAL-GO** | **TWO TRAPS CAUGHT**: (1) Must gather protected audio rows (`[aud_a0:aud_a1)`, `<= 307` rows, `< 0.02 ms`) into exact BF16 for `Split-INT8 + AS-SVD v3 + BF16 LoRA`! (2) `BlockSwapManager` does **NOT** cache `to_out` `A_rot` — compute `A_rot = b4(A)` ONCE per block (`0.015 ms`) into a single `1.75 MiB` scratch (`0 MiB` bloat, `0` aliasing!). | **`-0.20 to -0.26 s`** 1-GPU (`-0.06 s/vid` `5×4090`). | `Fix 75-1` |
| **`PROP-75B`** (`sub_m=512` `ffn_rot_buf` + cached `lb_t`) | **KILL AS WRITTEN → REWRITE WITH `Fix 75-2/75-3`!** | **TWO CATASTROPHIC BUGS CAUGHT!!** (1) Live `triton_int8_epilogue.py:2013` ALREADY FALSIFIED small `cm_rot`: at `sub_m=512`, `grid=(cdiv(512,16),)=(32,)` leaves **`96/128` SMs IDLE (`25%` SM util → `2–3×` SLOWER!!)**! Must use a **2D grid `(cdiv(512,16), 8) = 256 CTAs`** (`7` `B4-256` cols/CTA + `s_partial[M,8]` max-reduce)! (2) Caching `lb_t` keyed on `(data_ptr, shape)` **SILENTLY CORRUPTS `BlockSwapManager`** (even blocks reuse identical `gpu_ring_slots[0]` `data_ptr`!) AND caching `50` blocks adds **`+612 MiB` → OOMs `16 GB`!** Fix: hoist the `12.25 MiB` scratch `lb_t` copy **ONCE per block** outside the `10`-chunk `s` loop (`0 MiB` extra VRAM, `90%` transpose cut, `0` aliasing!). | **`-0.22 to -0.34 s`** 1-GPU (`-0.08 s/vid` `5×4090`), **`-205 MiB` VRAM** (ONLY with `Fix 75-2/75-3`!). | **`Fix 75-2`**, **`Fix 75-3`** |
| **`PROP-75C`** (Async `LogMKVCache` + `16/12 GB` `W=2`) | **CONDITIONAL-GO** | Must enforce strict `_logm_stream.wait_stream(cur_stream)`, `src.record_stream(_logm_stream)`, `wait_all_pending()` before Step 2 & in `clear()/finally:`, and `Fix 72-3` isolated per-prompt SDPA inside `_VEDADiffusersAttnProcessor` for `16/12 GB` `W=2`! (`+21.4 MiB` VRAM / `+21.4 MiB` RAM for double-buffered GPU+CPU bounce slots.) | **`-0.28 to -0.34 s`** (`6/8/12/16 GB`) + **`-0.35 / -0.65 s`** (`16/12 GB` `W=2`). | `Fix 75-4` |
| **`PROP-76A`** (`5×4090` Unified `tail_mux_pool` + Zero-Pickle Tail Handoff) | **CONDITIONAL-GO** | **DTYPE MISREAD CAUGHT**: `v_lat_cpu` is **ALREADY `float16`** (`multi_gpu_runner.py:2474, 2507`, `6.0 MB/vid`, NOT `12.0 MB` FP32!). Still worth `-0.3 to -0.6 s` zero-pickle + `-1.0 to -1.8 s` unified `tail_mux_pool` (`-0.06 to -0.08 s/vid`), plus **`-0.30 to -0.36 s/vid`** from the `PROP-73` GPU-0 backlog cascade! Must join `all_mux_futs` before Rank 0 finalizes manifest. | **`-0.35 to -0.44 s/vid`** on `5×4090` (`2V+4A` & `3V+4A`). | `Fix 76-1` |
| **`PROP-76B`** (`AB2-Video` `2V+4A` PickScore Probe) | **GO (Gated Probe)** | Exact Euler sign verified against `lifecycle_pipeline.py:6331-6344`: `dt_v = sigma_i - sigma_{i+1} > 0`, `x0_hat(1) - x0_hat(0) = 0.9231*(v1 - v0)` → **`+beta * (v1 - v0)` IS SIGN-CORRECT!** Do NOT route through legacy `ms_beta` (`L6343` multiplies by `6.0×` and clamps at `0.15`); pass raw `beta ∈ {0.03, 0.06, 0.10}` directly and kill immediately if `Gate 76-1` fails. | `0.000 s` cost; strictly gated (`PickScore >= +0.07`, `VBench >= 75.80`). | `Fix 76-2` |

---

## 2. Detailed Technical Findings & Mandatory Fixes

### A. `PROP-73A/B/C` — Stage-3 ViT3D VAE Native SM89 Epilogues & Attention

#### `Fix 73-1`: Exact `B4^{⊗4}` In-Register Factoring & Safety Guard (`vae_epilogue_sm89.cu`)
- Verified `src/minimax_h3_foundry/quant/convrot.py:101-109, 173-179`:
  $$B_4 = \frac{1}{2}\begin{pmatrix}1&1&1&-1\\1&1&-1&1\\1&-1&1&1\\-1&1&1&1\end{pmatrix}, \qquad y_q = \frac{1}{2}(a_0+a_1+a_2+a_3) - a_{3-q}.$$
- **Exact 3-Shuffle Warp Butterfly Proof**: With `32` threads/warp owning `8` contiguous elements `[lane*8 + 0..7]` of a `256`-element `B4^{⊗4}` block:
  - Stage 1 (`stride=1`): in-thread on `(0,1,2,3)` and `(4,5,6,7)`.
  - Stage 2 (`stride=4`): `(e[0], e[4])` in-thread paired with `lane ^ 1` (`1` shuffle!).
  - Stage 3 (`stride=16`, lane deltas `d1=2, d2=4`) and Stage 4 (`stride=64`, lane deltas `d1=8, d2=16`): since `3 - q == q ^ 3` in binary, each warp stage needs **ONLY 3 `__shfl_xor_sync` ops per value** (`0` SMEM, `0` bank conflicts, 100% bit-exact!):
    ```cpp
    float pair_sum = a + __shfl_xor_sync(0xffffffffu, a, d1);
    float s_all    = 0.5f * (pair_sum + __shfl_xor_sync(0xffffffffu, pair_sum, d2));
    float a_rev    = __shfl_xor_sync(0xffffffffu, a, d1 | d2);
    float y        = s_all - a_rev;
    ```
- **Register Count**: `4` sequential `B4-256` blocks/warp store `16` `__half2` registers (`out_h2[16]`) + `8` live FP32 working regs + pointers ≈ **`56–64` regs/thread** (`4 CTAs/SM`, `STACK: 0`). Strictly guard dispatch on `k_mid == 8192` (or `k_mid % 2048 == 0` with `k_mid <= 8192`) and `d_in == 2048`, falling back to Triton otherwise.

#### `Fix 73-2`: Zero-Graph-Break Inter-Block Handoff & `b_step` Compatibility (`PROP-73B`)
- **Live Trap (`lifecycle_pipeline.py:3560-3660`)**: `diffusers`' `AutoencoderKLMiniMaxH3.decoder` iterates `for block in self.transformer_blocks: hidden_states = block(hidden_states, rotary_emb)`.
  - Returning a tuple `(hidden_states, qx_qkv, xs_qkv)` from `_FusedConvRotVAEBlock.forward` crashes after block 35; storing `(qx_qkv, xs_qkv)` on a Python attribute breaks `torch.compile(fullgraph=True)`.
- **Mandatory Architecture**:
  1. Replace the decoder's block loop (or wrap `decoder.transformer_blocks` inside a single `_FusedConvRotVAEDecoderStack(nn.Module)` called by `decoder.forward`) so `(qx_qkv, xs_qkv)` flows explicitly as local tensors from block `i` → block `i+1` inside ONE `torch.compile(fullgraph=True)` graph!
  2. **Exact VRAM Size**: `qx_qkv_next` is `M × 2048 × 1 B` = **`49.1 MiB`** at `tile_bsz=14` (`24.6 MiB` at `tile_bsz=7` on `6 GB` — NOT `103 MB`!). Inside block `i+1`'s `vae_convrot_qkv_sm89_attn`, slice `qx_qkv[b0*S : b1*S]` and `xs_qkv[b0*S : b1*S]` so `PROP-73B` composes seamlessly with `PROP-73C`'s `b_step` loop AND `6 GB` `chunk_m = 4096`!
  3. **In-Place Safety under `torch.compile`**: Clone `hidden_states` once at entry to `_FusedConvRotVAEDecoderStack` (or mark custom op `mutates_args=()` returning a fresh buffer / single internal ping-pong) so Dynamo never hits an input-mutation error.

#### `Fix 73-3`: `vae_sage_sm89_d64.cu v2` Register Count, Flush Invariant & Clean `b_step` Divisors (`PROP-73C`)
- **Register Check (`vae_sage_sm89_d64.cu:156, 345-370`)**: `dt2 = 0..3` produces `4` `uint32` FP16x2 accumulators (`d0_a, d1_a, d0_b, d1_b`) per `dt2` → `uint32_t pv_h2[4][4]` = **`16` `uint32` registers** (not `8`). Total: `92 + 16 = 108 <= 128` regs → still holds **`2 CTAs/SM` with `STACK: 0`**!
- **Mandatory Flush-Before-Rescale Invariant (`Fix 70-2`)**:
  - Whenever `(need_r0 || need_r1) && acc_cnt > 0`, **MUST flush `pv_h2` into `o_acc` and reset `acc_cnt = 0` BEFORE executing `o_acc *= alpha0 / alpha1`**!
  - Also flush `if (acc_cnt > 0)` after the `blk_n` loop exits before normalizing by `inv_l0 / inv_l1`, and verify `V_scale = v_amax / 3.75f` matches between `_vae_kv_smooth_quant_d64_kernel` and `vae_sage_sm89_d64.cu`.
- **`b_step` Scratch Hygiene (`vae_sage_sm89.py:59, 578`)**: Prefer divisors of `tile_bsz = 14` (`b_step ∈ {2, 7, 14}`) in `Gate 73-1` (`b_step = 2` hits 1 single cache key, `-326 MiB` VRAM, `29.4 MB` `K+V` 100% L2-hot!). If `b_step = 3` wins wall time, cap `_VAE_ATTN_SCRATCH_CACHE` to `2` keys (`bc=3` and remainder `bc=2` = `80 MiB`).

---

### B. `PROP-74A/B` — `sparge_sage_sm89.cu v3` & Fused `V_stats`

#### `Fix 74-1`: Half-K `PV || EX2` FMA Cost Accounting & Exact `l_ij` Reduction (`sparge_sage_sm89.cu v3`)
- Verified `sparge_sage_sm89.cu:288-385`:
  - Accumulating `l_ij0/l_ij1` across `nt=0..3` (before `PV kc=0`) and `nt=4..7` (interleaved inside `PV kc=0`), then executing the 4 `__shfl_xor_sync` reductions + `l_i = l_i * alpha + l_ij` right after `PV kc=0`, is **100% mathematically identical** to `v2.2.0`.
  - **FMA Overhead Reality**: Splitting `PV` into 2 separate `dt2=0..7` loops executes `__half22float2` + `o_acc +=` **TWICE per KV block** (`+96` FP32/H2F ops/warp ≈ `+24` FMA cycles), recovering ~100 of the 128 SFU cycles. Expect **`~51–53 ms` (`keep=0.65`) / `~21.5–22.5 ms` (`keep=0.27`)** — set `Gate 74-1` pass bar to **`STACK: 0`, `cos >= 0.9999`, `<= 54.0 ms` (`keep=0.65`) AND `<= 23.0 ms` (`keep=0.27`)**.

#### `Fix 74-2`: Safe Opt-In `V_stats` Across `chunk_qkv_halves`, Audio-Only & `Ref2VA` (`PROP-74B`)
- Live `lifecycle_pipeline.py:1155-1208` calls `to_qkv` in **8 chunks** (`<= 16 GB`), on **Audio-Only** steps (no `SpargeSage`), and on **`Ref2VA`**.
- Gate `emit_v_stats` strictly on `full_av_sparge_step` (never on Audio-Only!), align `qkv_step = ((qkv_step + 15) // 16) * 16` so chunk boundaries align with `BLOCK_S = 16`, allocate ONE `[H, total_qkv_blocks, 128]` partial buffer before the chunk loop, and pass `(v_sum, v_min, v_max)` directly into `smooth_quant_v_fp8_blk64_perm16`!

---

### C. `PROP-75A/B/C` — DiT Epilogues & Async `LogMKVCache`

#### `Fix 75-1`: `to_out` Direct-HND Audio Protection & `0 MiB` `A_rot` Scratch (`PROP-75A`)
- Verified `lifecycle_pipeline.py:1125-1148`:
  1. **Protected Audio Rows**: Whenever `[s_c, e_c)` overlaps protected audio tokens (`[aud_a0, aud_a1)`), gather ONLY those `<= 307` rows (`out[:, :, g_a0:g_a1, :].permute(0, 2, 1, 3).reshape(-1, 7168).to(out_dtype)`, `4.2 MiB`, `< 0.02 ms`) and route them through `to_out0`'s exact BF16 `Split-INT8 + AS-SVD v3 + BF16 LoRA` path!
  2. **`0 MiB` `A_rot` Computation**: `BlockSwapManager` does **NOT** pre-cache `to_out` `A_rot`. Instead of caching `50 × 1.75 MiB = 87.5 MiB` on GPU, compute `A_rot = b4_kronecker_block(to_out0.lora_a_buf, 256)` **ONCE per block** (`0.015 ms`!) into a single reusable `1.75 MiB` scratch BEFORE the `for s_c in range(0, seq_len, 4096):` loop! (`0 MiB` VRAM bloat, `0` `BlockSwap` aliasing risk!)

#### `Fix 75-2` (**CRITICAL — PREVENTS `3×` REGRESSION!**): 2D Column-Split Grid for `sub_m = 512` `ffn_rot_buf` (`PROP-75B`)
- **Live Proof (`triton_int8_epilogue.py:2013, 2083`)**:
  - Launching `(triton.cdiv(512, 16),) = (32,)` CTAs on `128` SMs leaves **`96` SMs completely idle (`25%` utilization → `~35 ms/blk`, `+2.5 s/vid` SLOWER!!)**.
- **Mandatory Rewrite**:
  - Split the `56` `B4-256` column blocks (`14,336 / 256 = 56`) across **`N_COL_SPLITS = 8` CTAs** (`7` `B4-256` blocks per CTA) with 2D grid **`(triton.cdiv(m_sub_val, 16), 8)` = `32 × 8 = 256` CTAs (`2 CTAs/SM` = 100% SM utilization!)**.
  - Each CTA writes its `7`-block max to `s_partial[row, pid_c]` (`512 × 8 × 4 B = 16 KB` — `0` atomics!), and Pass 2 (`_quant_fp32_with_scale_kernel`, vectorized `128-bit` loads) reduces the `8` scalars per row on the fly in registers (zero extra kernel!) while reading the **`29.4 MiB` `fp32` `rot_buf` 100% out of L2 cache** (`-205 MiB` VRAM saved!).

#### `Fix 75-3` (**CRITICAL — PREVENTS `BlockSwap` CORRUPTION & `16 GB` OOM!**): Hoist Per-Block `lb_t` Transpose (`0 MiB` VRAM!)
- **Two Bugs Caught in Subagent A's `(data_ptr, shape)` Cache**:
  1. Under `BlockSwapManager` (`disk_ring_buffer`), all even offloaded blocks (`4, 6, ..., 48`) share the **EXACT SAME** `gpu_ring_slots[0].data_ptr() + rel_off` → caching by `(data_ptr, shape)` silently feeds Block 4's LoRA into Blocks 6..48!
  2. Caching `lb_t` across all `50` resident blocks adds `50 × (7.0 + 5.25) =` **`612.5 MiB` GPU VRAM → OOMs `16 GB` (`14.98 GiB` cap)!**
- **Mandatory Zero-VRAM Fix**:
  - Hoist `lb_t.copy_(lora_b.t())` **ONCE per block** BEFORE the `for s in range(0, seq_len, step_m):` loop (and likewise ONCE per block before `chunk_qkv_halves` on `to_qkv`) using the existing single `7.0 + 5.25 = 12.25 MiB` scratch! Eliminates **90% of transpose traffic with `0 MiB` extra VRAM and ZERO `BlockSwap` aliasing risk**!

#### `Fix 75-4`: Race-Free Async `LogMKVCache` Double-Buffer + Isolated `W = 2` Audio Wave (`PROP-75C`)
- **Step 1 Async Capture (`_logm_stream` + `1`-worker CPU thread, `2 × 10.7 MiB` pinned bounce slots)**:
  1. Before overwriting `bounce[b % 2]`, call `prev_fut[b % 2].result()` (waits only for block `b - 2`'s CPU copy!).
  2. On `_logm_stream`: `_logm_stream.wait_stream(cur_stream)`, `src.record_stream(_logm_stream)`, `bounce[b % 2].copy_(src, non_blocking=True)`, record `ev`, submit CPU `lambda: (ev.synchronize(), dst[b].copy_(bounce[b % 2]))`.
  3. **Mandatory Drain**: Call `logm_kv_cache.wait_all_pending()` at the end of Step 1 (before Step 2 reads `dst[48..49]`), inside `clear()`, and in `finally:` on exceptions!
- **Steps 2 & 3 Prefetch**: Double-buffered GPU staging (`2 × 10.7 MiB = 21.4 MiB` VRAM, verified safe on `6 GB` after `Fix 75-2` frees `205 MiB`!) with per-slot GPU `compute_done[slot]` event wait before H2D overwrite.
- **`16 / 12 GB` Opt-In `W = 2`**: Enforce `Fix 72-3` (loop `w = 0..W-1` inside `_VEDADiffusersAttnProcessor` for isolated per-prompt SDPA, ZERO cross-prompt bleed!) and keep `audio_wave_batch: 1` hard-locked on `6 GB` and `8 GB`.

---

### D. `PROP-76A/B` — `5×4090` Tail-Drain & Gated `AB2-Video` Probe

#### `Fix 76-1`: Accurate FP16 Tail-Handoff & Unified `tail_mux_pool` (`multi_gpu_runner.py:2540-2710`)
- Verified `multi_gpu_runner.py:2474, 2507`: `v_lat_cpu` is **ALREADY `torch.float16`** (`6.0 MB/vid`, NOT `12.0 MB` FP32).
- Implement BOTH cleanups:
  1. **Unified `tail_mux_pool = ThreadPoolExecutor(max_workers=3)`** spanning BOTH `dp_items` and `tp_items` (removes the `L2661` synchronous `dp_mux_futs` barrier before `tp_items` → `-1.0 to -1.8 s` tail wall). Join ALL futures (`for f in all_mux_futs: f.result()`) **before** Rank 0 finalizes results!
  2. **Zero-Pickle Tensor Handoff**: `broadcast_object_list` sends tiny metadata dicts (`< 4 KB`), followed by direct pinned/GPU `dist.send`/`dist.recv` (Rank 0 → Rank `r` in deterministic loop `for r in range(1, world_size):` with matching `dist.recv` on Rank `r` — **zero deadlock!**) for DP slices and `dist.broadcast` ONLY for `tp_items` (`-0.3 to -0.6 s` tail wall).

#### `Fix 76-2`: Exact `AB2-Video` Implementation (`lifecycle_pipeline.py:6331-6344`)
- Verified Euler convention: `dt_v = vid_sigmas[i] - vid_sigmas[i + 1] > 0`, `x_{i+1} = x_i + dt_v * v_i`, so `x0_hat(1) - x0_hat(0) = 0.9231 * (v_1 - v_0)` → **`v_1^AB2 = v_1 + beta * (v_1 - v_0)` IS SIGN-EXACT**.
- Do **NOT** reuse `ms_beta` (`L6343` scales by `dt_v / (2 * prev_dt_v) = 6.0×` and clips at `0.15`). Wire a clean `ab2_video_beta: float = 0.0` applied ONLY on Step 1 of `2V+4A` (`i == 1`, audio untouched), test `beta ∈ {0.03, 0.06, 0.10}` on `Core-8` (`Gate 76-1`), and kill immediately if `PickScore < +0.07` or `VBench < 75.80` or `E_warp > 0.0063`.

---

## 3. Revised Realistic `v2.3.0` Projections & Ranked Execution Order

| Tier (`Core-30` Warm, `768×1344, 124f`) | `v2.2.0` Live | Subagent A Target | **Subagent B Realistic Projection** | Peak VRAM / Host RAM |
| :--- | :---: | :---: | :---: | :---: |
| **`5×4090` `2V+4A`** | `5.736 s` | `4.88–5.18 s` | **`5.05 – 5.30 s`** (**`59–63 MP·s/m`**) | `<= 15.4 GiB` / `<= 6.95 GiB` |
| **`5×4090` `3V+4A` High-Pick** | `7.044 s` | `5.95–6.30 s` | **`6.15 – 6.45 s`** (**`49–52 MP·s/m`**) | `<= 15.4 GiB` / `<= 6.95 GiB` |
| **`24 GB` Zero-Swap `2V+4A`** | `25.58 s` | `22.9–23.6 s` | **`23.3 – 24.0 s`** | `<= 18.3 GiB` / `<= 18.4 GiB` |
| **`16 GB` `Swap=12` `2V+4A`** | `27.05 s` | `23.8–24.6 s` | **`24.2 – 25.0 s`** *(with `W=2`)* | `<= 14.1 GiB` / `<= 16.2 GiB` |
| **`12 GB` `Swap=28` `2V+4A`** | `27.30 s` | `23.8–24.7 s` | **`24.3 – 25.2 s`** *(with `W=2`)* | `<= 10.1 GiB` / `<= 11.6 GiB` |
| **`8 GB` `Swap=42` `2V+4A`** | `~27.6 s` | `24.6–25.4 s` | **`25.0 – 25.8 s`** *(`W=1`)* | `<= 6.75 GiB` / `<= 7.6 GiB` |
| **`6 GB` Laptop `Swap=47` `2V+4A`** | `27.84 s` | `24.9–25.7 s` | **`25.2 – 26.0 s`** *(`W=1`)* | **`<= 4.75 GiB` / `<= 6.95 GiB`** |
