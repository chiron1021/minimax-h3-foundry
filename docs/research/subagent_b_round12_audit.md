# Subagent B — Round-12 (`v1.9.0`) Adversarial Feasibility, Kernel Math & Code-Line Audit (`PROP-57` – `PROP-60`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round12_proposals.md` (`PROP-57` – `PROP-60`)  
> **Audited Codebase**: `v1.8.0` (`src/minimax_h3_foundry/`, `diffusers==0.43.0` `AutoencoderKLMiniMaxH3` & `SwiGLU`, `triton==3.5.1`)

---

## Executive Verdict Table

| Sub-Proposal | Component | Verdict | Key Audit Finding / Mandatory Action |
|---|---|---|---|
| **`PROP-57A`** | `ConvRot-INT8` ViT3D VAE FFN + Fused SwiGLU-B4-INT8 | **`APPROVE WITH FIXES`** | Chunk at `chunk_m=2048` + 2-stage L2-resident kernel (`Fix 57-1`: avoids `1.65 GiB` `6 GB` OOM & `4.28 ms` 2-pass slowdown!); wrap as `@torch.library.custom_op` for 0 `torch.compile` graph breaks (`Fix 57-2`); `6 GB` `tile_bsz=7` fits `~4.61 GiB` (`Fix 57-3`). |
| **`PROP-57B`** | Async `s3_mux_pool` + `NVENC p1` + Cached Tile RoPE | **`APPROVE WITH FIXES`** | Bound `s3_mux_pool(max_workers=2)` to `<= 2` in-flight futures + join in `finally:` (`Fix 57-4`). |
| **`PROP-58A`** | `PP4` 2-Subwave AO + `63`-Tick Video Ring | **`APPROVE WITH FIXES`** | **REJECT** `s_ao`/`s=0` interleaving; use clean `step_stride=4` (`9` mini-ticks, NOT `6`!) in `flush_ao_wave` (`Fix 58-1`) + **`6`-prompt final wave (`p=24..29`)** to actually achieve `63` ticks without causality violation (`Fix 58-2`). |
| **`PROP-58B`** | Step-1-ONLY `SpargeSage` Interior `0.21–0.23` | **`APPROVE`** | `sparse_cache.py:324` already locks Step 0 (`> 0.50`) untouched; keep `6..41` consistent (`Fix 58-3`). |
| **`PROP-58C (1)`** | Fused `ff.net.2` Residual in `_RowChunkedFFNWrapper` | **`REJECT`** | **Already implemented** in `lifecycle_pipeline.py:1660-1750` (`forward_residual_add`); fusing before LoRA would violate `gate * (base + lora)`. |
| **`PROP-58C (2)`** | Optional `W4P2` on `attn.to_out.0` (`blocks 2..47`) | **`APPROVE WITH FIXES`** | Saves `831.7 MiB` (`16 GB Swap=12→6`); strictly gated on `Gate 58-2` (`AV-Sync <= 266 ms`). |
| **`PROP-59A/B/C`** | Sub-8.5 GiB Host RAM (`LogM-KV`, Audio VAE, `d2h_pin_slots`) | **`APPROVE WITH FIXES`** | `6 GB` GPU `INT8 LogM-KV` safe at `~5.20 GiB`; add `O(1)` persistent pageable CPU `LogMKVCache` for `16 GB` (`Fix 59-1`) + `conds.clear()` & `latents_list[idx]=None` (`Fix 59-2`). |
| **`PROP-60`** | `turbo8_3v4a` Asymmetric `3V-Sparse + 4A` | **`APPROVE WITH FIXES`** | Wire `sparge_step_schedule` into `multi_gpu_runner.py:2058` (`Fix 60-1`) + `6`-prompt final wave (`93` ticks, `Fix 60-2`). |

---

## 1. Detailed Audit of `PROP-57` (`ConvRot-INT8` ViT3D VAE FFN + Stage-3 Cleanup)

### 1.1 `SwiGLU` Order & Exact Triton Kernel Architecture (`Fix 57-1`, `Fix 57-2`, `Fix 57-3`)
- **Verified Live (`diffusers` `SwiGLU.forward`)**: `hidden, gate = self.proj(x).chunk(2, dim=-1); return hidden * silu(gate)` — matches `[0:H] * silu([H:2H])` (`H = 8192`).
- **`Fix 57-1` (CRITICAL — Optimal L2-Resident Chunked 2-Stage Kernel vs `1.65 GiB` OOM & `4.28 ms` 2-Pass Trap!)**:
  - At `B_tile = 14`, `M = 25,158`:
    - Unchunked `acc1 = torch._int_mm(qx1, w1_t)` (`[25158, 16384]` `int32`) allocates **`1.65 GiB` transient VRAM** -> **instant OOM on `6 GB` Laptop (`3.85 + 1.65 = 5.50 GiB > 5.386 GiB`)!**
    - Moreover, a 2-pass Triton kernel reading `acc1` twice (like `_fused_swiglu_b4_quant_int8_kernel`) moves `3.51 GB` (`4.28 ms/blk`), wiping out `~2.0 ms/blk` of the projected gain!
  - **Optimal Architecture (`chunk_m = 2048` + 2-Stage L2-Resident Kernel)**:
    - Loop over `M` in chunks of **`chunk_m = 2048`** (`12–13` chunks, `2048 % 8 == 0`):
      1. `qx1, s1 = triton_fused_b4_quant_int8(x_chunk)` (`4 MiB`).
      2. `acc1 = torch._int_mm(qx1, w1_t)` (`128 MiB` — **saves `-1.52 GiB` peak VRAM!**).
      3. **Stage 1 Kernel** (`_int32_swiglu_b4_fp16_amax_kernel`): Reads `acc1` (`128 MiB`) **ONCE**, computes `h * silu(g)` + `B4_256` in registers, writes `a_rot_fp16` (`[2048, 8192]` `fp16` = **`32 MiB` — 100% resident inside RTX 4090's `72 MiB` L2 cache!**) + `s2` (`row_amax / 127.0`).
      4. **Stage 2 Kernel** (`_quant_fp16_with_scale_kernel`): Reads `32 MiB` `a_rot_fp16` **directly from L2 (0 HBM read!)**, writes `qx2` (`16 MiB` `int8`).
      5. `acc2 = torch._int_mm(qx2, w2_t)` (`16 MiB`) → `triton_int32_rescale_epilogue` → `out[s:e]`.
    - **Realistic Timing**: `(1.65 + 0.21) GB` HBM + L2 hit ≈ **`2.5–2.8 ms/blk`** -> FFN drops `5.56 → ~4.25–4.40 s/vid` (**`-1.15 to -1.30 s/vid`** pure FFN, plus `-0.8 to -1.0 s` from `57B` -> **`~8.6–9.0 s`** total Stage 3, realistic & rock-solid!).
- **`Fix 57-2` (`torch.compile` Zero-Graph-Break Custom Op)**:
  - Register the full chunked FFN as `@torch.library.custom_op("minimax_h3::convrot_int8_vae_ffn", mutates_args=())` with `register_fake` returning `torch.empty_like(x)`. This guarantees **0 Dynamo graph breaks** across all 36 `MiniMaxH3VideoTransformerBlock`s so `torch.compile(mode="default")` continues fusing `norm1/attn/scale1/norm2/scale2` cleanly!
- **`Fix 57-3` (`6 GB` Stage-3 VRAM Budget)**:
  - With `2.81 GiB` INT8-FFN VAE + `chunk_m = 2048` (`128 MiB` `acc1`) + `tile_bsz = 7` (`~1.25 GiB` activations) + GPU FP32 Audio VAE (`0.55 GiB`) = **`~4.61 GiB <= 5.386 GiB`** (`~775 MiB` headroom!). Keep `tile_bsz = 4` (`~4.15 GiB`) as automatic fallback if Inductor compile spikes `> 5.10 GiB`.
- **`Fix 57-4` (`PROP-57B` `s3_mux_pool` Thread Safety)**:
  - RTX 4090 supports `8` concurrent NVENC sessions (`2` active sessions = safe). Bound `s3_mux_pool = ThreadPoolExecutor(max_workers=2)` in `single_gpu_runner.py` with `<= 2` in-flight futures (`if len(futs) >= 2: futs.pop(0).result()`) and drain all futures inside `finally:` before telemetry/metrics run!

---

## 2. Detailed Audit of `PROP-58` (`PP4` Sub-7.0s & Single-GPU Stage 2)

### 2.1 `PROP-58A` — Deadlock & Causality Fixes (`Fix 58-1`, `Fix 58-2`)
- **REJECT "Zero-Stop Overlapped Interleaving"**: Mixing `110 ms` `s_ao` micro-batches and `2,650 ms` `s=0` video ticks in one ring stalls fast ranks behind slow ranks (`24:1` skew) and risks `LogM-KV` slot aliasing.
- **`Fix 58-1` (Deadlock-Free 2-Subwave Pipelined `flush_ao_wave`)**:
  - Inside `flush_ao_wave` (`multi_gpu_runner.py:2199-2326`), split `4`-prompt `ao_batch` into `2` packed `bs=2` sub-waves (`A=[m0,m1]`, `B=[m2,m3]`) with **`step_stride = max(world_size, n_sub) = 4`** (`9` mini-ticks `0..8` for `K_ao=2`, NOT `6`!; `5` mini-ticks `0..4` for `K_ao=1`), using ONE grouped `dist.batch_isend_irecv(ops)` per mini-tick (`Fix 29-1`). Saves **`~0.14–0.18 s/vid`** bit-exact.
- **`Fix 58-2` (Causality-Valid `63`-Tick Video Ring via `6`-Prompt Final Wave!)**:
  - For `N = 30, full_steps = 2, world_size = 4`, a naive sliding window STILL stalls at `u = 58, 59` because `p = 28, 29` cannot start `s = 1` until `4` ticks after `s = 0` (`u = 60, 61`).
  - **Exact Solution**: Whenever `n_jobs > world_size` and `0 < (n_jobs % world_size) < world_size` (e.g., `N = 30 → 6` full waves of `4` + **1 merged final wave of `4 + 2 = 6` prompts `p = 24..29`**!):
    - Final wave runs `s = 0` on `p = 24..29` (`u = 48..53`), then `s = 1` on `p = 24..29` (`u = 54..59`) -> **`gap = 6 >= 4` for every prompt**, **0 empty slots**, exact minimum **`63` ticks** (`-2` full video ticks = **`-5.30 s` = `-0.18 s/vid`**)!
    - `6`-prompt `LogM-KV` peak: `6 × 150 MiB = 900 MiB/GPU` (`~17.3 GiB <= 23.5 GiB` — totally safe!). Flush `ao_batch` as `4 + 2` (or `3 + 3`).

### 2.2 `PROP-58B` & `PROP-58C`
- **`PROP-58B` (`APPROVE`, `Fix 58-3`)**: Verified live in `sparse_cache.py:324` (`if float(eff_keep) <= 0.50:`) — Step 0 (`0.65`) is **already 100% protected**! Keep interior range `6..41` consistent across single-GPU and PP4, strictly gated on `Gate 58-1`.
- **`PROP-58C (1)` (`REJECT` — Already Implemented!)**: Verified `lifecycle_pipeline.py:1660-1750` (`_RowChunkedFFNWrapper.forward_residual_add`) ALREADY updates `residual[:, s:e, :]` in-place per `4096`-row chunk (never allocates full `[37800, 5376]` `ff_out`!). Fusing `triton_int32_rescale_epilogue` directly into `residual` before LoRA `addmm_` would also violate `gate * (base + lora)`. Skip!
- **`PROP-58C (2)` (`APPROVE WITH FIXES`)**: `W4P2` on `attn.to_out.0` (`blocks 2..47`) saves **`831.7 MiB`** (`46 × 18.08 MiB`), enabling `16 GB Swap=6`; strictly gate on `Gate 58-2` (`AV-Sync <= 266 ms`).

---

## 3. Detailed Audit of `PROP-59` (`Sub-8.5 GiB` Host RAM) & `PROP-60` (`turbo8_3v4a`)

- **`PROP-59A/B/C` (`APPROVE WITH FIXES`)**:
  - **`Fix 59-1`**: On `6 GB` (`4.57 GiB` S2), GPU-resident `INT8 LogM-KV` (`590 MiB` + `49 MiB` transient) hits **`~5.20 GiB <= 5.386 GiB`** (`315 MiB` safe margin); on `8 GB`, `6.88 <= 7.29 GiB`. ALSO implement `O(1)` persistent pageable CPU `LogMKVCache` + `25 MiB` pinned bounce slot so `offload_cpu=True` (`16 GB Swap=0`) never grows `cudaHostAlloc` across 30 prompts!
  - **`Fix 59-2`**: In `single_gpu_runner.py`, clear `conds.clear()` after `Phase 2`, set `latents_list[idx] = None` as each prompt finishes `decode_av` (`-378 MiB` extra Host RAM!), and hoist `_foundry_d2h_pin_slots` onto `video_vae` once (`136 MiB` flat).
- **`PROP-60` (`turbo8_3v4a`, `APPROVE WITH FIXES`)**:
  - Verified exact knots (`v_idx=[0,4,7,8,8]`, `a_idx=[0,2,5,7,8]`), `vid_ref_t[3] = 0.3684`, and `4`-element `audio_adaptive_sil_boost` compatibility.
  - **`Fix 60-1`**: Wire `sparge_step_schedule` into `multi_gpu_runner.py:2058` (currently missing on PP4!).
  - **`Fix 60-2`**: Apply `Fix 58-2` (`6`-prompt final wave) with `full_steps = 3` (`97 → 93` ticks = **`-0.35 s/vid`**!) and add unit test to `tests/test_adaln_and_shapes.py`.

---

## 4. Revised Realistic Projections & Ranked Execution Order

| Tier / Profile | `v1.8.0` Baseline | Revised Realistic `v1.9.0` Target | Host RAM (`N=30`) |
|---|---:|---:|---:|
| **`5×4090` `PP4` `2V+4A`** | `7.47 s` (`42.85 MP·s/m`) | **`6.65 – 6.85 s`** (**`46.7 – 48.1 MP·s/m`**, **SUB-7.0s!**) | `<= 7.0 GiB` |
| **`24 GB` Zero-Swap `2V+4A`** | `32.41 s` | **`29.1 – 29.8 s`** (**SUB-30s!**) | `<= 14.5 GiB` |
| **`16 GB` `MixW4-FFN` `2V+4A`** | `34.07 s` (`Swap=12`) | **`30.2 – 31.0 s`** (`Swap=6` if `Gate 58-2` passes) | `<= 14.5 GiB` |
| **`8 GB` / `6 GB` Laptop `2V+4A`** | `35.58 / 36.58 s` | **`32.2 – 33.2 s`** (`6 GB <= 5.20 GiB` VRAM!) | **`<= 8.2 GiB`** |
| **`5×4090` `3V+4A` (`PROP-60`)** | `9.08 s` (`R9 3-Step`) | **`8.05 – 8.35 s`** (`PickScore >= 19.48`, `0/30`!) | `<= 7.0 GiB` |

**Ranked Execution Order (Zero Wasted GPU Minutes)**:
1. **P0 — `PROP-57A/B`** (`Fix 57-1..57-4`: `chunk_m=2048` L2-resident 2-stage kernel + `@torch.library.custom_op` + `s3_mux_pool` + `NVENC p1` + cached RoPE) -> unlocks `-2.0 to -2.3 s` across ALL 6 tiers + `6 GB` GPU Audio VAE!
2. **P1 — `PROP-59A/B/C`** (`Fix 59-1/59-2`: GPU `INT8 LogM-KV` + `O(1)` persistent CPU `LogM-KV` + `conds/latents` release + persistent `d2h_pin_slots`) -> locks `6 GB` & `8 GB` `N=30` Host RAM `<= 8.2 GiB`.
3. **P2 — `PROP-58A/B` + optional `58C-2`** (`Fix 58-1/58-2/58-3`: `6`-prompt final wave `63`-tick ring + `step_stride=4` 2-subwave AO + Step-1 interior `0.21–0.23` gate; **skip `58C-1`**) -> breaks **Sub-7.0s `5×4090`** & **Sub-30s `24 GB`**.
4. **P3 — `PROP-60`** (`Fix 60-1/60-2`: `turbo8_3v4a` + PP4 `sparge_step_schedule` + `93`-tick final wave) -> unifies `#1 PickScore >= 19.48` + `0/30` collapse!
