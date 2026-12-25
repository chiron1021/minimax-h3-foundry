# Subagent B — Round-10 (`v1.7.0`) Adversarial Feasibility, RoPE Math & Codebase Audit (`PROP-49` – `PROP-52`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round10_proposals.md` (`PROP-49` – `PROP-52`)  
> **Audited Codebase**: `v1.6.0` (`src/minimax_h3_foundry/`, `diffusers==0.43.0` `MiniMaxH3RotaryPosEmbed`, `r9` benchmark telemetry)

---

## Executive Verdict Table

| Proposal | Component | Verdict | Key Finding / Mandatory Fix |
|---|---|---|---|
| **`PROP-49`** | `Asymmetric-NFE 2V+4A` (`LogM-KV` Spatially-Pooled Video Context) | **`CONDITIONAL GO`** | Live RoPE probe confirms Post-RoPE avg + `+ln(42)` (`cos=1.0000`, `13.5×` better than Pre-RoPE!). Use `adaptive_avg_pool2d` + per-cell `ln(M_j)` (`Fix 49-1`), in-distribution `Text` timestep (`Fix 49-2`), `Swap=0/18` scoping (`2V+3A` on `6/8 GB` `Swap=46–50`, `Fix 49-3`), and wave-batched PP4 micro-steps (`Fix 49-4`). |
| **`PROP-50`** | `CL-mu_sil` Closed-Loop Post-Euler Latent Energy Floor | **`GO`** | Exact pre-unnormalization space verified; add `e_p98 < p98_cap` transient-clipping guard (`Fix 50-1`) & share across all 3 Euler sites (`Fix 50-2`). |
| **`PROP-51A`** | `tile_bsz=14` DP Tail-Drain V2 + Async `nv_writer.close()` + Wave-0 S1→S3 | **`CONDITIONAL GO`** | VRAM safe (`~11.7 GiB <= 23.5 GiB`); avoid `+18 s` `bsz=7` TP recompile stall (`Fix 51-1`); move `nv_writer.close()` into `dp_mux_pool`; ship Wave-0 S1→S3 via unified spawned `GPU 0` worker (`Fix 51-2`). |
| **`PROP-51B`** | Universal Direct-INT8 `fc1 / to_qkv / to_out` LoRA | **`CONDITIONAL GO`** | Exact `to_qkv` `block_diag_3` math verified; apply LoRA inside `_aud_mm()`, suppress outer `_apply_lora_residuals_inplace()`, and drop GPU BF16 `lora_a_buf` on resident blocks (`Fix 51-3`). |
| **`PROP-51C`** | `16 GB` TRUE Zero-Swap `AudioGuard 3-Step` | **`GO`** | Clean `~14.48 GiB <= 14.98 GiB`, `~37.6 s`, `SNR >= 20.5 dB`, `0/30` collapse. |
| **`PROP-52`** | Native `768p` `2×PP2` `AS-QAT` | **`DEFER`** | Strictly deferred unless `PROP-49/50/51` complete with spare budget. |

---

## 1. Detailed Audit of `PROP-49` (`Asymmetric-NFE 2V+4A` via `LogM-KV`)

### 1.1 Live RoPE Phase-Cancellation Proof (Counter-Intuitive Validation!)
Probed MiniMax-H3's actual `MiniMaxH3RotaryPosEmbed(rope_freq_dim=16, rope_theta=10000.0)` over `_frame_position_grid(48, 84, 2, 2)` (`H_p=24, W_p=42`, `h_step = w_step = 1.0079`, `6×7 = 42` patch):

| Channel Group / Method | Norm Retention / Attention Accuracy vs Exact Unpooled SDPA |
|---|---|
| `t-RoPE [0:16, 48:64]` & `pass [96:128]` | **`1.0000`** (`100%` exact temporal & non-rotary preservation!) |
| `h-RoPE [16:32, 64:80]` / `w-RoPE [32:48, 80:96]` | **`0.9282`** / **`0.9790`** (high-freq `h`: `0.6899`, `w`: `0.7467`) |
| **Total 128-dim Norm Retention** | **`0.9763`** |
| **Method A: Post-RoPE `6×7` avg + `+ln(42)`** | **`cos = 1.000000`, `L1 = 0.00092`** (**`13.5×` MORE ACCURATE!**) |
| Method B: Pre-RoPE `6×7` avg + center RoPE + `+ln(42)` | `cos = 0.995168`, `L1 = 0.01242` |
| Method C: Strided center sample + `+ln(42)` | `cos = 0.989140`, `L1 = 0.01949` |

### 1.2 Four Mandatory Engineering Fixes (`Fix 49-1` – `Fix 49-4`)
- **`Fix 49-1` (Arbitrary Canvas Divisibility & `Ref2VA` Keyframes)**: Dynamically choose `(g_h, g_w) = (min(H_p, max(1, round(H_p / 6))), min(W_p, max(1, round(W_p / 7))))`, pool via `F.adaptive_avg_pool2d`, and compute exact per-cell multiplicity bias `log_M = torch.log(cell_counts)` (`[1, 1, 1, n_vid_pool]`).
- **`Fix 49-2` (In-Distribution `Text` Timestep During Audio-Only Steps 2 & 3)**: Explicitly A/B `text_t = t_a` vs `text_t = sigma_v_ref(sigma_a)` in `Gate 49-1` so `Text` AdaLN stays strictly in-distribution.
- **`Fix 49-3` (`6 GB / 8 GB` Disk-Ring NVMe I/O Trap)**: Deploy `2V + 4A` on `Swap = 0` (`5×4090`, `24 GB`, `16 GB AG`) and `12 GB` (`Swap = 18`); on `6 GB / 8 GB` (`Swap >= 40`), use **`2V + 3A` (3 total passes)** or `3-Step`!
- **`Fix 49-4` (Zero-Bubble `5×4090 PP4` Wave-Batched Micro-Steps)**: Run Steps 0–1 (`2V`) through the Continuous Wave-4 ring, then run Steps 2–3 (`Audio-Only LogM-KV`, `bs = 4` wave-batched) before starting Wave `w+1`. Gate `PROP-49` on `Gate 49-1` (single-GPU `Smoke-8`) FIRST before PP4 wiring!

---

## 2. Detailed Audit of `PROP-50` (`CL-mu_sil`) — **`GO`**
- **`Fix 50-1`**: Guard on BOTH global RMS (`1e-3 < e_final < e_min_healthy`) AND `98th-pct` per-frame RMS (`e_p98 < p98_cap`) so sparse loud transients never clip.
- **`Fix 50-2`**: Share `apply_post_euler_silence_floor()` across all 3 Euler loops, strictly OFF on `Ref2VA`.

---

## 3. Detailed Audit of `PROP-51` (`51A`, `51B`, `51C`) & `PROP-52`
- **`PROP-51A` (`CONDITIONAL GO`)**: VRAM verified safe (`~11.7 GiB <= 23.5 GiB` during DP tail-drain with `tile_bsz=14`). **`Fix 51-1`**: round `k_keep_g0` so `k_4g % 4 == 0` (`tp_items == []`, avoiding `+18 s` `bsz=7` TP recompile stall!) AND move `nv_writer.close()` into `dp_mux_pool`. **`Fix 51-2`**: unified spawned `GPU 0` worker for Wave-0 S1→S3.
- **`PROP-51B` (`CONDITIONAL GO`, `Fix 51-3`)**: Apply LoRA inside `_aud_mm()`, suppress outer `_apply_lora_residuals_inplace()`, and drop GPU BF16 `lora_a_buf` on resident blocks ONLY (clearing `_lora_a_rot_i8_cache` on `BlockSwapManager._restore_cpu_shadow()`).
- **`PROP-51C` (`GO`)**: `16 GB` TRUE Zero-Swap `AudioGuard 3-Step` (`~14.48 GiB <= 14.98 GiB`, `~37.6 s`, `0/30` collapse).
- **`PROP-52` (`DEFER`)**: Deferred unless `PROP-49/50/51` complete with spare budget.
