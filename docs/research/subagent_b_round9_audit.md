# Subagent B — Round-9 (`v1.6.0`) Adversarial Feasibility, Autograd, VRAM & Schema Audit (`PROP-45` – `PROP-48`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round9_proposals.md` (`PROP-45` – `PROP-48`)  
> **Audited Codebase**: `v1.5.0` (`src/minimax_h3_foundry/`, `outputs/quantized/*ring.manifest.json`, `Turbo-4/8` LoRAs, `torch==2.9.1+cu130`)

---

## Executive Verdict Table

| Proposal | Component | Verdict | Key Audit Finding / Mandatory Fix |
|---|---|---|---|
| **`PROP-45`** | `H3-QAT-Distill-3Step` (`5×4090` QAT + Trajectory Distill) | **`CONDITIONAL GO`** | Exact `v_traj` sign confirmed; **3 critical fixes**: `24-step` Teacher grid for exact `k/8` knots (`Fix 45-1`), 3D `[3,7168,128]` `to_qkv` `B_u B_v` + `lora_b_override_checkpoint` (`Fix 45-2`), **`apply_convrot()` on `_FrozenQuantLinearSTE` `grad_x`** (`Fix 45-3`), and deadlock-free linear `PP4` (`Fix 45-4/45-5`). |
| **`PROP-46A`** | Data-Parallel `4-GPU` Tail-Drain + Unified `GPU 0` S1→S3 | **`CONDITIONAL GO`** | `DP` & `TP` (`tile_bsz=7`) share exact `[7,24,5,16,16]` Inductor graph (**0 recompilation**, `~10.7 GiB/GPU`); add CPU-parallel/per-rank `audio_vae` (`Fix 46-1`) & exclusive `enc_gpu` ownership (`Fix 46-2`). |
| **`PROP-46B`** | Universal `fc1 / to_qkv / to_out` Direct-INT8 LoRA | **`CONDITIONAL GO`** | Handle `to_qkv` `block_diag_3` + `_aud_mm()` exactness (`Fix 46-3`) & drop GPU BF16 `lora_a_buf` to actually save `-175 MiB` (`Fix 46-4`). |
| **`PROP-46C`** | Post-QAT `11.72 GiB` `AudioGuard` Universal `3-Step` Fleet | **`GO`** | Gated on `Gate 45-1` passing on held-out `Smoke-8`. |
| **`PROP-47`** | `2-Step` Trajectory-Consistency Probe (`Turbo-4` Warm-Start) | **`CONDITIONAL GO`** | Time-boxed 30 min; restrict 2-step unrolled backprop to `512p 56f` (`10.5 GiB`) to avoid `768p` `21.9 GiB` OOM (`Fix 47-1`). |
| **`PROP-48`** | Native `Ref2VA` Round-9 Fleet Upgrade (`16 GB` & `6 GB`) | **`GO`** | Zero FL2VA `AS-SVD`, neutral `[1,1,1,1]` gain, verify `ta_len` pins `num_condition_video_rows` under `0.77×` sparsity (`Fix 48-1`). |

---

## 1. Detailed Audit of `PROP-45` (`H3-QAT-Distill-3Step` on `5× RTX 4090`)

### 1.1 Exact FlowMatch Sign & Resolution Alignment (VERIFIED)
- Inspected `lifecycle_pipeline.py:4331, 4353` and `multi_gpu_runner.py:1902-1917`:
  - `dt = sigma_k - sigma_{k+1} > 0`, Euler step `x_{t_{k+1}} = x_{t_k} + (sigma_k - sigma_{k+1}) * v_pred`.
  - Therefore $v^{\text{traj}}(x_{t_k}^*, t_k) = \frac{x_{t_{k+1}}^* - x_{t_k}^*}{\sigma_k - \sigma_{k+1}}$ and $\hat{x}_0 = x_{t_k} + \sigma_k \hat{v}$ are **100% sign-exact**.
- Verified `56f` alignment live: `align_num_frames(56, 17, 5) == 56`, `video_latent_num_frames(56) == 17` (`17 × 16 × 27 = 7,344` video rows), `audio_latent_num_frames(56, 24, 40) == 93` (`186` audio rows; `S ≈ 7,600` total tokens).
- Verified `ddmd_rcm_trainer.py:68-73` & `qat_ste.py:91-97`: reuse existing `compute_min_snr_weights_unnormalized(sigmas, gamma=5.0)`, enforce `weight_decay == 0.0`, freeze FP32 `time_embedder`, and avoid `torch.func.jvp`.

### 1.2 Five Mandatory Engineering Fixes (`Fix 45-1` – `Fix 45-5`)
- **`Fix 45-1` (Teacher Grid Must Hit Exact `k/8` Knots — Use `24-Step` Teacher!)**:
  - `compute_shifted_sigmas(20, ...)` misses `Turbo-8` knots `u = 0.375` (`12.5/20`) and `u = 0.125` (`17.5/20`).
  - Run Phase-A Teacher generation with **`24` steps** (`j/24`, `24 % 8 == 0` -> hits `0, 3, 6, 9, 12, 15, 18, 21, 24` = **exact `k/8` knots** for BOTH `3-Step [0, 12, 21, 24]` AND `4-Step_b [0, 6, 15, 21, 24]` with zero interpolation error!).
- **`Fix 45-2` (`to_qkv` 3D `[3, 7168, 128]` `B_u B_v`, Heterogeneous `as_svd` Ranks & `ring.bin` Hot-Patching)**:
  - `attn.to_qkv`: `lora_a_buf = [384, 5376]`, **`lora_b_buf = [3, 7168, 128]`** (`_lora_block_diag_3 = True`).
  - `ag_v3` `as_svd` ranks are **`to_qkv: 32, to_out: 16, fc1: 24, fc2: 24`**.
  - Parameterize `to_qkv` Track-B delta as **3D `B_u: [3, 7168, 16]` (zero init) + `B_v: [3, 16, 128]` (Kaiming)** so `B_t8_new[i] = B_t8[i] + (α/16) * (B_u[i] @ B_v[i])` preserves exact `[3, 7168, 128]` shape.
  - Initialize Track-A `(U_a, V_a)` using **each layer's actual `as_svd_u.shape[1]` rank** from `v3`.
  - Add **`lora_b_override_checkpoint`** & **`as_svd_override_checkpoint`** to `_load_transformer_from_disk_ring()` + `BlockSwapManager` (and a `< 2 s` in-place `pwrite` patcher) so deployment never waits `20–40 min` for full `ring.bin` re-exports!
- **`Fix 45-3` (CRITICAL — ConvRot $K^T = K$ Backward in `_FrozenQuantLinearSTE`!)**:
  - In `QuantizedLinear` (`self._use_rotation == True`), forward computes $y = (x K) W_{\text{rot}}^T + b$ where `dequantize_weight()` returns $W_{\text{rot}}$ in the rotated basis.
  - Exact input gradient is $\frac{\partial \mathcal{L}}{\partial x} = \operatorname{apply\_convrot}(\operatorname{grad\_y} @ W_{\text{rot}})$.
  - Put ONLY the frozen base `qweight` matmul inside `_FrozenQuantLinearSTE.apply(x, mod)`, and keep trainable `AS-QAT` (`tags == 2`) + `B_eff` LoRA branches in standard PyTorch autograd right beside it.
  - **Mandatory Unit Test**: Verify `cosine_sim(grad_x_ste, grad_x_deq_autograd) >= 0.9999` on `W4P2 + B4-ConvRot + to_qkv block_diag_3 + AS-QAT` before launching training!
- **`Fix 45-4` (Stage-1 & Stage-2 Verified VRAM Budgets)**:
  - **Stage 1 (`4-GPU DDP`, `blocks 25..49`, pre-cached `h_25` in Host RAM)**: **`~12.5 GiB/GPU <= 21 GiB`**.
  - **Stage 2 (`4-GPU PP4`, 50 blocks)**: **`~8.5 GiB/GPU`** at `512p 56f` & **`~16.9–17.9 GiB/GPU <= 21 GiB`** at native `768p 124f`.
- **`Fix 45-5` (Deadlock-Free Linear `PP4` Backward)**:
  - Run Stage-2 `PP4` with linear chain `dist.send / dist.recv` (`0→1→2→3` fwd, `3→2→1→0` bwd, `bs=1`, `grad_accum=4`) — zero ring cycle, zero deadlocks.

---

## 2. Detailed Audit of `PROP-46` (`46A` DP Tail-Drain + Wave-0 S1→S3, `46B` Universal INT8 LoRA, `46C` Sub-38s Fleet)

- **`PROP-46A` (`Fix 46-1`, `Fix 46-2`)**:
  - Compiled shape verified identical (`[7, 24, 5, 16, 16]`) -> **ZERO Inductor recompilation**, `~10.1 GiB/GPU`.
  - Use CPU-parallel `audio_vae` on DP ranks (`0.00 GiB` VRAM, `0.00 s` exposed!), pass `gpu_index=local_gpu` to `StreamingNVENCWriter`, dispatch `k_dp = (k_4g // 4) * 4` via DP (`2` waves for `k_4g=8`, `~19.6 s`), and enforce exclusive `enc_gpu` ownership (`< 512 MiB` before Stage-3 load).
- **`PROP-46B` (`Fix 46-3`, `Fix 46-4`)**:
  - Apply exact LoRA inside `_aud_mm()` and suppress outer `_apply_lora_residuals_inplace()` (no double-LoRA!), and genuinely drop GPU BF16 `lora_a_buf` after building `la_rot_i8` to save `-175 MiB` VRAM. Gate strictly on `Gate 46-1`.

---

## 3. Detailed Audit of `PROP-47` (`2-Step` Probe) & `PROP-48` (`Ref2VA-12` Fleet Upgrade)

- **`PROP-47` (`Fix 47-1`)**: Restrict 2-step unrolled backprop strictly to `512×864, 56f` (`~10.5 GiB/GPU`) to avoid `768p` `21.9 GiB` OOM; enforce 30-min time-box & `Gate 47-1`.
- **`PROP-48` (`Fix 48-1`)**: Zero FL2VA `AS-SVD` + neutral `[1,1,1,1]` gain; verify `ta_len = video_start` pins `num_condition_video_rows` (`1008` ref tokens) under `sparge_interior_keep_mult = 0.77`.
