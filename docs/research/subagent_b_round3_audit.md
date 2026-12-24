# MiniMax-H3 Foundry: Subagent B Round-3 Adversarial Audit (`PROP-20` – `PROP-24`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Document**: `/home/chikaitian/project/minimax-h3-foundry/docs/research/subagent_a_round3_proposals.md`  
> **Verification Ground Truth**: Live source audit (`src/minimax_h3_foundry/**`, `scripts/train_mc_ara.py`, `tests/test_adaln_and_shapes.py`), installed runtime (`diffusers==0.43.0`, `torch==2.9.1+cu130`, `triton==3.5.1`, `bitsandbytes==0.51.0`), live checkpoint key inspection (`models/Qwen3-VL-8B-Instruct`), and live RTX 4090 (SM89) micro-benchmarks (`_scaled_mm`, `allow_fp16_accumulation`, `bitsandbytes` NF4, `B_4^{\otimes 4}` algebra).

---

## Executive Verdict Matrix

| Proposal | Verdict | Critical Traps Caught Before Implementation | Required Fixes |
|---|---|---|---|
| **PROP-20A** (Fused `AdaLN + RMSNorm + Residual-Gate`) | **CONDITIONAL-GO** | Non-contiguous `AdalnTableModulation` `chunk(6)` views (`stride(0)=32256`); non-power-of-2 `5376` register spill; autograd in-place hazard | `Fix 20-1` – `20-2` |
| **PROP-20B** (Fused `SwiGLU + B4-ConvRot + INT8` + Pre-Rotated LoRA) | **CONDITIONAL-GO** | `14,336` row buffer exceeds register file (must be 2-pass); `smooth_scales` / `pre_quant_scale` check on pre-rotated `lora_a_buf`; `fc2` audio BF16 handoff | `Fix 20-3` – `20-5` |
| **PROP-20C** (`SpargeSage-H3 v2` FP8-PV & CDF Ragged Budget) | **CONDITIONAL-GO** | GeForce RTX 4090 FP8 `fp32`-acc is `330 TFLOPS` (no speedup!) while `fp16`-acc with `p*448` overflows FP16 (`200k > 65504`); SM89 transposed `V_fp8`; CDF softmax MUST precede `1e4` pinning | `Fix 20-6` – `20-8` |
| **PROP-20D** (Stage-3 ViT3D VAE: FP8 `_scaled_mm` vs `allow_fp16_accumulation`) | **CONDITIONAL-GO** | **Live SM89 catch**: rowwise `_scaled_mm` crashes on FP16 and slows to `40–150 TFLOPS` on BF16; tensorwise FP16 `_scaled_mm` hits `354.5 TFLOPS` (`2.19×`); `allow_fp16_accumulation=True` hits `252.1 TFLOPS` (`1.56×`); drop VAE `SageAttn` (`7.3%` FLOPs); keep `attn.to_q` dtype anchor | `Fix 20-9` – `20-11` |
| **PROP-21** (`MC-ARA v2` Open-Domain + `MC-ARA-8B-W4`) | **CONDITIONAL-GO** | `MiniMaxH3TokenRefiner` has NO `attention_mask` (padded batches corrupt attention — MUST use `batch_size=1` + grad accum); streaming FP64 Ridge solve; lazy `visual.*` for Ref2VA/FL2VA; `token_refiner` is `1.44 GiB` | `Fix 21-1` – `21-4` |
| **PROP-22** (`< 28 GiB` Host-RAM Streaming + 2-Slot Ring Buffer) | **CONDITIONAL-GO** | Mandatory per-slot `slot_h2d_done_event` wait before overwrite (DMA race!); 1-worker background thread for `copy_`+H2D; `256`-byte alignment in flat pinned buffer; realistic `Swap=50` `VmHWM ~26.5–27.5 GiB` | `Fix 22-1` – `22-3` |
| **PROP-23** (`Turbo-8@5` Exact Knots + RF Audio Anchor + `AS-SVD v2`) | **CONDITIONAL-GO** | `tests/test_adaln_and_shapes.py:387` fails on `steps=5` unless updated; 5-elem `audio_velocity_gain_schedule` skips final step `i=5` on `Turbo-8@6`; keep `damped_ab2_beta=0.0` default | `Fix 23-1` – `23-3` |
| **PROP-24** (`v1.0.0` Publication Verification Suite) | **GO** | Flush each PP4 teacher microbatch to `samples.jsonl`; verify `MC-ARA-8B-W4` lazy `visual.*` on `prompts_ref2va_12.json` | `Fix 24-1` |

---

## 1. Audit of `PROP-20`: Kernel Fusion & Stage-3 ViT3D Acceleration

### 1.1 `PROP-20A`: Fused `AdaLN + RMSNorm + Residual-Gate` (**CONDITIONAL-GO**)
Verified against `diffusers/models/transformers/transformer_minimax_h3.py:338-376` and `src/minimax_h3_foundry/models/checkpoint_io.py:265-284`:
- **Exact Module Types**: `norm1` and `norm2` are `nn.RMSNorm(5376, eps=1e-5, elementwise_affine=True)` in `bfloat16` (not `LayerNorm`, no bias).
- **`AdalnTableModulation` Pre-Hook & Ulysses SP Compatibility (CONFIRMED)**: Because the patched block `forward()` still invokes `self.adaln_proj(temb)` untouched, both `AdalnTableModulation._captured_timestep` pre-hooks and `wrap_transformer_for_ulysses_sp`'s `adaln_indices` sharding remain 100% intact.
- **TRAP 1 — Non-Contiguous `chunk(6)` Strides (`checkpoint_io.py:283`)**: `AdalnTableModulation.forward` returns `rows.view(-1, 6 * 5376).chunk(6, dim=-1)`. Each of the 6 modulation tables `(K, 5376)` (`K = 3 * num_unique_t`, typically `K = 6`) has **`stride(0) = 32,256`**, NOT `5,376`! Assuming contiguous `K * 5376` indexing in Triton silently reads wrong modality rows.
- **TRAP 2 — Non-Power-of-2 `hidden_size = 5376` Register Spill**: `5376 = 21 × 256` (`next_power_of_2 = 8192`). Loading a full `8192`-wide row in FP32 (`32 KB/row`) spills registers on SM89. A **2-pass tiled loop** (`BLOCK_D = 1024` or `2048`) keeps each `10.75 KB` BF16 row 100% L1-resident between Pass 1 (sum-of-squares) and Pass 2 (normalize + modulate).
- **TRAP 3 — In-Place Residual Update**: Updating `residual` in-place inside `triton_residual_gate_rmsnorm_adaln_fwd` is safe under `torch.no_grad()` inference only; guard with `if not torch.is_grad_enabled() and hidden_states.is_cuda:`.

**Required Fixes (`PROP-20A`)**:
- **Fix 20-1**: Pass explicit `stride_scale_k`, `stride_shift_k`, `stride_gate_k` (or `.contiguous()` on the tiny `64 KB` `(K, 5376)` tables) into both Triton kernels, and use a 2-pass `BLOCK_D = 1024` or `2048` tiled loop with FP32 variance accumulation (`rsqrt(mean_sq + eps)`).
- **Fix 20-2**: Guard fused AdaLN dispatch with `not torch.is_grad_enabled() and hidden_states.is_cuda`, and test numerical parity in BF16 (`rel_l2 < 1e-3`, `cos >= 0.99999`) against stock `MiniMaxH3TransformerBlock.forward` on both `K=6` (T2VA) and `K=12` (FL2VA/Ref2VA).

---

### 1.2 `PROP-20B`: Fused `SwiGLU + B4-ConvRot + INT8 Quant` & Pre-Rotated `lora_a_buf` (**CONDITIONAL-GO**)
Verified live against `src/minimax_h3_foundry/quant/convrot.py:98-184`, `checkpoint_io.py:756-766`, and `ptq_engine.py:1249-1276`:
- **`B_4^{\otimes 4}` Exact Algebra (CONFIRMED BIT-FOR-BIT)**:
  - Live verification: `(K - K.T).abs().max() == 0.0` (exact symmetric), `(K @ K.T - I).abs().max() == 0.0` (exact orthogonal involutory).
  - Butterfly `s = 0.5*(a0+a1+a2+a3); y = [s - a3, s - a2, s - a1, s - a0]` (`convrot.py:175-176`) matches `x @ K` to **`1.43e-6`** in FP32. Notice the **reverse index `3 - k`**!
- **`fc1_out` Channel Ordering (CONFIRMED)**: Both `fc1.weight` (`checkpoint_io.py:756-759`) and `fc1` Turbo LoRA `B` (`turbo_lora.py:274-276`) are swapped to Diffusers' `[val | gate]` layout (`val = [:, :14336]`, `gate = [:, 14336:]`).
- **TRAP 1 — Register Capacity Across `K = 14,336`**: Holding all `14,336` rotated FP32 values (`56 KB/row`) in registers across `56` blocks of `256` to compute row `amax` before writing `int8` exceeds SM89's per-thread register limit (`255` regs/thread). The kernel **MUST be 2-pass**: Pass 1 tiles `56` blocks of `256` (each `256`-wide 4-stage butterfly uses only `2` FP32 regs/thread with `4` warps via nested `tl.split`/`tl.join` — zero register spill!) to accumulate `row_amax`; Pass 2 re-reads `fc1_out` (L2-hot at `chunk_m = 2048`), recomputes `SwiGLU + B_4`, and stores `x_int8` (`[M_pad, 14336]`) + `x_scale` + exact BF16 `mid_rot` for audio rows `[a0:a1)`.
- **TRAP 2 — Pre-Rotated `lora_a_buf` Scale Precondition**: `QuantizedLinear.forward` (`ptq_engine.py:1249-1266`) computes `x_rot = apply_convrot((x * pre_quant_scale) / smooth_scales)` whereas `lora_a_buf` operates on raw `x`. Pre-rotating `lora_a_buf` is exact ONLY if `A_rot = apply_convrot((A / pre_quant_scale) * smooth_scales)` (or when `pre_quant_scale.numel() == 0` and `_smooth_is_ones == True`, as in Comfy INT8).
- **TRAP 3 — `fc2` LoRA Dequant Bandwidth**: Materializing `(fc2_x_int8.to(bf16) * x_scale)` over `chunk_m = 4096` allocates `112 MiB` BF16 (> 72 MiB RTX 4090 L2 cache), adding `224 MiB/chunk` HBM traffic. Computing `fc2` LoRA down-projection in `2048`-row sub-chunks (`56 MiB`, L2-resident) or via a fused Triton INT8-to-BF16 dot avoids HBM thrashing.

**Required Fixes (`PROP-20B`)**:
- **Fix 20-3**: Implement `triton_fused_swiglu_b4_quant_int8` and `triton_fused_b4_quant_int8` as **2-pass** kernels with `BLOCK_256 = 256` tiles (`4`-stage radix-4 butterfly preserving exact `y_k = s - a_{3-k}` order), preserving `M_pad >= 24, M_pad % 8 == 0` zero-padding for `torch._int_mm`, and outputting exact BF16 `x_aud_rot` for audio span `[a0:a1)`.
- **Fix 20-4**: In `_prerotate_lora_a_if_convrot()`, fold `smooth_scales` and `pre_quant_scale` into `A_rot` before `apply_convrot` (with `kind=self.cfg.convrot_kind, block_size=self.cfg.rotation_block_size`), and set `self._lora_a_is_rotated = True` only when `self._use_rotation` is active.
- **Fix 20-5**: Add `QuantizedLinear.forward_from_prequant(x_int8, x_scale, x_aud_rot_bf16, audio_span, token_tags)` so `fc2` runs `_int_mm` directly on pre-quantized non-audio rows, `_cuda_split_int8_audio_mm` + `_apply_as_svd_residual` on exact BF16 `x_aud_rot_bf16`, and L2-chunked (`<= 2048` rows) `lora_a_rot` on non-audio rows (exact BF16 `x_aud_rot_bf16` on audio rows!).

---

### 1.3 `PROP-20C`: `SpargeSage-H3 v2` FP8-PV & CDF Ragged Budget (**CONDITIONAL-GO**)
Verified against `src/minimax_h3_foundry/distill/sparge_sage_triton.py`, `triton==3.5.1`, and GeForce RTX 4090 (AD102) Tensor Core architecture:
- **CRITICAL HARDWARE TRAP 1 — GeForce RTX 4090 FP8 `FP32`-Accumulate Is `330 TFLOPS`, NOT `660 TFLOPS`!**:
  - Consumer GeForce RTX 4090 halves FP32-accumulate Tensor Core throughput:
    - `FP16` (`fp16`-acc, current `sparge_sage_triton.py:84`): **`330.3 TFLOPS`**
    - `FP8` (`fp32`-acc, `tl.dot(p_fp8, v_fp8, acc)` with `acc: fp32`): **`330.3 TFLOPS`** (**`1.0×` — ZERO compute speedup over existing FP16 PV!**)
    - `FP8` (`fp16`-acc, `tl.dot(p_fp8, v_fp8, out_dtype=tl.float16)`): **`660.6 TFLOPS`** (**`2.0×`!**)
- **CRITICAL OVERFLOW TRAP 2 — `p * 448.0` Overflows FP16 Accumulator Immediately!**:
  - Using `out_dtype=tl.float16` (`max = 65,504`) with Subagent A's proposed `p_fp8 = (p * 448.0).to(tl.float8e4nv)` and `v_fp8 ∈ [-448, 448]` produces inner products up to `64 × 448 × 448 = 1.28e7 >> 65,504` -> **instant `Inf/NaN`!**
  - **Overflow-Free Scaling**: Scale `p` by `P_SCALE = 16.0` (`p_fp8 ∈ [0, 16]`) and scale `v` per head-channel by `v_scale = v_amax / 32.0` (`v_fp8 ∈ [-32, 32]`). Since $p_{ij} = \exp_2(qk - m_{ij}) \le 1$, each tile dot product is bounded by `64 × 16 × 32 = 32,768 < 65,504` (**mathematically guaranteed zero FP16 overflow!**) while keeping both operands inside normal (non-subnormal) E4M3 range (`[2^-6, 32]`), then rescale `acc * (v_scale / 16.0) + v_mean` in the epilogue!
- **CRITICAL LAYOUT TRAP 3 — SM89 `V_fp8` Transpose & Zone B1 Order**:
  - On SM89, `mma.sync.aligned.m16n8k32.row.col` for FP8 requires `V_fp8` to have `kv_len` contiguous (`(B, H, HEAD_DIM, kv_len)` with `stride_vn = 1`) to avoid shared-memory transpose penalties. Outputting `(B, H, D, S)` directly from the fused NHD `V` FP8 quantizer costs zero extra HBM reads.
  - Zone B1 exact BF16 SDPA (`q[:, :, :ta_len]`) MUST run against raw BF16 `v` (from `qkv`) **before** discarding `qkv`.
- **CRITICAL BUG 4 — CDF Softmax After `1.0e4` Pinning Causes NaN / Trivial Min-K**:
  - `sparge_sage_triton.py:222,230` pins Zone B2 (`[Text|Audio]`) and `local_band` to `1.0e4` in `scores` (`fp16`). Computing `P_pool = softmax(scores)` *after* setting `1.0e4` overflows FP16 `exp(1e4)` to `NaN` or assigns 100% probability mass to pinned blocks, collapsing every head to `min_k`!
  - Note on warp divergence: Each CTA owns one `(head, q_blk)` pair, so all 8 warps in a CTA share the same `kv_count[h, q_blk]` (**zero intra-CTA warp divergence!**).

**Required Fixes (`PROP-20C`)**:
- **Fix 20-6**: Use `acc += tl.dot(p_fp8, v_fp8, out_dtype=tl.float16)` with overflow-proof scaling (`p_fp8 = (p * 16.0).to(tl.float8e4nv)`, `v_scale = v_amax / 32.0`, epilogue `acc = (acc / l_i[:, None]) * (v_scale / 16.0) + v_mean`), and store `V_fp8` directly in `(B, H, D, S)` (`stride_vn = 1`) from the NHD quantizer kernel.
- **Fix 20-7**: Execute Zone B1 exact BF16 SDPA on `[Text|Audio]` queries using raw BF16 `v` BEFORE freeing `qkv`, guaranteeing `0.0` drift on audio queries.
- **Fix 20-8**: Compute `P_pool = torch.softmax(scores_raw.float(), dim=-1)` **BEFORE** pinning Zone B2 + `local_band` to `+inf`. Sort `P_pool`, find per-`(h, q_blk)` `kv_count` where cumulative mass `>= τ`, force-include pinned Zone B2 + `local_band` blocks, and clamp `kv_count` to `[min_keep, max_keep]`.

---

### 1.4 `PROP-20D`: Stage-3 ViT3D Video VAE Acceleration (**CONDITIONAL-GO**)
**Live RTX 4090 (SM89) Micro-Benchmark Results** (`torch==2.9.1+cu130`, ViT3D `B_tile=14`, `M=17,990` / `18,000`):

| Kernel / Mode | `fc1` (`18000×2048×16384`) | `fc2` (`18000×8192×2048`) | Status on SM89 (`float16` VAE) |
|---|---:|---:|---|
| FP16 Baseline (`fp32`-acc) | `7.47 ms` (`161.6 TFLOPS`) | `3.73 ms` (`161.8 TFLOPS`) | Baseline |
| **`allow_fp16_accumulation=True` (Path D2)** | **`4.79 ms` (`252.1 TFLOPS`, `1.56×`)** | **`2.46 ms` (`245.7 TFLOPS`, `1.52×`)** | **PASS** (`rel_l2=0.0027`, zero overflow at `std=4, K=8192`) |
| **`_scaled_mm` Tensorwise FP16 (`fast_accum=True`, Path D1)** | **`3.41 ms` (`354.5 TFLOPS`, `2.19×`)** | **`2.12 ms` (`284.6 TFLOPS`, `1.76×`)** | **PASS** (works for `M=17990, 1285, 7710`; passes `torch.compile`!) |
| `_scaled_mm` Rowwise FP16 (`fast_accum=True/False`) | **CRASH** | **CRASH** | **FAIL**: `Only bf16 high precision output types are supported for row-wise scaling.` |
| `_scaled_mm` Rowwise BF16 (`fast_accum=True` / `False`) | `8.06 ms` (`149.8`) / `30.04 ms` (`40.2`) | N/A | **FAIL (SLOWER than FP16 baseline!)** |

**Key Audit Findings**:
1. **NEVER use rowwise `_scaled_mm` on SM89**: It crashes on FP16 and regresses `1.1×–4.0×` on BF16. Path D1 MUST use **tensorwise `_scaled_mm(..., out_dtype=torch.float16, use_fast_accum=True)`** with column-major `w_fp8.t()` (`K % 16 == 0, N % 16 == 0`, works natively for `M = 17990 / 1285 / 7710`!).
2. **Drop `SageAttention` on ViT3D VAE**: As established in Round-2 Fix 17-2, self-attention is only **`7.3%`** of ViT3D decoder FLOPs (`< 0.4 s` ceiling) and `S = 1,285` (`1285 % 64 = 5`) hits `59` unmasked OOB padding lanes in `sageattention 1.0.6`. Keep exact FP16 SDPA!
3. **Preserve `attn.to_q` Dtype Anchor**: `autoencoder_kl_minimax_h3.py:392` hardcodes `get_parameter_dtype(self.attn.to_q)` and `MiniMaxH3VideoAttention` uses `attn.dim_head` (not `head_dim`). Fusing `to_q/k/v -> to_qkv` MUST preserve `attn.to_q` or patch `MiniMaxH3VideoTransformerBlock.forward`.
4. **PSNR Guard for Tensorwise FP8 on `fc2`**: If dynamic per-tensor FP8 activation scaling clips SwiGLU outliers in `fc2` (`PSNR < 42 dB`), either apply offline channel smoothing or use **hybrid D1+D2** (tensorwise FP8 on `to_qkv`, `to_out`, `fc1` + `allow_fp16_accumulation=True` on `fc2`).

**Required Fixes (`PROP-20D`)**:
- **Fix 20-9**: Implement Path D1 strictly with **tensorwise `torch._scaled_mm(x_fp8, w_fp8_colmajor, scale_a=sa_scalar, scale_b=sb_scalar, out_dtype=torch.float16, use_fast_accum=True)`** + Path D2 with scoped `try/finally` `torch.backends.cuda.matmul.allow_fp16_accumulation = True` (strictly inside `video_vae.decode()`, NEVER leaking into DiT or AudioVAE!).
- **Fix 20-10**: Remove `SageAttention` from `PROP-20D`; if fusing `to_qkv` on `AutoencoderKLMiniMaxH3.decoder`, preserve a `float16` parameter anchor on `attn.to_q` (or patch `MiniMaxH3VideoTransformerBlock.forward`) and reference `attn.dim_head`.
- **Fix 20-11**: Gate both D1 and D2 on `smoke_01` + `smoke_02` (`PSNR >= 42.0 dB`, `SSIM >= 0.985`, `0` NaN/Inf); run async AudioVAE + NVENC overlap strictly after `video_vae` finishes D2H (and after evicting `video_vae` on `8 GB`).

---

## 2. Audit of `PROP-21`: `MC-ARA v2` Open-Domain + `MC-ARA-8B-W4` (**CONDITIONAL-GO**)

Verified live against `scripts/train_mc_ara.py`, `src/minimax_h3_foundry/models/text_encoder_adapter.py`, `models/Qwen3-VL-8B-Instruct/model.safetensors.index.json`, `diffusers/.../transformer_minimax_h3.py:253-320`, and `bitsandbytes==0.51.0`:
- **Root-Cause Diagnosis (CONFIRMED)**: `train_mc_ara.py:72-134` indeed used only `20 EN + 12 ZH` template subjects, and `text_encoder_adapter.py:173,189` indeed applied `self.layer_norms[idx](h)` before `proj_res`, erasing per-token salience norms!
- **`bitsandbytes 0.51.0` NF4 (CONFIRMED LIVE)**: `bnb.nn.Linear4bit(..., quant_type="nf4", compress_statistics=True)` executes `4096->12288 (S=80)` in **`0.300 ms`** (`24.0 MiB` vs `96.0 MiB` BF16), and `quant_state.as_dict(packed=True)` serializes cleanly into `.safetensors` (total `~3.33 GiB` trunk + `0.29 GiB` visual W4 + `1.16 GiB` CPU FP16 `embed_tokens`).
- **Exact `Qwen3-VL-8B-Instruct` Key Names (CONFIRMED)**:
  - `model.language_model.embed_tokens.weight` (CPU-offloaded via `_CPUOffloadedEmbedding`)
  - `lm_head.weight` (safe to strip completely)
  - `model.visual.{blocks,deepstack_merger_list,merger,patch_embed,pos_embed}.*` (skip on T2VA; lazy-load on FL2VA/Ref2VA)
- **CRITICAL TRAP 1 — `MiniMaxH3TokenRefiner` Has NO `attention_mask` (`transformer_minimax_h3.py:278-320`)**:
  - `context_embedder(x)` (`5120 -> 5376`) and `token_refiner(h)` take ONLY `(B, L, 5376)` with **unmasked full self-attention**!
  - If `train_mc_ara.py` pads variable-length prompts into a `batch_size > 1` tensor and feeds it to `token_refiner`, pad tokens attend to real tokens and corrupt `R(\hat{y})`! Training **MUST run `batch_size = 1` per prompt** through `token_refiner` (using gradient accumulation over `8–16` prompts).
  - Also note `token_refiner` (`2` BF16 blocks) is **`1.44 GiB`** (not `680 MiB`), and must be loaded with `keep_fused_qkv=False` (`to_q/k/v` unfused) in `.eval().requires_grad_(False)` mode.
- **TRAP 2 — Ridge Init Memory & Numerical Stability**: Solving `(X^T X + λI)^{-1} X^T Y` by materializing `200k × 4096` + `200k × 5120` in FP32 uses `7.4 GiB` VRAM and risks FP32 cancellation. Accumulate `XtX` (`[4096, 4096]` FP64 = `128 MiB`) and `XtY` (`[4096, 5120]` FP64 = `160 MiB`) in streaming mini-batches, then call `torch.linalg.solve` (`< 0.5 s`, `< 350 MiB` VRAM).
- **TRAP 3 — `Ref2VA`/`FL2VA` Vision Path When Stripping `visual.*`**: `Qwen3VLAdapterLoader` skipping `model.visual.*` on T2VA (`keyframes=None`) must cleanly lazy-load `model.visual.*` from `mc_ara_8b_w4.safetensors` whenever `keyframes` is non-empty!

**Required Fixes (`PROP-21`)**:
- **Fix 21-1 (`scripts/train_mc_ara.py`)**: Run `token_refiner(context_embedder(.))` strictly at **`batch_size = 1`** (zero padding!) with `grad_accum = 8..16`, loading `token_refiner` (`1.44 GiB`, `keep_fused_qkv=False`) frozen in BF16 from `minimax_h3_fl2va_pruned_int8_convrot.safetensors` (where `token_refiner` is BF16) or `pruned_bf16`.
- **Fix 21-2 (`scripts/train_mc_ara.py`)**: Compute Ridge init $W_{\text{res}}^{(0)}$ via streaming **FP64** `XtX += x.T @ x` / `XtY += x.T @ y` + `torch.linalg.solve(XtX + 10.0 * I, XtY)` on `fused_raw` before Epoch 1, initializing `w_down.weight = 0`.
- **Fix 21-3 (`scripts/export_mc_ara_w4.py` & `text_encoder_adapter.py`)**: Use installed `bitsandbytes 0.51.0` NF4 (`compress_statistics=True`) with `quant_state.as_dict(packed=True)` serialized into `outputs/quantized/mc_ara_8b_w4.safetensors`; strip `lm_head.weight`; wrap `model.language_model.embed_tokens.weight` in `_CPUOffloadedEmbedding`; skip loading `model.visual.*` when `keyframes=None` and lazy-load `model.visual.*` when `keyframes` is provided.
- **Fix 21-4 (Corpus Hygiene & Zero-GPU Gate)**: Enforce normalized-text + 3-gram Jaccard `< 0.35` dedup AND strict exclusion against `prompts_smoke`, `prompts_core_30`, `prompts_ref2va_12`, and `prompts_calib_disjoint`; enforce the `prompts_smoke` Zero-GPU Gate (`mean_cos >= 0.93`, `refined_cos >= 0.94`) BEFORE running full DiT benchmarks.

---

## 3. Audit of `PROP-22`: `< 28 GiB` Low-Host-RAM Streaming Engine (**CONDITIONAL-GO**)

Verified against `src/minimax_h3_foundry/models/checkpoint_io.py:756-878` and `lifecycle_pipeline.py:1095-1260`:
- **CRITICAL RACE CONDITION 1 — Overwriting Pinned Ring Slot Before Previous H2D DMA Completes**:
  - With a 2-slot pinned ring buffer (`slot = idx % 2`), block `i+2` reuses `pinned_slot[i % 2]`. If the CPU writes block `i+2` into `pinned_slot[i % 2]` before block `i`'s `cudaMemcpyAsync` on `_copy_stream` has finished reading `pinned_slot[i % 2]`, GPU weights are silently corrupted!
- **CRITICAL STALL 2 — Synchronous `copy_` in `_pre_hook` Adds `+0.55 s/NFE`**:
  - Executing `440 MiB` CPU `memcpy` (`~11 ms`) synchronously inside `block[i]`'s `_pre_hook` delays CPU kernel submission of `block[i]` (`11 ms × 50 = 0.55 s/NFE = +2.2 s` on T4 / `+3.3 s` on T8@6).
- **ALIGNMENT & STREAMING METADATA**:
  - Flat `uint8` pinned staging buffers MUST align every sliced tensor offset to **`256` bytes** (`off = (off + 255) & ~255`) for safe typed `.view(dtype)` and coalesced PCIe DMA.
  - `load_comfy_transformer_streaming` must load only tiny metadata tensors (`*.comfy_quant`, `*.weight_scale*`, `adaln_t_table`, `t_grid`, `< 50 MiB`) before the `idx = 0..49` loop so `raw_sd` is never materialized.
- **EXACT `VmHWM` AUDIT (`Swap=50`)**:
  - Pageable INT8 DiT (`19.53 GiB`) + unpacked block-diag LoRA (`1.24 GiB`) + `AS-SVD` (`0.18 GiB`) + `token_refiner` (`1.44 GiB`) = `22.39 GiB` + 2-slot pinned ring (`0.78 GiB`) + per-block load scratch (`0.55 GiB`) + Python/PyTorch/CUDA host runtime (`~2.8–3.2 GiB`) = **`~26.5–27.0 GiB`** (safely **`<= 27.5–28.0 GiB`**, comfortably inside 32 GB consumer PCs!).

**Required Fixes (`PROP-22`)**:
- **Fix 22-1 (`BlockSwapManager` `ring_buffer`)**: Maintain two `torch.cuda.Event`s (`_slot_h2d_done[0..1]`). Run prefetch on a persistent `ThreadPoolExecutor(max_workers=1)`: `(1) _slot_h2d_done[slot].synchronize()` -> `(2) copy_` pageable block `nxt` into `256`-byte-aligned views of `pinned_slot[slot]` -> `(3) on _copy_stream: stage pinned_slot[slot] -> GPU non_blocking=True` -> `(4) _slot_h2d_done[slot].record(_copy_stream)`. In `block[nxt]` `_pre_hook`, wait on the prefetch `Future`, then `cur_stream.wait_stream(_copy_stream)` and `record_stream(cur_stream)`. Cleanly join/shutdown executor in `reset_state()` / `detach()`.
- **Fix 22-2 (`checkpoint_io.py`)**: In `load_comfy_transformer_streaming()`, read header + tiny metadata keys (`< 50 MiB`) first, stream `idx = 0..49` one block at a time (immediately swapping `fc1` halves, attaching per-block LoRA from `safe_open(lora_path)`, pre-rotating `lora_a_buf`, attaching `AS-SVD`, moving resident blocks `0..resident-1` directly to GPU), and call `_trim_host_heap()` (`libc.malloc_trim(0)`) after load and inside `release_stage_memory()`.
- **Fix 22-3 (Bit-Exact Gate)**: Assert `max_abs_diff == 0.0` vs legacy `BlockSwapManager` on identical seed (`smoke_01`, `Swap=50`) and verify `/proc/self/status` `VmHWM <= 27.5 GiB` + latency delta `<= +1.0 s`.

---

## 4. Audit of `PROP-23`: `Turbo-8@5` + RF Audio Anchor + `AS-SVD v2` (**CONDITIONAL-GO**)

Verified against `src/minimax_h3_foundry/models/lifecycle_pipeline.py:2379-2390` and `tests/test_adaln_and_shapes.py:381-393`:
- **`compute_turbo8_5step_tail_sigmas` Exact Knots (CONFIRMED)**:
  - Slicing `compute_shifted_sigmas(8, 12.0/3.0)` at `[0, 2, 4, 6, 7, 8]` yields:
    - `σ_v = [1.000000, 0.972973, 0.923077, 0.800000, 0.631579, 0.000000]`
    - `σ_a = [1.000000, 0.900000, 0.750000, 0.500000, 0.300000, 0.000000]`
  - 100% exact `Turbo-8` LoRA training knots! Must strictly require `8step` LoRA (never `4step` LoRA).
- **Signal-Only RF Audio Anchor Algebra (CONFIRMED EXACT)**:
  - With $x_\sigma = (1-\sigma)x_0 + \sigma\epsilon$ and $v = x_0 - \epsilon$ ($\Delta\sigma = \sigma_i - \sigma_{i+1} > 0$), scaling $\hat{x}_0 \mapsto \gamma\hat{x}_0$ while holding $\hat{\epsilon}$ invariant yields $v' = (\gamma - 1)x_\sigma + (1 + (\gamma - 1)\sigma)v$, matching `lifecycle_pipeline.py:2389` identically!
- **BUG 1 — `tests/test_adaln_and_shapes.py:381-393` Will Fail on Any `steps=5` YAML**:
  - Line 387 checks `if preset == "turbo8_6step_tail": assert steps == 6 ... else: assert steps in (4, 8)`. Adding a `turbo8_5step_tail` YAML breaks the unit test suite unless updated!
- **BUG 2 — 5-Element `audio_velocity_gain_schedule` Skips Final Step on `Turbo-8@6`**:
  - Subagent A wrote `Turbo-8@5/6: [1.0, 1.0, 1.0, 1.02, 1.05]` (5 elements). On 6-step `Turbo-8@6`, `i = 5` fails `i < len(...)` (`lifecycle_pipeline.py:2384`), silently skipping the final `0.30 -> 0.0` refinement step!

**Required Fixes (`PROP-23`)**:
- **Fix 23-1 (`tests/test_adaln_and_shapes.py` & `lifecycle_pipeline.py`)**: Add `elif preset == "turbo8_5step_tail": assert steps == 5 and "8step" in str(lora).lower()` in `test_adaln_and_shapes.py`, and enforce the same `8step` LoRA guard in `LifecyclePipeline`.
- **Fix 23-2 (`configs/deploy/*.yaml`)**: Use exact step-length schedules: `Turbo-4` = `[1.0, 1.0, 1.04, 1.08]` (4 elems), `Turbo-8@5` = `[1.0, 1.0, 1.0, 1.02, 1.05]` (5 elems), `Turbo-8@6` = `[1.0, 1.0, 1.0, 1.0, 1.02, 1.05]` (6 elems).
- **Fix 23-3 (`damped_ab2_beta`)**: Keep `damped_ab2_beta = 0.0` default (`Fix 16-2`), gating ablation strictly on `E_warp` drop `>= 10%` with zero ringing / `audio_clip_ratio` regression.

---

## 5. Audit of `PROP-24`: `v1.0.0` Publication Verification Suite (**GO**)

- Verified `configs/eval/prompts_core_30.json`, `configs/eval/prompts_ref2va_12.json`, `UnifiedCheckpointLoader.extract_fl2va_ref2va_delta` (`checkpoint_io.py:1363`), and `apply_adaln_hotswap` (`checkpoint_io.py:1404`) are all present and ready.
- **Fix 24-1**: Ensure `BenchmarkSuite` persists each `PP4` teacher microbatch (`m_batch=4`) immediately to `samples.jsonl` (`resume=True`) during the `~1.8 hr` 30-prompt teacher run, and verify `MC-ARA-8B-W4` lazy `model.visual.*` loading on `prompts_ref2va_12.json`.
