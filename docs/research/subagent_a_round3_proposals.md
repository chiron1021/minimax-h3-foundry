# Round-3 Innovation Proposals (`PROP-20` – `PROP-24`): Sub-50s Full-768p HD, Open-Domain `MC-ARA-8B-W4` on 8 GB PCs, `< 28 GiB` Host-RAM Streaming, and `v1.0.0` Quality Frontier

**Author**: Subagent A (Lead Innovation Architect)  
**Target Version**: `v0.6.0` → `v1.0.0` (`minimax-h3-foundry`)  
**Audit Target**: Subagent B (Falsification & Systems Audit)  
**Baseline Anchor**: Round-2 (`v0.5.0`) real-silicon 8-prompt paired benchmarks (`prompts_smoke.json`, `768×1344`, `124f @ 24fps`, `N = 37,800` tokens, `11/11` Tier-1 visual & AV backbones online, `113/113` unit tests passing).

---

## 0. Code-Level Forensic Diagnosis of Remaining Round-2 Bottlenecks

Before proposing any optimization, we audited the exact Round-2 (`v0.5.0`) execution paths in `src/minimax_h3_foundry/`, `scripts/train_mc_ara.py`, and `diffusers 0.43.0` (`transformer_minimax_h3.py`, `autoencoder_kl_minimax_h3.py`). Four verified root causes explain every remaining millisecond, Host-RAM gigabyte, and semantic quality gap:

| # | Round-2 Observed Deficit | Verified Code-Level Root Cause | Quantitative Impact |
|---|---|---|---|
| **F1** | **Stage-2 `44.9 s` (`11.2 s/NFE`)** on 24 GB Turbo-4 (`63.9 s` warm) | (a) `MiniMaxH3TransformerBlock.forward` runs **6× `index_select(0, adaln_indices)`** materializing `6 × 387.5 MiB` BF16 tensors/block (`232.5 GB/NFE` HBM waste + `775 MiB` VRAM). (b) FFN `fc1 → LoRA → SwiGLU → B4-ConvRot → 2-pass INT8 quant` moves **`860 GB/NFE`** across HBM (`ptq_engine.py:785-800`, `SwiGLU.forward`). (c) `sparge_sage_triton.py:296` copies `516 MiB/blk` BF16→FP16 `V` (`51.6 GB/NFE`), runs `FP16` PV (`330 TFLOPS` vs `660 TFLOPS` FP8), and uses uniform `keep=0.35` across local & global heads. | **`~3.05 s/NFE`** reclaimable (**`-12.2 s`** on Turbo-4, **`-18.3 s`** on Turbo-8@6) |
| **F2** | **Stage-3 `15.2 s` (`13.57 s` compiled FP16 Video VAE)**; `8 GB` forced to `B_tile=1` | `AutoencoderKLMiniMaxH3.decoder` is a 36-layer ViT3D (`dim=2048, heads=32, head_dim=64, ffn=8192`) running `196` tiles (`S=1285`, total `1,312 TFLOPs`) at `96.7 TFLOPs` FP16-FP32accum (`165 TFLOPs` peak), with 3 unfused `to_q/k/v` linears + FP16 SDPA. Round-1 `_Int8VAELinear` failed (`2.26×` slower, `35.75 dB`) due to eager FP32 quant at `B_tile=1` without rotation; Round-2 tested `allow_fp16_reduced_precision_reduction` (no-op), NOT `torch._scaled_mm` FP8 (`330–660 TFLOPs`) or `allow_fp16_accumulation=True` (`330 TFLOPs`, verified available in PyTorch `2.9.1+cu130`). | **`-6.0 to -7.0 s`** on Stage 3 (`15.2 s → ~8.5 s`); **`-2.25 GiB`** VAE VRAM unlocking `B_tile=6` on `8 GB` PCs |
| **F3** | **`MC-ARA-4B / 8B` VBench-Sem `-7 to -8 pts` (`65.87 → 57.56–58.76`), SigLIP `0.456 → 0.175`, `1/8` quiet foley on `4B`, `~18 s` cold quant, `16.9 GiB` `8B` VRAM** | (a) `train_mc_ara.py:62-179, 396`: all `1,100` prompts came from Cartesian products of **only 20 EN + 12 ZH subjects**, with `val_records` sliced from the **exact same 32-concept template pool** — proving why `2×`-wider `8B` adapter (`142M` params) overfit *more* and scored *lower* on `VBench-Sem` (`57.56`) than `4B` (`58.76`)! (b) `MultiLayerGatedAdapter` (`text_encoder_adapter.py:143, 189`) applies **double RMSNorm**, erasing per-token salience norms before `proj_res`. (c) Missing downstream `token_refiner(context_embedder(.))` + CKA supervision. (d) `text_encoder_adapter.py:675` loads unused `lm_head` (`1.16 GiB`), GPU `embed_tokens` (`1.16 GiB`), and T2VA-unused `visual` (`1.07 GiB`). | Recovers **`VBench-Sem >= 64.5`**, **`SigLIP >= 0.43`**, **`0/8` collapse**; shrinks **`MC-ARA-8B-W4`** to **`~4.1 GiB` VRAM** & **`~1.8 s` cold** |
| **F4** | **Host RAM `54.9–57.3 GiB` (`VmHWM`)** for a `19.53 GiB` INT8 DiT (`12 GB / 8 GB`) | Exact additive accounting: `raw_sd` (`19.53 GiB`, `checkpoint_io.py:864`) + `fc1` swap copies while `raw_sd` is live (`+7.76 GiB`, `checkpoint_io.py:758`) + `lora_sd` & buffer copies (`+4.0 GiB`) + `BlockSwapManager.attach()` pinning **all 50 offloaded blocks** (`+21.7 GiB` `cudaHostAlloc` separate from unreturned glibc heap arenas, `lifecycle_pipeline.py:1140-1180`) + runtime (`~4.3 GiB`) = **`57.3 GiB`** (`24 GB Swap9` pins only `3.9 GiB` → `44.5 GiB` measured!). | Cuts Host RAM **`57.3 → ~25.1 GiB`** (`<= 32 GB` consumer PCs, **0 ms** penalty) + optional `< 10 GiB` `mmap_stream` |

### Active Falsifications Guardrail (Strictly NOT Re-Proposed)
- Round-1 falsified: unrotated eager `_Int8VAELinear` on ViT3D VAE (`35.75 dB`), naive `triton_w6a8 v1`, Turbo LoRA `r=128→64` truncation, unguarded `H3-Context-IR` on ambient foley, `FlexAttention VEDA`, `Dual-Spectrum` 50-layer CPU↔GPU activation swap, naive ConvRot-basis LoRA fusion into INT8 (`0.5 LSB` floor).
- Round-2 falsified: Video VAE `tile_overlap=32` (`35.94 dB` seams), `allow_fp16_reduced_precision_reduction=True` (`1.00×` no-op), `imageio_ffmpeg` bundled `h264_nvenc` (`rc=218`).

---

## PROP-20: Sub-50s Warm Full-768p HD Kernel Fusion & Stage-3 ViT3D Acceleration

- **Target Tiers**: `24 GB` (RTX 4090), `16 GB` PC, `12 GB` PC, `8 GB` PC, plus `H100` (Plan 2).
- **Goal**: Slash warm E2E from **`63.9 s → ~45.0 s`** (`Turbo-4`, Native 32B amort; **`~41.7 s`** warm / **`~55.8 s`** cold with `PROP-21` `MC-ARA-8B-W4`) and **`89.4 s → ~61.4 s`** (`Turbo-8@6` Balanced-Gold) at full `768×1344 124f` HD with **zero quality loss**.

### Exact Mathematical & Systems Mechanism

#### Part 20-A: Zero-Materialization Fused `AdaLN + RMSNorm + Residual-Gate` Triton Kernels (Stage 2)
In `diffusers/models/transformers/transformer_minimax_h3.py`, `MiniMaxH3TransformerBlock.forward` computes:
```python
norm_hidden_states = self.norm1(hidden_states) * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_output
```
Because `scale_msa` has shape `(K, 5376)` with `K <= 6` (`64 KB`, L1-resident) while `adaln_indices` has length `S = 37,800`, each `.index_select(0, adaln_indices)` allocates and writes a **`387.5 MiB`** BF16 tensor (`6 × 2 × 387.5 MiB = 4.65 GB/block = 232.5 GB/NFE` pure HBM traffic + `+775 MiB` peak activation VRAM!).
- **Fix**: Replace block modulation with two custom Triton kernels operating directly on `(S, 5376)` + the `(K, 5376)` small modulation table:
  1. `triton_rmsnorm_adaln_fwd(x, weight, scale_tbl, shift_tbl, adaln_indices, eps)` — 1 HBM read of `x`, L1-cached indexed read of `scale_tbl[idx]` & `shift_tbl[idx]`, 1 HBM write (`387.5 MiB`).
  2. `triton_residual_gate_rmsnorm_adaln_fwd(residual, branch_out, gate_tbl, norm2_w, scale2_tbl, shift2_tbl, adaln_indices, eps)` — fuses post-attention `residual + gate_msa * attn_out` directly with `norm2` + `scale_mlp` + `shift_mlp`, updating `residual` in-place and outputting `mlp_in` in one pass!
- **Savings**: Eliminates **`~350 GB/NFE`** HBM traffic (**`-0.55 s/NFE`**, `-2.2 s` on T4 / `-3.3 s` on T8@6) and frees **`~775 MiB` peak VRAM** (allowing 24 GB RTX 4090 to drop `BlockSwap` from `9 → 6` blocks).

#### Part 20-B: Fused `SwiGLU + B4-ConvRot + Dynamic-INT8-Quant` & Pre-Rotated `lora_a_buf` (Stage 2)
Inside each block's `_RowChunkedFFNWrapper` (`chunk_m = 4096` aligned with `_cuda_int8_mm_2d`):
- Currently: `fc1` writes BF16 `out` (`448 MiB/chunk`) → LoRA `addmm_` reads/writes `out` → `SwiGLU` reads `out` & writes `mid` (`224 MiB`) → `fc2` runs `b4_kronecker_block` Tensor-Core GEMM writing `mid_rot` (`224 MiB`) → `triton_dynamic_row_quant_int8` reads `mid_rot` **twice** (`448 MiB`). Total FFN intermediate HBM traffic = **`860 GB/NFE`**.
- **Algebraic Invariance for Pre-Rotated Turbo LoRA**: Comfy-Org's `B_4^{\otimes 4}` (`256×256`) Kronecker matrix $K_{256}$ is symmetric orthogonal ($K_{256}^T K_{256} = I$, $K_{256} = K_{256}^T$). Therefore, pre-rotating every `QuantizedLinear.lora_a_buf` **once at load time** via $A_{\text{rot}} = A K_{256}$ preserves exact equality:
  $$x A^T = (x K_{256})(K_{256}^T A^T) = x_{\text{rot}} A_{\text{rot}}^T$$
  Note: `as_svd_v` (`PROP-12`) is *already* in rotated basis (`ptq_engine.py:1321`). Thus neither `fc2` LoRA nor `AS-SVD` needs unrotated `mid`!
- **Two Register-Fused Triton Kernels (`src/minimax_h3_foundry/quant/triton_int8_epilogue.py`)**:
  1. `triton_fused_swiglu_b4_quant_int8(fc1_out, x_int8_out, x_scale_out, audio_span=(a0, a1))`: Each program owns 1 row (or 4 rows) of `fc1_out [M, 28672]` (`[val | gate]`), loads `256`-wide tiles of `val` and `gate` into registers, computes `mid = val * silu(gate)` in FP32, applies the **4-stage $B_4^{\otimes 4}$ radix-4 butterfly** in registers (`s = 0.5*(a0+a1+a2+a3); y_k = s - a_{3-k}` — only `6 FLOPs/elem` vs `256 FLOPs/elem` dense GEMM!), reduces row `amax` in SRAM, and writes ONLY `fc2_x_int8 [M, 14336]` (`56 MiB`) + `x_scale` (while preserving exact BF16 `mid_rot` ONLY for the tiny `414` audio rows = `11 MiB` for Split-INT8 + AS-SVD!).
     - `fc2` LoRA intermediate uses `h = (fc2_x_int8.to(bf16) * x_scale) @ lora_a_rot^T` (for a `~0.2%` magnitude LoRA, INT8 activation quantization induces `< 0.001%` relative output error, strictly zero audio error on the preserved `414` BF16 audio rows!).
  2. `triton_fused_b4_quant_int8(x, x_int8_out, x_scale_out)` for `to_qkv` (`K=5376`), `to_out` (`K=7168`), and `fc1` (`K=5376`): replaces the separate `b4_kronecker_block` matmul + `x_rot` HBM write + 2-pass `triton_dynamic_row_quant_int8` HBM reads with a single SRAM-butterfly + single-pass row-amax Triton kernel!
- **Savings**: Eliminates **`~500 GB/NFE`** of HBM traffic + `~1,000` kernel launches/NFE → **`-1.15 s/NFE`** (`-4.6 s` on T4, `-6.9 s` on T8@6).

#### Part 20-C: `SpargeSage-H3 v2` — Native Ada `FP8 E4M3` PV + Zero-Copy Layout + CDF Head-Adaptive Budget (Stage 2)
Verified installed: `triton==3.5.1` exposes native Ada `tl.float8e4nv` (`float8_e4m3fn`, `660 TFLOPS` Tensor Core peak on RTX 4090 — **`2×` FP16 PV**!).
1. **Eliminate `51.6 GB/NFE` `V` Copy (`sparge_sage_triton.py:296` & `lifecycle_pipeline.py:353,365`)**: Currently `v = v.contiguous()` (`516 MiB` copy #1) → `v.permute(0,2,1,3)` → `v_hnd.to(torch.float16).contiguous()` (`516 MiB` copy #2). Fuse `v` transpose + smooth-V channel mean subtraction + `float8_e4m3fn` per-head-channel quantization directly from `NHD` `qkv[:, :, 2*D:]` in ONE Triton kernel, cutting `V` tensor size in half (`516 → 258 MiB`) and saving `~6 ms/blk` (`0.30 s/NFE`)!
2. **FP8 E4M3 `P @ V` inside `_sparge_sage_vid_fwd_kernel`**: Scale softmax weights $P \in [0, 1]$ by $448.0$ into `tl.float8e4nv` (`p_fp8`), execute `tl.dot(p_fp8, v_fp8, acc)` on Ada FP8 Tensor Cores (`660 TFLOPS`), and add back the exact per-head smooth-V mean bias (`v_mean`) in the epilogue (exactly matching SageAttention2++'s zero-drift FP8-PV math; Zone B `[Text | Audio]` remains 100% exact BF16 SDPA!). Saves `~16–20 ms/blk` (`~0.85–1.0 s/NFE`).
3. **CDF Top-P Head-Adaptive Ragged Budget (`τ = 0.90`)**: From the already-computed coarse `(H, M_blk, N_blk)` pooled scores $S_{\text{pool}}$, compute $P_{\text{pool}} = \text{softmax}(S_{\text{pool}})$ and keep per-`(head, q_block)` top blocks until cumulative mass $\ge \tau = 0.90$, clamped to `[min_k = 0.14, max_k = 0.55]` (+ guaranteed `local_band=4` + `[Text|Audio]` prefix). The Triton kernel iterates `for idx in range(0, kv_count[h, q_blk]):`. Local spatial heads terminate at `~15–18%` while global temporal-consistency heads retain up to `55%`, cutting mean FLOPs (`0.35 → ~0.29` average keep = `-0.35 s/NFE`) **while improving temporal `E_warp`**!
- **Combined `SpargeSage-H3 v2` Savings**: **`-1.35 s/NFE`** (`~70 ms/blk → ~43 ms/blk`; `-5.4 s` on T4, `-8.1 s` on T8@6).

#### Part 20-D: Stage-3 ViT3D Video VAE Decoder (`13.57 s → ~7.2–8.2 s`) & Async Audio/NVENC Pipeline
In `AutoencoderKLMiniMaxH3.decoder` (`36` ViT3D blocks, `dim=2048, heads=32, head_dim=64, ffn=8192`, `196` tiles × `S=1285`, exact `1,312 TFLOPs`), native `256×256, overlap=64` geometry is preserved **100% untouched** (respecting Round-2's `overlap=32` falsification!):
1. **Fused `to_qkv` (`2048 → 6144`) + `SageAttention` (`head_dim=64`) inside `MiniMaxH3VideoAttnProcessor`**: Eliminates `72` redundant GEMM launches per tile batch and speeds up ViT3D self-attention (`487 GFLOPs/tile`, `~7.3%` of VAE FLOPs) via `sageattn(..., head_dim=64)`.
2. **Primary Path D1 — `FP8 E4M3` ViT3D Linear (`torch._scaled_mm(use_fast_accum=True)`) + `torch.compile`**:
   - Quantize the `36` decoder blocks' large `nn.Linear` weights (`2048→6144`, `2048→2048`, `2048→16384`, `8192→2048`) offline to per-tensor/row-scaled `float8_e4m3fn` (`outputs/quantized/video_vae_decoder_fp8.safetensors`, **`2.26 GiB`** vs `4.51 GiB` FP16!). Keep `proj_in`, `proj_out`, `norm1/2/out`, `scale1/2`, `post_quant_conv` in FP16/FP32.
   - At `B_tile = 14` (`M = 14 × 1285 = 17,990`), Ada `torch._scaled_mm` achieves **`~190–220 TFLOPs`** (vs `96.7 TFLOPs` FP16-FP32accum) with **`PSNR >= 46 dB`** (no integer outlier clipping!) AND frees **`2.25 GiB` VRAM** so **`8 GB` PCs** jump from `B_tile = 1` → **`B_tile = 6`** (`~20 s → ~9.0 s` Stage 3 on 8 GB!).
3. **Zero-Quant Alternative Path D2 — `torch.backends.cuda.matmul.allow_fp16_accumulation = True`** (verified `True` in installed PyTorch `2.9.1+cu130`!): Scoped strictly around `video_vae.decoder` (NOT DiT or Audio VAE!), unlocks Ada `330 TFLOPs` FP16-accum Tensor Cores with zero quantization! Gate both D1 and D2 on 1-prompt PSNR (`>= 42 dB`) vs exact FP16 reference; deploy D1 if `PSNR >= 43 dB` (wins both speed & `8 GB` VRAM!).
4. **Async Stage-3 Audio + NVENC Overlap**: Once `video_u8_cpu` finishes D2H, run FP32 `audio_vae.decode` (`0.55 s`) + `_write_audio_wav` concurrently on GPU/thread while dedicated-ASIC `h264_nvenc` (`0.90 s`) encodes the RGB frames → **`-0.55 s` hidden**.

### Quantitative Projections (`PROP-20`)
| Metric | Round-2 Baseline (`24 GB T4` / `12 GB T8@6`) | `PROP-20` Projected | Delta |
|---|---|---|---|
| Stage-2 `s/NFE` | `11.2 s/NFE` | **`8.15 s/NFE`** | **`-3.05 s/NFE` (`-27.2%`)** |
| Stage-2 Total (`T4` / `T8@6`) | `44.9 s` / `67.5 s` | **`32.6 s` / `49.0 s`** | **`-12.3 s` / `-18.5 s`** |
| Stage-3 Total (`24 GB` / `8 GB`) | `15.2 s` / `~21 s` | **`8.5 s` / `9.5 s`** | **`-6.7 s` / `-11.5 s`** |
| Warm E2E (`24 GB T4` Native 32B / `MC-ARA-8B-W4`) | `63.9 s` / `60.2 s` | **`44.8 s` / `41.5 s`** | **`-19.1 s` (Sub-50s!)** |
| Warm E2E (`24/16/12 GB T8@6` Balanced-Gold) | `89.4 s` | **`61.2 s`** | **`-28.2 s`** |
| Video VAE Reconstruction `PSNR` vs FP16 Ref | `∞ dB` | **`>= 45 dB`** (gate `>= 42 dB`) | Perceptually lossless |
| Peak Stage-2 / Stage-3 VRAM (`24 GB` / `8 GB`) | `21.14` / `6.16 GiB` | **`20.3` / `5.2 GiB`** | `-0.8 to -1.0 GiB` |

### Implementation Footprint & 1-Prompt Falsification Test
- **Files**:
  - `src/minimax_h3_foundry/quant/triton_int8_epilogue.py`: add `triton_rmsnorm_adaln_fwd`, `triton_residual_gate_rmsnorm_adaln_fwd`, `triton_fused_b4_quant_int8`, `triton_fused_swiglu_b4_quant_int8`.
  - `src/minimax_h3_foundry/quant/ptq_engine.py`: load-time pre-rotation of `lora_a_buf` (`_prerotate_lora_a_if_convrot`), wire fused `SwiGLU+B4+INT8` in `_RowChunkedFFNWrapper` / `QuantizedLinear`.
  - `src/minimax_h3_foundry/distill/sparge_sage_triton.py`: `SpargeSage-H3 v2` (NHD-direct FP8-V quantizer, `tl.float8e4nv` PV matmul, ragged `kv_count[h, q_blk]` CDF loop).
  - `src/minimax_h3_foundry/models/lifecycle_pipeline.py`: patch `MiniMaxH3TransformerBlock.forward` with fused AdaLN, add `_patch_fp8_or_fp16accum_video_vae_decoder`, async Audio+NVENC thread.
  - `scripts/export_decoder_only_vae_fp8.py`: one-time `< 20 s` offline export of `outputs/quantized/video_vae_decoder_fp8.safetensors`.
- **Subagent B 1-Prompt Falsification Gate (`smoke_01` + `smoke_02`, `768×1344`, `124f`)**:
  1. Unit numerical equivalence: fused `AdaLN+RMSNorm` max abs diff `< 1e-3` vs diffusers; fused `SwiGLU+B4+INT8` cosine sim `>= 0.999` vs unfused; `SpargeSage v2` FP8-PV cosine sim `>= 0.995` vs BF16 dense SDPA on `smoke_01`.
  2. Stage-3 VAE gate: FP8-D1 & FP16accum-D2 `PSNR >= 42.0 dB` and `SSIM >= 0.985` vs FP16 reference on `smoke_01` AND `smoke_02`, latency `<= 9.5 s`.
  3. E2E `smoke_01` gate: Warm E2E `<= 48.0 s` (`24 GB T4`), `VBench` within `±0.5`, `CLAP` within `±0.02`, `E_warp` improved vs Round-2 (`<= 0.014`).

---

## PROP-21: `MC-ARA v2` Open-Domain Semantic & Foley Recovery + Pre-Exported `W4` `MC-ARA-8B` for `8 GB` PCs

- **Target Tiers**: `8 GB` PC (primary), `12 / 16 / 24 GB` Fast-Cold Serving (`< 60 s` cold!).
- **Goal**: Close the Round-2 `-7 to -8 pt` `VBench-Sem` / `0.456 → 0.175` `SigLIP` gap (`VBench-Sem >= 64.5`, `SigLIP >= 0.42`, `0/8` collapse including subtle foley `smoke_01`), eliminate the `~18 s` runtime CPU INT8 quantization penalty, and run **`8B`-class `MC-ARA` inside `< 4.3 GiB` Stage-1 VRAM** (`< 2.0 s` cold load!).

### Exact Mathematical & Systems Mechanism

#### Part 21-A: Root-Cause Fix #1 — True Open-Domain Bilingual Corpus (`5,000` Unique Non-Template Prompts + Zero-Concept-Overlap OOD Val)
- Replace `train_mc_ara.py:build_disjoint_corpus()` (32 repeated template subjects) with a **two-source open-domain generator (`scripts/generate_mc_ara_v2_corpus.py`)** strictly under `/home/chikaitian/` (zero overseas downloads!):
  1. **Local Multi-GPU Diverse Synthesis via `models/Qwen3-VL-8B-Instruct`** (already on disk, 4× RTX 4090 in parallel, `~7 min` total!): Generate `4,600` unique bilingual audiovisual prompts (`2,800 EN + 1,800 ZH`) across **`50` explicitly stratified visual+acoustic domains** (including dedicated quotas for **subtle ambient foley** [liquid pouring, glass/ice clinking, paper/fabric, gentle rain, wind, room tone], **bilingual Mandarin/English quoted speech/news/interviews**, **solo & ensemble music**, **wildlife/nature**, **anime/stylized/sci-fi**, **mechanical/cooking transients**, and **real-world photography captions**), enforcing MinHash/3-gram Jaccard `< 0.35` deduplication and strict substring exclusion against all `prompts_*.json` eval suites.
  2. **400 Vision-Conditioned Real/Diverse Keyframe Prompts**: Pair `400` diverse natural/synthetic images (covering faces, objects, landscapes, interiors — not just 5 random ellipses!) with EN/ZH continuation captions so `Ref2VA` / `FL2VA` vision-token embeddings stay aligned.
  3. **Strict Concept-Disjoint OOD Validation Split (`250` prompts)**: Hold out **5 entire unseen semantic domains** (e.g., ocean/coastal, blacksmith/forge, stylized cyberpunk, cafe dialogue, classical strings) as the validation set so `val_cos` & `val_refined_cos` measure true **out-of-distribution generalization**, NOT template memorization!
- **Phase A Teacher Caching**: Shard `5,000` prompts across 4× RTX 4090 using `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` → `~7–9 min` total (`~2.8 GiB` FP16 targets on `/home/chikaitian/`).

#### Part 21-B: Root-Cause Fix #2 & #3 — Ridge-Initialized Norm-Preserving `MultiLayerGatedAdapter v2` + Downstream `token_refiner(context_embedder(.))` + CKA Loss
1. **Fix Double RMSNorm & Overparameterization (`text_encoder_adapter.py:102-193`)**:
   - **Norm-Preserving Linear Skip Path**: Compute `fused_raw = sum_i softmax(layer_logits)[i] * layer_scales[i] * h_i` **WITHOUT** stripping per-token L2 norms via `layer_norms[i]`, so `proj_res(fused_raw)` faithfully preserves attention-sink and salience norms! Apply a single `in_norm` strictly on the non-linear SwiGLU correction branch:
     $$\hat{y} = W_{\text{res}} \, \text{fused}_{\text{raw}} + W_{\text{down}}\Big(\text{Dropout}\big(\text{SiLU}(W_{\text{gate}} \, \text{RMSNorm}(\text{fused}_{\text{raw}})) \odot W_{\text{up}} \, \text{RMSNorm}(\text{fused}_{\text{raw}})\big)\Big)$$
   - **Closed-Form Ridge Initialization of $W_{\text{res}}$**: Before gradient descent, solve the exact normal equations on `~200k` open-domain training tokens (`X ∈ R^{N×4096}`, `Y ∈ R^{N×5120}`):
     $$W_{\text{res}}^{(0)} = (X^T X + \lambda I)^{-1} X^T Y \quad (\lambda = 10.0, \; < 3\text{ s on GPU!})$$
     Initializing $W_{\text{down}} = 0$ means at Epoch 0 the adapter is ALREADY a globally well-conditioned linear projection across the entire `151,936`-token bilingual vocabulary with zero template distortion!
   - **Anti-Overfitting Bottleneck Capacity**: Shrink SwiGLU `hidden_dim` from `8192 → 2048` (`~38M` vs `142M` params), add `dropout = 0.10`, `weight_decay = 0.02`, and tighten top-layer LoRA from `6L r=16` to **`4L r=8`** (`layers 31..34`, `lr_lora = 5e-5`, `lr_adapter = 2e-4`, `3` epochs)!
2. **Downstream `token_refiner(context_embedder(.))` + CKA Supervision**:
   - Load ONLY MiniMax-H3's frozen `context_embedder` (`55 MiB`) + `token_refiner` (`680 MiB` BF16, 2 layers) onto the training GPU (`< 0.75 GiB` VRAM!).
   - Define the **Subspace-Aligned Distillation Loss**:
     $$\mathcal{L} = \mathcal{L}_{\text{raw}}(\hat{y}, y; w_{\text{ac}}) + 0.50 \, \mathcal{L}_{\text{refined}}\big(R(\hat{y}), R(y); w_{\text{ac}}\big) + 0.20 \, \big(1 - \text{CKA}(\hat{y}, y)\big)$$
     where $R(\cdot) = \text{token\_refiner}(\text{context\_embedder}(\cdot))$ and $w_{\text{ac}} = 3.0$ on speech/audio/vision tokens and **$4.0$ on subtle foley/ambient tokens** (`pour`, `clink`, `rain`, `breeze`, `rustle`, `whisper`, `drip`, `雨`, `风`, `滴`, `水`).
   - Training wall-clock on 1× RTX 4090: **`~15–18 min`** for `MC-ARA-8B v2` (and `~12 min` for `4B v2`).

#### Part 21-C: Pre-Exported `W4` `MC-ARA-8B` Artifact (`~3.6 GiB` Disk, `~4.1 GiB` VRAM, `< 1.8 s` Cold Load!)
Measured `Qwen3-VL-8B-Instruct` BF16 breakdown: `layers_linear = 12.938 GiB`, `embed_tokens = 1.159 GiB`, `lm_head = 1.159 GiB`, `visual = 1.074 GiB`, `norms = 0.001 GiB`.
- Create offline exporter `scripts/export_mc_ara_w4.py` producing `outputs/quantized/mc_ara_8b_w4.safetensors`:
  1. Merge trained top-4L `r=8` LoRA deltas into BF16 weights (`W + s·BA`) offline.
  2. **Strip `lm_head` completely** (`-1.159 GiB` VRAM & disk!).
  3. Quantize all `36 × 7 = 252` language-model `nn.Linear` layers to **group-128 `NF4` (or symmetric `INT4-g128` + `B4-ConvRot` / `bitsandbytes 0.51.0` NF4)** → `12.938 / 4 + scales` = **`3.33 GiB`**.
  4. Quantize `visual` encoder linears to `W4` (`0.29 GiB`), tagged `visual.*` so `Qwen3VLAdapterLoader` **skips loading `visual.*` completely during T2VA (`keyframes=None`)**!
  5. Store `embed_tokens` in FP16 (`1.16 GiB`) and load strictly into `_CPUOffloadedEmbedding` (`0.00 GiB` VRAM!).
  6. Embed `MultiLayerGatedAdapter v2` (`0.08 GiB` FP16) in the same single `.safetensors` file.
- **Stage-1 `MC-ARA-8B-W4` Hardware Footprint**:
  - **VRAM (T2VA)**: `3.33 (W4 trunk) + 0.08 (adapter) + ~0.55 (activations/CUDA)` = **`~3.96–4.30 GiB`** (**fits `8 GB` PC with `3.4 GiB` headroom**, `~1.0 GiB` *less* than Round-2 `4B-INT8`!).
  - **Cold Load + Encode Latency**: `3.6 GiB` sequential `safe_open` load (`~1.2–1.6 s`) + 1 forward pass (`~0.20 s`) = **`~1.5–2.0 s` COLD** (down from `~18 s` live CPU INT8 quant — **`9×` faster**!).

### Quantitative Projections (`PROP-21`)
| Metric (`8-prompt prompts_smoke.json`) | Native 32B NVFP4 | Round-2 `MC-ARA-4B` / `8B` | **`PROP-21` `MC-ARA-8B-W4 v2`** |
|---|---|---|---|
| Stage-1 Peak VRAM | `15.0 / 8.6 GiB` | `5.2 / 16.9 GiB` | **`~4.1 GiB` (8 GB Native!)** |
| Stage-1 Cold Latency (1 prompt) | `12.5–15.0 s` | `~21 s` / `~11 s` | **`~1.8 s` (`9×` faster!)** |
| OOD Held-Out `val_cos` / `val_refined_cos` | `1.000` | `~0.86` (OOD est.) | **`>= 0.945` / `>= 0.950`** |
| `VBench-Semantic` (8-prompt) | `65.87` | `58.76` / `57.56` | **`>= 64.5`** (`-7 pt` gap closed!) |
| `SigLIP` (8-prompt) | `0.456` | `0.183` / `0.175` | **`>= 0.420`** |
| `PickScore` / `AV-Sync` | `20.12` / `277 ms` | `19.92` / `200–275 ms` | **`>= 20.15` / `<= 220 ms`** |
| Audio Collapse (`< -45 dB`) | `0/8` | `1/8` (`4B`) / `0/8` (`8B`) | **`0/8` (incl. `smoke_01`!)** |

### Implementation Footprint & 1-Prompt Falsification Test
- **Files**: `scripts/generate_mc_ara_v2_corpus.py`, `scripts/train_mc_ara.py` (v2 Ridge init + `token_refiner` loss + CKA + OOD split), `scripts/export_mc_ara_w4.py`, `src/minimax_h3_foundry/models/text_encoder_adapter.py` (`MultiLayerGatedAdapterV2` + zero-copy `W4` loader skipping `lm_head`/`visual` on T2VA).
- **Subagent B 1-Prompt Falsification Gate (BEFORE full 8-prompt run)**:
  1. **Zero-GPU Embedding Gate (10 sec)**: Compute cosine similarity between `MC-ARA-8B-W4 v2` and `Qwen3-VL-32B NVFP4` directly on unseen `prompts_smoke.json` (in BOTH raw `5120-d` AND `token_refiner(context_embedder(.))` space). Must achieve **`mean_cos >= 0.93` AND `refined_cos >= 0.94`** (and `>= +0.06` higher than Round-2 `mc_ara_8b.pt` on `prompts_smoke`!) — if not, iterate corpus/loss BEFORE burning DiT GPU minutes!
  2. **2-Prompt Silicon Gate (`smoke_01` ambient foley + `smoke_02` Mandarin speech on `8 GB` cap)**: Must hit `Stage-1 VRAM <= 4.8 GiB`, `cold Stage-1 <= 2.5 s`, `smoke_01 RMS >= -32 dB` (fixing `-48.43 dB` quiet foley!), and `SigLIP >= 0.38`.

---

## PROP-22: `< 28 GiB` Low-Host-RAM Consumer-PC Streaming Engine (`57.3 GiB → ~25.1 GiB`)

- **Target Tiers**: `8 GB`, `12 GB`, `16 GB` Consumer PCs with **`32 GB` System RAM** (plus optional `16 GB` System RAM mode).
- **Goal**: Cut Host RAM peak (`VmHWM`) from **`54.9–57.3 GiB` → `<= 26.5 GiB`** with **`0 ms` Stage-2 latency regression** so every mainstream `32 GB`-RAM gaming PC runs full `768×1344 124f` HD INT8 without swap thrashing or OOM-kill.

### Exact Byte-Level Mechanism

#### Part 22-A: Block-Streaming Zero-Duplication `safe_open` Loader (`-10 GiB` Peak RAM!)
In `checkpoint_io.py:864-878` & `756-759`, `load_transformer_state_dict` loads ALL `19.53 GiB` into `raw_sd`, then `convert_minimax_h3_state_dict` reallocates `7.76 GiB` of `fc1` `[gate;value]->[value;gate]` copies while `raw_sd` is still alive (`27.3 GiB`), followed by `TurboLoraLoader` loading all `1.82 GiB` into `lora_sd` (`+3.64 GiB` peak).
- **Fix (`UnifiedCheckpointLoader.load_comfy_transformer_streaming`)**:
  1. Parse only the tiny JSON safetensors header (`read_safetensors_header`, `< 1 MB`).
  2. Materialize non-block tensors (embeddings, heads, `adaln_t_table`, `token_refiner`) first.
  3. Loop `idx = 0..49`: read ONLY block `idx`'s keys from `safe_open` (`~390 MiB`), perform the `fc1` half-swap on that single `158 MiB` tensor, install `QuantizedLinear` directly on `model.transformer_blocks[idx]`, stream block `idx`'s LoRA keys directly from `safe_open(lora_path)` (`~36 MiB`), pre-rotate `lora_a_buf` (`PROP-20B`), attach block `idx`'s `AS-SVD` entry, and immediately `del` temporary tensors!
  4. Move resident blocks `0..resident-1` directly to GPU *during the loop* so resident blocks never accumulate in CPU RAM (`24 GB Swap6` peaks at `< 6 GiB` CPU RAM!!).
- **Peak CPU RAM during Load (`Swap=50`)**: `21.5 GiB` (single copy of model + LoRA + AS-SVD) + `0.2 GiB` working scratch = **`21.7 GiB`** (vs `31.3 GiB` Round-2, saving **`-9.6 GiB`**!).

#### Part 22-B: Fixed 2-Slot Pinned Staging Ring Buffer in `BlockSwapManager` (`-20.8 GiB` Peak RAM!)
In `lifecycle_pipeline.py:1140-1180`, `BlockSwapManager.attach()` calls `p.data.cpu().pin_memory()` on **every offloaded block** (`50 × 440 MiB = 21.7 GiB` of `cudaHostAlloc` page-locked memory separate from glibc heap!).
- **Key Insight**: Only **2 blocks** ever cross PCIe concurrently (block `i` executing on GPU, block `i+1` prefetching).
- **Fix (`BlockSwapManager(..., host_ram_mode="ring_buffer")`)**:
  1. Keep offloaded blocks in **regular pageable CPU memory** (the single `21.5 GiB` copy already loaded in Part 22-A — ZERO `pin_memory()` shadow duplication!).
  2. Pre-allocate a **2-slot reusable pinned staging buffer** (`2 × ~440 MiB = 0.88 GiB` total pinned memory, partitioned into flat byte views matching block `i`'s parameter/buffer offsets!).
  3. On `block[i]` pre-hook, launch a background host copy thread (or `torch.Tensor.copy_` into `pinned_slot[(i+1) % 2]`):
     - CPU DRAM → Pinned Slot `memcpy` (`440 MiB` @ `~40 GB/s` DDR4/DDR5): **`~11 ms`**.
     - Pinned Slot → GPU `cudaMemcpyAsync` on `_copy_stream` (`440 MiB` @ `~24 GB/s` PCIe 4.0 x16): **`~18 ms`**.
     - **Total Prefetch Time = `29 ms`**, overlapped with `block[i]` GPU compute (`~165 ms` post-`PROP-20`!) → **`100%` PCIe & memcpy hidden (`0 ms` latency penalty!!)**.
  4. On `block[i]` post-hook, simply free the temporary GPU tensor references (pointing parameters back to the existing pageable CPU tensors — zero D2H copy since weights are read-only!).

#### Part 22-C: Explicit `libc.malloc_trim(0)` at Stage Boundaries (`-4 to -6 GiB` Fragmentation!)
Add a tiny helper `_trim_host_heap()` (`ctypes.CDLL("libc.so.6").malloc_trim(0)` wrapped in `try/except`) inside `release_stage_memory()` (`lifecycle_pipeline.py:1282`) and after streaming load, forcing glibc to `madvise(MADV_DONTNEED)` freed multi-GB Stage-1 arenas back to the OS before Stage-2 begins.

#### Part 22-D (Opt-In for `16 GB`-Host-RAM PCs): `host_ram_mode="mmap_stream"` (`< 10 GiB` Host RAM!)
Provide an optional one-time converter (`scripts/export_streamable_int8_blocks.py`) writing a canonical block-contiguous `fc1`-pre-swapped + `to_qkv`-fused + LoRA-attached flat mmap file (`~21.5 GiB` on NVMe). `BlockSwapManager` opens it with `mmap.mmap(..., ACCESS_READ)`, hints `madvise(MADV_WILLNEED)` for block `i+2` (`440 MiB / 5 GB/s = 88 ms`, still `< 165 ms` compute!) and `madvise(MADV_DONTNEED)` after block `i` completes → **active process RSS stays `< 8–10 GiB`**!

### Quantitative Projections (`PROP-22`)
| Tier & Swap Config | Round-2 Peak Host RAM (`VmHWM`) | `PROP-22` `ring_buffer` (Default) | `PROP-22` `mmap_stream` (Opt-in) | Stage-2 Latency Delta |
|---|---|---|---|---|
| `24 GB` (`Swap=6–9`) | `44.5 GiB` | **`~14–16 GiB`** | `~8 GiB` | `0.0 s` |
| `16 GB` (`Swap=30`) | `53.9 GiB` | **`~19.5 GiB`** | `~9 GiB` | `0.0 s` |
| `12 GB` (`Swap=38`) | `54.9 GiB` | **`~22.5 GiB`** | `~9 GiB` | `0.0 s` |
| `8 GB` (`Swap=50`) | `57.3 GiB` | **`~25.1 GiB` (`<= 28 GiB`!)** | **`<= 9.5 GiB`** | `0.0 s` (`+0–1.5 s` on slow SSD for mmap) |

### Implementation Footprint & 1-Prompt Falsification Test
- **Files**: `src/minimax_h3_foundry/models/checkpoint_io.py` (`load_comfy_transformer_streaming`), `src/minimax_h3_foundry/models/lifecycle_pipeline.py` (`BlockSwapManager` 2-slot pinned ring buffer + `_trim_host_heap()`), `src/minimax_h3_foundry/distill/turbo_lora.py` (streaming per-block LoRA attach).
- **Subagent B 1-Prompt Falsification Gate (`pc_8gb_sim` `Swap=50` on `smoke_01`)**:
  1. Bit-exact output match (`max_abs_diff == 0.0` vs legacy `BlockSwapManager` given identical seed).
  2. Measured `/proc/self/status` `VmHWM <= 27.5 GiB` (down from `57.3 GiB`!).
  3. Stage-2 warm latency within `<= +1.0 s` of legacy `BlockSwapManager` (confirming `29 ms` ring-buffer prefetch stays 100% hidden!).

---

## PROP-23: Zero-Training Quality Frontier — `Turbo-8@5` Exact-Knot Sub-Schedule (`< 53 s` Gold) + `Turbo-4` / `Turbo-8@6` Temporal & Foley Polish

- **Target Tiers**: ALL tiers (`24 / 16 / 12 / 8 GB`).
- **Goal**:
  1. Create a **Sub-55s Gold Sweet Spot** (`Turbo-8@5`, `~53 s` warm) achieving `VBench >= 77.5`, `PickScore >= 20.25`, `CLAP >= 0.370`, `E_warp <= 0.0095`, `AV-Sync <= 235 ms`.
  2. Push `Turbo-4` (`~45 s` warm) temporal smoothness **`E_warp 0.01716 → <= 0.0105`** and **`CLAP 0.309 → >= 0.345`** at **zero extra NFE**.
  3. Push `Turbo-8@6` (`~61 s` warm) to **`VBench >= 78.0`**, **`CLAP >= 0.390`**, **`E_warp <= 0.0075`**.

### Exact Mathematical & Systems Mechanism

#### Part 23-A: `turbo8_5step_tail` Exact-Knot Sub-Schedule (`5 NFEs` = `~53 s` Warm!)
Verified directly from `compute_shifted_sigmas(4/8, shift=12.0/3.0)`:
- **`Turbo-4` (`4 NFEs`)**: `σ_v = [1.0, 0.9730, 0.9231, 0.8000, 0.0]`, `σ_a = [1.0, 0.9000, 0.7500, 0.5000, 0.0]`.
- **`Turbo-8` (`8 NFEs`)**: `σ_v = [1.0, 0.9882, 0.9730, 0.9524, 0.9231, 0.8780, 0.8000, 0.6316, 0.0]`, `σ_a = [1.0, 0.9545, 0.9000, 0.8333, 0.7500, 0.6429, 0.5000, 0.3000, 0.0]`.
- **Structural Discovery**: `Turbo-4`'s knots are an **EXACT subset (`[0, 2, 4, 6, 8]`)** of `Turbo-8`! The entire temporal/audio degradation on `Turbo-4` (`E_warp 0.01716` vs `0.00900`, `CLAP 0.309` vs `0.377`) comes from forcing a single giant final Euler jump (`σ_v: 0.80 → 0.0`, `σ_a: 0.50 → 0.0`).
- **Fix (`compute_turbo8_5step_tail_sigmas`)**: Slice `Turbo-8` at exact training knots **`[0, 2, 4, 6, 7, 8]`**:
  - `σ_v = [1.0, 0.9730, 0.9231, 0.8000, 0.6316, 0.0]`
  - `σ_a = [1.0, 0.9000, 0.7500, 0.5000, 0.3000, 0.0]`
  - Every timestep is a **100% exact in-distribution `Turbo-8` LoRA training knot** (zero off-manifold extrapolation!), splitting the final jump cleanly at **only `+1 NFE` (`+8.15 s` post-`PROP-20`)** → **`~53.0 s` warm E2E** (faster than Round-2 `Turbo-4` `63.9 s`, with near-`Turbo-8@6` audio & temporal fidelity!).

#### Part 23-B: Step- & Head-Adaptive `SpargeSage-H3 v2` Temporal Schedule (Zero Extra NFE)
On `Turbo-4`, Round-2 ran uniform `keep_ratio = 0.35` across all 56 heads on steps 1–3, clipping long-range cross-frame temporal attention heads during the critical `0.80 → 0.0` final step.
- **Fix**: Pair `PROP-20C` CDF head-adaptive sparsity (`τ = 0.90`, allowing global temporal heads up to `max_k = 0.55` while local spatial heads drop to `min_k = 0.14`) with a **U-shaped step schedule**:
  - `Turbo-4`: `[step0: 0.55, step1: 0.25, step2: 0.25, step3_final: 0.42]` (mean `0.368` vs Round-2 `0.425` — **faster** while giving the final `0.80 → 0.0` step `+20%` higher global temporal density!).
  - `Turbo-8@5 / @6`: `[step0: 0.55, mid_steps: 0.25, final_step: 0.40]` (mean `0.325`!).

#### Part 23-C: Activating Signal-Only RF Audio Anchor + `12-Prompt AS-SVD-Turbo v2` (Zero Extra NFE!)
1. **Activate `audio_velocity_gain_schedule`** (`lifecycle_pipeline.py:2384-2390` — ALREADY implemented and unit-tested, yet omitted from ALL Round-2 YAML profiles!):
   - Exact Rectified-Flow signal-only anchor scales predicted clean audio $\hat{x}_0 = x_t + \sigma_a v_a \mapsto \gamma_i \hat{x}_0$ while leaving noise estimate $\hat{\epsilon}$ untouched (`a_v = (γ_i - 1)*x_t + (1 + (γ_i - 1)*σ_a)*a_v`), lifting audio presence `+1.0 to +1.8 dB` with **zero white-noise injection**!
   - Recommended conservative schedules: `Turbo-4: [1.0, 1.0, 1.04, 1.08]`, `Turbo-8@5/6: [1.0, 1.0, 1.0, 1.02, 1.05]`.
2. **Recalibrate `AS-SVD-Turbo v2` (`int8_as_svd_turbo_v2_r16.pt`, `192 MiB`) on `12` Disjoint Diverse Prompts**:
   - Round-1/2 calibrated `AS-SVD` on only `4` prompts (`core_01..04`). Expanding `calibrate_as_svd_turbo.py` to `12` disjoint prompts spanning subtle foley, Mandarin/English dialogue, solo instruments, and transients (still `< 4 min` on 1× RTX 4090!) sharpens the rank-16 audio subspace across all acoustic genres (`CLAP +0.015–0.025`, `AV-Sync -15 ms`, zero latency overhead).
3. **Gated `Damped-AB2` Final-Step Velocity Extrapolation (Ablation Only — Strict Gate)**:
   - Test damped 2nd-order Adams-Bashforth on `Turbo-4` step 3 (`v_3' = v_3 + β (v_3 - v_2)` with small `β_v ∈ {0.0, 0.03, 0.06}`, `β_a ∈ {0.0, 0.05, 0.10}`) on 2 prompts (`smoke_01`, `smoke_04`). Keep ONLY if `E_warp` drops `>= 10%` with zero ringing/overshoot; otherwise discard cleanly!

### Quantitative Projections (`PROP-23`, Combined with `PROP-20`)
| Configuration | Warm E2E (`24 GB`) | `VBench-16` | `PickScore` | `RAFT E_warp` | `CLAP` | `RMS (dB)` | `AV-Sync (ms)` |
|---|---|---|---|---|---|---|---|
| Round-2 `Turbo-4` (Baseline) | `63.9 s` | `77.66` | `19.97` | `0.01716` | `0.3092` | `-21.96` | `248.8` |
| **`PROP-23` `Turbo-4` Polished** | **`44.8 s`** | **`>= 77.8`** | **`>= 20.10`** | **`<= 0.0105`** | **`>= 0.345`** | **`~-20.3`** | **`<= 235`** |
| **`PROP-23` `Turbo-8@5` Sweet Spot** | **`53.0 s`** | **`>= 77.6`** | **`>= 20.25`** | **`<= 0.0095`** | **`>= 0.370`** | **`~-19.5`** | **`<= 230`** |
| Round-2 `Turbo-8@6` (Baseline) | `89.4 s` | `75.61` | `20.30` | `0.00900` | `0.3772` | `-19.17` | `236.2` |
| **`PROP-23` `Turbo-8@6` Gold Frontier** | **`61.2 s`** | **`>= 78.0`** | **`>= 20.35`** | **`<= 0.0075`** | **`>= 0.390`** | **`~-18.8`** | **`<= 215`** |

### Implementation Footprint & 1-Prompt Falsification Test
- **Files**: `src/minimax_h3_foundry/models/lifecycle_pipeline.py` (`compute_turbo8_5step_tail_sigmas`, `sparge_step_schedule`, optional gated `damped_ab2_beta`), `scripts/calibrate_as_svd_turbo.py` (`12`-prompt disjoint calibration), updated `configs/deploy/*.yaml`.
- **Subagent B 2-Prompt Falsification Gate (`smoke_01` foley + `smoke_04` hammer transient)**:
  - `Turbo-8@5` must beat Round-2 `Turbo-4` on BOTH `RAFT E_warp` (`<= 0.011`) AND `CLAP` (`>= +0.04`) while running `<= 56 s` warm; `audio_velocity_gain_schedule` must lift `RMS` `+1.0 to +2.0 dB` with `SNR` change `>= -0.5 dB` (proving zero noise injection!).

---

## PROP-24: `v1.0.0` Publication Verification Suite (`prompts_core_30.json` + `prompts_ref2va_12.json` + Plan-2 H100 Scaling)

- **Target**: Upgrade from 8-prompt smoke validation (`prompts_smoke.json`) to publication-grade statistical power (**30 paired bilingual prompts** + **12 Ref2VA identity/audio-reference prompts** + **Plan-2 H100 analytical/roofline synthesis**).

### Execution Protocol & Cluster Schedule (`5× RTX 4090` Parallel Sharding)
1. **30-Prompt Bilingual Paired Benchmark (`configs/eval/prompts_core_30.json`, `768×1344`, `124f @ 24fps`)**:
   - **Gold Reference (`5×4090 1+4 PP4 BF16 Teacher`, 20 steps, `m_batch=4`)**: `8 waves × ~15 min ≈ 110 min` (`1.8 hr`), saving full 30-prompt Gold Teacher archive once!
   - **4 Consumer-Tier Champions** sharded **in parallel across all 5 GPUs** (6 prompts/GPU via `BatchStageRunner`!):
     1. `24 GB Speed-Champion` (`Turbo-4 + PROP-20/22/23 + MC-ARA-8B-W4`, `~42 s/prompt` warm → **`~5 min` wall-clock on 5 GPUs!**).
     2. `24 GB / 12 GB Balanced-Gold` (`Turbo-8@5` or `Turbo-8@6 + PROP-20/22/23`, Native 32B, `~53–61 s/prompt` → **`~7 min` on 5 GPUs!**).
     3. `16 GB Low-RAM PC` (`INT8 Swap30 ring_buffer <= 20 GiB Host RAM + Turbo-8@5`, **`~7 min` on 5 GPUs!**).
     4. `8 GB Consumer PC` (`INT8 Swap50 ring_buffer <= 26 GiB Host RAM + MC-ARA-8B-W4 + FP8 VAE B_tile=6 + Turbo-4`, **`~6 min` on 5 GPUs!**).
   - **Statistical Rigor**: Report exact paired **Bootstrap 95% CIs (`10,000` resamples)**, **Wilcoxon signed-rank $p$-values**, win-rates vs BF16 Gold Teacher across all `11/11` Tier-1 metrics (`VBench-16 [Qual/Sem]`, `PickScore`, `SigLIP`, `RAFT E_warp`, `CLAP`, `AudioBox Aesthetics`, `RMS`, `SNR`, `AV-Sync`, `Collapse Rate`), plus per-stage VRAM and `VmHWM` Host RAM.
2. **12-Prompt `Ref2VA` AdaLN Hot-Swap Verification (`configs/eval/prompts_ref2va_12.json`)**:
   - Verify `UnifiedCheckpointLoader.extract_fl2va_ref2va_delta` + `apply_adaln_hotswap` between our already-downloaded `minimax_h3_fl2va_pruned_int8_convrot.safetensors` and `minimax_h3_ref2va_pruned_int8_convrot.safetensors` (confirming shared-trunk `<= 1%` delta & `< 0.5 s` hot-swap + `MC-ARA-8B-W4` vision keyframe conditioning on `Ref2VA`!).
3. **Plan-2 Unconstrained H100 80 GB Scaling Synthesis (Analytical + Microbenchmark Grounded)**:
   - On `1× H100 SXM5 80 GB` (`989 TFLOPS` BF16 / `1,979 TFLOPS` FP8, `3.35 TB/s` HBM3):
     - Zero BlockSwap (`20.1 GB` FP8/INT8 DiT + `16 GB` Qwen3-VL-32B NVFP4 + `2.3 GB` FP8 Video VAE + `1.2 GB` Audio VAE = `~40 GB` — **all 3 stages simultaneously resident, `0.0 s` reload latency!**).
     - `PROP-20` kernels + FP8 Tensor Cores (`~3.0×` RTX 4090 compute, `3.35×` bandwidth): Stage-1 `0.3 s` + Stage-2 (`4 NFEs × 2.7 s = 10.8 s`, or `5 NFEs = 13.5 s`) + Stage-3 (`2.8 s` FP8 ViT3D VAE + `0.3 s` NVENC) = **`~14.2 s` (`Turbo-4`) / `~16.9 s` (`Turbo-8@5`) E2E at `768×1344 124f`** (`~6.5×` faster than Official Cloud API `~93 s`!).
     - On `4× H100 NVLink` (`900 GB/s`) with `Ulysses SP + FP8 All-to-All` (`lifecycle_pipeline.py:383-563`): **`~5.2 s` E2E (`> 1×` real-time for 5.17 s HD AV video!)**.

---

## Prioritized Round-3 Implementation & Execution Order

| Phase | Proposals | Wall-Clock (5×4090) | Hard Go/No-Go Gate Before Proceeding |
|---|---|---|---|
| **Phase 1 (Immediate Systems Wins)** | **`PROP-22`** (`ring_buffer` Host RAM `<= 27.5 GiB`) + **`PROP-20A/D`** (Fused `AdaLN+RMSNorm` + Stage-3 FP8/FP16-accum ViT3D VAE) | `~45 min` dev + `10 min` GPU gate | `VmHWM <= 27.5 GiB` on `8 GB Swap50`, bit-exact Stage-2, Stage-3 `<= 9.5 s` & `PSNR >= 42.0 dB` |
| **Phase 2 (Stage-2 Sub-50s Kernels)** | **`PROP-20B/C`** (Fused `SwiGLU+B4+INT8` + Pre-Rotated LoRA + `SpargeSage-H3 v2` FP8-PV & CDF Head-Adaptive) + **`PROP-23`** (`Turbo-8@5`, RF Audio Anchor, 12-prompt `AS-SVD v2`) | `~1.5 hr` dev + `15 min` GPU gate | `24 GB T4 <= 47 s` warm, `E_warp <= 0.011`; `Turbo-8@5 <= 55 s` warm, `CLAP >= 0.365` |
| **Phase 3 (`MC-ARA v2` Open-Domain + 8B-W4)** | **`PROP-21`** (5k local `Qwen3-VL-8B` corpus → 4-GPU 32B teacher cache → Ridge+Refiner+CKA train → `mc_ara_8b_w4.safetensors` export) | `~40 min` total on 5×4090 | Zero-GPU `prompts_smoke` `refined_cos >= 0.94`; `8 GB` Stage-1 `<= 4.5 GiB` & `<= 2.2 s` cold; `smoke_01 RMS >= -32 dB`; `VBench-Sem >= 64.5`, `SigLIP >= 0.42` |
| **Phase 4 (`v1.0.0` Publication Verification)** | **`PROP-24`** (`prompts_core_30.json` paired across 5×4090 Teacher + all 4 consumer tiers + `prompts_ref2va_12.json` + unit tests + GitHub `v1.0.0` Release) | `~2.3 hr` total (Teacher + 5-GPU parallel consumer shards) | All 4 tiers (`24/16/12/8 GB`) pass `0/30` collapse, `<= 28 GiB` Host RAM, Sub-50s Fast / Sub-65s Gold, full Wilcoxon/Bootstrap report published |
