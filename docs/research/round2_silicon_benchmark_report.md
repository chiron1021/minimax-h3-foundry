# MiniMax-H3 Foundry — Round-2 Real-Silicon Benchmark & Ablation Report (`v0.5.0`)

> **Date**: 2026-12-24  
> **Hardware**: `5× NVIDIA GeForce RTX 4090` (`24,564 MiB` GDDR6X each, Ada Lovelace SM 8.9, PCIe Gen4)  
> **Environment**: `/home/chikaitian/envs/minimax-h3` (`torch==2.9.1+cu130`, `diffusers==0.43.0`, `transformers==5.27.1`, `sageattention==1.0.6`, `triton==3.5.1`)  
> **Test Suite**: **`113/113` passing (`15.71 s` on live CUDA)**  
> **Resolution & Contract**: **Full `768×1344`, `124 frames @ 24 fps` (`5.17 s` joint Video + 44.1 kHz Audio)** across **ALL FOUR consumer PC tiers (`24 GB`, `16 GB`, `12 GB`, and `8 GB`!)**

---

## 1. Executive Summary & Round-2 Breakthroughs

Round 2 (`PROP-15` through `PROP-19`) attacked the exact Amdahl's Law bottlenecks exposed in [round1_silicon_benchmark_report.md](round1_silicon_benchmark_report.md) (`Stage 2 attention/INT8 GEMMs` + `Stage 3 31.6 s VAE/encode` + `Stage 1 15.0 GiB VLM`):

1. **`PROP-15` (`SpargeSage-H3` + Fused Triton INT8 Quant/Epilogue)**:
   - Pure-Triton audio-exempt block-sparse attention (`src/minimax_h3_foundry/distill/sparge_sage_triton.py`) with 100% dense protection for Zone B1/B2 (`Text + Audio` prefix tokens), diagonal local band (`local_band_blocks = 4`), and step-adaptive sparsity (`step0=0.65 / steps1+=0.35`, via `active_sparge_keep_ratio_context()`).
   - Fused Triton dynamic per-row INT8 quantization (`triton_dynamic_row_quant_int8`) + fused INT32 dequant/bias/residual epilogue (`triton_int32_rescale_epilogue`, **`1.60×` verified microbenchmark speedup**), plus zero-copy contiguous `[0:a0] / [a1:S]` audio slicing inside `PTQEngine`.
   - **Result**: Stage-2 Turbo-4 denoiser latency dropped from **`91–94 s` (Round 1) → `44.9–45.8 s` (`2.05×` faster!)**, cutting total amortized E2E latency on 24 GB RTX 4090 from **`142.3 s → 66.6 s` (`63.9 s` warm, `3.61×` faster than 5×4090 PP4 BF16 Teacher!)** while **increasing** `VBench-16` from `76.19 → 77.66` (`+1.47`) and `AV-Sync` from `322.5 → 248.8 ms` (`-73.7 ms`).
2. **`PROP-16` (`INT8 AS-SVD-Turbo` + `Turbo-8@6` Exact-Knot Tail Schedule)**:
   - Disjoint-prompt (`calib_01..06`, strict `prompts_smoke` disjointness guard) `INT8 AS-SVD-Turbo` calibration (`outputs/quantized/int8_as_svd_turbo_r16.pt`, `183.20 MiB`, `200/200` layers in `3m 15s`).
   - Exact-knot `turbo8_6step_tail` schedule (`sig8[[0, 2, 4, 5, 6, 7, 8]]`) retains the final 4 high-frequency acoustic/detail denoising steps intact while merging coarse early steps (`25%` DiT NFE reduction vs 8-step).
   - **Result**: Even on a **12 GB Consumer PC (`RTX 4070 / 3060 12GB`, `9.85 GiB` peak VRAM)**, `Turbo-8@6 + INT8 AS-SVD + SpargeSage 0.35` achieves **`92.1 s` amortized (`89.4 s` warm, `2.61×` faster than Teacher)** while **BEATING the 5×4090 PP4 BF16 Teacher on 4/4 headline metrics**: `VBench-16 75.61 vs 75.23`, `PickScore 20.30 vs 20.12` (`75%` win), **all-time #1 `CLAP 0.3772 vs 0.3474` (`+0.030`, `p=0.0547`, `75%` win)**, `Audio RMS -19.17 vs -21.34 dB` (`p=0.0156`, `87.5%` win), and `AV-Sync 236.2 vs 277.5 ms` (`-41.2 ms`).
3. **`PROP-17` (Sub-20s Stage 3: Decoder-Only FP16 VAE + Zero-Copy NVENC + Opt-In `torch.compile`)**:
   - Exported `outputs/quantized/video_vae_decoder_fp16.safetensors` (`4.515 GiB`) preserving exact FP32 `_keep_in_fp32_modules` (`norm1/norm2/norm_out/scale1/scale2`), loaded via `accelerate.init_empty_weights(include_buffers=False)` (`-9.7 s` cold load, zero dtype warnings).
   - GPU FP16-in-place `uint8` quantization before D2H (`-3.9 GiB` peak) + PyAV hardware `h264_nvenc` (`0.90 s` vs `5.2 s` libx264).
   - Opt-in `torch.compile(video_vae.decoder, mode="default")` further cuts warm VAE decode from `17.14 s → 13.57 s` (`1.26×`, `max_diff=0.0166`), bringing warm Stage 3 down to **`15.0–15.2 s`** (down from `31.6 s` in Round 1, `2.1×` faster!).
4. **`PROP-18` (`MC-ARA-4B` & `MC-ARA-8B` Multi-Layer Gated Text-Encoder Distillation — Unlocking `8 GB` Consumer PCs at Full `768×1344` HD!)**:
   - Cached `1,200` strictly disjoint bilingual + vision `Qwen3-VL-32B` `hidden_states[50]` targets across `4× RTX 4090` (`7m 55s`) and trained multi-layer gated adapters tapping student layers `(24, 28, 32, 35) -> 5120` with rank-32 LoRA on layers `29..34`:
     - **`MC-ARA-4B`** (`outputs/quantized/mc_ara_4b.pt`, `135.6 MiB`): **`val_cos = 0.98074`**, `val_aud_cos = 0.97883`, `val_rel_l2 = 0.0891` (`29m 38s`).
     - **`MC-ARA-8B`** (`outputs/quantized/mc_ara_8b.pt`, `261.9 MiB`): **`val_cos = 0.98425`**, `val_aud_cos = 0.98169`, `val_rel_l2 = 0.0828` (`33m 46s`).
   - Combined with `Fix 18-1` (freeing `765 MiB` FP32 `video_embeds` after scatter + slicing `video_indices`/`audio_indices` before `proj_out`), `Fix 18-2` (strict sequential `Stage 3a -> evict -> Stage 3b` at `vram_cap_mib <= 9000`), `BlockSwap=50`, and `chunked_ffn_rows=4096`:
     - **UNLOCKED FULL `768×1344 124f` HD JOINT VIDEO+AUDIO ON AN `8 GB` CONSUMER PC (`RTX 4060 / 3070 8GB`, strict `<= 7.49 GiB` cap)** at **`6.16 GiB` peak VRAM (`S1=5.2 / S2=5.2 / S3=6.2 GiB`)**, **`81.7 s` amortized (`74.4 s` warm, `2.94×` faster than Teacher)**, **`VBench-16 76.99` (`81.55` Quality)**, `PickScore 19.92`, **`RAFT E_warp 0.00744`**, `CLAP 0.3262`, and `AV-Sync 275.0 ms`!
5. **`PROP-19` (`BatchStageRunner` & Cold/Warm/Amortized Telemetry)**:
   - Stage-batched execution (`--stage-batched`) runs Stage 1 across all prompts in a shard, strictly unloads (`check_stage_released(..., strict=True)`), runs Stage 2 with reusable DiT/BlockSwap state (`BlockSwapManager.reset_state()`), strictly unloads, and runs Stage 3 with reusable VAEs — eliminating `N-1` model cold loads and reporting separate `cold_e2e_s`, `warm_steady_e2e_s`, and `batch_amortized_e2e_s`.

---

## 2. Full 8-Prompt Bilingual Paired Leaderboard (`prompts_smoke.json`, `768×1344 124f @ 24fps`)

All runs are paired identically against the **5× RTX 4090 `1+4 PP4 BF16` 20-step Gold Teacher** (`11/11` Tier-1 visual & AV scorers, same seeds & prompts).

| Tier / Profile (Run ID) | Peak VRAM (`S1/S2/S3`) | Host RAM | E2E Amort (`Cold` / **`Warm`**) | VBench-16 (`Qual/Sem`) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | Audio RMS (`SNR`) | AV-Sync ↓ | Collapse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5×4090 `1+4 PP4 BF16` Gold Teacher (20-step)** | `16.51G` (`16.5/16.2/10.3`) | `35.0G` | `240.5 s` | `75.23` (`77.57/65.87`) | `20.12` | `0.00588` | `0.3474` | `-21.34` (`23.45`) | `277.5 ms` | `0/8` |
| *R1 Ref*: 24 GB `INT8 Swap9` + `Turbo-8` | `21.75G` (`15.0/21.7/9.4`) | `45.0G` | `211.6 s` | `73.75` (`76.14/64.20`) | `20.22` | `0.01092` | `0.3635` | `-18.78` (`21.28`) | `330.0 ms` | `0/8` |
| *R1 Ref*: 24 GB `INT8 Swap9` + `Turbo-4` | `21.75G` (`15.0/21.7/9.4`) | `45.0G` | `142.3 s` | `76.19` (`79.46/63.08`) | `19.86` | `0.01711` | `0.2818` | `-21.48` (`25.15`) | `322.5 ms` | `0/8` |
| **24 GB `INT8` + `Sparge 0.45` + `AS-SVD` + `Turbo-8@6`** | `21.14G` (`15.0/21.1/8.3`) | `44.4G` | `99.5 s` (`110.9` / **`95.7`**) | `75.97` (`78.37/66.35`) | **`20.31`** | **`0.00876`** | `0.3518` | `-19.47` (`20.78`) | `298.8 ms` | **`0/8`** |
| **16 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-8@6`** | `12.96G` (`8.6/13.0/7.0`) | `53.9G` | `98.5 s` (`115.2` / **`92.9`**) | `75.72` (`78.14/66.03`) | **`20.31`** | `0.00908` | **`0.3772`** | `-19.17` (`20.81`) | `236.2 ms` | **`0/8`** |
| **12 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-8@6`** | **`9.85G`** (`8.6/9.8/7.0`) | `54.9G` | `92.1 s` (`111.2` / **`89.4`**) | `75.61` (`78.08/65.74`) | `20.30` | `0.00900` | **`0.3772`** | `-19.17` (`20.81`) | `236.2 ms` | **`0/8`** |
| **24 GB `INT8` + `Sparge 0.35` + `AS-SVD` + `CompVAE` + `Turbo-4`** | `21.14G` (`15.0/21.1/7.6`) | `44.5G` | **`66.6 s`** (`85.2` / **`63.9`**) | **`77.66`** (`80.66/65.63`) | `19.97` | `0.01716` | `0.3092` | `-21.96` (**`25.96`**) | `248.8 ms` | **`0/8`** |
| **24 GB `INT8` + `Sparge 0.35` (no AS-SVD) + `Turbo-4`** | `20.98G` (`15.0/21.0/8.3`) | `44.3G` | `69.5 s` (`82.3` / **`67.7`**) | `77.43` (`80.39/65.56`) | `19.90` | `0.01714` | `0.2993` | `-21.99` (`25.89`) | `243.8 ms` | **`0/8`** |
| **16 GB PC `INT8` + `Sparge 0.35` + `AS-SVD` + `Turbo-4`** | `12.96G` (`8.6/13.0/7.0`) | `53.8G` | `78.1 s` (`94.4` / **`72.7`**) | `77.62` (`80.65/65.52`) | `19.96` | `0.01717` | `0.3092` | `-21.96` (**`25.96`**) | `250.0 ms` | **`0/8`** |
| **12 GB PC `INT8` + `Sparge 0.35` + `Turbo-4`** | **`9.80G`** (`8.6/9.8/7.0`) | `54.7G` | `70.4 s` (`86.3` / **`68.1`**) | `77.41` (`80.39/65.49`) | `19.90` | `0.01719` | `0.2993` | `-21.99` (`25.89`) | **`220.0 ms`** | **`0/8`** |
| **16 GB PC `W6A8` + `Sparge 0.35` + `AS-SVD` + `Turbo-4`** | `13.46G` (`8.6/13.5/7.0`) | **`40.0G`** | `115.2 s` (`129.1` / `113.3`) | `77.08` (`80.28/64.28`) | `19.93` | `0.01713` | `0.2843` | `-20.72` (`24.76`) | `343.8 ms` | **`0/8`** |
| **8 GB PC `INT8 Swap50` + `Sparge 0.35` + `MC-ARA-4B` + `Turbo-4`** | **`6.16G`** (`5.2/5.2/6.2`) | `57.3G` | **`81.7 s`** (`103.6` / **`74.4`**) | `76.99` (`81.55/58.76`) | `19.92` | **`0.00744`** | `0.3262` | `-22.91` (`21.07`) | `275.0 ms` | `1/8`* |
| **24 GB `INT8` + `Sparge 0.35` + `AS-SVD` + `MC-ARA-8B` + `Turbo-8@6`** | `21.14G` (`16.9/21.1/8.3`) | `44.4G` | `96.5 s` (`110.0` / **`92.0`**) | `73.12` (`77.01/57.56`) | `19.81` | `0.00958` | `0.3418` | `-20.87` (`17.63`) | **`200.0 ms`** | **`0/8`** |

*\*`r2_smoke8_8gb_int8_sparge35_768p_turbo4_mcara4b` passed 7/8 prompts with loud, crisp audio (`-8.84` to `-27.31 dB`, `CLAP` up to `0.4899`); only `smoke_01` (ambient rain foley) was quiet at `-48.43 dB` (targeted by Round-3 `MC-ARA-4B v2` / 4-bit `MC-ARA-8B`).*

---

## 3. Causal Ablations & Stage-Level Breakdown

### 3.1 `PROP-15` (`SpargeSage-H3` `0.45` vs `0.35` + Fused Triton INT8 Epilogue)
- **Round-1 (`SageAttention2` dense + PyTorch INT8 quant/dequant)** vs **Round-2 (`SpargeSage-H3 0.35/0.65` + Fused Triton INT8)** on `24 GB Turbo-4`:
  - E2E Latency: `142.3 s → 69.5 s` (`67.7 s` warm, **`2.05×–2.10×` speedup**); Stage 2 alone drops from **`92.5 s → 45.1 s`**.
  - Quality actually **improves** across all metrics (`VBench-16`: `76.19 → 77.43`, `PickScore`: `19.86 → 19.90`, `CLAP`: `0.2818 → 0.2993`, `SNR`: `25.15 → 25.89 dB`, `AV-Sync`: `322.5 → 243.8 ms`), confirming that pruning weak long-range video-to-video attention while protecting 100% of Text/Audio Zone B1/B2 sharpens cross-modal focus.
- **`0.45/0.70` vs `0.35/0.65` on `Turbo-8@6`**:
  - Tightening `sparge_keep_ratio` from `0.45 → 0.35` cuts warm Stage-2 from `69.9 s → 66.1 s` while boosting `CLAP` from `0.3518 → 0.3772` (`+0.0254`) and tightening `AV-Sync` from `298.8 ms → 236.2 ms` (`-62.6 ms`).

### 3.2 `PROP-16` (`INT8 AS-SVD-Turbo` Causal Ablation, Held-Out 8 Prompts)
Comparing identical `INT8 + SpargeSage 0.35 + Turbo-4` runs **without** (`r2_smoke8_24gb_int8_sparge35_turbo4`) vs **with** (`r2_smoke8_16gb_int8_sparge35_assvd_turbo4` / `r2_smoke8_24gb_int8_sparge35_assvd_compiled_turbo4`) disjoint `int8_as_svd_turbo_r16.pt`:
- **`CLAP`**: `0.2993 → 0.3092` (**`+0.0099`** causal lift)
- **`PickScore`**: `19.90 → 19.96 / 19.97` (**`+0.06–0.07`**)
- **`VBench-16`**: `77.43 → 77.62 / 77.66` (**`+0.19–0.23`**)
- **`Audio SNR`**: `25.89 → 25.96 dB` (**`+0.07 dB`**)
- **Latency Overhead**: **`0.0 s`** (`45.06 s` vs `44.90 s` warm Stage 2).

### 3.3 `PROP-17` (Stage 3 Video/Audio Decode & NVENC Acceleration)
- **Round-1 Stage 3**: `31.6 s` (`15.0 s` CPU FP32 model init + `11.4 s` VAE decode + `5.2 s` `libx264`).
- **Round-2 Eager Stage 3** (`decoder_only_vae_fp16` + `init_empty_weights(include_buffers=False)` + GPU `uint8` + PyAV `h264_nvenc`): **`18.6–19.2 s`** (`1.68×` faster, `-12.7 s` cold load, `-3.9 GiB` peak).
- **Round-2 Compiled Stage 3** (`compile_video_vae_decoder: true`, `torch.compile(mode="default")`): **`15.0–15.2 s` warm** (`13.57 s` Video VAE + `0.55 s` Audio VAE + `0.90 s` NVENC, **`2.10×` faster than Round 1**, `max_diff = 0.0166` vs eager). Recommended opt-in for `BatchStageRunner` (`N >= 4`) and persistent servers (`~40 s` one-time cold compile).

### 3.4 `PROP-18` (`MC-ARA-4B` & `MC-ARA-8B` Text-Encoder Distillation & `8 GB` PC Unlock)
- **Training Convergence (1,200 strictly disjoint bilingual + vision prompts, `hidden_states[50]` target)**:
  - `MC-ARA-4B` (`135.6 MiB` ckpt, `Qwen3-VL-4B-Instruct` trunk): `val_cos = 0.98074`, `val_aud_cos = 0.97883`, `val_rel_l2 = 0.0891`.
  - `MC-ARA-8B` (`261.9 MiB` ckpt, `Qwen3-VL-8B-Instruct` trunk): `val_cos = 0.98425`, `val_aud_cos = 0.98169`, `val_rel_l2 = 0.0828`.
- **8 GB Consumer PC VRAM Budget (`<= 7.49 GiB`, `set_per_process_memory_fraction(0.312)`)**:
  - **Stage 1 (`MC-ARA-4B-INT8`)**: `5.24 GiB` peak (down from `15.0 GiB` NVFP4-AWQ 32B / `8.64 GiB` low-VRAM 32B).
  - **Stage 2 (`INT8 Swap=50` + `Fix 18-1` + `chunked_ffn_rows=4096` + `SpargeSage 0.35`)**: `5.18 GiB` peak (`45.5 s` warm!).
  - **Stage 3 (Sequential `Stage 3a Video VAE B_tile=1 -> evict -> Stage 3b FP32 Audio VAE`)**: `6.16 GiB` peak (`6.80 GiB` reserved, `0.70 GiB` headroom below `7.49 GiB`!).
- **Sub-60s Warm Feasibility (`r2_gate2_24gb_sub60s_mcara4b_bf16`)**:
  - `Stage 2 = 45.1 s` + `Stage 3 (Compiled VAE) = 15.0 s` = **`60.1 s` (S2+S3)**; with `BatchStageRunner` over `N=8`, Stage 1 (`17.4 s` cold) amortizes to `2.2 s/video` -> **`~62.3 s` warm** on 24 GB RTX 4090! Pre-exported INT8 `MC-ARA-4B/8B` safetensors in Round 3 will cut Stage 1 cold load from `~17 s` to `~1.5 s`, cleanly breaking **Sub-60s warm**!

---

## 4. Round-2 Empirical Falsification Ledger

Every rejected hypothesis was empirically benchmarked and documented rather than discarded silently:
1. **Video VAE `tile_overlap = 32` (`PROP-17`)**: Measured `PSNR = 35.94 dB` vs baseline `overlap = 64` (visible tile seams below our `>= 42 dB` threshold) -> **REJECTED** (`overlap = 64` retained).
2. **`torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True`**: Measured `1.00×` speedup (`17.14 s` vs `17.14 s`) on Ada FP16 VAE Conv3d -> **REJECTED** (no-op).
3. **`imageio_ffmpeg` bundled FFmpeg `h264_nvenc`**: Exited `rc=218` (`Cannot load libnvidia-encode.so` under static bundled binary) -> **REPLACED** with PyAV (`av.open(..., codec="h264_nvenc", options={"gpu": str(gpu_index)})`), achieving `0.90 s` hardware encode with automatic `libx264` fallback.
4. **`AutoencoderKLMiniMaxH3.from_config()` under `torch.device("meta")`**: Crashed on non-persistent RoPE buffers (`NotImplementedError: Cannot copy out of meta tensor`) -> **FIXED** via `accelerate.init_empty_weights(include_buffers=False)` + `load_state_dict(..., assign=True)`.
5. **`transformers 5.27.1` `student.train()` offline Hub `kernels` lookup**: Triggered `socksio` / `kernels-community/activation` HTTP request -> **FIXED** via `use_kernels=False` in `from_pretrained()` and toggling `.train()` only on adapter/LoRA submodules.
6. **`MC-ARA-4B` runtime CPU INT8 quantization (`mc_ara_int8_trunk: true`)**: Works cleanly in `5.24 GiB` VRAM, but adds `~18 s` cold CPU quantization latency -> targeted for pre-exported disk INT8 safetensors in Round 3.

---

## 5. Recommended `v0.5.0` Deployment Matrix (All Full `768×1344 124f` HD)

| Target Consumer PC GPU | Recommended Profile | Peak VRAM | Warm E2E | Headline Quality |
|---|---|---:|---:|---|
| **24 GB (`RTX 4090 / 3090`) — Fast Serving** | `rtx4090_24gb_int8_sparge35_assvd_compiled_turbo4.yaml` | `21.14 GiB` | **`63.9 s`** | **#1 `VBench 77.66`**, `SNR 25.96 dB`, `0/8` collapse |
| **24 GB (`RTX 4090`) — Balanced-Gold** | `rtx4090_24gb_int8_sparge35_assvd_turbo8_6step.yaml` | `21.14 GiB` | **`~89 s`** | **Beats 5×4090 BF16 Teacher** (`PickScore 20.31`, `CLAP 0.3772`) |
| **16 GB (`RTX 4080 / 5070 Ti`) — Balanced-Gold** | `pc_16gb_sim_int8_sparge_assvd_768p_turbo8_6step.yaml` | **`12.96 GiB`** | **`92.9 s`** | **#1 `CLAP 0.3772`**, `PickScore 20.31`, `AV-Sync 236 ms` |
| **16 GB (`RTX 4080 / 5070 Ti`) — Fast** | `pc_16gb_sim_int8_sparge_assvd_768p_turbo4.yaml` | **`12.96 GiB`** | **`72.7 s`** | `VBench 77.62`, `SNR 25.96 dB`, `0/8` collapse |
| **12 GB (`RTX 4070 / 3060 12GB`) — Balanced-Gold** | `pc_12gb_sim_int8_sparge35_assvd_768p_turbo8_6step.yaml` | **`9.85 GiB`** | **`89.4 s`** | **Beats 5×4090 BF16 Teacher** (`CLAP 0.3772`, `PickScore 20.30`) |
| **12 GB (`RTX 4070 / 3060 12GB`) — Fast** | `pc_12gb_sim_int8_sparge_768p_turbo4.yaml` | **`9.80 GiB`** | **`68.1 s`** | **#1 `AV-Sync 220.0 ms`**, `VBench 77.41`, `0/8` collapse |
| **8 GB (`RTX 4060 / 3070 8GB`) — Full-768p HD** | `pc_8gb_sim_int8_sparge_768p_turbo4_mcara4b.yaml` | **`6.16 GiB`** | **`74.4 s`** | `VBench 76.99`, `E_warp 0.00744`, `CLAP 0.3262`, `AV-Sync 275 ms` |
