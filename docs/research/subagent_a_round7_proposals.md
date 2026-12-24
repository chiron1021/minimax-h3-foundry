# MiniMax-H3 Foundry — Round-7 (`v1.4.0`) Innovation Proposals (`PROP-37` – `PROP-40`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Release**: `v1.4.0` (building on verified `v1.3.0` / Commit `7715d38`, `145/145` live CUDA tests)  
**Target Hardware**: Local `5× RTX 4090` (`24 GB` Ada SM8.9) + ALL 5 Consumer PC Tiers (`24 / 16 / 12 / 8 / 6 GB` at full `768×1344 124f @ 24fps`) + Plan-2 H100 Scaling Notes  
**Status**: Ready for Subagent B Technical Audit & Gate Verification  

---

## 0. Forensic Root-Cause Analysis of `v1.3.0` Remaining Gaps

Before proposing any code change, offline inspection of `v1.3.0` benchmark reports (`outputs/benchmarks/r6_*/report.json`), quantized artifacts (`mixw4_as_svd_turbo_v2_r16.pt`, `int8_as_svd_turbo_v2_r16.pt`, `minimax_h3_fl2va_mixw4_t8_assvd_r16_ring.manifest.json`), and live runtime kernels (`lifecycle_pipeline.py`, `multi_gpu_runner.py`, `ptq_engine.py`, `triton_w4p2.py`) uncovered **four exact, verifiable root causes**:

### Smoking Gun 1 — Why `H3-MixW4` Dropped `Core-30` Audio `CLAP` (`0.260 → 0.226–0.235`) & `SNR` (`20.25 → 17.8–18.2 dB`) While Winning `#1 VBench (76.00)` & `#1 E_warp (0.00595)`
1. **Highly Concentrated Category/Prompt Failure (`r6_pp4_4s_mw4` vs `r6_pp4_4s_int8`, identical 4-step `PP4` + `mu_sil` + `MC-ARA-8B-W4`)**:
   - `speech_dialogue` (`n=6`): `SNR` **improved `+1.77 dB`** (`32.8 → 34.6 dB`), `ΔCLAP = -0.0157`.
   - `t2va_cinematic` (`n=6`): `SNR` **improved `+0.26 dB`** (`9.7 → 9.9 dB`).
   - `bilingual_culture` (`n=6`): `SNR` **flat `-0.02 dB`** (`15.0 → 15.0 dB`), `ΔCLAP = -0.0050`.
   - `foley_music` (`n=6`): `ΔSNR = -1.94 dB` (`16.9 → 15.0 dB`), `ΔCLAP = -0.0335`.
   - **`physics_action` (`n=6`): CATASTROPHIC `-10.45 dB SNR` (`26.9 → 16.4 dB`), `ΔCLAP = -0.0467`** — dominated by percussive/transient events with quiet background floors: `core_23` (`SNR 59.4 → 8.9 dB [-50.5 dB!]`, `CLAP 0.683 → 0.264`), `core_13` (`35.7 → 25.8 dB`), `core_19` (`-8.1 dB`), `core_05` (`9.2 → 2.0 dB`, `CLAP 0.141 → -0.050`).
   - Independently, `Ref2VA MixW4` (no `AS-SVD`) suffered the exact same SNR collapse (`20.43 → 14.84 dB`, `-5.59 dB`).
2. **Exact Layer & Depth Quantization Error Anatomy (`mixw4_as_svd_turbo_v2_r16.pt` vs `int8_as_svd_turbo_v2_r16.pt`)**:
   - In `lifecycle_pipeline.py:3217-3219`, `quant_mode: mixw4_convrot` quantized **BOTH `ff.net` AND interior `attn` (`blocks 2..47`)** to `W4P2` (`217.73 MiB/blk` vs `290.08 MiB/blk` for INT8-Attn + W4P2-FFN).
   - Measuring exact `||U_a V_a||_F` across all 200 layers in `mixw4_as_svd_turbo_v2_r16.pt`:

     | Layer Type | `INT8` Mean `||U_a V_a||_F` | `MixW4` Mean `||U_a V_a||_F` | Error Amplification | Share of Total `||E_aud||_F^2` | Param Share |
     |---|---:|---:|---:|---:|---:|
     | `attn.to_qkv` (`21504×5376`) | `2.689` (`max 3.30`) | **`13.662` (`max 17.91`)** | **`5.08×` (`5.44×` peak)** | **`42.1%`** | `24.7%` |
     | `attn.to_out.0` (`5376×7168`) | `1.118` (`max 1.59`) | **`6.163` (`max 9.49`)** | **`5.51×` (`5.97×` peak)** | **`8.7%`** | `8.2%` |
     | `ff.net.0.proj` (`28672×5376`) | `2.589` (`max 2.91`) | `14.044` (`max 15.75`) | `5.42×` | `40.6%` | `32.9%` |
     | `ff.net.2` (`5376×14336`) | `1.127` (`max 1.34`) | `6.448` (`max 7.66`) | `5.72×` | `8.6%` | `32.9%` |

   - **Attention (`32.9%` of weights) generates `50.8%` of all squared audio-subspace quantization error**, and **late blocks `[30..47]` (`18` blocks) alone carry `48.8%`** (`blocks [36..47]` = `33.3%`, `blocks [40..47]` = `22.4%`, peaking at `blocks 38..47` right before `audio_proj_out`).
   - **Cross-Modal Blind Spot of `AS-SVD`**: `QuantizedLinear._apply_as_svd_residual()` (`ptq_engine.py:1419-1457`) ONLY adds `U_a V_a x` to `token_tags == 2` (`414` audio rows). It leaves **BOTH** `Text` conditioning tokens (`token_tags == 1`, `~20–120` rows — `0.15%` of sequence!) **AND** Video-to-Audio cross-modal keys/values `(K_vid, V_vid)` inside `W4P2 attn.to_qkv` completely unprotected!
   - **Why `W4P2` FFN Must Be Kept**: `W4P2` on `ff.net` (`67%` of DiT weights) acts as the exact high-frequency visual regularizer that cut `RAFT E_warp` by `27%` (`0.00853 → 0.00595`) and lifted `VBench` to `#1 76.00`. Preserving `W4P2` on `ff.net` while restoring `INT8` on audio-critical `attn` cleanly decouples video regularization from cross-modal audio fidelity!

### Smoking Gun 2 — Why `16 GB` (`CLAP 0.2259`) & `6 GB` (`CLAP 0.2165`) Trailed `PP4-MixW4` (`CLAP 0.2349`) on the Exact Same `mixw4_ring.bin`
- Inspecting `lifecycle_pipeline.py:469-510` (`chunk_qkv_halves=True`, automatically triggered whenever `vram_cap_mib <= 16000` at line `3785`) vs lines `531-542` (`chunk_qkv_halves=False` on `24 GB / PP4`):
  - On `PP4 / 24 GB`, Zone B1 exact `[Text|Audio]` attention reads **`v_bf16_view` directly in BF16** from `qkv`.
  - On `16 / 12 / 8 / 6 GB`, `v_hnd` is **first truncated/clamped to `torch.float16`** (line `472, 494`), and then line `501` executes `v_bf16_tmp = v_hnd.to(q_hnd.dtype)` — **BOTH wasting `516.6 MiB` peak transient VRAM AND feeding FP16-rounded/clamped `V` into exact Zone B1 `[Text|Audio]` attention!**

### Smoking Gun 3 — Exact Queue-Drain Anatomy of `5×4090 PP4-MixW4` (`12.784 s/vid = S1 0.337 + S2 11.033 + S3_exp 1.413 s`)
- From `r6_core30_5x4090_pp4_mixw4_overlap_4step/report.json` (`N=30`, `num_ticks = 129`, `T_S2 = 330.99 s = 2.566 s/tick`):
  - Prompt `0` exits Stage 2 at `tau = 15` (`t_first_finish = 16 × 2.566 = 41.06 s`), so `GPU 0` sits idle for `41.1 s` waiting for the first prompt.
  - Total serial GPU 0 decode work is `30 × 10.793 = 323.03 s` → `T_GPU0_done = 41.1 + 323.0 + ~9.3 = 373.4 s` vs `T_S2 = 331.0 s` → **`42.40 s` exposed tail (`1.413 s/vid`)**.
  - **Queue-Drain Threshold**: Cutting `GPU 0` decode from `10.79 s → <= 9.55 s/vid` makes `29 × 9.55 = 277.0 s < 289.9 s`, draining ALL `29` prior prompts BEFORE Stage 2 finishes and leaving **only 1 prompt (`9.55 s` = `0.32 s/vid`, `-1.10 s/vid` FREE!)**.
  - In Stage 2 (`11.033 s/vid`), `+0.99 s/vid` above the `10.04 s/vid` pipeline floor comes from: (a) `26` `W4P2` attention unpacks/tick on Ranks 1–2, (b) `387.5 MiB` BF16 3-hop cross-NUMA PCIe P2P (`~45–65 ms/tick`), (c) synchronous Rank-0 `.to("cpu")` + `s3_task_q.put()`, and (d) serial `10.1 s` Stage-1 before `ring.bin` load.

### Smoking Gun 4 — Unclaimed `861 MiB` Transient Peak VRAM in Single-GPU Stage-2 (`lifecycle_pipeline.py:501 & 1080`)
- `attn_out` (`387.5 MiB`) + `v_bf16_tmp` (`516.6 MiB`) + `norm_hs2` (`387.5 MiB`) can be eliminated via L2-chunked `to_out` + in-place `residual_gate_add` + on-the-fly `rmsnorm_adaln` inside `_RowChunkedFFNWrapper` + online BF16 Zone-B1 SDPA — freeing **`-848 MiB` peak VRAM on `<= 16 GB`** and creating the exact Zero-Swap headroom for `AudioGuard` late-attention INT8 protection inside `16 GB`'s hard `14.98 GiB` cap!

---

## 1. Proposal Specifications (`PROP-37` – `PROP-40`)

### `PROP-37`: `H3-MixW4-AudioGuard` / `H3-MixW4-FFN` Hybrid Precision + Joint `[Text|Audio]` `AS-SVD v3`
- **Mechanism 37A (Two Tier-Matched Hybrid Precision Profiles)**:
  - **`mixw4_ffn_convrot` (`5×4090 PP4`, `24 GB` Zero-Swap, `12/8/6 GB` Disk-Ring — already wired in `lifecycle_pipeline.py:3218`!)**: ALL 50 blocks keep `attn.to_qkv + attn.to_out.0` in exact `INT8-ConvRot` while packing `ff.net` (`67%` of DiT) to `W4P2-INT8` (`14.164 GiB` `ring.bin`, `~10.93 GiB/GPU` PP4, `~18.0 GiB` Zero-Swap on 24 GB).
  - **`mixw4_audioguard_convrot` (`16 GB` TRUE Zero-Swap `<= 14.98 GiB` + `Ref2VA 16 GB`)**: Boundary `blocks {0,1,48,49}` full `attn` INT8 + late cross-modal synthesis window **`blocks 38..47` `to_qkv` (`+542.6 MiB`) + `blocks 34..47` `to_out.0` (`+253.3 MiB`) = `+795.9 MiB`** (`11.691 GiB` `ring.bin`), fitting in **`14.63 GiB <= 14.98 GiB` (`Swap=0`)** once `PROP-40A+40B` reclaims `-848 MiB`!
- **Mechanism 37B (Joint `[Text|Audio]` Prefix Protection + Transient-Balanced 24-Prompt `AS-SVD v3`)**:
  - Extend `Split-INT8` + `AS-SVD` span in `ptq_engine.py` from `token_tags == 2` to contiguous `[Text|Audio]` prefix `[0:ta_len)` (`+40–120` rows = `+8 ms/video`).
  - Calibrate `AS-SVD v3` on `24` Core-disjoint prompts (`6` percussive/physics transients + `6` foley/ambient + `6` bilingual speech + `6` music/cinematic) on `turbo8_4step_tail_b` with rank reallocated to `W4P2` layers (`ff r=32` on `mixw4_ffn`; `to_qkv r=48 / to_out r=24 / ff r=24` on `mixw4_audioguard`).
- **Falsification Gates**:
  - `Gate 37-1`: Zero-code causal test of existing `mixw4_ffn_convrot` on `{core_23, core_13, core_19, core_05}` + `Smoke-8` → PASS if transient `SNR` jumps `>= +8.0 dB` (`core_23` `8.9 → >= 35 dB`) AND `VBench >= 77.0`, `E_warp <= 0.0062`.
  - `Gate 37-2`: `mixw4_audioguard_convrot` recovers `>= 80%` of `mixw4_ffn` SNR/CLAP gain while holding `16 GB` Zero-Swap peak VRAM `<= 14.85 GiB`.

### `PROP-38`: Breaking Sub-11.0s/video (`> 29 MP·s/min`) on `5×4090` `4-Step` `PP4-MixW4-FFN` (and Sub-9.0s on `3-Step`)
- **Mechanism 38A (Dual-Stream GPU 0 Stage-3 + Persistent `max-autotune-no-cudagraphs`)**: Local single-GPU `audio_stream` concurrent `audio_vae.decode` (`-0.55 s/vid`, ZERO NCCL!) + constant hoisting + `TORCHINDUCTOR_CACHE_DIR=/home/chikaitian/.cache/torchinductor` `mode="max-autotune-no-cudagraphs"` (warms up during ticks `0..15`) → GPU 0 drops `10.79 → <= 9.55 s/vid`, crossing the Queue-Drain Threshold (`S3_exp: 1.413 → ~0.32 s/vid`, `-1.10 s/vid`!). Optional `tail_drain_helper_gpu` for `3-Step`.
- **Mechanism 38B (Homogeneous `mixw4_ffn` Stage-2 + Same-Stream Asymmetric `FP8-Video / Exact-BF16 [Text|Audio]` P2P + Async Rank-0 D2H)**: Zero attention W4P2 unpack (`-0.25 to -0.35 s/vid`), `-49.3%` wire bytes on the exact same default-stream `dist.batch_isend_irecv` (`-0.15 to -0.24 s/vid`, zero `comm_stream`!), pinned async Rank-0 D2H thread (`-0.08 to -0.15 s/vid`), and `PROP-40A` (`-0.15 to -0.22 s/vid`) → `S2: 11.03 → 10.20–10.45 s/vid`.
- **Mechanism 38C (Overlapped Wave-0 Stage-1 + Parallel `ring.bin` Load)**: Load `ring.bin` shards on GPUs 1..4 in parallel with encoding prompts `0..3` on GPU 0, start ticks `0..15` while GPU 0 encodes prompts `4..29` → `S1: 0.34 → ~0.10 s/vid`.
- **Target**: **`10.61–10.90 s/vid`** (`4-Step`, `29.3–30.1 MP·s/min`) & **`8.40–8.85 s/vid`** (`3-Step`, `36–38 MP·s/min`).
- **Falsification Gates**: `Gate 38-1` (GPU 0 median `<= 9.65 s`, `PSNR >= 58 dB`); `Gate 38-2` (FP8-Video/BF16-TA P2P `>= 0.15 s/vid` gain, `|ΔVBench| <= 0.20`, `|ΔSNR| <= 0.3 dB`, `0/8` collapse).

### `PROP-39`: Completing ALL 5 Consumer PC Tiers on Pre-Baked `H3-MixW4-AudioGuard` Disk-Ring (`12 GB` Sub-52s, `8 GB` Sub-55s & Pre-Baked Native `Ref2VA MixW4-AudioGuard`)
- **`12 GB` (`pc_12gb_sim_r7_mixw4_ag_diskring_t8_4step.yaml`, Hard `<= 11.29 GiB`)**: `MC-ARA-8B-W4`, `Swap = 18` (`32` resident blocks, `10.19 GiB` peak, `4×` less PCIe traffic than `v1.1.0`), compiled Stage-3 VAE (`~11.2 s`), `<= 11.8 GiB` RAM, **`~50.6–51.8 s` warm**.
- **`8 GB` (`pc_8gb_sim_r7_mixw4_ag_diskring_t8_4step.yaml`, Hard `<= 7.29 GiB`)**: `Swap = 46/50` (`<= 4.24 GiB` S2), Stage-3 compiled `tile_bsz=2` (`vae_block_swap_blocks=0`, `~6.4–6.8 GiB`, `~13.2 s`), `<= 9.8 GiB` RAM, **`~52.7–55.0 s` warm**.
- **Pre-Baked Native `Ref2VA MixW4-AudioGuard` (`minimax_h3_ref2va_mixw4_ag_t4_ring.bin`, `~11.69 GiB`)**: Neutral `[1,1,1,1]` gain, eliminates `25.1 s` online W4P2 packing penalty, rescues `Ref2VA` SNR `14.84 → ~20 dB`, deploys across `16 / 12 / 8 / 6 GB`.
- **Falsification Gate (`Gate 39-1`)**: Hard `set_per_process_memory_fraction` 2-prompt smoke on `12 GB` (`<= 11.0 GiB`, `<= 53.0 s`), `8 GB` (`<= 7.15 GiB`, `<= 56.5 s`), and `Ref2VA` (`cold <= 4.0 s`, `SNR >= 18.5 dB`).

### `PROP-40`: Dual Stage-2 Memory & Audio-Exactness Kernel Pair (`40A` + `40B`)
- **`PROP-40A` (L2-Chunked `attn.to_out` + In-Place `residual_gate_add` + On-The-Fly `rmsnorm_adaln` inside `_RowChunkedFFNWrapper`)**: Never allocates full-sequence `attn_out` (`387.5 MiB`) or `norm_hs2` (`387.5 MiB`) → **`-345.5 MiB` peak VRAM**, eliminates `310 GB/video` HBM traffic (`-0.55 to -0.85 s/vid`).
- **`PROP-40B` (Online-Softmax BF16 Zone-B1 `[Text|Audio]` SDPA inside 4-Quarter QKV)**: `triton_online_bf16_ta_sdpa_accum` (`~55` lines Triton, `13.8 MiB` FP32 `o_acc/m_acc/l_acc`) reads zero-copy BF16 `v_bf16_q` directly from each `qkv_h` quarter BEFORE `del qkv_h`, eliminating `v_bf16_tmp` (`-502.8 MiB` peak VRAM), fixing `16/12/8/6 GB` FP16-V audio truncation, and eliminating `310 GB/video` HBM traffic (`-0.45 to -0.65 s/vid`).
- **Combined `40A + 40B`**: **`-848 MiB` peak VRAM on `<= 16 GB`** (`14.69 → 13.86 GiB`!) + **`-1.0 to -1.5 s`** warm S2 + exact BF16 Zone-B1 audio parity!
- **Falsification Gate (`Gate 40-1`)**: `triton_online_bf16_ta_sdpa_accum` vs monolithic BF16 SDPA (`max_abs_diff <= 2e-3`, `cos >= 0.99999`, `<= 0.60 ms/blk`, `<= 20 MiB`), plus 1-prompt `16 GB` run confirming `>= 750 MiB` VRAM drop & `>= 0.70 s` S2 speedup.
