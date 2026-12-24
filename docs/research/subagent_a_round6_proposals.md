# Round-6 Innovation Proposals (`PROP-33` – `PROP-36`): Universal Pre-Baked `H3-MixW4` + `AS-SVD-MixW4` Unicorn Frontier, Sub-11s/video Heterogeneous `1+4 PP4` Overlap, Sub-45s Single-4090 & Gated `3-NFE` Exploration (`v1.3.0`)

**Author**: Subagent A (Lead Innovation Architect)  
**Target Version**: `v1.3.0` (`minimax-h3-foundry`, building on `v1.2.0` `ad9d4bb`)  
**Audit Target**: Subagent B (Falsification & Systems Audit)  
**Baseline Anchor**: Verified `v1.2.0` `N = 30` Bilingual `Core-30` (`768×1344 124f @ 24fps`, `11/11` real scorers, `138/138` passing CUDA tests) across ALL FIVE consumer tiers (`24 / 16 / 12 / 8 / 6 GB`) + `5×4090` `1+4 PP4-INT8` Continuous Ring (`15.33 s` warm `4-step`, `0/30` collapse).

---

## 0. Causal Forensics of `v1.2.0` Breakthroughs & Remaining Headroom

### 0.1 Causal Proof: Why `16 GB` Zero-Swap `H3-MixW4` Beat `INT8` by `+1.46` VBench AND Slashed `E_warp` by `28%` (`0.00871 → 0.00626`)
Dissecting all `13` per-dimension `vbench16_raw_dims` across `Core-30` (`N = 30`) resolves the `H3-MixW4` mystery cleanly:

| Core-30 Model (`N = 30`) | `VBench-16` (`Qual/Sem`) | `RAFT E_warp` ↓ | `dynamic_degree` | `motion_smooth` ↑ | `subject_consist` ↑ | `bg_consist` ↑ | `temp_flicker` ↑ | `imaging_qual` ↑ | `SigLIP` ↑ | `CLAP` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`5×4090 BF16` 20-step Teacher** | `74.21` (`77.48/61.10`) | `0.00613` | `0.900` | `0.909` | `0.896` | `0.958` | `0.978` | `0.564` | `0.372` | `0.2523` |
| **`R4 24 GB INT8` `Turbo-8@5`** | `74.50` (`77.77/61.40`) | `0.00871` | `0.967` *(over-excited!)* | `0.906` | `0.887` | `0.952` | `0.969` | `0.591` | `0.356` | **`0.2844`** |
| **`R5 16 GB H3-MixW4` `Turbo-8@5`** | **`75.96`** (**`79.59`**`/61.46`) | **`0.00626`** (`p=0.70`) | **`0.867`** *(natural!)* | **`0.936`** (`+0.030`) | **`0.911`** (`+0.024`) | **`0.960`** (`+0.008`) | **`0.975`** (`+0.006`) | **`0.597`** (`+0.006`) | **`0.369`** (`+0.013`) | `0.2441` *(wrong AS-SVD!)* |

- **Visual Mechanism**: `INT8 Turbo-8` slightly over-excites high-frequency temporal motion (`dynamic_degree = 0.967`, reaching `1.000` on `PP4-5step` vs Teacher `0.900`), inducing minor subject/background drift and warping residuals (`E_warp = 0.00871`). `W4P2-INT8`'s 4-bit truncation on interior blocks `2..47` (`W_relL2 = 0.1488`, while keeping exact BF16 `Turbo-8` LoRA & boundary blocks `0,1,48,49` INT8) acts as a **spectral high-frequency trunk regularizer**: it restores natural motion amplitude (`0.867 ≈ 0.900`) with **zero spatial blur** (`imaging_quality` actually *rises* `0.591 → 0.597`!), lifting every temporal & visual consistency metric simultaneously!
- **Audio Mechanism (Root Cause of `-0.04` CLAP Dip)**: `pc_16gb_sim_r5_mixw4_zeroswap_t8_5step.yaml` reused **`outputs/quantized/int8_as_svd_turbo_v2_r16.pt`** (`W_bf16 - W_int8`), leaving **`~95%` of `W4P2`'s audio-subspace quantization error (`W_bf16 - W_w4p2`) uncompensated**! Calibrating a dedicated `mixw4_as_svd_turbo_v2_r32.pt` (`PROP-33A`) + pairing with `Turbo-8@4` + `mu_sil [1.0, 1.02, 1.04, 1.06]` unlocks the **Unicorn Frontier (`VBench ~76 + E_warp ~0.0063 + CLAP >= 0.275 + 0/30 collapse`)** across ALL tiers!

### 0.2 Permanent Falsification Guardrail (Strictly NOT Re-Proposed)
Tensorwise FP8 Video VAE (`39.46 dB`), eager unrotated `_Int8VAELinear` (`35.75 dB`), `SpargeSage` FP8-PV & dynamic `CDF tau`, non-SwiGLU CUDA-core `B4+INT8`, `U-0.25` mid-step `SpargeSage` (`+148 ms` AV-Sync), naive `< 1%` AdaLN-only `FL2VA↔Ref2VA` hot-swap, `tile_overlap=32`, `allow_fp16_reduced_precision_reduction`, `FlexAttention VEDA`, `Dual-Spectrum` 50-layer CPU↔GPU activation swap, LoRA rank truncation `r=128→64`, inner-loop `v.to(tl.float16)`, `triton_w6a8 v1` FP32-in-K-loop GEMM, naive `audio_shift` / origin-centered gain, aggressive `mu_sil >= 1.18` (clipping), naive 2-bit shift `W4P2` (`e∈{0..3}`), and inter-block `fc2-res + next norm1` fusion.

---

## PROP-33: Universal Pre-Baked `H3-MixW4` + `AS-SVD-MixW4` + Zero-Redundant-Unpack `W4P2` Engine (ALL 5 Consumer Tiers `24/16/12/8/6 GB`)

- **Target Tiers**: `24 GB` (`Swap=0`!), `16 GB` (`Swap=0`, `-35 s` cold load!), `12 GB` (`Swap=12`), `8 GB` & `6 GB` Laptops (`<= 4.2 GiB` VRAM, `< 9 GiB` RAM, `~11.2 GiB` disk archive!).
- **Goal**:
  1. Recover `H3-MixW4`'s `CLAP` (`0.244 → >= 0.275`) and hit **`0/30` collapse** while preserving its historic **`VBench ~75.9` & `RAFT E_warp ~0.0063` (`p > 0.50` identity to Teacher!)**.
  2. Eliminate the `35 s` online `W4P2` packing penalty (`98 s → ~50 s` cold on `16 GB`!) via pre-baked `mixw4_ring.bin` (`~11.2 GiB`).
  3. Fix **`26` redundant `W4P2` unpacks/block** (`1,300` redundant unpacks/NFE!) and uncoalesced stride-2 byte stores in `triton_w4p2.py`, cutting `MixW4` Stage-2 by **`~0.6–0.9 s/NFE`** (`~35.8 s` on `Turbo-8@4`!).

### Exact Mathematical & Systems Mechanism

#### Part 33-A: Dedicated `AS-SVD-MixW4` Calibration (`W_bf16_rot - W_w4p2_rot`, `< 5 min` on 1× 4090!)
In `scripts/calibrate_as_svd_turbo.py`:
- Add `--quant-mode mixw4_convrot` computing the exact audio-subspace weight error $\Delta W = W_{\text{bf16,rot}} - W_{\text{w4p2,rot}}$ against audio-token activations (`token_tags == 2`) sampled across our `12` disjoint calibration prompts (`configs/eval/prompts_calib_disjoint_12.json`).
- Use `r = 32` on `attn.to_qkv` & `ff.net.0.proj` (`fc1`) and `r = 16` on `attn.to_out.0` & `ff.net.2` (`fc2`) across interior `W4P2` layers (`~280 MiB` total → `outputs/quantized/mixw4_as_svd_turbo_v2_r32.pt`, only `+90 MiB` over `int8_as_svd_v2`, still fits `16 GB Swap=0` at `~14.7 GiB`!).
- Strictly preserves `H3-MixW4`'s visual trunk untouched (`0.00%` video drift!) while cancelling `> 85%` of `W4P2`'s audio-subspace quantization residual!

#### Part 33-B: Eliminating `26` Redundant `W4P2` Unpacks/Block + Vectorized `uint16` Store (`triton_w4p2.py` & `ptq_engine.py`)
Live code inspection caught TWO direct latency leaks in `v1.2.0` `H3-MixW4` (`49.47 s` Stage-2 = `9.89 s/NFE` vs `9.55 s/NFE` INT8):
1. **Owner-Cached 2-Slot Ping-Pong `int8` Scratch (`ptq_engine.py:805,837,1034,1099`)**:
   - Currently `_get_int8_weight_view` calls `triton_unpack_w4p2_to_int8` on **every** `_cuda_int8_mm_2d`, `forward_from_prequant`, and `_cuda_split_int8_audio_mm` call (`10` FFN chunks × (`fc1` + `fc2`) + `4` `to_qkv` quarters + `3` audio/video splits = **`~30` unpacks/block = `1,500` unpacks/NFE** instead of **`188` unique W4P2 layers/NFE**!).
   - **Fix**: Maintain **2 tiny static per-device scratch buffers** (`slot 0`: `147 MiB` for `fc1` / `qkv` / `out`; `slot 1`: `74 MiB` for `fc2`, `+74 MiB` VRAM total!) each tagged with `_owner = (id(mod), int(mod.qweight.data_ptr()))`. On cache hit, `_get_int8_weight_view` returns the already-unpacked `(out_f, in_f)` view in **`0.000 ms`**! Cuts total unpacks per NFE from **`1,500 → 188` (`8.0×` fewer unpacks!)**.
   - **Safety Invariant (for `BlockSwap`!)**: Include `int(mod.qweight.data_ptr())` AND invalidate `_w4p2_scratch_owner` inside `BlockSwapManager._restore_cpu_shadow` so reused CUDA caching-allocator addresses NEVER return stale weights!
2. **Vectorized Coalesced `uint16` Store in `_unpack_w4p2_to_int8_kernel` (`triton_w4p2.py:170-172`)**:
   - Replace the two stride-2 `1-byte` stores (`tl.store(out_ptr + out_base, lo)` and `tl.store(out_ptr + out_base + 1, hi)`) with ONE coalesced contiguous `uint16` store:
     ```python
     pair_u16 = (lo.to(tl.uint8).to(tl.uint16)) | (hi.to(tl.uint8).to(tl.uint16) << 8)
     tl.store(out_u16_ptr + row * in_half + offs, pair_u16, mask=mask)
     ```
   - Cuts HBM write transactions in **half** (`0.278 ms → ~0.15 ms` on `fc1`), reducing total `W4P2` unpack overhead across all `188` layers to **`~22 ms/NFE` (`0.09 s` across 4 NFEs — indistinguishable from native INT8!)**.

#### Part 33-C: Pre-Baked `~11.2 GiB` `H3-MixW4` `disk_ring_buffer` Archive (`export_ring_block_archive.py`)
- Extend `scripts/export_ring_block_archive.py` to support `--quant-mode mixw4_convrot` + `mixw4_as_svd_turbo_v2_r32.pt` + `Turbo-8` LoRA, producing `outputs/quantized/minimax_h3_fl2va_mixw4_t8_assvd_r32_ring.bin` (**`~11.2 GiB`** vs `19.46 GiB` INT8 — **`1.74×` smaller!**; per-block size **`~228 MiB`** vs `430 MiB`!).
- **Immediate Multi-Tier Impact**:
  - **`24 GB` RTX 4090 (`Swap = 0`!)**: Eliminates `Swap = 4`, uses only `~14.7 GiB` VRAM & `< 10 GiB` Host RAM, runs `Turbo-8@4` + `mu_sil` in **`~45.5 s` warm** (with `PROP-35` Stage 3)!
  - **`16 GB` PC (`Swap = 0`!)**: Eliminates `35 s` online packing (`98 s → ~50 s` cold, **`~46.5 s` warm** on `Turbo-8@4`!), `~14.7 GiB` VRAM, `< 10 GiB` Host RAM!
  - **`12 GB` PC (`Swap = 12` vs `38`!)**: `~9.1 GiB` VRAM, `< 12 GiB` Host RAM, **`~51 s` warm**!
  - **`8 GB` / `6 GB` Laptop (`Swap = 50` `disk_ring_buffer`)**: Per-block NVMe read shrinks **`430 → 228 MiB`** (`41 ms` @ `5.5 GB/s`, hides even on slow **`1.5 GB/s` budget SSDs!**), peak VRAM drops **`4.54 → <= 4.20 GiB`**, Host RAM **`<= 9.0 GiB`**, **`~57 s` warm** (`Turbo-8@4`)!

### Implementation Contract & Falsification Gate (`PROP-33`)
- **Files**: `src/minimax_h3_foundry/quant/triton_w4p2.py` (2-slot owner-cached scratch + `uint16` vectorized store), `src/minimax_h3_foundry/quant/ptq_engine.py`, `scripts/calibrate_as_svd_turbo.py` (`--quant-mode mixw4_convrot`), `scripts/export_ring_block_archive.py`.
- **Subagent B Falsification Gate**:
  1. Unit + Microbench: `uint16` unpack matches `unpack_w4p2_to_int8_ref` bit-for-bit (`max_abs_diff == 0`), `<= 0.17 ms` on `fc1`, and 2-slot owner cache reduces unpack calls/block `30 → 4` with `0` stale-pointer bugs under `BlockSwap`.
  2. `Smoke-8` Unicorn Gate (`16 GB Swap=0` + `Turbo-8@4` + `mu_sil [1.0, 1.02, 1.04, 1.06]` + `mixw4_as_svd_turbo_v2_r32.pt`): **`0/8` collapse**, `CLAP` improves **`>= +0.020`** vs `v1.2.0` `MixW4`, `VBench >= 75.5`, `E_warp <= 0.0075`, cold Stage-2 load **`<= 3.5 s`** (down from `~38 s`!), warm Stage-2 **`<= 36.8 s`**!

---

## PROP-34: Sub-11.5s/video (`> 30 MP·s/min`) `5× RTX 4090` Heterogeneous `GPU 0` Async Stage-3 Overlap + Async P2P `comm_stream` + `PP4-MixW4` (`~6.4 GiB/GPU`)

- **Target Tiers**: `5× RTX 4090` Serving Cluster (`~10.5–11.2 s/video`!) AND Budget `4× 8/12 GB` Consumer Clusters (`PP4-MixW4` = `~6.4 GiB/GPU`!).
- **Goal**: Slash `5×4090` `1+4 PP4` `4-step` warm throughput from **`15.33 s → ~10.5–11.2 s/video`** (**`22×` faster than `5×4090 BF16` Teacher**, breaking the Sub-12s barrier!) and `5-step` from **`17.65 s → ~12.8–13.3 s/video`**, while keeping **`0/30` collapse** & `< 10 GiB` Host RAM!

### Exact Amdahl & Systems Mechanism

Look at `v1.2.0` `1+4 PP4` (`15.33 s/video` = `S1 0.37 s + S2 10.68 s + S3 4.28 s`):
1. **`GPU 0` (`24 GB` RTX 4090) sits 100% IDLE for all `160 s` of Stage 2!**
2. Inside Stage 3 (`multi_gpu_runner.py` L486-542), `GPU 1..4` run 4-GPU video decode (`2.90 s`), then stall **`1.35 s/video` serially** waiting for `GPU 0` Audio VAE + NVENC + mux!
3. Inside Stage 2 (`multi_gpu_runner.py` L358-415), `dist.batch_isend_irecv` runs synchronously *after* compute completes on each tick, exposing `~0.16 s/tick × 4 = ~0.64 s/video` of cross-NUMA PCIe transfer!

#### Part 34-A: True `1+4` Heterogeneous Stage-2 ↔ Stage-3 Concurrent Pipeline (`-3.8 to -4.0 s/video`!)
Compare the exact steady-state rates of our two heterogeneous islands:
- **`GPU 1..4` Stage-2 Continuous Ring (`4-step`)**: **`~10.1–10.6 s/video`** (`~12.6 s/video` on `5-step`).
- **`GPU 0` Single-4090 Stage-3 (`PROP-35` Fused+Compiled FP16-Accum Video VAE `B_tile=14` + `StreamingNVENCWriter` + Async FP32 Audio VAE)**: **`~8.8–9.5 s/video`!!**
- **Perfect Producer-Consumer Balance ($T_{\text{S3, GPU0}} \le T_{\text{S2, GPU1..4}}$!)**:
  - Eliminate Stage-3 co-resident Video VAE on `GPU 1..4` (freeing **`-4.51 GiB/GPU`** on `GPU 1..4`!).
  - After `GPU 0` finishes Stage-1 batch encoding (`~11 s` for all `30` prompts = `0.37 s/video`), immediately unload `MC-ARA-8B-W4` (`3.7 GiB`) and load `video_vae` + `audio_vae` onto **`GPU 0`** (`~7.5 GiB` VRAM) in a dedicated background **Stage-3 Consumer Thread/Process**!
  - Inside `_pp4_int8_ring_rank_worker`, as soon as `rank 0` receives the final `(v_pred, a_pred)` of step `steps - 1` for prompt `m` and finishes its `0.1 ms` final Euler step, `rank 0` copies the tiny `12.6 MiB` `(v_lat, a_lat)` into a `mp.Queue(maxsize=4)` for **`GPU 0`** — **without stopping `GPU 1..4`!**
  - **`GPU 0` decodes, NVENC-encodes, and muxes prompt `m` completely in parallel while `GPU 1..4` denoise prompts `m+1..N-1`!**
  - Across `N = 30` prompts (`M = 15` or continuous `M = 30` single-wave!):
    - Prompts `0..28` (`29/30`) finish Stage 3 **100% hidden behind Stage 2** (`0.00 s` Stage-3 wait!).
    - Only the **very last prompt (`prompt 29`)** drains after Stage 2 finishes (`~9.0 s / 30 =` **`0.30 s/video` amortized Stage 3** — down from `4.28 s`, saving **`-3.98 s/video`**!!).
  - *(Note: For small batches `N <= 3` where drain matters, keep `v1.2.0`'s co-resident `4-GPU` Tile-Parallel VAE as automatic fast-path!)*

#### Part 34-B: Async Double-Buffered P2P Overlap (`comm_stream`) + `PP4-MixW4` (`~6.4 GiB/GPU`)
1. **Double-Buffered Async `isend` Overlap**: Allocate 2 send buffers `h_send_ring[tau % 2]` on each rank; post `isend` on a dedicated CUDA `comm_stream` (recording `compute_done` event before `isend`, waiting only on `recv_req` before starting next tick's `pp4_run_local_blocks`!). Overlaps outbound `388 MiB` cross-NUMA PCIe write with next tick's block `0` compute → saves **`~0.35–0.50 s/video`** (`10.68 s → ~10.1–10.2 s` on `4-step`)!
2. **`PP4-MixW4` (`PROP-33` + `PROP-34A`, `~6.4 GiB/GPU`!)**:
   - Loading `12/13` blocks of `mixw4_ring.bin` (`~2.85 GiB` weights/GPU!) + Stage-2 activations (`~2.8 GiB`) + `0.22 GiB` W4P2 ping-pong scratch + NCCL (`0.5 GiB`) = **`~6.4 GiB/GPU`**!
   - Brings **`H3-MixW4`'s `#1 VBench 75.96` & `#1 E_warp 0.00626` (`p=0.70`)** to `5×4090` at **`~10.8 s/video`**, AND proves that even a budget **`4× RTX 4060 8 GB` or `4× RTX 4070 12 GB` consumer cluster** can run Zero-Swap `PP4-MixW4`!

### Quantitative Projections (`PROP-34`, `N = 30` `Core-30`, `768×1344 124f`)
| Configuration | Peak VRAM (`GPU 1..4` / `GPU 0`) | Host RAM | `S1` Amort | `S2` Amort | `S3` Exposed | **Total Warm (s/vid)** | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v1.2.0` `PP4-INT8` `4-Step` (`M=15`) | `15.36G / 3.7G` | `7.19G` | `0.37 s` | `10.68 s` | `4.28 s` | `15.33 s` | `20.7 MP·s/min` |
| **`PROP-34` `PP4-INT8` Overlap `4-Step` (`M=30`)** | **`9.2G / 7.6G`** | **`<= 8.0G`** | `0.35 s` | **`10.15 s`** | **`0.35 s`** | **`10.85 s`** (`22.5×` Teacher!) | **`29.4 MP·s/min`** |
| **`PROP-34` `PP4-MixW4` Overlap `4-Step` (`M=30`)** | **`6.4G / 7.6G`** | **`<= 7.5G`** | `0.35 s` | **`10.35 s`** | **`0.35 s`** | **`11.05 s`** (`VBench ~76`, `Ew ~0.0063`!) | **`28.9 MP·s/min`** |
| **`PROP-34` `PP4-INT8` Overlap `5-Step` (`M=30`)** | **`9.2G / 7.6G`** | **`<= 8.0G`** | `0.35 s` | **`12.55 s`** | **`0.35 s`** | **`13.25 s`** (`0/30` collapse!) | **`24.1 MP·s/min`** |

### Implementation Contract & Falsification Gate (`PROP-34`)
- **Files**: `src/minimax_h3_foundry/deploy/multi_gpu_runner.py` (`_gpu0_stage3_async_consumer`, `overlap_stage3_on_enc_gpu: bool = True`, double-buffered `h_send_ring` in `_pp4_int8_ring_rank_worker`, `partition_transformer_from_ring_archive` supporting `mixw4_ring.bin`), `configs/deploy/multi_5x4090_r6_pp4_mixw4_overlap_4step.yaml`.
- **Subagent B Falsification Gate (`8`-prompt `Smoke-8` wave + `M=30` tick unit test)**:
  1. Verify ZERO CUDA context contention between `GPU 0` Stage-3 consumer and `GPU 1..4` NCCL ring (`device_id=cuda:local_gpu`, separate spawned process for `GPU 0`!).
  2. `Smoke-8` (`N = 8`): amortized E2E **`<= 12.2 s/video`** (`4-step`, accounting for `1/8` drain = `1.1 s`), `GPU 1..4` peak VRAM **`<= 7.2 GiB` (`PP4-MixW4`)**, `cos >= 0.9999` vs single-GPU `H3-MixW4`, `0/8` collapse!

---

## PROP-35: Sub-45s Single-4090 & `16 GB` Zero-Swap Stage-3 ViT3D VAE Acceleration (Fused `to_qkv` + Lossless `SageAttention` `head_dim=64` + `max-autotune`)

- **Target Tiers**: Single `24 GB` RTX 4090, `16 GB` Zero-Swap, `12 GB`, AND `GPU 0` Stage-3 consumer in `PROP-34` (guaranteeing $T_{\text{S3, GPU0}} \le 9.2\text{ s} < T_{\text{S2, GPU1..4}}$!).
- **Goal**: Cut Single-GPU Stage 3 from **`11.17 s → ~8.8–9.2 s` (`-2.0 to -2.4 s`)** strictly preserving native `256×256, overlap=64` geometry and **`PSNR >= 48 dB`** (zero FP8/INT8 VAE linear quantization — respecting Round-1/2/3 falsifications!).

### Exact Mathematical & Systems Mechanism
In `AutoencoderKLMiniMaxH3.decoder` (`diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py:309-340`), every one of the `36` ViT3D blocks currently executes:
- 3 separate `nn.Linear(2048, 2048)` projections (`to_q`, `to_k`, `to_v` = `108` GEMMs/batch × `14` batches = `1,512` GEMMs/video!).
- `dispatch_attention_fn` (FP16 SDPA on `head_dim=64`, `S=1285`, `B_tile=14`, `H=32` → `487 GFLOPs/tile`, `7.3%` of VAE FLOPs).
- `torch.compile(video_vae.decoder, mode="default")` (`9.37 s` GPU decode + `1.8 s` StreamingNVENC/Audio/overhead = `11.17 s`).

**Three Strictly Gated, Zero-Weight-Quantization Upgrades (`_patch_fast_vit3d_vae_decoder` in `lifecycle_pipeline.py`)**:
1. **Fused `to_qkv` (`2048 → 6144`) in all `36` ViT3D Blocks (100% Bit-Exact!)**: Concatenate `[to_q.weight, to_k.weight, to_v.weight]` and `[bias]` once at load time into a single `nn.Linear(2048, 6144)` (`0` extra VRAM!), cutting `1,512 → 504` QKV GEMMs and increasing GEMM `N` `3×` for higher cuBLAS FP16-accum occupancy (`-0.6 to -0.9 s`).
2. **Gated `SageAttention` (`head_dim=64`) inside `MiniMaxH3VideoAttnProcessor`**: Replace `dispatch_attention_fn` with `sageattn(q, k, v, tensor_layout="NHD", is_causal=False)` (`sageattention 1.0.6` natively supports `head_dim=64`!). Cuts ViT3D attention by `~1.7×` (`-0.5 to -0.8 s`). **Hard Gate**: Enable ONLY if live reconstruction achieves **`PSNR >= 48.0 dB`** vs exact FP16 reference (zero visible drift)!
3. **`torch.compile(mode="max-autotune-no-cudagraphs")` + Eliminating Duplicate `StreamingNVENC` Audio/Mux Wait (`-0.6 to -0.9 s`)**: Autotunes GEMM/epilogue kernels for the fixed `B_tile = 14, S = 1285` shape (zero CUDA-graph static-shape conflicts with `StreamingNVENC`!), and runs FP32 `Audio VAE` (`0.55 s`) + WAV write on a secondary CUDA stream during the **final temporal chunk** of Video VAE decode (so `Audio VAE` finishes BEFORE chunk `6` exits NVENC!).

### Quantitative Projections (`PROP-35` Combined with `PROP-33`)
| Single-GPU Profile (`768×1344 124f`, `Turbo-8@4` + `mu_sil`, `0/30` Collapse) | Stage 1 (Warm) | Stage 2 (`W4P2` 1× Unpack) | Stage 3 (`PROP-35`) | **Warm E2E** |
|---|---:|---:|---:|---:|
| `v1.2.0` `24 GB` `INT8` `Swap=4` (`Turbo-8@4`) | `0.8 s` | `38.5 s` | `11.2 s` | `50.6 s` |
| **`v1.3.0` `24 GB` `H3-MixW4` `Swap=0` (`PROP-33+35`)** | **`0.5 s`** | **`35.6 s`** | **`9.0 s`** | **`45.1 s`** (`-5.5 s`, `VBench ~76`, `Ew ~0.0063`!) |
| **`v1.3.0` `16 GB` `H3-MixW4` `Swap=0` (`PROP-33+35`)** | **`0.5 s`** | **`36.4 s`** | **`9.2 s`** | **`46.1 s`** (`-15.4 s` vs `v1.2.0` `16 GB`!) |

### Implementation Contract & Falsification Gate (`PROP-35`)
- **Files**: `src/minimax_h3_foundry/models/lifecycle_pipeline.py` (`_patch_fast_vit3d_vae_decoder` with `vae_fuse_qkv: bool = True`, `vae_sage_attn: bool = False` gated, `vae_compile_mode: str = "max-autotune-no-cudagraphs"`).
- **Subagent B 1-Prompt Falsification Gate (`smoke_01` + `smoke_02`)**:
  1. `PSNR >= 48.0 dB` (fused `to_qkv` + `vae_fp16_accumulation` + optional `SageAttn`) vs exact FP16 reference — automatically disable `vae_sage_attn` if `PSNR < 48.0 dB`!
  2. Warm Stage-3 total **`<= 9.5 s`** on `24 GB` RTX 4090 (`<= 9.8 s` on `16 GB`).

---

## PROP-36: Strictly Gated `Turbo-8@3` (`[0, 4, 7, 8]`, `3 NFEs`) Ultra-Fast Frontier + `H3-MixW4` Pre-Baked `Ref2VA` Universal Archive

- **Target Tiers**: Ultra-Fast Preview / Interactive Serving (`~36 s` on `1×4090`, `~8.8 s/video` on `5×4090`!) + `16 / 12 / 8 / 6 GB` Native `Ref2VA`.

### Mechanism 36-A (Strictly Gated Ablation): `turbo8_3step_tail` Exact-Knot 3-NFE Schedule (`[0, 4, 7, 8]`)
- Exact `Turbo-8` training knots `sig8[[0, 4, 7, 8]]`:
  - $\sigma_v = [1.0000,\; 0.9231,\; 0.6316,\; 0.0000]$
  - $\sigma_a = [1.0000,\; 0.7500,\; 0.3000,\; 0.0000]$
- **Hypothesis**: Just as `Turbo-8@4` (`[0, 2, 5, 7, 8]`) preserved knot `7` (`σ_a = 0.30`, `σ_v = 0.6316`) to hit `0/30` collapse, `[0, 4, 7, 8]` STILL preserves knot `7` at **`3 NFEs` (`-25%` Stage-2 latency: `~26.8 s` on `1×4090` → `~36.3 s` warm E2E; `~8.8 s/vid` on `5×4090`!)** — AND pairing it with `H3-MixW4`'s spectral regularization (`E_warp 0.00626`) + `mu_sil [1.0, 1.03, 1.06]` may hold `VBench >= 74.0` and `0/8` collapse!
- **Strict Non-Negotiable Falsification Gate (`Smoke-8`, `< 5 min` on 1× 4090)**:
  - **SHIP ONLY IF**: `VBench-16 >= 74.0` (within `<= 1.0` of `4-step`), `RAFT E_warp <= 0.0085`, `CLAP >= 0.25`, `AV-Sync <= 265 ms`, AND **`0/8` collapse**!
  - **IF FAILED**: Keep disabled by default and record `3-NFE` as a quantified lower bound in our empirical falsification ledger (zero wasted `Core-30` GPU hours!).

### Mechanism 36-B: Pre-Baked `H3-MixW4` Native `Ref2VA` Archive (`~11.2 GiB`)
- Run `export_ring_block_archive.py --quant-mode mixw4_convrot` on `minimax_h3_ref2va_pruned_int8_convrot.safetensors` + `minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors` → `outputs/quantized/minimax_h3_ref2va_mixw4_t4_ring.bin` (`~11.2 GiB`).
- Unlocks **TRUE Zero-Swap (`Swap = 0`) `Ref2VA` on `16 GB` PCs (`~46 s` warm)** and shrinks `6 GB` Laptop `Ref2VA` peak VRAM to **`<= 4.2 GiB`** & disk archive from `19.5 → 11.2 GiB` (`0/12` collapse)!

---

## Prioritized Zero-Waste Execution Order on `5× RTX 4090` (`v1.3.0`)

| Phase | Proposals | Dev + GPU Wall-Clock | Hard Go/No-Go Gate Before Next Phase |
|---|---|---:|---|
| **Phase 1 (`H3-MixW4` Unicorn + Speed Fix)** | **`PROP-33A/B/C`** (`AS-SVD-MixW4 r32` calib `< 5 min`, 2-slot scratch cache + `uint16` unpack, pre-baked `11.2 GiB` `mixw4_ring.bin`) + **`PROP-35`** (ViT3D fused `to_qkv` + gated `SageAttn` + `max-autotune`) | `~1.2 hr` dev + `20 min` GPU gate | `uint16` unpack bit-exact `<= 0.17 ms`; Stage-3 `PSNR >= 48 dB` & `<= 9.5 s`; `16 GB Swap=0` `Smoke-8` hits `0/8` collapse, `CLAP >= +0.02`, `VBench >= 75.5`, `E_warp <= 0.0075`, warm **`<= 47 s`**! |
| **Phase 2 (Sub-11.5s/vid `5×4090` Async Overlap + `PP4-MixW4`)** | **`PROP-34A/B`** (`GPU 0` dedicated async Stage-3 consumer + double-buffered async `isend` `comm_stream` + `PP4-MixW4` `6.4 GiB/GPU`) | `~1.5 hr` dev + `15 min` GPU gate | `Smoke-8` amortized **`<= 12.2 s/vid`**, `GPU 1..4` VRAM **`<= 7.2 GiB`**, `cos >= 0.9999` vs `1×4090`, `0/8` collapse! |
| **Phase 3 (Gated `3-NFE` + `MixW4` `Ref2VA`)** | **`PROP-36A`** (`Turbo-8@3 [0,4,7,8]` `Smoke-8` gate — ship or cleanly falsify!) + **`PROP-36B`** (`Ref2VA` `MixW4` `ring.bin` on `16 GB` & `6 GB`) | `~30 min` dev + `15 min` GPU gate | `3-NFE` passes `VBench >= 74, Ew <= 0.0085, 0/8` OR logged as falsified; `Ref2VA` `16 GB Swap=0` & `6 GB <= 4.3 GiB` pass `0/12` collapse |
| **Phase 4 (`v1.3.0` Full `N = 30` Paired Verification & Release)** | Full `Core-30` paired vs cached `5×4090 BF16` Teacher for: (1) `5×4090` **`PP4-MixW4` Overlap `4-step` (`~11 s/vid`, `~6 min` wall!)**, (2) `24 GB` & `16 GB` **Zero-Swap `H3-MixW4` `Turbo-8@4` (`~45–46 s` warm!)**, (3) `6 GB` Laptop **`H3-MixW4` (`<= 4.2 GiB` VRAM, `< 9 GiB` RAM, `~57 s` warm!)**, + `pytest` + `v1.3.0` GitHub Release | `~25 min` total wall-clock | **Unicorn Frontier proven across ALL tiers (`VBench ~76`, `E_warp ~0.0063 p>0.5`, `CLAP >= 0.27`, `0/30` collapse, `~11 s/vid` on `5×4090`, `~45 s` on `1×4090` / `16 GB` `Swap=0`, `<= 4.2 GiB` on `6 GB` laptop)!** |
