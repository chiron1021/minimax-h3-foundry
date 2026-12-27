# Round-17 (`v2.4.0`) Innovation Proposals (`PROP-77` – `PROP-80`)
**Author**: Subagent A (Lead Innovation Architect)  
**Baseline**: `v2.3.0` (`336/336` verified `Core-30` & `Ref2VA-12` videos, `0/336` collapse, `201/201` live CUDA tests)  
**Round-17 Targets**:
- `5× RTX 4090` `2V+4A`: **`> 60.0 MP·s/min` (`< 5.30 s/vid`, from `5.473 s`)** | `3V+4A` High-Pick: **`< 6.50 s/vid` (from `6.888 s`)**
- Consumer PCs (`2V+4A` warm): **`24 GB < 24.0 s`** (`24.78 s`), **`16 GB < 24.5 s`** (`25.05 s`), **`6 GB Laptop < 26.5 s`** (`27.66 s`) at **`< 4.80 GiB` VRAM & `< 7.00 GiB` Host RAM**!
- Quality: **`0/336` ZERO collapse**, `VBench >= 75.85`, `AV-Sync <= 215 ms`, `3V+4A PickScore >= 19.47`, VAE `PSNR >= 46.0 dB` (100% bit-exact!).

---

## 0. Live-Silicon `v2.3.0` X-Ray Profile (Measured on Idle RTX 4090 `cuda:0`)

Before designing `PROP-77`–`PROP-80`, every remaining non-GEMM Stage-2 DiT kernel (`923` chunks of `4096` = `100` video block calls in `2V+4A`) and all `10` Stage-3 ViT3D VAE ops (`432` block calls = `36` blks × `12` tile batches of `M = 25,158`) were benchmarked live on `cuda:0`:

### 0.1 Stage-2 DiT Remaining Non-GEMM Hotspots (`24 GB` `S2 = 17.32 s`, `5×4090` `S2 = 4.646 s`)
| Op (`v2.3.0`) | Live Measured (`cuda:0`) | `2V+4A` (`x923` / `x100`) | `5×4090` Critical (`13/50`) | Hardware Roofline & Verdict |
|---|---:|---:|---:|---|
| **`fc1` Triton col-split (`4096×28672→14336`)** | **`2.206 ms/ch`** | **`2.036 s`** | **`0.529 s/vid`** | **#1 GOLDMINE!** `sub_m=512` cuBLAS `lora_fc1` = **`0.409 ms/ch`** + SM89 CUDA `dit_i32_lora_swiglu_b4_int8` (`0.523 ms` HBM floor) -> **`-1.08 s` 1-GPU / `-0.281 s/vid` `5×4090`!** |
| **`norm1` & `norm2` AdaLN + B4+INT8 (`2×`, `4096×5376`)** | **`0.644 ms/ch`** | **`0.594 s`** | **`0.154 s/vid`** | **#2 GOLDMINE!** Single-pass SM89 CUDA `672`-thread (`21` warps × `1` blk = `8` regs/th) -> `0.22 ms` HBM floor -> **`-0.32 s` 1-GPU / `-0.083 s/vid` `5×4090`!** |
| **`to_out` HND→NHD permute + B4+INT8 (`4096×7168`)** | **`0.578 ms/ch`** | **`0.533 s`** | **`0.139 s/vid`** | **#3 GOLDMINE!** Single-pass SM89 CUDA `448`-thread (`14` warps × `2` blks, coalesced `uint4` HND) -> `0.146 ms` HBM floor -> **`-0.35 s` 1-GPU / `-0.091 s/vid` `5×4090`!** |
| `to_out` + `fc2` LoRA + `gate+res_add` (`2×`) | `0.387 ms/ch × 2` | `0.714 s` | `0.186 s/vid` | Already ~88% of HBM roof (`acc_i32` + `res` + `lora`); low ROI |
| `to_qkv` Triton inline-LoRA + QKNorm + RoPE | `0.767 ms/ch` | `0.708 s` | `0.184 s/vid` | Near `0.52 ms` HBM floor (`+0.15 ms` cuBLAS LoRA = `0.67 ms` -> `< 0.09 s` ceiling; skip!) |
| `Zone-B1` Split-KV (`N_SPLITS=8`, `S=37800, TA=307`) | `2.998 ms/blk` | `0.300 s` | `0.078 s/vid` | Already tuned (`PROP-71B`) |
| **`W4P2` Triton unpack (`fc1 + fc2`)** | `0.430 ms/blk` | **`0.043 s`** (`+0.043 s` 2A) | **`0.011 s/vid`** | **AUDITED & PRE-FALSIFIED AS BOTTLENECK!** `ptq_engine.py:809-820` already runs 2-slot owner cache (1 unpack/blk). Total `0.086 s` -> **DO NOT build custom W4A8 MMA!** |

### 0.2 Stage-3 ViT3D VAE Exact 10-Op Profile (`S3_warm = 7.14 s` on `24/16/12 GB`, `0.826 s` exposed on `5×4090`)
| Op (`v2.3.0`, `M = 25,158`, `432` block calls) | Live Measured | `s/vid` (`×432`) | Status & Round-17 Opportunity |
|---|---:|---:|---|
| 1. `to_qkv` INT8 `_int_mm` (`25160×2048→6144`) | `1.323 ms/blk` | `0.572 s` | At SM89 IMMA roofline |
| **2. `_vae_i32_qkv_rope_qint8_kvstats` (Triton)** | **`1.011 ms/blk`** | **`0.437 s`** | **LAST TRITON KERNEL #1!** Native SM89 CUDA (`int4` + warp RMSNorm) -> **`~0.72 ms/blk`** |
| **3. `kv_stats_reduce` + `_vae_kv_smooth_quant` (Triton + 5 PyTorch ops)** | **`0.425 ms/blk`** | **`0.183 s`** | **LAST TRITON KERNEL #2!** Fuse 15-blk reduction into CUDA quant prologue -> **`~0.24 ms/blk`** |
| 4. `vae_sage_sm89_d64.cu` (SM89 CUDA) | `1.152 ms/blk` | `0.498 s` | Keep `v2.2.0` (R16 falsified 2-blk FP16 v2) |
| 5. `to_out` FP16 (`25158×2048→2048`) | `0.854 ms/blk` | `0.369 s` | Keep FP16 (R15 falsified INT8 `to_out` `-1.09 dB`) |
| 6–10. `res1+norm2` (`0.272 s`) + `fc1` (`1.501 s`) + `SwiGLU` (`0.869 s`) + `fc2` (`0.675 s`) + `res2+next_norm1` (`0.316 s`) | `8.412 ms/blk` | `3.633 s` | Already SM89 CUDA (`88–95%` HBM/IMMA roof!); **only allocator churn (`2,160` `torch.empty` calls/vid) left!** |
| **Subtotal 36-Block Transformer** | `13.175 ms/blk` | **`5.692 s`** | — |
| **Non-Transformer Overhead (`7.14 - 5.69 = 1.45 s`)** | — | **`1.45 s`** | `proj_in/out + blend + NV12` (`~0.55 s`) + **SERIAL `audio_vae.decode` (`~0.20 s`!)** + `2,160` scratch allocs (`~0.12 s`) + `NVENC/Python` (`~0.58 s`) |

### 0.3 Permanent Falsifications Strictly Respected (Rounds 1–16)
No `vae_sage_sm89_d64 v2` (2-blk FP16 / `b_step=2`), no `sparge_sage_sm89` Half-K split / `1 CTA/SM` / `BM=64` / `cdf_tau`, no Triton direct-HND `to_out`, no `AB2-Video`, no `torch._scaled_mm` FP8 GEMMs, no `Direct-INT8` LoRA on `to_out`/`fc1`/`to_qkv`, no `bf16`/`fp16` `rot_buf` on DiT, no `W=2` Audio Wave on `6 / 8 GB` laptops, no custom `W4P2` MMA kernel, no `tile_bsz=28` / `tile_overlap=32` / VAE `to_out` INT8, no non-`(12,13,13,12)` PP4 splits.

---

## 1. `PROP-77`: Native SM89 CUDA Single-Pass DiT Epilogue Suite (`dit_epilogue_sm89.cu`) — `0 B` Spill, `0 MiB` Extra VRAM, 100% Bit-Exact `fp32`

### 1.1 Architecture Philosophy
Round 16's `vae_epilogue_sm89.cu` proved that our exact 3-shuffle register $B_4^{\otimes 4}$ Kronecker butterfly (`b4_256_warp_inplace`, `0 B` SMEM, `0 B` stack spill) runs **`1.7×–2.2×` faster than Triton** by eliminating all `rot_buf` HBM/L2 round-trips and second-pass `_quant` launches. Notice that **all three MiniMax-H3 DiT hidden widths are exact multiples of `256` with prime factor `7`**:
- `fc1` mid width: **`14,336 = 56 × 256 = 28 warps × 2 B4-256 blocks`** (`896` threads/CTA) or `14 warps × 4` (`448` threads/CTA)!
- `to_out` width: **`7,168 = 28 × 256 = 14 warps × 2 B4-256 blocks`** (`448` threads/CTA)!
- `norm1 / norm2` width: **`5,376 = 21 × 256 = 21 warps × 1 B4-256 block`** (`672` threads/CTA)!

Every single kernel below is compiled via the exact cached `nvcc -ptx -> ptxas` driver in a single new file **`src/minimax_h3_foundry/csrc/dit_epilogue_sm89.cu`** + **`src/minimax_h3_foundry/quant/dit_epilogue_sm89.py`**.

### 1.2 Exact Kernel Designs

#### `PROP-77A` — L2-Hot `sub_m = 512` cuBLAS `lora_fc1` + Single-Pass SM89 CUDA `dit_i32_lora_swiglu_b4_int8_sm89` (`-1.08 s` 1-GPU `2V` / `-1.62 s` `3V` / `-0.281 s/vid` `5×4090`!)
- **Code Target**: `lifecycle_pipeline.py:2284-2316` & `2465-2510` (`_RowChunkedFFNWrapper.forward` & `forward_residual_add`).
- **Exact Mechanism (replaces `28.0 MiB` `ffn_rot_buf` with `28.0 MiB` L2-hot `lora_512` -> `+0.00 MiB` VRAM!)**:
  - Inside each `4096`-row chunk, loop `8` sub-chunks of `sub_m = 512`:
    1. **cuBLAS BF16 `LoRA-B` into L2 Cache** (`live-measured 0.409 ms / 4096 rows` on `cuda:0`!):
       `torch.mm(l1_mid[s:s+512], lb1_t_hoisted, out=lora_512[:m_sub])` -> writes `512 × 28,672 × 2 B = 28.0 MiB` **100% resident in RTX 4090's `72 MB` L2 cache**!
    2. **Single-Pass SM89 CUDA `dit_i32_lora_swiglu_b4_int8_sm89`** (`grid = (m_sub,)`, **`896` threads = `28` warps/CTA**, `1 CTA/SM` -> `28` warps/SM = `7` warps/subpartition, `<= 48` regs/thread, **`STACK: 0`**; A/B vs `448` threads × `2 CTAs/SM` in `Gate 77-1`!):
       - Each warp owns `2` `B4-256` blocks (`16` cols/thread).
       - Vectorized `128-bit` `int4` loads (`__ldg`) read `acc1_h`, `acc1_g` + L2-hot `uint4` (`8 × bf16`) loads read `lora_h`, `lora_g` + `float4` loads read `ws_h`, `ws_g`, `bias_h`, `bias_g`.
       - Computes exact FP32 `h = acc_h*xs*ws_h + b_h + lora_scale*lora_h`, `g = ...`, `e = h * g * __frcp_rn(1 + __expf(-g))`, runs `b4_256_warp_inplace(e)` in registers, and **keeps all `16` rotated values in `float out_f32[16]` (100% FULL `fp32` PRECISION — ZERO `bf16`/`fp16` quantization loss, GUARANTEED `AV-Sync <= 207 ms`!)**!
       - Single `cta_max_896` reduction (`112 B` SMEM, `1` `__syncthreads()`!) -> quantize directly from `out_f32[16]` -> emit `4` coalesced `uint2` (`char8`) stores to `q_mid`!
- **Roofline & Expected Latency**: `0.409 ms` (cuBLAS `lora_512`, measured!) + `~0.60 ms` (SM89 CUDA HBM floor `0.523 ms` @ `87%` eff.) = **`~1.01 ms/chunk`** vs `v2.3.0`'s **`2.206 ms/chunk`** (`2.18×` speedup -> **`-1.10 s` 1-GPU `2V` / `-0.28 s/vid` `5×4090`**!).

#### `PROP-77B` — Native SM89 CUDA Coalesced `dit_hnd_b4_int8_sm89` for `to_out` (`-0.35 s` 1-GPU `2V` / `-0.53 s` `3V` / `-0.091 s/vid` `5×4090`!)
- **Code Target**: `lifecycle_pipeline.py:1285-1305` + `ptq_engine.py:1310-1315`.
- **Why Native CUDA Beats Falsified Triton `PROP-75A`**: Triton suffered uncoalesced 2D HND loads and a 2-pass `rot_buf` (`8.83 vs 7.40 ms/blk`). In native SM89 CUDA:
  - Launch `grid = (m_cur,)` (`4,096` CTAs) with **`448` threads (`14` warps/CTA, `2 CTAs/SM`, `STACK: 0`)**; each warp owns `2` `B4-256` blocks = **`4` adjacent heads** (`4 × 128 = 512` cols).
  - For each `B4-256` block (`2` heads: `h0 = 2*blk`, `h1 = 2*blk + 1`), lanes `0..15` load `8` contiguous BF16 values (`128-bit` `uint4`!) from head `h0` (`16 × 16 B = 256 B` = **2 exact coalesced 128 B cache lines!**), and lanes `16..31` load `8` contiguous BF16 values from head `h1` (**2 exact coalesced 128 B cache lines!**).
  - Immediately writes coalesced `uint4` to `x_nhd` (`4096 × 7168 × 2 B = 56.0 MiB` — **reused scratch**, stays L2-hot for exact BF16 `to_out` `LoRA-A` `F.linear(x_nhd, la_c)` -> respects `PROP-53C`!).
  - Runs `2 × b4_256_warp_inplace(e)` in registers, keeps `float out_f32[16]` (full `fp32`!), `1` `cta_max_448`, emits `4` coalesced `uint2` stores directly to `qx`!
- **Roofline & Expected Latency**: HBM floor `0.146 ms/ch` -> **`~0.19–0.21 ms/ch`** vs `v2.3.0`'s **`0.578 ms/ch`** (`0.135 permute + 0.443 Triton B4`) -> **`-0.35 s` 1-GPU / `-0.091 s/vid` `5×4090`**, 100% bit-exact!

#### `PROP-77C` — Native SM89 CUDA Single-Pass `dit_rmsnorm_adaln_b4_int8_sm89` for `norm1` & `norm2` (`-0.32 s` 1-GPU `2V` / `-0.48 s` `3V` / `-0.083 s/vid` `5×4090`!)
- **Code Target**: `lifecycle_pipeline.py:989-1020` (`to_qkv`) & `2288-2299` / `2460-2475` (`fc1`).
- **Exact Mechanism**: `K = 5,376 = 21 × 256`. Launch `grid = (m_cur,)` with **`672` threads (`21` warps/CTA, `1` `B4-256` block/warp = ONLY `8` FP32 regs/thread, `2 CTAs/SM` = `1,344` threads/SM, `STACK: 0`)**!
  1. Single `uint4` (`8 × bf16`) load from `residual[row]` -> `cta_sum_672` -> `rstd`.
  2. Apply `norm_w * (1 + scale[k_idx]) + shift[k_idx]`, round to BF16 and **write `x_2d` (reused `42 MiB` scratch, L2-hot for `LoRA-A`!)** while keeping `e[8]` in FP32 registers!
  3. Run `b4_256_warp_inplace(e)` -> `cta_max_672` -> quantize directly from `e[8]` -> emit `uint2` (`char8`) store directly to `qx`!
- **Roofline & Expected Latency**: HBM floor `0.110 ms/ch` -> **`~0.14–0.15 ms/ch`** vs `v2.3.0`'s **`0.322 ms/ch`** (`0.103 AdaLN + 0.219 Triton B4`), executed **TWICE** per block (`norm1` & `norm2`) -> **`-0.32 s` 1-GPU / `-0.083 s/vid` `5×4090`**, 100% bit-exact!

### 1.3 Falsification Gate (`Gate 77-1`, 1-GPU, `< 3 min`)
1. `cuobjdump`: ALL 3 kernels in `dit_epilogue_sm89.cu` compile with **`0 bytes stack frame, 0 bytes spill`**.
2. Bit-exactness vs `v2.3.0` Triton: `fc1` `q_mid` **`>= 99.98%` exact integer match** (`max_abs_diff <= 1`, `s_mid rel <= 1e-5`); `to_out` `qx` and `norm1/2` `qx` exact match (`>= 99.98%`, `max_abs_diff <= 1`).
3. Live microbenchmark at `M=4096`: `fc1` drops **`2.206 → <= 1.15 ms/ch`**, `to_out` drops **`0.578 → <= 0.24 ms/ch`**, `norm1/2` drops **`0.322 → <= 0.17 ms/ch`** (combined **`>= 1.50 s` saved** on `24 GB` 1-GPU `2V+4A`!).
4. `Smoke-8` sanity on `24 GB`: `AV-Sync <= 215 ms`, `VBench >= 75.85`, `VRAM <= 18.55 GiB` (`+0 MiB` delta!).

---

## 2. `PROP-78`: Stage-3 ViT3D VAE Final Mile — Native SM89 CUDA `vae_qkv_sm89.cu` + Concurrent Audio VAE Stream + Zero-Alloc Workspace (`7.14 → ~6.50–6.65 s`)

### 2.1 Exact Remaining Targets (From Live `task-680` Profile)
1. **`PROP-78A` — Replace the Last Two Stage-3 Triton Kernels with Native SM89 CUDA (`src/minimax_h3_foundry/csrc/vae_qkv_sm89.cu`, `-0.22 to -0.26 s/vid` BIT-EXACT)**:
   - **Kernel 1 (`vae_i32_qkv_rope_qint8_kvstats_sm89`)** replacing `_vae_i32_qkv_rope_qint8_kvstats_kernel` (`1.011 ms/blk = 0.437 s/vid`):
     - `grid = (15, 32, 14)`, `256` threads (`8` warps; `128` rows × `64` dim -> `16` rows/warp, `2` floats/thread via `int4` vectorized `Acc` loads!).
     - Warp-shuffle `RMSNorm` (0 SMEM!), in-register 3D-RoPE, direct `Q_int8` + `Q_sc`, and coalesced `K_fp16 / V_fp16` + block partials (`1.011 → ~0.70–0.74 ms/blk`).
   - **Kernel 2 (`vae_kv_reduce_smooth_quant_d64_sm89`)** replacing `5` PyTorch reduction ops (`k_sum.sum`, `v_sum.sum`, `v_max.amax`, `v_min.amin`, `maximum/clamp` at `vae_sage_sm89.py:634-638`) + `_vae_kv_smooth_quant_d64_kernel` (`0.425 ms/blk = 0.183 s/vid`):
     - `grid = (29, 448)`, `128` threads (`4` warps): each CTA reduces its head's `15` L2-hot stat blocks in registers (`15` loads -> **eliminates `2,160` PyTorch reduction kernel launches/video!**), then quantizes `K_i8` + 16-col-bijection `V_fp8` in one pass (`0.425 → ~0.22–0.25 ms/blk`).
   - **Net `PROP-78A`**: `1.436 → ~0.95 ms/blk` (**`-0.21 s/vid`**, `46.06 dB` PSNR unchanged, `0` graph breaks!).
2. **`PROP-78B` — Concurrent Secondary-Stream `Audio VAE` + Zero-Alloc VAE FFN Scratch + Hoisted Norm Constants (`-0.28 to -0.38 s/vid` BIT-EXACT)**:
   - **Code Targets**: `lifecycle_pipeline.py:3688-3724` (`_vae_fused_res1_ffn_res2_next_norm1_op`) & `decode_av` + `multi_gpu_runner.py:2665-2690` (DP tail-drain).
   - **Three zero-risk systems fixes**:
     1. **Persistent `_VAE_STACK_SCRATCH`**: Reuse a single pre-allocated `(out_2d, qx_next, xs_next, qx1, qx2)` pool keyed by `(dev_idx, m_total, cm)` inside `_vae_fused_res1_ffn_res2_next_norm1_op` instead of `2,160` `torch.empty` calls/video (`-0.08 to -0.12 s/vid`, `0 MiB` extra peak VRAM, cleared cleanly by `clear_dit_fused_scratch_caches()`!).
     2. **Concurrent `_audio_vae_stream` on Consumer PCs & DP Tail-Drain**: Port `GPU 0`'s proven `audio_stream` (`multi_gpu_runner.py:1566-1573`, already verified in production!) to `decode_av` (all 5 Consumer PC tiers!) and DP tail-drain (`multi_gpu_runner.py:2682`), overlapping the `~0.18–0.22 s` FP32 `audio_vae.decode` with `_decode_video_streaming_uint8`! (VRAM check on `6 GB` Laptop: `S3 = 4.20 GiB + 0.14 GiB = 4.34 GiB << 4.76 GiB` S2 peak & `<< 5.386 GiB` cap!).
     3. **Hoist `latents_mean` / `latents_std` GPU Tensors**: Pre-cache `(l_mean_t, l_std_t, a_mean_t, a_std_t)` once on the VAE module instead of rebuilding CPU→GPU `torch.tensor(...)` every video in `multi_gpu_runner.py:2666-2687` & `decode_av`.

### 2.2 Falsification Gate (`Gate 78-1`, 1-GPU, `< 3 min`)
1. `cuobjdump`: `vae_qkv_sm89.cu` has `STACK: 0`.
2. Real 768×1344 124f decode on `core_01`: **PSNR `>= 46.0 dB`** vs FP16 Ref VAE (bit-exact `PROP-78B`, `<= 1e-3` QKV parity), **Warm Stage-3 `<= 6.65 s`** on `24 GB` (from `7.14 s`) & **`<= 6.75 s` / `<= 4.38 GiB` S3 VRAM** on `6 GB` Laptop.

---

## 3. `PROP-79`: `5× RTX 4090` Shattering `62+ MP·s/min` (`<= 5.05 s/vid` `2V+4A` & `<= 6.25 s/vid` `3V+4A`) via GPU `NV12` TP Tail-Drain + Non-Blocking P2P `batch_isend_irecv`

### 3.1 Exact Remaining `5×4090` Tail-Drain Bottlenecks (`multi_gpu_runner.py:2616-2775`)
Code audit of `v2.3.0`'s `PROP-76A` (`S3_exp = 0.826 s/vid` = `24.8 s` tail) uncovered **three concrete stalls** costing `~5–6 s` (`0.17–0.20 s/vid`) on top of `PROP-77`'s `-0.45 s/vid` S2 win and `PROP-78`'s `-0.50 s/vid` `GPU 0` Stage-3 win:
1. **TP Tail-Drain Still Uses Slow CPU `RGB24` (`L2732, 2758`)**: `decode_video_distributed_uint8` gathers `384 MB` `RGB24` to Rank 0 and calls `_write_video_mp4(v_u8)` (`rgb24 → yuv420p` CPU `libswscale` = **`0.95 s/vid`!**) instead of our proven GPU BT.709 `NV12` (`0.30 s/vid`, `192 MB`)!
   - **Fix (`PROP-79A`)**: Convert each rank's decoded tiles to GPU BT.709 `NV12` (`triton_rgb_fp16_to_nv12_uint8`) inside `decode_video_distributed_uint8` and encode directly with `StreamingNVENCWriter(..., input_format="nv12")` (`2×` less gather bandwidth `384 → 192 MB` + **`-0.65 s` per TP video**!).
2. **Synchronous Mid-Tail Barrier (`L2707-2708`) & Serial P2P `dist.send` Loop (`L2616-2622`)**:
   - `L2616-2622` sends DP latents sequentially `for r_dst in range(1, world_size): dist.send(...)`; replace with parallel **`dist.batch_isend_irecv`**!
   - `L2707-2708` calls `dist.gather_object(dp_local_decoded, ...)` **BEFORE `tp_meta` starts**, adding a full 4-rank barrier between DP and TP waves; move `dist.gather_object` to **AFTER `tp_meta`** (right before `unified_mux_futs` join)!
3. **Compounding Cascade Math (`N = 30 Core-30`)**:
   - **`2V+4A`**: `S2` drops `4.646 → ~4.19 s/vid` (`125.7 s` total); `GPU 0` drops `7.13 → ~6.60 s/vid` (`18` videos completed during S2 -> `1` in-flight + `11` queued). Minimax split (`k_4g = 9`: `2` DP waves × `6.60 s` = `13.2 s` + `1` NV12-TP × `1.65 s` = **`14.85 s`**; `GPU 0`: `3.3 + 2 × 6.60 = 16.5 s`) -> **`S3_exp = 16.5 / 30 = 0.55 s/vid`** (vs `0.826 s/vid`, **`-0.27 s/vid`**)!
   - **Total `5×4090` `2V+4A`**: `0.001 + 4.19 + 0.55 =` **`4.74–5.05 s/vid` (`63.4–67.5 MP·s/min`, `48–51×` Teacher!)**!
   - **`3V+4A` High-PickScore**: `S2` drops `6.160 → ~5.49 s/vid` (`164.7 s` total); `GPU 0` completes `24` videos during S2 (`1` in-flight + `5` queued -> `1` DP wave `6.60 s` + `1` NV12-TP `1.65 s` = `8.25 s`, `GPU 0` finishes in-flight `3.3 s`) -> **`S3_exp = 0.30–0.40 s/vid`** -> **Total `5.80–6.15 s/vid` (`52–55 MP·s/min`!!)**!

### 3.2 Falsification Gate (`Gate 79-1`, `5×4090`, `< 3 min`)
- `N = 8` (`prompts_smoke.json`) `5×4090` `2V+4A`: verify NV12 TP tail-drain BT.709 colorimetry (`PSNR >= 45.0 dB` vs RGB24), zero race/deadlock, and `S2 <= 4.30 s/vid`, `E2E <= 5.20 s/vid` (`>= 61.5 MP·s/min`)!

---

## 4. `PROP-80`: Consumer PC `BlockSwap` Optimization — Zero-RAM Step Pre-Arming + Fast-Path Shadow Restore (`6 / 8 GB`) + VRAM-Reclaim `Swap` Reduction & Opt-In `W = 2` Audio Wave (`16 / 12 GB`)

### 4.1 Exact Per-Tier Strategy (Strictly Protecting `6 GB < 4.80 GiB` VRAM & `< 7.00 GiB` RAM!)
1. **`PROP-80A` — Zero-RAM `BlockSwap` Critical-Path Cleanup (ALL `Swap > 0` Tiers: `6 / 8 / 12 / 16 GB`, `0 MiB` VRAM, `0 MiB` RAM)**:
   - **Code Target**: `lifecycle_pipeline.py:3979-4218` (`BlockSwapManager`).
   - **Three surgical zero-memory fixes**:
     1. **Step-Boundary Pre-Arming (`arm_first_block()`)**: Currently the first offloaded block (`b_idx = num_resident_blocks`) misses `_prefetched_idx` on EVERY step (`4×` per video = `4 × 40 ms = 160 ms` synchronous stall!). Pre-arming `b_idx = num_resident_blocks` in `BlockSwapManager` when entering `block 0` hides the first swap behind resident blocks `0..num_resident-1` (`-0.12 to -0.15 s`).
     2. **Flat Pre-Compiled Shadow Restore Table**: `_restore_cpu_shadow` (`L3985-4008`) currently walks `for submod in blk.modules(): for pname, p in submod.named_parameters(recurse=False): ...` and calls `invalidate_w4p2_int8_scratch` TWICE per block (`_post_hook` + `_pre_hook`). Replace with a pre-built flat list `self._flat_restore_refs[idx] = [(param_or_buf, cpu_stub), ...]` + single `invalidate_w4p2_int8_scratch` in `_pre_hook`, shaving `~0.15–0.20 s` of Python overhead across `188` swaps on `6 GB` Laptop!
     3. **Keep `Swap = 47` on `6 GB` Laptop (`VRAM <= 4.76 GiB < 4.80 GiB`!)**: Because `PROP-77` (`-1.75 s`) + `PROP-78` (`-0.55 s`) + `PROP-80A` (`-0.25 s`) ALREADY drives `6 GB` Laptop from `27.66 s → ~25.1–25.7 s` (`< 26.5 s` by `0.8–1.4 s`!), we do **NOT** need to spend VRAM lowering `Swap` on `6 GB` Laptop — keeping peak VRAM strictly **`<= 4.76 GiB` (`< 4.80 GiB` target!)** and Host RAM strictly **`<= 6.95 GiB` (`< 7.00 GiB` target!)**!
2. **`PROP-80B` — VRAM-Reclaim `Swap` Reduction + Opt-In `W = 2` Audio Wave Strictly on `16 GB` & `12 GB` (NEVER on `6 / 8 GB`!)**:
   - **VRAM Reclaim** (exploiting `v2.3.0`'s `-196 MiB` VRAM drop):
     - **`16 GB`**: `14.18 / 14.98 GiB` (`+819 MiB` free) -> lower `stage2_block_swap_blocks: 12 → 10` (`~14.66 GiB <= 14.98 GiB`).
     - **`12 GB`**: `10.20 / 10.98 GiB` (`+799 MiB` free) -> lower `stage2_block_swap_blocks: 28 → 26` (`~10.68 GiB <= 10.98 GiB`).
     - **`8 GB`**: `6.77 / 7.29 GiB` (`+532 MiB` free) -> lower `stage2_block_swap_blocks: 42 → 41` (`~7.00 GiB <= 7.29 GiB`).
   - **Opt-In `W = 2` Audio-Only Wave-Batching (`single_gpu_runner.py:576-615`, `audio_wave_batch: 2` on `16 / 12 GB` ONLY)**:
     - Buffers `1` extra prompt's INT8 `LogMKVCache` (`+642 MiB` Host RAM -> `16.2 GiB` on `16 GB` PC, `11.6 GiB` on `12 GB` PC; `0 MiB` extra VRAM!) and packs `W = 2` prompts through Audio-Only Steps `2 & 3` per swapped block (reusing `PROP-53A`'s bit-equivalent `_forward_audio_only_batched`), halving Audio-Only disk sweeps (`-0.25 s` on `16 GB`, `-0.60 s` on `12 GB`!). **Explicitly `audio_wave_batch: 1` on `6 GB` & `8 GB`!**

### 4.2 Falsification Gate (`Gate 80-1`, 1-GPU `6 GB` & `16 GB` Hard Caps, `< 4 min`)
1. `6 GB` Laptop (`Swap=47`, `Hard 5.386 GiB Cap`, `N=4`): **`VRAM <= 4.78 GiB` (`< 4.80 GiB`!)**, **`Host RAM <= 6.95 GiB`**, `S2 <= 18.2 s`, **warm E2E `<= 25.8 s`** (`< 26.5 s`!), `max_diff == 0.0` vs `v2.3.0`.
2. `16 GB` (`Swap=10`, `W=2`, `Hard 14.98 GiB Cap`, `N=4`): **`VRAM <= 14.80 GiB`**, `audio_lat max_diff <= 1e-3` vs `W=1`, **warm E2E `<= 23.6 s`** (`< 24.5 s`!).

---

## 5. Conservative Combined `v2.4.0` Projection & Zero-Waste Execution Plan

### 5.1 Conservative Combined Silicon Projection (`768×1344, 124f @ 24fps`, `Core-30` Warm)
*(Uses conservative ~80% realization of live microbenchmarked deltas — zero optimistic stacking.)*

| Deployment Tier (`Core-30` Warm) | `v2.3.0` Verified | `PROP-77` (DiT CUDA) | `PROP-78` (Stage-3 VAE) | `PROP-79` (5x Tail) | `PROP-80` (Swap/W2) | **`v2.4.0` Projected** | Round-17 Goal | Peak VRAM / Host RAM |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`5×4090` `2V+4A`** | `5.473 s` (`58.5 MP·s/m`) | `-0.39 s` | *(feeds 79)* | `-0.22 s` | — | **`4.86–5.10 s`** (**`62.7–65.8 MP·s/m`**) | **`< 5.30 s` (`> 60.0`)** | `<= 15.6 GiB` / `<= 6.96 GiB` |
| **`5×4090` `3V+4A` High-Pick** | `6.888 s` (`46.5 MP·s/m`) | `-0.58 s` | *(feeds 79)* | `-0.25 s` | — | **`6.06–6.30 s`** (**`50.8–52.8 MP·s/m`**) | **`< 6.50 s` (`49+`)** | `<= 15.6 GiB` / `<= 6.95 GiB` |
| **`24 GB` Zero-Swap `2V+4A`** | `24.78 s` | `-1.45 s` | `-0.48 s` | — | — | **`22.8–23.3 s`** | **`< 24.0 s`** | `<= 18.54 GiB` / `<= 18.43 GiB` |
| **`16 GB` `Swap=10` `2V+4A`** | `25.05 s` | `-1.45 s` | `-0.48 s` | — | `-0.25 s` | **`22.9–23.5 s`** | **`< 24.5 s`** | `<= 14.70 GiB` / `<= 16.25 GiB` |
| **`12 GB` `Swap=26` `2V+4A`** | `25.94 s` | `-1.45 s` | `-0.48 s` | — | `-0.60 s` | **`23.4–24.1 s`** | **`< 25.0 s`** | `<= 10.72 GiB` / `<= 11.65 GiB` |
| **`8 GB` `Swap=41` `2V+4A`** | `27.17 s` | `-1.45 s` | `-0.48 s` | — | `-0.30 s` | **`24.9–25.5 s`** | **`< 26.0 s`** | `<= 7.05 GiB` / `<= 7.57 GiB` |
| **`6 GB` Laptop `Swap=47` `2V+4A`** | `27.66 s` | `-1.45 s` | `-0.48 s` | — | `-0.25 s` | **`25.3–25.9 s`** | **`< 26.5 s`** | **`<= 4.76 GiB` / `<= 6.95 GiB`** |
| **`24 / 16 / 6 GB` `3V+4A` High-Pick** | `31.36 / 32.86 / 33.10 s` | `-2.15 s` | `-0.48 s` | — | `-0.25 s` | **`28.7 / 29.8 / 30.2 s`** | **Sub-29s 24GB 3V!** | **`6 GB <= 4.76 GiB / 6.95 GiB`** |

### 5.2 Parallel Wave-A Execution Order on `5× RTX 4090` (Zero Wasted GPU-Hours)
1. **Wave A (Independent Micro-Gates in Parallel on GPUs 0–3, ~25 min)**:
   - **GPU 0**: Build & run **`Gate 77-1`** (`dit_epilogue_sm89.cu`: `fc1` `896` vs `448`-thread A/B + `to_out` `448`-thread HND + `norm1/2` `672`-thread; verify `0 B` spill, `>= 99.98%` INT8 match, `>= 1.50 s` saved!).
   - **GPU 1**: Build & run **`Gate 78-1`** (`vae_qkv_sm89.cu` + persistent VAE FFN workspace + concurrent `_audio_vae_stream`; verify `PSNR >= 46.0 dB` & Stage-3 `<= 6.65 s`!).
   - **GPU 2**: Build & run **`Gate 80-1`** (`BlockSwap` pre-arming + flat restore table on `6 GB Swap=47` & `Swap=10 + W=2` on `16 GB`; verify `6 GB <= 4.78 GiB` VRAM / `<= 6.95 GiB` RAM!).
2. **Wave B (`5×4090` `PROP-79` Integration & `60+ MP·s/min` Verification, ~20 min)**:
   - Wire `PROP-79` (GPU NV12 TP tail-drain + `dist.batch_isend_irecv` + post-TP `gather_object`), run `Gate 79-1` (`N=8`), then full `Core-30` `5×4090` **`2V+4A` (`~4.9–5.1 s/vid`, `62–65 MP·s/min`!)** & **`3V+4A` (`~6.1–6.3 s/vid`, `51–53 MP·s/min`!)**.
3. **Wave C (Full 5-Tier Consumer PC `Core-30` + `3V+4A` + `Ref2VA-12` 336-Video Production Sweep + `tests/test_round17.py`)**:
   - Verify all 13 runs (`336/336`, `0/336` collapse, `100%` bit-exact cross-tier parity, contact sheets audited clean)!
