# Subagent B — Round-14 (`v2.1.0`) Adversarial Feasibility, CUDA ABI, SRAM/VRAM & Numerical Audit (`PROP-65` – `PROP-68`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round14_proposals.md` (`PROP-65` – `PROP-68`)  
> **Audited Environment**: `torch==2.9.1+cu130` (`CUDA 13.0`), system `/usr/local/cuda/bin/nvcc` (`CUDA 12.1.105`, SM89 supported), `triton==3.5.1`, `sageattention==1.0.6` (pure-Triton), `5× RTX 4090` (`101 KB` SM89 max SRAM, `65,536` regs/SM)

---

## Executive Verdict Table

| Sub-Proposal | Component | Verdict | Key Finding / Mandatory Fix |
|---|---|---|---|
| **`PROP-65A`** | Native SM89 CUDA `mma.sync` `SpargeSage-H3` | **`CONDITIONAL-GO`** | `cpp_extension.load` crashes (`nvcc 12.1` vs `torch cu130`!); compile standalone `ctypes` `.so` (`Fix 65-1`) + `del v_hnd` after `V_fp8` quant to avoid `6 GB` OOM (`Fix 65-2`). Run P3 after `66/67/68`. |
| **`PROP-65B`** | Pure-Triton `SpargeSage` Cleanups (`8w/3s`, pad) | **`GO`** | Zero risk, live-verified `-0.89 / -0.68 ms/blk`. |
| **`PROP-66A`** | 1-Pass `Zone-B1` Triton + Inline `to_qkv` LoRA | **`CONDITIONAL-GO`** | Guard `is_prefix and use_direct_fp16_v` for `Ref2VA` (`Fix 66-1`); loop Q→K→V sequentially in `R_sub=32` tiles (`<= 24 KB` SRAM vs `96 KB` simultaneous!) (`Fix 66-2`). |
| **`PROP-66B`** | Coalesced `LB_T` `PROP-61A` + Fused `fc2 / to_out` Residual-Add | **`CONDITIONAL-GO`** | Transpose `LB_T` into ONE **`7.0 MiB` scratch** (`0 MiB` VRAM bloat vs `+350 MiB` cache!) + in-place `acc` (`Fix 66-3`); skip `[a0:a1)` in fused residual-add kernel before adding exact audio (`Fix 66-4`). |
| **`PROP-66C`** | `_RowChunkedFFNWrapper.forward()` Bug Fix | **`GO`** | Confirmed undefined `ref_t/residual/gate_mlp` at `lifecycle_pipeline.py:2043,2124-2131`. |
| **`PROP-67A`** | `AV-Sync` `295 → <= 235 ms` `2×2` Cure | **`GO`** | Test BOTH `bfloat16` AND `float32` (`cm=1024/2048`) alongside `1-pass Zone-B1` (`Fix 67-1`). |
| **`PROP-67B`** | Early `sub_d` `GPU 0` Dispatch | **`GO`** | Race-free; delete post-loop `ao_batch` enqueue (`lines 2453-2478`) to prevent duplicate dispatch (`Fix 67-2`). |
| **`PROP-68A`** | ViT3D VAE `vae_qkv_rope_hnd` + Cached RoPE | **`CONDITIONAL-GO`** | Keep `attn.to_q` dtype stub (`Fix 35-1`); key `(cos, sin)` by `(t_tile, h_tile, w_tile, device)` (`Fix 68-1`). |
| **`PROP-68B`** | Fused `norm2/scale2/res_fp32` in `convrot_int8_vae_ffn` | **`CONDITIONAL-GO`** | Strict FP32 `norm2` + `scale2`; verify `fullgraph=True` & `mutates_args` (`Fix 68-2`). |
| **`PROP-68C`** | Zero-Copy `4`-Slot Pinned D2H Ring | **`CONDITIONAL-GO`** | Push `-1` sentinel in `_worker` `finally:` + timeout/exc check to prevent deadlock (`Fix 68-3`). |

---

## 1. Detailed Audit of `PROP-65` (SM89 CUDA `SpargeSage-H3` & Pure-Triton Cleanups)

- **`Fix 65-1` (CRITICAL — `nvcc 12.1` vs `torch==2.9.1+cu130` ABI Blocker!)**:
  - `torch.utils.cpp_extension._check_cuda_version()` unconditionally raises `RuntimeError` (`12 != 13`).
  - **Clean Solution**: Compile `src/minimax_h3_foundry/csrc/sparge_sage_sm89.cu` directly with `/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 --use_fast_math --shared -Xcompiler -fPIC -o /home/chikaitian/.cache/torch_extensions/sparge_sage_sm89.so` as a pure-CUDA `extern "C"` shared library (zero PyTorch C++ headers!), invoked via `ctypes` using `tensor.data_ptr()` and `ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)`.
- **`Fix 65-2` (`6 GB` Laptop `+258 MiB` `V_fp8` OOM Guard)**:
  - Quantize `V_fp8` right after `Zone-B1` (and `LogM-KV` capture), then **`del v_hnd` (`-516.6 MiB`) BEFORE `per_block_int8(q_vid, k_hnd)`** -> net **`-258.3 MiB` LESS peak VRAM** than `v2.0.0`.
- **`Fix 65-3` (Execution Ordering)**: Ship `PROP-65B` (`GO`, `-0.18 s` 1-GPU) immediately with `PROP-66/67/68`, and gate `PROP-65A` as Phase P3 (`Gate 65-1`: `rel_err <= 0.025`, `keep=0.65 <= 65 ms/blk`, `0/8` collapse).

---

## 2. Detailed Audit of `PROP-66` (Pure-Triton Non-Attention DiT Fusions)

- **`Fix 66-1` (`triton_zone_b1_bf16qk_fp16v_attn` Exactness & `Ref2VA` Guard)**:
  - Enforce `sm_scale = 1.0 / math.sqrt(head_dim)` (`* 1.44269504` if `exp2`), mask `offs_n < kv_len` to `-inf`, and dispatch ONLY when `is_prefix and use_direct_fp16_v and ta_len > 0` (leaving non-contiguous `Ref2VA` untouched on its BF16 path).
- **`Fix 66-2` (Inline `to_qkv` `Block-Diag-3` LoRA SRAM Budget & Rank Support)**:
  - Process Q → K → V **sequentially** inside the kernel in `R_sub = 32` tiles (`8 KB` SRAM each, peak **`<= 24 KB` SRAM** vs `96 KB` simultaneous!). Parameterize `R_LORA: tl.constexpr` (`% 32 == 0` guard with fallback).
- **`Fix 66-3` (`PROP-61A` Coalesced `LB_T` — Avoid `+350 MiB` OOM & Register Spill!)**:
  - Transpose `fc1.lora_b_buf` transiently into **ONE reusable `7.0 MiB` scratch tensor** (`128 × 28672 × 2 B`, `0.014 ms/blk`, `0 MiB` permanent bloat!), clearing it in `release_stage_memory()`. Accumulate `h = tl.dot(mid_sub, lb_h, acc=h)` directly into `h`/`g` (`M_blk=32, R_sub=32, num_warps=8`, `68 KB <= 101 KB` SRAM).
- **`Fix 66-4` (Audio Preservation in Fused `fc2 / to_out` `triton_int32_lora_gate_res_add_inplace`)**:
  - Pass `(aud_start, aud_end)` into the fused kernel and **SKIP writing `residual` for `aud_start <= row < aud_end`** before adding exact `Split-INT8 + AS-SVD v3 + BF16 LoRA` audio rows!
- **`PROP-66C` (`GO`)**: Fix confirmed undefined `ref_t/residual/gate_mlp/adaln_indices` in `_RowChunkedFFNWrapper.forward()` (`lifecycle_pipeline.py:2043, 2124-2131`).

---

## 3. Detailed Audit of `PROP-67` & `PROP-68`

- **`Fix 67-1` (`AV-Sync` `2×2` Gate)**: Test BOTH `bfloat16` AND `float32` (`cm=1024/2048`) for `rot_buf` alongside `1-pass Zone-B1` in `Gate 67-1`.
- **`Fix 67-2` (`PROP-67B` Early `sub_d` Dispatch)**: Delete post-loop dispatch (`lines 2453-2478`) once `sub_d` dispatches inside `if s_ao_d == steps - 1:` (`line 2448`).
- **`Fix 68-1` (`PROP-68A` `vae_qkv_rope_hnd`)**: Keep `attn.to_q` 1-elem `fp16` `nn.Parameter` dtype stub (`Fix 35-1`), key `(cos, sin)` by `(t_tile, h_tile, w_tile, device)`, verify `elementwise_affine=False` & `HALF_ROT=24`.
- **`Fix 68-2` (`PROP-68B` Fused `norm2/scale2/res_fp32`)**: Keep `norm2` (`eps=1e-5`, `affine=True`) and `scale2` (`(2048,)`) strictly in FP32; verify `fullgraph=True` & `mutates_args`.
- **`Fix 68-3` (`PROP-68C` `4`-Slot Zero-Copy D2H Ring)**: Push `-1` sentinel in `_worker` `finally:` + timeout/exc check so worker crashes NEVER deadlock main thread (`6 GB` RAM `~7.08 GiB <= 7.15 GiB`).
