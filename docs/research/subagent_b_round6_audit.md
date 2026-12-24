# Subagent B — Round-6 (`v1.3.0`) Adversarial Feasibility & Engineering Audit (`PROP-33` – `PROP-36`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round6_proposals.md` (`PROP-33` – `PROP-36`)  
> **Audited Codebase**: `v1.2.0` (`ad9d4bb`, `diffusers==0.43.0`, `torch==2.9.1+cu130`, `triton==3.5.1`, `sageattention==1.0.6`)  
> **Hardware**: `5× RTX 4090 24 GB` (SM 8.9, dual-NUMA PCIe Gen4), `/home/chikaitian/` on ZFS

---

## Executive Verdict Table

| ID | Component | Verdict | Key Audit Finding |
|---|---|---|---|
| **`PROP-33A`** | `AS-SVD-MixW4` (`calibrate_as_svd_turbo.py`) | **`CONDITIONAL GO`** | Add `mixw4_convrot` & `--fc1-rank`; keep `r32(qkv)/r16(out,fc1,fc2)` (`+0 MiB`) first to protect `16 GB Swap=0`'s `373 MiB` VRAM margin. |
| **`PROP-33B`** | 2-Slot Owner-Cached Scratch + `uint16` Packed Store | **`CONDITIONAL GO`** | Huge real win (`~36 -> 4` unpacks/block across 8 FFN chunks); requires `(lo_i32 & 0xFF)` unsigned mask + `BlockSwapManager` swap invalidation. |
| **`PROP-33C`** | `mixw4_ring.bin` Exporter & Loader | **`CONDITIONAL GO`** | `w4p2_shifts` persistence already works; exporter must `pop("ring_archive_manifest", None)` & support `--convert-device cuda:0`. |
| **`PROP-34A`** | `GPU 0` Async Stage-3 Consumer | **`CONDITIONAL GO`** | **`M=30` single-wave is a CATASTROPHIC `+47%` regression (`20.7 s/vid`)!** MUST replace with **Continuous Wave-4 (`M_wave=4`)** + spawned `GPU 0` CPU-`mp.Queue` consumer. |
| **`PROP-34B (1)`** | `comm_stream` Async `isend` Overlap | **`NO-GO`** | PyTorch NCCL ignores user CUDA streams & splitting `batch_isend_irecv` re-introduces 4-rank ring deadlock (`Fix 29-1`) for `< 0.12 s/vid` ceiling. |
| **`PROP-34B (2)`** | `PP4-MixW4` (`~6.4 GiB/GPU`) | **`GO`** | Clean shard weight reduction (`11.5 -> 6.0 GiB/GPU`) via `mixw4_ring.bin`. |
| **`PROP-35A`** | ViT3D VAE Fused `to_qkv` (`36` blocks) | **`NO-GO (Empirical)`** | Live GPU 0 microbench confirmed `FusedQKV + compile(default) = 10.15 s` vs existing `9.37 s` (`+0.78 s` slower; Inductor already fuses unfused QKV). |
| **`PROP-35B`** | ViT3D VAE `SageAttention` (`head_dim=64`) | **`NO-GO`** | `S=1285` (`1285%64=5`) has 59 unmasked OOB cols in `sageattention 1.0.6`, causes 36 `torch.compile` graph breaks, and live GPU 0 microbench showed only `-0.18 s` at `PSNR 50.51 dB`. |
| **`PROP-35C`** | `torch.compile(mode="max-autotune-no-cudagraphs")` | **`CONDITIONAL GO`** | `45–120 s` cold compile; pin `TORCHINDUCTOR_CACHE_DIR=/home/chikaitian/.cache/torch/inductor` and gate behind explicit `vae_compile_mode` flag. |
| **`PROP-36A`** | `Turbo-8@3 [0,4,7,8]` Ultra-Fast Schedule | **`CONDITIONAL GO`** | `Δσ_v = [0.0769, 0.2915, 0.6316]` (`2×` mid-step jump); gated `Smoke-8` experimental ablation ONLY (Default OFF). |
| **`PROP-36B`** | `Ref2VA MixW4` (`16 GB` & `6 GB`) | **`CONDITIONAL GO`** | No `Ref2VA` `AS-SVD` or `BF16` ckpt exists on disk; NEVER apply `FL2VA` `AS-SVD` to `Ref2VA`. Gate on `prompts_ref2va_12` RMS/CLAP/identity. |

---

## Mandatory Audit Fixes (`Fix 33-1` – `Fix 36-2`)

- **`Fix 33-1` (`calibrate_as_svd_turbo.py`)**: Add `"mixw4_convrot"` to `--quant-mode`, add `--fc1-rank` (default `16`), and default `swap_blocks = 0` for `mixw4_convrot` on 24 GB.
- **`Fix 33-2` (`16 GB Swap=0` Margin Guard)**: Calibrate `mixw4_as_svd_turbo_v2_r16.pt` (`qkv=32, out=16, fc1=16, fc2=16` -> `+0 MiB`) first to preserve `~300 MiB` headroom under `14.98 GiB` hard cap; only escalate `fc1=32` if `CLAP` remains below target.
- **`Fix 33-3` (2-Slot Scratch Cache Invalidation)**: Key each slot (`Slot 0` = `147 MiB` `fc1`/`to_qkv`/`to_out`, `Slot 1` = `73.5 MiB` `fc2`) by `(id(q4), data_ptr(q4), data_ptr(shifts), q4._version, out_f, in_f)` AND call `invalidate_w4p2_int8_scratch(device)` inside `BlockSwapManager` swap-in and `_restore_cpu_shadow()`. Keep `clear_w4p2_int8_scratch()` in `release_stage_memory()`.
- **`Fix 33-4` (`uint16` Two's-Complement Bit-Packing)**: Mask `(lo_i32 & 0xFF).to(tl.uint16) | ((hi_i32 & 0xFF).to(tl.uint16) << 8)` so negative signed `int8` values never sign-extend into the high byte; verify `torch.equal` bit-exactness vs `unpack_w4p2_to_int8_ref`.
- **`Fix 33-5` (`export_ring_block_archive.py`)**: Call `prof_cpu["lifecycle"].pop("ring_archive_manifest", None)` before loading and support `--convert-device cuda:0` to pack `W4P2` in `~12 s` on GPU instead of `~4 min` on CPU.
- **`Fix 34-1` (Continuous Wave-4 Scheduler)**: NEVER use `M = 30` single-wave with `GPU 0` overlap (leaves 24 videos stranded at `20.7 s/vid`!). Use **Continuous Wave-4 (`M_wave = 4`)** with zero inter-wave wait so prompt `0` reaches `GPU 0` at `t ≈ 39 s`!
- **`Fix 34-2` (Spawned `GPU 0` Consumer + CPU `mp.Queue` + `N <= 4` Guard)**: Spawn `GPU 0` Stage-3 consumer strictly over CPU `(v_lat_fp16, a_lat_fp32)` payloads (`mp.Queue(maxsize=8)`, NEVER CUDA IPC across NCCL!), enforce Stage-1 unload `< 512 MiB` before loading VAEs, and route `N <= 4` to `v1.2.0` 4-GPU co-resident VAE.
- **`Fix 34-3` (Reject `comm_stream`; Ship `PP4-MixW4`)**: Keep `Fix 29-1` grouped `dist.batch_isend_irecv(ops)` untouched (`NO-GO` on `comm_stream`); enable `PP4-MixW4` via `mixw4_ring.bin`.
- **`Fix 36-1` (`Turbo-8@3 [0,4,7,8]`)**: Keep strictly opt-in (`schedule_preset: turbo8_3step_tail`), add unit test in `tests/test_adaln_and_shapes.py`, and gate on `Smoke-8` before any promotion.
- **`Fix 36-2` (`Ref2VA MixW4`)**: NEVER attach `FL2VA` `AS-SVD` to `Ref2VA`; test `Ref2VA MixW4` with `audio_vae_silence_anchor.pt` and gate on `prompts_ref2va_12` RMS/CLAP/identity.
