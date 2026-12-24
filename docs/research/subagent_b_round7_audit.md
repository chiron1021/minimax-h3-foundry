# Subagent B — Round-7 (`v1.4.0`) Adversarial Feasibility, Math & Engineering Audit (`PROP-37` – `PROP-40`)

> **Auditor**: Subagent B (Feasibility Gatekeeper)  
> **Target Proposals**: `docs/research/subagent_a_round7_proposals.md` (`PROP-37` – `PROP-40`)  
> **Audited Codebase**: `v1.3.0` (`src/minimax_h3_foundry/`, `scripts/`, `configs/deploy/`, `torch==2.9.1+cu130`, `diffusers==0.43.0`)  
> **Live GPU Probes**: Verified directly on local `RTX 4090 24 GB` (SM 8.9)

---

## Executive Verdict Table

| Proposal | Component | Verdict | Key Finding / Mandatory Action |
|---|---|---|---|
| **`PROP-37A`** | `mixw4_ffn_convrot` (`14.164 GiB`) & `mixw4_audioguard_convrot` (`11.691 GiB`) | **`GO`** | Exact byte math confirmed; run zero-code causal `Gate 37-1` first. |
| **`PROP-37B`** | Joint `[Text\|Audio]` Protection + `AS-SVD v3` | **`CONDITIONAL GO`** | Handle non-contiguous `[Text \| CondVid \| Audio]` in `FL2VA/Ref2VA` (`Fix 37-1`) & guard `AS-SVD` scope (`Fix 37-2`). |
| **`PROP-38A`** | Dual-Stream `GPU 0` S3 + `max-autotune-no-cudagraphs` | **`CONDITIONAL GO`** | Real `Audio VAE` decode is **`54.6 ms`** (not `0.55 s`!); pre-warm Inductor cache under `/home/chikaitian/` (`Fix 38-1`). |
| **`PROP-38B (1)`** | `mixw4_ffn` S2 + Async Rank-0 D2H | **`GO`** | Clean `-0.35–0.50 s/vid` win. |
| **`PROP-38B (2)`** | Asymmetric `FP8-Video / BF16-TA` P2P | **`NO-GO`** *(Probe First)* | Parallel full-duplex `batch_isend_irecv` makes FP8 ceiling `~0.03–0.04 s/vid`, not `0.15–0.24 s/vid` (`Fix 38-2`). |
| **`PROP-38C`** | Overlapped Wave-0 S1 + Parallel `ring.bin` Load | **`CONDITIONAL GO`** | Clean `~0.25–0.30 s/vid` win with strict S1→unload→VAE sequencing on `GPU 0` (`Fix 38-3`). |
| **`PROP-39`** | `12 GB Swap=18`, `8 GB Swap=46/50 + Compiled tile_bsz=2`, `Ref2VA MixW4-AG` | **`CONDITIONAL GO`** | `12 GB` `~9.6 GiB` (`GO`); `8 GB` compiled `tile_bsz=2` `~5.5–6.0 GiB` with `tile_bsz=1` fallback (`Fix 39-1`); no FL2VA `AS-SVD` on `Ref2VA` (`Fix 39-2`). |
| **`PROP-40A`** | L2-Chunked `to_out` + In-Place `residual_gate_add` + On-The-Fly `rmsnorm_adaln` | **`CONDITIONAL GO`** | Aliasing safe + bonus `-516.6 MiB` catch by freeing `q/k/v` BEFORE chunked `out` permute (`Fix 40-1`). |
| **`PROP-40B`** | Online-Softmax BF16 Zone-B1 SDPA | **`CONDITIONAL GO`** *(Pure PyTorch FlashAttn LSE!)* | Replace custom Triton kernel with 15-line `torch.ops.aten._scaled_dot_product_flash_attention` online LSE merge (`0.93 ms/qtr`, `max_abs_diff=2.4e-4`, `cos=0.999995`, `-516.6 MiB`) (`Fix 40-2`). |

---

## 1. Detailed Audit of `PROP-37` (`mixw4_ffn`, `mixw4_audioguard`, Joint `[Text|Audio]` `AS-SVD v3`)

### 1.1 Exact Byte Verification (`minimax_h3_fl2va_mixw4_t8_assvd_r16_ring.manifest.json`)
Measured directly from the live `v1.3.0` manifest (`50` blocks, **`10.9141 GiB`** total):
- Boundary INT8-attn block (`blk 0`): `attn.to_qkv = 121.18 MiB`, `attn.to_out.0 = 40.24 MiB`, `ff.net.0.proj = 84.13 MiB`, `ff.net.2 = 42.81 MiB`.
- Interior W4P2-attn block (`blk 10`): `attn.to_qkv = 66.92 MiB`, `attn.to_out.0 = 22.16 MiB` (`ff` identical).
- Exact per-block promotion deltas: `to_qkv: +54.26 MiB/blk`, `to_out.0: +18.08 MiB/blk`, full `attn: +72.34 MiB/blk`.
- **`mixw4_ffn_convrot`** (`46` interior blocks promoted to INT8 attn): `10.9141 + 46 × 72.34 / 1024 = 14.1637 GiB` — **EXACT MATCH**.
- **`mixw4_audioguard_convrot`** (`blocks 38..47 to_qkv` `+542.6 MiB` + `blocks 34..47 to_out.0` `+253.1 MiB` = `+795.7 MiB`): `11.6912 GiB` — **EXACT MATCH**. Fits `16 GB Swap=0` (`<= 14.98 GiB`) once `PROP-40A+40B` reclaims `-848+ MiB`.

### 1.2 Mandatory Fixes (`Fix 37-1` – `Fix 37-3`)
- **`Fix 37-1` (Non-Contiguous Layout Guard for `FL2VA` Keyframes & `Ref2VA`)**: `build_packed_sequence_layout` inserts `Condition Video Keyframes` (`tags==0`) between `Text` (`tags==1`) and `Audio` (`tags==2`) whenever `keyframe_anchors` is non-empty. In `_get_cached_audio_split()`, define `prot_mask = (tags != 0)` and check `is_contig = (p1 - p0) == int(prot_idx.numel())` so T2VA hits the zero-copy `[0:ta_len)` fast path while keyframe/Ref2VA cleanly uses the `index_select / index_copy_` fallback.
- **`Fix 37-2` (`AS-SVD` Scope Separation)**: Gate applying `_apply_as_svd_residual()` to `tags != 0` (`Text` rows) strictly on `meta.get("protect_scope") == "text_audio"`. Legacy `audio_only` `AS-SVD` remains scoped to `tags == 2`.
- **`Fix 37-3` (`16 GB` `AS-SVD v3` Rank Cap)**: Verify `16 GB Swap=0` stays `<= 14.85 GiB` under `max_mem_fraction=0.637` (`14.98 GiB`), or cap at `qkv=32 / out=16 / ff=24` (`+40 MiB`).

---

## 2. Detailed Audit of `PROP-38` (`5×4090` Sub-11.0s/video `PP4-MixW4-FFN`)

- **`Fix 38-1` (Inductor Cache Pre-Warming & Audio VAE Correction)**: Real `Audio VAE` decode is **`54.6 ms`** (not `0.55 s`). Pin `TORCHINDUCTOR_CACHE_DIR=/home/chikaitian/.cache/torch/inductor` and pre-warm `max-autotune-no-cudagraphs` once before timed runs (cold compile `60–120 s` exceeds ticks `0..15`).
- **`Fix 38-2` (`NO-GO` on FP8 P2P)**: Parallel full-duplex `dist.batch_isend_irecv` transfers `329.4 MiB` in `~23 ms/tick` (`~0.035 s/vid` ceiling for FP8 after cast overhead). Skip FP8 P2P unless measured CUDA event P2P time exceeds `30 ms/tick`.
- **`Fix 38-3` (Race-Free Overlapped Stage-1 + `ring.bin` Load)**: Encode Wave 0 (`prompts 0..3`, `~4 s`) on `GPU 0` in parallel with `ring.bin` shard loading on `GPUs 1..4`; launch Wave-0 ticks `0..15` while `GPU 0` finishes `prompts 4..29`, unloads `MC-ARA-8B-W4` (`< 512 MiB`), and loads/warms Video+Audio VAE during `t = 13..41 s`.

---

## 3. Detailed Audit of `PROP-39` (`12 GB`, `8 GB`, Native `Ref2VA MixW4-AudioGuard`)

- **`12 GB` (`Swap=18`, `<= 11.29 GiB`)**: Resident `blocks 0..31` = `7.12 GiB` (`AudioGuard` blocks `34..47` are offloaded!), Stage-2 peak `~9.5–9.8 GiB` -> **`GO`**.
- **`Fix 39-1` (`8 GB` Compiled `tile_bsz=2` VAE)**: Projected peak `~5.5–6.0 GiB <= 7.29 GiB`; fallback to `tile_bsz=1` (`~5.1 GiB`) if Inductor workspace spikes `> 7.10 GiB`.
- **`Fix 39-2` (`Ref2VA MixW4-AudioGuard`)**: NEVER attach FL2VA `AS-SVD` (`Fix 36-2`); keep neutral `[1,1,1,1]` gain.

---

## 4. Detailed Audit of `PROP-40` (`40A` + `40B`)

- **`Fix 40-1` (`PROP-40A` Bonus `-516.6 MiB` Catch)**: Delete `q_hnd, k_hnd, v_hnd` IMMEDIATELY after `veda(...)` BEFORE `to_out[0]` chunking, and slice `out[:, :, s:e, :].permute(0, 2, 1, 3).reshape(1, e - s, -1)` per `4096`-row chunk -> eliminates BOTH the `516.6 MiB` `flatten` copy AND `387.5 MiB` `attn_out` AND `387.5 MiB` `norm_hs2` (`100%` aliasing-safe!).
- **`Fix 40-2` (`PROP-40B` Pure PyTorch FlashAttn-2 LSE Merge — NO Custom Triton Kernel!)**: Live 4090 probe verified 15-line `torch.ops.aten._scaled_dot_product_flash_attention(q_ta, k_hnd[:, :, s0:s1], v_q_bf16, dropout_p=0.0, is_causal=False)[:2]` achieves **`0.930 ms/qtr` (`3.72 ms/blk`)**, **`max_abs_diff = 0.000244`**, **`cos = 0.9999948`**, **`12.8 MiB`** FP32 accumulators (`-503.8 MiB` peak VRAM, eliminates `16/12/8/6 GB` FP16-V audio truncation bug!).
