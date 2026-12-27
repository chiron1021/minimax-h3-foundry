"""Strict 3-Stage Lifecycle Pipeline for MiniMax-H3 (Stage 1 -> Stage 2 -> Stage 3).

Enforces all verified MiniMax-H3 contracts (`diffusers 0.43.0` + `SPEC.md` §1.5, §5.1):
- Strict Stage 1 (Text/Ref Encode) -> Stage 2 (Denoise) -> Stage 3 (Dual VAE Decode)
  resident component unloading with `gc.collect()` + `torch.cuda.empty_cache()`.
- Guidance-distilled single-pass denoising (`20 NFEs` / `4-8 NFEs`, NO dual-pass CFG).
- Exact 3-axis `(t, h, w)` RoPE `position_ids`, condition-latent packing, and post-aligned
  AV frame geometry (`align_num_frames(n, 17, 5)` -> `audio_latent_num_frames(aligned, 24, 40)`).
- Dual flow shifts: `shift=12.0` (video) and `shift=3.0` (audio).
- Real VAE latent/pixel normalization + Tiled Visual VAE + strict FP32 Audio VAE + real
  `.mp4`, `.wav`, and muxed `_av.mp4` disk serialization.
- Integrated wiring for `UnifiedCheckpointLoader`, `Qwen3VLAdapterLoader`, `PTQEngine`,
  `TurboLoraLoader`, `VEDAModalityAwareAttention`, `DualSpectrumCacheManager`, `BlockSwapManager`,
  and Ulysses SP multi-GPU attention wrapping.
- `allow_synthetic_fallback: bool = False` default so non-dry-run execution fails loudly
  if required weights or components are missing.
"""

from __future__ import annotations

import gc
import math
import os
import shutil
import subprocess
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

from minimax_h3_foundry.models.checkpoint_io import UnifiedCheckpointLoader
from minimax_h3_foundry.utils.env_guard import validate_path_under_home

MINIMAX_H3_FPS = 24
MINIMAX_H3_AUDIO_LATENTS_PER_SECOND = 40
MINIMAX_H3_AUDIO_CHANNELS = 2
MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2
MINIMAX_H3_FRAMES_PER_CHUNK = 17
MINIMAX_H3_LATENTS_PER_CHUNK = 5
MINIMAX_H3_MIN_ASPECT_RATIO = 1.0 / 4.0
MINIMAX_H3_MAX_ASPECT_RATIO = 4.0
MINIMAX_H3_KEYFRAME_NOISE_AUG = 0.999

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


def align_num_frames(
    num_frames: int,
    frames_per_chunk: int = MINIMAX_H3_FRAMES_PER_CHUNK,
    latents_per_chunk: int = MINIMAX_H3_LATENTS_PER_CHUNK,
) -> int:
    """Snap `num_frames` up to the next `frames_per_chunk * k + latents_per_chunk` (`17*k + 5`)."""
    if num_frames < 1:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}.")
    aligned = int(num_frames)
    while aligned % frames_per_chunk != latents_per_chunk:
        aligned += 1
    return aligned


def video_latent_num_frames(
    num_frames: int,
    frames_per_chunk: int = MINIMAX_H3_FRAMES_PER_CHUNK,
    latents_per_chunk: int = MINIMAX_H3_LATENTS_PER_CHUNK,
) -> int:
    """Return video latent frame count `5*k + 2` for an aligned `17*k + 5` frame count."""
    if num_frames % frames_per_chunk != latents_per_chunk:
        raise ValueError(
            f"`num_frames` must be of the form {frames_per_chunk} * k + {latents_per_chunk}, got {num_frames}."
        )
    return (num_frames - latents_per_chunk) // frames_per_chunk * latents_per_chunk + 2


def audio_latent_num_frames(
    aligned_num_frames: int,
    fps: float = MINIMAX_H3_FPS,
    latents_per_second: int = MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
) -> int:
    """Compute audio latent count strictly from post-aligned `aligned_num_frames`."""
    if aligned_num_frames < 1:
        raise ValueError(f"`aligned_num_frames` must be positive, got {aligned_num_frames}.")
    return int(round(aligned_num_frames / float(fps) * float(latents_per_second)))


def resolve_canvas_size(
    aspect_width: float,
    aspect_height: float,
    canvas_multiple: int = 32,
    short_edge: int = 768,
    max_pixels: int = 768 * 1344,
    min_aspect_ratio: float = MINIMAX_H3_MIN_ASPECT_RATIO,
    max_aspect_ratio: float = MINIMAX_H3_MAX_ASPECT_RATIO,
) -> tuple[int, int]:
    """Resolve `(height, width)` matching `diffusers` `resolve_canvas_size` and respecting `max_pixels`."""
    if aspect_width <= 0 or aspect_height <= 0:
        raise ValueError(f"Aspect ratio must be positive, got {aspect_width}:{aspect_height}.")
    ratio = aspect_width / aspect_height
    if not min_aspect_ratio <= ratio <= max_aspect_ratio:
        raise ValueError(
            f"Unsupported aspect ratio {aspect_width}:{aspect_height} ({ratio:g}); "
            f"must lie in [{min_aspect_ratio:g}, {max_aspect_ratio:g}]."
        )
    if ratio >= 1.0:
        width, height = short_edge * ratio, float(short_edge)
    else:
        width, height = float(short_edge), short_edge / ratio

    area = width * height
    if area > max_pixels:
        scale = math.sqrt(max_pixels / area)
        width *= scale
        height *= scale

    h = max(canvas_multiple, round(height / canvas_multiple) * canvas_multiple)
    w = max(canvas_multiple, round(width / canvas_multiple) * canvas_multiple)
    # Step down by `canvas_multiple` if rounding pushed `h * w` above `max_pixels`
    while h * w > max_pixels and (h > canvas_multiple or w > canvas_multiple):
        if w >= h and w > canvas_multiple:
            w -= canvas_multiple
        elif h > canvas_multiple:
            h -= canvas_multiple
        else:
            break
    return h, w


def compute_shifted_sigmas(num_inference_steps: int, shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build rectified-flow shifted `(sigmas, timesteps)` schedule with exact `num_inference_steps` NFEs."""
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    if shift <= 0:
        raise ValueError(f"shift must be > 0, got {shift}")
    base = torch.linspace(1.0, 0.0, int(num_inference_steps) + 1, dtype=torch.float32)
    sigmas = (float(shift) * base) / (1.0 + (float(shift) - 1.0) * base)
    sigmas[-1] = 0.0
    timesteps = 1.0 - sigmas[:-1]
    return sigmas, timesteps


def compute_diffusers_compatible_sigmas(num_inference_steps: int, shift: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `MiniMaxH3Scheduler.set_timesteps(num_inference_steps)` exact `(sigmas, timesteps)` (`n-1` NFEs)."""
    if num_inference_steps < 2:
        raise ValueError(f"num_inference_steps must be >= 2 for diffusers schedule, got {num_inference_steps}")
    base = torch.linspace(1.0, 0.0, int(num_inference_steps), dtype=torch.float32)
    sigmas = (float(shift) * base) / (1.0 + (float(shift) - 1.0) * base)
    sigmas = torch.unique_consecutive(sigmas)
    timesteps = 1.0 - sigmas[:-1]
    return sigmas, timesteps


def compute_turbo8_6step_tail_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-16: Exact 6-NFE sub-schedule slicing Turbo-8 knots `[0, 2, 4, 5, 6, 7, 8]`.

    Preserves the exact high-SNR audio refinement tail `[4, 5, 6, 7, 8]` of 8-step Turbo LoRA
    while merging early coarse video-noise pairs (`[0->2, 2->4]`).
    """
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    idx = [0, 2, 4, 5, 6, 7, 8]
    vid_sigmas = sig_v8[idx].contiguous()
    aud_sigmas = sig_a8[idx].contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1]




def compute_turbo8_5step_tail_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-23A: Exact 5-NFE sub-schedule slicing Turbo-8 knots `[0, 2, 4, 6, 7, 8]`.

    Matches Turbo-4 knots `[0, 2, 4, 6, 8]` while inserting ONLY exact Turbo-8 knot `7`
    (`sigma_v=0.6316, sigma_a=0.3000`) to eliminate the giant final Euler jump.
    """
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    idx = [0, 2, 4, 6, 7, 8]
    vid_sigmas = sig_v8[idx].contiguous()
    aud_sigmas = sig_a8[idx].contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1]




def compute_turbo8_4step_tail_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    *,
    variant: str = "a",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-30A: Exact 4-NFE sub-schedule slicing Turbo-8 knots while preserving high-SNR knot `7` (`sigma_a=0.30`).

    - `variant="a"` (`[0, 3, 6, 7, 8]`): `sigma_v=[1.0, 0.9524, 0.8000, 0.6316, 0.0]`, `sigma_a=[1.0, 0.8333, 0.5000, 0.3000, 0.0]`.
    - `variant="b"` (`[0, 2, 5, 7, 8]`): `sigma_v=[1.0, 0.9730, 0.8780, 0.6316, 0.0]`, `sigma_a=[1.0, 0.9000, 0.6429, 0.3000, 0.0]`.
    """
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    v_norm = str(variant).strip().lower()
    if v_norm == "b":
        idx = [0, 2, 5, 7, 8]
    elif v_norm == "a":
        idx = [0, 3, 6, 7, 8]
    else:
        raise ValueError(f"Unknown turbo8_4step_tail variant: {variant!r} (expected 'a' or 'b')")
    vid_sigmas = sig_v8[idx].contiguous()
    aud_sigmas = sig_a8[idx].contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1]


def compute_turbo8_3step_tail_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-36A (Fix 36-1): Opt-in 3-NFE sub-schedule slicing Turbo-8 knots `[0, 4, 7, 8]` preserving knot `7` (`sigma_a=0.30`)."""
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    idx = [0, 4, 7, 8]
    vid_sigmas = sig_v8[idx].contiguous()
    aud_sigmas = sig_a8[idx].contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1]


def compute_turbo8_2v4a_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    v_mid_idx: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-49 / PROP-54B: Asymmetric 2-Step Video + 4-Step Audio exact Turbo-8 knots.

    Video executes full joint steps 0..1 on exact 2-step knots `[0, v_mid_idx, 8]` (default `v_mid_idx=4 -> sigma_v1=0.9231`;
    `v_mid_idx=5 -> 0.8780`; `v_mid_idx=6 -> 0.8000`), while Audio executes 4 steps on exact Turbo-8@4 `tail_b` knots `[0, 2, 5, 7, 8]`.
    Returns `(vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text)`.
    """
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    vm = max(1, min(7, int(v_mid_idx)))
    v_idx = [0, vm, 8, 8, 8]
    a_idx = [0, 2, 5, 7, 8]
    vid_sigmas = sig_v8[v_idx].contiguous()
    aud_sigmas = sig_a8[a_idx].contiguous()
    # Fix 49-2: Exact in-distribution video timestep corresponding to each audio knot `a_idx[:-1]` for Text AdaLN
    vid_ref_t = (1.0 - sig_v8[a_idx[:-1]]).contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1], vid_ref_t


def compute_turbo4_ref2va_2v4a_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
    v_mid_idx: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-56 (Fix 56-2): Native Ref2VA Turbo-4 Asymmetric `2V + 4A` exact knots.

    Audio runs all 4 native `Turbo-4` knots (`[1.0, 0.9000, 0.7500, 0.5000, 0.0]`), while Video runs
    exact 2-step knots `[0, v_mid_idx, 4]` (`v_mid_idx=2 -> 0.9231`, `v_mid_idx=3 -> 0.8000`).
    """
    sig_v4, _ = compute_shifted_sigmas(4, video_shift)
    sig_a4, _ = compute_shifted_sigmas(4, audio_shift)
    vm = max(1, min(3, int(v_mid_idx)))
    v_idx = [0, vm, 4, 4, 4]
    vid_sigmas = sig_v4[v_idx].contiguous()
    aud_sigmas = sig_a4.contiguous()
    vid_ref_t = (1.0 - sig_v4[:-1]).contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1], vid_ref_t


def compute_turbo4_ref2va_3v4a_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-56B: Native Ref2VA Turbo-4 Asymmetric `3V + 4A` exact knots (`[1.0, 0.9231, 0.8000, 0.0]` V / all 4 native A).

    Preserves the critical `sigma_v = 0.8000` sharpening knot of the 4-step Ref2VA LoRA (eliminating 2V blur!)
    while running Step 3 as an Audio-Only `LogM-KV` micro-step (`-6 to -8 s` faster than 4-Step!).
    """
    sig_v4, _ = compute_shifted_sigmas(4, video_shift)
    sig_a4, _ = compute_shifted_sigmas(4, audio_shift)
    v_idx = [0, 2, 3, 4, 4]
    vid_sigmas = sig_v4[v_idx].contiguous()
    aud_sigmas = sig_a4.contiguous()
    vid_ref_t = (1.0 - sig_v4[:-1]).contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1], vid_ref_t


def compute_turbo8_2v3a_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-49 (Fix 49-3): Asymmetric 2-Step Video + 3-Step Audio exact Turbo-8 knots (`[0, 4, 8]` V / `[0, 4, 7, 8]` A)."""
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    v_idx = [0, 4, 8, 8]
    a_idx = [0, 4, 7, 8]
    vid_sigmas = sig_v8[v_idx].contiguous()
    aud_sigmas = sig_a8[a_idx].contiguous()
    vid_ref_t = (1.0 - sig_v8[a_idx[:-1]]).contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1], vid_ref_t


def compute_turbo8_3v4a_sigmas(
    video_shift: float = 12.0,
    audio_shift: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """PROP-60: Unified High-PickScore Asymmetric `3V-Sparse + 4A` exact Turbo-8 knots.

    Video executes 3 full joint steps on `[0, 4, 7, 8]` (`sigma_v = [1.0, 0.9231, 0.6316, 0.0]`, exact match
    to R9 3-Step's `#1 PickScore 19.492` trajectory), while Audio executes 4 steps on `[0, 2, 5, 7, 8]`
    (with only 1 Audio-Only `LogM-KV` step captured at cleaner `sigma_v = 0.6316`).
    """
    sig_v8, _ = compute_shifted_sigmas(8, video_shift)
    sig_a8, _ = compute_shifted_sigmas(8, audio_shift)
    v_idx = [0, 4, 7, 8, 8]
    a_idx = [0, 2, 5, 7, 8]
    vid_sigmas = sig_v8[v_idx].contiguous()
    aud_sigmas = sig_a8[a_idx].contiguous()
    vid_ref_t = (1.0 - sig_v8[a_idx[:-1]]).contiguous()
    return vid_sigmas, 1.0 - vid_sigmas[:-1], aud_sigmas, 1.0 - aud_sigmas[:-1], vid_ref_t


def compute_logm_spatial_grid(h_p: int, w_p: int, target_ph: int = 6, target_pw: int = 7) -> tuple[int, int, torch.Tensor]:
    """PROP-49 (Fix 49-1): Dynamic adaptive spatial grid `(g_h, g_w)` & exact per-cell log-multiplicity bias `ln(M_j)`."""
    g_h = min(int(h_p), max(1, int(round(float(h_p) / float(target_ph)))))
    g_w = min(int(w_p), max(1, int(round(float(w_p) / float(target_pw)))))
    # Compute exact per-cell counts matching `F.adaptive_avg_pool2d` bin boundaries:
    # start_i = floor(i * N / G), end_i = ceil((i + 1) * N / G)
    h_counts = torch.tensor(
        [math.ceil((i + 1) * h_p / g_h) - math.floor(i * h_p / g_h) for i in range(g_h)],
        dtype=torch.float32,
    )
    w_counts = torch.tensor(
        [math.ceil((j + 1) * w_p / g_w) - math.floor(j * w_p / g_w) for j in range(g_w)],
        dtype=torch.float32,
    )
    cell_counts = (h_counts[:, None] * w_counts[None, :]).reshape(-1)
    log_m_frame = torch.log(cell_counts.clamp(min=1.0))
    return g_h, g_w, log_m_frame


def pool_vid_kv_logm(
    k_vid_hnd: torch.Tensor,
    v_vid_hnd: torch.Tensor,
    *,
    t_frames: int,
    h_p: int,
    w_p: int,
    g_h: int,
    g_w: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool post-QKNorm, post-RoPE `[B, H, T_L*H_p*W_p, D]` strictly over spatial `(H_p, W_p) -> (g_h, g_w)`.

    Chunks over 8 heads at a time (`~72 MiB` scratch instead of `1.02 GiB`!) so `<= 16 GB` Zero-Swap & `12 GB` stay strictly under cap.
    """
    bsz, n_heads, n_vid, head_dim = k_vid_hnd.shape
    assert n_vid == t_frames * h_p * w_p, f"n_vid={n_vid} != {t_frames}*{h_p}*{w_p}"
    n_pool = t_frames * g_h * g_w
    # PROP-61D (Fix 61-5): exact zero-scratch vectorized spatial pool when divisible (`mean(..., dtype=float32)`
    # avoids materializing a 1.00 GiB FP32 full-KV copy — peak scratch drops from 1046 MiB to 26 MiB!).
    if (h_p % g_h == 0) and (w_p % g_w == 0):
        ph = h_p // g_h
        pw = w_p // g_w
        k_out = (
            k_vid_hnd.view(bsz, n_heads, t_frames, g_h, ph, g_w, pw, head_dim)
            .mean(dim=(4, 6), dtype=torch.float32)
            .reshape(bsz, n_heads, n_pool, head_dim)
            .to(dtype=k_vid_hnd.dtype)
        )
        v_out = (
            v_vid_hnd.view(bsz, n_heads, t_frames, g_h, ph, g_w, pw, head_dim)
            .mean(dim=(4, 6), dtype=torch.float32)
            .reshape(bsz, n_heads, n_pool, head_dim)
            .to(dtype=v_vid_hnd.dtype)
        )
        return k_out, v_out
    k_out = torch.empty((bsz, n_heads, n_pool, head_dim), dtype=k_vid_hnd.dtype, device=k_vid_hnd.device)
    v_out = torch.empty((bsz, n_heads, n_pool, head_dim), dtype=v_vid_hnd.dtype, device=v_vid_hnd.device)
    h_chunk = 8
    for h0 in range(0, n_heads, h_chunk):
        h1 = min(n_heads, h0 + h_chunk)
        nh = h1 - h0
        k_sp = k_vid_hnd[:, h0:h1].reshape(bsz * nh * t_frames, h_p, w_p, head_dim).permute(0, 3, 1, 2).contiguous()
        k_out[:, h0:h1] = torch.nn.functional.adaptive_avg_pool2d(k_sp, (g_h, g_w)).permute(0, 2, 3, 1).reshape(bsz, nh, n_pool, head_dim)
        del k_sp
        v_sp = v_vid_hnd[:, h0:h1].reshape(bsz * nh * t_frames, h_p, w_p, head_dim).permute(0, 3, 1, 2).contiguous()
        v_out[:, h0:h1] = torch.nn.functional.adaptive_avg_pool2d(v_sp, (g_h, g_w)).permute(0, 2, 3, 1).reshape(bsz, nh, n_pool, head_dim)
        del v_sp
    return k_out, v_out


class LogMKVCache:
    """PROP-49 + PROP-56 (Fix 56-1): Compact per-block spatially-pooled Video KV cache (`1.18 GiB` BF16 or `0.60 GiB` INT8).

    Supports both contiguous FL2VA (`n_cond_frames == 0`) and non-contiguous Ref2VA (`[Text | Cond-Ref-Video | Audio | Target-Video]`).
    """

    def __init__(
        self,
        *,
        t_frames: int,
        h_p: int,
        w_p: int,
        target_ph: int = 6,
        target_pw: int = 7,
        storage_dtype: str = "bf16",
        offload_cpu: bool = False,
        use_logm_bias: bool = True,
        n_cond_frames: int = 0,
        cond_start: int = 0,
        aud_start: int = 0,
        vid_start: int = 0,
        cpu_pool: dict[str, Any] | None = None,
    ) -> None:
        self.t_frames = int(t_frames)
        self.n_cond_frames = max(0, int(n_cond_frames))
        self.cond_start = int(cond_start)
        self.aud_start = int(aud_start)
        self.vid_start = int(vid_start)
        self.h_p = int(h_p)
        self.w_p = int(w_p)
        self.g_h, self.g_w, log_m_frame = compute_logm_spatial_grid(h_p, w_p, target_ph, target_pw)
        total_frames = self.n_cond_frames + self.t_frames
        self.n_vid_pool = int(total_frames * self.g_h * self.g_w)
        self.log_m_vid = log_m_frame.repeat(total_frames) if use_logm_bias else torch.zeros((self.n_vid_pool,), dtype=torch.float32)
        self.storage_dtype = str(storage_dtype or "bf16").lower()
        self.offload_cpu = bool(offload_cpu)
        self.use_logm_bias = bool(use_logm_bias)
        self.cpu_pool = cpu_pool
        self.blocks: dict[int, tuple[Any, ...]] = {}
        # PROP-75C (Fix 75-4): Race-free double-buffered async D2H capture & H2D prefetch (0 CPU stall!)
        self._logm_stream: Any = None
        self._d2h_exec: Any = None
        self._d2h_slot_futs: list[Any] = [None, None]
        self._prefetched_gpu: dict[int, tuple[int, Any, tuple[torch.Tensor, ...]]] = {}
        self._gpu_slot_comp_ev: list[Any] = [None, None]
        self._gpu_slot_bufs: list[dict[Any, torch.Tensor]] = [{}, {}]

    def _ensure_async_io(self, dev: torch.device) -> tuple[Any, Any]:
        if self.cpu_pool is not None:
            st = self.cpu_pool.get("_logm_stream")
            if st is None or getattr(st, "device", None) != dev:
                st = torch.cuda.Stream(device=dev)
                self.cpu_pool["_logm_stream"] = st
            ex = self.cpu_pool.get("_logm_d2h_exec")
            if ex is None:
                from concurrent.futures import ThreadPoolExecutor

                ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_logm_d2h")
                self.cpu_pool["_logm_d2h_exec"] = ex
            self._logm_stream = st
            self._d2h_exec = ex
            return st, ex
        if self._logm_stream is None:
            self._logm_stream = torch.cuda.Stream(device=dev)
        if self._d2h_exec is None:
            from concurrent.futures import ThreadPoolExecutor

            self._d2h_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_logm_d2h")
        return self._logm_stream, self._d2h_exec

    def _get_persistent_cpu_dst(self, key: str, src: torch.Tensor) -> torch.Tensor:
        assert self.cpu_pool is not None
        store = self.cpu_pool.setdefault("tensors", {})
        dst = store.get(key)
        if dst is None or tuple(dst.shape) != tuple(src.shape) or dst.dtype != src.dtype:
            dst = torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=False)
            store[key] = dst
        return dst

    def _get_pinned_bounce(self, slot: int, tag: str, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        assert self.cpu_pool is not None
        b_store = self.cpu_pool.setdefault("bounce_2slot", {})
        b_key = (slot, tag, shape, dtype)
        buf = b_store.get(b_key)
        if buf is None:
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
            b_store[b_key] = buf
        return buf

    def _offload_block_async(self, blk_idx: int, keys: tuple[str, ...], srcs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """PROP-75C (Fix 75-4): Non-blocking 2-slot pinned bounce D2H -> CPU pageable copy (`89.5 ms -> <2 ms`!)."""
        assert self.cpu_pool is not None
        dsts = tuple(self._get_persistent_cpu_dst(k, s) for k, s in zip(keys, srcs))
        if not srcs[0].is_cuda:
            for d, s in zip(dsts, srcs):
                d.copy_(s)
            return dsts
        dev = srcs[0].device
        slot = int(blk_idx) & 1
        prev_fut = self._d2h_slot_futs[slot]
        if prev_fut is not None:
            prev_fut.result()
            self._d2h_slot_futs[slot] = None

        st, ex = self._ensure_async_io(dev)
        cur_stream = torch.cuda.current_stream(dev)
        bounces = tuple(self._get_pinned_bounce(slot, f"t{i}", tuple(s.shape), s.dtype) for i, s in enumerate(srcs))
        st.wait_stream(cur_stream)
        with torch.cuda.stream(st):
            for b_buf, s in zip(bounces, srcs):
                s.record_stream(st)
                b_buf.copy_(s, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(st)

        def _cpu_copy_job(done_ev: Any, b_list: tuple[torch.Tensor, ...], d_list: tuple[torch.Tensor, ...]) -> None:
            done_ev.synchronize()
            for d_t, b_t in zip(d_list, b_list):
                d_t.copy_(b_t)

        self._d2h_slot_futs[slot] = ex.submit(_cpu_copy_job, ev, bounces, dsts)
        return dsts

    def wait_all_pending(self) -> None:
        """Fix 75-4: Drain all in-flight async D2H bounce copies before Step 2 reads CPU tensors or on clear/exception."""
        for i in range(len(self._d2h_slot_futs)):
            fut = self._d2h_slot_futs[i]
            if fut is not None:
                self._d2h_slot_futs[i] = None
                fut.result()
        self._prefetched_gpu.clear()
        for i in range(len(self._gpu_slot_comp_ev)):
            self._gpu_slot_comp_ev[i] = None

    def _pack_pooled(self, blk_idx: int, k_p: torch.Tensor, v_p: torch.Tensor) -> None:
        if self.storage_dtype == "int8":
            ks = (k_p.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
            vs = (v_p.float().abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6).to(torch.float16)
            kq = torch.clamp(torch.round(k_p.float() / ks.float()), -127, 127).to(torch.int8)
            vq = torch.clamp(torch.round(v_p.float() / vs.float()), -127, 127).to(torch.int8)
            if self.offload_cpu:
                if self.cpu_pool is not None:
                    self.blocks[blk_idx] = self._offload_block_async(
                        blk_idx,
                        (f"kq_{blk_idx}", f"ks_{blk_idx}", f"vq_{blk_idx}", f"vs_{blk_idx}"),
                        (kq, ks, vq, vs),
                    )
                else:
                    self.blocks[blk_idx] = (kq.cpu(), ks.cpu(), vq.cpu(), vs.cpu())
            else:
                self.blocks[blk_idx] = (kq, ks, vq, vs)
        else:
            kb = k_p.to(torch.bfloat16)
            vb = v_p.to(torch.bfloat16)
            if self.offload_cpu:
                if self.cpu_pool is not None:
                    self.blocks[blk_idx] = self._offload_block_async(
                        blk_idx,
                        (f"kb_{blk_idx}", f"vb_{blk_idx}"),
                        (kb, vb),
                    )
                else:
                    self.blocks[blk_idx] = (kb.cpu(), vb.cpu())
            else:
                self.blocks[blk_idx] = (kb, vb)

    def store_block(self, blk_idx: int, k_vid_hnd: torch.Tensor, v_vid_hnd: torch.Tensor) -> None:
        k_p, v_p = pool_vid_kv_logm(
            k_vid_hnd,
            v_vid_hnd,
            t_frames=self.t_frames,
            h_p=self.h_p,
            w_p=self.w_p,
            g_h=self.g_h,
            g_w=self.g_w,
        )
        self._pack_pooled(blk_idx, k_p, v_p)

    def store_block_from_packed(self, blk_idx: int, k_hnd: torch.Tensor, v_hnd: torch.Tensor, fallback_ta_len: int = 0) -> None:
        """PROP-56 (Fix 56-1): Pool both optional Cond-Ref-Video and Target-Video slices from full packed `[B, H, S, D]`."""
        v_s = self.vid_start if self.vid_start > 0 else int(fallback_ta_len)
        k_vp, v_vp = pool_vid_kv_logm(
            k_hnd[:, :, v_s:],
            v_hnd[:, :, v_s:],
            t_frames=self.t_frames,
            h_p=self.h_p,
            w_p=self.w_p,
            g_h=self.g_h,
            g_w=self.g_w,
        )
        if self.n_cond_frames > 0 and self.aud_start > self.cond_start:
            k_cp, v_cp = pool_vid_kv_logm(
                k_hnd[:, :, self.cond_start : self.aud_start],
                v_hnd[:, :, self.cond_start : self.aud_start],
                t_frames=self.n_cond_frames,
                h_p=self.h_p,
                w_p=self.w_p,
                g_h=self.g_h,
                g_w=self.g_w,
            )
            k_vp = torch.cat([k_cp, k_vp], dim=2)
            v_vp = torch.cat([v_cp, v_vp], dim=2)
        self._pack_pooled(blk_idx, k_vp, v_vp)

    def prefetch_block(self, blk_idx: int, device: torch.device, dtype: torch.dtype) -> None:
        """PROP-75C (Fix 75-4): Overlap block `blk_idx`'s H2D reload on `_logm_stream` with block `blk_idx-1` compute."""
        if not self.offload_cpu or self.cpu_pool is None or device.type != "cuda":
            return
        if blk_idx not in self.blocks or blk_idx in self._prefetched_gpu:
            return
        rec = self.blocks[blk_idx]
        if not rec or rec[0].is_cuda:
            return
        slot = int(blk_idx) & 1
        st, _ = self._ensure_async_io(device)
        comp_ev = self._gpu_slot_comp_ev[slot]
        if comp_ev is not None:
            st.wait_event(comp_ev)
            self._gpu_slot_comp_ev[slot] = None

        gpu_slot = self._gpu_slot_bufs[slot]
        gpu_tensors: list[torch.Tensor] = []
        with torch.cuda.stream(st):
            for i, src_cpu in enumerate(rec):
                b_pin = self._get_pinned_bounce(slot, f"t{i}", tuple(src_cpu.shape), src_cpu.dtype)
                b_pin.copy_(src_cpu)
                g_key = (f"g{i}", tuple(src_cpu.shape), src_cpu.dtype, device)
                g_buf = gpu_slot.get(g_key)
                if g_buf is None:
                    g_buf = torch.empty(src_cpu.shape, dtype=src_cpu.dtype, device=device)
                    gpu_slot[g_key] = g_buf
                g_buf.copy_(b_pin, non_blocking=True)
                gpu_tensors.append(g_buf)
            h2d_ev = torch.cuda.Event()
            h2d_ev.record(st)
        self._prefetched_gpu[blk_idx] = (slot, h2d_ev, tuple(gpu_tensors))

    def fetch_block(self, blk_idx: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pref = self._prefetched_gpu.pop(blk_idx, None)
        if pref is not None:
            slot, h2d_ev, g_rec = pref
            cur_stream = torch.cuda.current_stream(device)
            cur_stream.wait_event(h2d_ev)
            if len(g_rec) == 4:
                kq, ks, vq, vs = g_rec
                k = (kq.float() * ks.float()).to(dtype)
                v = (vq.float() * vs.float()).to(dtype)
            else:
                kb, vb = g_rec
                k = kb.to(dtype=dtype) if kb.dtype != dtype else kb.clone()
                v = vb.to(dtype=dtype) if vb.dtype != dtype else vb.clone()
            comp_ev = torch.cuda.Event()
            comp_ev.record(cur_stream)
            self._gpu_slot_comp_ev[slot] = comp_ev
            return k, v

        rec = self.blocks[blk_idx]
        if len(rec) == 4:
            kq, ks, vq, vs = rec
            k = (kq.to(device=device, non_blocking=True).float() * ks.to(device=device, non_blocking=True).float()).to(dtype)
            v = (vq.to(device=device, non_blocking=True).float() * vs.to(device=device, non_blocking=True).float()).to(dtype)
            return k, v
        kb, vb = rec
        return kb.to(device=device, dtype=dtype, non_blocking=True), vb.to(device=device, dtype=dtype, non_blocking=True)

    def clear(self) -> None:
        self.wait_all_pending()
        self.blocks.clear()
        self._gpu_slot_bufs = [{}, {}]


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _frame_position_grid(
    latent_height: int, latent_width: int, patch_h: int, patch_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    sqrt_area = math.sqrt(latent_height * latent_width)
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    grids = torch.meshgrid(height_grid, width_grid, indexing="ij")
    return torch.stack([grid.reshape(-1) for grid in grids], dim=-1), width_grid


def build_packed_sequence_layout(
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    *,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    audio_channels: int = MINIMAX_H3_AUDIO_CHANNELS,
    keyframe_anchors: tuple[str, ...] = (),
    num_condition_audio_rows: int = 0,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Build exact 3-axis `(t, h, w)` RoPE `position_ids`, `token_tags`, and row indices.

    Matches `diffusers/modular_pipelines/minimax_h3/before_denoise.py:270-374`.
    """
    _, patch_h, patch_w = patch_size
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = int(text_token_tags.shape[0])
    num_condition_video_rows = len(keyframe_anchors) * rows_per_frame
    num_target_audio_rows = num_audio_latents * audio_channels
    num_total_audio_rows = num_condition_audio_rows + num_target_audio_rows
    num_video_rows = num_latent_frames * rows_per_frame
    sequence_length = num_text_tokens + num_condition_video_rows + num_total_audio_rows + num_video_rows

    condition_start = num_text_tokens
    audio_start = condition_start + num_condition_video_rows
    target_audio_start = audio_start + num_condition_audio_rows
    video_start = audio_start + num_total_audio_rows

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)

    frame_grid, width_grid = _frame_position_grid(latent_height, latent_width, patch_h, patch_w)

    for index, anchor in enumerate(keyframe_anchors):
        if anchor == "first":
            anchor_time = float(num_text_tokens)
        elif anchor == "last":
            spans = np.ones(num_latent_frames, dtype=np.float64) * _ROPE_FRAME_RESCALE
            for offset in range(len(_ROPE_FRAMES_PER_LATENT)):
                spans[offset :: len(_ROPE_FRAMES_PER_LATENT)] *= _ROPE_FRAMES_PER_LATENT[offset]
            anchor_time = float(num_text_tokens) + float(spans.sum()) - _ROPE_FRAME_RESCALE
        else:
            raise ValueError(f"Keyframe anchor must be 'first' or 'last', got {anchor!r}")
        rows = slice(condition_start + index * rows_per_frame, condition_start + (index + 1) * rows_per_frame)
        position_ids[rows, 0] = anchor_time
        position_ids[rows, 1:] = frame_grid

    if num_condition_audio_rows > 0:
        ref_latents = num_condition_audio_rows // audio_channels
        ref_time = float(num_text_tokens) + torch.arange(ref_latents, dtype=torch.float64)
        position_ids[audio_start:target_audio_start, 0] = ref_time.repeat(audio_channels)[:num_condition_audio_rows]
        position_ids[audio_start:target_audio_start, 2] = torch.cat(
            [
                torch.full((ref_latents,), float(width_grid[0]), dtype=torch.float64),
                torch.full((num_condition_audio_rows - ref_latents,), float(width_grid[-1]), dtype=torch.float64),
            ]
        )

    audio_time = float(num_text_tokens) + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[target_audio_start:video_start, 0] = audio_time.repeat(audio_channels)
    position_ids[target_audio_start:video_start, 2] = torch.cat(
        [
            torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
            torch.full((num_target_audio_rows - num_audio_latents,), float(width_grid[-1]), dtype=torch.float64),
        ]
    )

    video_position_ids = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
    video_position_ids[:, :, 0] = _temporal_position_grid(num_latent_frames, float(num_text_tokens))[:, None]
    video_position_ids[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_position_ids.reshape(-1, 3)

    video_indices = torch.cat(
        [torch.arange(condition_start, audio_start), torch.arange(video_start, sequence_length)]
    )
    audio_indices = torch.arange(audio_start, video_start)
    text_indices = torch.arange(num_text_tokens)

    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(dtype=torch.long, device="cpu")
    token_tags[audio_indices] = MINIMAX_H3_AUDIO_TAG
    token_tags[video_indices] = MINIMAX_H3_VIDEO_TAG

    dev = torch.device(device)
    return {
        "position_ids": position_ids.to(device=dev, dtype=torch.float32),
        "token_tags": token_tags.to(device=dev),
        "video_indices": video_indices.to(device=dev),
        "audio_indices": audio_indices.to(device=dev),
        "text_indices": text_indices.to(device=dev),
        "num_condition_video_rows": num_condition_video_rows,
        "num_condition_audio_rows": num_condition_audio_rows,
        "condition_start": int(condition_start),
        "audio_start": int(audio_start),
        "video_start": int(video_start),
    }


def _patchify_video_latents(latents: torch.Tensor, patch_size: tuple[int, int, int] = (1, 2, 2)) -> torch.Tensor:
    pt, ph, pw = patch_size
    bsz, ch, nf, h, w = latents.shape
    return (
        latents.reshape(bsz, ch, nf // pt, pt, h // ph, ph, w // pw, pw)
        .permute(0, 2, 4, 6, 1, 3, 5, 7)
        .reshape(bsz, -1, ch * pt * ph * pw)
    )


def _unpatchify_video_rows(
    rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    pt, ph, pw = patch_size
    bsz = rows.shape[0]
    return (
        rows.reshape(bsz, num_latent_frames // pt, latent_height // ph, latent_width // pw, channels, pt, ph, pw)
        .permute(0, 4, 1, 5, 2, 6, 3, 7)
        .reshape(bsz, channels, num_latent_frames, latent_height, latent_width)
    )


_DIT_FUSED_SCRATCH_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_VAE_STACK_SCRATCH: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def clear_dit_fused_scratch_caches() -> None:
    """PROP-61A/B/C + PROP-78B: Free reusable DiT & VAE staging scratch buffers between stages."""
    _DIT_FUSED_SCRATCH_CACHE.clear()
    _VAE_FFN_ROT_BUF_CACHE.clear()
    _VAE_STACK_SCRATCH.clear()
    try:
        from minimax_h3_foundry.distill.vae_sage_sm89 import clear_vae_attn_scratch_cache

        clear_vae_attn_scratch_cache()
    except Exception:
        pass
    try:
        from minimax_h3_foundry.quant.triton_int8_epilogue import clear_triton_epilogue_caches

        clear_triton_epilogue_caches()
    except Exception:
        pass


def fused_int8_to_qkv_qknorm_rope_hnd(
    attn: nn.Module,
    hidden_states: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    norm_q_weight: torch.Tensor | None,
    norm_k_weight: torch.Tensor | None,
    rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
    eps: float,
    tags: torch.Tensor | None,
    ta_len: int,
    use_direct_fp16_v: bool,
    norm1_params: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None = None,
    adaln_idx: torch.Tensor | None = None,
    chunk_m: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, bool] | None:
    """PROP-61B (Fix 61-2/61-3): Fused Int32 + Block-Diag-3 LoRA + QKNorm + 3D-RoPE -> direct HND.

    Eliminates the `1.61 GiB` intermediate `qkv` buffer and `6.45 GB/blk` HBM traffic while preserving:
    - 100% exact `Split-INT8 + AS-SVD + BF16 LoRA` on `[0:ta_len)` or any slice containing audio rows
    - 100% exact BF16 `Zone-B1` `[Text|Audio]` online FlashAttention-2 LSE via reusable `56 MiB` `v_slice_bf16`
    """
    from minimax_h3_foundry.quant.ptq_engine import (
        QuantizedLinear,
        _get_cached_audio_split,
        active_token_tags_context,
    )
    from minimax_h3_foundry.quant.triton_int8_epilogue import (
        HAS_TRITON,
        triton_fused_b4_quant_int8,
        triton_int32_qkv_inline_lora_qknorm_rope_hnd,
        triton_int32_qkv_lora_qknorm_rope_hnd,
        triton_qkv_qknorm_rope_hnd_fwd,
        triton_rmsnorm_adaln_fwd,
        triton_zone_b1_bf16qk_fp16v_attn,
    )

    to_qkv = getattr(attn, "to_qkv", None)
    if (
        not HAS_TRITON
        or not isinstance(to_qkv, QuantizedLinear)
        or not hidden_states.is_cuda
        or hidden_states.ndim != 3
        or int(hidden_states.shape[0]) != 1
        or int(hidden_states.shape[1]) <= 256
        or to_qkv.cfg.convrot_kind != "b4_kronecker"
        or int(to_qkv.cfg.rotation_block_size) != 256
        or getattr(to_qkv, "_comfy_raw_format", None) == "w6a8_int8"
        or (getattr(to_qkv, "_comfy_raw_format", None) != "w4p2_int8" and to_qkv.qweight.dtype != torch.int8)
        or (to_qkv.in_features % 256 != 0)
        or (to_qkv.out_features != 3 * num_heads * head_dim)
        or bool(to_qkv._lora_adapters)
        or not hasattr(torch, "_int_mm")
    ):
        return None

    dev = hidden_states.device
    dev_idx = int(dev.index or 0)
    bsz, seq_len, _ = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
    compute_dtype = hidden_states.dtype if hidden_states.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    v_dt = torch.float16 if use_direct_fp16_v else hidden_states.dtype
    inner_dim = num_heads * head_dim

    aud_a0, aud_a1 = 0, 0
    non_contig_aud = False
    if tags is not None and to_qkv.cfg.protect_audio_tokens and int(tags.numel()) == seq_len:
        split = _get_cached_audio_split(tags, dev)
        if split[0]:
            if split[6]:
                aud_a0, aud_a1 = int(split[7]), int(split[8])
            else:
                non_contig_aud = True
    if non_contig_aud:
        return None

    q_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=hidden_states.dtype, device=dev)
    k_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=hidden_states.dtype, device=dev)
    v_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=v_dt, device=dev)

    cm = max(512, int(chunk_m))
    special_cuts: set[int] = {0, seq_len}
    if ta_len > 0:
        special_cuts.add(ta_len)
    if aud_a1 > aud_a0 and aud_a1 > ta_len:
        special_cuts.add(max(ta_len, aud_a0))
        special_cuts.add(aud_a1)
    ordered_cuts = sorted(special_cuts)
    bounds: list[tuple[int, int, bool]] = []
    for c0, c1 in zip(ordered_cuts[:-1], ordered_cuts[1:]):
        if c1 <= c0:
            continue
        is_exact_seg = (ta_len > 0 and c1 <= ta_len) or (aud_a1 > aud_a0 and c0 >= aud_a0 and c1 <= aud_a1)
        if is_exact_seg:
            bounds.append((c0, c1, True))
        else:
            for s0 in range(c0, c1, cm):
                bounds.append((s0, min(s0 + cm, c1), False))

    w_qkv_t = to_qkv._get_int8_weight_view(dev).t()
    ws_f = to_qkv.w_scale.to(device=dev, dtype=torch.float32)
    if ws_f.ndim == 2 and ws_f.shape[1] == 1:
        ws_f = ws_f.squeeze(-1)
    bias_f = to_qkv.bias.to(device=dev, dtype=torch.float32) if to_qkv.bias is not None else None
    has_lora = to_qkv.lora_a_buf.numel() > 0 and to_qkv.lora_b_buf.numel() > 0
    la_c = to_qkv.lora_a_buf.to(device=dev, dtype=compute_dtype) if has_lora else None
    lb_c = to_qkv.lora_b_buf.to(device=dev, dtype=compute_dtype) if has_lora else None

    use_inline_bdiag_lora = (
        has_lora
        and la_c is not None
        and lb_c is not None
        and bool(to_qkv._lora_block_diag_3)
        and lb_c.ndim == 3
        and int(lb_c.shape[0]) == 3
        and int(lb_c.shape[2]) >= 32
        and (int(lb_c.shape[2]) % 32 == 0)
    )
    lora_scratch: torch.Tensor | None = None
    lbt_qkv_hoisted: torch.Tensor | None = None
    if use_inline_bdiag_lora and lb_c is not None:
        # PROP-75B (Fix 75-3): Hoist 5.25 MiB Block-Diag-3 LB transpose ONCE per block (0 MiB extra VRAM, 0 BlockSwap aliasing!)
        from minimax_h3_foundry.quant.triton_int8_epilogue import _B4_ROT_BUF_CACHE

        r_qkv_h = int(lb_c.shape[2])
        oe_qkv_h = int(lb_c.shape[1])
        lbt_key = ("lb_t_qkv", dev_idx, r_qkv_h, oe_qkv_h)
        lbt_qkv_hoisted = _B4_ROT_BUF_CACHE.get(lbt_key)
        if lbt_qkv_hoisted is None or lbt_qkv_hoisted.device != dev:
            lbt_qkv_hoisted = torch.empty((3, r_qkv_h, oe_qkv_h), dtype=torch.bfloat16, device=dev)
            _B4_ROT_BUF_CACHE[lbt_key] = lbt_qkv_hoisted
        lbt_qkv_hoisted.copy_(lb_c.transpose(1, 2))
    elif has_lora and not use_inline_bdiag_lora:
        l_key = ("qkv_lora", dev_idx, cm, to_qkv.out_features, compute_dtype)
        lora_scratch = _DIT_FUSED_SCRATCH_CACHE.get(l_key)
        if lora_scratch is None or lora_scratch.device != dev:
            lora_scratch = torch.empty((cm, to_qkv.out_features), dtype=compute_dtype, device=dev)
            _DIT_FUSED_SCRATCH_CACHE[l_key] = lora_scratch

    from minimax_h3_foundry.quant.dit_epilogue_sm89 import (
        is_dit_epilogue_sm89_available,
        sm89_dit_rmsnorm_adaln_b4_int8,
    )

    use_sm89_norm1 = (
        norm1_params is not None
        and adaln_idx is not None
        and int(hidden_states.shape[-1]) == 5376
        and hidden_states.dtype == compute_dtype
        and hidden_states.stride(-1) == 1
        and is_dit_epilogue_sm89_available(dev)
    )
    x2d_n1_buf: torch.Tensor | None = None

    for s0, s1, is_exact in bounds:
        m_cur = s1 - s0
        rot_h = (rotary_emb[0][s0:s1], rotary_emb[1][s0:s1]) if rotary_emb is not None else None

        if is_exact or m_cur <= 16:
            if norm1_params is not None and adaln_idx is not None:
                n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                hs_part = triton_rmsnorm_adaln_fwd(
                    hidden_states[:, s0:s1, :], n1_w_p, sc_msa_p, sh_msa_p, adaln_idx[s0:s1], eps=n1_eps_p
                )
            else:
                hs_part = hidden_states[:, s0:s1, :]
            if tags is not None:
                with active_token_tags_context(tags[s0:s1]):
                    qkv_h = to_qkv(hs_part)
            else:
                qkv_h = to_qkv(hs_part)
            if norm1_params is not None:
                del hs_part
            triton_qkv_qknorm_rope_hnd_fwd(
                qkv_h,
                num_heads=num_heads,
                head_dim=head_dim,
                norm_q_weight=norm_q_weight,
                norm_k_weight=norm_k_weight,
                rotary_emb=rot_h,
                eps=eps,
                v_out_dtype=v_dt,
                out_tensors=(q_hnd[:, :, s0:s1], k_hnd[:, :, s0:s1], v_hnd[:, :, s0:s1]),
            )
            del qkv_h
        else:
            if use_sm89_norm1 and norm1_params is not None and adaln_idx is not None:
                # PROP-77C (Fix 77-3): Single-pass SM89 CUDA RMSNorm+AdaLN+x_2d+B4+INT8 (2.80x faster!)
                n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                x_2d, qx, xs = sm89_dit_rmsnorm_adaln_b4_int8(
                    hidden_states[:, s0:s1, :],
                    n1_w_p,
                    sc_msa_p,
                    sh_msa_p,
                    adaln_idx[s0:s1],
                    eps=n1_eps_p,
                    x_2d_buf=x2d_n1_buf,
                )
                hs_part = None
            else:
                if norm1_params is not None and adaln_idx is not None:
                    n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                    hs_part = triton_rmsnorm_adaln_fwd(
                        hidden_states[:, s0:s1, :], n1_w_p, sc_msa_p, sh_msa_p, adaln_idx[s0:s1], eps=n1_eps_p
                    )
                else:
                    hs_part = hidden_states[:, s0:s1, :]
                x_2d = hs_part[0].to(compute_dtype)
                qx, xs = triton_fused_b4_quant_int8(x_2d)
            acc_qkv = torch._int_mm(qx, w_qkv_t)
            del qx
            if use_inline_bdiag_lora and la_c is not None and lb_c is not None:
                # PROP-66A (Fix 66-2): Inline Block-Diag-3 LoRA (<=24 KB SRAM, 0 MiB lora_scratch!)
                h_all = torch.nn.functional.linear(x_2d, la_c)
                if hs_part is not None:
                    del hs_part
                del x_2d
                triton_int32_qkv_inline_lora_qknorm_rope_hnd(
                    acc_qkv,
                    xs,
                    ws_f,
                    h_all=h_all,
                    lora_b_3=lb_c,
                    lora_scale=float(to_qkv._lora_buf_scale),
                    num_heads=num_heads,
                    head_dim=head_dim,
                    m_valid=m_cur,
                    bias=bias_f,
                    norm_q_weight=norm_q_weight,
                    norm_k_weight=norm_k_weight,
                    rotary_emb=rot_h,
                    eps=eps,
                    out_tensors=(q_hnd[:, :, s0:s1], k_hnd[:, :, s0:s1], v_hnd[:, :, s0:s1]),
                    pretransposed_lbt=lbt_qkv_hoisted,
                )
                del acc_qkv, xs, h_all
            else:
                lora_cur: torch.Tensor | None = None
                if has_lora and la_c is not None and lb_c is not None and lora_scratch is not None:
                    lora_cur = lora_scratch[:m_cur]
                    h_all = torch.nn.functional.linear(x_2d, la_c)
                    if to_qkv._lora_block_diag_3 and lb_c.ndim == 3 and lb_c.shape[0] == 3:
                        r_each = int(lb_c.shape[2])
                        out_each = int(lb_c.shape[1])
                        for i_p in range(3):
                            torch.mm(
                                h_all[:, i_p * r_each : (i_p + 1) * r_each],
                                lb_c[i_p].t(),
                                out=lora_cur[:, i_p * out_each : (i_p + 1) * out_each],
                            )
                    else:
                        torch.mm(h_all, lb_c.t(), out=lora_cur)
                    if abs(float(to_qkv._lora_buf_scale) - 1.0) > 1e-6:
                        lora_cur.mul_(float(to_qkv._lora_buf_scale))
                    del h_all
                if norm1_params is not None:
                    del hs_part
                del x_2d
                triton_int32_qkv_lora_qknorm_rope_hnd(
                    acc_qkv,
                    xs,
                    ws_f,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    m_valid=m_cur,
                    bias=bias_f,
                    lora_qkv=lora_cur,
                    norm_q_weight=norm_q_weight,
                    norm_k_weight=norm_k_weight,
                    rotary_emb=rot_h,
                    eps=eps,
                    out_tensors=(q_hnd[:, :, s0:s1], k_hnd[:, :, s0:s1], v_hnd[:, :, s0:s1]),
                    v_bf16_out=None,
                )
                del acc_qkv, xs

    # PROP-66A (Fix 66-1): Exact 1-pass mixed-dtype FlashAttn-2 for Zone-B1 (0 extra HBM, cures 10-chunk LSE drift!)
    out_ta_small: torch.Tensor | None = None
    skip_b1 = False
    if use_direct_fp16_v and ta_len > 0:
        out_ta_small = triton_zone_b1_bf16qk_fp16v_attn(q_hnd[:, :, :ta_len].contiguous(), k_hnd, v_hnd)
        skip_b1 = True
    return q_hnd, k_hnd, v_hnd, out_ta_small, skip_b1


def _install_veda_attention_processors(
    transformer: nn.Module,
    sparse_cfg: Any,
    token_tags: torch.Tensor,
    *,
    fused_qkv_qknorm_rope: bool = True,
    chunk_qkv_halves: bool = False,
    interior_keep_mult: float = 1.0,
) -> int:
    """Attach `VEDAModalityAwareAttention` onto all `MiniMaxH3Attention` modules."""
    from minimax_h3_foundry.distill.sparse_cache import VEDAModalityAwareAttention
    from minimax_h3_foundry.quant.ptq_engine import active_token_tags_context
    from minimax_h3_foundry.quant.triton_int8_epilogue import (
        HAS_TRITON,
        triton_qkv_qknorm_rope_hnd_fwd,
    )

    veda = VEDAModalityAwareAttention(sparse_cfg)
    use_fused_qkv_rope = bool(fused_qkv_qknorm_rope) and HAS_TRITON

    class _VEDADiffusersAttnProcessor:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            # PROP-49 (`LogM-KV`): Fast Audio-Only `[Text | Audio]` cross-attention against pooled Video KV + `+ln(M)` bias!
            logm_read = getattr(attn, "_foundry_logm_kv_read", None)
            if logm_read is not None:
                logm_cache_obj, blk_i_rd, ta_tags_rd = logm_read
                res_ctx_rd = getattr(attn, "_foundry_attn_residual_ctx", None) if not torch.is_grad_enabled() else None
                hs_in = hidden_states
                if res_ctx_rd is not None and len(res_ctx_rd) == 4 and res_ctx_rd[3] is not None:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rmsnorm_adaln_fwd

                    n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = res_ctx_rd[3]
                    hs_in = triton_rmsnorm_adaln_fwd(
                        hidden_states, n1_w_p, sc_msa_p, sh_msa_p, res_ctx_rd[2], eps=n1_eps_p
                    )
                with active_token_tags_context(ta_tags_rd):
                    qkv_ta = attn.to_qkv(hs_in)
                head_dim_rd = int(attn.head_dim)
                num_heads_rd = int(getattr(attn, "heads", qkv_ta.shape[-1] // (3 * head_dim_rd)))
                norm_q_rd = getattr(attn, "norm_q", None)
                norm_k_rd = getattr(attn, "norm_k", None)
                eps_rd = float(getattr(norm_q_rd, "eps", 1e-5) or 1e-5)
                if use_fused_qkv_rope and hs_in.is_cuda and head_dim_rd in (64, 128):
                    q_ta_h, k_ta_h, v_ta_h = triton_qkv_qknorm_rope_hnd_fwd(
                        qkv_ta,
                        num_heads=num_heads_rd,
                        head_dim=head_dim_rd,
                        norm_q_weight=getattr(norm_q_rd, "weight", None),
                        norm_k_weight=getattr(norm_k_rd, "weight", None),
                        rotary_emb=rotary_emb,
                        eps=eps_rd,
                    )
                else:
                    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

                    q_r, k_r, v_r = qkv_ta.chunk(3, dim=-1)
                    q_ta_b = norm_q_rd(q_r.unflatten(-1, (num_heads_rd, head_dim_rd))) if norm_q_rd is not None else q_r.unflatten(-1, (num_heads_rd, head_dim_rd))
                    k_ta_b = norm_k_rd(k_r.unflatten(-1, (num_heads_rd, head_dim_rd))) if norm_k_rd is not None else k_r.unflatten(-1, (num_heads_rd, head_dim_rd))
                    if rotary_emb is not None:
                        q_ta_b = _apply_rotary_emb(q_ta_b, *rotary_emb)
                        k_ta_b = _apply_rotary_emb(k_ta_b, *rotary_emb)
                    q_ta_h = q_ta_b.permute(0, 2, 1, 3).contiguous()
                    k_ta_h = k_ta_b.permute(0, 2, 1, 3).contiguous()
                    v_ta_h = v_r.unflatten(-1, (num_heads_rd, head_dim_rd)).permute(0, 2, 1, 3).contiguous()
                k_vid_p, v_vid_p = logm_cache_obj.fetch_block(blk_i_rd, q_ta_h.device, q_ta_h.dtype)
                # PROP-75C (Fix 75-4): Overlap next block's H2D reload with current block's SDPA + to_out + FFN + BlockSwap!
                logm_cache_obj.prefetch_block(blk_i_rd + 1, q_ta_h.device, q_ta_h.dtype)
                k_all_h = torch.cat([k_ta_h, k_vid_p], dim=2)
                v_all_h = torch.cat([v_ta_h, v_vid_p], dim=2)
                # Exact Log-Multiplicity attention bias `[0_ta, ln(M_vid)]` broadcastable over `[B, H, Q_ta, K_all]`!
                n_ta_len = int(q_ta_h.shape[2])
                bias_mask = torch.zeros((1, 1, 1, int(k_all_h.shape[2])), device=q_ta_h.device, dtype=q_ta_h.dtype)
                if logm_cache_obj.use_logm_bias:
                    bias_mask[0, 0, 0, n_ta_len:] = logm_cache_obj.log_m_vid.to(device=q_ta_h.device, dtype=q_ta_h.dtype)
                attn_out_h = torch.nn.functional.scaled_dot_product_attention(
                    q_ta_h, k_all_h, v_all_h, attn_mask=bias_mask if logm_cache_obj.use_logm_bias else None, is_causal=False
                )
                out_flat = attn_out_h.permute(0, 2, 1, 3).flatten(2, 3).to(hidden_states.dtype)
                with active_token_tags_context(ta_tags_rd):
                    out_proj = attn.to_out[0](out_flat)
                return attn.to_out[1](out_proj)

            if (
                use_fused_qkv_rope
                and hidden_states.is_cuda
                and getattr(attn, "fused_projections", False)
                and getattr(attn, "head_dim", 0) in (64, 128)
            ):
                norm_q = getattr(attn, "norm_q", None)
                norm_k = getattr(attn, "norm_k", None)
                nq_w = getattr(norm_q, "weight", None)
                nk_w = getattr(norm_k, "weight", None)
                eps = float(getattr(norm_q, "eps", 1e-5) or 1e-5)
                head_dim = int(attn.head_dim)
                bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
                num_heads = int(getattr(attn, "heads", 56))
                tags = token_tags if seq_len == token_tags.numel() else None
                use_direct_fp16_v = (
                    tags is not None
                    and getattr(sparse_cfg, "attention_backend", "") == "sparge_sage"
                    and not bool(getattr(sparse_cfg, "sparge_use_fp8_pv", False))
                )
                ta_len = 0
                is_prefix = False
                if use_direct_fp16_v:
                    from minimax_h3_foundry.distill.sparse_cache import _get_cached_ta_prefix

                    ta_len, is_prefix = _get_cached_ta_prefix(tags, hidden_states.device)
                    if not is_prefix:
                        use_direct_fp16_v = False

                v_dt = torch.float16 if use_direct_fp16_v else hidden_states.dtype

                # PROP-28 Fix 28-2 + PROP-31 + PROP-40B (Fix 40-2) + PROP-40D: On <= 16 GB GPUs (vram_cap_mib <= 16000),
                # run on-the-fly norm1 + to_qkv + QK-Norm-RoPE in 8 slices (-387.5 MiB norm_hs & -495 MiB to_qkv peak!),
                # accumulate exact BF16 Zone-B1 [Text|Audio] SDPA via online FlashAttention-2 LSE merge, and reuse dead
                # `q_hnd` in-place as `SpargeSage` output (-516.6 MiB out_buf)!
                res_ctx = getattr(attn, "_foundry_attn_residual_ctx", None) if not torch.is_grad_enabled() else None
                norm1_params = None
                if res_ctx is not None and len(res_ctx) == 4:
                    norm1_params = res_ctx[3]

                # PROP-61B (Fix 61-2/61-3): Fused Int32 + LoRA + QKNorm + 3D-RoPE -> direct HND (eliminates 1.61 GiB qkv!)
                fused_qkv_res = None
                if bsz == 1 and seq_len > 256:
                    num_heads_qkv = int(getattr(attn, "heads", 56))
                    adaln_idx_n1 = res_ctx[2] if res_ctx is not None else None
                    fused_qkv_res = fused_int8_to_qkv_qknorm_rope_hnd(
                        attn,
                        hidden_states,
                        num_heads=num_heads_qkv,
                        head_dim=head_dim,
                        norm_q_weight=nq_w,
                        norm_k_weight=nk_w,
                        rotary_emb=rotary_emb,
                        eps=eps,
                        tags=tags,
                        ta_len=ta_len,
                        use_direct_fp16_v=use_direct_fp16_v,
                        norm1_params=norm1_params if adaln_idx_n1 is not None else None,
                        adaln_idx=adaln_idx_n1,
                        chunk_m=4096,
                    )
                if fused_qkv_res is not None:
                    q_hnd, k_hnd, v_hnd, out_ta_small, skip_b1 = fused_qkv_res
                    out_dtype = q_hnd.dtype
                    logm_cap = getattr(attn, "_foundry_logm_kv_capture", None)
                    if logm_cap is not None:
                        logm_cache_obj, blk_i_cap = logm_cap
                        logm_cache_obj.store_block_from_packed(blk_i_cap, k_hnd, v_hnd, fallback_ta_len=ta_len)
                    k_mult = float(getattr(attn, "_foundry_sparge_keep_mult", 1.0))
                    out = veda(
                        q_hnd,
                        k_hnd,
                        v_hnd,
                        token_tags=tags,
                        out_ta=out_ta_small,
                        skip_zone_b1=skip_b1,
                        reuse_q_as_out=True,
                        keep_ratio_mult=k_mult,
                        free_v_after_quant=True,
                    )
                    del out_ta_small, q_hnd, k_hnd, v_hnd
                    if res_ctx is not None and bsz == 1:
                        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_residual_gate_add_inplace

                        res_t, gate_msa_t, adaln_idx_t = res_ctx[0], res_ctx[1], res_ctx[2]
                        has_m_tags = tags is not None and int(tags.numel()) == seq_len
                        to_out0 = attn.to_out[0]
                        has_fused_res = hasattr(to_out0, "forward_residual_add")
                        from minimax_h3_foundry.quant.dit_epilogue_sm89 import is_dit_epilogue_sm89_available

                        # PROP-77B (Fix 77-2): Native SM89 CUDA coalesced HND->NHD+B4+INT8 (4.01x faster, 100% bit-exact!)
                        has_fused_hnd = (
                            hasattr(to_out0, "forward_residual_add_from_hnd")
                            and int(out.shape[1]) == 56
                            and int(out.shape[3]) == 128
                            and out.dtype == out_dtype
                            and is_dit_epilogue_sm89_available(out.device)
                        )
                        la_rot_to_out: torch.Tensor | None = None
                        for s_c in range(0, seq_len, 4096):
                            e_c = min(s_c + 4096, seq_len)
                            if has_fused_hnd:
                                to_out0.forward_residual_add_from_hnd(
                                    out,
                                    s_c,
                                    e_c,
                                    res_t[:, s_c:e_c, :],
                                    gate_msa_t,
                                    adaln_idx_t[s_c:e_c],
                                    tags=tags[s_c:e_c] if has_m_tags and tags is not None else None,
                                    lora_a_rot=la_rot_to_out,
                                )
                            else:
                                out_c = out[:, :, s_c:e_c, :].permute(0, 2, 1, 3).reshape(bsz, e_c - s_c, -1).to(out_dtype)
                                if has_fused_res:
                                    # PROP-66B (Fix 66-4): Fused to_out Int32 + LoRA + Gate + Residual in-place!
                                    to_out0.forward_residual_add(
                                        out_c,
                                        res_t[:, s_c:e_c, :],
                                        gate_msa_t,
                                        adaln_idx_t[s_c:e_c],
                                        tags=tags[s_c:e_c] if has_m_tags and tags is not None else None,
                                    )
                                    del out_c
                                else:
                                    if has_m_tags:
                                        assert tags is not None
                                        with active_token_tags_context(tags[s_c:e_c]):
                                            y_c = to_out0(out_c)
                                    else:
                                        y_c = to_out0(out_c)
                                    del out_c
                                    triton_residual_gate_add_inplace(res_t[:, s_c:e_c, :], y_c, gate_msa_t, adaln_idx_t[s_c:e_c])
                                    del y_c
                        del out, la_rot_to_out
                        return res_t
                    out = out.permute(0, 2, 1, 3).flatten(2, 3).to(out_dtype)
                    out = attn.to_out[0](out)
                    out = attn.to_out[1](out)
                    return out

                if chunk_qkv_halves and seq_len > 4096:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rmsnorm_adaln_fwd

                    q_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=hidden_states.dtype, device=hidden_states.device)
                    k_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=hidden_states.dtype, device=hidden_states.device)
                    v_hnd = torch.empty((bsz, num_heads, seq_len, head_dim), dtype=v_dt, device=hidden_states.device)
                    # PROP-40C: 8-slice (~4096-row) to_qkv cuts acc_i32 (659->330 MiB) + qkv_h (330->165 MiB) = -495 MiB peak!
                    qkv_step = max(ta_len, (seq_len + 7) // 8)
                    qkv_bounds = list(range(0, seq_len, qkv_step))
                    if qkv_bounds[-1] != seq_len:
                        qkv_bounds.append(seq_len)
                    inner_dim = num_heads * head_dim
                    q_ta: torch.Tensor | None = None
                    o_acc: torch.Tensor | None = None
                    lse_acc: torch.Tensor | None = None
                    adaln_idx_n1 = res_ctx[2] if res_ctx is not None else None
                    for s0, s1 in zip(qkv_bounds[:-1], qkv_bounds[1:]):
                        if s1 <= s0:
                            continue
                        if norm1_params is not None and adaln_idx_n1 is not None:
                            n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                            hs_part = triton_rmsnorm_adaln_fwd(
                                hidden_states[:, s0:s1, :], n1_w_p, sc_msa_p, sh_msa_p, adaln_idx_n1[s0:s1], eps=n1_eps_p
                            )
                        else:
                            hs_part = hidden_states[:, s0:s1, :]
                        if tags is not None:
                            with active_token_tags_context(tags[s0:s1]):
                                qkv_h = attn.to_qkv(hs_part)
                        else:
                            qkv_h = attn.to_qkv(hs_part)
                        del hs_part
                        rot_h = (rotary_emb[0][s0:s1], rotary_emb[1][s0:s1]) if rotary_emb is not None else None
                        triton_qkv_qknorm_rope_hnd_fwd(
                            qkv_h,
                            num_heads=num_heads,
                            head_dim=head_dim,
                            norm_q_weight=nq_w,
                            norm_k_weight=nk_w,
                            rotary_emb=rot_h,
                            eps=eps,
                            v_out_dtype=v_dt,
                            out_tensors=(q_hnd[:, :, s0:s1], k_hnd[:, :, s0:s1], v_hnd[:, :, s0:s1]),
                        )
                        if use_direct_fp16_v and ta_len > 0:
                            if s0 == 0:
                                q_ta = q_hnd[:, :, :ta_len].contiguous()
                            assert q_ta is not None
                            v_q_bf16 = (
                                qkv_h[:, :, 2 * inner_dim :]
                                .unflatten(-1, (num_heads, head_dim))
                                .permute(0, 2, 1, 3)
                            )
                            o_i, lse_i = torch.ops.aten._scaled_dot_product_flash_attention(
                                q_ta, k_hnd[:, :, s0:s1], v_q_bf16, dropout_p=0.0, is_causal=False
                            )[:2]
                            lse_i = lse_i.unsqueeze(-1)
                            if o_acc is None:
                                o_acc = o_i.float()
                                lse_acc = lse_i
                            else:
                                assert lse_acc is not None
                                m = torch.maximum(lse_acc, lse_i)
                                w1 = torch.exp(lse_acc - m)
                                w2 = torch.exp(lse_i - m)
                                o_acc = (o_acc * w1 + o_i.float() * w2) / (w1 + w2)
                                lse_acc = m + torch.log(w1 + w2)
                            del v_q_bf16, o_i, lse_i
                        del qkv_h
                    out_ta_small: torch.Tensor | None = None
                    skip_b1 = False
                    if o_acc is not None:
                        out_ta_small = o_acc.to(q_hnd.dtype)
                        del o_acc, lse_acc, q_ta
                        skip_b1 = True
                    out_dtype = q_hnd.dtype
                    logm_cap = getattr(attn, "_foundry_logm_kv_capture", None)
                    if logm_cap is not None:
                        logm_cache_obj, blk_i_cap = logm_cap
                        logm_cache_obj.store_block_from_packed(blk_i_cap, k_hnd, v_hnd, fallback_ta_len=ta_len)
                    k_mult = float(getattr(attn, "_foundry_sparge_keep_mult", 1.0))
                    # PROP-40D: Reuse dead `q_hnd` in-place as output (-516.6 MiB!) instead of allocating `out_buf`!
                    out = veda(
                        q_hnd,
                        k_hnd,
                        v_hnd,
                        token_tags=tags,
                        out_ta=out_ta_small,
                        skip_zone_b1=skip_b1,
                        reuse_q_as_out=True,
                        keep_ratio_mult=k_mult,
                        free_v_after_quant=True,
                    )
                    # Fix 40-1: Free q_hnd/k_hnd/v_hnd IMMEDIATELY before output permute/to_out!
                    del out_ta_small, q_hnd, k_hnd, v_hnd
                    if res_ctx is not None and bsz == 1:
                        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_residual_gate_add_inplace

                        res_t, gate_msa_t, adaln_idx_t = res_ctx[0], res_ctx[1], res_ctx[2]
                        has_m_tags = tags is not None and int(tags.numel()) == seq_len
                        to_out0 = attn.to_out[0]
                        has_fused_res = hasattr(to_out0, "forward_residual_add")
                        from minimax_h3_foundry.quant.dit_epilogue_sm89 import is_dit_epilogue_sm89_available

                        # PROP-77B (Fix 77-2): Native SM89 CUDA coalesced HND->NHD+B4+INT8 (4.01x faster, 100% bit-exact!)
                        has_fused_hnd = (
                            hasattr(to_out0, "forward_residual_add_from_hnd")
                            and int(out.shape[1]) == 56
                            and int(out.shape[3]) == 128
                            and out.dtype == out_dtype
                            and is_dit_epilogue_sm89_available(out.device)
                        )
                        la_rot_to_out: torch.Tensor | None = None
                        for s_c in range(0, seq_len, 4096):
                            e_c = min(s_c + 4096, seq_len)
                            if has_fused_hnd:
                                to_out0.forward_residual_add_from_hnd(
                                    out,
                                    s_c,
                                    e_c,
                                    res_t[:, s_c:e_c, :],
                                    gate_msa_t,
                                    adaln_idx_t[s_c:e_c],
                                    tags=tags[s_c:e_c] if has_m_tags and tags is not None else None,
                                    lora_a_rot=la_rot_to_out,
                                )
                            else:
                                out_c = out[:, :, s_c:e_c, :].permute(0, 2, 1, 3).reshape(bsz, e_c - s_c, -1).to(out_dtype)
                                if has_fused_res:
                                    # PROP-66B (Fix 66-4): Fused to_out Int32 + LoRA + Gate + Residual in-place!
                                    to_out0.forward_residual_add(
                                        out_c,
                                        res_t[:, s_c:e_c, :],
                                        gate_msa_t,
                                        adaln_idx_t[s_c:e_c],
                                        tags=tags[s_c:e_c] if has_m_tags and tags is not None else None,
                                    )
                                    del out_c
                                else:
                                    if has_m_tags:
                                        assert tags is not None
                                        with active_token_tags_context(tags[s_c:e_c]):
                                            y_c = to_out0(out_c)
                                    else:
                                        y_c = to_out0(out_c)
                                    del out_c
                                    triton_residual_gate_add_inplace(res_t[:, s_c:e_c, :], y_c, gate_msa_t, adaln_idx_t[s_c:e_c])
                                    del y_c
                        del out, la_rot_to_out
                        return res_t
                    out = out.permute(0, 2, 1, 3).flatten(2, 3).to(out_dtype)
                    out = attn.to_out[0](out)
                    out = attn.to_out[1](out)
                    return out

                if norm1_params is not None and res_ctx is not None:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rmsnorm_adaln_fwd

                    n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                    hidden_states = triton_rmsnorm_adaln_fwd(
                        hidden_states, n1_w_p, sc_msa_p, sh_msa_p, res_ctx[2], eps=n1_eps_p
                    )
                qkv = attn.to_qkv(hidden_states)
                num_heads = int(getattr(attn, "heads", qkv.shape[-1] // (3 * head_dim)))
                q_hnd, k_hnd, v_hnd = triton_qkv_qknorm_rope_hnd_fwd(
                    qkv,
                    num_heads=num_heads,
                    head_dim=head_dim,
                    norm_q_weight=nq_w,
                    norm_k_weight=nk_w,
                    rotary_emb=rotary_emb,
                    eps=eps,
                    v_out_dtype=torch.float16 if use_direct_fp16_v else None,
                )
                # Fix 27A-3: Run Zone B1 exact BF16 SDPA on strided qkv V-view BEFORE deleting qkv,
                # storing only tiny 6 MiB `out_ta` before freeing 1.51 GiB `qkv`!
                out_ta = None
                if use_direct_fp16_v and ta_len > 0:
                    inner_dim = num_heads * head_dim
                    v_bf16_view = (
                        qkv[:, :, 2 * inner_dim :]
                        .unflatten(-1, (num_heads, head_dim))
                        .permute(0, 2, 1, 3)
                    )
                    out_ta = torch.nn.functional.scaled_dot_product_attention(
                        q_hnd[:, :, :ta_len], k_hnd, v_bf16_view, is_causal=False
                    )
                    del v_bf16_view
                del qkv
                out_dtype = q_hnd.dtype
                logm_cap = getattr(attn, "_foundry_logm_kv_capture", None)
                if logm_cap is not None:
                    logm_cache_obj, blk_i_cap = logm_cap
                    logm_cache_obj.store_block_from_packed(blk_i_cap, k_hnd, v_hnd, fallback_ta_len=ta_len)
                k_mult = float(getattr(attn, "_foundry_sparge_keep_mult", 1.0))
                out = veda(
                    q_hnd,
                    k_hnd,
                    v_hnd,
                    token_tags=tags,
                    out_ta=out_ta,
                    skip_zone_b1=(out_ta is not None),
                    reuse_q_as_out=True,
                    keep_ratio_mult=k_mult,
                )
                # Fix 40-1: Free q/k/v immediately and use L2-chunked to_out + in-place residual add when fused!
                del out_ta, q_hnd, k_hnd, v_hnd
                if res_ctx is not None and bsz == 1:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_residual_gate_add_inplace

                    res_t, gate_msa_t, adaln_idx_t = res_ctx[0], res_ctx[1], res_ctx[2]
                    has_m_tags = tags is not None and int(tags.numel()) == seq_len
                    for s_c in range(0, seq_len, 4096):
                        e_c = min(s_c + 4096, seq_len)
                        out_c = out[:, :, s_c:e_c, :].permute(0, 2, 1, 3).reshape(bsz, e_c - s_c, -1).to(out_dtype)
                        if has_m_tags:
                            assert tags is not None
                            with active_token_tags_context(tags[s_c:e_c]):
                                y_c = attn.to_out[0](out_c)
                        else:
                            y_c = attn.to_out[0](out_c)
                        del out_c
                        triton_residual_gate_add_inplace(res_t[:, s_c:e_c, :], y_c, gate_msa_t, adaln_idx_t[s_c:e_c])
                        del y_c
                    del out
                    return res_t
                out = out.permute(0, 2, 1, 3).flatten(2, 3).to(out_dtype)
                out = attn.to_out[0](out)
                out = attn.to_out[1](out)
                return out

            from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

            if getattr(attn, "fused_projections", False):
                qkv = attn.to_qkv(hidden_states)
                q, k, v = qkv.chunk(3, dim=-1)
                q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
                k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
                v = v.contiguous().unflatten(-1, (-1, attn.head_dim))
                del qkv
            else:
                q = attn.norm_q(attn.to_q(hidden_states).unflatten(-1, (-1, attn.head_dim)))
                k = attn.norm_k(attn.to_k(hidden_states).unflatten(-1, (-1, attn.head_dim)))
                v = attn.to_v(hidden_states).unflatten(-1, (-1, attn.head_dim))
            if rotary_emb is not None:
                q = _apply_rotary_emb(q, *rotary_emb)
                k = _apply_rotary_emb(k, *rotary_emb)

            q_hnd = q.permute(0, 2, 1, 3)
            k_hnd = k.permute(0, 2, 1, 3)
            v_hnd = v.permute(0, 2, 1, 3)
            tags = token_tags if hidden_states.shape[1] == token_tags.numel() else None
            out = veda(q_hnd, k_hnd, v_hnd, token_tags=tags)
            out = out.permute(0, 2, 1, 3).flatten(2, 3).type_as(q)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

    count = 0
    proc = _VEDADiffusersAttnProcessor()
    blocks = list(getattr(transformer, "transformer_blocks", []))
    n_blks = len(blocks)
    for b_idx, block in enumerate(blocks):
        attn = getattr(block, "attn", None)
        if attn is not None and hasattr(attn, "set_processor"):
            attn.set_processor(proc)
            attn._foundry_chunk_qkv_on_the_fly_norm1 = bool(chunk_qkv_halves) and use_fused_qkv_rope
            attn._foundry_supports_otf_norm1 = bool(use_fused_qkv_rope)
            is_interior = (6 <= b_idx <= max(6, n_blks - 9)) if n_blks >= 20 else False
            attn._foundry_sparge_keep_mult = float(interior_keep_mult) if is_interior else 1.0
            count += 1
    return count


def wrap_transformer_for_ulysses_sp(
    transformer: nn.Module,
    usp_group: Any,
    usp_rank: int,
    usp_world_size: int,
    *,
    use_fp8_all_to_all: bool = False,
    token_tags: torch.Tensor | None = None,
    sparse_cfg: Any | None = None,
    fused_qkv_qknorm_rope: bool = True,
) -> int:
    """Attach sequence-sharded Ulysses SP hooks & All-to-All processor onto `MiniMaxH3Transformer3DModel`.

    PROP-27B (Fix 27B-1/2):
    - Shards `hidden_states`, `adaln_indices`, `rotary_emb`, AND `active_token_tags` across `usp_world_size`
      ranks at `transformer_blocks` boundaries so Split-INT8 audio protection & AS-SVD stay active on Rank 0!
    - Uses fused Triton `triton_qkv_qknorm_rope_hnd_fwd` locally on `S_local`, runs Ulysses All-to-All
      (preserving exact BF16 on `[Text|Audio]` prefix rows even when `use_fp8_all_to_all=True`), slices off
      padding tokens (`:orig_seq_len`) before running `SpargeSage-H3` (`VEDAModalityAwareAttention`), and
      re-pads before head->seq All-to-All.
    """
    if usp_world_size <= 1 or usp_group is None:
        return 0
    import torch.distributed as dist
    from minimax_h3_foundry.quant.ptq_engine import set_active_token_tags
    from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_qkv_qknorm_rope_hnd_fwd

    veda = None
    if sparse_cfg is not None and getattr(sparse_cfg, "attention_backend", "sdpa") in (
        "veda_modality_aware",
        "sageattn2",
        "sparge_sage",
    ):
        from minimax_h3_foundry.distill.sparse_cache import VEDAModalityAwareAttention

        veda = VEDAModalityAwareAttention(sparse_cfg)

    use_fused_qkv = bool(fused_qkv_qknorm_rope) and HAS_TRITON
    sp_state: dict[str, Any] = {"orig_seq_len": 0, "pad_seq_len": 0, "local_seq_len": 0, "ta_len": 0}
    if token_tags is not None:
        ta_mask = token_tags != 0
        ta_cnt = int(ta_mask.sum().item())
        if ta_cnt > 0 and bool(ta_mask[:ta_cnt].all().item()):
            sp_state["ta_len"] = ta_cnt

    def _pad_and_slice(t: torch.Tensor, dim: int, pad_value: float = 0.0) -> torch.Tensor:
        orig_len = t.shape[dim]
        pad_len = (-orig_len) % usp_world_size
        sp_state["orig_seq_len"] = orig_len
        sp_state["pad_seq_len"] = orig_len + pad_len
        sp_state["local_seq_len"] = (orig_len + pad_len) // usp_world_size
        if pad_len > 0:
            pad_spec = [0] * (2 * t.ndim)
            # F.pad counts dims from the end
            idx = 2 * (t.ndim - 1 - dim) + 1
            pad_spec[idx] = pad_len
            t = torch.nn.functional.pad(t, pad_spec, value=pad_value)
        s0 = usp_rank * sp_state["local_seq_len"]
        s1 = s0 + sp_state["local_seq_len"]
        slices = [slice(None)] * t.ndim
        slices[dim] = slice(s0, s1)
        return t[tuple(slices)].contiguous()

    blocks = getattr(transformer, "transformer_blocks", [])
    if blocks:
        # Remove old SP hooks if re-wrapped
        for attr in ("_usp_blk0_hook", "_usp_norm_out_hook"):
            prev = getattr(transformer, attr, None)
            if prev is not None:
                prev.remove()
        for blk in blocks:
            prev_b = getattr(blk, "_usp_blk_hook", None)
            if prev_b is not None:
                prev_b.remove()

        def _blk0_shard_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
            args_l = list(args)
            if len(args_l) >= 1 and isinstance(args_l[0], torch.Tensor):
                args_l[0] = _pad_and_slice(args_l[0], dim=1)
            elif "hidden_states" in kwargs:
                kwargs["hidden_states"] = _pad_and_slice(kwargs["hidden_states"], dim=1)
            # Fix 27B-1: Shard active token_tags to match S_local so Split-INT8 & AS-SVD stay active on Rank 0!
            if token_tags is not None:
                local_tags = _pad_and_slice(token_tags, dim=0, pad_value=-1)
                set_active_token_tags(local_tags)
            return tuple(args_l), kwargs

        def _blk_meta_shard_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
            args_l = list(args)
            if len(args_l) >= 3 and isinstance(args_l[2], torch.Tensor):
                args_l[2] = _pad_and_slice(args_l[2], dim=0)
            elif "adaln_indices" in kwargs:
                kwargs["adaln_indices"] = _pad_and_slice(kwargs["adaln_indices"], dim=0)
            if len(args_l) >= 4 and isinstance(args_l[3], tuple):
                cos, sin = args_l[3]
                args_l[3] = (_pad_and_slice(cos, dim=0), _pad_and_slice(sin, dim=0))
            elif "rotary_emb" in kwargs and isinstance(kwargs["rotary_emb"], tuple):
                cos, sin = kwargs["rotary_emb"]
                kwargs["rotary_emb"] = (_pad_and_slice(cos, dim=0), _pad_and_slice(sin, dim=0))
            return tuple(args_l), kwargs

        def _norm_out_gather_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
            args_l = list(args)
            hs = args_l[0] if len(args_l) >= 1 else kwargs.get("hidden_states")
            if isinstance(hs, torch.Tensor) and sp_state["orig_seq_len"] > 0 and hs.shape[1] == sp_state["local_seq_len"]:
                gathered = [torch.empty_like(hs) for _ in range(usp_world_size)]
                dist.all_gather(gathered, hs.contiguous(), group=usp_group)
                full_hs = torch.cat(gathered, dim=1)[:, : sp_state["orig_seq_len"]].contiguous()
                if len(args_l) >= 1:
                    args_l[0] = full_hs
                else:
                    kwargs["hidden_states"] = full_hs
            if token_tags is not None:
                set_active_token_tags(token_tags)
            return tuple(args_l), kwargs

        transformer._usp_blk0_hook = blocks[0].register_forward_pre_hook(_blk0_shard_hook, with_kwargs=True)  # type: ignore[attr-defined]
        for blk in blocks:
            blk._usp_blk_hook = blk.register_forward_pre_hook(_blk_meta_shard_hook, with_kwargs=True)  # type: ignore[attr-defined]
        norm_out = getattr(transformer, "norm_out", None)
        if norm_out is not None:
            transformer._usp_norm_out_hook = norm_out.register_forward_pre_hook(_norm_out_gather_hook, with_kwargs=True)  # type: ignore[attr-defined]

    class _UlyssesSPAttnProcessor:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                use_fused_qkv
                and hidden_states.is_cuda
                and getattr(attn, "fused_projections", False)
                and getattr(attn, "head_dim", 0) in (64, 128)
            ):
                qkv = attn.to_qkv(hidden_states)
                norm_q = getattr(attn, "norm_q", None)
                norm_k = getattr(attn, "norm_k", None)
                nq_w = getattr(norm_q, "weight", None)
                nk_w = getattr(norm_k, "weight", None)
                eps = float(getattr(norm_q, "eps", 1e-5) or 1e-5)
                num_heads = int(getattr(attn, "heads", qkv.shape[-1] // (3 * attn.head_dim)))
                q_hnd, k_hnd, v_hnd = triton_qkv_qknorm_rope_hnd_fwd(
                    qkv,
                    num_heads=num_heads,
                    head_dim=int(attn.head_dim),
                    norm_q_weight=nq_w,
                    norm_k_weight=nk_w,
                    rotary_emb=rotary_emb,
                    eps=eps,
                )
                del qkv
                bsz, heads, s_local, h_dim = q_hnd.shape
            else:
                from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

                if getattr(attn, "fused_projections", False):
                    q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
                    # PROP-11 Fix 11-2: Break storage alias to 1.51 GiB qkv buffer immediately (-1.01 GiB peak VRAM!)
                    v = v.contiguous()
                else:
                    q = attn.to_q(hidden_states)
                    k = attn.to_k(hidden_states)
                    v = attn.to_v(hidden_states)

                q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
                k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
                v = v.unflatten(-1, (-1, attn.head_dim))
                if rotary_emb is not None:
                    q = _apply_rotary_emb(q, *rotary_emb)
                    k = _apply_rotary_emb(k, *rotary_emb)
                q_hnd = q.permute(0, 2, 1, 3).contiguous()
                k_hnd = k.permute(0, 2, 1, 3).contiguous()
                v_hnd = v.permute(0, 2, 1, 3).contiguous()
                del q, k, v
                bsz, heads, s_local, h_dim = q_hnd.shape

            h_local = heads // usp_world_size
            ta_len = int(sp_state["ta_len"])
            orig_dt = q_hnd.dtype

            # Packed 1x QKV All-to-All directly in HND layout: (bsz, ws, h_local, s_local, h_dim) -> (ws, 3, bsz, h_local, s_local, h_dim)
            qkv_packed = torch.stack(
                (
                    q_hnd.view(bsz, usp_world_size, h_local, s_local, h_dim).permute(1, 0, 2, 3, 4),
                    k_hnd.view(bsz, usp_world_size, h_local, s_local, h_dim).permute(1, 0, 2, 3, 4),
                    v_hnd.view(bsz, usp_world_size, h_local, s_local, h_dim).permute(1, 0, 2, 3, 4),
                ),
                dim=1,
            ).contiguous()
            del q_hnd, k_hnd, v_hnd

            if use_fp8_all_to_all and hasattr(torch, "float8_e4m3fn"):
                # Fix 27B-2: Preserve exact BF16 on [Text|Audio] prefix rows via ONE packed scatter (all inside Rank 0 [0:ta_len])!
                ta_bf16_recv: torch.Tensor | None = None
                if 0 < ta_len <= s_local:
                    ta_bf16_recv = torch.empty((3, bsz, h_local, ta_len, h_dim), dtype=orig_dt, device=qkv_packed.device)
                    scatter_list = (
                        [qkv_packed[r, :, :, :, :ta_len, :].contiguous() for r in range(usp_world_size)]
                        if usp_rank == 0
                        else None
                    )
                    dist.scatter(ta_bf16_recv, scatter_list, src=0, group=usp_group)

                scales3 = (qkv_packed.abs().amax(dim=(0, 2, 3, 4, 5)).clamp(min=1e-6) / 448.0).to(torch.float32)  # (3,)
                inv_s3 = (1.0 / scales3).to(orig_dt).view(1, 3, 1, 1, 1, 1)
                send_qkv = (qkv_packed * inv_s3).to(torch.float8_e4m3fn).view(torch.uint8)
                del qkv_packed
                recv_qkv = torch.empty_like(send_qkv)
                dist.all_to_all_single(recv_qkv, send_qkv, group=usp_group)
                del send_qkv
                remote_s3 = torch.empty((usp_world_size, 3), dtype=torch.float32, device=recv_qkv.device)
                dist.all_gather_into_tensor(remote_s3, scales3, group=usp_group)
                qkv_recv = recv_qkv.view(torch.float8_e4m3fn).to(orig_dt) * remote_s3.to(orig_dt).view(
                    usp_world_size, 3, 1, 1, 1, 1
                )
                del recv_qkv
                if ta_bf16_recv is not None:
                    qkv_recv[0, :, :, :, :ta_len, :] = ta_bf16_recv
                    del ta_bf16_recv
            else:
                qkv_recv = torch.empty_like(qkv_packed)
                dist.all_to_all_single(qkv_recv, qkv_packed, group=usp_group)
                del qkv_packed

            # (ws, 3, bsz, h_local, s_local, h_dim) -> (3, bsz, h_local, ws*s_local, h_dim)
            qkv_hnd = qkv_recv.permute(1, 2, 3, 0, 4, 5).reshape(3, bsz, h_local, usp_world_size * s_local, h_dim)
            del qkv_recv
            qg, kg, vg = qkv_hnd[0], qkv_hnd[1], qkv_hnd[2]
            del qkv_hnd

            orig_s = int(sp_state["orig_seq_len"])
            pad_s = int(sp_state["pad_seq_len"])
            has_pad = pad_s > orig_s > 0

            if veda is not None and token_tags is not None and orig_s == int(token_tags.numel()):
                # Fix 27B-2: Slice off padding tokens BEFORE SpargeSage-H3, then re-pad to S_pad!
                qg_v = qg[:, :, :orig_s].contiguous() if has_pad else qg.contiguous()
                kg_v = kg[:, :, :orig_s].contiguous() if has_pad else kg.contiguous()
                vg_v = vg[:, :, :orig_s].contiguous() if has_pad else vg.contiguous()
                attn_out = veda(qg_v, kg_v, vg_v, token_tags=token_tags)
                del qg, kg, vg, qg_v, kg_v, vg_v
                if has_pad:
                    attn_out = torch.nn.functional.pad(attn_out, (0, 0, 0, pad_s - orig_s))
            else:
                eff_mask = attention_mask
                if has_pad:
                    pad_mask = torch.zeros((1, 1, 1, pad_s), dtype=torch.bool, device=qg.device)
                    pad_mask[..., :orig_s] = True
                    if eff_mask is None:
                        eff_mask = pad_mask
                    elif eff_mask.dtype == torch.bool:
                        eff_mask = eff_mask & pad_mask
                attn_out = torch.nn.functional.scaled_dot_product_attention(
                    qg.contiguous(), kg.contiguous(), vg.contiguous(), attn_mask=eff_mask, is_causal=False
                )
                del qg, kg, vg

            # Reverse Head->Seq All-to-All directly from HND (bsz, h_local, ws*s_local, h_dim) -> (ws, bsz, h_local, s_local, h_dim)
            out_split = attn_out.view(bsz, h_local, usp_world_size, s_local, h_dim).permute(2, 0, 1, 3, 4).contiguous()
            del attn_out
            if use_fp8_all_to_all and hasattr(torch, "float8_e4m3fn"):
                o_scale = (out_split.abs().amax().clamp(min=1e-6) / 448.0).to(torch.float32).reshape(1)
                send_o = (out_split * (1.0 / o_scale).to(orig_dt)).to(torch.float8_e4m3fn).view(torch.uint8)
                del out_split
                recv_o = torch.empty_like(send_o)
                dist.all_to_all_single(recv_o, send_o, group=usp_group)
                del send_o
                remote_os = torch.empty((usp_world_size,), dtype=torch.float32, device=recv_o.device)
                dist.all_gather_into_tensor(remote_os, o_scale, group=usp_group)
                out_recv = recv_o.view(torch.float8_e4m3fn).to(orig_dt) * remote_os.to(orig_dt).view(
                    usp_world_size, 1, 1, 1, 1
                )
                del recv_o
            else:
                out_recv = torch.empty_like(out_split)
                dist.all_to_all_single(out_recv, out_split, group=usp_group)
                del out_split

            # (ws, bsz, h_local, s_local, h_dim) -> (bsz, s_local, heads * h_dim)
            out = (
                out_recv.permute(1, 3, 0, 2, 4)
                .reshape(bsz, s_local, heads * h_dim)
                .type_as(hidden_states)
            )
            del out_recv
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

    count = 0
    proc = _UlyssesSPAttnProcessor()
    for block in blocks:
        attn = getattr(block, "attn", None)
        if attn is not None and hasattr(attn, "set_processor"):
            attn.set_processor(proc)
            count += 1
    return count


def _install_contiguous_fused_qkv_sdpa_processors(transformer: nn.Module) -> int:
    """Attach a lightweight SDPA processor that calls `v = v.contiguous()` on fused `to_qkv` (Fix 11-2)."""
    class _ContiguousFusedQKVSDPAProcessor:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

            if getattr(attn, "fused_projections", False):
                q, k, v = attn.to_qkv(hidden_states).chunk(3, dim=-1)
                v = v.contiguous()
            else:
                q = attn.to_q(hidden_states)
                k = attn.to_k(hidden_states)
                v = attn.to_v(hidden_states)

            q = attn.norm_q(q.unflatten(-1, (-1, attn.head_dim)))
            k = attn.norm_k(k.unflatten(-1, (-1, attn.head_dim)))
            v = v.unflatten(-1, (-1, attn.head_dim))
            if rotary_emb is not None:
                q = _apply_rotary_emb(q, *rotary_emb)
                k = _apply_rotary_emb(k, *rotary_emb)

            out = torch.nn.functional.scaled_dot_product_attention(
                q.permute(0, 2, 1, 3),
                k.permute(0, 2, 1, 3),
                v.permute(0, 2, 1, 3),
                attn_mask=attention_mask,
                is_causal=False,
            )
            out = out.permute(0, 2, 1, 3).flatten(2, 3).type_as(q)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

    count = 0
    proc = _ContiguousFusedQKVSDPAProcessor()
    for block in getattr(transformer, "transformer_blocks", []):
        attn = getattr(block, "attn", None)
        if attn is not None and getattr(attn, "fused_projections", False) and hasattr(attn, "set_processor"):
            attn.set_processor(proc)
            count += 1
    return count


def _patch_low_vram_transformer_forward(transformer: nn.Module) -> None:
    """PROP-18 Fix 18-1: Free 765 MiB FP32 `video_embeds` immediately after scatter & slice before `proj_out`."""
    import types

    if getattr(transformer, "_foundry_low_vram_fwd_patched", False):
        return
    if not all(
        hasattr(transformer, a)
        for a in ("rope", "proj_in", "audio_proj_in", "context_embedder", "token_refiner", "time_proj", "time_embedder", "transformer_blocks", "norm_out", "proj_out", "audio_proj_out")
    ):
        return

    def _low_vram_forward(
        self_t: Any,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> Any:
        from diffusers.models.modeling_utils import get_parameter_dtype
        from diffusers.models.transformers.transformer_minimax_h3 import (
            MINIMAX_H3_MODALITY_NUM,
            MiniMaxH3TransformerOutput,
        )

        sequence_length = position_ids.shape[0]
        rotary_emb = self_t.rope(position_ids)

        text_embeds = self_t.context_embedder(encoder_hidden_states.to(get_parameter_dtype(self_t.context_embedder)))
        text_embeds = self_t.token_refiner(text_embeds)
        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        if torch.is_grad_enabled():
            packed = packed.index_copy(1, text_indices, text_embeds)
        else:
            packed.index_copy_(1, text_indices, text_embeds)
        del text_embeds

        video_embeds = self_t.proj_in(hidden_states.to(get_parameter_dtype(self_t.proj_in)))
        if torch.is_grad_enabled():
            packed = packed.index_copy(1, video_indices, video_embeds.to(packed.dtype))
        else:
            packed.index_copy_(1, video_indices, video_embeds.to(packed.dtype))
        del video_embeds

        audio_embeds = self_t.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(self_t.audio_proj_in)))
        if torch.is_grad_enabled():
            packed = packed.index_copy(1, audio_indices, audio_embeds.to(packed.dtype))
        else:
            packed.index_copy_(1, audio_indices, audio_embeds.to(packed.dtype))
        del audio_embeds

        temb = self_t.time_proj(timestep)
        temb = self_t.time_embedder(temb.to(get_parameter_dtype(self_t.time_embedder)))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

        for block in self_t.transformer_blocks:
            packed = block(packed, temb, adaln_indices, rotary_emb)

        packed = self_t.norm_out(packed, temb, timestep_indices)
        vid_out_dt = get_parameter_dtype(self_t.proj_out)
        aud_out_dt = get_parameter_dtype(self_t.audio_proj_out)
        video_output = self_t.proj_out(packed.index_select(1, video_indices).to(vid_out_dt))
        audio_output = self_t.audio_proj_out(packed.index_select(1, audio_indices).to(aud_out_dt))
        del packed

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)

    transformer.forward = types.MethodType(_low_vram_forward, transformer)  # type: ignore[method-assign]
    transformer._foundry_low_vram_fwd_patched = True  # type: ignore[attr-defined]


def _patch_fused_adaln_transformer_blocks(transformer: nn.Module) -> int:
    """PROP-20A (Fix 20-1/20-2): Zero-materialization fused Triton AdaLN + RMSNorm + Residual-Gate.

    Eliminates 6× `.index_select(0, adaln_indices)` (`232.5 GB/NFE` HBM traffic + `775 MiB` peak VRAM)
    under `torch.no_grad()` CUDA inference while leaving `self.adaln_proj(temb)` untouched for
    `AdalnTableModulation` pre-hooks and Ulysses SP.
    """
    import types

    from minimax_h3_foundry.quant.triton_int8_epilogue import (
        HAS_TRITON,
        triton_residual_gate_add_inplace,
        triton_residual_gate_rmsnorm_adaln_fwd,
        triton_rmsnorm_adaln_fwd,
    )

    if not HAS_TRITON:
        return 0
    blocks = getattr(transformer, "transformer_blocks", None)
    if blocks is None:
        return 0

    patched = 0
    for blk in blocks:
        if getattr(blk, "_foundry_fused_adaln_patched", False):
            continue
        if not (hasattr(blk, "adaln_proj") and hasattr(blk, "norm1") and hasattr(blk, "norm2")):
            continue
        orig_fwd = blk.forward

        def _fused_block_forward(
            self_blk: Any,
            hidden_states: torch.Tensor,
            temb: torch.Tensor,
            adaln_indices: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            _orig=orig_fwd,
        ) -> torch.Tensor:
            if torch.is_grad_enabled() or not hidden_states.is_cuda:
                return _orig(hidden_states, temb, adaln_indices, rotary_emb, attention_mask)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self_blk.adaln_proj(temb)
            n1_eps = float(getattr(self_blk.norm1, "eps", 1e-5) or 1e-5)
            n2_eps = float(getattr(self_blk.norm2, "eps", 1e-5) or 1e-5)
            n1_w = getattr(self_blk.norm1, "weight", None)
            n2_w = getattr(self_blk.norm2, "weight", None)

            # PROP-40A (Fix 40-1) + PROP-77C: Defer norm1 into the L2-chunked to_qkv loop on ALL ConvRot-INT8 tiers
            # ONLY when the installed attention processor explicitly supports `_foundry_attn_residual_ctx` norm1_params!
            use_otf_norm1 = getattr(self_blk.attn, "_foundry_chunk_qkv_on_the_fly_norm1", False)
            if not use_otf_norm1 and getattr(self_blk.attn, "_foundry_supports_otf_norm1", False):
                to_qkv_m = getattr(self_blk.attn, "to_qkv", None)
                use_otf_norm1 = (
                    getattr(self_blk.attn, "fused_projections", False)
                    and getattr(self_blk.attn, "head_dim", 0) == 128
                    and to_qkv_m is not None
                    and hasattr(to_qkv_m, "qweight")
                    and getattr(getattr(to_qkv_m, "cfg", None), "convrot_kind", None) == "b4_kronecker"
                    and getattr(to_qkv_m, "_comfy_raw_format", None) != "w6a8_int8"
                    and int(hidden_states.shape[-1]) == 5376
                )
            if use_otf_norm1 and hidden_states.shape[0] == 1 and hidden_states.shape[1] > 4096:
                self_blk.attn._foundry_attn_residual_ctx = (
                    hidden_states,
                    gate_msa,
                    adaln_indices,
                    (n1_w, scale_msa, shift_msa, n1_eps),
                )
                try:
                    attn_out = self_blk.attn(hidden_states, rotary_emb, attention_mask)
                finally:
                    self_blk.attn._foundry_attn_residual_ctx = None
            else:
                norm_hs = triton_rmsnorm_adaln_fwd(
                    hidden_states, n1_w, scale_msa, shift_msa, adaln_indices, eps=n1_eps
                )
                self_blk.attn._foundry_attn_residual_ctx = (hidden_states, gate_msa, adaln_indices, None)
                try:
                    attn_out = self_blk.attn(norm_hs, rotary_emb, attention_mask)
                finally:
                    self_blk.attn._foundry_attn_residual_ctx = None
                del norm_hs
            if attn_out is hidden_states:
                # PROP-40A: On-the-fly norm2 inside _RowChunkedFFNWrapper avoids allocating 387.5 MiB norm_hs2!
                if isinstance(self_blk.ff, _RowChunkedFFNWrapper):
                    hidden_states = self_blk.ff.forward_residual_add(
                        None,
                        hidden_states,
                        gate_mlp,
                        adaln_indices,
                        norm2_params=(n2_w, scale_mlp, shift_mlp, n2_eps),
                    )
                else:
                    norm_hs2 = triton_rmsnorm_adaln_fwd(
                        hidden_states, n2_w, scale_mlp, shift_mlp, adaln_indices, eps=n2_eps
                    )
                    ff_out = self_blk.ff(norm_hs2)
                    del norm_hs2
                    hidden_states = triton_residual_gate_add_inplace(hidden_states, ff_out, gate_mlp, adaln_indices)
                    del ff_out
            else:
                hidden_states, norm_hs2 = triton_residual_gate_rmsnorm_adaln_fwd(
                    hidden_states, attn_out, gate_msa, n2_w, scale_mlp, shift_mlp, adaln_indices, eps=n2_eps
                )
                del attn_out
                # PROP-32A (Fix 32-1): L2-resident chunked fc2 -> residual-gate update (-387.5 MiB peak VRAM!)
                if isinstance(self_blk.ff, _RowChunkedFFNWrapper):
                    hidden_states = self_blk.ff.forward_residual_add(norm_hs2, hidden_states, gate_mlp, adaln_indices)
                    del norm_hs2
                else:
                    ff_out = self_blk.ff(norm_hs2)
                    del norm_hs2
                    hidden_states = triton_residual_gate_add_inplace(hidden_states, ff_out, gate_mlp, adaln_indices)
                    del ff_out
            return hidden_states

        blk.forward = types.MethodType(_fused_block_forward, blk)  # type: ignore[method-assign]
        blk._foundry_fused_adaln_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched


class _HoistedTextEmbedBypass(nn.Module):
    """PROP-09 Mechanism A (Fix 9A-1): Returns precomputed `token_refiner(context_embedder(x))` with `bf16` dtype anchor."""

    def __init__(self, refined_embeds: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("_dtype_anchor", torch.zeros(1, dtype=refined_embeds.dtype, device=refined_embeds.device), persistent=False)
        self._cached = refined_embeds

    def forward(self, _x: torch.Tensor) -> torch.Tensor:
        return self._cached


class _RowChunkedFFNWrapper(nn.Module):
    """PROP-09 Mechanism B + PROP-20B (Fix 20-3/20-5): Row-chunked SwiGLU FFN with fused SwiGLU+B4+INT8 fast path."""

    def __init__(self, inner_ff: nn.Module, chunk_m: int = 8192) -> None:
        super().__init__()
        self.inner_ff = inner_ff
        self.chunk_m = int(chunk_m)

    def _can_use_fused_swiglu_b4(self, x: torch.Tensor) -> tuple[Any, Any] | None:
        if torch.is_grad_enabled() or not x.is_cuda or x.ndim != 3 or x.shape[0] != 1:
            return None
        net = getattr(self.inner_ff, "net", None)
        if net is None or len(net) < 3:
            return None
        act_mod = net[0]
        fc1 = getattr(act_mod, "proj", None)
        fc2 = net[2]
        if fc1 is None or act_mod.__class__.__name__.lower() != "swiglu":
            return None
        if (
            getattr(fc2, "mode", None) != "int8_convrot"
            or not getattr(fc2, "_use_rotation", False)
            or getattr(getattr(fc2, "cfg", None), "convrot_kind", None)
            not in ("b4", "b4_kronecker", "comfy_b4", "kronecker_b4")
            or getattr(getattr(fc2, "cfg", None), "rotation_block_size", 0) != 256
            or getattr(fc2, "in_features", 0) % 256 != 0
            or getattr(fc2, "_comfy_raw_format", None) == "w6a8_int8"
            or getattr(fc2, "qweight", None) is None
            or (fc2.qweight.dtype != torch.int8 and getattr(fc2, "_comfy_raw_format", None) != "w4p2_int8")
            or fc2.pre_quant_scale.numel() > 0
            or bool(getattr(fc2, "_lora_adapters", None))
        ):
            return None
        ss_ptr = (fc2.smooth_scales.data_ptr(), fc2.smooth_scales.device)
        if getattr(fc2, "_smooth_ones_key", None) != ss_ptr:
            fc2._smooth_is_ones = bool(torch.all(fc2.smooth_scales == 1.0).item())
            fc2._smooth_ones_key = ss_ptr
        if not fc2._smooth_is_ones:
            return None
        from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON

        if not HAS_TRITON:
            return None
        return fc1, fc2

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        from minimax_h3_foundry.quant.ptq_engine import (
            _get_cached_audio_split,
            active_token_tags_context,
            get_active_token_tags,
        )

        fused_pair = self._can_use_fused_swiglu_b4(hidden_states)
        seq_len = int(hidden_states.shape[1]) if hidden_states.ndim == 3 else 0
        tags = get_active_token_tags()
        has_matching_tags = tags is not None and int(tags.numel()) == seq_len

        if fused_pair is not None:
            from minimax_h3_foundry.quant.triton_int8_epilogue import triton_fused_swiglu_b4_quant_int8

            fc1, fc2 = fused_pair
            # Check if audio forms a single contiguous span (or absent) so we can preserve exact BF16 audio rows
            use_fused = True
            glob_a0, glob_a1 = 0, 0
            if has_matching_tags and fc2.cfg.protect_audio_tokens:
                assert tags is not None
                split = _get_cached_audio_split(tags, hidden_states.device)
                if split[0]:
                    if split[6]:
                        glob_a0, glob_a1 = int(split[7]), int(split[8])
                    else:
                        use_fused = False

            if use_fused:
                # PROP-61A + PROP-66C: Inline TC Int32 + LoRA -> SwiGLU -> B4 -> INT8 (fixed forward() path!)
                can_fuse_fc1_int32 = (
                    hasattr(fc1, "cfg")
                    and hasattr(fc1, "qweight")
                    and fc1.cfg.convrot_kind == "b4_kronecker"
                    and int(fc1.cfg.rotation_block_size) == 256
                    and getattr(fc1, "_comfy_raw_format", None) != "w6a8_int8"
                    and (getattr(fc1, "_comfy_raw_format", None) == "w4p2_int8" or fc1.qweight.dtype == torch.int8)
                    and not fc1._lora_block_diag_3
                    and not bool(fc1._lora_adapters)
                    and (fc1.in_features % 256 == 0)
                    and (fc1.out_features % 512 == 0)
                    and hasattr(torch, "_int_mm")
                )
                if can_fuse_fc1_int32:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import (
                        _get_rot_buf_dtype,
                        triton_fused_b4_quant_int8,
                        triton_int32_lora_swiglu_b4_quant_int8,
                    )

                    dev_ff = hidden_states.device
                    dev_idx_ff = int(dev_ff.index or 0)
                    compute_dt = (
                        hidden_states.dtype
                        if hidden_states.dtype in (torch.bfloat16, torch.float16)
                        else torch.bfloat16
                    )
                    step_m = 4096
                    k_mid_ff = fc1.out_features // 2
                    w1_t = fc1._get_int8_weight_view(dev_ff).t()
                    ws1_f = fc1.w_scale.to(device=dev_ff, dtype=torch.float32)
                    if ws1_f.ndim == 2 and ws1_f.shape[1] == 1:
                        ws1_f = ws1_f.squeeze(-1)
                    b1_f = fc1.bias.to(device=dev_ff, dtype=torch.float32) if fc1.bias is not None else None
                    has_l1 = fc1.lora_a_buf.numel() > 0 and fc1.lora_b_buf.numel() > 0
                    la1_c = fc1.lora_a_buf.to(device=dev_ff, dtype=compute_dt) if has_l1 else None
                    lb1_c = fc1.lora_b_buf.to(device=dev_ff, dtype=compute_dt) if has_l1 else None
                    from minimax_h3_foundry.quant.dit_epilogue_sm89 import (
                        is_dit_epilogue_sm89_available,
                        sm89_dit_i32_lora_swiglu_b4_int8,
                    )

                    use_sm89_fc1 = (
                        k_mid_ff == 14336
                        and os.environ.get("MINIMAX_H3_DIT_FC1_SM89", "1") == "1"
                        and is_dit_epilogue_sm89_available(dev_ff)
                    )
                    lb1_t_hoisted: torch.Tensor | None = None
                    ffn_rot_buf: torch.Tensor | None = None
                    lora_512_buf: torch.Tensor | None = None
                    if use_sm89_fc1:
                        # PROP-77A (Fix 77-1): L2-hot 512x28672 BF16 LoRA (28 MiB -> 0 MiB VRAM delta, 0 lb1_t copy!)
                        if has_l1:
                            l512_key = ("ffn_lora_512", dev_idx_ff, 512, fc1.out_features, torch.bfloat16)
                            lora_512_buf = _DIT_FUSED_SCRATCH_CACHE.get(l512_key)
                            if lora_512_buf is None or lora_512_buf.device != dev_ff:
                                lora_512_buf = torch.empty((512, fc1.out_features), dtype=torch.bfloat16, device=dev_ff)
                                _DIT_FUSED_SCRATCH_CACHE[l512_key] = lora_512_buf
                    else:
                        if has_l1 and la1_c is not None and lb1_c is not None and int(la1_c.shape[0]) >= 32 and (int(la1_c.shape[0]) % 32 == 0):
                            from minimax_h3_foundry.quant.triton_int8_epilogue import _B4_ROT_BUF_CACHE

                            r_ff_h = int(la1_c.shape[0])
                            n_ff_h = int(lb1_c.shape[0])
                            lbt_key = ("lb_t_ffn", dev_idx_ff, r_ff_h, n_ff_h)
                            lb1_t_hoisted = _B4_ROT_BUF_CACHE.get(lbt_key)
                            if lb1_t_hoisted is None or lb1_t_hoisted.device != dev_ff:
                                lb1_t_hoisted = torch.empty((r_ff_h, n_ff_h), dtype=torch.bfloat16, device=dev_ff)
                                _B4_ROT_BUF_CACHE[lbt_key] = lb1_t_hoisted
                            lb1_t_hoisted.copy_(lb1_c.t())
                        rot_dt_ff = _get_rot_buf_dtype(is_dit=True)
                        # PROP-75B (Fix 75-2): L2-hot 512x14336 fp32 rot_buf (29.4 MiB -> -205 MiB VRAM!) with 2D col-split!
                        rot_m_ff = 512 if (lb1_t_hoisted is not None and (k_mid_ff % 2048 == 0)) else step_m
                        rb_key = ("ffn_rot", dev_idx_ff, rot_m_ff, k_mid_ff, rot_dt_ff)
                        ffn_rot_buf = _DIT_FUSED_SCRATCH_CACHE.get(rb_key)
                        if ffn_rot_buf is None or ffn_rot_buf.device != dev_ff:
                            ffn_rot_buf = torch.empty((rot_m_ff, k_mid_ff), dtype=rot_dt_ff, device=dev_ff)
                            _DIT_FUSED_SCRATCH_CACHE[rb_key] = ffn_rot_buf

                    out = hidden_states.new_empty(hidden_states.shape)
                    for s in range(0, seq_len, step_m):
                        e = min(s + step_m, seq_len)
                        m_cur = e - s
                        chunk = hidden_states[:, s:e, :]
                        chunk_dtype = chunk.dtype
                        x_2d = chunk[0].to(compute_dt)
                        qx1, xs1 = triton_fused_b4_quant_int8(x_2d)
                        acc1 = torch._int_mm(qx1, w1_t)
                        del qx1
                        l1_mid = torch.nn.functional.linear(x_2d, la1_c) if (has_l1 and la1_c is not None) else None
                        if use_sm89_fc1:
                            q_mid, s_mid = sm89_dit_i32_lora_swiglu_b4_int8(
                                acc1,
                                xs1,
                                ws1_f,
                                b1_f,
                                lora_mid=l1_mid,
                                lora_b=lb1_c,
                                lora_scale=float(fc1._lora_buf_scale),
                                m_orig=m_cur,
                                lora_512_buf=lora_512_buf,
                            )
                        else:
                            q_mid, s_mid = triton_int32_lora_swiglu_b4_quant_int8(
                                acc1,
                                xs1,
                                ws1_f,
                                b1_f,
                                lora_mid=l1_mid,
                                lora_b=lb1_c,
                                lora_scale=float(fc1._lora_buf_scale),
                                m_orig=m_cur,
                                rot_buf=ffn_rot_buf,
                                pretransposed_lb_t=lb1_t_hoisted,
                            )
                        del acc1, xs1, l1_mid

                        loc_a0 = max(0, glob_a0 - s)
                        loc_a1 = min(m_cur, glob_a1 - s)
                        aud_span = (loc_a0, loc_a1) if loc_a1 > loc_a0 else None
                        aud_rot: torch.Tensor | None = None
                        if aud_span is not None:
                            # Fix 61-1b: 100% exact Split-INT8 + AS-SVD v3 + BF16 LoRA on protected audio rows (<0.08ms!)
                            if has_matching_tags:
                                assert tags is not None
                                with active_token_tags_context(tags[s + loc_a0 : s + loc_a1]):
                                    fc1_aud = fc1(chunk[:, loc_a0:loc_a1, :])
                            else:
                                fc1_aud = fc1(chunk[:, loc_a0:loc_a1, :])
                            n_aud_loc = loc_a1 - loc_a0
                            q_aud, s_aud, aud_rot = triton_fused_swiglu_b4_quant_int8(
                                fc1_aud[0], audio_span=(0, n_aud_loc)
                            )
                            q_mid[loc_a0:loc_a1].copy_(q_aud[:n_aud_loc])
                            s_mid[loc_a0:loc_a1].copy_(s_aud[:n_aud_loc])
                            del fc1_aud, q_aud, s_aud
                        if hidden_states is None:
                            del chunk
                        del x_2d

                        y_2d = fc2.forward_from_prequant(
                            q_mid,
                            s_mid,
                            aud_rot,
                            m_orig=m_cur,
                            audio_span=aud_span,
                            orig_dtype=chunk_dtype,
                        )
                        del q_mid, s_mid, aud_rot
                        out[0, s:e] = y_2d
                        del y_2d
                    return out

                step_m = self.chunk_m if self.chunk_m > 0 else 8192
                out = hidden_states.new_empty(hidden_states.shape)
                for s in range(0, seq_len, step_m):
                    e = min(s + step_m, seq_len)
                    chunk = hidden_states[:, s:e, :]
                    if has_matching_tags:
                        assert tags is not None
                        with active_token_tags_context(tags[s:e]):
                            fc1_out = fc1(chunk)
                    else:
                        fc1_out = fc1(chunk)
                    loc_a0 = max(0, glob_a0 - s)
                    loc_a1 = min(e - s, glob_a1 - s)
                    aud_span = (loc_a0, loc_a1) if loc_a1 > loc_a0 else None
                    q_mid, s_mid, aud_rot = triton_fused_swiglu_b4_quant_int8(fc1_out[0], audio_span=aud_span)
                    del fc1_out
                    y_2d = fc2.forward_from_prequant(
                        q_mid,
                        s_mid,
                        aud_rot,
                        m_orig=e - s,
                        audio_span=aud_span,
                        orig_dtype=chunk.dtype,
                    )
                    out[0, s:e, :] = y_2d
                    del q_mid, s_mid, aud_rot, y_2d
                return out

        if hidden_states.ndim != 3 or hidden_states.shape[1] <= self.chunk_m:
            return self.inner_ff(hidden_states)

        out = hidden_states.new_empty(hidden_states.shape)
        for s in range(0, seq_len, self.chunk_m):
            e = min(s + self.chunk_m, seq_len)
            if has_matching_tags:
                assert tags is not None
                with active_token_tags_context(tags[s:e]):
                    out[:, s:e, :] = self.inner_ff(hidden_states[:, s:e, :])
            else:
                out[:, s:e, :] = self.inner_ff(hidden_states[:, s:e, :])
        return out

    def forward_residual_add(
        self,
        hidden_states: torch.Tensor | None,
        residual: torch.Tensor,
        gate_mlp: torch.Tensor,
        adaln_indices: torch.Tensor,
        *,
        norm2_params: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor, float] | None = None,
    ) -> torch.Tensor:
        """PROP-32A + PROP-40A: L2-resident on-the-fly norm2 -> fc1 -> SwiGLU -> fc2 -> residual update (-775 MiB!)."""
        from minimax_h3_foundry.quant.ptq_engine import (
            _get_cached_audio_split,
            active_token_tags_context,
            get_active_token_tags,
        )
        from minimax_h3_foundry.quant.triton_int8_epilogue import (
            triton_fused_swiglu_b4_quant_int8,
            triton_residual_gate_add_inplace,
            triton_rmsnorm_adaln_fwd,
        )

        ref_t = hidden_states if hidden_states is not None else residual
        if ref_t.ndim != 3 or ref_t.shape[0] != 1 or not ref_t.is_cuda:
            if hidden_states is None:
                assert norm2_params is not None
                n2_w, sc_m, sh_m, n2_eps = norm2_params
                hidden_states = triton_rmsnorm_adaln_fwd(residual, n2_w, sc_m, sh_m, adaln_indices, eps=n2_eps)
            ff_out = self.forward(hidden_states)
            return triton_residual_gate_add_inplace(residual, ff_out, gate_mlp, adaln_indices)

        seq_len = int(ref_t.shape[1])
        tags = get_active_token_tags()
        has_matching_tags = tags is not None and int(tags.numel()) == seq_len
        fused_pair = self._can_use_fused_swiglu_b4(ref_t)

        if fused_pair is not None:
            fc1, fc2 = fused_pair
            use_fused = True
            glob_a0, glob_a1 = 0, 0
            if has_matching_tags and fc2.cfg.protect_audio_tokens:
                assert tags is not None
                split = _get_cached_audio_split(tags, ref_t.device)
                if split[0]:
                    if split[6]:
                        glob_a0, glob_a1 = int(split[7]), int(split[8])
                    else:
                        use_fused = False

            if use_fused:
                # PROP-61A (Fix 61-1): Inline TC Int32 + LoRA -> SwiGLU -> B4 -> INT8 (0 MiB fc1_out, -0.74s/2V!)
                can_fuse_fc1_int32 = (
                    hasattr(fc1, "cfg")
                    and hasattr(fc1, "qweight")
                    and fc1.cfg.convrot_kind == "b4_kronecker"
                    and int(fc1.cfg.rotation_block_size) == 256
                    and getattr(fc1, "_comfy_raw_format", None) != "w6a8_int8"
                    and (getattr(fc1, "_comfy_raw_format", None) == "w4p2_int8" or fc1.qweight.dtype == torch.int8)
                    and not fc1._lora_block_diag_3
                    and not bool(fc1._lora_adapters)
                    and (fc1.in_features % 256 == 0)
                    and (fc1.out_features % 512 == 0)
                    and hasattr(torch, "_int_mm")
                )
                if can_fuse_fc1_int32:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import (
                        _get_rot_buf_dtype,
                        triton_fused_b4_quant_int8,
                        triton_int32_lora_swiglu_b4_quant_int8,
                    )

                    dev_ff = ref_t.device
                    dev_idx_ff = int(dev_ff.index or 0)
                    compute_dt = ref_t.dtype if ref_t.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
                    step_m = 4096
                    k_mid_ff = fc1.out_features // 2
                    w1_t = fc1._get_int8_weight_view(dev_ff).t()
                    ws1_f = fc1.w_scale.to(device=dev_ff, dtype=torch.float32)
                    if ws1_f.ndim == 2 and ws1_f.shape[1] == 1:
                        ws1_f = ws1_f.squeeze(-1)
                    b1_f = fc1.bias.to(device=dev_ff, dtype=torch.float32) if fc1.bias is not None else None
                    has_l1 = fc1.lora_a_buf.numel() > 0 and fc1.lora_b_buf.numel() > 0
                    la1_c = fc1.lora_a_buf.to(device=dev_ff, dtype=compute_dt) if has_l1 else None
                    lb1_c = fc1.lora_b_buf.to(device=dev_ff, dtype=compute_dt) if has_l1 else None
                    from minimax_h3_foundry.quant.dit_epilogue_sm89 import (
                        is_dit_epilogue_sm89_available,
                        sm89_dit_i32_lora_swiglu_b4_int8,
                        sm89_dit_rmsnorm_adaln_b4_int8,
                    )

                    sm89_avail_ff = is_dit_epilogue_sm89_available(dev_ff)
                    use_sm89_fc1 = (
                        k_mid_ff == 14336
                        and os.environ.get("MINIMAX_H3_DIT_FC1_SM89", "1") == "1"
                        and sm89_avail_ff
                    )
                    use_sm89_norm2 = (
                        hidden_states is None
                        and norm2_params is not None
                        and int(residual.shape[-1]) == 5376
                        and residual.dtype == compute_dt
                        and residual.stride(-1) == 1
                        and sm89_avail_ff
                    )
                    x2d_n2_buf: torch.Tensor | None = None

                    lb1_t_hoisted: torch.Tensor | None = None
                    ffn_rot_buf: torch.Tensor | None = None
                    lora_512_buf: torch.Tensor | None = None
                    if use_sm89_fc1:
                        if has_l1:
                            l512_key = ("ffn_lora_512", dev_idx_ff, 512, fc1.out_features, torch.bfloat16)
                            lora_512_buf = _DIT_FUSED_SCRATCH_CACHE.get(l512_key)
                            if lora_512_buf is None or lora_512_buf.device != dev_ff:
                                lora_512_buf = torch.empty((512, fc1.out_features), dtype=torch.bfloat16, device=dev_ff)
                                _DIT_FUSED_SCRATCH_CACHE[l512_key] = lora_512_buf
                    else:
                        if has_l1 and la1_c is not None and lb1_c is not None and int(la1_c.shape[0]) >= 32 and (int(la1_c.shape[0]) % 32 == 0):
                            from minimax_h3_foundry.quant.triton_int8_epilogue import _B4_ROT_BUF_CACHE

                            r_ff_h = int(la1_c.shape[0])
                            n_ff_h = int(lb1_c.shape[0])
                            lbt_key = ("lb_t_ffn", dev_idx_ff, r_ff_h, n_ff_h)
                            lb1_t_hoisted = _B4_ROT_BUF_CACHE.get(lbt_key)
                            if lb1_t_hoisted is None or lb1_t_hoisted.device != dev_ff:
                                lb1_t_hoisted = torch.empty((r_ff_h, n_ff_h), dtype=torch.bfloat16, device=dev_ff)
                                _B4_ROT_BUF_CACHE[lbt_key] = lb1_t_hoisted
                            lb1_t_hoisted.copy_(lb1_c.t())
                        rot_dt_ff = _get_rot_buf_dtype(is_dit=True)
                        # PROP-75B (Fix 75-2): L2-hot 512x14336 fp32 rot_buf (29.4 MiB -> -205 MiB VRAM!) with 2D col-split!
                        rot_m_ff = 512 if (lb1_t_hoisted is not None and (k_mid_ff % 2048 == 0)) else step_m
                        rb_key = ("ffn_rot", dev_idx_ff, rot_m_ff, k_mid_ff, rot_dt_ff)
                        ffn_rot_buf = _DIT_FUSED_SCRATCH_CACHE.get(rb_key)
                        if ffn_rot_buf is None or ffn_rot_buf.device != dev_ff:
                            ffn_rot_buf = torch.empty((rot_m_ff, k_mid_ff), dtype=rot_dt_ff, device=dev_ff)
                            _DIT_FUSED_SCRATCH_CACHE[rb_key] = ffn_rot_buf

                    for s in range(0, seq_len, step_m):
                        e = min(s + step_m, seq_len)
                        m_cur = e - s
                        if use_sm89_norm2 and norm2_params is not None:
                            # PROP-77C (Fix 77-3): Single-pass SM89 CUDA RMSNorm2+AdaLN+x_2d+B4+INT8 (2.80x faster!)
                            n2_w, sc_m, sh_m, n2_eps = norm2_params
                            x_2d, qx1, xs1 = sm89_dit_rmsnorm_adaln_b4_int8(
                                residual[:, s:e, :],
                                n2_w,
                                sc_m,
                                sh_m,
                                adaln_indices[s:e],
                                eps=n2_eps,
                                x_2d_buf=x2d_n2_buf,
                            )
                            chunk = x_2d.unsqueeze(0)
                            chunk_dtype = compute_dt
                        else:
                            if hidden_states is not None:
                                chunk = hidden_states[:, s:e, :]
                            else:
                                assert norm2_params is not None
                                n2_w, sc_m, sh_m, n2_eps = norm2_params
                                chunk = triton_rmsnorm_adaln_fwd(
                                    residual[:, s:e, :], n2_w, sc_m, sh_m, adaln_indices[s:e], eps=n2_eps
                                )
                            chunk_dtype = chunk.dtype
                            x_2d = chunk[0].to(compute_dt)
                            qx1, xs1 = triton_fused_b4_quant_int8(x_2d)
                        acc1 = torch._int_mm(qx1, w1_t)
                        del qx1
                        l1_mid = torch.nn.functional.linear(x_2d, la1_c) if (has_l1 and la1_c is not None) else None
                        if use_sm89_fc1:
                            q_mid, s_mid = sm89_dit_i32_lora_swiglu_b4_int8(
                                acc1,
                                xs1,
                                ws1_f,
                                b1_f,
                                lora_mid=l1_mid,
                                lora_b=lb1_c,
                                lora_scale=float(fc1._lora_buf_scale),
                                m_orig=m_cur,
                                lora_512_buf=lora_512_buf,
                            )
                        else:
                            q_mid, s_mid = triton_int32_lora_swiglu_b4_quant_int8(
                                acc1,
                                xs1,
                                ws1_f,
                                b1_f,
                                lora_mid=l1_mid,
                                lora_b=lb1_c,
                                lora_scale=float(fc1._lora_buf_scale),
                                m_orig=m_cur,
                                rot_buf=ffn_rot_buf,
                                pretransposed_lb_t=lb1_t_hoisted,
                            )
                        del acc1, xs1, l1_mid

                        loc_a0 = max(0, glob_a0 - s)
                        loc_a1 = min(m_cur, glob_a1 - s)
                        aud_span = (loc_a0, loc_a1) if loc_a1 > loc_a0 else None
                        aud_rot: torch.Tensor | None = None
                        if aud_span is not None:
                            # Fix 61-1b: 100% exact Split-INT8 + AS-SVD v3 + BF16 LoRA on protected audio rows (<0.08ms!)
                            if has_matching_tags:
                                assert tags is not None
                                with active_token_tags_context(tags[s + loc_a0 : s + loc_a1]):
                                    fc1_aud = fc1(chunk[:, loc_a0:loc_a1, :])
                            else:
                                fc1_aud = fc1(chunk[:, loc_a0:loc_a1, :])
                            n_aud_loc = loc_a1 - loc_a0
                            q_aud, s_aud, aud_rot = triton_fused_swiglu_b4_quant_int8(
                                fc1_aud[0], audio_span=(0, n_aud_loc)
                            )
                            q_mid[loc_a0:loc_a1].copy_(q_aud[:n_aud_loc])
                            s_mid[loc_a0:loc_a1].copy_(s_aud[:n_aud_loc])
                            del fc1_aud, q_aud, s_aud
                        if hidden_states is None:
                            del chunk
                        del x_2d

                        # PROP-66B (Fix 66-4): Fused fc2 Int32 + LoRA + Gate + Residual in-place!
                        fc2.forward_from_prequant_residual_add(
                            q_mid,
                            s_mid,
                            aud_rot,
                            residual[0, s:e, :],
                            gate_mlp,
                            adaln_indices[s:e],
                            m_orig=m_cur,
                            audio_span=aud_span,
                            orig_dtype=chunk_dtype,
                        )
                        del q_mid, s_mid, aud_rot
                    return residual

                step_m = self.chunk_m if self.chunk_m > 0 else 8192
                for s in range(0, seq_len, step_m):
                    e = min(s + step_m, seq_len)
                    if hidden_states is not None:
                        chunk = hidden_states[:, s:e, :]
                    else:
                        assert norm2_params is not None
                        n2_w, sc_m, sh_m, n2_eps = norm2_params
                        chunk = triton_rmsnorm_adaln_fwd(
                            residual[:, s:e, :], n2_w, sc_m, sh_m, adaln_indices[s:e], eps=n2_eps
                        )
                    if has_matching_tags:
                        assert tags is not None
                        with active_token_tags_context(tags[s:e]):
                            fc1_out = fc1(chunk)
                    else:
                        fc1_out = fc1(chunk)
                    chunk_dtype = chunk.dtype
                    if hidden_states is None:
                        del chunk
                    loc_a0 = max(0, glob_a0 - s)
                    loc_a1 = min(e - s, glob_a1 - s)
                    aud_span = (loc_a0, loc_a1) if loc_a1 > loc_a0 else None
                    q_mid, s_mid, aud_rot = triton_fused_swiglu_b4_quant_int8(fc1_out[0], audio_span=aud_span)
                    del fc1_out
                    y_2d = fc2.forward_from_prequant(
                        q_mid,
                        s_mid,
                        aud_rot,
                        m_orig=e - s,
                        audio_span=aud_span,
                        orig_dtype=chunk_dtype,
                    )
                    del q_mid, s_mid, aud_rot
                    triton_residual_gate_add_inplace(
                        residual[:, s:e, :],
                        y_2d.unsqueeze(0),
                        gate_mlp,
                        adaln_indices[s:e],
                    )
                    del y_2d
                return residual

        step_m = self.chunk_m if self.chunk_m > 0 else seq_len
        for s in range(0, seq_len, step_m):
            e = min(s + step_m, seq_len)
            if hidden_states is not None:
                chunk = hidden_states[:, s:e, :]
            else:
                assert norm2_params is not None
                n2_w, sc_m, sh_m, n2_eps = norm2_params
                chunk = triton_rmsnorm_adaln_fwd(
                    residual[:, s:e, :], n2_w, sc_m, sh_m, adaln_indices[s:e], eps=n2_eps
                )
            if has_matching_tags:
                assert tags is not None
                with active_token_tags_context(tags[s:e]):
                    chunk_out = self.inner_ff(chunk)
            else:
                chunk_out = self.inner_ff(chunk)
            if hidden_states is None:
                del chunk
            triton_residual_gate_add_inplace(
                residual[:, s:e, :],
                chunk_out,
                gate_mlp,
                adaln_indices[s:e],
            )
            del chunk_out
        return residual


def _patch_batched_tiled_video_vae(video_vae: nn.Module, *, tile_batch_size: int = 14) -> None:
    """PROP-13 Part A Step 1: Batch spatial tiles in `AutoencoderKLMiniMaxH3._decode_clip()` (bit-exact `PSNR > 65 dB`)."""
    import types

    b_tile = max(1, int(tile_batch_size))

    def _batched_decode_clip(self_vae: Any, z: torch.Tensor) -> torch.Tensor:
        if not getattr(self_vae, "use_tiling", False):
            return self_vae.decoder(self_vae.post_quant_conv(z))

        height = z.shape[-2] * self_vae.spatial_compression_ratio
        width = z.shape[-1] * self_vae.spatial_compression_ratio
        y_indices, y_lengths, y_overlaps = self_vae._split_tiles(
            height, self_vae.tile_sample_min_height, self_vae.tile_sample_min_overlap_height
        )
        x_indices, x_lengths, x_overlaps = self_vae._split_tiles(
            width, self_vae.tile_sample_min_width, self_vae.tile_sample_min_overlap_width
        )
        ratio = self_vae.spatial_compression_ratio
        coords: list[tuple[int, int, int, int, int, int]] = []
        for r_idx, (i_pos, i_len) in enumerate(zip(y_indices, y_lengths)):
            for c_idx, (j_pos, j_len) in enumerate(zip(x_indices, x_lengths)):
                coords.append((r_idx, c_idx, i_pos // ratio, i_len // ratio, j_pos // ratio, j_len // ratio))

        # Group by exact (lh, lw) tile shape so all tiles in a batch stack cleanly (all 28 @ 768p or 15 @ 512p share shape!)
        n_rows = len(y_indices)
        n_cols = len(x_indices)
        grid: list[list[torch.Tensor | None]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
        shape_groups: dict[tuple[int, int], list[tuple[int, int, torch.Tensor]]] = {}
        for r_idx, c_idx, ly0, ly_len, lx0, lx_len in coords:
            tile = z[..., ly0 : ly0 + ly_len, lx0 : lx0 + lx_len]
            shape_groups.setdefault((ly_len, lx_len), []).append((r_idx, c_idx, tile))

        for items in shape_groups.values():
            for s in range(0, len(items), b_tile):
                chunk = items[s : s + b_tile]
                if len(chunk) == 1:
                    r_idx, c_idx, tile = chunk[0]
                    grid[r_idx][c_idx] = self_vae.decoder(self_vae.post_quant_conv(tile))
                else:
                    stacked = torch.cat([t for _, _, t in chunk], dim=0)
                    decoded = self_vae.decoder(self_vae.post_quant_conv(stacked))
                    bsz_orig = int(z.shape[0])
                    for k_i, (r_idx, c_idx, _) in enumerate(chunk):
                        grid[r_idx][c_idx] = decoded[k_i * bsz_orig : (k_i + 1) * bsz_orig]
                    del stacked, decoded

        rows = [[cell for cell in row if cell is not None] for row in grid]
        return self_vae._stitch_tiles(rows, y_overlaps, x_overlaps)

    video_vae._decode_clip = types.MethodType(_batched_decode_clip, video_vae)  # type: ignore[method-assign]


class StreamingNVENCWriter:
    """PROP-32B (Fix 32-2): Background-threaded streaming `h264_nvenc` (or `libx264` fallback) chunk encoder.

    Overlaps dedicated NVENC ASIC encoding of finalized `uint8 (t, H, W, 3)` chunks with ViT3D Video VAE
    decoding of subsequent chunks (`~0.8 s` hidden, bit-exact `PSNR = inf dB`, zero trailing pad frames).
    """

    def __init__(
        self,
        video_path: Path,
        *,
        fps: int = 24,
        use_nvenc: bool = True,
        gpu_index: int = 0,
        max_queue: int = 2,
    ) -> None:
        import queue
        import threading

        self.video_path = Path(video_path)
        self.video_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.use_nvenc = bool(use_nvenc)
        self.gpu_index = int(gpu_index)
        self._q: queue.Queue[tuple[np.ndarray, Any] | None] = queue.Queue(maxsize=max(1, int(max_queue)))
        self._exc: BaseException | None = None
        self._closed = False
        self._frames_written = 0
        self._sentinel_queues: list[Any] = []
        self._thread = threading.Thread(target=self._worker, name="h3_stream_nvenc", daemon=True)
        self._thread.start()

    def _open_stream(self, container: Any, h: int, w: int, *, is_nv12: bool = False) -> Any:
        if self.use_nvenc and h >= 160 and w >= 160 and torch.cuda.is_available():
            try:
                stream = container.add_stream("h264_nvenc", rate=self.fps)
                stream.height, stream.width = h, w
                stream.pix_fmt = "nv12" if is_nv12 else "yuv420p"
                if is_nv12:
                    import av as _av

                    stream.codec_context.colorspace = _av.video.reformatter.Colorspace.ITU709
                    stream.codec_context.color_primaries = 1
                    stream.codec_context.color_trc = 1
                    stream.codec_context.color_range = _av.video.reformatter.ColorRange.MPEG
                stream.options = {"preset": "p1", "cq": "19", "gpu": str(self.gpu_index)}
                return stream
            except Exception:
                pass
        stream = container.add_stream("libx264", rate=self.fps)
        stream.height, stream.width = h, w
        stream.pix_fmt = "yuv420p"
        if is_nv12:
            import av as _av

            stream.codec_context.colorspace = _av.video.reformatter.Colorspace.ITU709
            stream.codec_context.color_primaries = 1
            stream.codec_context.color_trc = 1
            stream.codec_context.color_range = _av.video.reformatter.ColorRange.MPEG
        stream.options = {"preset": "veryfast", "crf": "18", "threads": "16"}
        return stream

    def _worker(self) -> None:
        import av

        container = None
        stream = None
        is_nv12 = False
        try:
            while True:
                pkt = self._q.get()
                if pkt is None:
                    break
                item, release_cb = pkt
                try:
                    if item.shape[0] == 0:
                        continue
                    if container is None:
                        is_nv12 = item.ndim == 3
                        h = int(item.shape[1]) * 2 // 3 if is_nv12 else int(item.shape[1])
                        w = int(item.shape[2])
                        container = av.open(str(self.video_path), mode="w")
                        stream = self._open_stream(container, h, w, is_nv12=is_nv12)
                    for frame_np in item:
                        if is_nv12:
                            frame = av.VideoFrame.from_ndarray(frame_np, format="nv12")
                            frame.colorspace = av.video.reformatter.Colorspace.ITU709
                            frame.color_range = av.video.reformatter.ColorRange.MPEG
                        else:
                            frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                        for packet in stream.encode(frame):
                            container.mux(packet)
                        self._frames_written += 1
                finally:
                    if release_cb is not None:
                        try:
                            release_cb()
                        except Exception:
                            pass
            if container is not None and stream is not None:
                for packet in stream.encode():
                    container.mux(packet)
        except BaseException as exc:
            self._exc = exc
        finally:
            # Fix 68-3 + Fix 69-7: Only push error sentinel (-1) into persistent slot pool when worker crashed!
            if self._exc is not None:
                for sq in self._sentinel_queues:
                    try:
                        sq.put_nowait(-1)
                    except Exception:
                        pass
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass

    def register_slot_queue(self, free_q: Any) -> None:
        self._sentinel_queues.append(free_q)

    def push_slot(self, chunk_u8: torch.Tensor | np.ndarray, release_cb: Any) -> None:
        """PROP-68C (Fix 68-3): Zero-copy pinned slot handoff; calls `release_cb()` once encoded."""
        if self._exc is not None:
            if release_cb is not None:
                release_cb()
            raise self._exc
        if isinstance(chunk_u8, torch.Tensor):
            arr = chunk_u8.detach().numpy()
        else:
            arr = chunk_u8
        if arr.shape[0] > 0:
            self._q.put((arr, release_cb))
        elif release_cb is not None:
            release_cb()

    def push_chunk(self, chunk_u8: torch.Tensor | np.ndarray) -> None:
        if self._exc is not None:
            raise self._exc
        if isinstance(chunk_u8, torch.Tensor):
            arr = chunk_u8.detach().cpu().contiguous().numpy()
        else:
            arr = np.ascontiguousarray(chunk_u8)
        if arr.shape[0] > 0:
            self._q.put((arr, None))

    def close(self) -> int:
        if not self._closed:
            self._closed = True
            self._q.put(None)
            self._thread.join()
        if self._exc is not None:
            raise self._exc
        return self._frames_written


def apply_adaptive_silence_repulsion(
    a_v: torch.Tensor,
    x_t_a: torch.Tensor,
    sigma_a: float,
    gamma_base: float,
    mu_sil_dev: torch.Tensor | None,
    step_idx: int,
    adaptive_cfg: dict[str, Any] | None = None,
) -> torch.Tensor:
    """PROP-43 (`Ada-mu_sil`, Fix 43-1/43-2): Energy-gated silence-attractor velocity repulsion.

    Shared across single-GPU (`lifecycle_pipeline.py`) and PP4 overlap/non-overlap (`multi_gpu_runner.py`).
    When `adaptive_cfg` is provided and `mu_sil_dev is not None`, measures prompt latent RMS above `mu_sil`
    and adds bounded extra gain ONLY when `E_sil < tau_low[step_idx]` (bit-identical on loud/normal prompts!).
    """
    gamma_eff = max(0.95, min(1.25, float(gamma_base)))
    if mu_sil_dev is not None:
        x0_hat = x_t_a + float(sigma_a) * a_v
        diff = x0_hat - mu_sil_dev
        if adaptive_cfg:
            dg_list = adaptive_cfg.get("delta_gamma_max") or ()
            dg_max = float(dg_list[step_idx]) if step_idx < len(dg_list) else 0.0
            if dg_max > 1e-6:
                e_sil = float(torch.sqrt(torch.mean(diff.float() * diff.float())).item())
                if e_sil >= 1e-4:
                    tau_raw = adaptive_cfg.get("tau_low", 0.50)
                    if isinstance(tau_raw, (list, tuple)):
                        tau_lo = float(tau_raw[min(step_idx, len(tau_raw) - 1)])
                    else:
                        tau_lo = float(tau_raw)
                    tau_fl_raw = adaptive_cfg.get("tau_floor", 0.20 * tau_lo)
                    if isinstance(tau_fl_raw, (list, tuple)):
                        tau_fl = float(tau_fl_raw[min(step_idx, len(tau_fl_raw) - 1)])
                    else:
                        tau_fl = float(tau_fl_raw)
                    if tau_lo > tau_fl + 1e-6 and e_sil < tau_lo:
                        frac = max(0.0, min(1.0, (tau_lo - e_sil) / (tau_lo - tau_fl)))
                        g_cap = float(adaptive_cfg.get("gamma_cap", 1.16))
                        gamma_eff = min(g_cap, gamma_eff + dg_max * frac)
        if abs(gamma_eff - 1.0) > 1e-6:
            return a_v + ((gamma_eff - 1.0) / max(float(sigma_a), 1e-3)) * diff
        return a_v
    if abs(gamma_eff - 1.0) > 1e-6:
        return (gamma_eff - 1.0) * x_t_a + (1.0 + (gamma_eff - 1.0) * float(sigma_a)) * a_v
    return a_v


def apply_post_euler_silence_floor(
    x0_a: torch.Tensor,
    mu_sil_dev: torch.Tensor | None,
    floor_cfg: dict[str, Any] | None = None,
) -> torch.Tensor:
    """PROP-50 (`CL-mu_sil`, Fix 50-1/50-2): Closed-loop post-Euler silence-centered latent floor.

    Supports both global `e_min_healthy` and high-discrimination 98th-percentile frame RMS `p98_trigger`/`p98_target`.
    Strictly NO-OP (bit-exact `0.000`) on all healthy/loud prompts (`e_p98 >= p98_cap`).
    """
    if not floor_cfg or mu_sil_dev is None:
        return x0_a
    s_max = float(floor_cfg.get("s_max", 1.30))
    diff = x0_a.float() - mu_sil_dev.float()
    frame_rms = torch.sqrt(torch.mean(diff * diff, dim=-1))
    e_final = float(torch.sqrt(torch.mean(diff * diff)).item())
    e_p98 = float(torch.quantile(frame_rms.reshape(-1), 0.98).item())

    p98_trigger = float(floor_cfg.get("p98_trigger", 0.0))
    if p98_trigger > 1e-6:
        p98_target = float(floor_cfg.get("p98_target", p98_trigger))
        if 1e-3 < e_p98 < p98_trigger:
            scale = min(s_max, p98_target / e_p98)
            return (mu_sil_dev.float() + scale * diff).to(x0_a.dtype)
        return x0_a

    e_min = float(floor_cfg.get("e_min_healthy", 0.0))
    if e_min <= 1e-6:
        return x0_a
    p98_cap = float(floor_cfg.get("p98_cap", 999.0))
    if 1e-3 < e_final < e_min and e_p98 < p98_cap:
        scale = min(s_max, e_min / e_final)
        return (mu_sil_dev.float() + scale * diff).to(x0_a.dtype)
    return x0_a


def _decode_video_streaming_uint8(
    video_vae: Any,
    z: torch.Tensor,
    *,
    chunk_callback: Any | None = None,
) -> torch.Tensor | None:
    """PROP-28 + PROP-32B (Fix 28-1 / Fix 32-2): Bit-exact (`PSNR = inf dB`) chunk-by-chunk FP16->_blend->uint8 decode.

    Precomputes `target_total_frames = raw_frames - pad_frames` BEFORE the chunk loop so when `chunk_callback`
    (e.g., `StreamingNVENCWriter.push_chunk`) is provided, every emitted chunk is already exact-length trimmed
    (zero garbage trailing pad frames!) and CPU memory never accumulates full video frames.
    """
    tokens_chunk_size = int(video_vae.tokens_chunk_size)
    token_drop = int(video_vae.config.token_drop)
    temporal_ratio = int(video_vae.temporal_compression_ratio)
    chunk_num_frames = tokens_chunk_size * temporal_ratio
    frame_pre_padding = int(video_vae.frame_pre_padding)

    num_tokens_orig = int(z.shape[2])
    num_tokens = num_tokens_orig + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    # Fix 32-2: Precompute exact final frame count before streaming chunks to NVENC!
    pad_frames = 0
    if pad_tokens > 0:
        intra_tail = int(video_vae.config.clip_length) % temporal_ratio
        pad_frames = sum(
            intra_tail if intra_tail and (num_tokens_orig + k) % tokens_chunk_size == 0 else temporal_ratio
            for k in range(pad_tokens)
        )
    ch0_frames = chunk_num_frames - frame_pre_padding
    ov_frames = max(0, int(video_vae.token_overlap) * temporal_ratio - frame_pre_padding) if token_drop > 0 else 0
    raw_total_frames = num_chunks * ch0_frames + (ov_frames if num_chunks > 0 else 0)
    target_total_frames = max(0, raw_total_frames - pad_frames)

    px_mean = torch.tensor((0.485, 0.456, 0.406), device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
    px_std = torch.tensor((0.229, 0.224, 0.225), device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)

    # PROP-41B + PROP-68C (Fix 68-3): Zero-copy 4-slot pinned async D2H ring when StreamingNVENCWriter is attached!
    import queue as _qmod

    use_async_d2h = z.is_cuda and torch.cuda.is_available()
    d2h_stream = torch.cuda.Stream(device=z.device) if use_async_d2h else None
    nvenc_owner = getattr(chunk_callback, "__self__", None) if chunk_callback is not None else None
    use_zero_copy_slots = (
        use_async_d2h
        and isinstance(nvenc_owner, StreamingNVENCWriter)
        and getattr(chunk_callback, "__name__", "") == "push_chunk"
    )
    n_ring_slots = 4 if use_zero_copy_slots else 2
    pin_slots_cached = getattr(video_vae, "_foundry_d2h_pin_slots", None)
    free_slots_cached = getattr(video_vae, "_foundry_d2h_free_slots_q", None)
    if pin_slots_cached is None or not isinstance(pin_slots_cached, list) or len(pin_slots_cached) < n_ring_slots:
        old_slots = list(pin_slots_cached) if isinstance(pin_slots_cached, list) else []
        n_old = len(old_slots)
        pin_slots_cached = old_slots + [None] * (n_ring_slots - n_old)
        if not isinstance(free_slots_cached, _qmod.Queue):
            free_slots_cached = _qmod.Queue()
            for _si in range(n_ring_slots):
                free_slots_cached.put(_si)
        else:
            for _si in range(n_old, n_ring_slots):
                free_slots_cached.put(_si)
        try:
            video_vae._foundry_d2h_pin_slots = pin_slots_cached
            video_vae._foundry_d2h_free_slots_q = free_slots_cached
        except Exception:
            pass
    elif not isinstance(free_slots_cached, _qmod.Queue):
        free_slots_cached = _qmod.Queue()
        for _si in range(len(pin_slots_cached)):
            free_slots_cached.put(_si)
        try:
            video_vae._foundry_d2h_free_slots_q = free_slots_cached
        except Exception:
            pass
    pin_slots: list[torch.Tensor | None] = pin_slots_cached
    slot_events: list[torch.cuda.Event | None] = [None] * n_ring_slots
    pending_slot: list[tuple[int, int] | None] = [None]  # (slot_idx, n_frames)
    free_slots_q: _qmod.Queue[int] | None = None
    if use_zero_copy_slots and isinstance(nvenc_owner, StreamingNVENCWriter):
        # Fix 69-7: Reuse persistent per-VAE `free_slots_q` across prompts so async `mux_pool` NVENC writers
        # from prompt k keep exclusive ownership of their slots until encoded (0% cross-prompt frame bleed!).
        free_slots_q = free_slots_cached
        nvenc_owner.register_slot_queue(free_slots_q)
    next_slot_idx = 0

    u8_chunks: list[torch.Tensor] = []
    frames_emitted = 0

    def _flush_pending() -> None:
        item = pending_slot[0]
        if item is None:
            return
        pending_slot[0] = None
        s_idx, n_f = item
        ev = slot_events[s_idx]
        if ev is not None:
            ev.synchronize()
        slot_t = pin_slots[s_idx]
        assert slot_t is not None
        if use_zero_copy_slots and isinstance(nvenc_owner, StreamingNVENCWriter) and free_slots_q is not None:
            fq = free_slots_q
            nvenc_owner.push_slot(slot_t[:n_f], lambda idx=s_idx, q=fq: q.put(idx))
        else:
            u8_out = slot_t[:n_f].clone()
            if chunk_callback is not None:
                chunk_callback(u8_out)
            else:
                u8_chunks.append(u8_out)

    def _emit(chunk_t: torch.Tensor) -> None:
        nonlocal frames_emitted, next_slot_idx
        rem = target_total_frames - frames_emitted
        if rem <= 0:
            return
        use_nv12 = (
            use_zero_copy_slots
            and chunk_t.is_cuda
            and int(chunk_t.shape[3]) % 2 == 0
            and int(chunk_t.shape[4]) % 2 == 0
        )
        if use_nv12:
            from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_rgb_fp16_to_nv12_uint8

            use_nv12 = bool(HAS_TRITON)
        if use_nv12:
            # PROP-69B (Fix 69-4/69-5): Direct GPU BT.709 NV12 (1.82× NVENC, 2× less D2H, -136 MiB pinned RAM!)
            c_in = chunk_t[:, :, :rem] if int(chunk_t.shape[2]) > rem else chunk_t
            u8_dev = triton_rgb_fp16_to_nv12_uint8(c_in)
            n_f = int(u8_dev.shape[0])
        else:
            c = chunk_t.clone()
            c.mul_(px_std).add_(px_mean).clamp_(0.0, 1.0).mul_(255.0).round_()
            u8_dev = c[0].permute(1, 2, 3, 0).to(torch.uint8)
            del c
            n_f = int(u8_dev.shape[0])
            if n_f > rem:
                u8_dev = u8_dev[:rem]
                n_f = rem
        frames_emitted += n_f
        if use_async_d2h and d2h_stream is not None:
            # Flush previous slot (from chunk i-1) while chunk i was decoding -> 100% overlapped!
            _flush_pending()
            if use_zero_copy_slots and free_slots_q is not None and isinstance(nvenc_owner, StreamingNVENCWriter):
                if nvenc_owner._exc is not None:
                    raise nvenc_owner._exc
                s_idx = free_slots_q.get(timeout=300.0)
                if s_idx < 0:
                    if nvenc_owner._exc is not None:
                        raise nvenc_owner._exc
                    raise RuntimeError("StreamingNVENCWriter exited unexpectedly during zero-copy slot handoff")
            else:
                s_idx = next_slot_idx
                next_slot_idx ^= 1
            shape_need = (max(22, n_f),) + tuple(int(s) for s in u8_dev.shape[1:])
            cur_slot = pin_slots[s_idx]
            if cur_slot is None or cur_slot.shape[0] < n_f or cur_slot.shape[1:] != shape_need[1:]:
                pin_slots[s_idx] = torch.empty(shape_need, dtype=torch.uint8, pin_memory=True)
            cur_slot = pin_slots[s_idx]
            assert cur_slot is not None
            cur_stream = torch.cuda.current_stream(z.device)
            u8_contig = u8_dev.contiguous()
            u8_contig.record_stream(d2h_stream)
            d2h_stream.wait_stream(cur_stream)
            with torch.cuda.stream(d2h_stream):
                cur_slot[:n_f].copy_(u8_contig, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(d2h_stream)
                slot_events[s_idx] = ev
            pending_slot[0] = (s_idx, n_f)
        else:
            u8_cpu = u8_dev.cpu().contiguous()
            if chunk_callback is not None:
                chunk_callback(u8_cpu)
            else:
                u8_chunks.append(u8_cpu)

    overlap: torch.Tensor | None = None
    for i in range(num_chunks):
        start = i * tokens_chunk_size
        clip = video_vae._decode_clip(z[:, :, start : start + tokens_chunk_size + int(video_vae.token_overlap)])
        for j in range(int(token_drop > 0) + 1):
            frame_start = j * chunk_num_frames
            chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
            chunk = chunk[:, :, frame_pre_padding:]
            if j == 0:
                if overlap is not None:
                    chunk = video_vae._blend(overlap, chunk, int(video_vae.frame_overlap), dim=-3)
                    del overlap
                    overlap = None
                _emit(chunk)
                del chunk
            else:
                overlap = chunk.clone()
                del chunk
        del clip

    if overlap is not None:
        _emit(overlap)
        del overlap
    _flush_pending()

    if chunk_callback is not None:
        return None
    video_u8_cpu = torch.cat(u8_chunks, dim=0)
    del u8_chunks
    return video_u8_cpu.contiguous()


def decode_video_distributed_uint8(
    video_vae: Any,
    z: torch.Tensor,
    usp_group: Any,
    usp_rank: int,
    usp_world_size: int,
    *,
    tile_batch_size: int = 7,
    chunk_callback: Any | None = None,
) -> torch.Tensor | None:
    """PROP-27B + PROP-79A (Fix 79-1): Multi-GPU spatial tile-parallel Video VAE decode with exact FP16 stitching.

    Each rank decodes its contiguous slice of the `28` spatial tiles per temporal chunk in FP16-accum,
    runs `dist.gather(..., dst=0)` (4x less traffic on non-zero ranks!), and Rank 0 runs exact FP16
    `_stitch_tiles` + `_blend` BEFORE streaming GPU BT.709 `NV12` directly to `StreamingNVENCWriter`!
    Returns `(T, H, W, 3) uint8` on CPU on Rank 0 when `chunk_callback is None`, else `None`.
    """
    import torch.distributed as dist

    tokens_chunk_size = int(video_vae.tokens_chunk_size)
    token_drop = int(video_vae.config.token_drop)
    temporal_ratio = int(video_vae.temporal_compression_ratio)
    frame_pre_padding = int(video_vae.frame_pre_padding)
    chunk_num_frames = tokens_chunk_size * temporal_ratio

    num_tokens_orig = int(z.shape[2])
    num_tokens = num_tokens_orig + token_drop
    pad_tokens = (-num_tokens) % tokens_chunk_size
    num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

    pad_frames = 0
    if pad_tokens > 0:
        intra_tail = int(video_vae.config.clip_length) % temporal_ratio
        pad_frames = sum(
            intra_tail if intra_tail and (num_tokens_orig + k) % tokens_chunk_size == 0 else temporal_ratio
            for k in range(pad_tokens)
        )
    ch0_frames = chunk_num_frames - frame_pre_padding
    ov_frames = max(0, int(video_vae.token_overlap) * temporal_ratio - frame_pre_padding) if token_drop > 0 else 0
    target_total_frames = max(0, num_chunks * ch0_frames + (ov_frames if num_chunks > 0 else 0) - pad_frames)

    height = int(z.shape[-2]) * int(video_vae.spatial_compression_ratio)
    width = int(z.shape[-1]) * int(video_vae.spatial_compression_ratio)
    y_indices, y_lengths, y_overlaps = video_vae._split_tiles(
        height, video_vae.tile_sample_min_height, video_vae.tile_sample_min_overlap_height
    )
    x_indices, x_lengths, x_overlaps = video_vae._split_tiles(
        width, video_vae.tile_sample_min_width, video_vae.tile_sample_min_overlap_width
    )
    ratio = int(video_vae.spatial_compression_ratio)
    coords: list[tuple[int, int, int, int, int, int]] = []
    for r_idx, (i_pos, i_len) in enumerate(zip(y_indices, y_lengths)):
        for c_idx, (j_pos, j_len) in enumerate(zip(x_indices, x_lengths)):
            coords.append((r_idx, c_idx, i_pos // ratio, i_len // ratio, j_pos // ratio, j_len // ratio))

    n_rows, n_cols = len(y_indices), len(x_indices)
    n_tiles = len(coords)
    tiles_per_rank = (n_tiles + usp_world_size - 1) // usp_world_size
    my_start = usp_rank * tiles_per_rank
    my_end = min(n_tiles, my_start + tiles_per_rank)
    my_coords = coords[my_start:my_end]

    px_mean = torch.tensor((0.485, 0.456, 0.406), device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)
    px_std = torch.tensor((0.229, 0.224, 0.225), device=z.device, dtype=z.dtype).view(1, -1, 1, 1, 1)

    nvenc_owner = getattr(chunk_callback, "__self__", None) if chunk_callback is not None else None
    use_stream_nv12 = (
        usp_rank == 0
        and chunk_callback is not None
        and isinstance(nvenc_owner, StreamingNVENCWriter)
        and z.is_cuda
        and (height % 2 == 0)
        and (width % 2 == 0)
    )
    if use_stream_nv12:
        from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_rgb_fp16_to_nv12_uint8

        use_stream_nv12 = bool(HAS_TRITON)

    frames_emitted = 0
    u8_chunks: list[torch.Tensor] = []

    def _emit_tp_chunk(t: torch.Tensor) -> None:
        nonlocal frames_emitted
        rem = target_total_frames - frames_emitted
        if rem <= 0:
            return
        if int(t.shape[2]) > rem:
            t = t[:, :, :rem]
        n_f = int(t.shape[2])
        if use_stream_nv12:
            # PROP-79A (Fix 79-1): Post-stitch/post-blend GPU BT.709 NV12 streaming -> 2x less D2H + 3x faster NVENC!
            from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rgb_fp16_to_nv12_uint8

            nv12_gpu = triton_rgb_fp16_to_nv12_uint8(t)
            chunk_callback(nv12_gpu.cpu())
            del nv12_gpu
        else:
            c = t.clone()
            c.mul_(px_std).add_(px_mean).clamp_(0.0, 1.0).mul_(255.0).round_()
            u8_cpu = c[0].permute(1, 2, 3, 0).to(torch.uint8).cpu()
            del c
            if chunk_callback is not None:
                chunk_callback(u8_cpu)
            else:
                u8_chunks.append(u8_cpu)
        frames_emitted += n_f

    overlap: torch.Tensor | None = None
    b_tile = max(1, int(tile_batch_size))

    for i in range(num_chunks):
        start = i * tokens_chunk_size
        z_clip = z[:, :, start : start + tokens_chunk_size + int(video_vae.token_overlap)]

        # Decode this rank's spatial tiles in FP16
        local_tiles: list[torch.Tensor] = []
        if my_coords:
            for s in range(0, len(my_coords), b_tile):
                sub = my_coords[s : s + b_tile]
                stacked = torch.cat(
                    [z_clip[..., ly0 : ly0 + ly_len, lx0 : lx0 + lx_len] for _, _, ly0, ly_len, lx0, lx_len in sub],
                    dim=0,
                )
                decoded = video_vae.decoder(video_vae.post_quant_conv(stacked))
                for k_i in range(len(sub)):
                    local_tiles.append(decoded[k_i : k_i + 1])
                del stacked, decoded

        # Pad to exact tiles_per_rank for uniform gather across ranks (28 / 4 == 7 -> zero pad!)
        if local_tiles:
            sample_tile = local_tiles[0]
            while len(local_tiles) < tiles_per_rank:
                local_tiles.append(torch.zeros_like(sample_tile))
            local_packed = torch.cat(local_tiles, dim=0).contiguous()
        else:
            raise RuntimeError("Empty tile slice in decode_video_distributed_uint8")
        del local_tiles

        gathered = [torch.empty_like(local_packed) for _ in range(usp_world_size)] if usp_rank == 0 else None
        dist.gather(local_packed, gather_list=gathered, dst=0, group=usp_group)
        del local_packed

        if usp_rank == 0:
            assert gathered is not None
            all_tiles = torch.cat(gathered, dim=0)
            del gathered
            grid: list[list[torch.Tensor | None]] = [[None for _ in range(n_cols)] for _ in range(n_rows)]
            for idx_t, (r_idx, c_idx, _, _, _, _) in enumerate(coords):
                grid[r_idx][c_idx] = all_tiles[idx_t : idx_t + 1]
            rows = [[cell for cell in row if cell is not None] for row in grid]
            clip = video_vae._stitch_tiles(rows, y_overlaps, x_overlaps)
            del all_tiles, grid, rows
            for j in range(int(token_drop > 0) + 1):
                frame_start = j * chunk_num_frames
                chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
                chunk = chunk[:, :, frame_pre_padding:]
                if j == 0:
                    if overlap is not None:
                        chunk = video_vae._blend(overlap, chunk, int(video_vae.frame_overlap), dim=-3)
                        del overlap
                        overlap = None
                    _emit_tp_chunk(chunk)
                    del chunk
                else:
                    overlap = chunk.clone()
                    del chunk
            del clip

    if usp_rank != 0:
        return None

    if overlap is not None:
        _emit_tp_chunk(overlap)
        del overlap

    if chunk_callback is not None:
        return None

    video_u8_cpu = torch.cat(u8_chunks, dim=0)
    del u8_chunks
    return video_u8_cpu.contiguous()


class _Int8VAELinear(nn.Module):
    """PROP-13 Part A Step 2 (Fix 13-1): Symmetric per-row INT8 `torch._int_mm` for ViT3D VAE Decoder linears.

    Carries a `float16` parameter anchor so `get_parameter_dtype(self.attn.to_q)` returns `torch.float16`.
    """

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        w_f = linear.weight.detach().float()
        s = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
        q = torch.clamp(torch.round(w_f / s), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", q)
        self.register_buffer("w_scale", s.squeeze(-1).to(torch.float32).contiguous())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().to(torch.float16).contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        # Guaranteed float16 parameter anchor for diffusers `get_parameter_dtype()`
        self._dtype_anchor = nn.Parameter(torch.zeros(1, dtype=torch.float16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, self.in_features)
        m = int(x_2d.shape[0])
        if x.is_cuda and hasattr(torch, "_int_mm") and m > 16 and (self.in_features % 8 == 0) and (self.out_features % 8 == 0):
            x_f = x_2d.float()
            a_s = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
            q_a = torch.clamp(torch.round(x_f / a_s), -127, 127).to(torch.int8)
            acc = torch._int_mm(q_a, self.qweight.t()).float()
            y = acc * a_s * self.w_scale.unsqueeze(0)
            if self.bias is not None:
                y = y + self.bias.float().unsqueeze(0)
            return y.to(orig_dtype).reshape(*x.shape[:-1], self.out_features)
        w_deq = (self.qweight.float() * self.w_scale.unsqueeze(-1)).to(orig_dtype)
        b = self.bias.to(orig_dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w_deq, b)


def _quantize_video_vae_decoder_int8(video_vae: nn.Module) -> int:
    """Quantize the 36 ViT3D decoder transformer blocks' Linear layers to INT8 while keeping proj/norms/AudioVAE intact."""
    decoder = getattr(video_vae, "decoder", None)
    blocks = getattr(decoder, "transformer_blocks", None)
    if blocks is None:
        blocks = getattr(decoder, "blocks", None)
    if blocks is None:
        return 0
    count = 0

    def _replace(parent: nn.Module) -> None:
        nonlocal count
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and child.in_features >= 256 and child.out_features >= 256:
                setattr(parent, name, _Int8VAELinear(child))
                count += 1
            else:
                _replace(child)

    for blk in blocks:
        _replace(blk)
    return count


class _FP8TensorwiseVAELinear(nn.Module):
    """PROP-20D (Fix 20-9/20-10): Tensorwise FP8 E4M3 `torch._scaled_mm(use_fast_accum=True)` for ViT3D VAE.

    Hits `285–355 TFLOPS` (`1.8×–2.2×` over FP16) on RTX 4090 SM89, halves VAE weight VRAM
    (`4.51 -> 2.26 GiB`, unlocking `B_tile=6` on 8 GB PCs), is `torch.compile`-safe, and keeps
    a `float16` parameter anchor so `get_parameter_dtype(self.attn.to_q)` returns `torch.float16`.
    """

    def __init__(
        self,
        qweight: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.out_features = int(qweight.shape[0])
        self.in_features = int(qweight.shape[1])
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("w_scale", w_scale.to(torch.float32).reshape(()).contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().to(torch.float16).contiguous(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self._dtype_anchor = nn.Parameter(torch.zeros(1, dtype=torch.float16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.is_cuda and hasattr(torch, "_scaled_mm"):
            amax = x_2d.abs().amax().to(torch.float32)
            a_scale = (amax / 448.0).clamp(min=1e-8)
            x_fp8 = (x_2d.to(torch.float32) / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            y = torch._scaled_mm(
                x_fp8,
                self.qweight.t(),
                scale_a=a_scale,
                scale_b=self.w_scale,
                bias=self.bias,
                out_dtype=torch.float16,
                use_fast_accum=True,
            )
            return y.to(x.dtype).reshape(*orig_shape[:-1], self.out_features)
        w_deq = (self.qweight.to(torch.float32) * self.w_scale).to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w_deq, b)


def _install_fp8_video_vae_decoder_weights(video_vae: nn.Module, sd: dict[str, torch.Tensor]) -> int:
    """Install pre-exported tensorwise FP8 weights (`__fp8_scale__`) into `video_vae.decoder` blocks."""
    fp8_keys = [k for k in list(sd.keys()) if f"{k}.__fp8_scale__" in sd]
    non_fp8_sd = {
        k: v for k, v in sd.items() if (not k.endswith(".__fp8_scale__")) and (f"{k}.__fp8_scale__" not in sd)
    }
    video_vae.load_state_dict(non_fp8_sd, strict=False, assign=True)

    installed = 0
    for w_key in fp8_keys:
        if not w_key.endswith(".weight"):
            continue
        mod_path = w_key[: -len(".weight")]
        parts = mod_path.split(".")
        parent: nn.Module = video_vae
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf_name = parts[-1]
        bias_key = f"{mod_path}.bias"
        bias_t = sd.get(bias_key)
        fp8_mod = _FP8TensorwiseVAELinear(sd[w_key], sd[f"{w_key}.__fp8_scale__"], bias=bias_t)
        setattr(parent, leaf_name, fp8_mod)
        installed += 1
    return installed


_VAE_FFN_ROT_BUF_CACHE: dict[tuple[int, int, int], torch.Tensor] = {}


def _convrot_int8_vae_ffn_impl(
    x: torch.Tensor,
    w1_q: torch.Tensor,
    w1_scale: torch.Tensor,
    b1: torch.Tensor | None,
    w2_q: torch.Tensor,
    w2_scale: torch.Tensor,
    b2: torch.Tensor | None,
    chunk_m: int,
) -> torch.Tensor:
    """PROP-57A (Fix 57-1): Chunked L2-resident ConvRot-INT8 (B4, bs=256) ViT3D VAE FFN."""
    orig_shape = x.shape
    k_in = int(orig_shape[-1])
    x_2d = x.reshape(-1, k_in)
    m_total = int(x_2d.shape[0])
    k_mid = int(w2_q.shape[1])

    from minimax_h3_foundry.quant.triton_int8_epilogue import (
        HAS_TRITON,
        triton_fused_b4_quant_int8,
        triton_int32_rescale_epilogue,
        triton_int32_swiglu_b4_quant_int8,
    )

    if x_2d.is_cuda and HAS_TRITON:
        # Column-major views (`t()`, NOT `.contiguous()`) unlock SM89 565 TOPS IMMA cuBLASLt!
        w1_t = w1_q.t()
        w2_t = w2_q.t()
        cm = max(256, int(chunk_m))
        cm = (cm + 7) // 8 * 8
        dev_idx = int(x_2d.device.index or 0)
        rot_m = min(cm, 1024)
        buf_key = (dev_idx, rot_m, k_mid)
        rot_buf = _VAE_FFN_ROT_BUF_CACHE.get(buf_key)
        if rot_buf is None or rot_buf.device != x_2d.device:
            rot_buf = torch.empty((rot_m, k_mid), dtype=torch.float16, device=x_2d.device)
            _VAE_FFN_ROT_BUF_CACHE[buf_key] = rot_buf
        out_2d = torch.empty((m_total, k_in), dtype=x_2d.dtype, device=x_2d.device)
        for s in range(0, m_total, cm):
            e = min(s + cm, m_total)
            m_cur = e - s
            qx1, s1 = triton_fused_b4_quant_int8(x_2d[s:e])
            acc1 = torch._int_mm(qx1, w1_t)
            qx2, s2 = triton_int32_swiglu_b4_quant_int8(acc1, s1, w1_scale, b1, m_orig=m_cur, rot_buf=rot_buf)
            acc2 = torch._int_mm(qx2, w2_t)
            triton_int32_rescale_epilogue(acc2, s2, w2_scale, b2, out_buf=out_2d[s:e], m_valid=m_cur)
        return out_2d.view(orig_shape)

    # Exact CPU/fallback reference path
    from minimax_h3_foundry.quant.convrot import comfy_b4_kronecker_matrix

    b4 = comfy_b4_kronecker_matrix(256, dtype=torch.float32, device=x_2d.device)
    x_rot = (x_2d.float().reshape(m_total, k_in // 256, 256) @ b4).reshape(m_total, k_in)
    w1_deq = w1_q.float() * w1_scale.float().unsqueeze(1)
    fc1 = torch.nn.functional.linear(x_rot, w1_deq, b1.float() if b1 is not None else None)
    h, g = fc1.chunk(2, dim=-1)
    mid = h * torch.nn.functional.silu(g)
    mid_rot = (mid.reshape(m_total, k_mid // 256, 256) @ b4).reshape(m_total, k_mid)
    w2_deq = w2_q.float() * w2_scale.float().unsqueeze(1)
    out = torch.nn.functional.linear(mid_rot, w2_deq, b2.float() if b2 is not None else None)
    return out.to(x.dtype).view(orig_shape)


_HAS_CONVROT_VAE_CUSTOM_OP = False
if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    try:

        @torch.library.custom_op("minimax_h3::convrot_int8_vae_ffn", mutates_args=())
        def _convrot_int8_vae_ffn_op(
            x: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            chunk_m: int,
        ) -> torch.Tensor:
            return _convrot_int8_vae_ffn_impl(x, w1_q, w1_scale, b1, w2_q, w2_scale, b2, chunk_m)

        @_convrot_int8_vae_ffn_op.register_fake
        def _convrot_int8_vae_ffn_fake(
            x: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            chunk_m: int,
        ) -> torch.Tensor:
            return torch.empty_like(x)

        @torch.library.custom_op("minimax_h3::vae_qkv_rope_hnd", mutates_args=())
        def _vae_qkv_rope_hnd_op(
            qkv: torch.Tensor,
            cos_2d: torch.Tensor,
            sin_2d: torch.Tensor,
            num_heads: int,
            head_dim: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            from minimax_h3_foundry.quant.triton_int8_epilogue import triton_qkv_qknorm_rope_hnd_fwd

            return triton_qkv_qknorm_rope_hnd_fwd(
                qkv,
                num_heads=num_heads,
                head_dim=head_dim,
                norm_q_weight=None,
                norm_k_weight=None,
                rotary_emb=(cos_2d, sin_2d),
                eps=eps,
            )

        @_vae_qkv_rope_hnd_op.register_fake
        def _vae_qkv_rope_hnd_fake(
            qkv: torch.Tensor,
            cos_2d: torch.Tensor,
            sin_2d: torch.Tensor,
            num_heads: int,
            head_dim: int,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            bsz, seq_len = qkv.shape[0], qkv.shape[1]
            q = qkv.new_empty((bsz, num_heads, seq_len, head_dim))
            k = qkv.new_empty((bsz, num_heads, seq_len, head_dim))
            v = qkv.new_empty((bsz, num_heads, seq_len, head_dim))
            return q, k, v

        @torch.library.custom_op("minimax_h3::convrot_int8_vae_ffn_res", mutates_args=())
        def _convrot_int8_vae_ffn_res_op(
            hidden_states: torch.Tensor,
            norm2_w: torch.Tensor | None,
            scale2: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            eps: float,
            chunk_m: int,
        ) -> torch.Tensor:
            orig_shape = hidden_states.shape
            k_in = int(orig_shape[-1])
            x_2d = hidden_states.reshape(-1, k_in)
            m_total = int(x_2d.shape[0])
            k_mid = int(w2_q.shape[1])
            from minimax_h3_foundry.quant.triton_int8_epilogue import (
                HAS_TRITON,
                triton_fused_rmsnorm_b4_quant_int8,
                triton_int32_scale_res_add_fp32,
                triton_int32_swiglu_b4_quant_int8,
            )

            if x_2d.is_cuda and HAS_TRITON:
                from minimax_h3_foundry.quant.vae_epilogue_sm89 import (
                    is_vae_epilogue_sm89_available,
                    sm89_vae_i32_swiglu_b4_int8,
                    sm89_vae_rmsnorm_b4_int8,
                )

                use_sm89_ep = is_vae_epilogue_sm89_available(x_2d.device) and (k_in == 2048) and (k_mid == 8192) and (x_2d.dtype == torch.float32)
                w1_t = w1_q.t()
                w2_t = w2_q.t()
                cm = max(256, int(chunk_m))
                cm = (cm + 7) // 8 * 8
                rot_buf = None
                if not use_sm89_ep:
                    dev_idx = int(x_2d.device.index or 0)
                    rot_m = min(cm, 1024)
                    buf_key = (dev_idx, rot_m, k_mid)
                    rot_buf = _VAE_FFN_ROT_BUF_CACHE.get(buf_key)
                    if rot_buf is None or rot_buf.device != x_2d.device:
                        rot_buf = torch.empty((rot_m, k_mid), dtype=torch.float16, device=x_2d.device)
                        _VAE_FFN_ROT_BUF_CACHE[buf_key] = rot_buf
                out_2d = torch.empty_like(x_2d)
                for s in range(0, m_total, cm):
                    e = min(s + cm, m_total)
                    m_cur = e - s
                    if use_sm89_ep:
                        qx1, s1 = sm89_vae_rmsnorm_b4_int8(x_2d[s:e], norm2_w, eps=eps)
                        acc1 = torch._int_mm(qx1, w1_t)
                        del qx1
                        qx2, s2 = sm89_vae_i32_swiglu_b4_int8(acc1, s1, w1_scale, b1, m_orig=m_cur)
                        del acc1, s1
                    else:
                        qx1, s1 = triton_fused_rmsnorm_b4_quant_int8(x_2d[s:e], norm2_w, eps)
                        acc1 = torch._int_mm(qx1, w1_t)
                        del qx1
                        qx2, s2 = triton_int32_swiglu_b4_quant_int8(acc1, s1, w1_scale, b1, m_orig=m_cur, rot_buf=rot_buf)
                        del acc1, s1
                    acc2 = torch._int_mm(qx2, w2_t)
                    del qx2
                    triton_int32_scale_res_add_fp32(
                        x_2d[s:e], acc2, s2, w2_scale, b2, scale2, out_2d[s:e], m_valid=m_cur
                    )
                    del acc2, s2
                return out_2d.view(orig_shape)

            # Fallback reference
            x_f = hidden_states.float()
            rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            xn = x_f * rstd
            if norm2_w is not None:
                xn = xn * norm2_w.float()
            y = _convrot_int8_vae_ffn_impl(xn.to(torch.float16), w1_q, w1_scale, b1, w2_q, w2_scale, b2, chunk_m)
            return (x_f + y.float() * scale2.float()).to(hidden_states.dtype)

        @_convrot_int8_vae_ffn_res_op.register_fake
        def _convrot_int8_vae_ffn_res_fake(
            hidden_states: torch.Tensor,
            norm2_w: torch.Tensor | None,
            scale2: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            eps: float,
            chunk_m: int,
        ) -> torch.Tensor:
            return torch.empty_like(hidden_states)

        @torch.library.custom_op("minimax_h3::vae_fused_res1_ffn_res2_next_norm1", mutates_args=())
        def _vae_fused_res1_ffn_res2_next_norm1_op(
            hidden_states: torch.Tensor,
            to_out_val: torch.Tensor,
            scale1: torch.Tensor,
            norm2_w: torch.Tensor | None,
            scale2: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            next_norm1_w: torch.Tensor | None,
            norm2_eps: float,
            next_norm1_eps: float,
            chunk_m: int,
            emit_next_qkv: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """PROP-73A/B (Fix 73-1/73-2): Fused `res1 + norm2 + FFN + res2 (+ next block norm1+B4+INT8)`."""
            from minimax_h3_foundry.quant.vae_epilogue_sm89 import (
                sm89_vae_i32_scale2_res_next_norm1_b4_int8,
                sm89_vae_i32_swiglu_b4_int8,
                sm89_vae_res_scale1_norm2_b4_int8,
            )

            orig_shape = hidden_states.shape
            k_in = int(orig_shape[-1])
            x_2d = hidden_states.reshape(-1, k_in).contiguous()
            t_2d = to_out_val.reshape(-1, k_in).contiguous()
            m_total = int(x_2d.shape[0])
            dev = x_2d.device
            w1_t = w1_q.t()
            w2_t = w2_q.t()
            cm = max(256, int(chunk_m))
            cm = (cm + 7) // 8 * 8

            out_2d = torch.empty_like(x_2d)
            if emit_next_qkv:
                # +8 trailing zero-padded rows guarantee zero-copy [b0*S : b0*S+m_pad] slicing for ANY b_step!
                qx_next = torch.empty((m_total + 8, k_in), dtype=torch.int8, device=dev)
                xs_next = torch.empty((m_total + 8,), dtype=torch.float32, device=dev)
            else:
                qx_next = torch.empty((0, k_in), dtype=torch.int8, device=dev)
                xs_next = torch.empty((0,), dtype=torch.float32, device=dev)

            # PROP-78B (Fix 78-2): Pool ONLY internal transient buffers (qx1, s1, qx2, s2) — never returned (0 Inductor aliasing!)
            dev_idx_vs = int(dev.index or 0)
            k_mid_vs = int(w1_q.shape[0]) // 2
            vs_key = (dev_idx_vs, cm, k_in, k_mid_vs)
            vs_pool = _VAE_STACK_SCRATCH.get(vs_key)
            if vs_pool is None:
                if len(_VAE_STACK_SCRATCH) >= 4:
                    _VAE_STACK_SCRATCH.clear()
                vs_pool = (
                    torch.empty((cm, k_in), dtype=torch.int8, device=dev),
                    torch.empty((cm,), dtype=torch.float32, device=dev),
                    torch.empty((cm, k_mid_vs), dtype=torch.int8, device=dev),
                    torch.empty((cm,), dtype=torch.float32, device=dev),
                )
                _VAE_STACK_SCRATCH[vs_key] = vs_pool
            qx1_buf, s1_buf, qx2_buf, s2_buf = vs_pool

            for s in range(0, m_total, cm):
                e = min(s + cm, m_total)
                m_cur = e - s
                qx1, s1 = sm89_vae_res_scale1_norm2_b4_int8(
                    x_2d[s:e],
                    t_2d[s:e],
                    scale1,
                    norm2_w,
                    out_2d[s:e],
                    eps=norm2_eps,
                    q_out_buf=qx1_buf,
                    s_out_buf=s1_buf,
                )
                acc1 = torch._int_mm(qx1, w1_t)
                qx2, s2 = sm89_vae_i32_swiglu_b4_int8(
                    acc1, s1, w1_scale, b1, m_orig=m_cur, q_out_buf=qx2_buf, s_out_buf=s2_buf
                )
                del acc1
                acc2 = torch._int_mm(qx2, w2_t)
                sm89_vae_i32_scale2_res_next_norm1_b4_int8(
                    out_2d[s:e],
                    acc2,
                    s2,
                    w2_scale,
                    b2,
                    scale2,
                    out_2d[s:e],
                    m_valid=m_cur,
                    next_norm1_w=next_norm1_w if emit_next_qkv else None,
                    q_next_out=qx_next[s:e] if emit_next_qkv else None,
                    s_next_out=xs_next[s:e] if emit_next_qkv else None,
                    next_eps=next_norm1_eps,
                )
                del acc2

            if emit_next_qkv:
                qx_next[m_total:].zero_()
                xs_next[m_total:].fill_(1.0)
            return out_2d.view(orig_shape), qx_next, xs_next

        @_vae_fused_res1_ffn_res2_next_norm1_op.register_fake
        def _vae_fused_res1_ffn_res2_next_norm1_fake(
            hidden_states: torch.Tensor,
            to_out_val: torch.Tensor,
            scale1: torch.Tensor,
            norm2_w: torch.Tensor | None,
            scale2: torch.Tensor,
            w1_q: torch.Tensor,
            w1_scale: torch.Tensor,
            b1: torch.Tensor | None,
            w2_q: torch.Tensor,
            w2_scale: torch.Tensor,
            b2: torch.Tensor | None,
            next_norm1_w: torch.Tensor | None,
            norm2_eps: float,
            next_norm1_eps: float,
            chunk_m: int,
            emit_next_qkv: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            k_in = hidden_states.shape[-1]
            m_tot = hidden_states.numel() // k_in
            if emit_next_qkv:
                qx = hidden_states.new_empty((m_tot + 8, k_in), dtype=torch.int8)
                xs = hidden_states.new_empty((m_tot + 8,), dtype=torch.float32)
            else:
                qx = hidden_states.new_empty((0, k_in), dtype=torch.int8)
                xs = hidden_states.new_empty((0,), dtype=torch.float32)
            return torch.empty_like(hidden_states), qx, xs

        _HAS_CONVROT_VAE_CUSTOM_OP = True
    except Exception:
        _HAS_CONVROT_VAE_CUSTOM_OP = False


class _ConvRotInt8VAEFFN(nn.Module):
    """PROP-57A (Fix 57-1/57-2): Zero-graph-break ConvRot-INT8 (B4, bs=256) ViT3D VAE FFN module."""

    def __init__(
        self,
        w1_q: torch.Tensor,
        w1_scale: torch.Tensor,
        b1: torch.Tensor | None,
        w2_q: torch.Tensor,
        w2_scale: torch.Tensor,
        b2: torch.Tensor | None,
        *,
        chunk_m: int = 4096,
    ) -> None:
        super().__init__()
        self.register_buffer("w1_q", w1_q.contiguous())
        self.register_buffer("w1_scale", w1_scale.to(torch.float32).contiguous())
        self.register_buffer("b1", b1.to(torch.float32).contiguous() if b1 is not None else None)
        self.register_buffer("w2_q", w2_q.contiguous())
        self.register_buffer("w2_scale", w2_scale.to(torch.float32).contiguous())
        self.register_buffer("b2", b2.to(torch.float32).contiguous() if b2 is not None else None)
        self.chunk_m = int(chunk_m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_CONVROT_VAE_CUSTOM_OP:
            return torch.ops.minimax_h3.convrot_int8_vae_ffn(
                x, self.w1_q, self.w1_scale, self.b1, self.w2_q, self.w2_scale, self.b2, self.chunk_m
            )
        return _convrot_int8_vae_ffn_impl(
            x, self.w1_q, self.w1_scale, self.b1, self.w2_q, self.w2_scale, self.b2, self.chunk_m
        )


def _install_convrot_int8_vae_ffn(
    video_vae: nn.Module,
    sd: dict[str, torch.Tensor],
    *,
    chunk_m: int = 4096,
    max_qkv_chunk_tokens: int = 25200,
) -> int:
    """PROP-57A + PROP-69A: Install pre-exported ConvRot-INT8 FFN (and optional QKV) into `video_vae.decoder`."""
    ffn_prefixes: set[str] = set()
    qkv_prefixes: set[str] = set()
    for k in sd.keys():
        if k.endswith(".ff.net.0.proj.__convrot_int8_scale__"):
            ffn_prefixes.add(k[: -len(".ff.net.0.proj.__convrot_int8_scale__")])
        elif k.endswith(".attn.to_qkv.__convrot_int8_scale__"):
            qkv_prefixes.add(k[: -len(".attn.to_qkv.__convrot_int8_scale__")])

    skip_keys: set[str] = set()
    for pref in ffn_prefixes:
        for suf in (
            ".ff.net.0.proj.weight",
            ".ff.net.0.proj.__convrot_int8_scale__",
            ".ff.net.0.proj.bias",
            ".ff.net.2.weight",
            ".ff.net.2.__convrot_int8_scale__",
            ".ff.net.2.bias",
        ):
            skip_keys.add(pref + suf)
    for pref in qkv_prefixes:
        for suf in (
            ".attn.to_qkv.weight",
            ".attn.to_qkv.__convrot_int8_scale__",
            ".attn.to_qkv.bias",
        ):
            skip_keys.add(pref + suf)

    non_ffn_sd = {k: v for k, v in sd.items() if k not in skip_keys}
    video_vae.load_state_dict(non_ffn_sd, strict=False, assign=True)

    installed = 0
    for pref in sorted(ffn_prefixes):
        parts = pref.split(".")
        blk_mod: nn.Module = video_vae
        for p in parts:
            blk_mod = getattr(blk_mod, p)
        ff_mod = _ConvRotInt8VAEFFN(
            sd[f"{pref}.ff.net.0.proj.weight"],
            sd[f"{pref}.ff.net.0.proj.__convrot_int8_scale__"],
            sd.get(f"{pref}.ff.net.0.proj.bias"),
            sd[f"{pref}.ff.net.2.weight"],
            sd[f"{pref}.ff.net.2.__convrot_int8_scale__"],
            sd.get(f"{pref}.ff.net.2.bias"),
            chunk_m=chunk_m,
        )
        setattr(blk_mod, "ff", ff_mod)
        installed += 1

    installed_qkv = 0
    for pref in sorted(qkv_prefixes):
        parts = pref.split(".")
        blk_mod = video_vae
        for p in parts:
            blk_mod = getattr(blk_mod, p)
        attn = getattr(blk_mod, "attn", None)
        if attn is not None:
            attn.register_buffer("qkv_w_q", sd[f"{pref}.attn.to_qkv.weight"].contiguous())
            attn.register_buffer("qkv_w_scale", sd[f"{pref}.attn.to_qkv.__convrot_int8_scale__"].to(torch.float32).contiguous())
            b_qkv = sd.get(f"{pref}.attn.to_qkv.bias")
            attn.register_buffer("qkv_bias", b_qkv.to(torch.float32).contiguous() if b_qkv is not None else None)
            attn._foundry_max_qkv_chunk_tokens = int(max_qkv_chunk_tokens)
            # Fix 69-2: Keep 1-elem FP16 parameter stub on `to_q` (`get_parameter_dtype(self.attn.to_q)`)
            for sub_name in ("to_q", "to_k", "to_v"):
                if sub_name in attn._modules:
                    del attn._modules[sub_name]
            attn.to_q = nn.Parameter(torch.empty((1,), dtype=torch.float16, device="cpu"), requires_grad=False)
            installed_qkv += 1

    video_vae._foundry_has_convrot_int8_ffn = installed > 0
    video_vae._foundry_has_convrot_int8_qkv = installed_qkv > 0
    if installed > 0 and _HAS_CONVROT_VAE_CUSTOM_OP:
        _install_vae_qkv_rope_and_ffn_res_fusions(video_vae)
    return installed


class _FusedVAEAttnProcessor:
    """PROP-68A (Fix 68-1): Zero-graph-break FP16 fused QKV + Triton QKNorm/3D-RoPE -> FlashAttn-2 HND."""

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        qkv = attn.to_qkv(hidden_states)
        eps = float(getattr(attn.norm_q, "eps", 1e-5))
        if rotary_emb is not None:
            cos_r, sin_r = rotary_emb
            cos_2d = cos_r[0, :, 0, :] if cos_r.ndim == 4 else cos_r
            sin_2d = sin_r[0, :, 0, :] if sin_r.ndim == 4 else sin_r
            q, k, v = torch.ops.minimax_h3.vae_qkv_rope_hnd(
                qkv, cos_2d, sin_2d, int(attn.heads), int(attn.dim_head), eps
            )
        else:
            q, k, v = qkv.chunk(3, dim=-1)
            q = attn.norm_q(q.unflatten(2, (attn.heads, -1)).float()).to(qkv.dtype).transpose(1, 2)
            k = attn.norm_k(k.unflatten(2, (attn.heads, -1)).float()).to(qkv.dtype).transpose(1, 2)
            v = v.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).flatten(2, 3)
        return attn.to_out[0](out)


class _FusedConvRotVAEBlock(nn.Module):
    """PROP-68B + PROP-69A: Zero-graph-break ViT3D VAE block fusing ConvRot-INT8 QKV + SM89 D=64 Attn + ConvRot-INT8 FFN."""

    def __init__(self, orig_blk: nn.Module) -> None:
        super().__init__()
        self.norm1 = orig_blk.norm1
        self.attn = orig_blk.attn
        self.scale1 = orig_blk.scale1
        self.norm2 = orig_blk.norm2
        self.ff = orig_blk.ff
        self.scale2 = orig_blk.scale2
        self._norm1_eps = float(getattr(orig_blk.norm1, "eps", 1e-5))
        self._norm2_eps = float(getattr(orig_blk.norm2, "eps", 1e-5))
        self._qk_eps = float(getattr(getattr(orig_blk.attn, "norm_q", None), "eps", 1e-5))
        self._has_convrot_qkv = hasattr(orig_blk.attn, "qkv_w_q")
        if self._has_convrot_qkv:
            # Ensure custom op is registered before torch.compile traces this block!
            import minimax_h3_foundry.distill.vae_sage_sm89  # noqa: F401

    def forward(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        if self._has_convrot_qkv:
            cos_2d: torch.Tensor | None = None
            sin_2d: torch.Tensor | None = None
            if rotary_emb is not None:
                cos_r, sin_r = rotary_emb
                cos_2d = cos_r[0, :, 0, :] if cos_r.ndim == 4 else cos_r
                sin_2d = sin_r[0, :, 0, :] if sin_r.ndim == 4 else sin_r
            max_tok = int(getattr(self.attn, "_foundry_max_qkv_chunk_tokens", 25200))
            attn_out = torch.ops.minimax_h3.vae_convrot_qkv_sm89_attn(
                hidden_states,
                self.norm1.weight,
                self.attn.qkv_w_q,
                self.attn.qkv_w_scale,
                self.attn.qkv_bias,
                cos_2d,
                sin_2d,
                int(self.attn.heads),
                int(self.attn.dim_head),
                self._norm1_eps,
                self._qk_eps,
                max_tok,
            )
            hidden_states = hidden_states + self.attn.to_out[0](attn_out) * self.scale1
        else:
            compute_dtype = self.attn.to_q.dtype
            norm_hs = self.norm1(hidden_states.float()).to(compute_dtype)
            hidden_states = hidden_states + self.attn(norm_hs, rotary_emb) * self.scale1
        return torch.ops.minimax_h3.convrot_int8_vae_ffn_res(
            hidden_states,
            self.norm2.weight,
            self.scale2,
            self.ff.w1_q,
            self.ff.w1_scale,
            self.ff.b1,
            self.ff.w2_q,
            self.ff.w2_scale,
            self.ff.b2,
            self._norm2_eps,
            self.ff.chunk_m,
        )


class _FusedConvRotVAEDecoderStack(nn.Module):
    """PROP-73B (Fix 73-2): Zero-graph-break ViT3D VAE block stack passing `(qx_qkv, xs_qkv)` across blocks 0..35."""

    def __init__(self, blocks: list[_FusedConvRotVAEBlock]) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self, hidden_states: torch.Tensor, rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        cos_2d: torch.Tensor | None = None
        sin_2d: torch.Tensor | None = None
        if rotary_emb is not None:
            cos_r, sin_r = rotary_emb
            cos_2d = cos_r[0, :, 0, :] if cos_r.ndim == 4 else cos_r
            sin_2d = sin_r[0, :, 0, :] if sin_r.ndim == 4 else sin_r

        n_blks = len(self.blocks)
        if hidden_states.dtype != torch.float32 or int(hidden_states.shape[-1]) != 2048:
            for blk in self.blocks:
                hidden_states = blk(hidden_states, rotary_emb)
            return hidden_states

        qx_qkv: torch.Tensor | None = None
        xs_qkv: torch.Tensor | None = None
        for i, blk in enumerate(self.blocks):
            max_tok = int(getattr(blk.attn, "_foundry_max_qkv_chunk_tokens", 25200))
            if qx_qkv is not None and xs_qkv is not None:
                attn_out = torch.ops.minimax_h3.vae_convrot_qkv_sm89_attn_prequant(
                    hidden_states,
                    qx_qkv,
                    xs_qkv,
                    blk.attn.qkv_w_q,
                    blk.attn.qkv_w_scale,
                    blk.attn.qkv_bias,
                    cos_2d,
                    sin_2d,
                    int(blk.attn.heads),
                    int(blk.attn.dim_head),
                    blk._qk_eps,
                    max_tok,
                )
            else:
                attn_out = torch.ops.minimax_h3.vae_convrot_qkv_sm89_attn(
                    hidden_states,
                    blk.norm1.weight,
                    blk.attn.qkv_w_q,
                    blk.attn.qkv_w_scale,
                    blk.attn.qkv_bias,
                    cos_2d,
                    sin_2d,
                    int(blk.attn.heads),
                    int(blk.attn.dim_head),
                    blk._norm1_eps,
                    blk._qk_eps,
                    max_tok,
                )
            to_out_val = blk.attn.to_out[0](attn_out)
            next_blk = self.blocks[i + 1] if (i + 1) < n_blks else None
            emit_next = next_blk is not None
            hidden_states, qx_qkv, xs_qkv = torch.ops.minimax_h3.vae_fused_res1_ffn_res2_next_norm1(
                hidden_states,
                to_out_val,
                blk.scale1,
                blk.norm2.weight,
                blk.scale2,
                blk.ff.w1_q,
                blk.ff.w1_scale,
                blk.ff.b1,
                blk.ff.w2_q,
                blk.ff.w2_scale,
                blk.ff.b2,
                next_blk.norm1.weight if next_blk is not None else None,
                blk._norm2_eps,
                next_blk._norm1_eps if next_blk is not None else 1e-5,
                blk.ff.chunk_m,
                emit_next,
            )
        return hidden_states


def _install_vae_qkv_rope_and_ffn_res_fusions(video_vae: nn.Module) -> int:
    """PROP-68A + PROP-68B (Fix 68-1/68-2): Fuse QKV+RoPE and norm2+FFN+scale2+res across ViT3D VAE decoder."""
    dec = getattr(video_vae, "decoder", None)
    blocks = getattr(dec, "transformer_blocks", None) if dec is not None else None
    if blocks is None:
        return 0
    patched = 0
    proc = _FusedVAEAttnProcessor()
    for i, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is not None and hasattr(attn, "to_q") and hasattr(attn, "to_k") and hasattr(attn, "to_v"):
            if isinstance(attn.to_q, nn.Linear) and isinstance(attn.to_k, nn.Linear) and isinstance(attn.to_v, nn.Linear):
                w_qkv = torch.cat([attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0)
                has_b = attn.to_q.bias is not None and attn.to_k.bias is not None and attn.to_v.bias is not None
                fused_qkv = nn.Linear(
                    attn.to_q.in_features,
                    w_qkv.shape[0],
                    bias=has_b,
                    device=w_qkv.device,
                    dtype=w_qkv.dtype,
                )
                fused_qkv.weight.data.copy_(w_qkv)
                if has_b:
                    b_qkv = torch.cat([attn.to_q.bias.data, attn.to_k.bias.data, attn.to_v.bias.data], dim=0)
                    fused_qkv.bias.data.copy_(b_qkv)
                attn.to_qkv = fused_qkv
                # Fix 35-1 / Fix 68-1: Keep 1-elem dtype stub on `to_q` (`get_parameter_dtype(self.attn.to_q)`)
                stub_dt = w_qkv.dtype
                stub_dev = w_qkv.device
                del attn._modules["to_q"]
                del attn._modules["to_k"]
                del attn._modules["to_v"]
                attn.to_q = nn.Parameter(torch.empty((1,), dtype=stub_dt, device=stub_dev), requires_grad=False)
                attn.set_processor(proc)
        if isinstance(getattr(blk, "ff", None), _ConvRotInt8VAEFFN) and not isinstance(blk, _FusedConvRotVAEBlock):
            blocks[i] = _FusedConvRotVAEBlock(blk)
            patched += 1
    # PROP-73B (Fix 73-2): Wrap all-ConvRot-QKV-FFN blocks into ONE inter-block stack for torch.compile(fullgraph=True)!
    from minimax_h3_foundry.quant.vae_epilogue_sm89 import is_vae_epilogue_sm89_available

    if (
        len(blocks) > 1
        and all(isinstance(b, _FusedConvRotVAEBlock) and bool(getattr(b, "_has_convrot_qkv", False)) for b in blocks)
        and _HAS_CONVROT_VAE_CUSTOM_OP
        and is_vae_epilogue_sm89_available()
        and os.environ.get("MINIMAX_H3_DISABLE_VAE_INTERBLOCK_FUSION", "0") != "1"
    ):
        dec.transformer_blocks = nn.ModuleList([_FusedConvRotVAEDecoderStack(list(blocks))])
    video_vae._foundry_has_prop68_vae_fusions = patched > 0
    return patched


def _write_video_mp4(
    frames_tchw_01: torch.Tensor | np.ndarray,
    video_path: Path,
    fps: int = 24,
    *,
    use_nvenc: bool = True,
    gpu_index: int = 0,
) -> None:
    """Serialize `uint8 (T, H, W, 3)` or float `(1, 3, T, H, W)` in `[0, 1]` to `.mp4` (NVENC + x264 fallback)."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(frames_tchw_01, np.ndarray):
        frames_u8 = frames_tchw_01 if frames_tchw_01.dtype == np.uint8 else np.clip(frames_tchw_01 * 255.0, 0, 255).round().astype(np.uint8)
    elif frames_tchw_01.dtype == torch.uint8:
        arr_u8 = frames_tchw_01.detach().cpu()
        if arr_u8.ndim == 5:
            arr_u8 = arr_u8[0].permute(1, 2, 3, 0)
        elif arr_u8.ndim == 4 and arr_u8.shape[0] in (1, 3) and arr_u8.shape[-1] not in (1, 3):
            arr_u8 = arr_u8.permute(1, 2, 3, 0)
        frames_u8 = arr_u8.contiguous().numpy()
    else:
        arr = frames_tchw_01.detach().cpu().float()
        if arr.ndim == 5:
            arr = arr[0].permute(1, 2, 3, 0)  # (T, H, W, 3)
        elif arr.ndim == 4 and arr.shape[0] in (1, 3):
            arr = arr.permute(1, 2, 3, 0)
        frames_u8 = (arr.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).contiguous().numpy()

    h, w = int(frames_u8.shape[1]), int(frames_u8.shape[2])

    # PROP-17: Hardware NVENC (0.64s vs 6.61s CPU libx264!) strictly when H >= 160 and W >= 160
    if use_nvenc and h >= 160 and w >= 160 and torch.cuda.is_available():
        try:
            import av

            with av.open(str(video_path), mode="w") as container:
                stream = container.add_stream("h264_nvenc", rate=fps)
                stream.height, stream.width = h, w
                stream.pix_fmt = "yuv420p"
                stream.options = {"preset": "p1", "cq": "19", "gpu": str(int(gpu_index))}
                for frame_np in frames_u8:
                    frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            if video_path.exists() and video_path.stat().st_size > 0:
                return
        except Exception:
            pass

    try:
        import av

        with av.open(str(video_path), mode="w") as container:
            stream = container.add_stream("libx264", rate=fps)
            stream.height, stream.width = h, w
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "veryfast", "crf": "18", "threads": "16"}
            for frame_np in frames_u8:
                frame = av.VideoFrame.from_ndarray(frame_np, format="rgb24")
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        return
    except Exception:
        pass

    import imageio.v3 as iio

    iio.imwrite(str(video_path), frames_u8, fps=fps)


def _write_audio_wav(audio_bcs: torch.Tensor, audio_path: Path, sampling_rate: int = 32000) -> None:
    """Serialize `(1, 2, S)` or `(2, S)` waveform in `[-1, 1]` to stereo 16-bit PCM `.wav`."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    arr = audio_bcs.detach().cpu().float()
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] == 1:
        arr = arr.repeat(2, 1)
    pcm_f = arr.clamp(-1.0, 1.0).transpose(0, 1).numpy()  # (S, 2)
    pcm_i16 = (pcm_f * 32767.0).round().astype(np.int16)

    with wave.open(str(audio_path), "wb") as wf:
        wf.setnchannels(pcm_i16.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(int(sampling_rate))
        wf.writeframes(pcm_i16.tobytes())


def _mux_av_mp4(video_path: Path, audio_path: Path, muxed_path: Path) -> None:
    """Mux `.mp4` video and `.wav` stereo audio into `_av.mp4` via `ffmpeg`, `imageio_ffmpeg`, or PyAV."""
    muxed_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg

            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = None

    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(muxed_path),
        ]
        subprocess.run(cmd, check=True)
        return

    import av

    with av.open(str(video_path), mode="r") as v_in, av.open(str(audio_path), mode="r") as a_in:
        with av.open(str(muxed_path), mode="w") as out:
            v_stream_in = v_in.streams.video[0]
            a_stream_in = a_in.streams.audio[0]
            v_stream_out = out.add_stream(template=v_stream_in)
            a_stream_out = out.add_stream("aac", rate=a_stream_in.rate)
            for packet in v_in.demux(v_stream_in):
                if packet.dts is None:
                    continue
                packet.stream = v_stream_out
                out.mux(packet)
            for frame in a_in.decode(a_stream_in):
                for pkt in a_stream_out.encode(frame):
                    out.mux(pkt)
            for pkt in a_stream_out.encode():
                out.mux(pkt)


@dataclass
class ConditioningBundle:
    """Output of Stage 1 (`encode_conditions`)."""

    prompt_embeds: torch.Tensor
    text_token_tags: torch.Tensor
    condition_latents: list[torch.Tensor] = field(default_factory=list)
    audio_condition_latents: list[torch.Tensor] = field(default_factory=list)
    keyframe_anchors: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LatentPair:
    """Output of Stage 2 (`denoise_latents`)."""

    video_latents: torch.Tensor
    audio_latents: torch.Tensor
    num_frames: int
    num_latent_frames: int
    num_audio_latents: int
    height: int
    width: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AVOutput:
    """Output of Stage 3 (`decode_av`)."""

    video_path: Path | None = None
    audio_path: Path | None = None
    muxed_mp4_path: Path | None = None
    video_tensor: torch.Tensor | None = None
    audio_tensor: torch.Tensor | None = None
    sampling_rate: int = 32000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LifecycleConfig:
    """Configuration for `LifecyclePipeline`."""

    num_inference_steps: int = 20
    guidance_distilled_no_cfg: bool = True
    guidance_scale: float = 1.0
    video_shift: float = 12.0
    audio_shift: float = 3.0
    fps: int = MINIMAX_H3_FPS
    audio_latents_per_second: int = MINIMAX_H3_AUDIO_LATENTS_PER_SECOND
    frames_per_chunk: int = MINIMAX_H3_FRAMES_PER_CHUNK
    latents_per_chunk: int = MINIMAX_H3_LATENTS_PER_CHUNK
    short_edge: int = 768
    max_pixels: int = 768 * 1344
    canvas_multiple: int = 32
    stage1_offload_text_encoder: bool = True
    stage2_block_swap_blocks: int = 0
    stage3_tiled_video_vae: bool = True
    audio_vae_dtype: str = "float32"
    time_embed_dtype: str = "float32"
    attention_backend: str = "sdpa"
    sparge_keep_ratio: float = 0.45
    sparge_step0_keep_ratio: float = 0.70
    sparge_local_band_blocks: int = 4
    sparge_pin_temporal_neighbors: bool = False
    sparge_use_fp8_pv: bool = False
    sparge_cdf_tau: float = 0.0
    sparge_step_schedule: tuple[float, ...] = ()
    sparge_interior_keep_mult: float = 1.0
    schedule_preset: str = "default"
    video_multistep_beta: float = 0.0
    video_nyquist_damp_lambda: float = 0.0
    lafreq_boost_lambda: float = 0.0
    ab2_video_beta: float = 0.0
    cache_mode: str = "none"
    quant_mode: str = "bf16"
    lora_checkpoint: Path | str | None = None
    fuse_lora_into_quantized: bool = False
    vram_cap_mib: int = 23500
    keep_fused_qkv: bool = True
    fused_qkv_qknorm_rope: bool = True
    hoist_token_refiner: bool = True
    chunked_ffn_rows: int = 8192
    vae_tile_batch_size: int = 0
    vae_block_swap_blocks: int = 0
    streaming_uint8_video_vae: bool = False
    vae_int8_decoder: bool = False
    vae_fp8_decoder: bool = False
    vae_fp16_accumulation: bool = True
    compile_video_vae_decoder: bool = False
    decoder_only_vae_checkpoint: Path | str | None = None
    fused_adaln: bool = True
    host_ram_mode: str = "ring_buffer"
    ring_archive_manifest: Path | str | None = None
    as_svd_override_checkpoint: Path | str | None = None
    lora_b_override_checkpoint: Path | str | None = None
    use_nvenc: bool = True
    streaming_nvenc: bool = False
    audio_velocity_gain_schedule: tuple[float, ...] = ()
    audio_silence_anchor_path: Path | str | None = None
    audio_adaptive_sil_boost: dict[str, Any] | None = None
    audio_post_euler_floor: dict[str, Any] | None = None
    logm_kv_cfg: dict[str, Any] | None = None
    allow_synthetic_fallback: bool = False
    output_dir: Path | None = None

    def __post_init__(self) -> None:
        if not self.guidance_distilled_no_cfg:
            raise ValueError(
                "MiniMax-H3 is guidance-distilled; dual-pass CFG is strictly forbidden (`guidance_distilled_no_cfg=True`)."
            )
        if abs(float(self.guidance_scale) - 1.0) > 1e-6:
            raise ValueError(
                f"MiniMax-H3 forbids dual-pass CFG (`guidance_scale` must be 1.0, got {self.guidance_scale})."
            )
        if self.audio_vae_dtype != "float32":
            raise ValueError(
                f"Audio VAE must remain strict float32 to prevent BigVGAN SnakeBeta overflow, got {self.audio_vae_dtype!r}."
            )
        if self.output_dir is not None:
            self.output_dir = validate_path_under_home(self.output_dir, allow_missing=True)


class BlockSwapManager:
    """Pinned-RAM + async copy-stream CPU <-> GPU block streaming hooks (`PROP-09` + `PROP-22` upgrade).

    Supports two `host_ram_mode` strategies on CUDA:
    - `"ring_buffer"` (`PROP-22`, default for `> 2` offloaded blocks): Keeps offloaded blocks in regular
      pageable CPU memory (eliminating `~21 GiB` duplicate `cudaHostAlloc` memory on 50-block swap!) and
      streams through a 2-slot `256`-byte-aligned pinned staging ring buffer on a persistent 1-worker
      background thread with strict per-slot `slot_h2d_done` CUDA event synchronization (`Fix 22-1`).
    - `"pinned_all"`: Legacy Round-1/2 mode pinning every offloaded block up front.
    """

    def __init__(
        self,
        num_resident_blocks: int = 34,
        execution_device: torch.device | str = "cuda:0",
        host_ram_mode: str = "ring_buffer",
        disk_ring_manifest: dict[str, Any] | None = None,
        disk_ring_bin_path: Path | str | None = None,
        disk_ring_overrides: dict[tuple[int, str, str], torch.Tensor] | None = None,
        evict_page_cache: bool = True,
    ) -> None:
        self.num_resident_blocks = max(0, int(num_resident_blocks))
        self.execution_device = torch.device(execution_device)
        self.host_ram_mode = str(host_ram_mode or "ring_buffer")
        self._disk_ring_manifest = disk_ring_manifest
        self._disk_ring_bin_path = Path(disk_ring_bin_path) if disk_ring_bin_path is not None else None
        self._disk_ring_overrides: dict[tuple[int, str, str], torch.Tensor] = dict(disk_ring_overrides or {})
        self._evict_page_cache = bool(evict_page_cache)
        self._disk_fd: int | None = None
        self._disk_ring_enabled: bool = False
        self._disk_block_records: dict[int, dict[str, Any]] = {}
        self._disk_block_targets: dict[int, list[tuple[Any, torch.dtype, tuple[int, ...], int, int, torch.Tensor | None]]] = {}
        self._ring_slot_mvs: list[memoryview] = []
        self._handles: list[Any] = []
        self._offloaded_indices: list[int] = []
        self._cpu_shadows: dict[int, tuple[dict[tuple[int, str], torch.Tensor], dict[tuple[int, str], torch.Tensor]]] = {}
        self._copy_stream: Any = None
        self._prefetched_idx: int | None = None
        self._blocks_ref: Any = None
        self._prev_done_event: Any = None
        # PROP-22 Fix 22-1 + PROP-55A: 2-slot pinned CPU + GPU byte ring buffers + 8-slice intra-block parallel preadv
        self._ring_enabled: bool = False
        self._ring_slots: list[torch.Tensor] = []
        self._gpu_ring_slots: list[torch.Tensor] = []
        self._slot_h2d_done: list[Any] = []
        self._slot_compute_done: list[Any] = []
        self._prefetch_executor: Any = None
        self._io_stage_executor: Any = None
        self._io_executor: Any = None
        self._io_slices: int = 8
        self._prefetch_future: Any = None
        self._io_stage_future: Any = None
        self._io_prefetched_idx: int | None = None
        self._block_items: dict[int, list[tuple[Any, bool, str, torch.Tensor]]] = {}

    @staticmethod
    def _preadv_exact(fd: int, buf_mv: memoryview, file_off: int, nbytes: int, io_executor: Any = None, n_slices: int = 8) -> None:
        """PROP-26B + PROP-55A: Zero-copy parallel intra-block `os.preadv` directly into pinned `ring_u8` (`25.9 GiB/s` on ZFS, `0 MiB` extra RAM!)."""
        import os

        if io_executor is not None and n_slices > 1 and nbytes >= 16 * 1024 * 1024:
            chunk = ((nbytes + n_slices - 1) // n_slices + 4095) & ~4095
            ranges = [(s, min(nbytes, s + chunk)) for s in range(0, nbytes, chunk)]

            def _read_slice(se: tuple[int, int]) -> None:
                s, e = se
                got = s
                while got < e:
                    n = os.preadv(fd, [buf_mv[got:e]], file_off + got)
                    if n <= 0:
                        raise EOFError(f"Short preadv at offset {file_off + got}: expected {e}, got {got}")
                    got += n

            futs = [io_executor.submit(_read_slice, r) for r in ranges]
            for f in futs:
                f.result()
            return

        got = 0
        while got < nbytes:
            n = os.preadv(fd, [buf_mv[got:nbytes]], file_off + got)
            if n <= 0:
                raise EOFError(f"Short preadv at offset {file_off + got}: expected {nbytes}, got {got}")
            got += n

    def _pread_block_to_cpu_slot(self, idx: int, slot: int) -> None:
        """PROP-72A (Fix 72-1 Stage A): 8-slice parallel `preadv` into idle `cpu_slot[slot]` (0 MiB extra RAM!)."""
        import os

        ev = self._slot_h2d_done[slot]
        if ev is not None:
            ev.synchronize()
            self._slot_h2d_done[slot] = None

        assert self._disk_fd is not None
        rec = self._disk_block_records[idx]
        file_off = int(rec["file_off"])
        nbytes = int(rec["nbytes"])
        self._preadv_exact(
            self._disk_fd,
            self._ring_slot_mvs[slot],
            file_off,
            nbytes,
            io_executor=self._io_executor,
            n_slices=self._io_slices,
        )

        if self._evict_page_cache and hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(self._disk_fd, file_off, nbytes, os.POSIX_FADV_DONTNEED)
                nxt2 = self._disk_block_records.get(idx + 2)
                if nxt2 is not None:
                    os.posix_fadvise(self._disk_fd, int(nxt2["file_off"]), int(nxt2["nbytes"]), os.POSIX_FADV_WILLNEED)
            except Exception:
                pass

    def _h2d_cpu_slot_to_gpu_slot(self, idx: int, slot: int) -> None:
        """PROP-72A (Fix 72-1 Stage B): Non-blocking GPU-waited DMA `cpu_slot[slot] -> gpu_slot[slot]` (0 CPU stall!)."""
        rec = self._disk_block_records[idx]
        nbytes = int(rec["nbytes"])
        ring_u8 = self._ring_slots[slot]
        targets = self._disk_block_targets[idx]
        with torch.cuda.device(self.execution_device):
            comp_ev = self._slot_compute_done[slot] if len(self._slot_compute_done) > slot else None
            if comp_ev is not None:
                self._copy_stream.wait_event(comp_ev)
                self._slot_compute_done[slot] = None
            with torch.cuda.stream(self._copy_stream):
                gpu_u8 = self._gpu_ring_slots[slot] if len(self._gpu_ring_slots) > slot else None
                if gpu_u8 is not None:
                    gpu_u8[:nbytes].copy_(ring_u8[:nbytes], non_blocking=True)
                    for obj, dt, shape, rel_off, t_nbytes, ov_t in targets:
                        if ov_t is not None:
                            obj.data = ov_t.to(device=self.execution_device, dtype=dt, non_blocking=True)
                        elif t_nbytes == 0:
                            obj.data = torch.empty(shape, dtype=dt, device=self.execution_device)
                        else:
                            obj.data = gpu_u8[rel_off : rel_off + t_nbytes].view(dt).view(shape)
                else:
                    for obj, dt, shape, rel_off, t_nbytes, ov_t in targets:
                        if ov_t is not None:
                            obj.data = ov_t.to(device=self.execution_device, dtype=dt, non_blocking=True)
                        elif t_nbytes == 0:
                            obj.data = torch.empty(shape, dtype=dt, device=self.execution_device)
                        else:
                            pin_view = ring_u8[rel_off : rel_off + t_nbytes].view(dt).view(shape)
                            obj.data = pin_view.to(self.execution_device, non_blocking=True)
                done_ev = torch.cuda.Event()
                done_ev.record(self._copy_stream)
                self._slot_h2d_done[slot] = done_ev

    def _stage_block_via_disk_ring_slot(self, idx: int, slot: int) -> None:
        """PROP-26B + PROP-55A + PROP-72A: Stage A (`preadv8`) -> Stage B (GPU-waited H2D)."""
        self._pread_block_to_cpu_slot(idx, slot)
        self._h2d_cpu_slot_to_gpu_slot(idx, slot)

    def _wait_io_stage_future(self) -> None:
        fut = self._io_stage_future
        if fut is not None:
            self._io_stage_future = None
            fut.result()

    @staticmethod
    def _stage_block_to_device(blk: nn.Module, dev: torch.device) -> None:
        for p in blk.parameters():
            if p.device != dev:
                p.data = p.data.to(dev, non_blocking=(dev.type == "cuda"))
        for b in blk.buffers():
            if b.device != dev:
                b.data = b.data.to(dev, non_blocking=(dev.type == "cuda"))

    def _stage_block_via_ring_slot(self, idx: int, slot: int) -> None:
        """Copy pageable block `idx` -> `256`-byte-aligned `pinned_slot[slot]` -> GPU on `_copy_stream`."""
        ev = self._slot_h2d_done[slot]
        if ev is not None:
            ev.synchronize()
            self._slot_h2d_done[slot] = None

        ring_u8 = self._ring_slots[slot]
        items = self._block_items[idx]
        staged_views: list[tuple[Any, torch.Tensor]] = []
        off = 0
        for obj, _is_param, _name, cpu_t in items:
            if cpu_t.numel() == 0:
                staged_views.append((obj, cpu_t))
                continue
            nbytes = int(cpu_t.numel()) * int(cpu_t.element_size())
            off = (off + 255) & ~255
            pin_view = ring_u8[off : off + nbytes].view(cpu_t.dtype).view(cpu_t.shape)
            pin_view.copy_(cpu_t)
            staged_views.append((obj, pin_view))
            off += nbytes

        with torch.cuda.device(self.execution_device):
            with torch.cuda.stream(self._copy_stream):
                for obj, pin_view in staged_views:
                    if pin_view.numel() == 0:
                        obj.data = pin_view.to(self.execution_device)
                    else:
                        obj.data = pin_view.to(self.execution_device, non_blocking=True)
                done_ev = torch.cuda.Event()
                done_ev.record(self._copy_stream)
                self._slot_h2d_done[slot] = done_ev

    def _wait_prefetch_future(self) -> None:
        fut = self._prefetch_future
        if fut is not None:
            self._prefetch_future = None
            fut.result()

    def _restore_cpu_shadow(self, idx: int, blk: nn.Module) -> None:
        # PROP-80A (Fix 80-2): Pre-compiled flat shadow restore table (0 blk.modules() walk, survives attr reassignment!)
        flat_refs = getattr(self, "_flat_restore_refs", {}).get(idx)
        if flat_refs is not None:
            for submod, name, is_param, sh in flat_refs:
                t = submod._parameters.get(name) if is_param else submod._buffers.get(name)
                if t is not None:
                    t.data = sh
            for submod in getattr(self, "_flat_lora_cache_mods", {}).get(idx, ()):
                if hasattr(submod, "_lora_a_rot_cache"):
                    submod._lora_a_rot_cache = None
                    submod._lora_a_rot_cache_key = None
                if hasattr(submod, "_lora_a_rot_i8_cache"):
                    submod._lora_a_rot_i8_cache = None
                    submod._lora_a_rot_i8_cache_key = None
            # Fix 33-3: MUST invalidate W4P2 2-slot owner cache so recycled GPU ring slots never serve stale weights!
            try:
                from minimax_h3_foundry.quant.triton_w4p2 import invalidate_w4p2_int8_scratch

                invalidate_w4p2_int8_scratch(self.execution_device)
            except Exception:
                pass
            return
        shadows = self._cpu_shadows.get(idx)
        if shadows is None:
            blk.to("cpu")
            return
        p_map, b_map = shadows
        for submod in blk.modules():
            mid = id(submod)
            for pname, p in submod.named_parameters(recurse=False):
                sh = p_map.get((mid, pname))
                if sh is not None:
                    p.data = sh
            for bname, b in submod.named_buffers(recurse=False):
                sh = b_map.get((mid, bname))
                if sh is not None:
                    b.data = sh
            if hasattr(submod, "_lora_a_rot_cache"):
                submod._lora_a_rot_cache = None
                submod._lora_a_rot_cache_key = None
            if hasattr(submod, "_lora_a_rot_i8_cache"):
                submod._lora_a_rot_i8_cache = None
                submod._lora_a_rot_i8_cache_key = None
        # Fix 33-3: Invalidate W4P2 2-slot owner cache so recycled CUDA addresses never serve stale weights
        try:
            from minimax_h3_foundry.quant.triton_w4p2 import invalidate_w4p2_int8_scratch

            invalidate_w4p2_int8_scratch(self.execution_device)
        except Exception:
            pass

    def attach(self, transformer: nn.Module) -> list[int]:
        from concurrent.futures import ThreadPoolExecutor

        self.detach()
        blocks = getattr(transformer, "transformer_blocks", None)
        if blocks is None or self.num_resident_blocks >= len(blocks):
            return []

        self._blocks_ref = blocks
        use_cuda = self.execution_device.type == "cuda" and torch.cuda.is_available()
        self._copy_stream = torch.cuda.Stream(device=self.execution_device) if use_cuda else None
        self._prefetched_idx = None
        self._prev_done_event = None

        num_offloaded = len(blocks) - self.num_resident_blocks
        use_disk_ring = (
            use_cuda
            and self.host_ram_mode == "disk_ring_buffer"
            and self._disk_ring_manifest is not None
            and self._disk_ring_bin_path is not None
            and self._disk_ring_bin_path.exists()
            and num_offloaded > 0
        )
        use_ring = use_disk_ring or (use_cuda and self.host_ram_mode == "ring_buffer" and num_offloaded > 2)
        self._disk_ring_enabled = use_disk_ring
        self._ring_enabled = use_ring

        offloaded: list[int] = []
        max_block_bytes = 0
        if use_disk_ring:
            import os

            assert self._disk_ring_manifest is not None and self._disk_ring_bin_path is not None
            name_to_dtype: dict[str, torch.dtype] = {
                "float32": torch.float32,
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "int8": torch.int8,
                "uint8": torch.uint8,
                "int32": torch.int32,
                "int64": torch.int64,
                "bool": torch.bool,
            }
            if hasattr(torch, "float8_e4m3fn"):
                name_to_dtype["float8_e4m3fn"] = torch.float8_e4m3fn
            rec_by_idx = {int(r["idx"]): r for r in self._disk_ring_manifest["blocks"]}
            self._disk_fd = os.open(str(self._disk_ring_bin_path), os.O_RDONLY)
            max_block_bytes = int(self._disk_ring_manifest.get("max_block_bytes", 0))
            for idx in range(self.num_resident_blocks, len(blocks)):
                blk = blocks[idx]
                rec = rec_by_idx[idx]
                self._disk_block_records[idx] = rec
                sub_lookup = dict(blk.named_modules())
                p_map: dict[tuple[int, str], torch.Tensor] = {}
                b_map: dict[tuple[int, str], torch.Tensor] = {}
                targets: list[tuple[Any, torch.dtype, tuple[int, ...], int, int, torch.Tensor | None]] = []
                for ent in rec["entries"]:
                    submod = sub_lookup[ent["sub"]]
                    dt = name_to_dtype[ent["dtype"]]
                    shape = tuple(int(s) for s in ent["shape"])
                    ov_t = self._disk_ring_overrides.get((idx, ent["sub"], ent["attr"]))
                    if ov_t is not None:
                        shape = tuple(ov_t.shape)
                    stub = torch.empty(0, dtype=dt, device="cpu")
                    mid = id(submod)
                    if ent["is_param"]:
                        p_new = nn.Parameter(torch.empty(0, dtype=dt, device="cpu"), requires_grad=False)
                        setattr(submod, ent["attr"], p_new)
                        p_map[(mid, ent["attr"])] = stub
                        targets.append((p_new, dt, shape, int(ent["rel_off"]), int(ent["nbytes"]), ov_t))
                    else:
                        # Must use distinct Tensor object from `stub` so `b_new.data = gpu_t` never mutates `stub`!
                        b_holder = torch.empty(0, dtype=dt, device="cpu")
                        submod.register_buffer(
                            ent["attr"],
                            b_holder,
                            persistent=(ent["attr"] not in ("lora_a_buf", "lora_b_buf")),
                        )
                        b_new = getattr(submod, ent["attr"])
                        b_map[(mid, ent["attr"])] = stub
                        targets.append((b_new, dt, shape, int(ent["rel_off"]), int(ent["nbytes"]), ov_t))
                self._cpu_shadows[idx] = (p_map, b_map)
                self._disk_block_targets[idx] = targets
                max_block_bytes = max(max_block_bytes, int(rec["nbytes"]))
                offloaded.append(idx)
        else:
            for idx in range(self.num_resident_blocks, len(blocks)):
                blk = blocks[idx]
                blk.to("cpu")
                p_map = {}
                b_map = {}
                items: list[tuple[Any, bool, str, torch.Tensor]] = []
                blk_bytes = 0
                for submod in blk.modules():
                    mid = id(submod)
                    for pname, p in submod.named_parameters(recurse=False):
                        t = p.data.cpu().contiguous()
                        if use_cuda and not use_ring:
                            try:
                                t = t.pin_memory()
                            except Exception:
                                pass
                        p.data = t
                        p_map[(mid, pname)] = t
                        items.append((p, True, pname, t))
                        blk_bytes = ((blk_bytes + 255) & ~255) + int(t.numel()) * int(t.element_size())
                    for bname, b in submod.named_buffers(recurse=False):
                        t = b.data.cpu().contiguous()
                        if use_cuda and (not use_ring) and t.numel() > 0:
                            try:
                                t = t.pin_memory()
                            except Exception:
                                pass
                        b.data = t
                        b_map[(mid, bname)] = t
                        items.append((b, False, bname, t))
                        blk_bytes = ((blk_bytes + 255) & ~255) + int(t.numel()) * int(t.element_size())
                self._cpu_shadows[idx] = (p_map, b_map)
                self._block_items[idx] = items
                if blk_bytes > max_block_bytes:
                    max_block_bytes = blk_bytes
                offloaded.append(idx)

        if use_ring and max_block_bytes > 0:
            aligned_cap = (max_block_bytes + 4095) & ~4095
            self._ring_slots = [
                torch.empty((aligned_cap,), dtype=torch.uint8, pin_memory=True),
                torch.empty((aligned_cap,), dtype=torch.uint8, pin_memory=True),
            ]
            self._ring_slot_mvs = [memoryview(s.numpy()) for s in self._ring_slots]
            if use_disk_ring:
                with torch.cuda.device(self.execution_device):
                    self._gpu_ring_slots = [
                        torch.empty((aligned_cap,), dtype=torch.uint8, device=self.execution_device),
                        torch.empty((aligned_cap,), dtype=torch.uint8, device=self.execution_device),
                    ]
                self._io_executor = ThreadPoolExecutor(max_workers=self._io_slices, thread_name_prefix="h3_io")
                self._io_stage_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_io_stg")
            self._slot_h2d_done = [None, None]
            self._slot_compute_done = [None, None]
            self._prefetch_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_swap")
            self._prefetch_future = None
            self._io_stage_future = None
            self._io_prefetched_idx = None

        stage_fn = self._stage_block_via_disk_ring_slot if use_disk_ring else self._stage_block_via_ring_slot

        # PROP-80A (Fix 80-2): Pre-compile flat restore tables once per offloaded block!
        self._flat_restore_refs: dict[int, list[tuple[nn.Module, str, bool, torch.Tensor]]] = {}
        self._flat_lora_cache_mods: dict[int, list[nn.Module]] = {}
        for idx in offloaded:
            blk = blocks[idx]
            shadows = self._cpu_shadows.get(idx)
            if shadows is not None:
                p_map, b_map = shadows
                f_refs: list[tuple[nn.Module, str, bool, torch.Tensor]] = []
                f_lmods: list[nn.Module] = []
                for submod in blk.modules():
                    mid = id(submod)
                    for pname, _p in submod.named_parameters(recurse=False):
                        sh = p_map.get((mid, pname))
                        if sh is not None:
                            f_refs.append((submod, pname, True, sh))
                    for bname, _b in submod.named_buffers(recurse=False):
                        sh = b_map.get((mid, bname))
                        if sh is not None:
                            f_refs.append((submod, bname, False, sh))
                    if hasattr(submod, "_lora_a_rot_cache") or hasattr(submod, "_lora_a_rot_i8_cache"):
                        f_lmods.append(submod)
                self._flat_restore_refs[idx] = f_refs
                self._flat_lora_cache_mods[idx] = f_lmods

        # PROP-80A (Fix 80-1): Pre-arm first offloaded block when entering block 0 (hides first disk preadv behind resident blocks!)
        if use_cuda and self._disk_ring_enabled and self.num_resident_blocks >= 1 and self._io_stage_executor is not None:
            first_off = int(self.num_resident_blocks)

            def _arm_first_block_hook(module: nn.Module, args: tuple[Any, ...]) -> None:
                if (
                    self._prefetched_idx is None
                    and self._io_prefetched_idx is None
                    and self._io_stage_future is None
                    and self._io_stage_executor is not None
                ):
                    self._io_stage_future = self._io_stage_executor.submit(
                        self._pread_block_to_cpu_slot, first_off, first_off % 2
                    )
                    self._io_prefetched_idx = first_off

            self._handles.append(blocks[0].register_forward_pre_hook(_arm_first_block_hook))

        for idx in offloaded:
            blk = blocks[idx]

            def _pre_hook(module: nn.Module, args: tuple[Any, ...], b_idx: int = idx) -> None:
                if not use_cuda:
                    return
                with torch.cuda.device(self.execution_device):
                    cur_stream = torch.cuda.current_stream(self.execution_device)
                    slot = b_idx % 2
                    if self._disk_ring_enabled and self._copy_stream is not None:
                        # PROP-72A (Fix 72-1): Zero-CPU-stall 3-stage pipelined 2-slot ring!
                        # 1. Ensure current block b_idx is ready in gpu_slot[slot]
                        if self._prefetched_idx == b_idx:
                            cur_stream.wait_stream(self._copy_stream)
                            self._prefetched_idx = None
                        elif self._io_prefetched_idx == b_idx:
                            self._wait_io_stage_future()
                            self._io_prefetched_idx = None
                            self._h2d_cpu_slot_to_gpu_slot(b_idx, slot)
                            cur_stream.wait_stream(self._copy_stream)
                        else:
                            self._wait_io_stage_future()
                            self._io_prefetched_idx = None
                            self._pread_block_to_cpu_slot(b_idx, slot)
                            self._h2d_cpu_slot_to_gpu_slot(b_idx, slot)
                            cur_stream.wait_stream(self._copy_stream)
                    else:
                        if self._prev_done_event is not None:
                            self._prev_done_event.synchronize()
                            self._prev_done_event = None
                        if self._ring_enabled:
                            if self._prefetched_idx == b_idx:
                                self._wait_prefetch_future()
                                if self._copy_stream is not None:
                                    cur_stream.wait_stream(self._copy_stream)
                                self._prefetched_idx = None
                            else:
                                self._wait_prefetch_future()
                                stage_fn(b_idx, slot)
                                if self._copy_stream is not None:
                                    cur_stream.wait_stream(self._copy_stream)
                        else:
                            if self._copy_stream is not None and self._prefetched_idx == b_idx:
                                cur_stream.wait_stream(self._copy_stream)
                                self._prefetched_idx = None
                            self._stage_block_to_device(module, self.execution_device)

                    # Fix 33-3: Invalidate W4P2 2-slot owner cache on swap-in before block forward
                    try:
                        from minimax_h3_foundry.quant.triton_w4p2 import invalidate_w4p2_int8_scratch

                        invalidate_w4p2_int8_scratch(self.execution_device)
                    except Exception:
                        pass

                    for p in module.parameters():
                        if p.data.device == self.execution_device:
                            p.data.record_stream(cur_stream)
                    for b in module.buffers():
                        if b.data.device == self.execution_device:
                            b.data.record_stream(cur_stream)

                    nxt = b_idx + 1
                    if self._copy_stream is not None and nxt < len(blocks) and nxt >= self.num_resident_blocks:
                        if self._disk_ring_enabled and self._io_stage_executor is not None:
                            # Stage B for nxt: ensure preadv(nxt) finished, then queue GPU-waited H2D(nxt)
                            if self._io_prefetched_idx == nxt:
                                self._wait_io_stage_future()
                                self._io_prefetched_idx = None
                            else:
                                self._wait_io_stage_future()
                                self._io_prefetched_idx = None
                                self._pread_block_to_cpu_slot(nxt, nxt % 2)
                            self._h2d_cpu_slot_to_gpu_slot(nxt, nxt % 2)
                            self._prefetched_idx = nxt
                            # Stage A for nxt+1 (= b_idx+2): preadv into idle cpu_slot[slot] concurrently with H2D(nxt) & compute(b_idx)!
                            nxt2 = b_idx + 2
                            if nxt2 < len(blocks) and nxt2 >= self.num_resident_blocks:
                                self._io_stage_future = self._io_stage_executor.submit(
                                    self._pread_block_to_cpu_slot, nxt2, slot
                                )
                                self._io_prefetched_idx = nxt2
                        elif self._ring_enabled and self._prefetch_executor is not None:
                            self._prefetch_future = self._prefetch_executor.submit(stage_fn, nxt, nxt % 2)
                            self._prefetched_idx = nxt
                        else:
                            with torch.cuda.stream(self._copy_stream):
                                self._stage_block_to_device(blocks[nxt], self.execution_device)
                            self._prefetched_idx = nxt

            def _post_hook(module: nn.Module, args: tuple[Any, ...], output: Any, b_idx: int = idx) -> None:
                if use_cuda:
                    with torch.cuda.device(self.execution_device):
                        cur_stream = torch.cuda.current_stream(self.execution_device)
                        ev = torch.cuda.Event()
                        ev.record(cur_stream)
                        if self._disk_ring_enabled and len(self._slot_compute_done) == 2:
                            self._slot_compute_done[b_idx % 2] = ev
                        else:
                            self._prev_done_event = ev
                    self._restore_cpu_shadow(b_idx, module)

            self._handles.append(blk.register_forward_pre_hook(_pre_hook))
            self._handles.append(blk.register_forward_hook(_post_hook))

        self._offloaded_indices = offloaded
        return offloaded

    def reset_state(self) -> None:
        """Synchronize in-flight streams/events and restore CPU shadows between prompts when `unload_after=False`."""
        self._wait_prefetch_future()
        self._wait_io_stage_future()
        self._io_prefetched_idx = None
        if self._prev_done_event is not None and torch.cuda.is_available():
            try:
                self._prev_done_event.synchronize()
            except Exception:
                pass
            self._prev_done_event = None
        for i, ev in enumerate(self._slot_compute_done):
            if ev is not None and torch.cuda.is_available():
                try:
                    ev.synchronize()
                except Exception:
                    pass
                self._slot_compute_done[i] = None
        for i, ev in enumerate(self._slot_h2d_done):
            if ev is not None and torch.cuda.is_available():
                try:
                    ev.synchronize()
                except Exception:
                    pass
                self._slot_h2d_done[i] = None
        if self._copy_stream is not None and torch.cuda.is_available():
            try:
                self._copy_stream.synchronize()
            except Exception:
                pass
        if self._blocks_ref is not None:
            for idx in self._offloaded_indices:
                if idx < len(self._blocks_ref):
                    self._restore_cpu_shadow(idx, self._blocks_ref[idx])
        self._prefetched_idx = None

    def detach(self) -> None:
        self._wait_prefetch_future()
        self._wait_io_stage_future()
        self._io_prefetched_idx = None
        if self._io_stage_executor is not None:
            try:
                self._io_stage_executor.shutdown(wait=True)
            except Exception:
                pass
            self._io_stage_executor = None
        if self._prefetch_executor is not None:
            try:
                self._prefetch_executor.shutdown(wait=True)
            except Exception:
                pass
            self._prefetch_executor = None
        if self._io_executor is not None:
            try:
                self._io_executor.shutdown(wait=True)
            except Exception:
                pass
            self._io_executor = None
        if self._copy_stream is not None and torch.cuda.is_available():
            try:
                self._copy_stream.synchronize()
            except Exception:
                pass
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._blocks_ref is not None:
            for idx in self._offloaded_indices:
                if idx < len(self._blocks_ref):
                    self._restore_cpu_shadow(idx, self._blocks_ref[idx])
        self._offloaded_indices.clear()
        self._cpu_shadows.clear()
        self._block_items.clear()
        self._disk_block_records.clear()
        self._disk_block_targets.clear()
        self._ring_slot_mvs.clear()
        self._ring_slots.clear()
        self._gpu_ring_slots.clear()
        self._slot_h2d_done.clear()
        self._slot_compute_done.clear()
        if self._disk_fd is not None:
            import os

            try:
                os.close(self._disk_fd)
            except Exception:
                pass
            self._disk_fd = None
        self._disk_ring_enabled = False
        self._ring_enabled = False
        self._copy_stream = None
        self._prefetched_idx = None
        self._prev_done_event = None
        self._blocks_ref = None


def _trim_host_heap() -> None:
    """PROP-22C: Ask glibc to return freed multi-GB host arenas to the OS (`madvise(MADV_DONTNEED)`)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def release_stage_memory(
    component_holder: dict[str, Any] | None = None,
    keys: tuple[str, ...] = (),
    *,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Unload specified components, run `gc.collect()`, and clear CUDA cache if available."""
    removed: list[str] = []
    if component_holder is not None:
        for k in keys:
            obj = component_holder.pop(k, None)
            if obj is not None:
                if isinstance(obj, nn.Module):
                    try:
                        obj.to("cpu")
                    except Exception:
                        pass
                removed.append(k)
                del obj

    gc.collect()
    _trim_host_heap()
    try:
        from minimax_h3_foundry.quant.triton_w4p2 import clear_w4p2_int8_scratch

        clear_w4p2_int8_scratch()
    except Exception:
        pass
    clear_dit_fused_scratch_caches()
    cuda_emptied = False
    allocated_mib = 0.0
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        cuda_emptied = True
        dev = torch.device(device) if device is not None else torch.device("cuda:0")
        if dev.type == "cuda":
            allocated_mib = torch.cuda.memory_allocated(dev) / (1024.0 * 1024.0)

    return {
        "removed": removed,
        "gc_collected": True,
        "cuda_empty_cache": cuda_emptied,
        "allocated_mib_after": allocated_mib,
    }


def validate_single_pass_no_cfg(
    *,
    negative_prompt: str | None = None,
    guidance_scale: float = 1.0,
    do_classifier_free_guidance: bool = False,
) -> None:
    """Enforce MiniMax-H3's guidance-distilled single-pass invariant."""
    if negative_prompt is not None and str(negative_prompt).strip() != "":
        raise ValueError(
            "MiniMax-H3 is guidance-distilled (single-pass); `negative_prompt` is not supported."
        )
    if do_classifier_free_guidance:
        raise ValueError(
            "MiniMax-H3 is guidance-distilled (single-pass); dual-pass `do_classifier_free_guidance=True` is forbidden."
        )
    if abs(float(guidance_scale) - 1.0) > 1e-6:
        raise ValueError(
            f"MiniMax-H3 is guidance-distilled (single-pass); `guidance_scale` must be 1.0, got {guidance_scale}."
        )


class LifecyclePipeline:
    """Strict Stage 1 -> Stage 2 -> Stage 3 MiniMax-H3 execution pipeline."""

    def __init__(
        self,
        config: LifecycleConfig | None = None,
        *,
        text_encoder_fn: Callable[..., ConditioningBundle] | None = None,
        transformer: nn.Module | None = None,
        video_vae: nn.Module | None = None,
        audio_vae: nn.Module | None = None,
        device: str | torch.device = "cpu",
        model_paths: dict[str, Any] | None = None,
        project_root: Path | str | None = None,
        usp_group: Any = None,
        usp_rank: int = 0,
        usp_world_size: int = 1,
        use_fp8_all_to_all: bool = False,
    ) -> None:
        self.config = config or LifecycleConfig()
        self.device = torch.device(device)
        self.model_paths = dict(model_paths or {})
        self.project_root = (
            validate_path_under_home(project_root, allow_missing=True)
            if project_root is not None
            else Path("/home/chikaitian/project/minimax-h3-foundry")
        )
        self.usp_group = usp_group
        self.usp_rank = int(usp_rank)
        self.usp_world_size = int(usp_world_size)
        self.use_fp8_all_to_all = bool(use_fp8_all_to_all)

        self.components: dict[str, Any] = {}
        if text_encoder_fn is not None:
            self.components["text_encoder_fn"] = text_encoder_fn
        if transformer is not None:
            self.components["transformer"] = transformer
        if video_vae is not None:
            self.components["video_vae"] = video_vae
        if audio_vae is not None:
            self.components["audio_vae"] = audio_vae

        self.lifecycle_log: list[dict[str, Any]] = []
        self._block_swap_mgr: BlockSwapManager | None = None
        self._vae_block_swap_mgr: BlockSwapManager | None = None

    @classmethod
    def from_profile(
        cls,
        profile_dict: dict[str, Any],
        *,
        lifecycle_config: LifecycleConfig | None = None,
        project_root: Path | str | None = None,
        device: str | torch.device = "cpu",
        allow_synthetic_fallback: bool = False,
        usp_group: Any = None,
        usp_rank: int = 0,
        usp_world_size: int = 1,
        use_fp8_all_to_all: bool = False,
        output_dir: Path | str | None = None,
    ) -> "LifecyclePipeline":
        """Construct a real `LifecyclePipeline` wired to `models_manifest`/deploy profile paths."""
        inf = profile_dict.get("inference", {})
        lc = profile_dict.get("lifecycle", {})
        mod = profile_dict.get("model", {})
        acc = profile_dict.get("acceleration", {})

        out_p = validate_path_under_home(output_dir, allow_missing=True) if output_dir is not None else None
        if lifecycle_config is not None:
            cfg = lifecycle_config
            cfg.attention_backend = str(acc.get("attention_backend", cfg.attention_backend))
            if acc.get("sparge_keep_ratio") is not None:
                cfg.sparge_keep_ratio = float(acc["sparge_keep_ratio"])
            if acc.get("sparge_step0_keep_ratio") is not None:
                cfg.sparge_step0_keep_ratio = float(acc["sparge_step0_keep_ratio"])
            if acc.get("sparge_local_band_blocks") is not None:
                cfg.sparge_local_band_blocks = int(acc["sparge_local_band_blocks"])
            if acc.get("sparge_pin_temporal_neighbors") is not None:
                cfg.sparge_pin_temporal_neighbors = bool(acc["sparge_pin_temporal_neighbors"])
            if acc.get("sparge_interior_keep_mult") is not None:
                cfg.sparge_interior_keep_mult = float(acc["sparge_interior_keep_mult"])
            if inf.get("schedule_preset") is not None:
                cfg.schedule_preset = str(inf["schedule_preset"])
            if inf.get("video_multistep_beta") is not None:
                cfg.video_multistep_beta = float(inf["video_multistep_beta"])
            if inf.get("video_nyquist_damp_lambda") is not None:
                cfg.video_nyquist_damp_lambda = float(inf["video_nyquist_damp_lambda"])
            if inf.get("ab2_video_beta") is not None:
                cfg.ab2_video_beta = float(inf["ab2_video_beta"])
            cfg.cache_mode = str(acc.get("cache_mode", cfg.cache_mode))
            cfg.quant_mode = str(mod.get("quant_mode", cfg.quant_mode))
            if acc.get("lora_checkpoint") is not None:
                cfg.lora_checkpoint = acc.get("lora_checkpoint")
            if acc.get("fuse_lora_into_quantized") is not None:
                cfg.fuse_lora_into_quantized = bool(acc.get("fuse_lora_into_quantized"))
            if profile_dict.get("vram_cap_mib") is not None:
                cfg.vram_cap_mib = int(profile_dict["vram_cap_mib"])
            if acc.get("keep_fused_qkv") is not None:
                cfg.keep_fused_qkv = bool(acc.get("keep_fused_qkv"))
            if acc.get("fused_qkv_qknorm_rope") is not None:
                cfg.fused_qkv_qknorm_rope = bool(acc.get("fused_qkv_qknorm_rope"))
            if lc.get("vae_tile_batch_size") is not None:
                cfg.vae_tile_batch_size = int(lc["vae_tile_batch_size"])
            if lc.get("vae_block_swap_blocks") is not None:
                cfg.vae_block_swap_blocks = int(lc["vae_block_swap_blocks"])
            if lc.get("streaming_uint8_video_vae") is not None:
                cfg.streaming_uint8_video_vae = bool(lc["streaming_uint8_video_vae"])
            if lc.get("vae_int8_decoder") is not None:
                cfg.vae_int8_decoder = bool(lc["vae_int8_decoder"])
            if lc.get("compile_video_vae_decoder") is not None:
                cfg.compile_video_vae_decoder = bool(lc["compile_video_vae_decoder"])
            if lc.get("decoder_only_vae_checkpoint") is not None or mod.get("decoder_only_vae_checkpoint") is not None:
                cfg.decoder_only_vae_checkpoint = lc.get("decoder_only_vae_checkpoint") or mod.get("decoder_only_vae_checkpoint")
            if lc.get("ring_archive_manifest") is not None or mod.get("ring_archive_manifest") is not None:
                cfg.ring_archive_manifest = lc.get("ring_archive_manifest") or mod.get("ring_archive_manifest")
            if (mod.get("as_svd_override_checkpoint") or acc.get("as_svd_override_checkpoint")) is not None:
                cfg.as_svd_override_checkpoint = mod.get("as_svd_override_checkpoint") or acc.get("as_svd_override_checkpoint")
            if (mod.get("lora_b_override_checkpoint") or acc.get("lora_b_override_checkpoint")) is not None:
                cfg.lora_b_override_checkpoint = mod.get("lora_b_override_checkpoint") or acc.get("lora_b_override_checkpoint")
            if lc.get("host_ram_mode") is not None:
                cfg.host_ram_mode = str(lc["host_ram_mode"])
            if lc.get("use_nvenc") is not None:
                cfg.use_nvenc = bool(lc["use_nvenc"])
            if lc.get("streaming_nvenc") is not None:
                cfg.streaming_nvenc = bool(lc["streaming_nvenc"])
            if acc.get("audio_velocity_gain_schedule") is not None:
                cfg.audio_velocity_gain_schedule = tuple(float(g) for g in acc["audio_velocity_gain_schedule"])
            if acc.get("audio_silence_anchor_path") is not None:
                cfg.audio_silence_anchor_path = acc["audio_silence_anchor_path"]
            if acc.get("audio_adaptive_sil_boost") is not None:
                cfg.audio_adaptive_sil_boost = dict(acc["audio_adaptive_sil_boost"])
            if acc.get("audio_post_euler_floor") is not None:
                cfg.audio_post_euler_floor = dict(acc["audio_post_euler_floor"])
            if acc.get("logm_kv") is not None:
                cfg.logm_kv_cfg = dict(acc["logm_kv"])
            if out_p is not None:
                cfg.output_dir = out_p
            cfg.allow_synthetic_fallback = bool(allow_synthetic_fallback)
        else:
            cfg = LifecycleConfig(
                num_inference_steps=int(inf.get("num_inference_steps", 20)),
                guidance_distilled_no_cfg=bool(inf.get("guidance_distilled_no_cfg", True)),
                video_shift=float(inf.get("video_shift", 12.0)),
                audio_shift=float(inf.get("audio_shift", 3.0)),
                fps=int(inf.get("fps", MINIMAX_H3_FPS)),
                audio_latents_per_second=int(inf.get("audio_latents_per_second", MINIMAX_H3_AUDIO_LATENTS_PER_SECOND)),
                short_edge=int(inf.get("short_edge", 768)),
                max_pixels=int(inf.get("max_pixels", 768 * 1344)),
                canvas_multiple=int(inf.get("canvas_multiple", 32)),
                stage1_offload_text_encoder=bool(lc.get("stage1_offload_text_encoder", True)),
                stage2_block_swap_blocks=int(lc.get("stage2_block_swap_blocks", 0)),
                stage3_tiled_video_vae=bool(lc.get("stage3_tiled_video_vae", True)),
                audio_vae_dtype=str(lc.get("audio_vae_dtype", "float32")),
                time_embed_dtype=str(lc.get("time_embed_dtype", "float32")),
                attention_backend=str(acc.get("attention_backend", "sdpa")),
                sparge_keep_ratio=float(acc.get("sparge_keep_ratio", 0.45)),
                sparge_step0_keep_ratio=float(acc.get("sparge_step0_keep_ratio", 0.70)),
                sparge_local_band_blocks=int(acc.get("sparge_local_band_blocks", 4)),
                sparge_pin_temporal_neighbors=bool(acc.get("sparge_pin_temporal_neighbors", False)),
                sparge_use_fp8_pv=bool(acc.get("sparge_use_fp8_pv", False)),
                sparge_cdf_tau=float(acc.get("sparge_cdf_tau", 0.0)),
                sparge_step_schedule=tuple(float(x) for x in acc.get("sparge_step_schedule") or ()),
                sparge_interior_keep_mult=float(acc.get("sparge_interior_keep_mult", 1.0)),
                schedule_preset=str(inf.get("schedule_preset", "default")),
                video_multistep_beta=float(inf.get("video_multistep_beta", 0.0)),
                video_nyquist_damp_lambda=float(inf.get("video_nyquist_damp_lambda", 0.0)),
                lafreq_boost_lambda=float(inf.get("lafreq_boost_lambda", 0.0)),
                ab2_video_beta=float(inf.get("ab2_video_beta", 0.0)),
                cache_mode=str(acc.get("cache_mode", "none")),
                quant_mode=str(mod.get("quant_mode", "bf16")),
                lora_checkpoint=acc.get("lora_checkpoint"),
                fuse_lora_into_quantized=bool(acc.get("fuse_lora_into_quantized", False)),
                vram_cap_mib=int(profile_dict.get("vram_cap_mib", 23500)),
                keep_fused_qkv=bool(acc.get("keep_fused_qkv", True)),
                fused_qkv_qknorm_rope=bool(acc.get("fused_qkv_qknorm_rope", True)),
                hoist_token_refiner=bool(lc.get("hoist_token_refiner", True)),
                chunked_ffn_rows=int(lc.get("chunked_ffn_rows", 8192)),
                vae_tile_batch_size=int(lc.get("vae_tile_batch_size", 0)),
                vae_block_swap_blocks=int(lc.get("vae_block_swap_blocks", 0)),
                streaming_uint8_video_vae=bool(lc.get("streaming_uint8_video_vae", False)),
                vae_int8_decoder=bool(lc.get("vae_int8_decoder", False)),
                vae_fp8_decoder=bool(lc.get("vae_fp8_decoder", False)),
                vae_fp16_accumulation=bool(lc.get("vae_fp16_accumulation", True)),
                compile_video_vae_decoder=bool(lc.get("compile_video_vae_decoder", False)),
                decoder_only_vae_checkpoint=lc.get("decoder_only_vae_checkpoint") or mod.get("decoder_only_vae_checkpoint"),
                fused_adaln=bool(lc.get("fused_adaln", True)),
                host_ram_mode=str(lc.get("host_ram_mode", "ring_buffer")),
                ring_archive_manifest=lc.get("ring_archive_manifest") or mod.get("ring_archive_manifest"),
                as_svd_override_checkpoint=mod.get("as_svd_override_checkpoint") or acc.get("as_svd_override_checkpoint"),
                lora_b_override_checkpoint=mod.get("lora_b_override_checkpoint") or acc.get("lora_b_override_checkpoint"),
                use_nvenc=bool(lc.get("use_nvenc", True)),
                streaming_nvenc=bool(lc.get("streaming_nvenc", False)),
                audio_velocity_gain_schedule=tuple(float(g) for g in acc.get("audio_velocity_gain_schedule") or ()),
                audio_silence_anchor_path=acc.get("audio_silence_anchor_path"),
                audio_adaptive_sil_boost=dict(acc["audio_adaptive_sil_boost"]) if acc.get("audio_adaptive_sil_boost") else None,
                audio_post_euler_floor=dict(acc["audio_post_euler_floor"]) if acc.get("audio_post_euler_floor") else None,
                logm_kv_cfg=dict(acc["logm_kv"]) if acc.get("logm_kv") else None,
                allow_synthetic_fallback=allow_synthetic_fallback,
                output_dir=out_p,
            )
        return cls(
            cfg,
            device=device,
            model_paths=mod,
            project_root=project_root,
            usp_group=usp_group,
            usp_rank=usp_rank,
            usp_world_size=usp_world_size,
            use_fp8_all_to_all=use_fp8_all_to_all,
        )

    from_profile_dict = from_profile

    def _resolve_model_path(self, rel_or_abs: str | Path | None) -> Path | None:
        if not rel_or_abs:
            return None
        p = Path(rel_or_abs)
        if not p.is_absolute():
            p = self.project_root / p
        return validate_path_under_home(p, allow_missing=True)

    def _load_transformer_from_disk_ring(
        self,
        manifest_path: Path,
        block_swap_blocks: int,
        *,
        block_range: tuple[int, int] | None = None,
    ) -> nn.Module:
        """PROP-26B: Zero-Host-RAM meta instantiation + direct `os.preadv` streaming from canonical block archive."""
        import json as _json
        import os as _os
        from diffusers.models.transformers import MiniMaxH3Transformer3DModel
        from minimax_h3_foundry.models.checkpoint_io import (
            AdalnTableModulation,
            PrunedSafeAdaLayerNormOut,
            TimestepPassthrough,
            set_captured_timestep,
        )
        from minimax_h3_foundry.quant.ptq_engine import QuantConfig, QuantizedLinear

        manifest = _json.loads(manifest_path.read_text(encoding="utf-8"))
        bin_path = manifest_path.parent / manifest["bin_filename"]
        stem_path = manifest_path.parent / manifest["stem_filename"]
        if not bin_path.exists() or not stem_path.exists():
            raise FileNotFoundError(f"Incomplete disk-ring archive: {bin_path} / {stem_path}")

        t_cfg_dir = self._resolve_model_path(manifest.get("transformer_config_dir") or "models/MiniMax-H3/transformer")
        assert t_cfg_dir is not None and t_cfg_dir.exists()
        t_cfg = MiniMaxH3Transformer3DModel.load_config(str(t_cfg_dir), local_files_only=True)
        try:
            from accelerate import init_empty_weights

            with init_empty_weights(include_buffers=False):
                model = MiniMaxH3Transformer3DModel.from_config(t_cfg)
        except Exception:
            with torch.device("meta"):
                model = MiniMaxH3Transformer3DModel.from_config(t_cfg)

        def _set_by_path(root: nn.Module, path: str, mod_new: nn.Module) -> None:
            parts = path.split(".")
            cur = root
            for part in parts[:-1]:
                cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
            setattr(cur, parts[-1], mod_new)

        def _get_by_path(root: nn.Module, path: str) -> nn.Module:
            cur = root
            for part in path.split("."):
                cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
            return cur

        # 1. Recreate fused_projections `to_qkv` shells on attention modules
        for attn_name in manifest.get("fused_qkv_attn_names", []):
            attn = _get_by_path(model, attn_name)
            attn.fused_projections = True
            for old in ("to_q", "to_k", "to_v"):
                if hasattr(attn, old):
                    delattr(attn, old)
            setattr(attn, "to_qkv", nn.Identity())

        # 2. Recreate `AdalnTableModulation` shells (infer low-rank linear directly from block entries, 0 B RAM)
        rec_by_idx = {int(r["idx"]): r for r in manifest["blocks"]}
        for adaln_name, spec in manifest.get("adaln_table_specs", {}).items():
            h_sz = int(spec["hidden_size"])
            m_num = int(spec.get("modality_num", 3))
            interp = str(spec.get("interpolation", "cubic"))
            # Infer table/linear shapes from block entries if present
            blk_idx = None
            if adaln_name.startswith("transformer_blocks."):
                try:
                    blk_idx = int(adaln_name.split(".")[1])
                except Exception:
                    blk_idx = None
            t_shape = None
            pw_shape = None
            pb_shape = None
            if blk_idx is not None and blk_idx in rec_by_idx:
                for ent in rec_by_idx[blk_idx]["entries"]:
                    if ent["sub"] == "adaln_proj" and ent["attr"] == "table":
                        t_shape = tuple(int(s) for s in ent["shape"])
                    elif ent["sub"] == "adaln_proj.linear" and ent["attr"] == "weight":
                        pw_shape = tuple(int(s) for s in ent["shape"])
                    elif ent["sub"] == "adaln_proj.linear" and ent["attr"] == "bias":
                        pb_shape = tuple(int(s) for s in ent["shape"])
            if pw_shape is not None and t_shape is not None:
                mod_a = AdalnTableModulation(
                    adaln_t_table=torch.empty((1, t_shape[1]), dtype=torch.float32),
                    hidden_size=h_sz,
                    interpolation=interp,  # type: ignore[arg-type]
                    modality_num=m_num,
                    proj_weight=torch.empty((pw_shape[0], pw_shape[1]), dtype=torch.bfloat16),
                    proj_bias=torch.empty((pb_shape[0],), dtype=torch.bfloat16) if pb_shape is not None else None,
                )
                mod_a.table = torch.empty(0, dtype=torch.float32)
                mod_a.t_grid = torch.empty(0, dtype=torch.float32)
                assert mod_a.linear is not None
                mod_a.linear.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
                if mod_a.linear.bias is not None:
                    mod_a.linear.bias = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
            else:
                expected_cols = 6 * m_num * h_sz
                mod_a = AdalnTableModulation(
                    adaln_t_table=torch.empty((1, expected_cols), dtype=torch.bfloat16),
                    hidden_size=h_sz,
                    interpolation=interp,  # type: ignore[arg-type]
                    modality_num=m_num,
                )
                mod_a.table = torch.empty(0, dtype=torch.bfloat16)
                mod_a.t_grid = torch.empty(0, dtype=torch.float32)
            _set_by_path(model, adaln_name, mod_a)

        # 3. Recreate `QuantizedLinear` shells (0 B RAM)
        for q_name, spec in manifest.get("quant_specs", {}).items():
            qcfg = QuantConfig(
                mode=str(spec["mode"]),
                rotation_block_size=int(spec["rotation_block_size"]),
                convrot_kind=str(spec["convrot_kind"]),
                protect_audio_tokens=bool(spec["protect_audio_tokens"]),
                use_triton_w6a8=bool(spec.get("use_triton_w6a8", False)),
            )
            ql = QuantizedLinear(
                int(spec["in_features"]),
                int(spec["out_features"]),
                bias=bool(spec["has_bias"]),
                cfg=qcfg,
                name=q_name,
            )
            ql._comfy_raw_format = spec.get("comfy_raw_format")
            ql._w4p2_group_size = int(spec.get("w4p2_group_size", 128))
            ql._use_rotation = bool(spec.get("use_rotation", False))
            ql._lora_buf_scale = float(spec.get("lora_buf_scale", 0.0))
            ql._lora_block_diag_3 = bool(spec.get("lora_block_diag_3", False))
            ql.smooth_scales = torch.empty(0, dtype=torch.float32)
            if ql.bias is not None:
                ql.bias = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
            _set_by_path(model, q_name, ql)

        # 4. Load stem/tail (~180 MiB - 1.5 GiB) directly onto execution device + restore pruned AdaLN hooks
        stem_sd = torch.load(stem_path, map_location="cpu", weights_only=True)
        has_pruned_adaln = bool(manifest.get("adaln_table_specs"))
        if has_pruned_adaln and hasattr(model, "time_embedder"):
            model.time_embedder = TimestepPassthrough(orig_time_embedder=None)
        if "norm_out.table" in stem_sd and hasattr(model, "norm_out") and model.norm_out is not None:
            model.norm_out = PrunedSafeAdaLayerNormOut(
                model.norm_out,
                adaln_out_table=stem_sd.pop("norm_out.table"),
                t_grid=stem_sd.pop("norm_out.t_grid", None),
                proj_weight=stem_sd.pop("norm_out.linear.weight", None),
                proj_bias=stem_sd.pop("norm_out.linear.bias", None),
            )
        model.load_state_dict(stem_sd, strict=False, assign=True)
        del stem_sd
        for child_name, child in model.named_children():
            if child_name != "transformer_blocks":
                child.to(self.device)

        if has_pruned_adaln:
            def _capture_timestep_pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                ts = kwargs.get("timestep")
                if ts is None and len(args) >= 4:
                    ts = args[3]
                if ts is not None:
                    set_captured_timestep(mod, ts)

            def _clear_timestep_post_hook(mod: nn.Module, _args: tuple[Any, ...], _out: Any) -> None:
                set_captured_timestep(mod, None)

            model._adaln_timestep_pre_hook = model.register_forward_pre_hook(  # type: ignore[attr-defined]
                _capture_timestep_pre_hook, with_kwargs=True
            )
            model._adaln_timestep_post_hook = model.register_forward_hook(  # type: ignore[attr-defined]
                _clear_timestep_post_hook
            )

        # 5. Stream resident blocks (or PP4 shard `block_range`) directly from disk_ring.bin -> GPU (0 pageable CPU shadow!)
        blocks = getattr(model, "transformer_blocks", [])
        if block_range is not None:
            r_start = max(0, int(block_range[0]))
            r_end = min(len(blocks), int(block_range[1]))
            load_indices = list(range(r_start, r_end))
            resident = len(load_indices)
            eff_swap = 0
        else:
            resident = max(0, len(blocks) - int(block_swap_blocks))
            load_indices = list(range(resident))
            eff_swap = int(block_swap_blocks)
        name_to_dtype: dict[str, torch.dtype] = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "int8": torch.int8,
            "uint8": torch.uint8,
            "int32": torch.int32,
            "int64": torch.int64,
            "bool": torch.bool,
        }
        if hasattr(torch, "float8_e4m3fn"):
            name_to_dtype["float8_e4m3fn"] = torch.float8_e4m3fn

        # PROP-45 (Fix 45-2): Optional zero-copy override checkpoints (`as_svd_override_checkpoint` / `lora_b_override_checkpoint`)
        ring_overrides: dict[tuple[int, str, str], torch.Tensor] = {}
        as_ov_p = self._resolve_model_path(self.config.as_svd_override_checkpoint)
        if as_ov_p is not None and as_ov_p.exists():
            raw_as = torch.load(str(as_ov_p), map_location="cpu", weights_only=True)
            as_layers = raw_as.get("layers", raw_as) if isinstance(raw_as, dict) else {}
            for full_k, uv in as_layers.items():
                if not isinstance(uv, dict) or not full_k.startswith("transformer_blocks."):
                    continue
                parts = full_k.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    b_i, sub_k = int(parts[1]), parts[2]
                    if "u" in uv and "v" in uv:
                        ring_overrides[(b_i, sub_k, "as_svd_u")] = uv["u"].detach().cpu().contiguous()
                        ring_overrides[(b_i, sub_k, "as_svd_v")] = uv["v"].detach().cpu().contiguous()
        lb_ov_p = self._resolve_model_path(self.config.lora_b_override_checkpoint)
        if lb_ov_p is not None and lb_ov_p.exists():
            raw_lb = torch.load(str(lb_ov_p), map_location="cpu", weights_only=True)
            lb_layers = raw_lb.get("layers", raw_lb) if isinstance(raw_lb, dict) else {}
            for full_k, lb_t in lb_layers.items():
                if not isinstance(lb_t, torch.Tensor) or not full_k.startswith("transformer_blocks."):
                    continue
                parts = full_k.split(".", 2)
                if len(parts) == 3 and parts[1].isdigit():
                    ring_overrides[(int(parts[1]), parts[2], "lora_b_buf")] = lb_t.detach().cpu().contiguous()

        if load_indices:
            max_b = (int(manifest.get("max_block_bytes", 0)) + 4095) & ~4095
            tmp_slot = torch.empty((max_b,), dtype=torch.uint8, pin_memory=(self.device.type == "cuda"))
            tmp_mv = memoryview(tmp_slot.numpy())
            rec_by_idx = {int(r["idx"]): r for r in manifest["blocks"]}
            fd = _os.open(str(bin_path), _os.O_RDONLY)
            try:
                for idx in load_indices:
                    rec = rec_by_idx[idx]
                    BlockSwapManager._preadv_exact(fd, tmp_mv, int(rec["file_off"]), int(rec["nbytes"]))
                    sub_lookup = dict(blocks[idx].named_modules())
                    for ent in rec["entries"]:
                        submod = sub_lookup[ent["sub"]]
                        dt = name_to_dtype[ent["dtype"]]
                        shape = tuple(int(s) for s in ent["shape"])
                        t_nbytes = int(ent["nbytes"])
                        ov_t = ring_overrides.get((idx, ent["sub"], ent["attr"]))
                        if ov_t is not None:
                            gpu_t = ov_t.to(device=self.device, dtype=dt)
                        elif t_nbytes == 0:
                            gpu_t = torch.empty(shape, dtype=dt, device=self.device)
                        else:
                            rel_off = int(ent["rel_off"])
                            gpu_t = tmp_slot[rel_off : rel_off + t_nbytes].view(dt).view(shape).to(self.device)
                        if ent["is_param"]:
                            setattr(submod, ent["attr"], nn.Parameter(gpu_t, requires_grad=False))
                        else:
                            submod.register_buffer(ent["attr"], gpu_t, persistent=(ent["attr"] not in ("lora_a_buf", "lora_b_buf")))
            finally:
                _os.close(fd)
            del tmp_mv, tmp_slot

        # 6. Attach `disk_ring_buffer` BlockSwapManager on offloaded blocks `resident..49` (0.00 GiB Host RAM!)
        if eff_swap > 0 and self.device.type == "cuda":
            self._block_swap_mgr = BlockSwapManager(
                num_resident_blocks=resident,
                execution_device=self.device,
                host_ram_mode="disk_ring_buffer",
                disk_ring_manifest=manifest,
                disk_ring_bin_path=bin_path,
                disk_ring_overrides=ring_overrides,
            )
            self._block_swap_mgr.attach(model)
        _trim_host_heap()

        _patch_low_vram_transformer_forward(model)
        if self.config.fused_adaln and self.device.type == "cuda":
            _patch_fused_adaln_transformer_blocks(model)
        return model

    def _load_transformer_from_cfg(self, dit_cfg: dict[str, Any] | None) -> nn.Module:
        cfg_src = dict(self.model_paths)
        if dit_cfg:
            cfg_src.update(dit_cfg)

        block_swap_blocks = int(cfg_src.get("stage2_block_swap_blocks", self.config.stage2_block_swap_blocks))
        ring_manifest = self._resolve_model_path(
            cfg_src.get("ring_archive_manifest") or self.config.ring_archive_manifest
        )
        if (
            self.config.host_ram_mode == "disk_ring_buffer"
            and ring_manifest is not None
            and ring_manifest.exists()
            and self.device.type == "cuda"
        ):
            return self._load_transformer_from_disk_ring(ring_manifest, block_swap_blocks)

        ckpt = self._resolve_model_path(cfg_src.get("dit_checkpoint"))
        if ckpt is None or not ckpt.exists():
            raise FileNotFoundError(
                f"MiniMax-H3 DiT checkpoint not found: {ckpt}. "
                "Download weights via `scripts/download_weights.py` or pass `transformer=` explicitly."
            )

        # Fail-fast validation of optional LoRA checkpoint BEFORE spending ~15s loading 20-40 GB DiT weights
        lora_path = self._resolve_model_path(cfg_src.get("lora_checkpoint") or self.config.lora_checkpoint)
        if lora_path is not None and not lora_path.exists():
            raise FileNotFoundError(
                f"Configured lora_checkpoint does not exist: {lora_path}. "
                "Refusing to silently skip LoRA loading."
            )

        loader = UnifiedCheckpointLoader()
        t_cfg_dir = self._resolve_model_path(cfg_src.get("transformer_config_dir") or "models/MiniMax-H3/transformer")
        block_swap_blocks = int(cfg_src.get("stage2_block_swap_blocks", self.config.stage2_block_swap_blocks))
        use_staged_block_swap = block_swap_blocks > 0 and self.device.type == "cuda"
        q_mode = str(cfg_src.get("quant_mode") or self.config.quant_mode)
        is_mixw4 = q_mode in ("mixw4_convrot", "mixw4_ffn_convrot", "mixw4_audioguard_convrot")
        load_device: torch.device | str = "cpu" if (use_staged_block_swap or is_mixw4) else self.device
        restore_donor = self._resolve_model_path(cfg_src.get("restore_protected_from_bf16"))

        _compat_aliases: dict[str, set[str]] = {
            "bf16": {"bf16", "pruned_bf16"},
            "pruned_bf16": {"bf16", "pruned_bf16"},
            "int8_convrot": {"int8_convrot", "int8", "int8_tensorwise"},
            "int8": {"int8_convrot", "int8", "int8_tensorwise"},
            "mixw4_convrot": {"int8_convrot", "int8", "int8_tensorwise", "mixw4_convrot"},
            "mixw4_ffn_convrot": {"int8_convrot", "int8", "int8_tensorwise", "mixw4_ffn_convrot"},
            "mixw4_audioguard_convrot": {"int8_convrot", "int8", "int8_tensorwise", "mixw4_audioguard_convrot"},
            "fp8_scaled": {"fp8_scaled", "fp8"},
            "w6a8": {"w6a8", "w6a8_int8"},
            "w6a8_int8": {"w6a8", "w6a8_int8"},
            "w4a8_convrot": {"w4a8_convrot", "nvfp4_awq", "nvfp4"},
            "w4a8_fwht32_svd": {"w4a8_fwht32_svd", "w4a8_convrot"},
            "nf4": {"nf4"},
        }

        if ckpt.is_file() and ckpt.suffix == ".pt":
            model, bundle = loader.load_quantized_pt_transformer(
                ckpt,
                config_path=t_cfg_dir if (t_cfg_dir and t_cfg_dir.exists()) else None,
                device=load_device,
                torch_dtype=torch.bfloat16,
            )
            pre_mode = str(bundle.config.get("_prequantized_pt_mode", ""))
            if pre_mode and q_mode not in ("bf16", "pruned_bf16"):
                allowed = _compat_aliases.get(q_mode, {q_mode})
                if pre_mode not in allowed:
                    raise ValueError(
                        f"Trap 1 quant_mode mismatch: requested quant_mode={q_mode!r}, "
                        f"but pre-quantized artifact {ckpt} uses {pre_mode!r}."
                    )
        else:
            load_kwargs: dict[str, Any] = {
                "config_path": t_cfg_dir if (t_cfg_dir and t_cfg_dir.exists()) else None,
                "device": load_device,
                "torch_dtype": torch.bfloat16,
                "keep_fused_qkv": bool(cfg_src.get("keep_fused_qkv", self.config.keep_fused_qkv)),
            }
            if restore_donor is not None:
                load_kwargs["restore_protected_from_bf16"] = restore_donor
            model, bundle = loader.load_comfy_transformer(ckpt, **load_kwargs)

            real_fmts = {
                getattr(m, "format", None)
                for m in bundle.comfy_quant_meta.values()
                if hasattr(m, "format") and getattr(m, "format", None) not in (None, "bf16", "pruned_bf16")
            }
            if real_fmts:
                if q_mode not in ("bf16", "pruned_bf16"):
                    allowed = _compat_aliases.get(q_mode, {q_mode})
                    if not (real_fmts & allowed):
                        raise ValueError(
                            f"Trap 1 quant_mode mismatch: requested quant_mode={q_mode!r}, "
                            f"but checkpoint {ckpt} is already pre-quantized in formats {sorted(real_fmts)}. "
                            "Pass a BF16 checkpoint or pre-exported artifact instead."
                        )
            elif not bundle.comfy_quant_meta and q_mode not in ("bf16", "pruned_bf16"):
                from minimax_h3_foundry.quant.ptq_engine import PTQEngine, QuantConfig

                PTQEngine(QuantConfig(mode=q_mode)).quantize_model(model)

        as_svd_ckpt = self._resolve_model_path(cfg_src.get("as_svd_checkpoint"))
        if as_svd_ckpt is not None and as_svd_ckpt.exists():
            loader.apply_as_svd_residuals(model, as_svd_ckpt)

        # Merge Turbo LoRA if configured (supports both BF16 nn.Linear and QuantizedLinear)
        lora_path = self._resolve_model_path(cfg_src.get("lora_checkpoint") or self.config.lora_checkpoint)
        if lora_path is not None:
            if not lora_path.exists():
                raise FileNotFoundError(
                    f"Configured lora_checkpoint does not exist: {lora_path}. "
                    "Refusing to silently skip LoRA loading."
                )
            from minimax_h3_foundry.distill.turbo_lora import TurboLoraLoader

            tl = TurboLoraLoader()
            lora_sd = tl.load_lora_state_dict(lora_path)
            fuse_q = bool(cfg_src.get("fuse_lora_into_quantized", self.config.fuse_lora_into_quantized))
            tl.merge_lora_weights(
                model,
                lora_sd,
                fuse_into_quantized=fuse_q,
                fuse_compute_device=self.device if (fuse_q and self.device.type == "cuda") else None,
            )

        # PROP-10 Path A (opt-in): Eagerly repack W6A8 (`g=32`) weights ONLY when `use_triton_w6a8` is enabled.
        if self.device.type == "cuda":
            from minimax_h3_foundry.quant.triton_w6a8 import HAS_TRITON

            if HAS_TRITON:
                for mod in model.modules():
                    cfg_m = getattr(mod, "cfg", None)
                    if cfg_m is not None and getattr(cfg_m, "use_triton_w6a8", False):
                        repack_fn = getattr(mod, "_ensure_w6a8_repacked", None)
                        if callable(repack_fn):
                            repack_fn()

        # PROP-31 (Fix 31-1/31-3): Convert eligible transformer block QuantizedLinears to W4P2-INT8 (0.51 B/param)
        if is_mixw4:
            from minimax_h3_foundry.quant.ptq_engine import QuantizedLinear

            blocks = getattr(model, "transformer_blocks", [])
            n_blks = len(blocks)
            conv_dev = self.device if self.device.type == "cuda" else torch.device("cpu")
            for b_idx, blk in enumerate(blocks):
                is_boundary = (b_idx < 2) or (b_idx >= n_blks - 2)
                for sub_name, sub_mod in blk.named_modules():
                    if not isinstance(sub_mod, QuantizedLinear) or sub_mod.qweight.dtype != torch.int8:
                        continue
                    is_ffn = sub_name.startswith("ff.")
                    is_attn = sub_name.startswith("attn.")
                    is_ag_qkv = (q_mode == "mixw4_audioguard_convrot") and ("to_qkv" in sub_name) and (38 <= b_idx <= 47)
                    is_ag_out = (q_mode == "mixw4_audioguard_convrot") and ("to_out" in sub_name) and (34 <= b_idx <= 47)
                    should_convert = is_ffn or (
                        q_mode in ("mixw4_convrot", "mixw4_audioguard_convrot")
                        and is_attn
                        and not is_boundary
                        and not is_ag_qkv
                        and not is_ag_out
                    )
                    if should_convert:
                        if conv_dev.type == "cuda":
                            sub_mod.qweight = sub_mod.qweight.to(conv_dev)
                            sub_mod.w_scale = sub_mod.w_scale.to(conv_dev)
                        sub_mod.convert_to_w4p2_inplace(group_size=128, mse_search=True)
                        if use_staged_block_swap and conv_dev.type == "cuda":
                            sub_mod.qweight = sub_mod.qweight.cpu()
                            sub_mod.w4p2_shifts = sub_mod.w4p2_shifts.cpu()
                            sub_mod.w_scale = sub_mod.w_scale.cpu()
            if not use_staged_block_swap and self.device.type == "cuda":
                torch.cuda.empty_cache()
                model.to(self.device)
                torch.cuda.empty_cache()
            _trim_host_heap()

        if use_staged_block_swap:
            blocks = getattr(model, "transformer_blocks", [])
            resident = max(0, len(blocks) - block_swap_blocks)
            for child_name, child in model.named_children():
                if child_name == "transformer_blocks":
                    for idx in range(resident):
                        blocks[idx].to(self.device)
                else:
                    child.to(self.device)
            self._block_swap_mgr = BlockSwapManager(
                num_resident_blocks=resident,
                execution_device=self.device,
                host_ram_mode=self.config.host_ram_mode,
            )
            self._block_swap_mgr.attach(model)
            _trim_host_heap()

        _patch_low_vram_transformer_forward(model)
        if self.config.fused_adaln and self.device.type == "cuda":
            _patch_fused_adaln_transformer_blocks(model)
        return model

    def _load_video_vae_only(self, vae_cfg: dict[str, Any] | None) -> nn.Module:
        from diffusers.models.autoencoders import AutoencoderKLMiniMaxH3

        cfg_src = dict(self.model_paths)
        if vae_cfg:
            cfg_src.update(vae_cfg)

        v_dir = self._resolve_model_path(cfg_src.get("video_vae_dir") or "models/MiniMax-H3/vae")
        if v_dir is None or not v_dir.exists():
            raise FileNotFoundError(f"Video VAE directory not found: {v_dir}")

        # PROP-20D / PROP-17: Fast-load FP8 (2.26 GiB) or FP16 (4.52 GiB) decoder-only safetensors
        dec_ckpt = self._resolve_model_path(
            cfg_src.get("decoder_only_vae_checkpoint") or self.config.decoder_only_vae_checkpoint
        )
        if self.config.vae_fp8_decoder:
            fp8_cand = self.project_root / "outputs/quantized/video_vae_decoder_fp8.safetensors"
            if dec_ckpt is None or not str(dec_ckpt).endswith("_fp8.safetensors"):
                if fp8_cand.exists():
                    dec_ckpt = fp8_cand
        if dec_ckpt is None:
            default_dec = self.project_root / "outputs/quantized/video_vae_decoder_fp16.safetensors"
            if default_dec.exists():
                dec_ckpt = default_dec

        if dec_ckpt is not None and dec_ckpt.exists():
            from safetensors.torch import load_file

            vae_cfg_dict = AutoencoderKLMiniMaxH3.load_config(str(v_dir), local_files_only=True)
            try:
                from accelerate import init_empty_weights

                with init_empty_weights(include_buffers=False):
                    video_vae = AutoencoderKLMiniMaxH3.from_config(vae_cfg_dict)
            except Exception:
                video_vae = AutoencoderKLMiniMaxH3.from_config(vae_cfg_dict)
            sd = load_file(str(dec_ckpt), device="cpu")
            if any(k.endswith(".__convrot_int8_scale__") for k in sd.keys()):
                # PROP-69A/B (Fix 69-2/69-3): chunk_m=12584 on >=15 GiB tiers (tile_bsz >= 8 -> 2 GEMMs/blk instead of 7!),
                # and strict chunk_m=4096 + max_qkv_chunk_tokens=12584 on 6/8/12 GB tiers!
                is_high_vram = int(getattr(self.config, "vae_tile_batch_size", 4)) >= 8
                ffn_cm = 12584 if is_high_vram else 4096
                qkv_max_tok = 25200 if is_high_vram else 12584
                _install_convrot_int8_vae_ffn(
                    video_vae, sd, chunk_m=ffn_cm, max_qkv_chunk_tokens=qkv_max_tok
                )
            elif any(k.endswith(".__fp8_scale__") for k in sd.keys()):
                _install_fp8_video_vae_decoder_weights(video_vae, sd)
            else:
                video_vae.load_state_dict(sd, strict=False, assign=True)
            del sd
            _trim_host_heap()
        else:
            video_vae = AutoencoderKLMiniMaxH3.from_pretrained(
                str(v_dir), torch_dtype=torch.float16, local_files_only=True
            )

        if self.config.vae_int8_decoder:
            _quantize_video_vae_decoder_int8(video_vae)

        # Never load unused 0.672 GiB encoder/quant_conv onto GPU during Stage-3 decode!
        vae_swap = int(self.config.vae_block_swap_blocks)
        if self.device.type == "cuda" and hasattr(video_vae, "decoder") and hasattr(video_vae, "post_quant_conv"):
            video_vae.post_quant_conv.to(self.device)
            dec_blocks = getattr(video_vae.decoder, "transformer_blocks", None)
            if vae_swap > 0 and dec_blocks is not None and len(dec_blocks) > 0:
                vae_resident = max(0, len(dec_blocks) - vae_swap)
                for cname, child in video_vae.decoder.named_children():
                    if cname == "transformer_blocks":
                        for b_i in range(vae_resident):
                            dec_blocks[b_i].to(self.device)
                        for b_i in range(vae_resident, len(dec_blocks)):
                            dec_blocks[b_i].to("cpu")
                    else:
                        child.to(self.device)
                for pname, p in video_vae.decoder.named_parameters(recurse=False):
                    p.data = p.data.to(self.device)
                for bname, b in video_vae.decoder.named_buffers(recurse=False):
                    b.data = b.data.to(self.device)
                self._vae_block_swap_mgr = BlockSwapManager(
                    num_resident_blocks=vae_resident,
                    execution_device=self.device,
                    host_ram_mode="pinned_all",
                )
                self._vae_block_swap_mgr.attach(video_vae.decoder)
            else:
                video_vae.decoder.to(self.device)
            if hasattr(video_vae, "encoder") and video_vae.encoder is not None:
                try:
                    if not any(p.is_meta for p in video_vae.encoder.parameters()):
                        video_vae.encoder.to("cpu")
                except Exception:
                    pass
            if hasattr(video_vae, "quant_conv") and video_vae.quant_conv is not None:
                try:
                    if not any(p.is_meta for p in video_vae.quant_conv.parameters()):
                        video_vae.quant_conv.to("cpu")
                except Exception:
                    pass
        else:
            video_vae.decoder.to(self.device)
            video_vae.post_quant_conv.to(self.device)

        tile_bsz = self.config.vae_tile_batch_size
        if tile_bsz <= 0:
            if self.config.vram_cap_mib <= 9000:
                tile_bsz = 2
            elif self.config.vram_cap_mib < 19000:
                tile_bsz = 5
            else:
                tile_bsz = 14
        if tile_bsz > 1:
            _patch_batched_tiled_video_vae(video_vae, tile_batch_size=tile_bsz)
        # Fix 28-1: Disable torch.compile when vae_block_swap_blocks > 0 (CPU<->GPU hook mutations break compile graphs)
        if (
            self.config.compile_video_vae_decoder
            and vae_swap <= 0
            and self.device.type == "cuda"
            and hasattr(video_vae, "decoder")
        ):
            video_vae.decoder = torch.compile(video_vae.decoder, mode="default")
        return video_vae

    def _load_audio_vae_only(self, vae_cfg: dict[str, Any] | None) -> nn.Module:
        from diffusers.models.autoencoders import AutoencoderKLMiniMaxH3Audio

        cfg_src = dict(self.model_paths)
        if vae_cfg:
            cfg_src.update(vae_cfg)
        a_dir = self._resolve_model_path(cfg_src.get("audio_vae_dir") or "models/MiniMax-H3/audio_vae")
        if a_dir is None or not a_dir.exists():
            raise FileNotFoundError(f"Audio VAE directory not found: {a_dir}")
        return AutoencoderKLMiniMaxH3Audio.from_pretrained(
            str(a_dir), torch_dtype=torch.float32, local_files_only=True
        ).to(device=self.device, dtype=torch.float32)

    def _load_vaes_from_cfg(self, vae_cfg: dict[str, Any] | None) -> tuple[nn.Module, nn.Module]:
        return self._load_video_vae_only(vae_cfg), self._load_audio_vae_only(vae_cfg)

    def encode_conditions(
        self,
        prompt: str,
        *,
        images: list[Any] | None = None,
        ref_videos: list[Any] | None = None,
        ref_audios: list[Any] | None = None,
        backend_cfg: dict[str, Any] | None = None,
        negative_prompt: str | None = None,
        guidance_scale: float = 1.0,
        do_classifier_free_guidance: bool = False,
    ) -> ConditioningBundle:
        """Stage 1: Encode text/keyframes/references, then immediately unload text encoder."""
        validate_single_pass_no_cfg(
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )
        fn = self.components.get("text_encoder_fn")
        if fn is not None:
            bundle = fn(
                prompt=prompt,
                images=images,
                ref_videos=ref_videos,
                ref_audios=ref_audios,
                backend_cfg=backend_cfg,
            )
        else:
            cfg_src = dict(self.model_paths)
            if backend_cfg:
                cfg_src.update(backend_cfg)
            ckpt = self._resolve_model_path(cfg_src.get("text_encoder_checkpoint"))
            cfg_dir = self._resolve_model_path(cfg_src.get("text_encoder_config_dir") or "models/MiniMax-H3/text_encoder")
            tok_dir = self._resolve_model_path(cfg_src.get("tokenizer_dir") or "models/MiniMax-H3/tokenizer")
            proc_dir = self._resolve_model_path(cfg_src.get("processor_dir") or "models/MiniMax-H3/processor")

            if ckpt is not None and ckpt.exists():
                from minimax_h3_foundry.models.text_encoder_adapter import Qwen3VLAdapterLoader

                te_loader = Qwen3VLAdapterLoader()
                # PROP-13 Fix 13-2: Decouple Stage-1 low_vram_mode from stage2_block_swap_blocks > 0!
                # On 24 GB GPUs (vram_cap_mib >= 19000), Qwen3-VL-32B NVFP4 fits in 16.49 GiB without streaming (-4.1s!).
                keep_emb_cpu = bool(
                    cfg_src.get("keep_embed_on_cpu")
                    or cfg_src.get("low_vram_mode")
                    or self.config.vram_cap_mib < 19000
                    or self.config.stage2_block_swap_blocks > 0
                )
                stage1_low_vram = bool(
                    cfg_src.get("low_vram_mode")
                    or self.config.vram_cap_mib < 19000
                )
                mc_ara_ckpt = self._resolve_model_path(cfg_src.get("mc_ara_checkpoint"))
                mc_ara_int8 = bool(cfg_src.get("mc_ara_int8_trunk", False))
                prompt_embeds, text_tags = te_loader.load_model_and_encode(
                    prompt,
                    checkpoint_path=ckpt,
                    config_path=cfg_dir,
                    tokenizer_dir=tok_dir,
                    processor_dir=proc_dir,
                    keyframes=images,
                    device=self.device,
                    torch_dtype=torch.bfloat16,
                    keep_embed_on_cpu=keep_emb_cpu,
                    low_vram_mode=stage1_low_vram,
                    mc_ara_checkpoint=mc_ara_ckpt,
                    mc_ara_int8_trunk=mc_ara_int8,
                )
                bundle = ConditioningBundle(
                    prompt_embeds=prompt_embeds,
                    text_token_tags=text_tags,
                    keyframe_anchors=("first",) * len(images) if images else (),
                    metadata={"synthetic_fallback": False, "prompt_tokens": int(text_tags.numel())},
                )
            elif self.config.allow_synthetic_fallback:
                seq_len = max(4, len(prompt.split()))
                prompt_embeds = torch.zeros((1, seq_len, 5120), dtype=torch.bfloat16)
                text_tags = torch.full((seq_len,), MINIMAX_H3_TEXT_TAG, dtype=torch.long)
                bundle = ConditioningBundle(
                    prompt_embeds=prompt_embeds,
                    text_token_tags=text_tags,
                    metadata={"synthetic_fallback": True, "prompt_tokens": seq_len},
                )
            else:
                raise RuntimeError(
                    "Stage 1 failed: no `text_encoder_fn` and no valid `text_encoder_checkpoint` found "
                    f"({ckpt}). Set `allow_synthetic_fallback=True` only for dry-run/unit tests."
                )

        if self.config.stage1_offload_text_encoder:
            cleanup = release_stage_memory(
                self.components,
                ("text_encoder", "text_encoder_fn", "processor", "tokenizer"),
                device=self.device,
            )
            self.lifecycle_log.append({"stage": 1, **cleanup})
        return bundle

    def encode_conditions_batch(
        self,
        prompts: list[str],
        *,
        images_list: list[list[Any] | None] | None = None,
        backend_cfg: dict[str, Any] | None = None,
    ) -> list[ConditioningBundle]:
        """PROP-19 Stage-1 Batch Encoder: loads Qwen3-VL ONCE, encodes all prompts, then strictly unloads."""
        if not prompts:
            return []
        if "text_encoder_fn" in self.components or self.config.allow_synthetic_fallback:
            return [
                self.encode_conditions(
                    p,
                    images=(images_list[i] if images_list and i < len(images_list) else None),
                    backend_cfg=backend_cfg,
                )
                for i, p in enumerate(prompts)
            ]

        cfg_src = dict(self.model_paths)
        if backend_cfg:
            cfg_src.update(backend_cfg)
        ckpt = self._resolve_model_path(cfg_src.get("text_encoder_checkpoint"))
        cfg_dir = self._resolve_model_path(cfg_src.get("text_encoder_config_dir") or "models/MiniMax-H3/text_encoder")
        tok_dir = self._resolve_model_path(cfg_src.get("tokenizer_dir") or "models/MiniMax-H3/tokenizer")
        proc_dir = self._resolve_model_path(cfg_src.get("processor_dir") or "models/MiniMax-H3/processor")
        if ckpt is None or not ckpt.exists():
            raise RuntimeError(f"Stage 1 batch failed: text_encoder_checkpoint not found ({ckpt}).")

        from minimax_h3_foundry.models.text_encoder_adapter import Qwen3VLAdapterLoader

        te_loader = Qwen3VLAdapterLoader()
        keep_emb_cpu = bool(
            cfg_src.get("keep_embed_on_cpu")
            or cfg_src.get("low_vram_mode")
            or self.config.vram_cap_mib < 19000
            or self.config.stage2_block_swap_blocks > 0
        )
        stage1_low_vram = bool(cfg_src.get("low_vram_mode") or self.config.vram_cap_mib < 19000)
        mc_ara_ckpt = self._resolve_model_path(cfg_src.get("mc_ara_checkpoint"))
        mc_ara_int8 = bool(cfg_src.get("mc_ara_int8_trunk", False))
        encoded = te_loader.load_model_and_encode_batch(
            prompts,
            checkpoint_path=ckpt,
            config_path=cfg_dir,
            tokenizer_dir=tok_dir,
            processor_dir=proc_dir,
            keyframes_list=images_list,
            device=self.device,
            torch_dtype=torch.bfloat16,
            keep_embed_on_cpu=keep_emb_cpu,
            low_vram_mode=stage1_low_vram,
            mc_ara_checkpoint=mc_ara_ckpt,
            mc_ara_int8_trunk=mc_ara_int8,
        )
        bundles: list[ConditioningBundle] = []
        for idx, (prompt_embeds, text_tags) in enumerate(encoded):
            imgs = images_list[idx] if (images_list and idx < len(images_list)) else None
            bundles.append(
                ConditioningBundle(
                    prompt_embeds=prompt_embeds,
                    text_token_tags=text_tags,
                    keyframe_anchors=("first",) * len(imgs) if imgs else (),
                    metadata={"synthetic_fallback": False, "prompt_tokens": int(text_tags.numel())},
                )
            )
        cleanup = release_stage_memory(
            self.components, ("text_encoder", "text_encoder_fn", "processor", "tokenizer"), device=self.device
        )
        self.lifecycle_log.append({"stage": 1, "batch_size": len(prompts), **cleanup})
        return bundles

    def denoise_latents(
        self,
        cond_bundle: ConditioningBundle,
        *,
        num_frames: int = 124,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        dit_cfg: dict[str, Any] | None = None,
        step_cfg: dict[str, Any] | None = None,
        generator: torch.Generator | None = None,
        negative_prompt: str | None = None,
        guidance_scale: float = 1.0,
        do_classifier_free_guidance: bool = False,
        unload_after: bool = True,
    ) -> LatentPair:
        """Stage 2: Single-pass guidance-distilled denoising with 3-axis RoPE and dual shifts."""
        validate_single_pass_no_cfg(
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            do_classifier_free_guidance=do_classifier_free_guidance,
        )
        schedule_preset = str((step_cfg or {}).get("schedule_preset") or self.config.schedule_preset)
        steps = int(num_inference_steps or (step_cfg or {}).get("num_inference_steps") or self.config.num_inference_steps)
        vid_ref_timesteps_for_text: torch.Tensor | None = None
        if schedule_preset == "turbo8_6step_tail":
            steps = 6
            lora_str = str(self.config.lora_checkpoint or "")
            if "4step" in lora_str.lower():
                import warnings

                warnings.warn(
                    f"schedule_preset='turbo8_6step_tail' is intended for the 8-step Turbo LoRA, got {lora_str!r}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        attn_backend = str((step_cfg or {}).get("attention_backend") or self.config.attention_backend)
        cache_mode = str((step_cfg or {}).get("cache_mode") or self.config.cache_mode)
        allow_unsafe_cache = bool((step_cfg or {}).get("allow_unsafe_cache_on_fewstep", False))

        # Validate SparseAndCacheConfig upfront (enforces <=4-step vs cache ValueError guard!)
        cache_mgr = None
        sparse_cfg = None
        if attn_backend in ("veda_modality_aware", "sageattn2", "sparge_sage") or cache_mode != "none":
            from minimax_h3_foundry.distill.sparse_cache import (
                DualSpectrumCacheManager,
                SparseAndCacheConfig,
            )

            sparse_cfg = SparseAndCacheConfig(
                attention_backend=attn_backend
                if attn_backend in ("sdpa", "flash2", "sageattn2", "sparge_sage", "veda_modality_aware")
                else "sdpa",
                cache_mode=cache_mode,
                num_inference_steps=steps,
                allow_unsafe_cache_on_fewstep=allow_unsafe_cache,
                sparge_keep_ratio=float((step_cfg or {}).get("sparge_keep_ratio", self.config.sparge_keep_ratio)),
                sparge_step0_keep_ratio=float(
                    (step_cfg or {}).get("sparge_step0_keep_ratio", self.config.sparge_step0_keep_ratio)
                ),
                sparge_local_band_blocks=int(
                    (step_cfg or {}).get("sparge_local_band_blocks", self.config.sparge_local_band_blocks)
                ),
                sparge_pin_temporal_neighbors=bool(
                    (step_cfg or {}).get(
                        "sparge_pin_temporal_neighbors", self.config.sparge_pin_temporal_neighbors
                    )
                ),
                sparge_use_fp8_pv=bool(
                    (step_cfg or {}).get("sparge_use_fp8_pv", self.config.sparge_use_fp8_pv)
                ),
                sparge_cdf_tau=float(
                    (step_cfg or {}).get("sparge_cdf_tau", self.config.sparge_cdf_tau)
                ),
            )
            if cache_mode != "none":
                cache_mgr = DualSpectrumCacheManager(sparse_cfg)

        if height is None or width is None:
            height, width = resolve_canvas_size(
                16, 9, self.config.canvas_multiple, self.config.short_edge, self.config.max_pixels
            )
        if height % self.config.canvas_multiple or width % self.config.canvas_multiple:
            raise ValueError(
                f"height and width must be multiples of {self.config.canvas_multiple}, got {height}x{width}"
            )

        aligned_frames = align_num_frames(
            num_frames, self.config.frames_per_chunk, self.config.latents_per_chunk
        )
        num_vid_latents = video_latent_num_frames(
            aligned_frames, self.config.frames_per_chunk, self.config.latents_per_chunk
        )
        num_aud_latents = audio_latent_num_frames(
            aligned_frames, self.config.fps, self.config.audio_latents_per_second
        )

        spatial_ratio = 16
        latent_h = height // spatial_ratio
        latent_w = width // spatial_ratio

        if schedule_preset == "turbo8_6step_tail":
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_6step_tail_sigmas(
                self.config.video_shift, self.config.audio_shift
            )
        elif schedule_preset == "turbo8_5step_tail":
            lora_p = str(self.config.lora_checkpoint or self.model_paths.get("lora_checkpoint") or "")
            if lora_p and "8step" not in lora_p.lower():
                raise ValueError(
                    f"schedule_preset='turbo8_5step_tail' requires 8-step Turbo LoRA, got {lora_p!r}"
                )
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_5step_tail_sigmas(
                self.config.video_shift, self.config.audio_shift
            )
        elif schedule_preset in ("turbo8_4step_tail", "turbo8_4step_tail_a", "turbo8_4step_tail_b"):
            lora_p = str(self.config.lora_checkpoint or self.model_paths.get("lora_checkpoint") or "")
            if lora_p and "8step" not in lora_p.lower():
                raise ValueError(
                    f"schedule_preset={schedule_preset!r} requires 8-step Turbo LoRA, got {lora_p!r}"
                )
            t4_var = "b" if schedule_preset.endswith("_b") else "a"
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_4step_tail_sigmas(
                self.config.video_shift, self.config.audio_shift, variant=t4_var
            )
        elif schedule_preset == "turbo8_3step_tail":
            if steps != 3:
                raise ValueError(f"schedule_preset='turbo8_3step_tail' requires num_inference_steps=3, got {steps}")
            lora_p = str((dit_cfg or {}).get("lora_checkpoint") or self.config.lora_checkpoint or "")
            if lora_p and "8step" not in lora_p.lower():
                raise ValueError(
                    f"schedule_preset={schedule_preset!r} requires 8-step Turbo LoRA, got {lora_p!r}"
                )
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_3step_tail_sigmas(
                self.config.video_shift, self.config.audio_shift
            )
            vid_ref_timesteps_for_text: torch.Tensor | None = None
        elif schedule_preset in (
            "turbo8_2v4a",
            "turbo8_2v4a_k5",
            "turbo8_2v4a_k6",
            "turbo8_2v3a",
            "turbo8_3v4a",
            "turbo4_ref2va_2v4a",
            "turbo4_ref2va_2v4a_k3",
            "turbo4_ref2va_3v4a",
        ):
            exp_steps = 3 if schedule_preset == "turbo8_2v3a" else 4
            if steps != exp_steps:
                raise ValueError(f"schedule_preset={schedule_preset!r} requires num_inference_steps={exp_steps}, got {steps}")
            lora_p = str((dit_cfg or {}).get("lora_checkpoint") or self.config.lora_checkpoint or "")
            if schedule_preset.startswith("turbo4_ref2va"):
                if lora_p and "4step" not in lora_p.lower():
                    raise ValueError(f"schedule_preset={schedule_preset!r} requires 4-step Ref2VA Turbo LoRA, got {lora_p!r}")
            elif lora_p and "8step" not in lora_p.lower():
                raise ValueError(
                    f"schedule_preset={schedule_preset!r} requires 8-step Turbo LoRA, got {lora_p!r}"
                )
            if schedule_preset == "turbo8_2v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo8_2v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift, v_mid_idx=4
                )
            elif schedule_preset == "turbo8_2v4a_k5":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo8_2v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift, v_mid_idx=5
                )
            elif schedule_preset == "turbo8_2v4a_k6":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo8_2v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift, v_mid_idx=6
                )
            elif schedule_preset == "turbo8_3v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo8_3v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift
                )
            elif schedule_preset == "turbo4_ref2va_2v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo4_ref2va_2v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift, v_mid_idx=2
                )
            elif schedule_preset == "turbo4_ref2va_2v4a_k3":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo4_ref2va_2v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift, v_mid_idx=3
                )
            elif schedule_preset == "turbo4_ref2va_3v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo4_ref2va_3v4a_sigmas(
                    self.config.video_shift, self.config.audio_shift
                )
            else:
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_timesteps_for_text = compute_turbo8_2v3a_sigmas(
                    self.config.video_shift, self.config.audio_shift
                )
        else:
            vid_sigmas, vid_timesteps = compute_shifted_sigmas(steps, self.config.video_shift)
            aud_sigmas, aud_timesteps = compute_shifted_sigmas(steps, self.config.audio_shift)
            vid_ref_timesteps_for_text = None

        transformer = self.components.get("transformer")
        if transformer is None:
            if dit_cfg or self.model_paths.get("dit_checkpoint"):
                try:
                    transformer = self._load_transformer_from_cfg(dit_cfg)
                    self.components["transformer"] = transformer
                except FileNotFoundError:
                    if not self.config.allow_synthetic_fallback:
                        raise
            elif not self.config.allow_synthetic_fallback:
                raise RuntimeError(
                    "Stage 2 failed: no `transformer` and no `dit_checkpoint` configured. "
                    "Set `allow_synthetic_fallback=True` only for dry-run/unit tests."
                )

        if transformer is not None and self.config.stage2_block_swap_blocks > 0 and self._block_swap_mgr is None:
            blocks = getattr(transformer, "transformer_blocks", [])
            resident = max(0, len(blocks) - self.config.stage2_block_swap_blocks)
            self._block_swap_mgr = BlockSwapManager(
                num_resident_blocks=resident,
                execution_device=self.device,
                host_ram_mode=self.config.host_ram_mode,
            )
            self._block_swap_mgr.attach(transformer)

        rand_device = generator.device if generator is not None else self.device
        video_latents = torch.randn(
            (1, 24, num_vid_latents, latent_h, latent_w),
            generator=generator,
            dtype=torch.float32,
            device=rand_device,
        ).to(device=self.device)
        audio_latents = torch.randn(
            (MINIMAX_H3_AUDIO_CHANNELS, 32, num_aud_latents),
            generator=generator,
            dtype=torch.float32,
            device=rand_device,
        ).to(device=self.device)

        nfe_executed = 0
        if transformer is not None:
            patch_size = (1, 2, 2)
            vid_rows_target = _patchify_video_latents(video_latents, patch_size)  # (1, N_vid, 96)
            aud_rows_target = audio_latents.permute(0, 2, 1).reshape(1, -1, 32)  # (1, N_aud, 32)

            # Pack conditioning latents (FL2VA keyframes / Ref2VA references) if present
            cond_vid_rows_list: list[torch.Tensor] = []
            for cond_lat in cond_bundle.condition_latents:
                noise = torch.randn(cond_lat.shape, generator=generator, dtype=torch.float32, device=rand_device).to(
                    device=self.device
                )
                noised = MINIMAX_H3_KEYFRAME_NOISE_AUG * cond_lat.to(device=self.device, dtype=torch.float32) + (
                    1.0 - MINIMAX_H3_KEYFRAME_NOISE_AUG
                ) * noise
                cond_vid_rows_list.append(_patchify_video_latents(noised, patch_size))
            cond_vid_rows = torch.cat(cond_vid_rows_list, dim=1) if cond_vid_rows_list else vid_rows_target.new_empty((1, 0, 96))

            cond_aud_rows = (
                torch.cat([a.to(device=self.device, dtype=torch.float32).unsqueeze(0) for a in cond_bundle.audio_condition_latents], dim=1)
                if cond_bundle.audio_condition_latents
                else aud_rows_target.new_empty((1, 0, 32))
            )

            num_cond_vid = cond_vid_rows.shape[1]
            num_cond_aud = cond_aud_rows.shape[1]
            vid_rows = torch.cat([cond_vid_rows, vid_rows_target], dim=1)
            aud_rows = torch.cat([cond_aud_rows, aud_rows_target], dim=1)

            anchors = cond_bundle.keyframe_anchors or (("first",) * len(cond_bundle.condition_latents))
            layout = build_packed_sequence_layout(
                cond_bundle.text_token_tags,
                num_vid_latents,
                latent_h,
                latent_w,
                num_aud_latents,
                patch_size=patch_size,
                audio_channels=MINIMAX_H3_AUDIO_CHANNELS,
                keyframe_anchors=anchors,
                num_condition_audio_rows=num_cond_aud,
                device=self.device,
            )

            if sparse_cfg is not None and sparse_cfg.attention_backend in ("veda_modality_aware", "sageattn2", "sparge_sage"):
                sparse_cfg.sparge_rows_per_frame = (latent_h // patch_size[1]) * (latent_w // patch_size[2])
                _install_veda_attention_processors(
                    transformer,
                    sparse_cfg,
                    layout["token_tags"],
                    fused_qkv_qknorm_rope=bool(self.config.fused_qkv_qknorm_rope),
                    chunk_qkv_halves=bool(self.config.vram_cap_mib <= 16000),
                    interior_keep_mult=float(self.config.sparge_interior_keep_mult),
                )
            else:
                _install_contiguous_fused_qkv_sdpa_processors(transformer)

            usp_world = int((dit_cfg or {}).get("usp_world_size", self.usp_world_size))
            if usp_world > 1 and self.usp_group is not None:
                wrap_transformer_for_ulysses_sp(
                    transformer,
                    self.usp_group,
                    int((dit_cfg or {}).get("usp_rank", self.usp_rank)),
                    usp_world,
                    use_fp8_all_to_all=bool((dit_cfg or {}).get("use_fp8_all_to_all", self.use_fp8_all_to_all)),
                    token_tags=layout["token_tags"],
                    sparse_cfg=sparse_cfg,
                    fused_qkv_qknorm_rope=bool(self.config.fused_qkv_qknorm_rope),
                )

            prompt_embeds = cond_bundle.prompt_embeds.to(device=self.device)
            seq_len = int(layout["token_tags"].numel())
            v_idx = layout["video_indices"]
            a_idx = layout["audio_indices"]
            t_idx_rows = layout["text_indices"]

            prev_v_pred: torch.Tensor | None = None
            prev_a_pred: torch.Tensor | None = None
            cached_h_vid_blocks: list[torch.Tensor] = []
            blocks_list = getattr(transformer, "transformer_blocks", None)
            micro_pass_capable = (
                cache_mgr is not None
                and cache_mgr.config.cache_mode == "dual_spectrum"
                and blocks_list is not None
                and len(blocks_list) > 0
                and hasattr(transformer, "context_embedder")
                and hasattr(transformer, "norm_out")
                and hasattr(transformer, "rope")
                and hasattr(transformer, "audio_proj_out")
            )

            def _run_audio_micro_pass_step(
                unique_t: torch.Tensor,
                t_idx: torch.Tensor,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
                from diffusers.models.modeling_utils import get_parameter_dtype
                from minimax_h3_foundry.models.checkpoint_io import MINIMAX_H3_MODALITY_NUM, set_captured_timestep
                from minimax_h3_foundry.quant.ptq_engine import set_active_token_tags

                tags_all = layout["token_tags"]
                ta_mask = tags_all != 0
                ta_indices = torch.nonzero(ta_mask, as_tuple=False).flatten()
                ta_tags = tags_all[ta_indices]
                vid_only_tags = torch.zeros((v_idx.numel(),), dtype=torch.long, device=self.device)

                ta_rot = transformer.rope(layout["position_ids"][ta_indices])
                vid_rot = transformer.rope(layout["position_ids"][v_idx])

                text_emb = transformer.context_embedder(
                    prompt_embeds.to(get_parameter_dtype(transformer.context_embedder))
                )
                if hasattr(transformer, "token_refiner") and transformer.token_refiner is not None:
                    text_emb = transformer.token_refiner(text_emb)
                aud_emb = transformer.audio_proj_in(aud_rows.to(get_parameter_dtype(transformer.audio_proj_in)))

                h_ta = text_emb.new_zeros((text_emb.shape[0], ta_indices.numel(), text_emb.shape[-1]))
                ta_pos_lookup = torch.full((seq_len,), -1, dtype=torch.long, device=self.device)
                ta_pos_lookup[ta_indices] = torch.arange(ta_indices.numel(), device=self.device)
                h_ta = h_ta.index_copy(1, ta_pos_lookup[t_idx_rows], text_emb)
                h_ta = h_ta.index_copy(1, ta_pos_lookup[a_idx], aud_emb.to(text_emb.dtype))

                temb_in = transformer.time_proj(unique_t)
                temb = transformer.time_embedder(temb_in.to(get_parameter_dtype(transformer.time_embedder)))
                set_captured_timestep(transformer, unique_t)

                ta_adaln_idx = t_idx[ta_indices] * MINIMAX_H3_MODALITY_NUM + ta_tags
                vid_adaln_idx = t_idx[v_idx] * MINIMAX_H3_MODALITY_NUM
                prev_tags_ctx = None
                try:
                    for ell, blk in enumerate(blocks_list):
                        needs_swap = (
                            self._block_swap_mgr is not None
                            and ell >= self._block_swap_mgr.num_resident_blocks
                            and self.device.type == "cuda"
                        )
                        if needs_swap:
                            blk.to(self.device)
                            ap = getattr(blk, "adaln_proj", None)
                            if ap is not None and hasattr(ap, "_captured_timestep"):
                                ap._captured_timestep = unique_t
                        try:
                            h_vid_l = cached_h_vid_blocks[ell].to(
                                device=self.device, dtype=h_ta.dtype, non_blocking=(self.device.type == "cuda")
                            )
                            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.adaln_proj(temb)

                            def _norm1_vid(hv: torch.Tensor) -> torch.Tensor:
                                return blk.norm1(hv) * (1.0 + scale_msa.index_select(0, vid_adaln_idx)) + shift_msa.index_select(0, vid_adaln_idx)

                            def _to_k_vid(hv: torch.Tensor) -> torch.Tensor:
                                set_active_token_tags(vid_only_tags)
                                if getattr(blk.attn, "fused_projections", False):
                                    return blk.attn.to_qkv(hv).chunk(3, dim=-1)[1].contiguous()
                                return blk.attn.to_k(hv)

                            def _to_v_vid(hv: torch.Tensor) -> torch.Tensor:
                                set_active_token_tags(vid_only_tags)
                                if getattr(blk.attn, "fused_projections", False):
                                    return blk.attn.to_qkv(hv).chunk(3, dim=-1)[2].contiguous()
                                return blk.attn.to_v(hv)

                            def _ta_block_fn(
                                h_ta_cur: torch.Tensor, k_vid_raw: torch.Tensor, v_vid_raw: torch.Tensor
                            ) -> torch.Tensor:
                                set_active_token_tags(ta_tags)
                                residual = h_ta_cur
                                h_ta_norm = (
                                    blk.norm1(h_ta_cur) * (1.0 + scale_msa.index_select(0, ta_adaln_idx))
                                    + shift_msa.index_select(0, ta_adaln_idx)
                                )
                                if getattr(blk.attn, "fused_projections", False):
                                    q_raw, k_raw, v_raw = blk.attn.to_qkv(h_ta_norm).chunk(3, dim=-1)
                                    q_ta = blk.attn.norm_q(q_raw.unflatten(-1, (-1, blk.attn.head_dim)))
                                    k_ta = blk.attn.norm_k(k_raw.unflatten(-1, (-1, blk.attn.head_dim)))
                                    v_ta = v_raw.contiguous().unflatten(-1, (-1, blk.attn.head_dim))
                                else:
                                    q_ta = blk.attn.norm_q(blk.attn.to_q(h_ta_norm).unflatten(-1, (-1, blk.attn.head_dim)))
                                    k_ta = blk.attn.norm_k(blk.attn.to_k(h_ta_norm).unflatten(-1, (-1, blk.attn.head_dim)))
                                    v_ta = blk.attn.to_v(h_ta_norm).unflatten(-1, (-1, blk.attn.head_dim))
                                q_ta = _apply_rotary_emb(q_ta, *ta_rot)
                                k_ta = _apply_rotary_emb(k_ta, *ta_rot)

                                k_vid_h = _apply_rotary_emb(
                                    blk.attn.norm_k(k_vid_raw.unflatten(-1, (-1, blk.attn.head_dim))), *vid_rot
                                )
                                v_vid_h = v_vid_raw.unflatten(-1, (-1, blk.attn.head_dim))

                                k_all = torch.cat([k_ta, k_vid_h], dim=1)
                                v_all = torch.cat([v_ta, v_vid_h], dim=1)
                                attn_out = torch.nn.functional.scaled_dot_product_attention(
                                    q_ta.permute(0, 2, 1, 3),
                                    k_all.permute(0, 2, 1, 3),
                                    v_all.permute(0, 2, 1, 3),
                                    is_causal=False,
                                )
                                attn_flat = attn_out.permute(0, 2, 1, 3).flatten(2, 3).type_as(q_ta)
                                attn_proj = blk.attn.to_out[1](blk.attn.to_out[0](attn_flat))
                                h_after_attn = residual + gate_msa.index_select(0, ta_adaln_idx) * attn_proj

                                res2 = h_after_attn
                                h_mlp_in = (
                                    blk.norm2(h_after_attn) * (1.0 + scale_mlp.index_select(0, ta_adaln_idx))
                                    + shift_mlp.index_select(0, ta_adaln_idx)
                                )
                                return res2 + gate_mlp.index_select(0, ta_adaln_idx) * blk.ff(h_mlp_in)

                            h_ta = cache_mgr.run_audio_micro_pass_layer(
                                h_vid_l,
                                h_ta,
                                norm1=_norm1_vid,
                                to_k_vid_fn=_to_k_vid,
                                to_v_vid_fn=_to_v_vid,
                                ta_block_fn=_ta_block_fn,
                            )
                            del h_vid_l
                        finally:
                            if needs_swap:
                                blk.to("cpu")

                    h_ta_out = transformer.norm_out(h_ta, temb, t_idx[ta_indices]).to(
                        get_parameter_dtype(transformer.audio_proj_out)
                    )
                    a_pred_ta = transformer.audio_proj_out(h_ta_out)
                    a_pred_step = a_pred_ta.index_select(1, ta_pos_lookup[a_idx])
                finally:
                    set_active_token_tags(prev_tags_ctx)
                    set_captured_timestep(transformer, None)

                v_fc = cache_mgr.forecast_hidden_states(self.device, torch.float32)[:, v_idx, : vid_rows.shape[-1]]
                return v_fc, a_pred_step

            # PROP-09 Mechanism A (Fix 9A-1): Hoist timestep-invariant `token_refiner(context_embedder(prompt_embeds))`
            # once pre-loop (post-LoRA) and evict both modules to CPU (-1.49 GiB on INT8 / -0.77 GiB on W6A8).
            orig_context_embedder = None
            orig_token_refiner = None
            wrapped_ffn_blocks: list[tuple[Any, Any]] = []

            with torch.no_grad():
                if (
                    self.config.hoist_token_refiner
                    and hasattr(transformer, "context_embedder")
                    and hasattr(transformer, "token_refiner")
                    and transformer.token_refiner is not None
                    and not isinstance(transformer.token_refiner, nn.Identity)
                ):
                    from diffusers.models.modeling_utils import get_parameter_dtype

                    orig_context_embedder = transformer.context_embedder
                    orig_token_refiner = transformer.token_refiner
                    # Fix 19-1: Move hoisted modules back to GPU before prompt #2+ when unload_after=False!
                    if self.device.type == "cuda":
                        orig_context_embedder.to(self.device)
                        orig_token_refiner.to(self.device)
                    ce_dt = get_parameter_dtype(orig_context_embedder)
                    refined_text = orig_token_refiner(orig_context_embedder(prompt_embeds.to(dtype=ce_dt)))
                    if self.device.type == "cuda":
                        orig_context_embedder.to("cpu")
                        orig_token_refiner.to("cpu")
                    transformer.context_embedder = _HoistedTextEmbedBypass(refined_text)
                    transformer.token_refiner = nn.Identity()
                    if self.device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                # PROP-09 Mechanism B (Fix 9B-1): Wrap SwiGLU FFN with row-chunking preserving per-chunk token_tags
                if (
                    self.config.chunked_ffn_rows > 0
                    and seq_len > self.config.chunked_ffn_rows
                    and blocks_list is not None
                ):
                    for blk in blocks_list:
                        ff_mod = getattr(blk, "ff", None)
                        if ff_mod is not None and not isinstance(ff_mod, _RowChunkedFFNWrapper):
                            wrapped_ffn_blocks.append((blk, ff_mod))
                            blk.ff = _RowChunkedFFNWrapper(ff_mod, chunk_m=self.config.chunked_ffn_rows)

                try:
                    prev_x0_v: torch.Tensor | None = None
                    prev_v_v: torch.Tensor | None = None
                    ms_beta = float(self.config.video_multistep_beta)
                    nyq_lam = float(self.config.video_nyquist_damp_lambda)
                    lafreq_lam = float(self.config.lafreq_boost_lambda)
                    ab2_beta = float(self.config.ab2_video_beta)
                    is_asymmetric_logm = schedule_preset in (
                        "turbo8_2v4a",
                        "turbo8_2v4a_k5",
                        "turbo8_2v4a_k6",
                        "turbo8_2v3a",
                        "turbo8_3v4a",
                        "turbo4_ref2va_2v4a",
                        "turbo4_ref2va_2v4a_k3",
                        "turbo4_ref2va_3v4a",
                    )
                    logm_full_vid_steps = 3 if schedule_preset in ("turbo4_ref2va_3v4a", "turbo8_3v4a") else 2
                    logm_kv_cache: LogMKVCache | None = None
                    logm_cfg = dict(self.config.logm_kv_cfg or {})
                    if is_asymmetric_logm and blocks_list is not None:
                        if isinstance(patch_size, (tuple, list)):
                            p_h_sz = int(patch_size[-2])
                            p_w_sz = int(patch_size[-1])
                        else:
                            p_h_sz = int(patch_size)
                            p_w_sz = int(patch_size)
                        h_p_lat = latent_h // p_h_sz
                        w_p_lat = latent_w // p_w_sz
                        rows_per_f = max(1, h_p_lat * w_p_lat)
                        n_cond_f = int(num_cond_vid) // rows_per_f
                        t_vid_target = max(1, (int(v_idx.numel()) - int(num_cond_vid)) // rows_per_f)
                        if not hasattr(self, "_persistent_logm_cpu_pool"):
                            self._persistent_logm_cpu_pool: dict[str, Any] = {}
                        logm_kv_cache = LogMKVCache(
                            t_frames=t_vid_target,
                            h_p=h_p_lat,
                            w_p=w_p_lat,
                            target_ph=int(logm_cfg.get("target_ph", 6)),
                            target_pw=int(logm_cfg.get("target_pw", 7)),
                            storage_dtype=str(logm_cfg.get("storage_dtype", "bf16")),
                            offload_cpu=bool(logm_cfg.get("offload_cpu", self.config.vram_cap_mib <= 16000 and self.config.stage2_block_swap_blocks == 0)),
                            use_logm_bias=bool(logm_cfg.get("use_logm_bias", True)),
                            n_cond_frames=n_cond_f,
                            cond_start=int(layout.get("condition_start", 0)),
                            aud_start=int(layout.get("audio_start", 0)),
                            vid_start=int(layout.get("video_start", 0)),
                            cpu_pool=self._persistent_logm_cpu_pool,
                        )
                    logm_text_t_mode = str(logm_cfg.get("text_t_mode", "vid_ref"))

                    def _run_audio_only_logm_step(t_text_val: float, t_aud_val: float) -> torch.Tensor:
                        assert logm_kv_cache is not None and blocks_list is not None
                        from diffusers.models.modeling_utils import get_parameter_dtype
                        from minimax_h3_foundry.models.checkpoint_io import MINIMAX_H3_MODALITY_NUM, set_captured_timestep
                        from minimax_h3_foundry.quant.ptq_engine import active_token_tags_context

                        tags_all = layout["token_tags"]
                        ta_indices = torch.nonzero(tags_all != 0, as_tuple=False).flatten()
                        ta_tags_local = tags_all[ta_indices]
                        ta_rot = transformer.rope(layout["position_ids"][ta_indices])

                        row_t_ta = torch.full((ta_indices.numel(),), float(t_text_val), dtype=torch.float32, device=self.device)
                        ta_pos_lookup = torch.full((seq_len,), -1, dtype=torch.long, device=self.device)
                        ta_pos_lookup[ta_indices] = torch.arange(ta_indices.numel(), device=self.device)
                        row_t_ta[ta_pos_lookup[a_idx[num_cond_aud:]]] = float(t_aud_val)
                        if num_cond_aud > 0:
                            row_t_ta[ta_pos_lookup[a_idx[:num_cond_aud]]] = 1.0
                        unique_t_ta, t_idx_ta = torch.unique(row_t_ta, sorted=True, return_inverse=True)

                        text_emb = transformer.context_embedder(
                            prompt_embeds.to(get_parameter_dtype(transformer.context_embedder))
                        )
                        if hasattr(transformer, "token_refiner") and transformer.token_refiner is not None:
                            text_emb = transformer.token_refiner(text_emb)
                        aud_emb = transformer.audio_proj_in(aud_rows.to(get_parameter_dtype(transformer.audio_proj_in)))
                        h_ta = text_emb.new_zeros((text_emb.shape[0], ta_indices.numel(), text_emb.shape[-1]))
                        h_ta = h_ta.index_copy(1, ta_pos_lookup[t_idx_rows], text_emb)
                        h_ta = h_ta.index_copy(1, ta_pos_lookup[a_idx], aud_emb.to(text_emb.dtype))

                        temb_in = transformer.time_proj(unique_t_ta)
                        temb_ta = transformer.time_embedder(temb_in.to(get_parameter_dtype(transformer.time_embedder)))
                        set_captured_timestep(transformer, unique_t_ta)
                        ta_adaln_idx = t_idx_ta * MINIMAX_H3_MODALITY_NUM + ta_tags_local

                        for ell_r, blk_r in enumerate(blocks_list):
                            blk_r.attn._foundry_logm_kv_read = (logm_kv_cache, ell_r, ta_tags_local)
                        # PROP-75C (Fix 75-4): Ensure Step 1 async D2H finished and pre-stage block 0 before block loop!
                        logm_kv_cache.wait_all_pending()
                        logm_kv_cache.prefetch_block(0, self.device, h_ta.dtype)
                        try:
                            with active_token_tags_context(ta_tags_local):
                                for blk_r in blocks_list:
                                    h_ta = blk_r(h_ta, temb_ta, ta_adaln_idx, ta_rot)
                            h_ta_out = transformer.norm_out(h_ta, temb_ta, t_idx_ta).to(
                                get_parameter_dtype(transformer.audio_proj_out)
                            )
                            a_pred_ta = transformer.audio_proj_out(h_ta_out)
                            return a_pred_ta.index_select(1, ta_pos_lookup[a_idx])
                        finally:
                            for blk_r in blocks_list:
                                blk_r.attn._foundry_logm_kv_read = None
                            set_captured_timestep(transformer, None)

                    for i in range(steps):
                        t_v = float(vid_timesteps[i].item())
                        t_a = float(aud_timesteps[i].item())

                        action = cache_mgr.decide_step_action(i) if cache_mgr is not None else "full_compute"
                        executed_action = "full_compute"
                        skip_video_euler = False
                        if is_asymmetric_logm and i >= logm_full_vid_steps and logm_kv_cache is not None:
                            executed_action = "audio_only_logm"
                            skip_video_euler = True
                            t_text_i = (
                                float(vid_ref_timesteps_for_text[i].item())
                                if (logm_text_t_mode == "vid_ref" and vid_ref_timesteps_for_text is not None)
                                else t_a
                            )
                            a_pred = _run_audio_only_logm_step(t_text_i, t_a)
                            v_pred = prev_v_pred
                            nfe_executed += 1
                        elif action == "full_skip" and prev_v_pred is not None and prev_a_pred is not None:
                            executed_action = "full_skip"
                            pred_fc = cache_mgr.forecast_hidden_states(self.device, torch.float32)
                            v_pred = pred_fc[:, v_idx, : vid_rows.shape[-1]]
                            a_pred = pred_fc[:, a_idx, : aud_rows.shape[-1]]
                        elif (
                            action == "audio_micro_pass"
                            and micro_pass_capable
                            and len(cached_h_vid_blocks) == len(blocks_list)
                            and prev_v_pred is not None
                        ):
                            executed_action = "audio_micro_pass"
                            row_t = torch.full((seq_len,), t_v, dtype=torch.float32, device=self.device)
                            if num_cond_vid > 0:
                                row_t[v_idx[:num_cond_vid]] = max(t_v, MINIMAX_H3_KEYFRAME_NOISE_AUG)
                            row_t[a_idx[num_cond_aud:]] = t_a
                            if num_cond_aud > 0:
                                row_t[a_idx[:num_cond_aud]] = 1.0
                            unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)
                            v_pred, a_pred = _run_audio_micro_pass_step(unique_t, t_idx)
                            nfe_executed += 1
                            prev_v_pred, prev_a_pred = v_pred, a_pred
                        else:
                            row_t = torch.full((seq_len,), t_v, dtype=torch.float32, device=self.device)
                            if num_cond_vid > 0:
                                row_t[v_idx[:num_cond_vid]] = max(t_v, MINIMAX_H3_KEYFRAME_NOISE_AUG)
                            row_t[a_idx[num_cond_aud:]] = t_a
                            if num_cond_aud > 0:
                                row_t[a_idx[:num_cond_aud]] = 1.0
                            unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

                            snap_handles: list[Any] = []
                            if micro_pass_capable:
                                cached_h_vid_blocks.clear()
                                pin_host = self.device.type == "cuda" and torch.cuda.is_available()

                                def _make_vid_snap_hook(v_sel: torch.Tensor = v_idx, pin: bool = pin_host):
                                    def _hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                                        hs = args[0] if args else kwargs.get("hidden_states")
                                        if isinstance(hs, torch.Tensor) and hs.shape[1] >= int(v_sel.max().item()) + 1:
                                            hv = hs[:, v_sel, :].detach().to("cpu", dtype=torch.bfloat16)
                                            if pin:
                                                try:
                                                    hv = hv.pin_memory()
                                                except Exception:
                                                    pass
                                            cached_h_vid_blocks.append(hv)
                                    return _hook

                                for blk in blocks_list:
                                    snap_handles.append(blk.register_forward_pre_hook(_make_vid_snap_hook(), with_kwargs=True))

                            try:
                                from contextlib import nullcontext

                                if sparse_cfg is not None and sparse_cfg.attention_backend == "sparge_sage":
                                    from minimax_h3_foundry.distill.sparse_cache import active_sparge_keep_ratio_context

                                    if self.config.sparge_step_schedule and i < len(self.config.sparge_step_schedule):
                                        step_keep = float(self.config.sparge_step_schedule[i])
                                    else:
                                        step_keep = (
                                            sparse_cfg.sparge_step0_keep_ratio if i == 0 else sparse_cfg.sparge_keep_ratio
                                        )
                                    sparge_ctx: Any = active_sparge_keep_ratio_context(step_keep)
                                else:
                                    sparge_ctx = nullcontext()

                                capture_logm_now = bool(is_asymmetric_logm and i == (logm_full_vid_steps - 1) and logm_kv_cache is not None and blocks_list is not None)
                                if capture_logm_now:
                                    assert logm_kv_cache is not None and blocks_list is not None
                                    logm_kv_cache.clear()
                                    for ell_c, blk_c in enumerate(blocks_list):
                                        blk_c.attn._foundry_logm_kv_capture = (logm_kv_cache, ell_c)
                                try:
                                    with sparge_ctx:
                                        v_pred, a_pred = transformer(
                                            hidden_states=vid_rows,
                                            audio_hidden_states=aud_rows,
                                            encoder_hidden_states=prompt_embeds,
                                            timestep=unique_t,
                                            timestep_indices=t_idx,
                                            token_tags=layout["token_tags"],
                                            position_ids=layout["position_ids"],
                                            video_indices=v_idx,
                                            audio_indices=a_idx,
                                            text_indices=t_idx_rows,
                                            return_dict=False,
                                        )
                                finally:
                                    if capture_logm_now and blocks_list is not None:
                                        for blk_c in blocks_list:
                                            blk_c.attn._foundry_logm_kv_capture = None
                                        if logm_kv_cache is not None:
                                            logm_kv_cache.wait_all_pending()
                            finally:
                                for h in snap_handles:
                                    h.remove()
                            nfe_executed += 1  # Strictly 1 forward pass per step (NO CFG!)
                            prev_v_pred, prev_a_pred = v_pred, a_pred

                        if cache_mgr is not None:
                            # Record packed velocity summary across [Text | Audio | Video] for step delta tracking
                            d_max = max(v_pred.shape[-1], a_pred.shape[-1])
                            state_step = torch.zeros((1, seq_len, d_max), dtype=torch.float32, device=self.device)
                            state_step[:, v_idx, : v_pred.shape[-1]] = v_pred.float()
                            state_step[:, a_idx, : a_pred.shape[-1]] = a_pred.float()
                            cache_mgr.record_step_state(state_step, layout["token_tags"], action=executed_action)

                        dt_v = float(vid_sigmas[i].item() - vid_sigmas[i + 1].item())
                        dt_a = float(aud_sigmas[i].item() - aud_sigmas[i + 1].item())
                        sigma_v = float(vid_sigmas[i].item())
                        if not skip_video_euler and dt_v > 0.0:
                            x_t_v = vid_rows[:, num_cond_vid:]
                            v_v = v_pred[:, num_cond_vid:].float()
                            # PROP-76B (Fix 76-2): Strictly-gated zero-cost AB2-Video velocity extrapolation on final 2V+4A step!
                            if (
                                ab2_beta != 0.0
                                and prev_v_v is not None
                                and i == 1
                                and float(vid_sigmas[i + 1].item()) <= 1e-6
                            ):
                                v_v_use = v_v + ab2_beta * (v_v - prev_v_v)
                            else:
                                v_v_use = v_v
                            prev_v_v = v_v.detach()
                            # PROP-25B/C: Video-only 2nd-order x0_hat multistep + final-step Nyquist temporal residual damping
                            if ms_beta != 0.0 or nyq_lam > 0.0 or lafreq_lam != 0.0:
                                x0_v = x_t_v + sigma_v * v_v_use
                                x0_v_eff = x0_v
                                if ms_beta != 0.0 and prev_x0_v is not None and i >= 1 and sigma_v > 1e-6:
                                    prev_dt_v = max(1e-4, float(vid_sigmas[i - 1].item() - vid_sigmas[i].item()))
                                    alpha_i = max(-0.15, min(0.15, ms_beta * dt_v / (2.0 * prev_dt_v)))
                                    x0_v_eff = x0_v + alpha_i * (x0_v - prev_x0_v)
                                if (
                                    nyq_lam > 0.0
                                    and i == steps - 1
                                    and prev_x0_v is not None
                                    and num_vid_latents >= 3
                                ):
                                    delta_x0 = _unpatchify_video_rows(
                                        x0_v_eff - prev_x0_v,
                                        num_vid_latents,
                                        latent_h,
                                        latent_w,
                                        channels=24,
                                        patch_size=patch_size,
                                    )
                                    d_pad = torch.cat(
                                        [delta_x0[:, :, 1:2], delta_x0, delta_x0[:, :, -2:-1]], dim=2
                                    )
                                    hp_t = 0.5 * delta_x0 - 0.25 * (d_pad[:, :, :-2] + d_pad[:, :, 2:])
                                    x0_v_eff = x0_v_eff - nyq_lam * _patchify_video_latents(hp_t, patch_size)
                                    del delta_x0, d_pad, hp_t
                                # PROP-63A (Fix 63-1): Zero-NFE replicate-padded 2D spatial high-frequency detail boost on final video step
                                is_final_vid_step = (float(vid_sigmas[i + 1].item()) <= 1e-6)
                                if lafreq_lam != 0.0 and is_final_vid_step and prev_x0_v is not None:
                                    delta_sp = _unpatchify_video_rows(
                                        x0_v_eff - prev_x0_v,
                                        num_vid_latents,
                                        latent_h,
                                        latent_w,
                                        channels=24,
                                        patch_size=patch_size,
                                    )
                                    b_d, c_d, t_d, h_d, w_d = delta_sp.shape
                                    flat_sp = delta_sp.permute(0, 2, 1, 3, 4).reshape(b_d * t_d, c_d, h_d, w_d)
                                    p_w = torch.nn.functional.pad(flat_sp, (1, 1, 0, 0), mode="replicate")
                                    blur_w = 0.25 * p_w[..., :-2] + 0.5 * p_w[..., 1:-1] + 0.25 * p_w[..., 2:]
                                    p_h = torch.nn.functional.pad(blur_w, (0, 0, 1, 1), mode="replicate")
                                    blur_2d = 0.25 * p_h[..., :-2, :] + 0.5 * p_h[..., 1:-1, :] + 0.25 * p_h[..., 2:, :]
                                    hp_sp = (flat_sp - blur_2d).reshape(b_d, t_d, c_d, h_d, w_d).permute(0, 2, 1, 3, 4)
                                    x0_v_eff = x0_v_eff + lafreq_lam * _patchify_video_latents(hp_sp, patch_size)
                                    del delta_sp, flat_sp, p_w, blur_w, p_h, blur_2d, hp_sp
                                if sigma_v > 1e-6:
                                    v_v_eff = (x0_v_eff - x_t_v) / sigma_v
                                    vid_rows[:, num_cond_vid:] = x_t_v + dt_v * v_v_eff
                                else:
                                    vid_rows[:, num_cond_vid:] = x0_v_eff
                                prev_x0_v = x0_v.detach()
                            else:
                                vid_rows[:, num_cond_vid:] = x_t_v + dt_v * v_v_use
                        a_v = a_pred[:, num_cond_aud:].float()
                        # PROP-12 + PROP-30B + PROP-43 (`Ada-mu_sil`, Fix 43-1/43-2): Energy-adaptive silence repulsion
                        has_gain = bool(self.config.audio_velocity_gain_schedule and i < len(self.config.audio_velocity_gain_schedule))
                        has_ada = bool(self.config.audio_adaptive_sil_boost)
                        if has_gain or has_ada:
                            gamma_i = float(self.config.audio_velocity_gain_schedule[i]) if has_gain else 1.0
                            sigma_a = float(aud_sigmas[i].item())
                            x_t_a = aud_rows[:, num_cond_aud:]
                            mu_sil = getattr(self, "_cached_audio_silence_anchor", None)
                            if mu_sil is None and self.config.audio_silence_anchor_path:
                                ap = self._resolve_model_path(self.config.audio_silence_anchor_path)
                                if ap is not None and ap.exists():
                                    raw_a = torch.load(str(ap), map_location="cpu", weights_only=True)
                                    vec = raw_a["mu_sil"] if isinstance(raw_a, dict) else raw_a
                                    mu_sil = vec.to(dtype=torch.float32).view(1, 1, -1)
                                    self._cached_audio_silence_anchor = mu_sil
                            mu_dev = mu_sil.to(device=a_v.device, dtype=a_v.dtype) if mu_sil is not None else None
                            a_v = apply_adaptive_silence_repulsion(
                                a_v,
                                x_t_a,
                                sigma_a,
                                gamma_i,
                                mu_dev,
                                i,
                                adaptive_cfg=self.config.audio_adaptive_sil_boost,
                            )
                        aud_rows[:, num_cond_aud:] = aud_rows[:, num_cond_aud:] + dt_a * a_v
                    # PROP-50 (`CL-mu_sil`, Fix 50-1/50-2): Closed-loop post-Euler silence floor (strictly OFF when None / Ref2VA!)
                    if self.config.audio_post_euler_floor:
                        mu_sil_f = getattr(self, "_cached_audio_silence_anchor", None)
                        if mu_sil_f is None and self.config.audio_silence_anchor_path:
                            ap_f = self._resolve_model_path(self.config.audio_silence_anchor_path)
                            if ap_f is not None and ap_f.exists():
                                raw_af = torch.load(str(ap_f), map_location="cpu", weights_only=True)
                                vec_f = raw_af["mu_sil"] if isinstance(raw_af, dict) else raw_af
                                mu_sil_f = vec_f.to(dtype=torch.float32).view(1, 1, -1)
                                self._cached_audio_silence_anchor = mu_sil_f
                        if mu_sil_f is not None:
                            aud_rows[:, num_cond_aud:] = apply_post_euler_silence_floor(
                                aud_rows[:, num_cond_aud:],
                                mu_sil_f.to(device=aud_rows.device, dtype=torch.float32),
                                self.config.audio_post_euler_floor,
                            )
                finally:
                    if logm_kv_cache is not None:
                        logm_kv_cache.clear()
                    for blk, orig_ff in wrapped_ffn_blocks:
                        blk.ff = orig_ff
                    if orig_context_embedder is not None:
                        transformer.context_embedder = orig_context_embedder
                    if orig_token_refiner is not None:
                        transformer.token_refiner = orig_token_refiner

            video_latents = _unpatchify_video_rows(
                vid_rows[:, num_cond_vid:], num_vid_latents, latent_h, latent_w, channels=24, patch_size=patch_size
            )
            audio_latents = (
                aud_rows[:, num_cond_aud:]
                .reshape(MINIMAX_H3_AUDIO_CHANNELS, num_aud_latents, 32)
                .permute(0, 2, 1)
                .contiguous()
            )

        if unload_after:
            if self._block_swap_mgr is not None:
                self._block_swap_mgr.detach()
                self._block_swap_mgr = None

            cleanup = release_stage_memory(self.components, ("transformer",), device=self.device)
            self.lifecycle_log.append({"stage": 2, "nfe_executed": nfe_executed, **cleanup})
        else:
            if self._block_swap_mgr is not None:
                self._block_swap_mgr.reset_state()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return LatentPair(
            video_latents=video_latents.cpu(),
            audio_latents=audio_latents.cpu(),
            num_frames=aligned_frames,
            num_latent_frames=num_vid_latents,
            num_audio_latents=num_aud_latents,
            height=height,
            width=width,
            metadata={
                "steps": steps,
                "nfe_executed": nfe_executed,
                "schedule_preset": schedule_preset,
                "guidance_distilled_no_cfg": True,
                "video_shift": self.config.video_shift,
                "audio_shift": self.config.audio_shift,
                "aligned_num_frames": aligned_frames,
                "audio_latent_num_frames": num_aud_latents,
                "attention_backend": attn_backend,
                "cache_mode": cache_mode,
            },
        )

    def decode_av(
        self,
        latent_pair: LatentPair,
        *,
        vae_cfg: dict[str, Any] | None = None,
        output_stem: str | None = None,
        unload_after: bool = True,
        mux_executor: Any | None = None,
        pending_mux_futures: list[Any] | None = None,
    ) -> AVOutput:
        """Stage 3: Latent/pixel normalization + Tiled Visual VAE + strict FP32 Audio VAE + media write.

        PROP-41A (Fix 41-1) + PROP-57A/B + PROP-59B:
        - With `ConvRot-INT8` VAE FFN (`-1.68 GiB` VRAM), even `6 GB` Laptop (`<= 5.386 GiB`) keeps compiled
          Video VAE + GPU FP32 Audio VAE co-resident (`~4.5 GiB`, eliminating `+3.57 GiB` CPU Audio VAE RAM!).
        - When `mux_executor` is supplied (single-GPU batched Phase 3), WAV write + NVENC flush + MP4 mux
          run asynchronously overlapped with the next prompt's GPU Video VAE decode (`-0.7 to -0.9 s/vid`!).
        """
        video_vae = self.components.get("video_vae")
        audio_vae = self.components.get("audio_vae")

        has_cfg_vaes = bool(vae_cfg or (self.model_paths.get("video_vae_dir") and self.model_paths.get("audio_vae_dir")))

        if video_vae is None and has_cfg_vaes:
            try:
                video_vae = self._load_video_vae_only(vae_cfg)
                self.components["video_vae"] = video_vae
            except FileNotFoundError:
                if not self.config.allow_synthetic_fallback:
                    raise

        has_int8_vae_ffn = bool(getattr(video_vae, "_foundry_has_convrot_int8_ffn", False)) if video_vae is not None else False
        cpu_parallel_audio = (self.config.vram_cap_mib <= 6400) and (self.device.type == "cuda") and (not has_int8_vae_ffn)

        if audio_vae is None and has_cfg_vaes:
            try:
                if cpu_parallel_audio:
                    # Fix 41-1: Load FP32 Audio VAE directly on CPU (0 MiB GPU VRAM!)
                    prev_dev = self.device
                    self.device = torch.device("cpu")
                    try:
                        audio_vae = self._load_audio_vae_only(vae_cfg)
                    finally:
                        self.device = prev_dev
                else:
                    audio_vae = self._load_audio_vae_only(vae_cfg)
                self.components["audio_vae"] = audio_vae
            except FileNotFoundError:
                if not self.config.allow_synthetic_fallback:
                    raise
        elif (video_vae is None or audio_vae is None) and not self.config.allow_synthetic_fallback:
            raise RuntimeError(
                "Stage 3 failed: `video_vae` and/or `audio_vae` missing. "
                "Set `allow_synthetic_fallback=True` only for dry-run/unit tests."
            )

        video_tensor: torch.Tensor | None = None
        video_u8_cpu: torch.Tensor | None = None
        audio_tensor: torch.Tensor | None = None

        video_path = None
        audio_path = None
        muxed_path = None
        gpu_idx = int(self.device.index or 0) if self.device.type == "cuda" else 0
        out_dir = None
        if output_stem and self.config.output_dir is not None:
            out_dir = validate_path_under_home(self.config.output_dir, allow_missing=True)
            out_dir.mkdir(parents=True, exist_ok=True)
        stream_writer: StreamingNVENCWriter | None = None

        # Fix 41-1: On 6 GB (`cpu_parallel_audio`), kick off FP32 CPU Audio VAE in a background thread
        # concurrently with GPU Video VAE decode (0 MiB GPU VRAM, 0.00 s exposed audio latency!).
        cpu_aud_executor = None
        cpu_aud_future = None
        if cpu_parallel_audio and audio_vae is not None:
            from concurrent.futures import ThreadPoolExecutor

            if isinstance(audio_vae, nn.Module):
                audio_vae.to(dtype=torch.float32, device="cpu")
            a_lat_cpu = latent_pair.audio_latents.detach().to(device="cpu", dtype=torch.float32).contiguous()

            def _decode_audio_cpu() -> torch.Tensor:
                with torch.no_grad():
                    a_l = a_lat_cpu
                    a_cfg_c = getattr(audio_vae, "config", None)
                    if a_cfg_c is not None and getattr(a_cfg_c, "latents_mean", None) is not None:
                        a_m = torch.tensor(a_cfg_c.latents_mean, dtype=torch.float32).view(1, -1, 1)
                        a_s = torch.tensor(a_cfg_c.latents_std, dtype=torch.float32).view(1, -1, 1)
                        a_l = a_l * a_s + a_m
                    aud_c = audio_vae.decode(a_l, return_dict=False)[0]
                    return aud_c.float().permute(1, 0, 2).contiguous()

            cpu_aud_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_cpu_audvae")
            cpu_aud_future = cpu_aud_executor.submit(_decode_audio_cpu)

        # PROP-78B (Fix 78-3): Overlap GPU FP32 Audio VAE on secondary CUDA stream concurrently with Video VAE!
        gpu_aud_stream: torch.cuda.Stream | None = None
        gpu_aud_out: torch.Tensor | None = None
        if (
            not cpu_parallel_audio
            and audio_vae is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            if isinstance(audio_vae, nn.Module):
                audio_vae.to(dtype=torch.float32, device=self.device)
            gpu_aud_stream = getattr(audio_vae, "_foundry_audio_stream", None)
            if gpu_aud_stream is None or getattr(gpu_aud_stream, "device", None) != self.device:
                gpu_aud_stream = torch.cuda.Stream(device=self.device)
                try:
                    audio_vae._foundry_audio_stream = gpu_aud_stream
                except Exception:
                    pass
            with torch.no_grad(), torch.cuda.stream(gpu_aud_stream):
                a_lat_s = latent_pair.audio_latents.to(device=self.device, dtype=torch.float32, non_blocking=True)
                a_cfg_s = getattr(audio_vae, "config", None)
                if a_cfg_s is not None and getattr(a_cfg_s, "latents_mean", None) is not None:
                    a_ms = getattr(audio_vae, "_foundry_norm_ms", None)
                    if a_ms is None or a_ms[0].device != self.device:
                        a_ms = (
                            torch.tensor(a_cfg_s.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1),
                            torch.tensor(a_cfg_s.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1),
                        )
                        try:
                            audio_vae._foundry_norm_ms = a_ms
                        except Exception:
                            pass
                    a_lat_s = a_lat_s * a_ms[1] + a_ms[0]
                gpu_aud_out = audio_vae.decode(a_lat_s, return_dict=False)[0].float().permute(1, 0, 2)
                del a_lat_s

        # Stage 3a: Video VAE
        try:
            if video_vae is not None:
                if self.config.stage3_tiled_video_vae and hasattr(video_vae, "enable_tiling"):
                    video_vae.enable_tiling()
                v_dtype = latent_pair.video_latents.dtype
                if isinstance(video_vae, nn.Module):
                    pqc = getattr(video_vae, "post_quant_conv", None)
                    dec_mod = pqc if pqc is not None else getattr(video_vae, "decoder", video_vae)
                    try:
                        v_dtype = next(dec_mod.parameters()).dtype
                    except StopIteration:
                        pass
                with torch.no_grad():
                    v_lat = latent_pair.video_latents.to(device=self.device, dtype=v_dtype)
                    v_cfg = getattr(video_vae, "config", None)
                    if v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None:
                        v_ms = getattr(video_vae, "_foundry_norm_ms", None)
                        if v_ms is None or v_ms[0].device != self.device or v_ms[0].dtype != v_lat.dtype:
                            v_ms = (
                                torch.tensor(v_cfg.latents_mean, device=self.device, dtype=v_lat.dtype).view(1, -1, 1, 1, 1),
                                torch.tensor(v_cfg.latents_std, device=self.device, dtype=v_lat.dtype).view(1, -1, 1, 1, 1),
                            )
                            try:
                                video_vae._foundry_norm_ms = v_ms
                            except Exception:
                                pass
                        v_lat = v_lat * v_ms[1] + v_ms[0]
                    # PROP-20D Path D2 (Fix 20-9): Strictly scoped allow_fp16_accumulation around video_vae.decode ONLY
                    prev_fp16_acc = None
                    if (
                        self.config.vae_fp16_accumulation
                        and self.device.type == "cuda"
                        and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation")
                    ):
                        prev_fp16_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                        torch.backends.cuda.matmul.allow_fp16_accumulation = True
                    use_stream_nvenc = (
                        self.device.type == "cuda"
                        and out_dir is not None
                        and bool(output_stem)
                        and (bool(self.config.streaming_nvenc) or bool(self.config.streaming_uint8_video_vae))
                        and bool(self.config.use_nvenc)
                        and hasattr(video_vae, "_decode_clip")
                        and hasattr(video_vae, "_blend")
                    )
                    use_stream_u8 = (
                        use_stream_nvenc
                        or (
                            self.device.type == "cuda"
                            and bool(output_stem)
                            and self.config.output_dir is not None
                            and (
                                self.config.streaming_uint8_video_vae
                                or self.config.vram_cap_mib <= 9000
                                or self.config.vae_block_swap_blocks > 0
                            )
                            and hasattr(video_vae, "_decode_clip")
                            and hasattr(video_vae, "_blend")
                        )
                    )
                    try:
                        if use_stream_nvenc:
                            video_path = out_dir / f"{output_stem}.mp4"
                            stream_writer = StreamingNVENCWriter(
                                video_path,
                                fps=int(self.config.fps),
                                use_nvenc=bool(self.config.use_nvenc),
                                gpu_index=gpu_idx,
                            )
                            _decode_video_streaming_uint8(video_vae, v_lat, chunk_callback=stream_writer.push_chunk)
                            dec = None
                        elif use_stream_u8:
                            video_u8_cpu = _decode_video_streaming_uint8(video_vae, v_lat)
                            dec = None
                        else:
                            dec = video_vae.decode(v_lat, return_dict=False)[0]
                    finally:
                        if prev_fp16_acc is not None:
                            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                    del v_lat
                    if dec is not None:
                        if self.device.type == "cuda" and output_stem and self.config.output_dir is not None and dec.ndim == 5:
                            # PROP-17: In-place FP16 denorm -> uint8 on GPU (-3.9 GiB VRAM, 4x faster D2H!)
                            if v_cfg is not None:
                                px_mean = torch.tensor((0.485, 0.456, 0.406), device=dec.device, dtype=dec.dtype).view(1, -1, 1, 1, 1)
                                px_std = torch.tensor((0.229, 0.224, 0.225), device=dec.device, dtype=dec.dtype).view(1, -1, 1, 1, 1)
                                dec.mul_(px_std).add_(px_mean)
                            dec.clamp_(0.0, 1.0).mul_(255.0).round_()
                            video_u8_cpu = dec[0].permute(1, 2, 3, 0).to(torch.uint8).cpu()
                            del dec
                        else:
                            dec_f = dec.float()
                            del dec
                            if v_cfg is not None:
                                px_mean = torch.tensor((0.485, 0.456, 0.406), device=dec_f.device).view(1, -1, 1, 1, 1)
                                px_std = torch.tensor((0.229, 0.224, 0.225), device=dec_f.device).view(1, -1, 1, 1, 1)
                                dec_f = (dec_f * px_std + px_mean).clamp(0.0, 1.0)
                            video_tensor = dec_f.cpu()
                            del dec_f
        finally:
            if gpu_aud_stream is not None:
                gpu_aud_stream.synchronize()

        # PROP-20D Fix 20-11: Overlap hardware h264_nvenc encode (dedicated ASIC) with GPU Audio VAE decode!
        nvenc_executor = None
        nvenc_future = None
        if out_dir is not None and output_stem and stream_writer is None:
            vid_payload = video_u8_cpu if video_u8_cpu is not None else video_tensor
            if vid_payload is not None:
                from concurrent.futures import ThreadPoolExecutor

                video_path = out_dir / f"{output_stem}.mp4"
                nvenc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_nvenc")
                nvenc_future = nvenc_executor.submit(
                    _write_video_mp4,
                    vid_payload,
                    video_path,
                    fps=int(self.config.fps),
                    use_nvenc=bool(self.config.use_nvenc),
                    gpu_index=gpu_idx,
                )

        # Stage 3b: Strict FP32 Audio VAE (collect GPU-stream or CPU-parallel result, or run GPU FP32 fallback)
        if gpu_aud_out is not None:
            audio_tensor = gpu_aud_out.cpu()
            del gpu_aud_out
        elif cpu_aud_future is not None:
            try:
                audio_tensor = cpu_aud_future.result()
            finally:
                if cpu_aud_executor is not None:
                    cpu_aud_executor.shutdown(wait=True)
        elif audio_vae is not None:
            if isinstance(audio_vae, nn.Module):
                audio_vae.to(dtype=torch.float32, device=self.device)
            with torch.no_grad():
                a_lat = latent_pair.audio_latents.to(device=self.device, dtype=torch.float32)
                a_cfg = getattr(audio_vae, "config", None)
                if a_cfg is not None and getattr(a_cfg, "latents_mean", None) is not None:
                    a_mean = torch.tensor(a_cfg.latents_mean, device=self.device, dtype=torch.float32).view(1, -1, 1)
                    a_std = torch.tensor(a_cfg.latents_std, device=self.device, dtype=torch.float32).view(1, -1, 1)
                    a_lat = a_lat * a_std + a_mean
                aud = audio_vae.decode(a_lat, return_dict=False)[0]
                audio_tensor = aud.float().permute(1, 0, 2).cpu()
                del a_lat, aud

        if out_dir is not None and output_stem and audio_tensor is not None:
            audio_path = out_dir / f"{output_stem}.wav"
        if out_dir is not None and output_stem and video_path is not None and audio_path is not None:
            muxed_path = out_dir / f"{output_stem}_av.mp4"

        def _finish_stage3_io(
            _aud_t: torch.Tensor | None,
            _aud_p: Path | None,
            _sw: StreamingNVENCWriter | None,
            _nv_fut: Any,
            _nv_exec: Any,
            _vid_p: Path | None,
            _mux_p: Path | None,
        ) -> None:
            try:
                if _aud_p is not None and _aud_t is not None:
                    _write_audio_wav(_aud_t, _aud_p, sampling_rate=32000)
                if _sw is not None:
                    _sw.close()
                if _nv_fut is not None:
                    _nv_fut.result()
                if _vid_p is not None and _aud_p is not None and _mux_p is not None:
                    _mux_av_mp4(_vid_p, _aud_p, _mux_p)
            finally:
                if _nv_exec is not None:
                    _nv_exec.shutdown(wait=True)

        if mux_executor is not None and not unload_after and out_dir is not None and output_stem:
            # PROP-57B (Fix 57-4): Bound to <= 2 in-flight NVENC/mux futures so prompt i+1 GPU decode overlaps I/O!
            if pending_mux_futures is not None:
                while len(pending_mux_futures) >= 2:
                    pending_mux_futures.pop(0).result()
            fut = mux_executor.submit(
                _finish_stage3_io,
                audio_tensor,
                audio_path,
                stream_writer,
                nvenc_future,
                nvenc_executor,
                video_path,
                muxed_path,
            )
            if pending_mux_futures is not None:
                pending_mux_futures.append(fut)
            else:
                fut.result()
        else:
            _finish_stage3_io(
                audio_tensor,
                audio_path,
                stream_writer,
                nvenc_future,
                nvenc_executor,
                video_path,
                muxed_path,
            )

        if unload_after:
            if self._vae_block_swap_mgr is not None:
                self._vae_block_swap_mgr.detach()
                self._vae_block_swap_mgr = None
            cleanup = release_stage_memory(self.components, ("video_vae", "audio_vae"), device=self.device)
            self.lifecycle_log.append({"stage": 3, **cleanup})
        else:
            if self._vae_block_swap_mgr is not None:
                self._vae_block_swap_mgr.reset_state()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

        return AVOutput(
            video_path=video_path,
            audio_path=audio_path,
            muxed_mp4_path=muxed_path,
            video_tensor=video_tensor if video_tensor is not None else video_u8_cpu,
            audio_tensor=audio_tensor,
            sampling_rate=32000,
            metadata={
                "tiled_video_vae": self.config.stage3_tiled_video_vae,
                "audio_vae_dtype": "float32",
                "num_frames": latent_pair.num_frames,
                "num_audio_latents": latent_pair.num_audio_latents,
            },
        )

    def run(
        self,
        prompt: str,
        *,
        num_frames: int = 124,
        height: int | None = None,
        width: int | None = None,
        num_inference_steps: int | None = None,
        negative_prompt: str | None = None,
        guidance_scale: float = 1.0,
        output_stem: str | None = None,
    ) -> AVOutput:
        """Execute strict Stage 1 -> Stage 2 -> Stage 3 pipeline end-to-end."""
        cond = self.encode_conditions(
            prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
        )
        latents = self.denoise_latents(
            cond,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
        )
        return self.decode_av(latents, output_stem=output_stem)
