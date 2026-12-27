"""Multi-GPU deployment runner for 5x RTX 4090:
1. Heterogeneous 1+4 PP4 (`pipeline_4gpu`: GPU 0 Enc/Dual-VAE + GPU 1..4 12+13+13+12 blocks,
   zero-swap BF16 Teacher with up to 4 pipelined prompts in flight)
2. Heterogeneous 1+4 Ulysses SP (`ulysses_sequence_parallel`: GPU 0 Enc/VAE + GPU 1..4 FP8 All-to-All)
3. Dynamic 1+2 intra-PIX fallback (`1plus2_pix` / `1plus2_pp2`) when 2 GPUs are occupied
4. Elastic 5-GPU batch-parallel worker pool via GPUPool
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import multiprocessing as mp
import resource
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from minimax_h3_foundry.deploy.single_gpu_runner import (
    DeployProfileConfig,
    SingleGPURunner,
)
from minimax_h3_foundry.quant.ptq_engine import active_token_tags_context
from minimax_h3_foundry.models.lifecycle_pipeline import (
    ConditioningBundle,
    LatentPair,
    LifecycleConfig,
    LifecyclePipeline,
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_TAG,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    _mux_av_mp4,
    _write_audio_wav,
    _write_video_mp4,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence_layout,
    compute_shifted_sigmas,
    release_stage_memory,
    resolve_canvas_size,
    video_latent_num_frames,
)
from minimax_h3_foundry.utils.env_guard import DEFAULT_PROJECT_ROOT, enforce_home_env, validate_path_under_home
from minimax_h3_foundry.utils.gpu_pool import ContentionError, GPUPool, GPUStatus
from minimax_h3_foundry.utils.telemetry import TelemetryTracker, check_stage_released

try:
    import torch
    import torch.distributed as dist
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


MINIMAX_H3_NUM_HEADS = 56
MINIMAX_H3_HEAD_DIM = 128
MINIMAX_H3_NUM_LAYERS = 50


def compute_pp4_block_splits(num_layers: int = MINIMAX_H3_NUM_LAYERS, world_size: int = 4) -> list[tuple[int, int]]:
    """Partition `num_layers` into balanced contiguous `[start, end)` stage slices.

    For canonical `num_layers=50, world_size=4`, yields `[(0, 12), (12, 25), (25, 38), (38, 50)]`
    (`12+13+13+12`), placing slightly lighter block counts on stage 0 (which also holds stem/refiner)
    and stage 3 (which also holds norm_out/heads).
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if num_layers < world_size:
        raise ValueError(f"num_layers={num_layers} < world_size={world_size}")
    if num_layers == 50 and world_size == 4:
        return [(0, 12), (12, 25), (25, 38), (38, 50)]

    base = num_layers // world_size
    rem = num_layers % world_size
    counts = [base] * world_size
    # Assign remainder blocks to interior stages first (leaving endpoints slightly lighter)
    interior = list(range(1, world_size - 1)) + [0, world_size - 1]
    for i in range(rem):
        counts[interior[i % len(interior)]] += 1

    splits: list[tuple[int, int]] = []
    cur = 0
    for c in counts:
        splits.append((cur, cur + c))
        cur += c
    return splits


def propagate_adaln_timestep(
    blocks: Sequence[Any],
    timestep: Any,
    norm_out: Any = None,
) -> None:
    """Explicitly propagate 1D `timestep` into Comfy-Org `AdalnTableModulation` & `norm_out` for PP4 stages.

    In PP4, intermediate GPU workers invoke `blocks[start:end]` directly without running
    `MiniMaxH3Transformer3DModel.forward()`, so the top-level `forward_pre_hook` does not fire.
    This helper guarantees `ap._captured_timestep` and `norm_out._captured_timestep` stay valid.
    """
    if torch is None:
        return
    ts_f32 = timestep.detach().to(torch.float32)
    for blk in blocks:
        ap = getattr(blk, "adaln_proj", None)
        if ap is not None and hasattr(ap, "_captured_timestep"):
            ap._captured_timestep = ts_f32.to(device=ap.table.device if hasattr(ap, "table") else ts_f32.device)
    if norm_out is not None and hasattr(norm_out, "_captured_timestep"):
        dev = norm_out.table.device if getattr(norm_out, "table", None) is not None else ts_f32.device
        norm_out._captured_timestep = ts_f32.to(device=dev)


def clear_adaln_timestep(blocks: Sequence[Any], norm_out: Any = None) -> None:
    """Clear `_captured_timestep` references after executing a PP4 stage slice."""
    for blk in blocks:
        ap = getattr(blk, "adaln_proj", None)
        if ap is not None and hasattr(ap, "_captured_timestep"):
            ap._captured_timestep = None
    if norm_out is not None and hasattr(norm_out, "_captured_timestep"):
        norm_out._captured_timestep = None


@dataclass
class MultiGPUPlacementPlan:
    """Resolved execution topology after live GPUPool & PCIe/NUMA checks."""

    mode: str  # "1plus4_pp4" | "1plus2_pp2" | "1plus4_usp" | "1plus2_pix" | "batch_pool" | "single_gpu_fallback"
    encoder_vae_gpu: int
    dit_gpus: list[int]
    heads_per_rank: int
    use_fp8_all_to_all: bool
    interconnect_summary: str
    block_splits: list[tuple[int, int]] | None = None
    diagnostics: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_heterogeneous_placement(
    statuses: Sequence[GPUStatus],
    topo: dict[tuple[int, int], str] | None = None,
    *,
    num_heads: int = MINIMAX_H3_NUM_HEADS,
    num_layers: int = MINIMAX_H3_NUM_LAYERS,
    parallel_mode: str = "ulysses_sequence_parallel",
    require_idle: bool = True,
    min_free_mib: float = 18000.0,
    prefer_fp8_all_to_all: bool = True,
    allow_1plus2_pix_fallback: bool = True,
    allow_single_gpu_fallback: bool = False,
) -> MultiGPUPlacementPlan:
    """Choose 1+4 PP4, 1+4 Ulysses SP, 1+2 intra-PIX fallback, or raise ContentionError."""
    eligible = [
        s
        for s in statuses
        if s.satisfies(require_idle=require_idle, min_free_mib=min_free_mib)
    ]
    eligible_ids = [s.index for s in eligible]
    diag = "\n".join(s.diagnostic_line() for s in statuses)
    is_pp = parallel_mode in ("pipeline_4gpu", "pipeline_4gpu_ring")

    if is_pp:
        if len(eligible_ids) >= 5:
            enc_gpu = 0 if 0 in eligible_ids else eligible_ids[0]
            dit_gpus = [g for g in eligible_ids if g != enc_gpu][:4]
            splits = compute_pp4_block_splits(num_layers=num_layers, world_size=4)
            return MultiGPUPlacementPlan(
                mode="1plus4_pp4",
                encoder_vae_gpu=enc_gpu,
                dit_gpus=dit_gpus,
                heads_per_rank=num_heads,
                use_fp8_all_to_all=False,
                interconnect_summary=f"1+4 zero-swap PP4 (splits={splits}, GPUs={dit_gpus})",
                block_splits=splits,
                diagnostics=diag,
            )
        if allow_1plus2_pix_fallback and len(eligible_ids) >= 3:
            topo_map = topo or {}
            candidates = [
                (a, b)
                for i, a in enumerate(eligible_ids)
                for b in eligible_ids[i + 1 :]
                if topo_map.get((a, b)) == "PIX" or topo_map.get((b, a)) == "PIX"
            ]
            if candidates:
                non_zero = [p for p in candidates if 0 not in p]
                pix_pair = non_zero[0] if non_zero else candidates[0]
            else:
                pix_pair = (eligible_ids[-2], eligible_ids[-1])
            remaining = [g for g in eligible_ids if g not in pix_pair]
            enc_gpu = 0 if 0 in remaining else remaining[0]
            splits = compute_pp4_block_splits(num_layers=num_layers, world_size=2)
            return MultiGPUPlacementPlan(
                mode="1plus2_pp2",
                encoder_vae_gpu=enc_gpu,
                dit_gpus=list(pix_pair),
                heads_per_rank=num_heads,
                use_fp8_all_to_all=False,
                interconnect_summary=f"1+2 intra-PIX PP2 (splits={splits}, pair={pix_pair}, Enc={enc_gpu})",
                block_splits=splits,
                diagnostics=diag,
            )

    if len(eligible_ids) >= 5 and num_heads % 4 == 0:
        enc_gpu = 0 if 0 in eligible_ids else eligible_ids[0]
        dit_gpus = [g for g in eligible_ids if g != enc_gpu][:4]
        return MultiGPUPlacementPlan(
            mode="1plus4_usp",
            encoder_vae_gpu=enc_gpu,
            dit_gpus=dit_gpus,
            heads_per_rank=num_heads // 4,
            use_fp8_all_to_all=prefer_fp8_all_to_all,
            interconnect_summary="cross-NUMA SYS + PIX (FP8 All-to-All)"
            if prefer_fp8_all_to_all
            else "cross-NUMA SYS + PIX (BF16 All-to-All)",
            diagnostics=diag,
        )

    if allow_1plus2_pix_fallback and len(eligible_ids) >= 3 and num_heads % 2 == 0:
        topo_map = topo or {}
        pix_pair = None
        candidates = []
        for i, a in enumerate(eligible_ids):
            for b in eligible_ids[i + 1 :]:
                if topo_map.get((a, b)) == "PIX" or topo_map.get((b, a)) == "PIX":
                    candidates.append((a, b))
        if candidates:
            non_zero = [p for p in candidates if 0 not in p]
            pix_pair = non_zero[0] if non_zero else candidates[0]
        else:
            pix_pair = (eligible_ids[-2], eligible_ids[-1])
        remaining = [g for g in eligible_ids if g not in pix_pair]
        enc_gpu = 0 if 0 in remaining else remaining[0]
        return MultiGPUPlacementPlan(
            mode="1plus2_pix",
            encoder_vae_gpu=enc_gpu,
            dit_gpus=list(pix_pair),
            heads_per_rank=num_heads // 2,
            use_fp8_all_to_all=prefer_fp8_all_to_all,
            interconnect_summary=f"intra-PIX pair {pix_pair} + Enc/VAE GPU {enc_gpu}",
            diagnostics=diag,
        )

    if allow_single_gpu_fallback and len(eligible_ids) >= 1:
        g = eligible_ids[0]
        return MultiGPUPlacementPlan(
            mode="single_gpu_fallback",
            encoder_vae_gpu=g,
            dit_gpus=[g],
            heads_per_rank=num_heads,
            use_fp8_all_to_all=False,
            interconnect_summary=f"single GPU {g}",
            diagnostics=diag,
        )

    raise ContentionError(
        f"Insufficient eligible GPUs for multi-GPU placement "
        f"(eligible={eligible_ids}, parallel_mode={parallel_mode}, min_free_mib={min_free_mib:.0f}, "
        f"require_idle={require_idle}):\n{diag}"
    )


def pack_and_shard_modality_sequence(
    hidden_states: Any,
    token_tags: Any,
    rank: int,
    world_size: int,
) -> tuple[Any, Any, dict[str, int]]:
    """Replicate [Text | Audio] rows (tag != 0) on every rank and shard Video rows (tag == 0) evenly."""
    if world_size <= 1 or torch is None:
        return hidden_states, token_tags, {"n_non_video": 0, "n_video_shard": 0, "pad": 0}

    non_vid_mask = token_tags != 0
    vid_mask = token_tags == 0
    non_vid = hidden_states[:, non_vid_mask]
    non_vid_tags = token_tags[non_vid_mask]
    vid = hidden_states[:, vid_mask]
    vid_tags = token_tags[vid_mask]

    n_vid = vid.shape[1]
    rem = n_vid % world_size
    pad = (world_size - rem) % world_size
    if pad > 0:
        vid_pad = torch.zeros(
            (vid.shape[0], pad, vid.shape[2]), dtype=vid.dtype, device=vid.device
        )
        tag_pad = torch.zeros((pad,), dtype=vid_tags.dtype, device=vid_tags.device)
        vid = torch.cat([vid, vid_pad], dim=1)
        vid_tags = torch.cat([vid_tags, tag_pad], dim=0)

    chunk = vid.shape[1] // world_size
    start = rank * chunk
    end = start + chunk
    sharded_seq = torch.cat([non_vid, vid[:, start:end]], dim=1)
    sharded_tags = torch.cat([non_vid_tags, vid_tags[start:end]], dim=0)
    return sharded_seq, sharded_tags, {
        "n_non_video": int(non_vid.shape[1]),
        "n_video_total_padded": int(vid.shape[1]),
        "n_video_shard": int(chunk),
        "pad": int(pad),
    }


def _fp8_quantize_with_scale(x: Any) -> tuple[Any, Any]:
    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        return x, None
    max_fp8 = 448.0
    amax = x.detach().abs().amax().clamp(min=1e-8).to(torch.float32)
    scale = amax / max_fp8
    x_q = (x.to(torch.float32) / scale).clamp(-max_fp8, max_fp8).to(fp8_dtype)
    return x_q, scale


def ulysses_all_to_all_seq_to_head(
    x: Any,
    *,
    num_heads: int = MINIMAX_H3_NUM_HEADS,
    use_fp8: bool = True,
    group: Any = None,
) -> Any:
    """Transform [B, S_local, H, D] -> [B, S_global, H_local, D] via Ulysses All-to-All."""
    if torch is None:
        return x
    if x.ndim == 3:
        b, s_local, hd = x.shape
        x = x.view(b, s_local, num_heads, hd // num_heads)
    b, s_local, h, d = x.shape

    if dist is None or not dist.is_available() or not dist.is_initialized():
        return x
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return x
    if h % world_size != 0:
        raise ValueError(f"num_heads={h} must be divisible by Ulysses world_size={world_size}")

    h_local = h // world_size
    orig_dtype = x.dtype
    send_t = x.view(b, s_local, world_size, h_local, d).permute(2, 0, 1, 3, 4).contiguous()

    if use_fp8 and hasattr(torch, "float8_e4m3fn") and x.device.type == "cuda":
        q_send, scale_send = _fp8_quantize_with_scale(send_t)
        send_u8 = q_send.view(torch.uint8)
        recv_u8 = torch.empty_like(send_u8)
        dist.all_to_all_single(recv_u8, send_u8, group=group)
        scale_recv = torch.empty((world_size,), dtype=torch.float32, device=x.device)
        dist.all_gather_into_tensor(scale_recv, scale_send.view(1), group=group)
        q_recv = recv_u8.view(torch.float8_e4m3fn).to(torch.float32)
        recv_t = (q_recv * scale_recv.view(world_size, 1, 1, 1, 1)).to(orig_dtype)
    else:
        recv_t = torch.empty_like(send_t)
        dist.all_to_all_single(recv_t, send_t, group=group)

    return recv_t.permute(1, 0, 2, 3, 4).reshape(b, world_size * s_local, h_local, d).contiguous()


def ulysses_all_to_all_head_to_seq(
    x: Any,
    *,
    use_fp8: bool = True,
    group: Any = None,
) -> Any:
    """Inverse Ulysses All-to-All: [B, S_global, H_local, D] -> [B, S_local, H, D]."""
    if torch is None:
        return x
    if dist is None or not dist.is_available() or not dist.is_initialized():
        return x
    world_size = dist.get_world_size(group=group)
    if world_size <= 1:
        return x

    b, s_global, h_local, d = x.shape
    if s_global % world_size != 0:
        raise ValueError(f"s_global={s_global} must be divisible by world_size={world_size}")
    s_local = s_global // world_size
    orig_dtype = x.dtype

    send_t = x.view(b, world_size, s_local, h_local, d).permute(1, 0, 2, 3, 4).contiguous()
    if use_fp8 and hasattr(torch, "float8_e4m3fn") and x.device.type == "cuda":
        q_send, scale_send = _fp8_quantize_with_scale(send_t)
        send_u8 = q_send.view(torch.uint8)
        recv_u8 = torch.empty_like(send_u8)
        dist.all_to_all_single(recv_u8, send_u8, group=group)
        scale_recv = torch.empty((world_size,), dtype=torch.float32, device=x.device)
        dist.all_gather_into_tensor(scale_recv, scale_send.view(1), group=group)
        q_recv = recv_u8.view(torch.float8_e4m3fn).to(torch.float32)
        recv_t = (q_recv * scale_recv.view(world_size, 1, 1, 1, 1)).to(orig_dtype)
    else:
        recv_t = torch.empty_like(send_t)
        dist.all_to_all_single(recv_t, send_t, group=group)

    return recv_t.permute(1, 2, 0, 3, 4).reshape(b, s_local, world_size * h_local, d).contiguous()


def _param_dtype(mod: Any, fallback: Any = None) -> Any:
    for p in mod.parameters():
        return p.dtype
    for b in mod.buffers():
        return b.dtype
    return fallback if fallback is not None else torch.float32


@dataclass
class PP4StageShard:
    """Zero-replication shard of MiniMaxH3Transformer3DModel for PP4 stage `rank`."""

    rank: int
    world_size: int
    block_start: int
    block_end: int
    blocks: Any
    # Stem modules (rank == 0 only)
    rope: Any = None
    proj_in: Any = None
    audio_proj_in: Any = None
    context_embedder: Any = None
    token_refiner: Any = None
    time_proj: Any = None
    time_embedder: Any = None
    # Tail modules (rank == world_size - 1 only)
    norm_out: Any = None
    proj_out: Any = None
    audio_proj_out: Any = None


def partition_transformer_for_pp(
    transformer: Any,
    rank: int,
    world_size: int,
    *,
    device: Any = None,
) -> PP4StageShard:
    """Slice `transformer` into disjoint PP4 stage modules with zero weight replication."""
    all_blocks = list(getattr(transformer, "transformer_blocks", []))
    splits = compute_pp4_block_splits(len(all_blocks), world_size)
    start, end = splits[rank]
    local_blocks = nn.ModuleList(all_blocks[start:end])
    if device is not None:
        local_blocks.to(device)

    shard = PP4StageShard(
        rank=rank,
        world_size=world_size,
        block_start=start,
        block_end=end,
        blocks=local_blocks,
    )
    if rank == 0:
        for attr in (
            "rope",
            "proj_in",
            "audio_proj_in",
            "context_embedder",
            "token_refiner",
            "time_proj",
            "time_embedder",
        ):
            sub = getattr(transformer, attr, None)
            if sub is not None and device is not None:
                sub.to(device)
            setattr(shard, attr, sub)
    if rank == world_size - 1:
        for attr in ("norm_out", "proj_out", "audio_proj_out"):
            sub = getattr(transformer, attr, None)
            if sub is not None and device is not None:
                sub.to(device)
            setattr(shard, attr, sub)

    # Free non-owned transformer blocks on this rank immediately
    for idx, blk in enumerate(all_blocks):
        if not (start <= idx < end):
            all_blocks[idx] = None  # type: ignore[call-overload]
    return shard


def pp4_run_stem(
    shard: PP4StageShard,
    *,
    hidden_states: Any,
    audio_hidden_states: Any,
    encoder_hidden_states: Any,
    timestep: Any,
    timestep_indices: Any,
    token_tags: Any,
    position_ids: Any,
    video_indices: Any,
    audio_indices: Any,
    text_indices: Any,
) -> tuple[Any, Any, Any, tuple[Any, Any]]:
    """Execute PP4 rank-0 stem -> `(packed_hidden_states, temb, adaln_indices, rotary_emb)`."""
    seq_len = int(position_ids.shape[0])
    rotary_emb = shard.rope(position_ids)
    video_embeds = shard.proj_in(hidden_states.to(_param_dtype(shard.proj_in, hidden_states.dtype)))
    audio_embeds = shard.audio_proj_in(audio_hidden_states.to(_param_dtype(shard.audio_proj_in, audio_hidden_states.dtype)))
    text_embeds = shard.context_embedder(
        encoder_hidden_states.to(_param_dtype(shard.context_embedder, encoder_hidden_states.dtype))
    )
    text_embeds = shard.token_refiner(text_embeds)

    packed = text_embeds.new_zeros((text_embeds.shape[0], seq_len, text_embeds.shape[-1]))
    packed = packed.index_copy(1, text_indices, text_embeds)
    packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
    packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

    temb_in = shard.time_proj(timestep)
    # If TimestepPassthrough is active, capture_timestep ensures temb == timestep (FP32)
    if hasattr(shard.time_embedder, "capture_timestep"):
        shard.time_embedder.capture_timestep(timestep)
    temb = shard.time_embedder(temb_in.to(_param_dtype(shard.time_embedder, torch.float32)))
    adaln_indices = timestep_indices * 3 + token_tags
    return packed, temb, adaln_indices, rotary_emb


def pp4_run_local_blocks(
    shard: PP4StageShard,
    *,
    hidden_states: Any,
    temb: Any,
    adaln_indices: Any,
    rotary_emb: tuple[Any, Any],
    timestep: Any,
    token_tags: Any = None,
) -> Any:
    """Run stage-local `transformer_blocks[start:end]` with explicit AdaLN timestep & token_tags contexts."""
    propagate_adaln_timestep(shard.blocks, timestep)
    ctx = active_token_tags_context(token_tags) if token_tags is not None else contextlib.nullcontext()
    try:
        with ctx:
            h = hidden_states
            for blk in shard.blocks:
                h = blk(h, temb, adaln_indices, rotary_emb)
            return h
    finally:
        clear_adaln_timestep(shard.blocks)


def pp4_run_tail(
    shard: PP4StageShard,
    *,
    hidden_states: Any,
    temb: Any,
    timestep_indices: Any,
    timestep: Any,
    video_indices: Any,
    audio_indices: Any,
    token_tags: Any = None,
) -> tuple[Any, Any]:
    """Run PP4 final stage `norm_out + proj_out + audio_proj_out` with explicit timestep & token_tags contexts."""
    propagate_adaln_timestep((), timestep, norm_out=shard.norm_out)
    ctx = active_token_tags_context(token_tags) if token_tags is not None else contextlib.nullcontext()
    try:
        with ctx:
            h_out = shard.norm_out(hidden_states, temb, timestep_indices).to(
                _param_dtype(shard.proj_out, hidden_states.dtype)
            )
            v_out = shard.proj_out(h_out).index_select(1, video_indices)
            a_out = shard.audio_proj_out(h_out).index_select(1, audio_indices)
            return v_out, a_out
    finally:
        clear_adaln_timestep((), norm_out=shard.norm_out)


def run_pp4_single_step_local(
    shards: Sequence[PP4StageShard],
    *,
    hidden_states: Any,
    audio_hidden_states: Any,
    encoder_hidden_states: Any,
    timestep: Any,
    timestep_indices: Any,
    token_tags: Any,
    position_ids: Any,
    video_indices: Any,
    audio_indices: Any,
    text_indices: Any,
) -> tuple[Any, Any]:
    """Execute one 1-NFE forward pass sequentially across PP4 stage shards (for CPU/single-process parity checks)."""
    h, temb, adaln_idx, rotary_emb = pp4_run_stem(
        shards[0],
        hidden_states=hidden_states,
        audio_hidden_states=audio_hidden_states,
        encoder_hidden_states=encoder_hidden_states,
        timestep=timestep,
        timestep_indices=timestep_indices,
        token_tags=token_tags,
        position_ids=position_ids,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )
    for sh in shards:
        h = pp4_run_local_blocks(
            sh,
            hidden_states=h,
            temb=temb,
            adaln_indices=adaln_idx,
            rotary_emb=rotary_emb,
            timestep=timestep,
            token_tags=token_tags,
        )
    return pp4_run_tail(
        shards[-1],
        hidden_states=h,
        temb=temb,
        timestep_indices=timestep_indices,
        timestep=timestep,
        video_indices=video_indices,
        audio_indices=audio_indices,
        token_tags=token_tags,
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _batch_worker_entry(gpu_id: int, shard: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Top-level picklable worker entrypoint spawned by GPUPool.run_parallel_workers."""
    enforce_home_env()
    results: list[dict[str, Any]] = []
    for item in shard:
        profile_path = item["profile_path"]
        cfg = DeployProfileConfig.from_yaml(profile_path)
        runner = SingleGPURunner(cfg, device_index=gpu_id)
        res = runner.run_prompt(
            prompt=item["prompt"],
            prompt_id=item["prompt_id"],
            seed=int(item.get("seed", 42)),
            num_frames=item.get("num_frames"),
            output_dir=item.get("output_dir"),
            skip_pool_lock=bool(item.get("skip_pool_lock", True)),
            skip_mem_guard=bool(item.get("skip_mem_guard", False)),
            dry_run=bool(item.get("dry_run", False)),
        )
        results.append(res.to_dict())
    return results


def _pp4_rank_worker(
    rank: int,
    world_size: int,
    master_port: int,
    placement_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    batch_jobs: list[dict[str, Any]],
    project_root_str: str,
    output_dir_str: str,
    result_queue: Any,
) -> None:
    """Top-level picklable PP4 rank worker (zero weight replication, up to 4 prompts pipelined)."""
    enforce_home_env(project_root=project_root_str)
    dit_gpus: list[int] = list(placement_dict["dit_gpus"])
    enc_gpu: int = int(placement_dict["encoder_vae_gpu"])
    local_gpu = dit_gpus[rank]
    use_cuda = bool(torch is not None and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(local_gpu)

    pg_kwargs: dict[str, Any] = {}
    if use_cuda:
        pg_kwargs["device_id"] = torch.device(f"cuda:{local_gpu}")
    dist.init_process_group(
        backend="nccl" if use_cuda else "gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
        **pg_kwargs,
    )
    try:
        cfg = DeployProfileConfig(**profile_dict)
        out_root = Path(output_dir_str)
        all_devs = sorted(set([enc_gpu] + dit_gpus))
        tracker = TelemetryTracker(device_indices=all_devs)
        tracker.begin_run()

        # 1. Stage 1 on GPU 0 (enc_gpu): load text encoder ONCE, encode all M prompts, then unload ONCE
        cond_list_payload: list[Any] = [None]
        if rank == 0:
            enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
            pipe_enc = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=project_root_str,
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            encoded_items: list[dict[str, Any]] = []
            with tracker.track_stage(1):
                orig_offload = pipe_enc.config.stage1_offload_text_encoder
                pipe_enc.config.stage1_offload_text_encoder = False
                encode_fn = None
                try:
                    ckpt = pipe_enc._resolve_model_path(cfg.model.get("text_encoder_checkpoint"))
                    if ckpt is not None and ckpt.exists():
                        from minimax_h3_foundry.models.text_encoder_adapter import Qwen3VLAdapterLoader

                        cfg_dir = pipe_enc._resolve_model_path(
                            cfg.model.get("text_encoder_config_dir") or "models/MiniMax-H3/text_encoder"
                        )
                        tok_dir = pipe_enc._resolve_model_path(
                            cfg.model.get("tokenizer_dir") or "models/MiniMax-H3/tokenizer"
                        )
                        proc_dir = pipe_enc._resolve_model_path(
                            cfg.model.get("processor_dir") or "models/MiniMax-H3/processor"
                        )
                        encode_fn = Qwen3VLAdapterLoader().build_encode_fn(
                            checkpoint_path=ckpt,
                            config_path=cfg_dir,
                            tokenizer_dir=tok_dir,
                            processor_dir=proc_dir,
                            device=enc_dev,
                            torch_dtype=torch.bfloat16,
                            lazy_load=False,
                        )
                        pipe_enc.components["text_encoder_fn"] = encode_fn
                    for job in batch_jobs:
                        cb = pipe_enc.encode_conditions(prompt=job["prompt"], backend_cfg=cfg.model)
                        encoded_items.append({
                            "prompt_embeds": cb.prompt_embeds.cpu(),
                            "text_token_tags": cb.text_token_tags.cpu(),
                        })
                finally:
                    pipe_enc.config.stage1_offload_text_encoder = orig_offload
                    del encode_fn
                    release_stage_memory(
                        pipe_enc.components,
                        ("text_encoder", "text_encoder_fn", "processor", "tokenizer"),
                        device=enc_dev,
                    )
            cond_list_payload[0] = encoded_items
            del pipe_enc
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        dist.broadcast_object_list(cond_list_payload, src=0)
        encoded_items = cond_list_payload[0]

        # 2. Load full transformer on CPU once, then immediately shard ONLY local blocks onto `local_gpu`
        local_dev = torch.device(f"cuda:{local_gpu}" if use_cuda else "cpu")
        pipe_loader = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root_str,
            device="cpu",
            allow_synthetic_fallback=False,
            output_dir=out_root,
        )
        cpu_model = pipe_loader._load_transformer_from_cfg(cfg.model)
        shard = partition_transformer_for_pp(cpu_model, rank=rank, world_size=world_size, device=local_dev)
        del cpu_model, pipe_loader
        gc.collect()

        # 3. Prepare M microbatch latent trajectories on rank 0
        m_batch = len(batch_jobs)
        mb_states: list[dict[str, Any]] = []
        steps = int(batch_jobs[0]["steps"])
        fps = int(batch_jobs[0]["fps"])
        v_shift = float(cfg.inference.get("video_shift", 12.0))
        a_shift = float(cfg.inference.get("audio_shift", 3.0))
        vid_sigmas, vid_timesteps = compute_shifted_sigmas(steps, v_shift)
        aud_sigmas, aud_timesteps = compute_shifted_sigmas(steps, a_shift)

        if rank == 0:
            for m, job in enumerate(batch_jobs):
                aligned_f = int(job["aligned_num_frames"])
                height = int(job["height"])
                width = int(job["width"])
                n_vid_lat = video_latent_num_frames(aligned_f)
                n_aud_lat = audio_latent_num_frames(aligned_f, fps, int(cfg.inference.get("audio_latents_per_second", 40)))
                lh, lw = height // 16, width // 16
                patch_t, patch_h, patch_w = (1, 2, 2)
                n_aud_rows = n_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
                n_vid_rows = n_vid_lat * (lh // patch_h) * (lw // patch_w)
                layout = build_packed_sequence_layout(
                    encoded_items[m]["text_token_tags"],
                    num_latent_frames=n_vid_lat,
                    latent_height=lh,
                    latent_width=lw,
                    num_audio_latents=n_aud_lat,
                    device=local_dev,
                )
                txt_idx = layout["text_indices"]
                aud_idx = layout["audio_indices"]
                vid_idx = layout["video_indices"]
                tags = layout["token_tags"]
                pos_ids = layout["position_ids"]
                seq_len = int(pos_ids.shape[0])

                gen = torch.Generator(device="cpu").manual_seed(int(job["seed"]))
                v_lat = torch.randn((1, 24, n_vid_lat, lh, lw), generator=gen, dtype=torch.float32).to(local_dev)
                a_lat = torch.randn((MINIMAX_H3_AUDIO_CHANNELS, 32, n_aud_lat), generator=gen, dtype=torch.float32).to(local_dev)
                v_rows = (
                    v_lat.reshape(1, 24, n_vid_lat // patch_t, patch_t, lh // patch_h, patch_h, lw // patch_w, patch_w)
                    .permute(0, 2, 4, 6, 1, 3, 5, 7)
                    .reshape(1, n_vid_rows, 24 * patch_t * patch_h * patch_w)
                )
                a_rows = a_lat.permute(0, 2, 1).reshape(1, n_aud_rows, 32)
                mb_states.append({
                    "v_rows": v_rows,
                    "a_rows": a_rows,
                    "prompt_embeds": encoded_items[m]["prompt_embeds"].to(local_dev),
                    "txt_idx": txt_idx,
                    "aud_idx": aud_idx,
                    "vid_idx": vid_idx,
                    "tags": tags,
                    "pos_ids": pos_ids,
                    "seq_len": seq_len,
                    "n_vid_lat": n_vid_lat,
                    "n_aud_lat": n_aud_lat,
                    "lh": lh,
                    "lw": lw,
                    "height": height,
                    "width": width,
                    "aligned_f": aligned_f,
                })

        # Broadcast static per-microbatch index tensors once before denoising loop
        static_meta: list[Any] = [None]
        if rank == 0:
            static_meta[0] = [
                {
                    "seq_len": mb["seq_len"],
                    "aud_idx": mb["aud_idx"].cpu(),
                    "vid_idx": mb["vid_idx"].cpu(),
                    "tags": mb["tags"].cpu(),
                }
                for mb in mb_states
            ]
        dist.broadcast_object_list(static_meta, src=0)
        static_mb = [
            {
                "seq_len": s["seq_len"],
                "aud_idx": s["aud_idx"].to(local_dev),
                "vid_idx": s["vid_idx"].to(local_dev),
                "tags": s["tags"].to(local_dev),
            }
            for s in static_meta[0]
        ]

        # 4. Pipelined Stage 2 denoising across GPU 1 -> 2 -> 3 -> 4 (M microbatches in flight)
        with tracker.track_stage(2):
            with torch.no_grad():
                for step_i in range(steps):
                    t_v = float(vid_timesteps[step_i].item())
                    t_a = float(aud_timesteps[step_i].item())
                    dt_v = float(vid_sigmas[step_i].item() - vid_sigmas[step_i + 1].item())
                    dt_a = float(aud_sigmas[step_i].item() - aud_sigmas[step_i + 1].item())

                    if rank == 0:
                        # Phase A: push all M microbatches into GPU 1 -> ... -> world_size-1 pipeline
                        single_rank_preds: list[tuple[Any, Any]] = []
                        for m in range(m_batch):
                            sm = static_mb[m]
                            seq_len = int(sm["seq_len"])
                            row_t = torch.full((seq_len,), t_v, dtype=torch.float32, device=local_dev)
                            row_t[sm["aud_idx"]] = t_a
                            unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

                            mb = mb_states[m]
                            h, temb, adaln_idx, rotary_emb = pp4_run_stem(
                                shard,
                                hidden_states=mb["v_rows"],
                                audio_hidden_states=mb["a_rows"],
                                encoder_hidden_states=mb["prompt_embeds"],
                                timestep=unique_t,
                                timestep_indices=t_idx,
                                token_tags=sm["tags"],
                                position_ids=mb["pos_ids"],
                                video_indices=mb["vid_idx"],
                                audio_indices=mb["aud_idx"],
                                text_indices=mb["txt_idx"],
                            )
                            h = pp4_run_local_blocks(
                                shard,
                                hidden_states=h,
                                temb=temb,
                                adaln_indices=adaln_idx,
                                rotary_emb=rotary_emb,
                                timestep=unique_t,
                                token_tags=sm["tags"],
                            )
                            if world_size > 1:
                                b_sz, s_len, d_hid = h.shape
                                n_t = int(temb.shape[0])
                                t_dim = int(temb.shape[1]) if temb.ndim == 2 else 0
                                r_dim = int(rotary_emb[0].shape[-1])
                                r_ndim = int(rotary_emb[0].ndim)
                                shape_buf = torch.tensor(
                                    [b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim],
                                    dtype=torch.long,
                                    device=local_dev,
                                )
                                dist.send(shape_buf, dst=1)
                                dist.send(h.to(torch.bfloat16).contiguous(), dst=1)
                                dist.send(temb.to(torch.float32).contiguous(), dst=1)
                                dist.send(adaln_idx.to(torch.long).contiguous(), dst=1)
                                dist.send(rotary_emb[0].to(torch.float32).contiguous(), dst=1)
                                dist.send(rotary_emb[1].to(torch.float32).contiguous(), dst=1)
                            else:
                                v_pred, a_pred = pp4_run_tail(
                                    shard,
                                    hidden_states=h,
                                    temb=temb,
                                    timestep_indices=t_idx,
                                    timestep=unique_t,
                                    video_indices=sm["vid_idx"],
                                    audio_indices=sm["aud_idx"],
                                    token_tags=sm["tags"],
                                )
                                single_rank_preds.append((v_pred, a_pred))

                        # Phase B: collect all M velocity predictions from final rank & apply Euler step
                        for m in range(m_batch):
                            mb = mb_states[m]
                            if world_size > 1:
                                v_pred = torch.empty((1, int(mb["vid_idx"].numel()), 96), dtype=torch.float32, device=local_dev)
                                a_pred = torch.empty((1, int(mb["aud_idx"].numel()), 32), dtype=torch.float32, device=local_dev)
                                dist.recv(v_pred, src=world_size - 1)
                                dist.recv(a_pred, src=world_size - 1)
                            else:
                                v_pred, a_pred = single_rank_preds[m]
                            mb["v_rows"] = mb["v_rows"] + dt_v * v_pred.float()
                            mb["a_rows"] = mb["a_rows"] + dt_a * a_pred.float()
                    else:
                        # Intermediate/final PP stages process M microbatches concurrently as they arrive
                        out_preds: list[tuple[Any, Any]] = []
                        for m in range(m_batch):
                            sm = static_mb[m]
                            seq_len = int(sm["seq_len"])
                            row_t = torch.full((seq_len,), t_v, dtype=torch.float32, device=local_dev)
                            row_t[sm["aud_idx"]] = t_a
                            unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

                            shape_buf = torch.empty((7,), dtype=torch.long, device=local_dev)
                            dist.recv(shape_buf, src=rank - 1)
                            b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim = [int(x) for x in shape_buf.tolist()]
                            h = torch.empty((b_sz, s_len, d_hid), dtype=torch.bfloat16, device=local_dev)
                            temb = torch.empty((n_t, t_dim) if t_dim > 0 else (n_t,), dtype=torch.float32, device=local_dev)
                            adaln_idx = torch.empty((s_len,), dtype=torch.long, device=local_dev)
                            r_shape = (s_len, 1, 1, r_dim) if r_ndim == 4 else (s_len, r_dim)
                            cos_buf = torch.empty(r_shape, dtype=torch.float32, device=local_dev)
                            sin_buf = torch.empty(r_shape, dtype=torch.float32, device=local_dev)
                            dist.recv(h, src=rank - 1)
                            dist.recv(temb, src=rank - 1)
                            dist.recv(adaln_idx, src=rank - 1)
                            dist.recv(cos_buf, src=rank - 1)
                            dist.recv(sin_buf, src=rank - 1)
                            rotary_emb = (cos_buf, sin_buf)

                            h = pp4_run_local_blocks(
                                shard,
                                hidden_states=h,
                                temb=temb,
                                adaln_indices=adaln_idx,
                                rotary_emb=rotary_emb,
                                timestep=unique_t,
                                token_tags=sm["tags"],
                            )

                            if rank < world_size - 1:
                                b_sz, s_len, d_hid = h.shape
                                n_t = int(temb.shape[0])
                                t_dim = int(temb.shape[1]) if temb.ndim == 2 else 0
                                r_dim = int(rotary_emb[0].shape[-1])
                                r_ndim = int(rotary_emb[0].ndim)
                                out_shape_buf = torch.tensor(
                                    [b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim],
                                    dtype=torch.long,
                                    device=local_dev,
                                )
                                dist.send(out_shape_buf, dst=rank + 1)
                                dist.send(h.to(torch.bfloat16).contiguous(), dst=rank + 1)
                                dist.send(temb.to(torch.float32).contiguous(), dst=rank + 1)
                                dist.send(adaln_idx.to(torch.long).contiguous(), dst=rank + 1)
                                dist.send(rotary_emb[0].to(torch.float32).contiguous(), dst=rank + 1)
                                dist.send(rotary_emb[1].to(torch.float32).contiguous(), dst=rank + 1)
                            else:
                                v_pred, a_pred = pp4_run_tail(
                                    shard,
                                    hidden_states=h,
                                    temb=temb,
                                    timestep_indices=t_idx,
                                    timestep=unique_t,
                                    video_indices=sm["vid_idx"],
                                    audio_indices=sm["aud_idx"],
                                    token_tags=sm["tags"],
                                )
                                out_preds.append((
                                    v_pred.to(torch.float32).contiguous(),
                                    a_pred.to(torch.float32).contiguous(),
                                ))

                        if rank == world_size - 1:
                            # Send queued tiny velocities (~12.6 MB each) after all M arrive (acyclic, zero-deadlock)
                            for v_pred, a_pred in out_preds:
                                dist.send(v_pred, dst=0)
                                dist.send(a_pred, dst=0)

        del shard
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
            check_stage_released(local_gpu, max_allowed_allocated_mib=512.0, strict=False)

        # 5. Stage 3 Dual VAE decode on GPU 0 (enc_gpu): load VAEs ONCE, decode all M, unload ONCE
        if rank == 0:
            enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
            pipe_vae = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=project_root_str,
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            out_results: list[dict[str, Any]] = []
            with tracker.track_stage(3):
                video_vae, audio_vae = pipe_vae._load_vaes_from_cfg(cfg.model)
                try:
                    if bool(cfg.lifecycle.get("stage3_tiled_video_vae", True)) and hasattr(video_vae, "enable_tiling"):
                        video_vae.enable_tiling()
                    audio_vae.to(dtype=torch.float32, device=enc_dev)
                    v_dtype = torch.float16
                    try:
                        v_dtype = next(video_vae.parameters()).dtype
                    except StopIteration:
                        pass
                    v_cfg = getattr(video_vae, "config", None)
                    a_cfg = getattr(audio_vae, "config", None)
                    out_dir_p = validate_path_under_home(out_root, allow_missing=True)
                    out_dir_p.mkdir(parents=True, exist_ok=True)

                    for m, job in enumerate(batch_jobs):
                        mb = mb_states[m]
                        n_vl, lh, lw = mb["n_vid_lat"], mb["lh"], mb["lw"]
                        n_al = mb["n_aud_lat"]
                        v_lat = (
                            mb["v_rows"]
                            .reshape(1, n_vl, lh // 2, lw // 2, 24, 1, 2, 2)
                            .permute(0, 4, 1, 5, 2, 6, 3, 7)
                            .reshape(1, 24, n_vl, lh, lw)
                            .cpu()
                        )
                        a_lat = mb["a_rows"].reshape(MINIMAX_H3_AUDIO_CHANNELS, n_al, 32).permute(0, 2, 1).cpu()

                        with torch.no_grad():
                            v_in = v_lat.to(device=enc_dev, dtype=v_dtype)
                            if v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None:
                                l_mean = torch.tensor(v_cfg.latents_mean, device=enc_dev, dtype=v_in.dtype).view(1, -1, 1, 1, 1)
                                l_std = torch.tensor(v_cfg.latents_std, device=enc_dev, dtype=v_in.dtype).view(1, -1, 1, 1, 1)
                                v_in = v_in * l_std + l_mean
                            dec = video_vae.decode(v_in, return_dict=False)[0].float()
                            if v_cfg is not None:
                                px_mean = torch.tensor((0.485, 0.456, 0.406), device=dec.device).view(1, -1, 1, 1, 1)
                                px_std = torch.tensor((0.229, 0.224, 0.225), device=dec.device).view(1, -1, 1, 1, 1)
                                dec = (dec * px_std + px_mean).clamp(0.0, 1.0)
                            video_tensor = dec.cpu()

                            a_in = a_lat.to(device=enc_dev, dtype=torch.float32)
                            if a_cfg is not None and getattr(a_cfg, "latents_mean", None) is not None:
                                a_mean = torch.tensor(a_cfg.latents_mean, device=enc_dev, dtype=torch.float32).view(1, -1, 1)
                                a_std = torch.tensor(a_cfg.latents_std, device=enc_dev, dtype=torch.float32).view(1, -1, 1)
                                a_in = a_in * a_std + a_mean
                            aud = audio_vae.decode(a_in, return_dict=False)[0]
                            audio_tensor = aud.float().permute(1, 0, 2).cpu()

                        stem = str(job["prompt_id"])
                        v_path = out_dir_p / f"{stem}.mp4"
                        a_path = out_dir_p / f"{stem}.wav"
                        m_path = out_dir_p / f"{stem}_av.mp4"
                        _write_video_mp4(video_tensor, v_path, fps=fps)
                        _write_audio_wav(audio_tensor, a_path, sampling_rate=32000)
                        _mux_av_mp4(v_path, a_path, m_path)

                        out_results.append({
                            "prompt_id": job["prompt_id"],
                            "prompt": job["prompt"],
                            "seed": int(job["seed"]),
                            "profile_name": cfg.profile_name,
                            "placement": placement_dict,
                            "video_path": str(v_path),
                            "audio_path": str(a_path),
                            "muxed_mp4_path": str(m_path),
                            "aligned_num_frames": mb["aligned_f"],
                            "audio_latent_frames": n_al,
                            "status": "ok",
                        })
                finally:
                    vae_holder = {"video_vae": video_vae, "audio_vae": audio_vae}
                    del video_vae, audio_vae
                    release_stage_memory(vae_holder, ("video_vae", "audio_vae"), device=enc_dev)
            del pipe_vae
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            rec = tracker.end_run(
                height=int(batch_jobs[0]["height"]),
                width=int(batch_jobs[0]["width"]),
                num_frames=int(batch_jobs[0]["aligned_num_frames"]),
                fps=fps,
                num_inference_steps=steps,
            )
            rec_dict = rec.to_dict()
            # Per-prompt amortized latency for batch of M pipelined prompts
            if m_batch > 1 and rec_dict.get("e2e_latency_s", 0.0) > 0:
                rec_dict["batch_e2e_latency_s"] = rec_dict["e2e_latency_s"]
                rec_dict["e2e_latency_s"] = round(rec_dict["e2e_latency_s"] / float(m_batch), 4)
            for item_res in out_results:
                item_res["telemetry"] = dict(rec_dict)
            result_queue.put(out_results)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _install_dynamic_tag_veda_on_blocks(
    blocks: Sequence[nn.Module],
    sparse_cfg: Any,
    tags_box: list[torch.Tensor | None],
    *,
    fused_qkv_qknorm_rope: bool = True,
    block_start: int = 0,
    interior_keep_mult: float = 1.0,
) -> int:
    """Attach SpargeSage-H3 + fused Triton QKV+QKNorm+RoPE processor reading live `tags_box[0]` per microbatch."""
    from minimax_h3_foundry.distill.sparse_cache import VEDAModalityAwareAttention
    from minimax_h3_foundry.quant.triton_int8_epilogue import HAS_TRITON, triton_qkv_qknorm_rope_hnd_fwd

    veda = VEDAModalityAwareAttention(sparse_cfg)
    use_fused = bool(fused_qkv_qknorm_rope) and HAS_TRITON
    is_sparge = getattr(sparse_cfg, "attention_backend", "") == "sparge_sage"

    class _DynTagVEDAProcessor:
        def __call__(
            self,
            attn: Any,
            hidden_states: torch.Tensor,
            rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
            attention_mask: torch.Tensor | None = None,
        ) -> torch.Tensor:
            cur_tags = tags_box[0]
            res_ctx = getattr(attn, "_foundry_attn_residual_ctx", None) if not torch.is_grad_enabled() else None
            norm1_params = res_ctx[3] if (res_ctx is not None and len(res_ctx) == 4) else None
            adaln_idx_n1 = res_ctx[2] if res_ctx is not None else None
            # PROP-49 + PROP-53A (`LogM-KV`): Fast Audio-Only `[Text | Audio]` cross-attention (supports single & wave-packed `bs=W`!)
            logm_read = getattr(attn, "_foundry_logm_kv_read", None)
            if logm_read is not None:
                if norm1_params is not None and adaln_idx_n1 is not None:
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rmsnorm_adaln_fwd

                    n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                    hidden_states = triton_rmsnorm_adaln_fwd(
                        hidden_states, n1_w_p, sc_msa_p, sh_msa_p, adaln_idx_n1, eps=n1_eps_p
                    )
                is_packed_ao = len(logm_read) == 4
                if is_packed_ao:
                    lc_list_rd, blk_i_rd, ta_tags_rd, ta_lens_rd = logm_read
                else:
                    logm_cache_obj, blk_i_rd, ta_tags_rd = logm_read
                with active_token_tags_context(ta_tags_rd):
                    qkv_ta = attn.to_qkv(hidden_states)
                h_dim_rd = int(attn.head_dim)
                n_heads_rd = int(getattr(attn, "heads", qkv_ta.shape[-1] // (3 * h_dim_rd)))
                nq_rd = getattr(attn, "norm_q", None)
                nk_rd = getattr(attn, "norm_k", None)
                eps_rd = float(getattr(nq_rd, "eps", 1e-5) or 1e-5)
                if use_fused and hidden_states.is_cuda and h_dim_rd in (64, 128):
                    q_ta, k_ta, v_ta = triton_qkv_qknorm_rope_hnd_fwd(
                        qkv_ta,
                        num_heads=n_heads_rd,
                        head_dim=h_dim_rd,
                        norm_q_weight=getattr(nq_rd, "weight", None),
                        norm_k_weight=getattr(nk_rd, "weight", None),
                        rotary_emb=rotary_emb,
                        eps=eps_rd,
                    )
                else:
                    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

                    qr, kr, vr = qkv_ta.chunk(3, dim=-1)
                    qb = nq_rd(qr.unflatten(-1, (n_heads_rd, h_dim_rd))) if nq_rd is not None else qr.unflatten(-1, (n_heads_rd, h_dim_rd))
                    kb = nk_rd(kr.unflatten(-1, (n_heads_rd, h_dim_rd))) if nk_rd is not None else kr.unflatten(-1, (n_heads_rd, h_dim_rd))
                    if rotary_emb is not None:
                        qb = _apply_rotary_emb(qb, *rotary_emb)
                        kb = _apply_rotary_emb(kb, *rotary_emb)
                    q_ta = qb.permute(0, 2, 1, 3).contiguous()
                    k_ta = kb.permute(0, 2, 1, 3).contiguous()
                    v_ta = vr.unflatten(-1, (n_heads_rd, h_dim_rd)).permute(0, 2, 1, 3).contiguous()
                if is_packed_ao:
                    out_parts: list[torch.Tensor] = []
                    off_p = 0
                    for lc_m, l_m in zip(lc_list_rd, ta_lens_rd):
                        e_p = off_p + int(l_m)
                        q_m = q_ta[:, :, off_p:e_p]
                        k_m = k_ta[:, :, off_p:e_p]
                        v_m = v_ta[:, :, off_p:e_p]
                        k_vp, v_vp = lc_m.fetch_block(blk_i_rd, q_m.device, q_m.dtype)
                        k_all = torch.cat([k_m, k_vp], dim=2)
                        v_all = torch.cat([v_m, v_vp], dim=2)
                        bias_m = None
                        if lc_m.use_logm_bias:
                            bias_m = torch.zeros((1, 1, 1, int(k_all.shape[2])), device=q_m.device, dtype=q_m.dtype)
                            bias_m[0, 0, 0, int(l_m) :] = lc_m.log_m_vid.to(device=q_m.device, dtype=q_m.dtype)
                        out_parts.append(
                            torch.nn.functional.scaled_dot_product_attention(
                                q_m, k_all, v_all, attn_mask=bias_m, is_causal=False
                            )
                        )
                        off_p = e_p
                    out_h = torch.cat(out_parts, dim=2)
                else:
                    k_vp, v_vp = logm_cache_obj.fetch_block(blk_i_rd, q_ta.device, q_ta.dtype)
                    k_all = torch.cat([k_ta, k_vp], dim=2)
                    v_all = torch.cat([v_ta, v_vp], dim=2)
                    n_ta_len = int(q_ta.shape[2])
                    bias_m = None
                    if logm_cache_obj.use_logm_bias:
                        bias_m = torch.zeros((1, 1, 1, int(k_all.shape[2])), device=q_ta.device, dtype=q_ta.dtype)
                        bias_m[0, 0, 0, n_ta_len:] = logm_cache_obj.log_m_vid.to(device=q_ta.device, dtype=q_ta.dtype)
                    out_h = torch.nn.functional.scaled_dot_product_attention(
                        q_ta, k_all, v_all, attn_mask=bias_m, is_causal=False
                    )
                out_f = out_h.permute(0, 2, 1, 3).flatten(2, 3).type_as(hidden_states)
                with active_token_tags_context(ta_tags_rd):
                    out_p = attn.to_out[0](out_f)
                return attn.to_out[1](out_p)

            if (
                use_fused
                and hidden_states.is_cuda
                and getattr(attn, "fused_projections", False)
                and getattr(attn, "head_dim", 0) in (64, 128)
            ):
                norm_q = getattr(attn, "norm_q", None)
                norm_k = getattr(attn, "norm_k", None)
                nq_w = getattr(norm_q, "weight", None)
                nk_w = getattr(norm_k, "weight", None)
                eps = float(getattr(norm_q, "eps", 1e-5) or 1e-5)
                h_dim = int(attn.head_dim)
                num_heads = int(getattr(attn, "heads", 56))
                use_direct_fp16_v = (
                    cur_tags is not None
                    and is_sparge
                    and not bool(getattr(sparse_cfg, "sparge_use_fp8_pv", False))
                )
                ta_len = 0
                if use_direct_fp16_v:
                    from minimax_h3_foundry.distill.sparse_cache import _get_cached_ta_prefix

                    ta_len, is_prefix = _get_cached_ta_prefix(cur_tags, hidden_states.device)
                    if not is_prefix:
                        use_direct_fp16_v = False

                # PROP-61B (Fix 61-2/61-3) + PROP-77C: Fused on-the-fly RMSNorm1+AdaLN+B4+INT8 + QKV+LoRA+QKNorm+RoPE -> direct HND!
                from minimax_h3_foundry.models.lifecycle_pipeline import fused_int8_to_qkv_qknorm_rope_hnd

                bsz_pp4 = int(hidden_states.shape[0])
                seq_len_pp4 = int(hidden_states.shape[1])
                fused_pp4_res = fused_int8_to_qkv_qknorm_rope_hnd(
                    attn,
                    hidden_states,
                    num_heads=num_heads,
                    head_dim=h_dim,
                    norm_q_weight=nq_w,
                    norm_k_weight=nk_w,
                    rotary_emb=rotary_emb,
                    eps=eps,
                    tags=cur_tags,
                    ta_len=ta_len,
                    use_direct_fp16_v=use_direct_fp16_v,
                    norm1_params=norm1_params if adaln_idx_n1 is not None else None,
                    adaln_idx=adaln_idx_n1,
                    chunk_m=4096,
                )
                if fused_pp4_res is not None:
                    q, k, v, out_ta, skip_b1_pp4 = fused_pp4_res
                else:
                    if norm1_params is not None and adaln_idx_n1 is not None:
                        from minimax_h3_foundry.quant.triton_int8_epilogue import triton_rmsnorm_adaln_fwd

                        n1_w_p, sc_msa_p, sh_msa_p, n1_eps_p = norm1_params
                        hidden_states = triton_rmsnorm_adaln_fwd(
                            hidden_states, n1_w_p, sc_msa_p, sh_msa_p, adaln_idx_n1, eps=n1_eps_p
                        )
                    qkv = attn.to_qkv(hidden_states)
                    num_heads = int(getattr(attn, "heads", qkv.shape[-1] // (3 * h_dim)))
                    q, k, v = triton_qkv_qknorm_rope_hnd_fwd(
                        qkv,
                        num_heads=num_heads,
                        head_dim=h_dim,
                        norm_q_weight=nq_w,
                        norm_k_weight=nk_w,
                        rotary_emb=rotary_emb,
                        eps=eps,
                        v_out_dtype=torch.float16 if use_direct_fp16_v else None,
                    )
                    out_ta = None
                    if use_direct_fp16_v and ta_len > 0:
                        inner_dim = num_heads * h_dim
                        v_bf16_view = (
                            qkv[:, :, 2 * inner_dim :]
                            .unflatten(-1, (num_heads, h_dim))
                            .permute(0, 2, 1, 3)
                        )
                        out_ta = torch.nn.functional.scaled_dot_product_attention(
                            q[:, :, :ta_len], k, v_bf16_view, is_causal=False
                        )
                        del v_bf16_view
                    del qkv
                    skip_b1_pp4 = out_ta is not None
                out_dtype_pp4 = q.dtype
                logm_cap = getattr(attn, "_foundry_logm_kv_capture", None)
                if logm_cap is not None and ta_len > 0:
                    logm_cache_obj, blk_i_cap = logm_cap
                    logm_cache_obj.store_block(blk_i_cap, k[:, :, ta_len:], v[:, :, ta_len:])
                k_mult = float(getattr(attn, "_foundry_sparge_keep_mult", 1.0))
                out = veda(
                    q,
                    k,
                    v,
                    token_tags=cur_tags,
                    out_ta=out_ta,
                    skip_zone_b1=skip_b1_pp4,
                    reuse_q_as_out=True,
                    keep_ratio_mult=k_mult,
                    free_v_after_quant=True,
                )
                del out_ta, q, k, v
                if res_ctx is not None and bsz_pp4 == 1:
                    from minimax_h3_foundry.quant.dit_epilogue_sm89 import is_dit_epilogue_sm89_available
                    from minimax_h3_foundry.quant.triton_int8_epilogue import triton_residual_gate_add_inplace

                    res_t, gate_msa_t, adaln_idx_t = res_ctx[0], res_ctx[1], res_ctx[2]
                    has_m_tags = cur_tags is not None and int(cur_tags.numel()) == seq_len_pp4
                    to_out0 = attn.to_out[0]
                    has_fused_res = hasattr(to_out0, "forward_residual_add")
                    has_fused_hnd = (
                        hasattr(to_out0, "forward_residual_add_from_hnd")
                        and int(out.shape[1]) == 56
                        and int(out.shape[3]) == 128
                        and out.dtype == out_dtype_pp4
                        and is_dit_epilogue_sm89_available(out.device)
                    )
                    for s_c in range(0, seq_len_pp4, 4096):
                        e_c = min(s_c + 4096, seq_len_pp4)
                        if has_fused_hnd:
                            to_out0.forward_residual_add_from_hnd(
                                out,
                                s_c,
                                e_c,
                                res_t[:, s_c:e_c, :],
                                gate_msa_t,
                                adaln_idx_t[s_c:e_c],
                                tags=cur_tags[s_c:e_c] if has_m_tags and cur_tags is not None else None,
                            )
                        else:
                            out_c = (
                                out[:, :, s_c:e_c, :]
                                .permute(0, 2, 1, 3)
                                .reshape(bsz_pp4, e_c - s_c, -1)
                                .to(out_dtype_pp4)
                            )
                            if has_fused_res:
                                to_out0.forward_residual_add(
                                    out_c,
                                    res_t[:, s_c:e_c, :],
                                    gate_msa_t,
                                    adaln_idx_t[s_c:e_c],
                                    tags=cur_tags[s_c:e_c] if has_m_tags and cur_tags is not None else None,
                                )
                                del out_c
                            else:
                                if has_m_tags:
                                    assert cur_tags is not None
                                    with active_token_tags_context(cur_tags[s_c:e_c]):
                                        y_c = to_out0(out_c)
                                else:
                                    y_c = to_out0(out_c)
                                del out_c
                                triton_residual_gate_add_inplace(
                                    res_t[:, s_c:e_c, :], y_c, gate_msa_t, adaln_idx_t[s_c:e_c]
                                )
                                del y_c
                    del out
                    return res_t
                out = out.permute(0, 2, 1, 3).flatten(2, 3).type_as(hidden_states)
                out = attn.to_out[0](out)
                out = attn.to_out[1](out)
                return out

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
            q = q.permute(0, 2, 1, 3).contiguous()
            k = k.permute(0, 2, 1, 3).contiguous()
            v = v.permute(0, 2, 1, 3).contiguous()
            k_mult = float(getattr(attn, "_foundry_sparge_keep_mult", 1.0))
            out = veda(q, k, v, token_tags=cur_tags, keep_ratio_mult=k_mult)
            del q, k, v
            out = out.permute(0, 2, 1, 3).flatten(2, 3).type_as(hidden_states)
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
            return out

    proc = _DynTagVEDAProcessor()
    cnt = 0
    mult = float(interior_keep_mult)
    for local_i, blk in enumerate(blocks):
        attn = getattr(blk, "attn", None)
        if attn is not None and hasattr(attn, "set_processor"):
            global_idx = int(block_start) + local_i
            attn._foundry_sparge_keep_mult = mult if (6 <= global_idx <= 41) else 1.0
            attn._foundry_supports_otf_norm1 = bool(use_fused)
            attn.set_processor(proc)
            cnt += 1
    return cnt


def partition_transformer_from_ring_archive(
    pipe_dit: LifecyclePipeline,
    manifest_path: Path,
    rank: int,
    world_size: int,
    *,
    device: Any,
    chunk_ffn_rows: int = 8192,
) -> PP4StageShard:
    """PROP-29 (Fix 29-3): Stream ONLY `[start:end)` INT8 blocks + owned stem/tail from `ring.bin` onto `device`."""
    from minimax_h3_foundry.models.lifecycle_pipeline import _RowChunkedFFNWrapper

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    num_layers = len(manifest.get("blocks", [])) or MINIMAX_H3_NUM_LAYERS
    start, end = compute_pp4_block_splits(num_layers, world_size)[rank]
    model = pipe_dit._load_transformer_from_disk_ring(
        manifest_path,
        block_swap_blocks=0,
        block_range=(start, end),
    )
    shard = partition_transformer_for_pp(model, rank=rank, world_size=world_size, device=device)
    del model
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Wire L2-resident chunked SwiGLU+B4+INT8 + residual-add onto all local shard blocks
    if chunk_ffn_rows > 0:
        for blk in shard.blocks:
            ff_mod = getattr(blk, "ff", None)
            if ff_mod is not None and not isinstance(ff_mod, _RowChunkedFFNWrapper):
                blk.ff = _RowChunkedFFNWrapper(ff_mod, chunk_m=chunk_ffn_rows)
    return shard


def _gpu0_stage3_async_consumer(
    enc_gpu: int,
    profile_dict: dict[str, Any],
    project_root_str: str,
    output_dir_str: str,
    task_queue: Any,
    result_queue: Any,
    prompts_for_stage1: list[str] | None = None,
    s1_done_queue: Any = None,
    s3_eta_shared: Any = None,
) -> None:
    """PROP-34A + PROP-53B (Fix 51-2): Unified spawned GPU 0 Stage-1→Stage-3 worker over CPU-tensor mp.Queues."""
    import traceback as _tb
    from concurrent.futures import ThreadPoolExecutor
    from minimax_h3_foundry.models.lifecycle_pipeline import (
        StreamingNVENCWriter,
        _decode_video_streaming_uint8,
        _mux_av_mp4,
        _write_audio_wav,
    )

    try:
        enforce_home_env(project_root=project_root_str)
        use_cuda = bool(torch is not None and torch.cuda.is_available())
        dev_str = f"cuda:{enc_gpu}" if use_cuda else "cpu"
        if use_cuda:
            torch.cuda.set_device(enc_gpu)
        cfg = DeployProfileConfig(**profile_dict)
        out_root = Path(output_dir_str)
        out_root.mkdir(parents=True, exist_ok=True)

        # PROP-53B (`Fix 51-2`): Execute Stage-1 encoding on GPU 0 concurrently while GPUs 1..4 load ring shards + VAE!
        if prompts_for_stage1 is not None and s1_done_queue is not None:
            pipe_enc = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=project_root_str,
                device=dev_str,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(enc_gpu)
                torch.cuda.synchronize(enc_gpu)
            t_s1_0 = time.perf_counter()
            conds = pipe_enc.encode_conditions_batch(prompts_for_stage1, backend_cfg=cfg.model)
            if use_cuda:
                torch.cuda.synchronize(enc_gpu)
                s1_peak_all = torch.cuda.max_memory_allocated(enc_gpu) / (1024.0 * 1024.0)
            else:
                s1_peak_all = 0.0
            s1_total = time.perf_counter() - t_s1_0
            payloads_cpu = [
                {
                    "prompt_embeds": c.prompt_embeds.cpu(),
                    "text_token_tags": c.text_token_tags.cpu(),
                }
                for c in conds
            ]
            s1_done_queue.put({"ok": True, "payloads": payloads_cpu, "s1_total": s1_total, "s1_peak": s1_peak_all})
            del pipe_enc, conds, payloads_cpu
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
                alloc_mib = torch.cuda.memory_allocated(enc_gpu) / (1024.0 * 1024.0)
                if alloc_mib >= 512.0:
                    raise RuntimeError(f"PROP-53B unload guard failed: GPU {enc_gpu} still holds {alloc_mib:.1f} MiB after Stage-1")
        # Override tile_batch_size=14 for full-24GB GPU 0 single-GPU decode speed (~9.4s warm!)
        p_s3 = json.loads(json.dumps(profile_dict))
        p_s3.setdefault("lifecycle", {})["vae_tile_batch_size"] = int(
            cfg.topology.get("enc_gpu_vae_tile_batch_size", 14)
        )
        p_s3["lifecycle"]["compile_video_vae_decoder"] = bool(cfg.lifecycle.get("compile_video_vae_decoder", True))
        pipe_vae = LifecyclePipeline.from_profile_dict(
            p_s3,
            project_root=project_root_str,
            device=dev_str,
            allow_synthetic_fallback=False,
            output_dir=out_root,
        )
        video_vae = pipe_vae._load_video_vae_only(None)
        if hasattr(video_vae, "enable_tiling"):
            video_vae.enable_tiling()
        v_dtype = next(video_vae.post_quant_conv.parameters()).dtype if hasattr(video_vae, "post_quant_conv") else torch.float16
        v_cfg = getattr(video_vae, "config", None)
        audio_vae = pipe_vae._load_audio_vae_only(None)
        if use_cuda:
            audio_vae = audio_vae.to(device=dev_str, dtype=torch.float32)
        a_cfg = getattr(audio_vae, "config", None)
        use_nvenc = bool(cfg.lifecycle.get("use_nvenc", True))
        use_fp16_acc = bool(cfg.lifecycle.get("vae_fp16_accumulation", True))
        dev = torch.device(dev_str)
        # PROP-38A: Hoist VAE normalization constants & create local single-GPU audio_stream (ZERO NCCL!)
        l_mean_t = (
            torch.tensor(v_cfg.latents_mean, device=dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
            if (v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None)
            else None
        )
        l_std_t = (
            torch.tensor(v_cfg.latents_std, device=dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
            if (v_cfg is not None and getattr(v_cfg, "latents_std", None) is not None)
            else None
        )
        a_mean_t = (
            torch.tensor(a_cfg.latents_mean, device=dev, dtype=torch.float32).view(1, -1, 1)
            if (a_cfg is not None and getattr(a_cfg, "latents_mean", None) is not None)
            else None
        )
        a_std_t = (
            torch.tensor(a_cfg.latents_std, device=dev, dtype=torch.float32).view(1, -1, 1)
            if (a_cfg is not None and getattr(a_cfg, "latents_std", None) is not None)
            else None
        )
        audio_stream = torch.cuda.Stream(device=dev) if use_cuda else None

        # Warm up torch.compile(video_vae.decoder) immediately while GPUs 1..4 run ticks 0..15!
        if use_cuda and bool(cfg.lifecycle.get("compile_video_vae_decoder", True)):
            try:
                t_clip = int(getattr(video_vae, "tokens_chunk_size", 4)) + int(getattr(video_vae, "token_overlap", 1))
                w_h = max(16, int(cfg.inference.get("short_edge", 768)) // 16)
                w_w = max(16, int(cfg.inference.get("max_pixels", 768 * 1344) // max(1, int(cfg.inference.get("short_edge", 768)))) // 16)
                prev_warm_acc = None
                if use_fp16_acc and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                    prev_warm_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                    torch.backends.cuda.matmul.allow_fp16_accumulation = True
                try:
                    with torch.no_grad():
                        dummy_z = torch.zeros((1, 24, t_clip, w_h, w_w), device=dev, dtype=v_dtype)
                        _ = video_vae._decode_clip(dummy_z)
                        del dummy_z
                finally:
                    if prev_warm_acc is not None:
                        torch.backends.cuda.matmul.allow_fp16_accumulation = prev_warm_acc
                torch.cuda.synchronize(enc_gpu)
            except Exception:
                pass

        decoded: list[dict[str, Any]] = []
        mux_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3_s3_mux")
        mux_futs: list[Any] = []

        def _finalize_av(a_t: torch.Tensor, a_p: Path, wr: Any, v_p: Path, m_p: Path) -> None:
            _write_audio_wav(a_t, a_p, sampling_rate=32000)
            wr.close()
            _mux_av_mp4(v_p, a_p, m_p)

        try:
            while True:
                item = task_queue.get()
                if item is None:
                    break
                job = item["job"]
                stem = str(job["prompt_id"])
                video_path = out_root / f"{stem}.mp4"
                audio_path = out_root / f"{stem}.wav"
                muxed_path = out_root / f"{stem}_av.mp4"
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(enc_gpu)
                    torch.cuda.synchronize(enc_gpu)
                t0 = time.perf_counter()
                if s3_eta_shared is not None:
                    # PROP-69C (Fix 69-6): Publish live start timestamp & in_flight=1 for exact 5-GPU minimax split!
                    s3_eta_shared[0] = t0
                    s3_eta_shared[2] = 1.0

                v_lat = item["v_lat_cpu"].to(device=dev, dtype=v_dtype, non_blocking=True)
                a_lat_cpu = item["a_lat_cpu"]
                with torch.no_grad():
                    if l_mean_t is not None and l_std_t is not None:
                        v_lat = v_lat * l_std_t + l_mean_t

                    # PROP-38A: Overlap FP32 Audio VAE (55 ms) on local GPU 0 stream concurrently with Video VAE!
                    if audio_stream is not None:
                        with torch.cuda.stream(audio_stream):
                            a_lat = a_lat_cpu.to(device=dev, dtype=torch.float32, non_blocking=True)
                            if a_mean_t is not None and a_std_t is not None:
                                a_lat = a_lat * a_std_t + a_mean_t
                            aud = audio_vae.decode(a_lat, return_dict=False)[0]
                            del a_lat
                    else:
                        a_lat = a_lat_cpu.to(device=dev, dtype=torch.float32)
                        if a_mean_t is not None and a_std_t is not None:
                            a_lat = a_lat * a_std_t + a_mean_t
                        aud = audio_vae.decode(a_lat, return_dict=False)[0]
                        del a_lat

                    prev_fp16_acc = None
                    if use_fp16_acc and use_cuda and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                        prev_fp16_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                        torch.backends.cuda.matmul.allow_fp16_accumulation = True
                    writer = StreamingNVENCWriter(
                        video_path,
                        fps=int(job["fps"]),
                        use_nvenc=use_nvenc,
                        gpu_index=enc_gpu if use_cuda else 0,
                    )
                    try:
                        _decode_video_streaming_uint8(video_vae, v_lat, chunk_callback=writer.push_chunk)
                    finally:
                        if prev_fp16_acc is not None:
                            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                    del v_lat

                    if audio_stream is not None:
                        audio_stream.synchronize()
                    audio_tensor = aud.float().permute(1, 0, 2).cpu()
                    del aud

                if use_cuda:
                    torch.cuda.synchronize(enc_gpu)
                    s3_peak = torch.cuda.max_memory_allocated(enc_gpu) / (1024.0 * 1024.0)
                else:
                    s3_peak = 0.0
                s3_time = time.perf_counter() - t0
                if s3_eta_shared is not None:
                    # Update EMA warm video decode time & mark idle until next item
                    prev_ema = float(s3_eta_shared[1])
                    s3_eta_shared[1] = s3_time if prev_ema <= 0.1 else (0.5 * prev_ema + 0.5 * s3_time)
                    s3_eta_shared[2] = 0.0
                mux_futs.append(mux_pool.submit(_finalize_av, audio_tensor, audio_path, writer, video_path, muxed_path))
                decoded.append({
                    "g_idx": int(item["g_idx"]),
                    "video_path": str(video_path),
                    "audio_path": str(audio_path),
                    "muxed_mp4_path": str(muxed_path),
                    "s3_time": s3_time,
                    "s3_peak": s3_peak,
                    "ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                })
            for fut in mux_futs:
                fut.result()
        finally:
            mux_pool.shutdown(wait=True)

        release_stage_memory({"video_vae": video_vae, "audio_vae": audio_vae}, ("video_vae", "audio_vae"), device=dev)
        result_queue.put({"ok": True, "items": decoded})
    except BaseException:
        err_tb = _tb.format_exc()
        if s1_done_queue is not None:
            try:
                s1_done_queue.put_nowait({"ok": False, "error": err_tb})
            except Exception:
                pass
        result_queue.put({"ok": False, "error": err_tb})


def _pp4_int8_ring_rank_worker(
    rank: int,
    world_size: int,
    master_port: int,
    placement_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    jobs: list[dict[str, Any]],
    microbatch_size: int,
    project_root_str: str,
    output_dir_str: str,
    result_queue: Any,
) -> None:
    """PROP-29 (Fix 29-1/2/3): Continuous inter-step PP4-INT8 ring pipelining + co-resident 4-GPU tile-parallel VAE."""
    from concurrent.futures import ThreadPoolExecutor
    from minimax_h3_foundry.distill.sparse_cache import SparseAndCacheConfig, active_sparge_keep_ratio_context
    from minimax_h3_foundry.models.lifecycle_pipeline import (
        compute_turbo8_3step_tail_sigmas,
        compute_turbo8_4step_tail_sigmas,
        compute_turbo8_5step_tail_sigmas,
        compute_turbo8_6step_tail_sigmas,
        decode_video_distributed_uint8,
    )

    enforce_home_env(project_root=project_root_str)
    dit_gpus: list[int] = list(placement_dict["dit_gpus"])
    enc_gpu: int = int(placement_dict["encoder_vae_gpu"])
    local_gpu = dit_gpus[rank]
    use_cuda = bool(torch is not None and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(local_gpu)

    pg_kwargs: dict[str, Any] = {}
    if use_cuda:
        pg_kwargs["device_id"] = torch.device(f"cuda:{local_gpu}")
    dist.init_process_group(
        backend="nccl" if use_cuda else "gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
        **pg_kwargs,
    )
    try:
        cfg = DeployProfileConfig(**profile_dict)
        out_root = Path(output_dir_str)
        out_root.mkdir(parents=True, exist_ok=True)
        local_dev = torch.device(f"cuda:{local_gpu}" if use_cuda else "cpu")
        n_jobs = len(jobs)

        # ---- Stage 1 & Unified GPU 0 Worker (`PROP-53B` / `Fix 51-2`) ----
        overlap_s3 = bool(cfg.topology.get("overlap_stage3_on_enc_gpu", False)) and n_jobs > world_size
        tail_drain_4gpu = overlap_s3 and bool(cfg.topology.get("tail_drain_on_dit_gpus", True))
        s1_times: list[float] = [0.0] * n_jobs
        s1_peaks: list[float] = [0.0] * n_jobs
        cond_payloads: list[Any] = [None] * n_jobs
        s3_task_q: Any = None
        s3_res_q: Any = None
        s1_done_q: Any = None
        s3_proc: Any = None
        s3_eta_shared: Any = None

        if overlap_s3:
            if rank == 0:
                s3_ctx = mp.get_context("spawn")
                s3_task_q = s3_ctx.Queue(maxsize=max(16, n_jobs))
                s3_res_q = s3_ctx.Queue()
                s1_done_q = s3_ctx.Queue(maxsize=2)
                # [last_start_ts, ema_vid_s, in_flight_flag] (PROP-69C Fix 69-6)
                s3_eta_shared = s3_ctx.Array("d", [0.0, 0.0, 0.0], lock=False)
                s3_proc = s3_ctx.Process(
                    target=_gpu0_stage3_async_consumer,
                    args=(
                        enc_gpu,
                        profile_dict,
                        project_root_str,
                        output_dir_str,
                        s3_task_q,
                        s3_res_q,
                        [j["prompt"] for j in jobs],
                        s1_done_q,
                        s3_eta_shared,
                    ),
                )
                s3_proc.start()
        else:
            if rank == 0:
                enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
                pipe_enc = LifecyclePipeline.from_profile_dict(
                    profile_dict,
                    project_root=project_root_str,
                    device=enc_dev,
                    allow_synthetic_fallback=False,
                    output_dir=out_root,
                )
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(enc_gpu)
                    torch.cuda.synchronize(enc_gpu)
                t0 = time.perf_counter()
                if s3_eta_shared is not None:
                    # PROP-69C (Fix 69-6): Publish live start timestamp & in_flight=1 for exact 5-GPU minimax split!
                    s3_eta_shared[0] = t0
                    s3_eta_shared[2] = 1.0
                conds = pipe_enc.encode_conditions_batch([j["prompt"] for j in jobs], backend_cfg=cfg.model)
                if use_cuda:
                    torch.cuda.synchronize(enc_gpu)
                    s1_peak_all = torch.cuda.max_memory_allocated(enc_gpu) / (1024.0 * 1024.0)
                else:
                    s1_peak_all = 0.0
                s1_total = time.perf_counter() - t0
                for idx, cond in enumerate(conds):
                    s1_peaks[idx] = s1_peak_all
                    s1_times[idx] = s1_total / max(1, n_jobs)
                    cond_payloads[idx] = {
                        "prompt_embeds": cond.prompt_embeds.cpu(),
                        "text_token_tags": cond.text_token_tags.cpu(),
                    }
                del pipe_enc, conds
                gc.collect()
                if use_cuda:
                    torch.cuda.empty_cache()

            dist.broadcast_object_list(cond_payloads, src=0)

        # ---- Persistent Load ONCE: Selective `ring.bin` shard (~5.1 GiB) + Co-Resident Compiled Video VAE (~4.51 GiB) ----
        pipe_dit = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root_str,
            device=local_dev,
            allow_synthetic_fallback=False,
            output_dir=out_root,
        )
        ring_manifest = pipe_dit._resolve_model_path(
            cfg.lifecycle.get("ring_archive_manifest") or cfg.model.get("ring_archive_manifest")
        )
        if ring_manifest is not None and ring_manifest.exists():
            shard = partition_transformer_from_ring_archive(
                pipe_dit,
                ring_manifest,
                rank=rank,
                world_size=world_size,
                device=local_dev,
                chunk_ffn_rows=int(cfg.lifecycle.get("chunked_ffn_rows", 8192)),
            )
        else:
            pipe_cpu = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=project_root_str,
                device="cpu",
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            cpu_model = pipe_cpu._load_transformer_from_cfg(cfg.model)
            shard = partition_transformer_for_pp(cpu_model, rank=rank, world_size=world_size, device=local_dev)
            del cpu_model, pipe_cpu
            gc.collect()

        # Wire SpargeSage-H3 + fused Triton QKV+QKNorm+RoPE onto local shard blocks
        tags_box: list[torch.Tensor | None] = [None]
        attn_backend = str(cfg.acceleration.get("attention_backend", "sparge_sage"))
        sparge_keep = float(cfg.acceleration.get("sparge_keep_ratio", 0.35))
        sparge_step0 = float(cfg.acceleration.get("sparge_step0_keep_ratio", 0.65))
        sparse_cfg = SparseAndCacheConfig(
            attention_backend=attn_backend,
            num_inference_steps=int(jobs[0]["steps"]),
            sparge_keep_ratio=sparge_keep,
            sparge_step0_keep_ratio=sparge_step0,
            sparge_local_band_blocks=int(cfg.acceleration.get("sparge_local_band_blocks", 4)),
            sparge_pin_temporal_neighbors=bool(cfg.acceleration.get("sparge_pin_temporal_neighbors", True)),
        )
        # Set rows_per_frame for standard 768x1344 canvas (updated per wave if canvas changes)
        sparse_cfg.sparge_rows_per_frame = (int(jobs[0]["height"]) // 32) * (int(jobs[0]["width"]) // 32)
        if attn_backend in ("veda_modality_aware", "sageattn2", "sparge_sage"):
            _install_dynamic_tag_veda_on_blocks(
                shard.blocks,
                sparse_cfg,
                tags_box,
                fused_qkv_qknorm_rope=bool(cfg.acceleration.get("fused_qkv_qknorm_rope", True)),
                block_start=int(shard.block_start),
                interior_keep_mult=float(cfg.acceleration.get("sparge_interior_keep_mult", 1.0)),
            )

        # PROP-34A + PROP-38-HYBRID + PROP-53B: Unified GPU 0 worker already spawned above when `overlap_s3` is True!

        # Co-resident FP16-Accum Video VAE on GPU 1..4 (~4.51 GiB):
        # - Non-overlap mode: compiled 4-GPU VAE decodes all prompts
        # - PROP-38-HYBRID (`tail_drain_4gpu`): eager (0s compile!) 4-GPU VAE drains ONLY queued tail prompts at 3.4 s/vid!
        video_vae = None
        v_dtype = torch.float16
        v_cfg = None
        audio_vae = None
        if (not overlap_s3) or tail_drain_4gpu:
            if tail_drain_4gpu:
                p_tail = json.loads(json.dumps(profile_dict))
                # PROP-41C (Fix 41-3): Compile 4-GPU tail-drain VAE with mode="default" (cached via TORCHINDUCTOR_CACHE_DIR!)
                compile_tail = bool(cfg.topology.get("compile_tail_drain_vae", False))
                use_dp_tail_cfg = bool(cfg.topology.get("dp_tail_drain", False)) and (world_size > 1)
                p_tail.setdefault("lifecycle", {})["compile_video_vae_decoder"] = compile_tail
                # PROP-51A (Fix 51-1): Use tile_bsz=14 on 4-GPU DP tail-drain (~11.7 GiB <= 23.5 GiB) for ~9.3s waves!
                p_tail["lifecycle"]["vae_tile_batch_size"] = int(
                    cfg.topology.get("dp_tail_vae_tile_batch_size", 14 if use_dp_tail_cfg else 7)
                )
                pipe_tail = LifecyclePipeline.from_profile_dict(
                    p_tail,
                    project_root=project_root_str,
                    device=local_dev,
                    allow_synthetic_fallback=False,
                    output_dir=out_root,
                )
                video_vae = pipe_tail._load_video_vae_only(None)
                audio_vae = pipe_tail._load_audio_vae_only(None) if (rank == 0 or use_dp_tail_cfg) else None
                del pipe_tail
            else:
                video_vae = pipe_dit._load_video_vae_only(None)
                audio_vae = pipe_dit._load_audio_vae_only(None) if rank == 0 else None
                if audio_vae is not None and use_cuda:
                    audio_vae = audio_vae.to(device=f"cuda:{enc_gpu}", dtype=torch.float32)
            if hasattr(video_vae, "enable_tiling"):
                video_vae.enable_tiling()
            v_dtype = next(video_vae.post_quant_conv.parameters()).dtype if hasattr(video_vae, "post_quant_conv") else torch.float16
            v_cfg = getattr(video_vae, "config", None)
            # Pre-warm compiled 4-GPU tail-drain VAE before S2 timer starts (hits Inductor cache in ~1s!)
            if tail_drain_4gpu and bool(cfg.topology.get("compile_tail_drain_vae", False)) and use_cuda:
                with torch.no_grad():
                    _warm_z = torch.zeros((1, 24, 5, 48, 84), device=local_dev, dtype=v_dtype)
                    if bool(cfg.topology.get("dp_tail_drain", False)) and (world_size > 1):
                        from minimax_h3_foundry.models.lifecycle_pipeline import _decode_video_streaming_uint8

                        _ = _decode_video_streaming_uint8(video_vae, _warm_z)
                        # PROP-62A (Fix 62-1): ALSO pre-warm tile_bsz=7 for hybrid (DP+TP) tail-drain so tp_items hits 0s compile!
                        _ = decode_video_distributed_uint8(
                            video_vae, _warm_z, dist.group.WORLD, rank, world_size, tile_batch_size=7
                        )
                    else:
                        _ = decode_video_distributed_uint8(
                            video_vae, _warm_z, dist.group.WORLD, rank, world_size, tile_batch_size=7
                        )
                    del _warm_z
                torch.cuda.synchronize(local_gpu)

        # Optional PROP-30B silence anchor + PROP-43 (`Ada-mu_sil`) adaptive boost
        mu_sil_dev: torch.Tensor | None = None
        sil_path = pipe_dit._resolve_model_path(cfg.acceleration.get("audio_silence_anchor_path"))
        if sil_path is not None and sil_path.exists():
            raw_sil = torch.load(str(sil_path), map_location="cpu", weights_only=True)
            vec = raw_sil["mu_sil"] if isinstance(raw_sil, dict) else raw_sil
            mu_sil_dev = vec.to(device=local_dev, dtype=torch.float32).view(1, 1, -1)
        audio_gains = tuple(float(g) for g in (cfg.acceleration.get("audio_velocity_gain_schedule") or ()))
        audio_ada_cfg = dict(cfg.acceleration["audio_adaptive_sil_boost"]) if cfg.acceleration.get("audio_adaptive_sil_boost") else None
        audio_floor_cfg = dict(cfg.acceleration["audio_post_euler_floor"]) if cfg.acceleration.get("audio_post_euler_floor") else None

        # Resolve schedule once
        steps = int(jobs[0]["steps"])
        v_shift = float(cfg.inference.get("video_shift", 12.0))
        a_shift = float(cfg.inference.get("audio_shift", 3.0))
        preset = str(cfg.inference.get("schedule_preset", "default")).strip().lower()
        vid_ref_t_text = None
        is_asymmetric_logm = False
        full_steps = steps
        if preset == "turbo8_6step_tail":
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_6step_tail_sigmas(v_shift, a_shift)
        elif preset == "turbo8_5step_tail":
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_5step_tail_sigmas(v_shift, a_shift)
        elif preset in ("turbo8_4step_tail", "turbo8_4step_tail_a", "turbo8_4step_tail_b"):
            t4v = "b" if preset.endswith("_b") else "a"
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_4step_tail_sigmas(v_shift, a_shift, variant=t4v)
        elif preset == "turbo8_3step_tail":
            vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps = compute_turbo8_3step_tail_sigmas(v_shift, a_shift)
            vid_ref_t_text = None
        elif preset in ("turbo8_2v4a", "turbo8_2v4a_k5", "turbo8_2v4a_k6", "turbo8_2v3a", "turbo8_3v4a"):
            from minimax_h3_foundry.models.lifecycle_pipeline import (
                compute_turbo8_2v3a_sigmas,
                compute_turbo8_2v4a_sigmas,
                compute_turbo8_3v4a_sigmas,
            )

            if preset == "turbo8_2v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_t_text = compute_turbo8_2v4a_sigmas(v_shift, a_shift, v_mid_idx=4)
            elif preset == "turbo8_2v4a_k5":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_t_text = compute_turbo8_2v4a_sigmas(v_shift, a_shift, v_mid_idx=5)
            elif preset == "turbo8_2v4a_k6":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_t_text = compute_turbo8_2v4a_sigmas(v_shift, a_shift, v_mid_idx=6)
            elif preset == "turbo8_3v4a":
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_t_text = compute_turbo8_3v4a_sigmas(v_shift, a_shift)
            else:
                vid_sigmas, vid_timesteps, aud_sigmas, aud_timesteps, vid_ref_t_text = compute_turbo8_2v3a_sigmas(v_shift, a_shift)
        else:
            vid_sigmas, vid_timesteps = compute_shifted_sigmas(steps, v_shift)
            aud_sigmas, aud_timesteps = compute_shifted_sigmas(steps, a_shift)
            vid_ref_t_text = None

        tile_bsz_dist = max(1, int(cfg.lifecycle.get("vae_tile_batch_size", 0)) or (28 // world_size))
        use_nvenc = bool(cfg.lifecycle.get("use_nvenc", True))
        use_fp16_acc = bool(cfg.lifecycle.get("vae_fp16_accumulation", True))

        results: list[dict[str, Any]] = []
        if overlap_s3:
            # PROP-34A (Fix 34-1) + PROP-53B: Collect overlapped GPU 0 Stage-1 conditions (already ~95% hidden behind shard+VAE load!)
            mb_states: list[dict[str, Any]] = []
            all_static_payload: list[Any] = [None]
            if rank == 0:
                assert s1_done_q is not None
                t_s1_wait0 = time.perf_counter()
                s1_msg = s1_done_q.get()
                s1_exposed_tot = time.perf_counter() - t_s1_wait0
                if not s1_msg.get("ok", False):
                    raise RuntimeError(f"GPU {enc_gpu} Stage-1 worker failed: {s1_msg.get('error')}")
                cond_payloads = s1_msg["payloads"]
                s1_peak_all = float(s1_msg["s1_peak"])
                for idx in range(n_jobs):
                    s1_peaks[idx] = s1_peak_all
                    s1_times[idx] = s1_exposed_tot / max(1, n_jobs)
                if shard.context_embedder is not None:
                    shard.context_embedder.to(local_dev)
                if shard.token_refiner is not None:
                    shard.token_refiner.to(local_dev)
                with torch.no_grad():
                    for job, c_obj in zip(jobs, cond_payloads):
                        aligned_f = int(job["aligned_num_frames"])
                        height, width = int(job["height"]), int(job["width"])
                        fps = int(job["fps"])
                        n_vid_lat = video_latent_num_frames(aligned_f)
                        n_aud_lat = audio_latent_num_frames(aligned_f, fps, int(cfg.inference.get("audio_latents_per_second", 40)))
                        lh, lw = height // 16, width // 16
                        n_aud_rows = n_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
                        n_vid_rows = n_vid_lat * (lh // 2) * (lw // 2)
                        layout = build_packed_sequence_layout(
                            c_obj["text_token_tags"],
                            num_latent_frames=n_vid_lat,
                            latent_height=lh,
                            latent_width=lw,
                            num_audio_latents=n_aud_lat,
                            device=local_dev,
                        )
                        p_emb = c_obj["prompt_embeds"].to(device=local_dev, dtype=_param_dtype(shard.context_embedder, torch.bfloat16))
                        ref_txt = shard.token_refiner(shard.context_embedder(p_emb))
                        rope_cos, rope_sin = shard.rope(layout["position_ids"])

                        gen = torch.Generator(device="cpu").manual_seed(int(job["seed"]))
                        v_lat = torch.randn((1, 24, n_vid_lat, lh, lw), generator=gen, dtype=torch.float32).to(local_dev)
                        a_lat = torch.randn((MINIMAX_H3_AUDIO_CHANNELS, 32, n_aud_lat), generator=gen, dtype=torch.float32).to(local_dev)
                        v_rows = (
                            v_lat.reshape(1, 24, n_vid_lat, 1, lh // 2, 2, lw // 2, 2)
                            .permute(0, 2, 4, 6, 1, 3, 5, 7)
                            .reshape(1, n_vid_rows, 96)
                        )
                        a_rows = a_lat.permute(0, 2, 1).reshape(1, n_aud_rows, 32)
                        mb_states.append({
                            "v_rows": v_rows,
                            "a_rows": a_rows,
                            "refined_text": ref_txt,
                            "txt_idx": layout["text_indices"],
                            "aud_idx": layout["audio_indices"],
                            "vid_idx": layout["video_indices"],
                            "tags": layout["token_tags"],
                            "rope": (rope_cos, rope_sin),
                            "seq_len": int(layout["position_ids"].shape[0]),
                            "n_vid_lat": n_vid_lat,
                            "n_aud_lat": n_aud_lat,
                            "n_vid_rows": n_vid_rows,
                            "n_aud_rows": n_aud_rows,
                            "lh": lh,
                            "lw": lw,
                        })
                if shard.token_refiner is not None:
                    shard.token_refiner.to("cpu")
                if use_cuda:
                    torch.cuda.empty_cache()
                all_static_payload[0] = [
                    {
                        "seq_len": mb["seq_len"],
                        "n_vid_rows": mb["n_vid_rows"],
                        "n_aud_rows": mb["n_aud_rows"],
                        "aud_idx": mb["aud_idx"].cpu(),
                        "vid_idx": mb["vid_idx"].cpu(),
                        "tags": mb["tags"].cpu(),
                        "rope_cos": mb["rope"][0].cpu(),
                        "rope_sin": mb["rope"][1].cpu(),
                        "n_vid_lat": mb["n_vid_lat"],
                        "lh": mb["lh"],
                        "lw": mb["lw"],
                    }
                    for mb in mb_states
                ]

            dist.broadcast_object_list(all_static_payload, src=0)
            static_mb = [
                {
                    "seq_len": int(s["seq_len"]),
                    "n_vid_rows": int(s["n_vid_rows"]),
                    "n_aud_rows": int(s["n_aud_rows"]),
                    "aud_idx": s["aud_idx"].to(local_dev),
                    "vid_idx": s["vid_idx"].to(local_dev),
                    "tags": s["tags"].to(local_dev),
                    "rope": (s["rope_cos"].to(local_dev), s["rope_sin"].to(local_dev)),
                    "n_vid_lat": int(s["n_vid_lat"]),
                    "lh": int(s["lh"]),
                    "lw": int(s["lw"]),
                }
                for s in all_static_payload[0]
            ]
            step_meta: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
            for s_i in range(steps):
                t_v_f = float(vid_timesteps[s_i].item())
                t_a_f = float(aud_timesteps[s_i].item())
                per_m = []
                for m in range(n_jobs):
                    sm = static_mb[m]
                    row_t = torch.full((sm["seq_len"],), t_v_f, dtype=torch.float32, device=local_dev)
                    row_t[sm["aud_idx"]] = t_a_f
                    unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)
                    adaln_idx = t_idx * 3 + sm["tags"]
                    per_m.append((unique_t, t_idx, adaln_idx))
                step_meta.append(per_m)

            is_asymmetric_logm = preset in ("turbo8_2v4a", "turbo8_2v4a_k5", "turbo8_2v4a_k6", "turbo8_2v3a", "turbo8_3v4a")
            full_steps = 3 if preset == "turbo8_3v4a" else (2 if is_asymmetric_logm else steps)
            sparge_step_sched_pp4 = tuple(float(x) for x in (cfg.acceleration.get("sparge_step_schedule") or ()))
            logm_cfg_pp4 = dict(cfg.acceleration.get("logm_kv") or {})
            logm_text_t_mode_pp4 = str(logm_cfg_pp4.get("text_t_mode", "audio"))
            local_logm_caches: dict[int, Any] = {}
            pending_ao_prompts: list[int] = []

            # PROP-58A (Fix 58-2) + PROP-60 (Fix 60-2): Merged final-wave zero-bubble ring schedule!
            # For any N >= world_size with rem = N % world_size > 0, merges the last (world_size + rem) prompts
            # into one wave (gap = world_size + rem > world_size), achieving theoretical minimum
            # `num_ticks = full_steps * N + world_size - 1` (e.g., 65->63 for N=30 2V, 97->93 for N=30 3V!).
            ring_u_list: list[tuple[int, int] | None] = []
            if n_jobs <= world_size:
                for si_u in range(full_steps):
                    for slot_u in range(world_size):
                        ring_u_list.append((si_u, slot_u) if slot_u < n_jobs else None)
                while ring_u_list and ring_u_list[-1] is None:
                    ring_u_list.pop()
            else:
                rem_u = n_jobs % world_size
                if rem_u == 0:
                    wave_groups = [list(range(g_u * world_size, (g_u + 1) * world_size)) for g_u in range(n_jobs // world_size)]
                else:
                    n_full_g = (n_jobs // world_size) - 1
                    wave_groups = [list(range(g_u * world_size, (g_u + 1) * world_size)) for g_u in range(n_full_g)]
                    wave_groups.append(list(range(n_full_g * world_size, n_jobs)))
                for grp_u in wave_groups:
                    for si_u in range(full_steps):
                        for p_u in grp_u:
                            ring_u_list.append((si_u, p_u))
            num_ticks = len(ring_u_list) + world_size - 1

            def _item_at_cont(tau_val: int, r_val: int) -> tuple[int, int] | None:
                u = tau_val - r_val
                if 0 <= u < len(ring_u_list):
                    return ring_u_list[u]
                return None

            if use_cuda:
                torch.cuda.set_device(local_gpu)
            dist.barrier()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(local_gpu)
                torch.cuda.synchronize(local_gpu)
            t_s2_0 = time.perf_counter()
            if rank == 0:
                print(
                    f"[PP4-RING-OVERLAP] Continuous Wave-{world_size} Refill Ring: N={n_jobs}, "
                    f"{steps} steps, {num_ticks} ticks (async GPU {enc_gpu} Stage-3)",
                    flush=True,
                )

            d_hidden = 5376
            h_cur: torch.Tensor | None = None
            with torch.no_grad():
                for tau in range(num_ticks):
                    cur_item = _item_at_cont(tau, rank)
                    h_out: torch.Tensor | None = None
                    v_pred_out: torch.Tensor | None = None
                    a_pred_out: torch.Tensor | None = None

                    if cur_item is not None:
                        s_i, m_i = cur_item
                        sm = static_mb[m_i]
                        unique_t, t_idx, adaln_idx = step_meta[s_i][m_i]
                        tags_box[0] = sm["tags"]
                        if sparge_step_sched_pp4 and s_i < len(sparge_step_sched_pp4):
                            step_keep = float(sparge_step_sched_pp4[s_i])
                        else:
                            step_keep = sparge_step0 if s_i == 0 else sparge_keep
                        with active_sparge_keep_ratio_context(step_keep):
                            if rank == 0:
                                mb = mb_states[m_i]
                                v_emb = shard.proj_in(mb["v_rows"].to(_param_dtype(shard.proj_in, torch.bfloat16)))
                                a_emb = shard.audio_proj_in(mb["a_rows"].to(_param_dtype(shard.audio_proj_in, torch.bfloat16)))
                                r_txt = mb["refined_text"]
                                packed = r_txt.new_zeros((r_txt.shape[0], sm["seq_len"], r_txt.shape[-1]))
                                packed = packed.index_copy(1, mb["txt_idx"], r_txt)
                                packed = packed.index_copy(1, mb["vid_idx"], v_emb.to(r_txt.dtype))
                                packed = packed.index_copy(1, mb["aud_idx"], a_emb.to(r_txt.dtype))
                                temb_in = shard.time_proj(unique_t)
                                if hasattr(shard.time_embedder, "capture_timestep"):
                                    shard.time_embedder.capture_timestep(unique_t)
                                temb = shard.time_embedder(temb_in.to(_param_dtype(shard.time_embedder, torch.float32)))
                                h_in = packed
                            else:
                                assert h_cur is not None
                                h_in = h_cur
                                h_cur = None
                                temb = unique_t

                            cap_logm_now = bool(is_asymmetric_logm and s_i == full_steps - 1)
                            if cap_logm_now:
                                from minimax_h3_foundry.models.lifecycle_pipeline import LogMKVCache

                                lc_m = LogMKVCache(
                                    t_frames=int(sm["n_vid_lat"]),
                                    h_p=int(sm["lh"]) // 2,
                                    w_p=int(sm["lw"]) // 2,
                                    target_ph=int(logm_cfg_pp4.get("target_ph", 6)),
                                    target_pw=int(logm_cfg_pp4.get("target_pw", 7)),
                                    storage_dtype=str(logm_cfg_pp4.get("storage_dtype", "int8")),
                                    offload_cpu=False,
                                    use_logm_bias=bool(logm_cfg_pp4.get("use_logm_bias", True)),
                                )
                                local_logm_caches[m_i] = lc_m
                                for b_i, blk_c in enumerate(shard.blocks):
                                    blk_c.attn._foundry_logm_kv_capture = (lc_m, b_i)
                            try:
                                h_mid = pp4_run_local_blocks(
                                    shard,
                                    hidden_states=h_in,
                                    temb=temb,
                                    adaln_indices=adaln_idx,
                                    rotary_emb=sm["rope"],
                                    timestep=unique_t,
                                    token_tags=sm["tags"],
                                )
                            finally:
                                if cap_logm_now:
                                    for blk_c in shard.blocks:
                                        blk_c.attn._foundry_logm_kv_capture = None
                            del h_in
                            if rank < world_size - 1:
                                h_out = h_mid.to(torch.bfloat16).contiguous()
                            else:
                                vp, ap = pp4_run_tail(
                                    shard,
                                    hidden_states=h_mid,
                                    temb=temb,
                                    timestep_indices=t_idx,
                                    timestep=unique_t,
                                    video_indices=sm["vid_idx"],
                                    audio_indices=sm["aud_idx"],
                                    token_tags=sm["tags"],
                                )
                                v_pred_out = vp.to(torch.float32).contiguous()
                                a_pred_out = ap.to(torch.float32).contiguous()
                            del h_mid

                    ops: list[Any] = []
                    h_next_buf: torch.Tensor | None = None
                    v_recv_buf: torch.Tensor | None = None
                    a_recv_buf: torch.Tensor | None = None
                    done_item = _item_at_cont(tau, world_size - 1) if rank == 0 else None
                    next_item = _item_at_cont(tau + 1, rank) if rank > 0 else None

                    if rank < world_size - 1 and h_out is not None:
                        ops.append(dist.P2POp(dist.isend, h_out, rank + 1))
                    if rank > 0 and next_item is not None:
                        _, m_next = next_item
                        h_next_buf = torch.empty((1, static_mb[m_next]["seq_len"], d_hidden), dtype=torch.bfloat16, device=local_dev)
                        ops.append(dist.P2POp(dist.irecv, h_next_buf, rank - 1))
                    if world_size > 1:
                        if rank == world_size - 1 and v_pred_out is not None and a_pred_out is not None:
                            ops.append(dist.P2POp(dist.isend, v_pred_out, 0))
                            ops.append(dist.P2POp(dist.isend, a_pred_out, 0))
                        if rank == 0 and done_item is not None:
                            _, m_done = done_item
                            v_recv_buf = torch.empty((1, static_mb[m_done]["n_vid_rows"], 96), dtype=torch.float32, device=local_dev)
                            a_recv_buf = torch.empty((1, static_mb[m_done]["n_aud_rows"], 32), dtype=torch.float32, device=local_dev)
                            ops.append(dist.P2POp(dist.irecv, v_recv_buf, world_size - 1))
                            ops.append(dist.P2POp(dist.irecv, a_recv_buf, world_size - 1))

                    if ops:
                        reqs = dist.batch_isend_irecv(ops)
                        for rq in reqs:
                            rq.wait()

                    h_cur = h_next_buf
                    del h_out, v_pred_out, a_pred_out

                    if rank == 0 and done_item is not None:
                        s_done, m_done = done_item
                        assert v_recv_buf is not None and a_recv_buf is not None
                        dt_v = float(vid_sigmas[s_done].item() - vid_sigmas[s_done + 1].item())
                        dt_a = float(aud_sigmas[s_done].item() - aud_sigmas[s_done + 1].item())
                        mb_d = mb_states[m_done]
                        mb_d["v_rows"] = mb_d["v_rows"] + dt_v * v_recv_buf
                        a_v = a_recv_buf
                        if (audio_gains and s_done < len(audio_gains)) or audio_ada_cfg:
                            from minimax_h3_foundry.models.lifecycle_pipeline import apply_adaptive_silence_repulsion

                            gamma_i = float(audio_gains[s_done]) if (audio_gains and s_done < len(audio_gains)) else 1.0
                            a_v = apply_adaptive_silence_repulsion(
                                a_v,
                                mb_d["a_rows"],
                                float(aud_sigmas[s_done].item()),
                                gamma_i,
                                mu_sil_dev,
                                s_done,
                                adaptive_cfg=audio_ada_cfg,
                            )
                        mb_d["a_rows"] = mb_d["a_rows"] + dt_a * a_v
                        if s_done == steps - 1 and audio_floor_cfg and mu_sil_dev is not None:
                            from minimax_h3_foundry.models.lifecycle_pipeline import apply_post_euler_silence_floor

                            mb_d["a_rows"] = apply_post_euler_silence_floor(mb_d["a_rows"], mu_sil_dev, audio_floor_cfg)
                        del v_recv_buf, a_recv_buf

                    # PROP-49 + PROP-53A: Wave-Packed (`bs=W`) Audio-Only `LogM-KV` micro-steps (`4x` fewer weight reads & W4P2 unpacks!)
                    done_item_all = _item_at_cont(tau, world_size - 1)
                    if is_asymmetric_logm and done_item_all is not None and done_item_all[0] == full_steps - 1:
                        pending_ao_prompts.append(int(done_item_all[1]))

                    flush_ao_wave = bool(
                        is_asymmetric_logm
                        and pending_ao_prompts
                        and (len(pending_ao_prompts) >= world_size or tau == num_ticks - 1)
                    )
                    if flush_ao_wave:
                        ao_batch = list(pending_ao_prompts)
                        pending_ao_prompts.clear()
                        # PROP-58A (Fix 58-1): Split into 2 pipelined sub-waves with step_stride=max(world_size, n_sub)
                        # and grouped batch_isend_irecv so GPUs 1..4 overlap Audio-Only LogM-KV steps!
                        if len(ao_batch) >= 2 and world_size > 1:
                            mid_ao = (len(ao_batch) + 1) // 2
                            sub_batches = [ao_batch[:mid_ao], ao_batch[mid_ao:]]
                        else:
                            sub_batches = [ao_batch]

                        sub_meta_list: list[dict[str, Any]] = []
                        all_lc_flush: list[Any] = []
                        for sub_b in sub_batches:
                            lc_sub = [local_logm_caches.pop(m_ao) for m_ao in sub_b]
                            all_lc_flush.extend(lc_sub)
                            ta_lens_s: list[int] = []
                            aud_lens_s: list[int] = []
                            ta_tags_parts_s: list[torch.Tensor] = []
                            rope_cos_parts_s: list[torch.Tensor] = []
                            rope_sin_parts_s: list[torch.Tensor] = []
                            aud_in_cat_parts_s: list[torch.Tensor] = []
                            per_m_ta_meta_s: list[tuple[int, int, torch.Tensor, torch.Tensor]] = []
                            cat_off_s = 0
                            for m_ao in sub_b:
                                sm_ao = static_mb[m_ao]
                                ta_idx_m = torch.nonzero(sm_ao["tags"] != 0, as_tuple=False).flatten()
                                ta_tags_m = sm_ao["tags"][ta_idx_m]
                                ta_len_m = int(ta_idx_m.numel())
                                ta_lookup_m = torch.full((sm_ao["seq_len"],), -1, dtype=torch.long, device=local_dev)
                                ta_lookup_m[ta_idx_m] = torch.arange(ta_len_m, device=local_dev)
                                aud_in_m = ta_lookup_m[sm_ao["aud_idx"]]
                                ta_lens_s.append(ta_len_m)
                                aud_lens_s.append(int(sm_ao["n_aud_rows"]))
                                ta_tags_parts_s.append(ta_tags_m)
                                rope_cos_parts_s.append(sm_ao["rope"][0][ta_idx_m])
                                rope_sin_parts_s.append(sm_ao["rope"][1][ta_idx_m])
                                aud_in_cat_parts_s.append(aud_in_m + cat_off_s)
                                per_m_ta_meta_s.append((m_ao, ta_len_m, ta_lookup_m, aud_in_m))
                                cat_off_s += ta_len_m
                            sub_meta_list.append({
                                "ao_batch": sub_b,
                                "lc_list": lc_sub,
                                "ta_lens": ta_lens_s,
                                "aud_lens": aud_lens_s,
                                "tot_ta_len": cat_off_s,
                                "tot_aud_rows": sum(aud_lens_s),
                                "ta_tags_cat": torch.cat(ta_tags_parts_s, dim=0),
                                "ta_rope_cat": (torch.cat(rope_cos_parts_s, dim=0), torch.cat(rope_sin_parts_s, dim=0)),
                                "aud_in_cat": torch.cat(aud_in_cat_parts_s, dim=0),
                                "per_m_ta_meta": per_m_ta_meta_s,
                            })

                        n_sub = len(sub_meta_list)
                        k_ao = steps - full_steps
                        step_stride_ao = max(world_size, n_sub)
                        ao_ticks = (k_ao - 1) * step_stride_ao + (n_sub - 1) + world_size

                        def _ao_item_at(t_val: int, r_val: int) -> tuple[int, int] | None:
                            u_ao = t_val - r_val
                            if u_ao < 0:
                                return None
                            s_off = u_ao // step_stride_ao
                            sub_i = u_ao % step_stride_ao
                            if 0 <= s_off < k_ao and 0 <= sub_i < n_sub:
                                return full_steps + s_off, sub_i
                            return None

                        h_ao_cur: torch.Tensor | None = None
                        for t_ao in range(ao_ticks):
                            cur_ao = _ao_item_at(t_ao, rank)
                            h_ao_out: torch.Tensor | None = None
                            a_pred_out_ao: torch.Tensor | None = None

                            if cur_ao is not None:
                                s_ao, sub_i = cur_ao
                                sb = sub_meta_list[sub_i]
                                t_a_ao = float(aud_timesteps[s_ao].item())
                                t_txt_ao = (
                                    float(vid_ref_t_text[s_ao].item())
                                    if (logm_text_t_mode_pp4 == "vid_ref" and vid_ref_t_text is not None)
                                    else t_a_ao
                                )
                                row_t_cat = torch.full((sb["tot_ta_len"],), t_txt_ao, dtype=torch.float32, device=local_dev)
                                row_t_cat[sb["aud_in_cat"]] = t_a_ao
                                uniq_t_ao, tidx_cat = torch.unique(row_t_cat, sorted=True, return_inverse=True)
                                adaln_cat = tidx_cat * 3 + sb["ta_tags_cat"]
                                tags_box[0] = sb["ta_tags_cat"]

                                if rank == 0:
                                    h_parts: list[torch.Tensor] = []
                                    a_in_dt = _param_dtype(shard.audio_proj_in, torch.bfloat16)
                                    for m_ao, ta_len_m, ta_lookup_m, aud_in_m in sb["per_m_ta_meta"]:
                                        mb_ao = mb_states[m_ao]
                                        r_txt_ao = mb_ao["refined_text"]
                                        a_emb_ao = shard.audio_proj_in(mb_ao["a_rows"].to(a_in_dt))
                                        h_m = r_txt_ao.new_zeros((r_txt_ao.shape[0], ta_len_m, r_txt_ao.shape[-1]))
                                        h_m = h_m.index_copy(1, ta_lookup_m[mb_ao["txt_idx"]], r_txt_ao)
                                        h_m = h_m.index_copy(1, aud_in_m, a_emb_ao.to(r_txt_ao.dtype))
                                        h_parts.append(h_m)
                                    h_ao_in = torch.cat(h_parts, dim=1) if len(h_parts) > 1 else h_parts[0]
                                    temb_ao_in = shard.time_proj(uniq_t_ao)
                                    if hasattr(shard.time_embedder, "capture_timestep"):
                                        shard.time_embedder.capture_timestep(uniq_t_ao)
                                    temb_ao = shard.time_embedder(temb_ao_in.to(_param_dtype(shard.time_embedder, torch.float32)))
                                else:
                                    assert h_ao_cur is not None
                                    h_ao_in = h_ao_cur
                                    h_ao_cur = None
                                    temb_ao = uniq_t_ao

                                for b_i, blk_r in enumerate(shard.blocks):
                                    blk_r.attn._foundry_logm_kv_read = (sb["lc_list"], b_i, sb["ta_tags_cat"], sb["ta_lens"])
                                try:
                                    h_ao_mid = pp4_run_local_blocks(
                                        shard,
                                        hidden_states=h_ao_in,
                                        temb=temb_ao,
                                        adaln_indices=adaln_cat,
                                        rotary_emb=sb["ta_rope_cat"],
                                        timestep=uniq_t_ao,
                                        token_tags=sb["ta_tags_cat"],
                                    )
                                finally:
                                    for blk_r in shard.blocks:
                                        blk_r.attn._foundry_logm_kv_read = None
                                del h_ao_in

                                if rank < world_size - 1:
                                    h_ao_out = h_ao_mid.to(torch.bfloat16).contiguous()
                                else:
                                    assert shard.norm_out is not None and shard.audio_proj_out is not None
                                    if hasattr(shard.norm_out, "capture_timestep"):
                                        shard.norm_out.capture_timestep(uniq_t_ao)
                                    h_ao_n = shard.norm_out(h_ao_mid, temb_ao, tidx_cat).to(_param_dtype(shard.audio_proj_out, torch.bfloat16))
                                    a_pred_out_ao = shard.audio_proj_out(h_ao_n).index_select(1, sb["aud_in_cat"]).to(torch.float32).contiguous()
                                del h_ao_mid

                            ao_ops: list[Any] = []
                            h_ao_next: torch.Tensor | None = None
                            a_pred_recv_ao: torch.Tensor | None = None
                            done_ao = _ao_item_at(t_ao, world_size - 1) if rank == 0 else None
                            next_ao = _ao_item_at(t_ao + 1, rank) if rank > 0 else None

                            if rank < world_size - 1 and h_ao_out is not None:
                                ao_ops.append(dist.P2POp(dist.isend, h_ao_out, rank + 1))
                            if rank > 0 and next_ao is not None:
                                _, sub_next = next_ao
                                h_ao_next = torch.empty(
                                    (1, sub_meta_list[sub_next]["tot_ta_len"], d_hidden),
                                    dtype=torch.bfloat16,
                                    device=local_dev,
                                )
                                ao_ops.append(dist.P2POp(dist.irecv, h_ao_next, rank - 1))
                            if world_size > 1:
                                if rank == world_size - 1 and a_pred_out_ao is not None:
                                    ao_ops.append(dist.P2POp(dist.isend, a_pred_out_ao, 0))
                                if rank == 0 and done_ao is not None:
                                    _, sub_done = done_ao
                                    a_pred_recv_ao = torch.empty(
                                        (1, sub_meta_list[sub_done]["tot_aud_rows"], 32),
                                        dtype=torch.float32,
                                        device=local_dev,
                                    )
                                    ao_ops.append(dist.P2POp(dist.irecv, a_pred_recv_ao, world_size - 1))
                            elif rank == 0 and a_pred_out_ao is not None:
                                a_pred_recv_ao = a_pred_out_ao

                            if ao_ops:
                                for rq in dist.batch_isend_irecv(ao_ops):
                                    rq.wait()
                            h_ao_cur = h_ao_next
                            del h_ao_out, a_pred_out_ao

                            if rank == 0 and done_ao is not None:
                                s_ao_d, sub_d = done_ao
                                sb_d = sub_meta_list[sub_d]
                                assert a_pred_recv_ao is not None
                                dt_a_ao = float(aud_sigmas[s_ao_d].item() - aud_sigmas[s_ao_d + 1].item())
                                a_off = 0
                                for m_ao, a_len_m in zip(sb_d["ao_batch"], sb_d["aud_lens"]):
                                    mb_ao = mb_states[m_ao]
                                    a_v_ao = a_pred_recv_ao[:, a_off : a_off + a_len_m, :]
                                    a_off += a_len_m
                                    if (audio_gains and s_ao_d < len(audio_gains)) or audio_ada_cfg:
                                        from minimax_h3_foundry.models.lifecycle_pipeline import apply_adaptive_silence_repulsion

                                        g_ao = float(audio_gains[s_ao_d]) if (audio_gains and s_ao_d < len(audio_gains)) else 1.0
                                        a_v_ao = apply_adaptive_silence_repulsion(
                                            a_v_ao,
                                            mb_ao["a_rows"],
                                            float(aud_sigmas[s_ao_d].item()),
                                            g_ao,
                                            mu_sil_dev,
                                            s_ao_d,
                                            adaptive_cfg=audio_ada_cfg,
                                        )
                                    mb_ao["a_rows"] = mb_ao["a_rows"] + dt_a_ao * a_v_ao
                                    if s_ao_d == steps - 1 and audio_floor_cfg and mu_sil_dev is not None:
                                        from minimax_h3_foundry.models.lifecycle_pipeline import apply_post_euler_silence_floor

                                        mb_ao["a_rows"] = apply_post_euler_silence_floor(mb_ao["a_rows"], mu_sil_dev, audio_floor_cfg)
                                    # PROP-67B (Fix 67-2): Dispatch each finished sub-wave immediately to GPU 0 Stage-3!
                                    if s_ao_d == steps - 1:
                                        sm_ao = static_mb[m_ao]
                                        v_lat_cpu = (
                                            mb_ao["v_rows"]
                                            .reshape(1, sm_ao["n_vid_lat"], sm_ao["lh"] // 2, sm_ao["lw"] // 2, 24, 1, 2, 2)
                                            .permute(0, 4, 1, 5, 2, 6, 3, 7)
                                            .reshape(1, 24, sm_ao["n_vid_lat"], sm_ao["lh"], sm_ao["lw"])
                                            .to(device="cpu", dtype=torch.float16)
                                            .contiguous()
                                        )
                                        a_lat_cpu = (
                                            mb_ao["a_rows"]
                                            .reshape(MINIMAX_H3_AUDIO_CHANNELS, mb_ao["n_aud_lat"], 32)
                                            .permute(0, 2, 1)
                                            .to(device="cpu", dtype=torch.float32)
                                            .contiguous()
                                        )
                                        s3_task_q.put({
                                            "g_idx": m_ao,
                                            "job": jobs[m_ao],
                                            "v_lat_cpu": v_lat_cpu,
                                            "a_lat_cpu": a_lat_cpu,
                                        })
                                        mb_ao.clear()
                                del a_pred_recv_ao

                        for lc_m in all_lc_flush:
                            lc_m.clear()

                    if rank == 0 and done_item is not None and not is_asymmetric_logm:
                        # Stream completed (v_lat, a_lat) immediately to spawned GPU 0 Stage-3 consumer!
                        s_done_em, m_done_em = done_item
                        if s_done_em == steps - 1:
                            sm_d = static_mb[m_done_em]
                            mb_d = mb_states[m_done_em]
                            v_lat_cpu = (
                                mb_d["v_rows"]
                                .reshape(1, sm_d["n_vid_lat"], sm_d["lh"] // 2, sm_d["lw"] // 2, 24, 1, 2, 2)
                                .permute(0, 4, 1, 5, 2, 6, 3, 7)
                                .reshape(1, 24, sm_d["n_vid_lat"], sm_d["lh"], sm_d["lw"])
                                .to(device="cpu", dtype=torch.float16)
                                .contiguous()
                            )
                            a_lat_cpu = (
                                mb_d["a_rows"]
                                .reshape(MINIMAX_H3_AUDIO_CHANNELS, mb_d["n_aud_lat"], 32)
                                .permute(0, 2, 1)
                                .to(device="cpu", dtype=torch.float32)
                                .contiguous()
                            )
                            s3_task_q.put({
                                "g_idx": m_done_em,
                                "job": jobs[m_done_em],
                                "v_lat_cpu": v_lat_cpu,
                                "a_lat_cpu": a_lat_cpu,
                            })
                            mb_d.clear()

            if use_cuda:
                torch.cuda.synchronize(local_gpu)
                s2_peak = torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0)
            else:
                s2_peak = 0.0
            s2_peak_t = torch.tensor([s2_peak], dtype=torch.float32, device=local_dev)
            dist.all_reduce(s2_peak_t, op=dist.ReduceOp.MAX)
            s2_peak = float(s2_peak_t.item())
            dist.barrier()
            t_s2_end = time.perf_counter()
            s2_per_prompt = (t_s2_end - t_s2_0) / max(1, n_jobs)

            # PROP-38-HYBRID: Instant 4-GPU Tile-Parallel Tail-Drain of remaining queued prompts (~3.4 s/vid!)
            tail_decoded: list[dict[str, Any]] = []
            tail_items_bcast: list[Any] = [[]]
            if rank == 0:
                if tail_drain_4gpu and video_vae is not None:
                    drained: list[dict[str, Any]] = []
                    while True:
                        try:
                            drained.append(s3_task_q.get_nowait())
                        except Exception:
                            break
                    # Optimal speed split: compiled 4-GPU tail-drain is ~4x faster than GPU 0 (~2.5s vs ~9.5s)
                    k_tot = len(drained)
                    use_dp_split = bool(cfg.topology.get("dp_tail_drain", False)) and (world_size > 1)
                    if use_dp_split and k_tot >= 1:
                        # PROP-69C (Fix 69-6): Live-ETA 5-GPU continuous minimax hybrid (DP + TP) tail-drain split!
                        alpha_tp = 0.28
                        now_ts = time.perf_counter()
                        t_g0 = float(s3_eta_shared[1]) if (s3_eta_shared is not None and float(s3_eta_shared[1]) > 0.5) else 7.5
                        in_fl = bool(s3_eta_shared is not None and float(s3_eta_shared[2]) > 0.5)
                        r_g0 = max(0.0, t_g0 - max(0.0, now_ts - float(s3_eta_shared[0]))) if in_fl else 0.0
                        # DP wave (4 videos in parallel on GPUs 1..4) takes ~t_dp (~t_g0 * 1.02)
                        t_dp = t_g0 * 1.02
                        k_4g = min(
                            range(0, k_tot + 1),
                            key=lambda k: max(((k // world_size) + alpha_tp * (k % world_size)) * t_dp, r_g0 + (k_tot - k) * t_g0),
                        )
                        k_keep_g0 = k_tot - k_4g
                    elif bool(cfg.topology.get("compile_tail_drain_vae", False)):
                        k_keep_g0 = max(0, (k_tot - 2) // 5) if k_tot >= 2 else k_tot
                    else:
                        k_keep_g0 = max(0, (k_tot - 1) // 4) if k_tot >= 2 else k_tot
                    for it_g0 in drained[:k_keep_g0]:
                        s3_task_q.put(it_g0)
                    s3_task_q.put(None)
                    tail_items_bcast[0] = drained[k_keep_g0:]
                    if tail_items_bcast[0]:
                        print(
                            f"[PP4-TAIL-DRAIN] Draining {len(tail_items_bcast[0])} queued tail prompts on 4-GPU VAE "
                            f"(left {k_keep_g0} + in-flight on GPU {enc_gpu})",
                            flush=True,
                        )
                else:
                    s3_task_q.put(None)

            if tail_drain_4gpu and video_vae is not None:
                # PROP-76A (Fix 76-1): Zero-pickle FP16 tensor tail-handoff + unified non-blocking DP+TP tail_mux_pool!
                raw_tail_items = tail_items_bcast[0] if rank == 0 else []
                tail_meta_bcast: list[Any] = [[]]
                if rank == 0 and raw_tail_items:
                    tail_meta_bcast[0] = [
                        {
                            "g_idx": int(it["g_idx"]),
                            "job": it["job"],
                            "v_shape": list(it["v_lat_cpu"].shape),
                            "v_is_fp16": bool(it["v_lat_cpu"].dtype == torch.float16),
                            "a_shape": list(it["a_lat_cpu"].shape),
                        }
                        for it in raw_tail_items
                    ]
                dist.broadcast_object_list(tail_meta_bcast, src=0)
                tail_meta = tail_meta_bcast[0]
                if tail_meta:
                    use_dp_tail = bool(cfg.topology.get("dp_tail_drain", False)) and (world_size > 1)
                    k_dp = (len(tail_meta) // world_size) * world_size if use_dp_tail else 0
                    dp_meta = tail_meta[:k_dp]
                    tp_meta = tail_meta[k_dp:]

                    # PROP-79B (Fix 79-2): Parallel P2P batch_isend_irecv for DP slices (4x less comm, 0 pickle, 0 serial stall!)
                    local_dp_items: list[dict[str, Any]] = []
                    dp_send_keepalive: list[torch.Tensor] = []
                    p2p_ops: list[Any] = []
                    for w_off in range(0, k_dp, world_size):
                        if rank == 0:
                            r0_src = raw_tail_items[w_off]
                            local_dp_items.append({
                                "g_idx": int(r0_src["g_idx"]),
                                "job": r0_src["job"],
                                "v_lat": r0_src["v_lat_cpu"],
                                "a_lat": r0_src["a_lat_cpu"],
                            })
                            for r_dst in range(1, world_size):
                                src_it = raw_tail_items[w_off + r_dst]
                                v_send = src_it["v_lat_cpu"].to(device=local_dev, non_blocking=True).contiguous()
                                a_send = src_it["a_lat_cpu"].to(device=local_dev, dtype=torch.float32, non_blocking=True).contiguous()
                                dp_send_keepalive.append(v_send)
                                dp_send_keepalive.append(a_send)
                                p2p_ops.append(dist.P2POp(dist.isend, v_send, peer=r_dst))
                                p2p_ops.append(dist.P2POp(dist.isend, a_send, peer=r_dst))
                        else:
                            m_it = dp_meta[w_off + rank]
                            v_dt_rx = torch.float16 if m_it["v_is_fp16"] else torch.float32
                            v_rx = torch.empty(m_it["v_shape"], dtype=v_dt_rx, device=local_dev)
                            a_rx = torch.empty(m_it["a_shape"], dtype=torch.float32, device=local_dev)
                            p2p_ops.append(dist.P2POp(dist.irecv, v_rx, peer=0))
                            p2p_ops.append(dist.P2POp(dist.irecv, a_rx, peer=0))
                            local_dp_items.append({
                                "g_idx": int(m_it["g_idx"]),
                                "job": m_it["job"],
                                "v_lat": v_rx,
                                "a_lat": a_rx,
                            })
                    if p2p_ops:
                        reqs = dist.batch_isend_irecv(p2p_ops)
                        for req in reqs:
                            req.wait()
                    dp_send_keepalive.clear()

                    prev_fp16_t = None
                    if use_fp16_acc and use_cuda and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                        prev_fp16_t = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                        torch.backends.cuda.matmul.allow_fp16_accumulation = True
                    # Unified non-blocking mux pool spanning BOTH DP waves and TP remainder (eliminates mid-tail stall!)
                    unified_mux_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix=f"h3_tail_mux_r{rank}")
                    unified_mux_futs: list[Any] = []
                    dp_local_decoded: list[dict[str, Any]] = []
                    v_ms_tail: tuple[torch.Tensor, torch.Tensor] | None = None
                    if v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None:
                        v_ms_tail = (
                            torch.tensor(v_cfg.latents_mean, device=local_dev, dtype=v_dtype).view(1, -1, 1, 1, 1),
                            torch.tensor(v_cfg.latents_std, device=local_dev, dtype=v_dtype).view(1, -1, 1, 1, 1),
                        )
                    a_cfg_tail_all = getattr(audio_vae, "config", None) if audio_vae is not None else None
                    a_ms_tail: tuple[torch.Tensor, torch.Tensor] | None = None
                    if a_cfg_tail_all is not None and getattr(a_cfg_tail_all, "latents_mean", None) is not None:
                        a_ms_tail = (
                            torch.tensor(a_cfg_tail_all.latents_mean, device=local_dev, dtype=torch.float32).view(1, -1, 1),
                            torch.tensor(a_cfg_tail_all.latents_std, device=local_dev, dtype=torch.float32).view(1, -1, 1),
                        )
                    tail_aud_stream = torch.cuda.Stream(device=local_dev) if (use_cuda and audio_vae is not None) else None
                    try:
                        # PROP-46A + PROP-76A + PROP-78B: Zero-Comm Data-Parallel 4-GPU Tail-Drain with concurrent Audio VAE!
                        if local_dp_items:
                            from minimax_h3_foundry.models.lifecycle_pipeline import (
                                StreamingNVENCWriter,
                                _decode_video_streaming_uint8,
                            )

                            with torch.no_grad():
                                for t_it in local_dp_items:
                                    t_d0 = time.perf_counter()
                                    t_job = t_it["job"]
                                    t_stem = str(t_job["prompt_id"])
                                    vp = out_root / f"{t_stem}.mp4"
                                    ap = out_root / f"{t_stem}.wav"
                                    mp_p = out_root / f"{t_stem}_av.mp4"

                                    # Launch FP32 Audio VAE concurrently on secondary stream (0.00 s exposed audio latency!)
                                    aud_gpu_t: torch.Tensor | None = None
                                    if tail_aud_stream is not None and audio_vae is not None:
                                        with torch.cuda.stream(tail_aud_stream):
                                            al_s = t_it["a_lat"].to(device=local_dev, dtype=torch.float32, non_blocking=True)
                                            t_it["a_lat"] = None
                                            if a_ms_tail is not None:
                                                al_s = al_s * a_ms_tail[1] + a_ms_tail[0]
                                            aud_gpu_t = audio_vae.decode(al_s, return_dict=False)[0].float().permute(1, 0, 2)
                                            del al_s

                                    v_lat_t = t_it["v_lat"].to(device=local_dev, dtype=v_dtype)
                                    t_it["v_lat"] = None
                                    if v_ms_tail is not None:
                                        v_lat_t = v_lat_t * v_ms_tail[1] + v_ms_tail[0]
                                    nv_writer = StreamingNVENCWriter(
                                        vp,
                                        fps=int(t_job["fps"]),
                                        use_nvenc=use_nvenc,
                                        gpu_index=local_gpu,
                                    )
                                    try:
                                        _decode_video_streaming_uint8(
                                            video_vae,
                                            v_lat_t,
                                            chunk_callback=nv_writer.push_chunk,
                                        )
                                    finally:
                                        del v_lat_t
                                        if tail_aud_stream is not None:
                                            tail_aud_stream.synchronize()

                                    if aud_gpu_t is not None:
                                        aud_t = aud_gpu_t.cpu()
                                        del aud_gpu_t
                                    else:
                                        al = t_it["a_lat"].to(device=local_dev, dtype=torch.float32)
                                        t_it["a_lat"] = None
                                        if a_ms_tail is not None:
                                            al = al * a_ms_tail[1] + a_ms_tail[0]
                                        aud_t = audio_vae.decode(al, return_dict=False)[0].float().permute(1, 0, 2).cpu()
                                        del al

                                    def _finish_mux(w_nv: Any, a_arr: torch.Tensor, v_p: Path, a_p: Path, m_p: Path) -> None:
                                        w_nv.close()
                                        _write_audio_wav(a_arr, a_p, sampling_rate=32000)
                                        _mux_av_mp4(v_p, a_p, m_p)

                                    unified_mux_futs.append(unified_mux_pool.submit(_finish_mux, nv_writer, aud_t, vp, ap, mp_p))
                                    dp_local_decoded.append({
                                        "g_idx": int(t_it["g_idx"]),
                                        "video_path": str(vp),
                                        "audio_path": str(ap),
                                        "muxed_mp4_path": str(mp_p),
                                        "s3_time": time.perf_counter() - t_d0,
                                        "s3_peak": torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0) if use_cuda else 0.0,
                                        "ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                                    })

                        # Remainder (0..3 videos): compiled 4-GPU Tile-Parallel drain with post-blend GPU BT.709 NV12 streaming (Fix 79-1)!
                        if tp_meta:
                            from minimax_h3_foundry.models.lifecycle_pipeline import StreamingNVENCWriter

                            with torch.no_grad():
                                for tp_i, m_it in enumerate(tp_meta):
                                    t_d0 = time.perf_counter()
                                    v_dt_tp = torch.float16 if m_it["v_is_fp16"] else torch.float32
                                    if rank == 0:
                                        src_tp = raw_tail_items[k_dp + tp_i]
                                        v_lat_b = src_tp["v_lat_cpu"].to(device=local_dev, dtype=v_dt_tp).contiguous()
                                    else:
                                        v_lat_b = torch.empty(m_it["v_shape"], dtype=v_dt_tp, device=local_dev)
                                    dist.broadcast(v_lat_b, src=0)
                                    v_lat_t = v_lat_b.to(dtype=v_dtype)
                                    del v_lat_b
                                    if v_ms_tail is not None:
                                        v_lat_t = v_lat_t * v_ms_tail[1] + v_ms_tail[0]

                                    nv_tp_writer: Any | None = None
                                    tp_aud_gpu: torch.Tensor | None = None
                                    vp = ap = mp_p = None
                                    if rank == 0:
                                        t_job = m_it["job"]
                                        t_stem = str(t_job["prompt_id"])
                                        vp = out_root / f"{t_stem}.mp4"
                                        ap = out_root / f"{t_stem}.wav"
                                        mp_p = out_root / f"{t_stem}_av.mp4"
                                        nv_tp_writer = StreamingNVENCWriter(
                                            vp,
                                            fps=int(t_job["fps"]),
                                            use_nvenc=use_nvenc,
                                            gpu_index=local_gpu,
                                        )
                                        if tail_aud_stream is not None and audio_vae is not None:
                                            src_tp = raw_tail_items[k_dp + tp_i]
                                            with torch.cuda.stream(tail_aud_stream):
                                                a_lat_s = src_tp["a_lat_cpu"].to(device=local_dev, dtype=torch.float32, non_blocking=True)
                                                if a_ms_tail is not None:
                                                    a_lat_s = a_lat_s * a_ms_tail[1] + a_ms_tail[0]
                                                tp_aud_gpu = audio_vae.decode(a_lat_s, return_dict=False)[0].float().permute(1, 0, 2)
                                                del a_lat_s

                                    try:
                                        decode_video_distributed_uint8(
                                            video_vae,
                                            v_lat_t,
                                            dist.group.WORLD,
                                            rank,
                                            world_size,
                                            tile_batch_size=7,
                                            chunk_callback=nv_tp_writer.push_chunk if nv_tp_writer is not None else None,
                                        )
                                    finally:
                                        del v_lat_t
                                        if rank == 0 and tail_aud_stream is not None:
                                            tail_aud_stream.synchronize()

                                    if rank == 0:
                                        assert nv_tp_writer is not None and vp is not None and ap is not None and mp_p is not None
                                        if tp_aud_gpu is not None:
                                            aud_t = tp_aud_gpu.cpu()
                                            del tp_aud_gpu
                                        else:
                                            assert audio_vae is not None
                                            src_tp = raw_tail_items[k_dp + tp_i]
                                            a_lat_t = src_tp["a_lat_cpu"].to(device=local_dev, dtype=torch.float32)
                                            if a_ms_tail is not None:
                                                a_lat_t = a_lat_t * a_ms_tail[1] + a_ms_tail[0]
                                            aud_t = audio_vae.decode(a_lat_t, return_dict=False)[0].float().permute(1, 0, 2).cpu()
                                            del a_lat_t

                                        def _finish_tp_mux(w_nv: Any, a_t: torch.Tensor, v_p: Path, a_p: Path, m_p: Path) -> None:
                                            w_nv.close()
                                            _write_audio_wav(a_t, a_p, sampling_rate=32000)
                                            _mux_av_mp4(v_p, a_p, m_p)

                                        unified_mux_futs.append(
                                            unified_mux_pool.submit(_finish_tp_mux, nv_tp_writer, aud_t, vp, ap, mp_p)
                                        )
                                        tail_decoded.append({
                                            "g_idx": int(m_it["g_idx"]),
                                            "video_path": str(vp),
                                            "audio_path": str(ap),
                                            "muxed_mp4_path": str(mp_p),
                                            "s3_time": time.perf_counter() - t_d0,
                                            "s3_peak": torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0) if use_cuda else 0.0,
                                            "ram_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
                                        })

                        # PROP-79B (Fix 79-2): Gather DP metadata AFTER TP wave finishes (eliminates mid-tail barrier!)
                        if k_dp > 0:
                            gathered_dp: list[Any] | None = [None] * world_size if rank == 0 else None
                            dist.gather_object(dp_local_decoded, gathered_dp, dst=0)
                            if rank == 0 and gathered_dp is not None:
                                for lst in gathered_dp:
                                    tail_decoded.extend(lst)

                        for fut in unified_mux_futs:
                            fut.result()
                    finally:
                        unified_mux_pool.shutdown(wait=True)
                        if prev_fp16_t is not None:
                            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_t

            if rank == 0:
                s3_payload = s3_res_q.get(timeout=900)
                s3_proc.join(timeout=60)
                if not s3_payload.get("ok"):
                    raise RuntimeError(f"GPU {enc_gpu} async Stage-3 consumer failed:\n{s3_payload.get('error')}")
                t_all_end = time.perf_counter()
                s3_exposed_per_prompt = max(0.0, t_all_end - t_s2_end) / max(1, n_jobs)
                dec_by_idx = {int(x["g_idx"]): x for x in (list(s3_payload["items"]) + tail_decoded)}
                ram_r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                for g_idx, job in enumerate(jobs):
                    d_item = dec_by_idx[g_idx]
                    e2e_s = s1_times[g_idx] + s2_per_prompt + s3_exposed_per_prompt
                    h_px, w_px = int(job["height"]), int(job["width"])
                    n_fr = int(job["aligned_num_frames"])
                    dur_s = n_fr / max(1.0, float(job["fps"]))
                    mp_per_min = ((h_px * w_px / 1e6) * dur_s) / max(1e-6, e2e_s / 60.0)
                    telem = {
                        "stage1_vram_peak_mib": round(s1_peaks[g_idx], 2),
                        "stage2_vram_peak_mib": round(s2_peak, 2),
                        "stage3_vram_peak_mib": round(float(d_item["s3_peak"]), 2),
                        "overall_vram_peak_mib": round(max(s1_peaks[g_idx], s2_peak, float(d_item["s3_peak"])), 2),
                        "host_ram_peak_mib": round(max(ram_r0, float(d_item["ram_mib"])), 2),
                        "stage1_latency_s": round(s1_times[g_idx], 4),
                        "stage2_latency_s": round(s2_per_prompt, 4),
                        "stage3_latency_s": round(s3_exposed_per_prompt, 4),
                        "stage3_gpu0_decode_s": round(float(d_item["s3_time"]), 4),
                        "e2e_latency_s": round(e2e_s, 4),
                        "ttff_s": round(e2e_s, 4),
                        "dit_s_per_nfe": round(s2_per_prompt / max(1, steps), 4),
                        "throughput_mp_s_per_min": round(mp_per_min, 4),
                        "pcie_offload_ms": 0.0,
                    }
                    results.append({
                        "prompt_id": str(job["prompt_id"]),
                        "prompt": job["prompt"],
                        "seed": int(job["seed"]),
                        "profile_name": cfg.profile_name,
                        "placement": placement_dict,
                        "video_path": d_item["video_path"],
                        "audio_path": d_item["audio_path"],
                        "muxed_mp4_path": d_item["muxed_mp4_path"],
                        "aligned_num_frames": n_fr,
                        "audio_latent_frames": int(job["audio_latent_frames"]),
                        "telemetry": telem,
                        "status": "ok",
                    })
            dist.barrier()

        mb_cap = max(1, int(microbatch_size))

        for w_start in (range(0, 0) if overlap_s3 else range(0, n_jobs, mb_cap)):
            wave_jobs = jobs[w_start : w_start + mb_cap]
            wave_conds = cond_payloads[w_start : w_start + mb_cap]
            m_batch = len(wave_jobs)
            step_stride = max(m_batch, world_size)  # Fix 29-1: handles tail waves (M < P) deadlock-free!
            num_ticks = steps * step_stride + (world_size - 1)

            # ---- Prepare M microbatches + Fix 29-2 CPU-hoist token_refiner on Rank 0 ----
            mb_states: list[dict[str, Any]] = []
            wave_static_payload: list[Any] = [None]
            if rank == 0:
                if shard.context_embedder is not None:
                    shard.context_embedder.to(local_dev)
                if shard.token_refiner is not None:
                    shard.token_refiner.to(local_dev)
                with torch.no_grad():
                    for m, (job, c_obj) in enumerate(zip(wave_jobs, wave_conds)):
                        aligned_f = int(job["aligned_num_frames"])
                        height, width = int(job["height"]), int(job["width"])
                        fps = int(job["fps"])
                        n_vid_lat = video_latent_num_frames(aligned_f)
                        n_aud_lat = audio_latent_num_frames(aligned_f, fps, int(cfg.inference.get("audio_latents_per_second", 40)))
                        lh, lw = height // 16, width // 16
                        n_aud_rows = n_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
                        n_vid_rows = n_vid_lat * (lh // 2) * (lw // 2)
                        layout = build_packed_sequence_layout(
                            c_obj["text_token_tags"],
                            num_latent_frames=n_vid_lat,
                            latent_height=lh,
                            latent_width=lw,
                            num_audio_latents=n_aud_lat,
                            device=local_dev,
                        )
                        p_emb = c_obj["prompt_embeds"].to(device=local_dev, dtype=_param_dtype(shard.context_embedder, torch.bfloat16))
                        ref_txt = shard.token_refiner(shard.context_embedder(p_emb))
                        rope_cos, rope_sin = shard.rope(layout["position_ids"])

                        gen = torch.Generator(device="cpu").manual_seed(int(job["seed"]))
                        v_lat = torch.randn((1, 24, n_vid_lat, lh, lw), generator=gen, dtype=torch.float32).to(local_dev)
                        a_lat = torch.randn((MINIMAX_H3_AUDIO_CHANNELS, 32, n_aud_lat), generator=gen, dtype=torch.float32).to(local_dev)
                        v_rows = (
                            v_lat.reshape(1, 24, n_vid_lat, 1, lh // 2, 2, lw // 2, 2)
                            .permute(0, 2, 4, 6, 1, 3, 5, 7)
                            .reshape(1, n_vid_rows, 96)
                        )
                        a_rows = a_lat.permute(0, 2, 1).reshape(1, n_aud_rows, 32)
                        mb_states.append({
                            "v_rows": v_rows,
                            "a_rows": a_rows,
                            "refined_text": ref_txt,
                            "txt_idx": layout["text_indices"],
                            "aud_idx": layout["audio_indices"],
                            "vid_idx": layout["video_indices"],
                            "tags": layout["token_tags"],
                            "rope": (rope_cos, rope_sin),
                            "seq_len": int(layout["position_ids"].shape[0]),
                            "n_vid_lat": n_vid_lat,
                            "n_aud_lat": n_aud_lat,
                            "n_vid_rows": n_vid_rows,
                            "n_aud_rows": n_aud_rows,
                            "lh": lh,
                            "lw": lw,
                        })
                # Fix 29-2: Hoist 1.44 GiB token_refiner to CPU before denoising ticks!
                if shard.token_refiner is not None:
                    shard.token_refiner.to("cpu")
                if use_cuda:
                    torch.cuda.empty_cache()

                wave_static_payload[0] = [
                    {
                        "seq_len": mb["seq_len"],
                        "n_vid_rows": mb["n_vid_rows"],
                        "n_aud_rows": mb["n_aud_rows"],
                        "aud_idx": mb["aud_idx"].cpu(),
                        "vid_idx": mb["vid_idx"].cpu(),
                        "tags": mb["tags"].cpu(),
                        "rope_cos": mb["rope"][0].cpu(),
                        "rope_sin": mb["rope"][1].cpu(),
                        "n_vid_lat": mb["n_vid_lat"],
                        "lh": mb["lh"],
                        "lw": mb["lw"],
                    }
                    for mb in mb_states
                ]

            dist.broadcast_object_list(wave_static_payload, src=0)
            static_mb = [
                {
                    "seq_len": int(s["seq_len"]),
                    "n_vid_rows": int(s["n_vid_rows"]),
                    "n_aud_rows": int(s["n_aud_rows"]),
                    "aud_idx": s["aud_idx"].to(local_dev),
                    "vid_idx": s["vid_idx"].to(local_dev),
                    "tags": s["tags"].to(local_dev),
                    "rope": (s["rope_cos"].to(local_dev), s["rope_sin"].to(local_dev)),
                    "n_vid_lat": int(s["n_vid_lat"]),
                    "lh": int(s["lh"]),
                    "lw": int(s["lw"]),
                }
                for s in wave_static_payload[0]
            ]
            # Precompute per-(step, mb) unique_t, t_idx, adaln_idx locally (zero P2P metadata sends!)
            step_meta: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
            for s_i in range(steps):
                t_v_f = float(vid_timesteps[s_i].item())
                t_a_f = float(aud_timesteps[s_i].item())
                per_m = []
                for m in range(m_batch):
                    sm = static_mb[m]
                    row_t = torch.full((sm["seq_len"],), t_v_f, dtype=torch.float32, device=local_dev)
                    row_t[sm["aud_idx"]] = t_a_f
                    unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)
                    adaln_idx = t_idx * 3 + sm["tags"]
                    per_m.append((unique_t, t_idx, adaln_idx))
                step_meta.append(per_m)

            # ---- Stage 2: Continuous Inter-Step Ring Pipelining (Zero Inter-Step Bubbles!) ----
            if use_cuda:
                torch.cuda.set_device(local_gpu)
            dist.barrier()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(local_gpu)
                torch.cuda.synchronize(local_gpu)
            t_s2_0 = time.perf_counter()
            if rank == 0:
                print(f"[PP4-RING] Wave {w_start}:{w_start+m_batch} starting Stage-2 ({steps} steps, {num_ticks} ticks)", flush=True)

            d_hidden = 5376
            h_cur: torch.Tensor | None = None

            def _item_at(tau_val: int, r_val: int) -> tuple[int, int] | None:
                u = tau_val - r_val
                if 0 <= u < steps * step_stride:
                    si = u // step_stride
                    mi = u % step_stride
                    if mi < m_batch:
                        return si, mi
                return None

            with torch.no_grad():
                for tau in range(num_ticks):
                    cur_item = _item_at(tau, rank)
                    h_out: torch.Tensor | None = None
                    v_pred_out: torch.Tensor | None = None
                    a_pred_out: torch.Tensor | None = None

                    if cur_item is not None:
                        s_i, m_i = cur_item
                        sm = static_mb[m_i]
                        unique_t, t_idx, adaln_idx = step_meta[s_i][m_i]
                        tags_box[0] = sm["tags"]
                        if sparge_step_sched_pp4 and s_i < len(sparge_step_sched_pp4):
                            step_keep = float(sparge_step_sched_pp4[s_i])
                        else:
                            step_keep = sparge_step0 if s_i == 0 else sparge_keep
                        with active_sparge_keep_ratio_context(step_keep):
                            if rank == 0:
                                mb = mb_states[m_i]
                                v_emb = shard.proj_in(mb["v_rows"].to(_param_dtype(shard.proj_in, torch.bfloat16)))
                                a_emb = shard.audio_proj_in(mb["a_rows"].to(_param_dtype(shard.audio_proj_in, torch.bfloat16)))
                                r_txt = mb["refined_text"]
                                packed = r_txt.new_zeros((r_txt.shape[0], sm["seq_len"], r_txt.shape[-1]))
                                packed = packed.index_copy(1, mb["txt_idx"], r_txt)
                                packed = packed.index_copy(1, mb["vid_idx"], v_emb.to(r_txt.dtype))
                                packed = packed.index_copy(1, mb["aud_idx"], a_emb.to(r_txt.dtype))
                                temb_in = shard.time_proj(unique_t)
                                if hasattr(shard.time_embedder, "capture_timestep"):
                                    shard.time_embedder.capture_timestep(unique_t)
                                temb = shard.time_embedder(temb_in.to(_param_dtype(shard.time_embedder, torch.float32)))
                                h_in = packed
                            else:
                                assert h_cur is not None
                                h_in = h_cur
                                h_cur = None
                                temb = unique_t

                            cap_logm_now = bool(is_asymmetric_logm and s_i == full_steps - 1)
                            if cap_logm_now:
                                from minimax_h3_foundry.models.lifecycle_pipeline import LogMKVCache

                                lc_m = LogMKVCache(
                                    t_frames=int(sm["n_vid_lat"]),
                                    h_p=int(sm["lh"]) // 2,
                                    w_p=int(sm["lw"]) // 2,
                                    target_ph=int(logm_cfg_pp4.get("target_ph", 6)),
                                    target_pw=int(logm_cfg_pp4.get("target_pw", 7)),
                                    storage_dtype=str(logm_cfg_pp4.get("storage_dtype", "int8")),
                                    offload_cpu=False,
                                    use_logm_bias=bool(logm_cfg_pp4.get("use_logm_bias", True)),
                                )
                                local_logm_caches[m_i] = lc_m
                                for b_i, blk_c in enumerate(shard.blocks):
                                    blk_c.attn._foundry_logm_kv_capture = (lc_m, b_i)
                            try:
                                h_mid = pp4_run_local_blocks(
                                    shard,
                                    hidden_states=h_in,
                                    temb=temb,
                                    adaln_indices=adaln_idx,
                                    rotary_emb=sm["rope"],
                                    timestep=unique_t,
                                    token_tags=sm["tags"],
                                )
                            finally:
                                if cap_logm_now:
                                    for blk_c in shard.blocks:
                                        blk_c.attn._foundry_logm_kv_capture = None
                            del h_in
                            if rank < world_size - 1:
                                h_out = h_mid.to(torch.bfloat16).contiguous()
                            else:
                                vp, ap = pp4_run_tail(
                                    shard,
                                    hidden_states=h_mid,
                                    temb=temb,
                                    timestep_indices=t_idx,
                                    timestep=unique_t,
                                    video_indices=sm["vid_idx"],
                                    audio_indices=sm["aud_idx"],
                                    token_tags=sm["tags"],
                                )
                                v_pred_out = vp.to(torch.float32).contiguous()
                                a_pred_out = ap.to(torch.float32).contiguous()
                            del h_mid

                    # Fix 29-1: Single grouped dist.batch_isend_irecv(ops) per tick boundary (ZERO NCCL deadlock!)
                    ops: list[Any] = []
                    h_next_buf: torch.Tensor | None = None
                    v_recv_buf: torch.Tensor | None = None
                    a_recv_buf: torch.Tensor | None = None
                    done_item = _item_at(tau, world_size - 1) if rank == 0 else None
                    next_item = _item_at(tau + 1, rank) if rank > 0 else None

                    if rank < world_size - 1 and h_out is not None:
                        ops.append(dist.P2POp(dist.isend, h_out, rank + 1))
                    if rank > 0 and next_item is not None:
                        _, m_next = next_item
                        h_next_buf = torch.empty((1, static_mb[m_next]["seq_len"], d_hidden), dtype=torch.bfloat16, device=local_dev)
                        ops.append(dist.P2POp(dist.irecv, h_next_buf, rank - 1))
                    if world_size > 1:
                        if rank == world_size - 1 and v_pred_out is not None and a_pred_out is not None:
                            ops.append(dist.P2POp(dist.isend, v_pred_out, 0))
                            ops.append(dist.P2POp(dist.isend, a_pred_out, 0))
                        if rank == 0 and done_item is not None:
                            _, m_done = done_item
                            v_recv_buf = torch.empty((1, static_mb[m_done]["n_vid_rows"], 96), dtype=torch.float32, device=local_dev)
                            a_recv_buf = torch.empty((1, static_mb[m_done]["n_aud_rows"], 32), dtype=torch.float32, device=local_dev)
                            ops.append(dist.P2POp(dist.irecv, v_recv_buf, world_size - 1))
                            ops.append(dist.P2POp(dist.irecv, a_recv_buf, world_size - 1))

                    if ops:
                        reqs = dist.batch_isend_irecv(ops)
                        for rq in reqs:
                            rq.wait()

                    h_cur = h_next_buf
                    del h_out, v_pred_out, a_pred_out

                    # Rank 0 immediately applies Euler update (+ optional PROP-30B silence-centered audio anchor)
                    if rank == 0 and done_item is not None:
                        s_done, m_done = done_item
                        assert v_recv_buf is not None and a_recv_buf is not None
                        dt_v = float(vid_sigmas[s_done].item() - vid_sigmas[s_done + 1].item())
                        dt_a = float(aud_sigmas[s_done].item() - aud_sigmas[s_done + 1].item())
                        mb_d = mb_states[m_done]
                        mb_d["v_rows"] = mb_d["v_rows"] + dt_v * v_recv_buf
                        a_v = a_recv_buf
                        if (audio_gains and s_done < len(audio_gains)) or audio_ada_cfg:
                            from minimax_h3_foundry.models.lifecycle_pipeline import apply_adaptive_silence_repulsion

                            gamma_i = float(audio_gains[s_done]) if (audio_gains and s_done < len(audio_gains)) else 1.0
                            a_v = apply_adaptive_silence_repulsion(
                                a_v,
                                mb_d["a_rows"],
                                float(aud_sigmas[s_done].item()),
                                gamma_i,
                                mu_sil_dev,
                                s_done,
                                adaptive_cfg=audio_ada_cfg,
                            )
                        mb_d["a_rows"] = mb_d["a_rows"] + dt_a * a_v
                        if s_done == steps - 1 and audio_floor_cfg and mu_sil_dev is not None:
                            from minimax_h3_foundry.models.lifecycle_pipeline import apply_post_euler_silence_floor

                            mb_d["a_rows"] = apply_post_euler_silence_floor(mb_d["a_rows"], mu_sil_dev, audio_floor_cfg)
                        del v_recv_buf, a_recv_buf

            if use_cuda:
                torch.cuda.synchronize(local_gpu)
                s2_peak = torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0)
            else:
                s2_peak = 0.0
            s2_peak_t = torch.tensor([s2_peak], dtype=torch.float32, device=local_dev)
            dist.all_reduce(s2_peak_t, op=dist.ReduceOp.MAX)
            s2_peak = float(s2_peak_t.item())
            dist.barrier()
            s2_wave_total = time.perf_counter() - t_s2_0
            s2_per_prompt = s2_wave_total / max(1, m_batch)

            # ---- Stage 3: Co-Resident 4-GPU Spatial Tile-Parallel Compiled Video VAE + GPU 0 Audio VAE / NVENC ----
            for m, job in enumerate(wave_jobs):
                sm = static_mb[m]
                dist.barrier()
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(local_gpu)
                    torch.cuda.synchronize(local_gpu)
                t_s3_0 = time.perf_counter()

                if rank == 0:
                    mb = mb_states[m]
                    v_lat = (
                        mb["v_rows"]
                        .reshape(1, sm["n_vid_lat"], sm["lh"] // 2, sm["lw"] // 2, 24, 1, 2, 2)
                        .permute(0, 4, 1, 5, 2, 6, 3, 7)
                        .reshape(1, 24, sm["n_vid_lat"], sm["lh"], sm["lw"])
                        .to(device=local_dev, dtype=v_dtype)
                        .contiguous()
                    )
                else:
                    v_lat = torch.empty((1, 24, sm["n_vid_lat"], sm["lh"], sm["lw"]), dtype=v_dtype, device=local_dev)
                dist.broadcast(v_lat, src=0)

                with torch.no_grad():
                    if v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None:
                        l_mean = torch.tensor(v_cfg.latents_mean, device=local_dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
                        l_std = torch.tensor(v_cfg.latents_std, device=local_dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
                        v_lat = v_lat * l_std + l_mean

                    prev_fp16_acc = None
                    if use_fp16_acc and use_cuda and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                        prev_fp16_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                        torch.backends.cuda.matmul.allow_fp16_accumulation = True
                    try:
                        vid_u8_cpu = decode_video_distributed_uint8(
                            video_vae,
                            v_lat,
                            dist.group.WORLD,
                            rank,
                            world_size,
                            tile_batch_size=tile_bsz_dist,
                        )
                    finally:
                        if prev_fp16_acc is not None:
                            torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                    del v_lat

                if use_cuda:
                    torch.cuda.synchronize(local_gpu)
                    s3_peak = torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0)
                else:
                    s3_peak = 0.0
                s3_peak_t = torch.tensor([s3_peak], dtype=torch.float32, device=local_dev)
                dist.all_reduce(s3_peak_t, op=dist.ReduceOp.MAX)
                s3_peak = float(s3_peak_t.item())

                if rank == 0:
                    assert vid_u8_cpu is not None and audio_vae is not None
                    stem = str(job["prompt_id"])
                    video_path = out_root / f"{stem}.mp4"
                    audio_path = out_root / f"{stem}.wav"
                    muxed_path = out_root / f"{stem}_av.mp4"
                    nvenc_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_pp4_nvenc")
                    nvenc_fut = nvenc_ex.submit(
                        _write_video_mp4,
                        vid_u8_cpu,
                        video_path,
                        fps=int(job["fps"]),
                        use_nvenc=use_nvenc,
                        gpu_index=enc_gpu if use_cuda else 0,
                    )
                    try:
                        with torch.no_grad():
                            a_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
                            n_al = mb_states[m]["n_aud_lat"]
                            a_lat = mb_states[m]["a_rows"].reshape(MINIMAX_H3_AUDIO_CHANNELS, n_al, 32).permute(0, 2, 1).to(device=a_dev, dtype=torch.float32)
                            a_cfg = getattr(audio_vae, "config", None)
                            if a_cfg is not None and getattr(a_cfg, "latents_mean", None) is not None:
                                a_mean = torch.tensor(a_cfg.latents_mean, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                                a_std = torch.tensor(a_cfg.latents_std, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                                a_lat = a_lat * a_std + a_mean
                            aud = audio_vae.decode(a_lat, return_dict=False)[0]
                            audio_tensor = aud.float().permute(1, 0, 2).cpu()
                            del a_lat, aud
                        _write_audio_wav(audio_tensor, audio_path, sampling_rate=32000)
                        nvenc_fut.result()
                        _mux_av_mp4(video_path, audio_path, muxed_path)
                    finally:
                        nvenc_ex.shutdown(wait=True)

                    s3_time = time.perf_counter() - t_s3_0
                    g_idx = w_start + m
                    e2e_s = s1_times[g_idx] + s2_per_prompt + s3_time
                    h_px, w_px = int(job["height"]), int(job["width"])
                    n_fr = int(job["aligned_num_frames"])
                    dur_s = n_fr / max(1.0, float(job["fps"]))
                    mp_per_min = ((h_px * w_px / 1e6) * dur_s) / max(1e-6, e2e_s / 60.0)
                    host_ram_hwm_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                    telem = {
                        "stage1_vram_peak_mib": round(s1_peaks[g_idx], 2),
                        "stage2_vram_peak_mib": round(s2_peak, 2),
                        "stage3_vram_peak_mib": round(s3_peak, 2),
                        "overall_vram_peak_mib": round(max(s1_peaks[g_idx], s2_peak, s3_peak), 2),
                        "host_ram_peak_mib": round(host_ram_hwm_mib, 2),
                        "stage1_latency_s": round(s1_times[g_idx], 4),
                        "stage2_latency_s": round(s2_per_prompt, 4),
                        "stage3_latency_s": round(s3_time, 4),
                        "e2e_latency_s": round(e2e_s, 4),
                        "ttff_s": round(e2e_s, 4),
                        "dit_s_per_nfe": round(s2_per_prompt / max(1, steps), 4),
                        "throughput_mp_s_per_min": round(mp_per_min, 4),
                        "pcie_offload_ms": 0.0,
                    }
                    results.append({
                        "prompt_id": stem,
                        "prompt": job["prompt"],
                        "seed": int(job["seed"]),
                        "profile_name": cfg.profile_name,
                        "placement": placement_dict,
                        "video_path": str(video_path),
                        "audio_path": str(audio_path),
                        "muxed_mp4_path": str(muxed_path),
                        "aligned_num_frames": n_fr,
                        "audio_latent_frames": int(job["audio_latent_frames"]),
                        "telemetry": telem,
                        "status": "ok",
                    })
                dist.barrier()

        release_stage_memory({"video_vae": video_vae, "audio_vae": audio_vae}, ("video_vae", "audio_vae"), device=local_dev)
        del shard
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        if rank == 0:
            result_queue.put(results)
        if dist.is_initialized():
            dist.destroy_process_group()
    except BaseException:
        raise


def _ulysses_sp_batch_rank_worker(
    rank: int,
    world_size: int,
    master_port: int,
    placement_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    jobs: list[dict[str, Any]],
    project_root: str,
    output_dir: str,
    result_queue: Any,
) -> None:
    """PROP-27B: Persistent warm multi-prompt INT8 Ulysses SP + SpargeSage + Multi-GPU Tile-Parallel VAE worker."""
    from concurrent.futures import ThreadPoolExecutor
    from minimax_h3_foundry.models.lifecycle_pipeline import (
        _mux_av_mp4,
        _write_audio_wav,
        _write_video_mp4,
        decode_video_distributed_uint8,
        release_stage_memory,
    )

    enforce_home_env(project_root=project_root)
    dit_gpus: list[int] = list(placement_dict["dit_gpus"])
    enc_gpu: int = int(placement_dict["encoder_vae_gpu"])
    local_gpu = dit_gpus[rank]

    use_cuda = bool(torch is not None and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(local_gpu)

    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = DeployProfileConfig(**profile_dict)
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        all_devs = sorted(set([enc_gpu] + dit_gpus))
        n_jobs = len(jobs)

        # ---- Stage 1: Warm-batched encoding on enc_gpu (Rank 0 only) ----
        s1_times: list[float] = [0.0] * n_jobs
        s1_peaks: list[float] = [0.0] * n_jobs
        cond_payloads: list[Any] = [None] * n_jobs
        if rank == 0:
            enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
            pipe_enc = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=project_root,
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(enc_gpu)
                torch.cuda.synchronize(enc_gpu)
            t0 = time.perf_counter()
            conds = pipe_enc.encode_conditions_batch(
                [j["prompt"] for j in jobs],
                backend_cfg=cfg.model,
            )
            if use_cuda:
                torch.cuda.synchronize(enc_gpu)
                s1_peak_all = torch.cuda.max_memory_allocated(enc_gpu) / (1024.0 * 1024.0)
            else:
                s1_peak_all = 0.0
            s1_total = time.perf_counter() - t0
            for idx, cond in enumerate(conds):
                s1_peaks[idx] = s1_peak_all
                s1_times[idx] = s1_total / max(1, n_jobs)
                cond_payloads[idx] = {
                    "prompt_embeds": cond.prompt_embeds.cpu(),
                    "text_token_tags": cond.text_token_tags.cpu(),
                    "condition_latents": [t.cpu() for t in cond.condition_latents],
                    "audio_condition_latents": [t.cpu() for t in cond.audio_condition_latents],
                    "metadata": cond.metadata,
                }
            del pipe_enc, conds
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        dist.broadcast_object_list(cond_payloads, src=0)

        # ---- Stage 2: Persistent warm Ulysses SP + SpargeSage across all `world_size` DiT GPUs ----
        dit_dev = f"cuda:{local_gpu}" if use_cuda else "cpu"
        pipe_dit = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root,
            device=dit_dev,
            allow_synthetic_fallback=False,
            usp_group=dist.group.WORLD,
            usp_rank=rank,
            usp_world_size=world_size,
            use_fp8_all_to_all=bool(placement_dict["use_fp8_all_to_all"]),
            output_dir=out_root,
        )
        q_mode = str(cfg.model.get("quant_mode", "pruned_bf16"))
        cfg_swap = int(cfg.lifecycle.get("stage2_block_swap_blocks", 0))
        eff_swap = max(cfg_swap, 26) if q_mode in ("bf16", "pruned_bf16") else cfg_swap
        pipe_dit.config.stage2_block_swap_blocks = eff_swap

        s2_times: list[float] = [0.0] * n_jobs
        s2_peaks: list[float] = [0.0] * n_jobs
        latents_list: list[Any] = []
        for idx, job in enumerate(jobs):
            c_obj = cond_payloads[idx]
            cond_bundle = ConditioningBundle(
                prompt_embeds=c_obj["prompt_embeds"],
                text_token_tags=c_obj["text_token_tags"],
                condition_latents=c_obj["condition_latents"],
                audio_condition_latents=c_obj["audio_condition_latents"],
                metadata=c_obj["metadata"],
            )
            gen = torch.Generator(device="cpu").manual_seed(int(job["seed"]))
            dist.barrier()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(local_gpu)
                torch.cuda.synchronize(local_gpu)
            t0 = time.perf_counter()
            lat = pipe_dit.denoise_latents(
                cond_bundle,
                num_frames=int(job["aligned_num_frames"]),
                height=int(job["height"]),
                width=int(job["width"]),
                num_inference_steps=int(job["steps"]),
                generator=gen,
                dit_cfg={
                    **cfg.model,
                    "stage2_block_swap_blocks": eff_swap,
                    "usp_rank": rank,
                    "usp_world_size": world_size,
                    "usp_gpus": dit_gpus,
                    "heads_per_rank": int(placement_dict["heads_per_rank"]),
                    "use_fp8_all_to_all": bool(placement_dict["use_fp8_all_to_all"]),
                    "parallel_mode": placement_dict["mode"],
                    "lora_checkpoint": cfg.acceleration.get("lora_checkpoint"),
                },
                step_cfg={
                    "num_inference_steps": int(job["steps"]),
                    "num_frames": int(job["aligned_num_frames"]),
                    "seed": int(job["seed"]),
                    "video_shift": float(cfg.inference.get("video_shift", 12.0)),
                    "audio_shift": float(cfg.inference.get("audio_shift", 3.0)),
                    "attention_backend": cfg.acceleration.get("attention_backend", "sdpa"),
                    "cache_mode": cfg.acceleration.get("cache_mode", "none"),
                },
                unload_after=False,
            )
            if use_cuda:
                torch.cuda.synchronize(local_gpu)
                s2_peaks[idx] = torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0)
            dist.barrier()
            s2_times[idx] = time.perf_counter() - t0
            latents_list.append(lat)

        release_stage_memory(pipe_dit.components, ("transformer",), device=dit_dev)
        if getattr(pipe_dit, "_block_swap_mgr", None) is not None:
            pipe_dit._block_swap_mgr.detach()
            pipe_dit._block_swap_mgr = None
        del pipe_dit
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

        # ---- Stage 3: Persistent warm Multi-GPU Spatial Tile-Parallel FP16-Accum Video VAE + Audio VAE ----
        pipe_vae = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root,
            device=dit_dev,
            allow_synthetic_fallback=False,
            output_dir=out_root,
        )
        video_vae = pipe_vae._load_video_vae_only(None)
        if hasattr(video_vae, "enable_tiling"):
            video_vae.enable_tiling()
        v_dtype = next(video_vae.post_quant_conv.parameters()).dtype if hasattr(video_vae, "post_quant_conv") else torch.float16
        v_cfg = getattr(video_vae, "config", None)
        audio_vae = pipe_vae._load_audio_vae_only(None) if rank == 0 else None
        if audio_vae is not None and use_cuda:
            audio_vae = audio_vae.to(device=f"cuda:{enc_gpu}", dtype=torch.float32)

        tile_bsz_dist = max(1, int(cfg.lifecycle.get("vae_tile_batch_size", 0)) or (28 // world_size))
        use_nvenc = bool(cfg.lifecycle.get("use_nvenc", True))
        use_fp16_acc = bool(cfg.lifecycle.get("vae_fp16_accumulation", True))

        results: list[dict[str, Any]] = []
        for idx, (job, lat) in enumerate(zip(jobs, latents_list)):
            dist.barrier()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats(local_gpu)
                torch.cuda.synchronize(local_gpu)
            t0 = time.perf_counter()

            with torch.no_grad():
                v_lat = lat.video_latents.to(device=dit_dev, dtype=v_dtype)
                if v_cfg is not None and getattr(v_cfg, "latents_mean", None) is not None:
                    l_mean = torch.tensor(v_cfg.latents_mean, device=dit_dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
                    l_std = torch.tensor(v_cfg.latents_std, device=dit_dev, dtype=v_dtype).view(1, -1, 1, 1, 1)
                    v_lat = v_lat * l_std + l_mean

                prev_fp16_acc = None
                if use_fp16_acc and use_cuda and hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
                    prev_fp16_acc = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
                    torch.backends.cuda.matmul.allow_fp16_accumulation = True
                try:
                    vid_u8_cpu = decode_video_distributed_uint8(
                        video_vae,
                        v_lat,
                        dist.group.WORLD,
                        rank,
                        world_size,
                        tile_batch_size=tile_bsz_dist,
                    )
                finally:
                    if prev_fp16_acc is not None:
                        torch.backends.cuda.matmul.allow_fp16_accumulation = prev_fp16_acc
                del v_lat

            if use_cuda:
                torch.cuda.synchronize(local_gpu)
                s3_peak = torch.cuda.max_memory_allocated(local_gpu) / (1024.0 * 1024.0)
            else:
                s3_peak = 0.0

            if rank == 0:
                assert vid_u8_cpu is not None and audio_vae is not None
                stem = str(job["prompt_id"])
                video_path = out_root / f"{stem}.mp4"
                audio_path = out_root / f"{stem}.wav"
                muxed_path = out_root / f"{stem}_av.mp4"
                nvenc_ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="h3_usp_nvenc")
                nvenc_fut = nvenc_ex.submit(
                    _write_video_mp4,
                    vid_u8_cpu,
                    video_path,
                    fps=int(job["fps"]),
                    use_nvenc=use_nvenc,
                    gpu_index=enc_gpu if use_cuda else 0,
                )
                try:
                    with torch.no_grad():
                        a_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
                        a_lat = lat.audio_latents.to(device=a_dev, dtype=torch.float32)
                        a_cfg = getattr(audio_vae, "config", None)
                        if a_cfg is not None and getattr(a_cfg, "latents_mean", None) is not None:
                            a_mean = torch.tensor(a_cfg.latents_mean, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                            a_std = torch.tensor(a_cfg.latents_std, device=a_dev, dtype=torch.float32).view(1, -1, 1)
                            a_lat = a_lat * a_std + a_mean
                        aud = audio_vae.decode(a_lat, return_dict=False)[0]
                        audio_tensor = aud.float().permute(1, 0, 2).cpu()
                        del a_lat, aud
                    _write_audio_wav(audio_tensor, audio_path, sampling_rate=32000)
                    nvenc_fut.result()
                    _mux_av_mp4(video_path, audio_path, muxed_path)
                finally:
                    nvenc_ex.shutdown(wait=True)

                s3_time = time.perf_counter() - t0
                if s3_eta_shared is not None:
                    # Update EMA warm video decode time & mark idle until next item
                    prev_ema = float(s3_eta_shared[1])
                    s3_eta_shared[1] = s3_time if prev_ema <= 0.1 else (0.5 * prev_ema + 0.5 * s3_time)
                    s3_eta_shared[2] = 0.0
                e2e_s = s1_times[idx] + s2_times[idx] + s3_time
                steps_n = int(job["steps"])
                h_px, w_px = int(job["height"]), int(job["width"])
                n_fr = int(job["aligned_num_frames"])
                dur_s = n_fr / max(1.0, float(job["fps"]))
                mp_per_min = ((h_px * w_px / 1e6) * dur_s) / max(1e-6, e2e_s / 60.0)
                host_ram_hwm_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                telem = {
                    "stage1_vram_peak_mib": round(s1_peaks[idx], 2),
                    "stage2_vram_peak_mib": round(s2_peaks[idx], 2),
                    "stage3_vram_peak_mib": round(s3_peak, 2),
                    "overall_vram_peak_mib": round(max(s1_peaks[idx], s2_peaks[idx], s3_peak), 2),
                    "host_ram_peak_mib": round(host_ram_hwm_mib, 2),
                    "stage1_latency_s": round(s1_times[idx], 4),
                    "stage2_latency_s": round(s2_times[idx], 4),
                    "stage3_latency_s": round(s3_time, 4),
                    "e2e_latency_s": round(e2e_s, 4),
                    "ttff_s": round(e2e_s, 4),
                    "dit_s_per_nfe": round(s2_times[idx] / max(1, steps_n), 4),
                    "throughput_mp_s_per_min": round(mp_per_min, 4),
                    "pcie_offload_ms": 0.0,
                }
                results.append({
                    "prompt_id": stem,
                    "prompt": job["prompt"],
                    "seed": int(job["seed"]),
                    "profile_name": cfg.profile_name,
                    "placement": placement_dict,
                    "video_path": str(video_path),
                    "audio_path": str(audio_path),
                    "muxed_mp4_path": str(muxed_path),
                    "aligned_num_frames": n_fr,
                    "audio_latent_frames": int(job["audio_latent_frames"]),
                    "telemetry": telem,
                    "status": "ok",
                })
            dist.barrier()

        release_stage_memory({"video_vae": video_vae, "audio_vae": audio_vae}, ("video_vae", "audio_vae"), device=dit_dev)
        if rank == 0:
            result_queue.put(results)
        if dist.is_initialized():
            dist.destroy_process_group()
    except BaseException:
        raise


def _ulysses_sp_rank_worker(
    rank: int,
    world_size: int,
    master_port: int,
    placement_dict: dict[str, Any],
    profile_dict: dict[str, Any],
    job_dict: dict[str, Any],
    result_queue: Any,
) -> None:
    """Top-level picklable distributed Ulysses SP worker executed across GPU 1..4 (or 1+2 PIX)."""
    enforce_home_env(project_root=job_dict["project_root"])
    dit_gpus: list[int] = list(placement_dict["dit_gpus"])
    enc_gpu: int = int(placement_dict["encoder_vae_gpu"])
    local_gpu = dit_gpus[rank]

    use_cuda = bool(torch is not None and torch.cuda.is_available())
    if use_cuda:
        torch.cuda.set_device(local_gpu)

    backend = "nccl" if use_cuda else "gloo"
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        cfg = DeployProfileConfig(**profile_dict)
        out_root = Path(job_dict["output_dir"])
        all_devs = sorted(set([enc_gpu] + dit_gpus))
        tracker = TelemetryTracker(device_indices=all_devs)
        tracker.begin_run()

        cond_payload: list[Any] = [None]
        if rank == 0:
            enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
            pipe_enc = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=job_dict["project_root"],
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            with tracker.track_stage(1):
                cond = pipe_enc.encode_conditions(
                    prompt=job_dict["prompt"],
                    backend_cfg=cfg.model,
                )
            cond_payload[0] = {
                "prompt_embeds": cond.prompt_embeds.cpu(),
                "text_token_tags": cond.text_token_tags.cpu(),
                "condition_latents": [t.cpu() for t in cond.condition_latents],
                "audio_condition_latents": [t.cpu() for t in cond.audio_condition_latents],
                "metadata": cond.metadata,
            }
        dist.broadcast_object_list(cond_payload, src=0)

        c_obj = cond_payload[0]
        cond_bundle = ConditioningBundle(
            prompt_embeds=c_obj["prompt_embeds"],
            text_token_tags=c_obj["text_token_tags"],
            condition_latents=c_obj["condition_latents"],
            audio_condition_latents=c_obj["audio_condition_latents"],
            metadata=c_obj["metadata"],
        )

        dit_dev = f"cuda:{local_gpu}" if use_cuda else "cpu"
        pipe_dit = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=job_dict["project_root"],
            device=dit_dev,
            allow_synthetic_fallback=False,
            usp_group=dist.group.WORLD,
            usp_rank=rank,
            usp_world_size=world_size,
            use_fp8_all_to_all=bool(placement_dict["use_fp8_all_to_all"]),
            output_dir=out_root,
        )
        gen = torch.Generator(device="cpu").manual_seed(int(job_dict["seed"]))
        q_mode = str(cfg.model.get("quant_mode", "pruned_bf16"))
        cfg_swap = int(cfg.lifecycle.get("stage2_block_swap_blocks", 0))
        eff_swap = max(cfg_swap, 26) if q_mode in ("bf16", "pruned_bf16") else cfg_swap
        with tracker.track_stage(2):
            latents = pipe_dit.denoise_latents(
                cond_bundle,
                num_frames=int(job_dict["aligned_num_frames"]),
                height=int(job_dict["height"]),
                width=int(job_dict["width"]),
                num_inference_steps=int(job_dict["steps"]),
                generator=gen,
                dit_cfg={
                    **cfg.model,
                    "stage2_block_swap_blocks": eff_swap,
                    "usp_rank": rank,
                    "usp_world_size": world_size,
                    "usp_gpus": dit_gpus,
                    "heads_per_rank": int(placement_dict["heads_per_rank"]),
                    "use_fp8_all_to_all": bool(placement_dict["use_fp8_all_to_all"]),
                    "parallel_mode": placement_dict["mode"],
                    "qat_lora_merged": bool(cfg.acceleration.get("qat_lora_merged", False)),
                    "custom_ddmd_lora": bool(cfg.acceleration.get("custom_ddmd_lora", False)),
                    "lora_checkpoint": cfg.acceleration.get("lora_checkpoint"),
                },
                step_cfg={
                    "num_inference_steps": int(job_dict["steps"]),
                    "num_frames": int(job_dict["aligned_num_frames"]),
                    "seed": int(job_dict["seed"]),
                    "video_shift": float(cfg.inference.get("video_shift", 12.0)),
                    "audio_shift": float(cfg.inference.get("audio_shift", 3.0)),
                    "attention_backend": cfg.acceleration.get("attention_backend", "sdpa"),
                    "cache_mode": cfg.acceleration.get("cache_mode", "none"),
                },
            )

        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
            check_stage_released(local_gpu, max_allowed_allocated_mib=512.0, strict=False)

        if rank == 0:
            enc_dev = f"cuda:{enc_gpu}" if use_cuda else "cpu"
            pipe_vae = LifecyclePipeline.from_profile_dict(
                profile_dict,
                project_root=job_dict["project_root"],
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_root,
            )
            with tracker.track_stage(3):
                av_out = pipe_vae.decode_av(
                    latents,
                    output_stem=job_dict["prompt_id"],
                    vae_cfg={
                        "output_dir": str(out_root),
                        "sample_id": job_dict["prompt_id"],
                        "tiled_video_vae": bool(cfg.lifecycle.get("stage3_tiled_video_vae", True)),
                        "audio_vae_dtype": "float32",
                        "fps": int(job_dict["fps"]),
                    },
                )
            rec = tracker.end_run(
                height=int(job_dict["height"]),
                width=int(job_dict["width"]),
                num_frames=int(job_dict["aligned_num_frames"]),
                fps=int(job_dict["fps"]),
                num_inference_steps=int(job_dict["steps"]),
            )
            v_path = getattr(av_out, "video_path", None)
            a_path = getattr(av_out, "audio_path", None)
            m_path = getattr(av_out, "muxed_mp4_path", None)
            result_queue.put({
                "prompt_id": job_dict["prompt_id"],
                "prompt": job_dict["prompt"],
                "seed": int(job_dict["seed"]),
                "profile_name": cfg.profile_name,
                "placement": placement_dict,
                "video_path": str(v_path) if v_path is not None else None,
                "audio_path": str(a_path) if a_path is not None else None,
                "muxed_mp4_path": str(m_path) if m_path is not None else None,
                "aligned_num_frames": int(job_dict["aligned_num_frames"]),
                "audio_latent_frames": int(job_dict["audio_latent_frames"]),
                "telemetry": rec.to_dict(),
                "status": "ok",
            })
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class MultiGPURunner:
    """5x RTX 4090 Heterogeneous (1+4 PP4 / 1+4 USP / 1+2 PIX) & 5-GPU Batch-Parallel Runner."""

    def __init__(
        self,
        profile: DeployProfileConfig,
        *,
        project_root: Path | str = DEFAULT_PROJECT_ROOT,
        gpu_pool: GPUPool | None = None,
    ) -> None:
        enforce_home_env(project_root=project_root)
        self.project_root = validate_path_under_home(project_root)
        self.profile = profile
        self.profile.validate_invariants()
        self.gpu_pool = gpu_pool or GPUPool()

    def plan_heterogeneous(
        self,
        *,
        candidate_gpus: Sequence[int] | None = None,
        require_idle: bool = True,
        min_free_mib: float | None = None,
        prefer_fp8_all_to_all: bool | None = None,
        parallel_mode: str | None = None,
        allow_1plus2_pix_fallback: bool = True,
        allow_single_gpu_fallback: bool = False,
    ) -> MultiGPUPlacementPlan:
        """Probe GPUPool & topology to select 1+4 PP4, 1+4 Ulysses SP, or 1+2 intra-PIX placement."""
        statuses = self.gpu_pool.probe_gpus(double_poll=True)
        if candidate_gpus is not None:
            cand = set(candidate_gpus)
            statuses = [s for s in statuses if s.index in cand]
        topo = self.gpu_pool.probe_topology()
        req_free = float(min_free_mib if min_free_mib is not None else self.profile.require_free_mib)
        use_fp8 = (
            bool(prefer_fp8_all_to_all)
            if prefer_fp8_all_to_all is not None
            else bool(self.profile.topology.get("use_fp8_all_to_all", True))
        )
        mode = parallel_mode or str(self.profile.topology.get("parallel_mode", "ulysses_sequence_parallel"))
        return select_heterogeneous_placement(
            statuses,
            topo,
            num_heads=MINIMAX_H3_NUM_HEADS,
            num_layers=MINIMAX_H3_NUM_LAYERS,
            parallel_mode=mode,
            require_idle=require_idle,
            min_free_mib=req_free,
            prefer_fp8_all_to_all=use_fp8,
            allow_1plus2_pix_fallback=allow_1plus2_pix_fallback,
            allow_single_gpu_fallback=allow_single_gpu_fallback,
        )

    def run_pp4_batch_pipelined(
        self,
        prompts: Sequence[dict[str, Any]],
        *,
        output_dir: Path | str | None = None,
        candidate_gpus: Sequence[int] | None = None,
        microbatch_size: int = 4,
        dry_run: bool = False,
        skip_guards: bool = False,
    ) -> list[dict[str, Any]]:
        """Execute pipelined 1+4 PP4 (GPU 0 Enc/VAE + GPU 1..4 12+13+13+12) up to 4 prompts in flight."""
        if not prompts:
            return []
        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name
        )
        out_root.mkdir(parents=True, exist_ok=True)

        if dry_run and skip_guards:
            splits = compute_pp4_block_splits(MINIMAX_H3_NUM_LAYERS, 4)
            placement = MultiGPUPlacementPlan(
                mode="1plus4_pp4",
                encoder_vae_gpu=0,
                dit_gpus=[1, 2, 3, 4],
                heads_per_rank=MINIMAX_H3_NUM_HEADS,
                use_fp8_all_to_all=False,
                interconnect_summary=f"dry-run 1+4 PP4 (splits={splits})",
                block_splits=splits,
            )
        else:
            placement = self.plan_heterogeneous(
                candidate_gpus=candidate_gpus,
                require_idle=not skip_guards,
                parallel_mode="pipeline_4gpu",
            )

        fps = int(self.profile.inference.get("fps", 24))
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 20))

        jobs: list[dict[str, Any]] = []
        for i, p in enumerate(prompts):
            req_f = int(p.get("num_frames") or self.profile.inference.get("num_frames", 124))
            aligned_f = align_num_frames(req_f, 17, 5)
            aud_lat_f = audio_latent_num_frames(
                aligned_f,
                fps=fps,
                latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
            )
            jobs.append({
                "prompt_id": str(p.get("id", f"pp4_{i:03d}")),
                "prompt": str(p["prompt"]),
                "seed": int(p.get("seed", 42 + i)),
                "aligned_num_frames": aligned_f,
                "audio_latent_frames": aud_lat_f,
                "height": height,
                "width": width,
                "fps": fps,
                "steps": steps,
            })

        if dry_run:
            all_devs = sorted(set([placement.encoder_vae_gpu] + placement.dit_gpus))
            results: list[dict[str, Any]] = []
            for j in jobs:
                tracker = TelemetryTracker(device_indices=all_devs)
                tracker.begin_run()
                with tracker.track_stage(1):
                    pass
                with tracker.track_stage(2):
                    pass
                with tracker.track_stage(3):
                    pass
                rec = tracker.end_run(
                    height=j["height"],
                    width=j["width"],
                    num_frames=j["aligned_num_frames"],
                    fps=j["fps"],
                    num_inference_steps=j["steps"],
                )
                results.append({
                    "prompt_id": j["prompt_id"],
                    "prompt": j["prompt"],
                    "seed": j["seed"],
                    "profile_name": self.profile.profile_name,
                    "placement": placement.to_dict(),
                    "aligned_num_frames": j["aligned_num_frames"],
                    "audio_latent_frames": j["audio_latent_frames"],
                    "telemetry": rec.to_dict(),
                    "status": "dry_run",
                })
            return results

        if torch is None:
            raise RuntimeError("PyTorch is required for non-dry-run PP4 execution.")
        probe_runner = SingleGPURunner(self.profile, device_index=placement.encoder_vae_gpu, project_root=self.project_root)
        probe_runner._validate_required_weights_exist()

        mb_sz = max(1, int(microbatch_size))
        world_size = len(placement.dit_gpus)
        ctx = mp.get_context("spawn")
        all_results: list[dict[str, Any]] = []
        for s_idx in range(0, len(jobs), mb_sz):
            batch_jobs = jobs[s_idx : s_idx + mb_sz]
            master_port = _find_free_port()
            result_queue = ctx.Queue()
            torch.multiprocessing.spawn(
                _pp4_rank_worker,
                args=(
                    world_size,
                    master_port,
                    placement.to_dict(),
                    self.profile.to_dict(),
                    batch_jobs,
                    str(self.project_root),
                    str(out_root),
                    result_queue,
                ),
                nprocs=world_size,
                join=True,
            )
            all_results.extend(result_queue.get(timeout=60))
        return all_results

    def run_pp4_int8_ring_batch(
        self,
        prompts: Sequence[dict[str, Any]],
        *,
        output_dir: Path | str | None = None,
        candidate_gpus: Sequence[int] | None = None,
        microbatch_size: int = 8,
        dry_run: bool = False,
        skip_guards: bool = False,
    ) -> list[dict[str, Any]]:
        """PROP-29: Persistent 1+4 PP4-INT8 continuous inter-step ring pipelining + co-resident 4-GPU VAE."""
        if not prompts:
            return []
        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name,
            allow_missing=True,
        )
        out_root.mkdir(parents=True, exist_ok=True)

        placement = self.plan_heterogeneous(
            candidate_gpus=candidate_gpus,
            require_idle=not (dry_run or skip_guards),
            min_free_mib=0.0 if (dry_run or skip_guards) else float(self.profile.require_free_mib),
            prefer_fp8_all_to_all=False,
            parallel_mode="pipeline_4gpu",
            allow_single_gpu_fallback=dry_run,
        )
        fps = int(self.profile.inference.get("fps", 24))
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 5))
        jobs: list[dict[str, Any]] = []
        for i, p in enumerate(prompts):
            req_f = int(p.get("num_frames", self.profile.inference.get("num_frames", 124)))
            aligned_f = align_num_frames(req_f, 17, 5)
            aud_lat_f = audio_latent_num_frames(
                aligned_f,
                fps=fps,
                latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
            )
            jobs.append({
                "prompt_id": str(p.get("id", f"pp4r_{i:03d}")),
                "prompt": str(p["prompt"]),
                "seed": int(p.get("seed", 42 + i)),
                "aligned_num_frames": aligned_f,
                "audio_latent_frames": aud_lat_f,
                "height": height,
                "width": width,
                "fps": fps,
                "steps": steps,
            })

        if dry_run:
            return self.run_pp4_batch_pipelined(
                prompts,
                output_dir=out_root,
                candidate_gpus=candidate_gpus,
                microbatch_size=microbatch_size,
                dry_run=True,
                skip_guards=skip_guards,
            )

        if torch is None:
            raise RuntimeError("PyTorch is required for non-dry-run PP4-INT8 Ring execution.")
        probe_runner = SingleGPURunner(self.profile, device_index=placement.encoder_vae_gpu, project_root=self.project_root)
        probe_runner._validate_required_weights_exist()

        world_size = len(placement.dit_gpus)
        master_port = _find_free_port()
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        torch.multiprocessing.spawn(
            _pp4_int8_ring_rank_worker,
            args=(
                world_size,
                master_port,
                placement.to_dict(),
                self.profile.to_dict(),
                jobs,
                max(1, int(microbatch_size)),
                str(self.project_root),
                str(out_root),
                result_queue,
            ),
            nprocs=world_size,
            join=True,
        )
        return result_queue.get(timeout=180)

    def run_ulysses_sp_batch(
        self,
        prompts: Sequence[dict[str, Any]],
        *,
        output_dir: Path | str | None = None,
        candidate_gpus: Sequence[int] | None = None,
        prefer_fp8_all_to_all: bool | None = None,
        dry_run: bool = False,
        skip_guards: bool = False,
    ) -> list[dict[str, Any]]:
        """PROP-27B: Persistent warm multi-prompt INT8 Ulysses SP + SpargeSage + Tile-Parallel VAE."""
        if not prompts:
            return []
        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name
        )
        out_root.mkdir(parents=True, exist_ok=True)
        use_fp8 = (
            bool(prefer_fp8_all_to_all)
            if prefer_fp8_all_to_all is not None
            else bool(self.profile.topology.get("use_fp8_all_to_all", True))
        )
        placement = self.plan_heterogeneous(
            candidate_gpus=candidate_gpus,
            require_idle=not skip_guards,
            prefer_fp8_all_to_all=use_fp8,
            parallel_mode="ulysses_sequence_parallel",
        )
        fps = int(self.profile.inference.get("fps", 24))
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 20))

        jobs: list[dict[str, Any]] = []
        for i, p in enumerate(prompts):
            req_f = int(p.get("num_frames") or self.profile.inference.get("num_frames", 124))
            aligned_f = align_num_frames(req_f, 17, 5)
            aud_lat_f = audio_latent_num_frames(
                aligned_f,
                fps=fps,
                latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
            )
            jobs.append({
                "prompt_id": str(p.get("id", f"usp_{i:03d}")),
                "prompt": str(p["prompt"]),
                "seed": int(p.get("seed", 42 + i)),
                "aligned_num_frames": aligned_f,
                "audio_latent_frames": aud_lat_f,
                "height": height,
                "width": width,
                "fps": fps,
                "steps": steps,
            })

        if dry_run:
            return [
                self.run_heterogeneous_prompt(
                    prompt=j["prompt"],
                    prompt_id=j["prompt_id"],
                    seed=j["seed"],
                    num_frames=j["aligned_num_frames"],
                    output_dir=out_root,
                    candidate_gpus=candidate_gpus,
                    prefer_fp8_all_to_all=use_fp8,
                    dry_run=True,
                    skip_guards=skip_guards,
                )
                for j in jobs
            ]

        if torch is None:
            raise RuntimeError("PyTorch is required for non-dry-run Ulysses SP execution.")
        probe_runner = SingleGPURunner(self.profile, device_index=placement.encoder_vae_gpu, project_root=self.project_root)
        probe_runner._validate_required_weights_exist()

        world_size = len(placement.dit_gpus)
        master_port = _find_free_port()
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        torch.multiprocessing.spawn(
            _ulysses_sp_batch_rank_worker,
            args=(
                world_size,
                master_port,
                placement.to_dict(),
                self.profile.to_dict(),
                jobs,
                str(self.project_root),
                str(out_root),
                result_queue,
            ),
            nprocs=world_size,
            join=True,
        )
        return result_queue.get(timeout=120)

    def run_heterogeneous_prompt(
        self,
        *,
        prompt: str,
        prompt_id: str = "usp_01",
        seed: int = 42,
        num_frames: int | None = None,
        output_dir: Path | str | None = None,
        candidate_gpus: Sequence[int] | None = None,
        prefer_fp8_all_to_all: bool | None = None,
        dry_run: bool = False,
        skip_guards: bool = False,
    ) -> dict[str, Any]:
        """Run 1+4 (PP4 or Ulysses SP) or 1+2 PIX fallback for a single prompt."""
        mode = str(self.profile.topology.get("parallel_mode", "ulysses_sequence_parallel"))
        if mode == "pipeline_4gpu":
            res_list = self.run_pp4_batch_pipelined(
                [{"id": prompt_id, "prompt": prompt, "seed": seed, "num_frames": num_frames}],
                output_dir=output_dir,
                candidate_gpus=candidate_gpus,
                microbatch_size=1,
                dry_run=dry_run,
                skip_guards=skip_guards,
            )
            return res_list[0]

        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name
        )
        out_root.mkdir(parents=True, exist_ok=True)

        req_frames = int(num_frames if num_frames is not None else self.profile.inference.get("num_frames", 124))
        aligned_f = align_num_frames(req_frames, 17, 5)
        fps = int(self.profile.inference.get("fps", 24))
        aud_lat_f = audio_latent_num_frames(
            aligned_f,
            fps=fps,
            latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
        )
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 20))

        use_fp8 = (
            bool(prefer_fp8_all_to_all)
            if prefer_fp8_all_to_all is not None
            else bool(self.profile.topology.get("use_fp8_all_to_all", True))
        )

        if dry_run and skip_guards:
            placement = MultiGPUPlacementPlan(
                mode="1plus4_usp",
                encoder_vae_gpu=0,
                dit_gpus=[1, 2, 3, 4],
                heads_per_rank=MINIMAX_H3_NUM_HEADS // 4,
                use_fp8_all_to_all=use_fp8,
                interconnect_summary="dry-run 1+4 Ulysses SP (56 heads -> 14 heads/rank)",
            )
        else:
            placement = self.plan_heterogeneous(
                candidate_gpus=candidate_gpus,
                require_idle=not skip_guards,
                prefer_fp8_all_to_all=use_fp8,
            )

        if dry_run:
            all_devs = sorted(set([placement.encoder_vae_gpu] + placement.dit_gpus))
            tracker = TelemetryTracker(device_indices=all_devs)
            tracker.begin_run()
            with tracker.track_stage(1):
                pass
            with tracker.track_stage(2):
                pass
            with tracker.track_stage(3):
                pass
            rec = tracker.end_run(
                height=height,
                width=width,
                num_frames=aligned_f,
                fps=fps,
                num_inference_steps=steps,
            )
            return {
                "prompt_id": prompt_id,
                "prompt": prompt,
                "seed": seed,
                "profile_name": self.profile.profile_name,
                "placement": placement.to_dict(),
                "aligned_num_frames": aligned_f,
                "audio_latent_frames": aud_lat_f,
                "telemetry": rec.to_dict(),
                "status": "dry_run",
            }

        probe_runner = SingleGPURunner(self.profile, device_index=placement.encoder_vae_gpu, project_root=self.project_root)
        probe_runner._validate_required_weights_exist()

        world_size = len(placement.dit_gpus)
        master_port = _find_free_port()
        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        job_dict = {
            "project_root": str(self.project_root),
            "prompt": prompt,
            "prompt_id": prompt_id,
            "seed": seed,
            "aligned_num_frames": aligned_f,
            "audio_latent_frames": aud_lat_f,
            "height": height,
            "width": width,
            "fps": fps,
            "steps": steps,
            "output_dir": str(out_root),
        }
        if torch is None:
            raise RuntimeError("PyTorch is required for non-dry-run multi-GPU execution.")

        torch.multiprocessing.spawn(
            _ulysses_sp_rank_worker,
            args=(
                world_size,
                master_port,
                placement.to_dict(),
                self.profile.to_dict(),
                job_dict,
                result_queue,
            ),
            nprocs=world_size,
            join=True,
        )
        return result_queue.get(timeout=30)

    def run_batch_parallel(
        self,
        prompts: Sequence[dict[str, Any]],
        *,
        profile_path: Path | str,
        output_dir: Path | str,
        candidate_gpus: Sequence[int] | None = None,
        require_idle: bool = True,
        dry_run: bool = False,
        use_processes: bool = True,
    ) -> list[dict[str, Any]]:
        """Saturate all eligible idle GPUs concurrently for independent prompt shards."""
        out_root = validate_path_under_home(Path(output_dir))
        out_root.mkdir(parents=True, exist_ok=True)
        tasks = [
            {
                "profile_path": str(profile_path),
                "prompt": p["prompt"],
                "prompt_id": str(p.get("id", f"item_{i:03d}")),
                "seed": int(p.get("seed", 42 + i)),
                "num_frames": p.get("num_frames"),
                "output_dir": str(out_root),
                "skip_pool_lock": True,
                "skip_mem_guard": False,
                "dry_run": dry_run,
            }
            for i, p in enumerate(prompts)
        ]
        if dry_run and not use_processes:
            return _batch_worker_entry(0, tasks)
        shard_results = self.gpu_pool.run_parallel_workers(
            tasks,
            _batch_worker_entry,
            candidate_gpus=candidate_gpus,
            min_free_mib=self.profile.require_free_mib if not dry_run else 0.0,
            require_idle=require_idle,
            use_processes=use_processes,
        )
        merged: list[dict[str, Any]] = []
        for sr in shard_results:
            merged.extend(sr)
        return merged


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MiniMax-H3 5x RTX 4090 Multi-GPU Runner (1+4 PP4 / 1+4 Ulysses SP / 1+2 PIX / 5-GPU Batch Pool)"
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=str(DEFAULT_PROJECT_ROOT / "configs/deploy/multi_5x4090_usp_bf16.yaml"),
        help="Deployment profile YAML path",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["pipeline_4gpu", "1plus4_usp", "1plus2_pix", "batch_pool"],
        default="1plus4_usp",
        help="Multi-GPU execution mode",
    )
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4", help="Comma-separated candidate GPU indices")
    parser.add_argument("--prompt", type=str, default="A blacksmith strikes a glowing horseshoe with sparks and clangs.", help="Input prompt")
    parser.add_argument("--prompt-id", type=str, default="usp_01", help="Sample ID")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--fp8-all-to-all", action="store_true", default=None, help="Override: enable FP8 e4m3fn Ulysses All-to-All")
    parser.add_argument("--no-fp8-all-to-all", dest="fp8_all_to_all", action="store_false", help="Override: disable FP8 All-to-All")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory under /home/chikaitian/")
    parser.add_argument("--skip-guards", action="store_true", help="Skip live nvidia-smi idle check (for dry-run/test)")
    parser.add_argument("--dry-run", action="store_true", help="Validate placement, sharding, and telemetry without weights")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = DeployProfileConfig.from_yaml(args.profile)
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    runner = MultiGPURunner(cfg)
    if args.mode == "pipeline_4gpu":
        res: Any = runner.run_pp4_batch_pipelined(
            [{"id": args.prompt_id, "prompt": args.prompt, "seed": args.seed}],
            output_dir=args.output_dir,
            candidate_gpus=gpus,
            dry_run=args.dry_run,
            skip_guards=args.skip_guards,
        )
    elif args.mode == "batch_pool":
        res = runner.run_batch_parallel(
            [{"id": args.prompt_id, "prompt": args.prompt, "seed": args.seed}],
            profile_path=args.profile,
            output_dir=args.output_dir or str(DEFAULT_PROJECT_ROOT / "outputs/deploy/batch_pool"),
            candidate_gpus=gpus,
            require_idle=not args.skip_guards,
            dry_run=args.dry_run,
            use_processes=not args.dry_run,
        )
    else:
        res = runner.run_heterogeneous_prompt(
            prompt=args.prompt,
            prompt_id=args.prompt_id,
            seed=args.seed,
            output_dir=args.output_dir,
            candidate_gpus=gpus,
            prefer_fp8_all_to_all=args.fp8_all_to_all,
            dry_run=args.dry_run,
            skip_guards=args.skip_guards,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
