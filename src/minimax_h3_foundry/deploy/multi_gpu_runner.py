"""Multi-GPU deployment runner for 5x RTX 4090:
1. Heterogeneous 1+4 stage-split (GPU 0 Enc/Dual-VAE + GPU 1..4 4-way Ulysses SP w/ FP8 All-to-All)
2. Dynamic 1+2 intra-PIX fallback when 2 GPUs are occupied by external jobs
3. Elastic 5-GPU batch-parallel worker pool via GPUPool
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import socket
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from minimax_h3_foundry.deploy.single_gpu_runner import (
    DeployProfileConfig,
    SingleGPURunner,
)
from minimax_h3_foundry.models.lifecycle_pipeline import (
    LifecycleConfig,
    LifecyclePipeline,
    align_num_frames,
    audio_latent_num_frames,
    resolve_canvas_size,
)
from minimax_h3_foundry.utils.env_guard import DEFAULT_PROJECT_ROOT, enforce_home_env, validate_path_under_home
from minimax_h3_foundry.utils.gpu_pool import ContentionError, GPUPool, GPUStatus
from minimax_h3_foundry.utils.telemetry import TelemetryTracker, check_stage_released

try:
    import torch
    import torch.distributed as dist
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]


MINIMAX_H3_NUM_HEADS = 56
MINIMAX_H3_HEAD_DIM = 128


@dataclass
class MultiGPUPlacementPlan:
    """Resolved execution topology after live GPUPool & PCIe/NUMA checks."""

    mode: str  # "1plus4_usp" | "1plus2_pix" | "batch_pool" | "single_gpu_fallback"
    encoder_vae_gpu: int
    dit_gpus: list[int]
    heads_per_rank: int
    use_fp8_all_to_all: bool
    interconnect_summary: str
    diagnostics: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_heterogeneous_placement(
    statuses: Sequence[GPUStatus],
    topo: dict[tuple[int, int], str] | None = None,
    *,
    num_heads: int = MINIMAX_H3_NUM_HEADS,
    require_idle: bool = True,
    min_free_mib: float = 18000.0,
    prefer_fp8_all_to_all: bool = True,
    allow_1plus2_pix_fallback: bool = True,
    allow_single_gpu_fallback: bool = False,
) -> MultiGPUPlacementPlan:
    """Choose 1+4 Ulysses SP, 1+2 intra-PIX fallback, or raise ContentionError."""
    eligible = [
        s
        for s in statuses
        if s.satisfies(require_idle=require_idle, min_free_mib=min_free_mib)
    ]
    eligible_ids = [s.index for s in eligible]
    diag = "\n".join(s.diagnostic_line() for s in statuses)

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
        pix_pair: tuple[int, int] | None = None
        candidates: list[tuple[int, int]] = []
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
        f"(eligible={eligible_ids}, min_free_mib={min_free_mib:.0f}, require_idle={require_idle}):\n{diag}"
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
            # Pool already locked/allocated GPUs centrally; NEVER skip 16GB mem_fraction guard!
            skip_pool_lock=bool(item.get("skip_pool_lock", True)),
            skip_mem_guard=bool(item.get("skip_mem_guard", False)),
            dry_run=bool(item.get("dry_run", False)),
        )
        results.append(res.to_dict())
    return results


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

        # Rank 0 runs Stage 1 on encoder_vae_gpu and broadcasts ConditioningBundle to SP ranks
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

        from minimax_h3_foundry.models.lifecycle_pipeline import ConditioningBundle

        c_obj = cond_payload[0]
        cond_bundle = ConditioningBundle(
            prompt_embeds=c_obj["prompt_embeds"],
            text_token_tags=c_obj["text_token_tags"],
            condition_latents=c_obj["condition_latents"],
            audio_condition_latents=c_obj["audio_condition_latents"],
            metadata=c_obj["metadata"],
        )

        # Stage 2 on SP rank `local_gpu`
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
        # Pruned BF16 DiT is 40.23 GB; Ulysses shards sequence/heads, so auto-enable BlockSwap
        # when BF16 runs on 24 GB RTX 4090s unless explicitly overridden.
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

        # Rank 0 runs Stage 3 Dual VAE decode on encoder_vae_gpu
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
    """5x RTX 4090 Heterogeneous (1+4 USP / 1+2 PIX) & 5-GPU Batch-Parallel Runner."""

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
        allow_1plus2_pix_fallback: bool = True,
        allow_single_gpu_fallback: bool = False,
    ) -> MultiGPUPlacementPlan:
        """Probe GPUPool & topology to select 1+4 Ulysses SP or 1+2 intra-PIX placement."""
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
        return select_heterogeneous_placement(
            statuses,
            topo,
            num_heads=MINIMAX_H3_NUM_HEADS,
            require_idle=require_idle,
            min_free_mib=req_free,
            prefer_fp8_all_to_all=use_fp8,
            allow_1plus2_pix_fallback=allow_1plus2_pix_fallback,
            allow_single_gpu_fallback=allow_single_gpu_fallback,
        )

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
        """Run 1+4 (GPU 0 Enc/VAE + GPU 1..4 Ulysses SP) or 1+2 PIX fallback."""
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

        # Fail loudly on missing model weights before spawning distributed workers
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
                # Pool guards devices centrally; workers keep 16GB mem_fraction guard active!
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
        description="MiniMax-H3 5x RTX 4090 Multi-GPU Runner (1+4 Ulysses SP / 1+2 PIX / 5-GPU Batch Pool)"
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
        choices=["1plus4_usp", "1plus2_pix", "batch_pool"],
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
    if args.mode == "batch_pool":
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
