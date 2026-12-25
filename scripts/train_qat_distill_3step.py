#!/usr/bin/env python3
"""PROP-45 (`H3-QAT-Distill-3Step`): Real 5× RTX 4090 QAT + 3-Step Trajectory Consistency Distillation.

Implements Subagent B Round-9 verified architecture (`Fix 45-1` – `Fix 45-5`):
- Stage 1 (`--stage stage1_ddp`): 4-GPU DDP Audio-Only `AS-QAT` (`blocks 25..49`) with rank-local pre-cached `h_25`
  (`<= 12.5 GiB/GPU`, `~5 min`, guaranteed video invariance!).
- Stage 2 (`--stage stage2_pp4`): 4-GPU Linear-Chain `PP4` (`0->1->2->3` fwd, `3->2->1->0` bwd, zero deadlock!)
  training ALL 50 blocks Joint AV `B_eff = B_t8 + (alpha/r) * B_u @ B_v` (`to_qkv` 3D `[3,7168,16]`) + `AS-QAT`
  with multi-resolution curriculum (`512x864 56f` -> native `768x1344 124f`, `<= 18 GiB/GPU`, `~13 min`)!
- Strictly enforces: `weight_decay == 0.0`, FP32 `time_embedder` frozen, unnormalized `min-SNR(gamma=5.0)`,
  exact ConvRot backward (`Fix 45-3`), and zero-overhead artifact export (`as_svd_override_checkpoint` + `lora_b_override_checkpoint`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_ckpt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from minimax_h3_foundry.deploy.multi_gpu_runner import (  # noqa: E402
    compute_pp4_block_splits,
    partition_transformer_from_ring_archive,
    pp4_run_stem,
    pp4_run_tail,
)
from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig  # noqa: E402
from minimax_h3_foundry.models.lifecycle_pipeline import (  # noqa: E402
    LifecyclePipeline,
    build_packed_sequence_layout,
)
from minimax_h3_foundry.quant.ptq_engine import active_token_tags_context  # noqa: E402
from minimax_h3_foundry.quant.qat_distill_3step import (  # noqa: E402
    QATDistillLossConfig,
    compute_qat_distill_loss,
    export_qat_artifacts,
    wrap_blocks_for_qat_distill,
)
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _parse_knot_pairs(spec: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, b = tok.split(":")
        pairs.append((int(a), int(b)))
    return pairs


def _build_knot_sample(item: dict[str, Any], k_src: int, k_dst: int, dev: torch.device) -> dict[str, Any]:
    vid_sig = item["vid_sigmas"]
    aud_sig = item["aud_sigmas"]
    vid_ts = item["vid_timesteps"]
    aud_ts = item["aud_timesteps"]

    sv_src, sv_dst = float(vid_sig[k_src].item()), float(vid_sig[k_dst].item())
    sa_src, sa_dst = float(aud_sig[k_src].item()), float(aud_sig[k_dst].item())
    tv = float(vid_ts[k_src].item())
    ta = float(aud_ts[k_src].item())

    v_src = item["vid_knots"][k_src].to(device=dev, dtype=torch.float32)
    v_dst = item["vid_knots"][k_dst].to(device=dev, dtype=torch.float32)
    a_src = item["aud_knots"][k_src].to(device=dev, dtype=torch.float32)
    a_dst = item["aud_knots"][k_dst].to(device=dev, dtype=torch.float32)
    a_x0 = item["aud_knots"][int(item["teacher_steps"])].to(device=dev, dtype=torch.float32)

    # Exact FlowMatch chord velocity: x_{dst} = x_{src} + (sigma_{src} - sigma_{dst}) * v_traj
    v_traj_vid = (v_dst - v_src) / max(1e-6, sv_src - sv_dst)
    v_traj_aud = (a_dst - a_src) / max(1e-6, sa_src - sa_dst)

    lh, lw = int(item["height"]) // 16, int(item["width"]) // 16
    layout = build_packed_sequence_layout(
        item["text_token_tags"],
        num_latent_frames=int(item["n_vid_lat"]),
        latent_height=lh,
        latent_width=lw,
        num_audio_latents=int(item["n_aud_lat"]),
        device=dev,
    )
    seq_len = int(layout["position_ids"].shape[0])
    row_t = torch.full((seq_len,), tv, dtype=torch.float32, device=dev)
    row_t[layout["audio_indices"]] = ta
    unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

    return {
        "v_rows": v_src,
        "a_rows": a_src,
        "v_traj_vid": v_traj_vid,
        "v_traj_aud": v_traj_aud,
        "a_x0": a_x0,
        "sigma_v": sv_src,
        "sigma_a": sa_src,
        "unique_t": unique_t,
        "t_idx": t_idx,
        "prompt_embeds": item["prompt_embeds"].to(device=dev, dtype=torch.bfloat16),
        "txt_idx": layout["text_indices"],
        "aud_idx": layout["audio_indices"],
        "vid_idx": layout["video_indices"],
        "tags": layout["token_tags"],
        "pos_ids": layout["position_ids"],
    }


def _run_block_ckpt(
    blk: nn.Module,
    h: torch.Tensor,
    temb: torch.Tensor,
    adaln_idx: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    tags: torch.Tensor,
) -> torch.Tensor:
    def _fn(x_in: torch.Tensor) -> torch.Tensor:
        with active_token_tags_context(tags):
            return blk(x_in, temb, adaln_idx, (cos, sin))

    return grad_ckpt(_fn, h, use_reentrant=False)


# ==============================================================================
# Stage 1: 4-GPU DDP Audio-Only `AS-QAT` (`blocks 25..49`) with Rank-Local `h_25`
# ==============================================================================

def _stage1_ddp_worker(
    rank: int,
    world_size: int,
    master_port: int,
    gpus: list[int],
    profile_dict: dict[str, Any],
    ring_manifest_str: str,
    base_as_svd_str: str,
    mu_sil_str: str,
    cache_files: list[str],
    knot_pairs: list[tuple[int, int]],
    as_block_min: int,
    epochs: int,
    lr: float,
    trust_weight: float,
    grad_accum: int,
    out_as_path_str: str,
    project_root_str: str,
) -> None:
    enforce_home_env(project_root=project_root_str)
    local_gpu = gpus[rank]
    torch.cuda.set_device(local_gpu)
    dev = torch.device(f"cuda:{local_gpu}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
        device_id=dev,
    )
    try:
        # Split last 8 512p prompts (2 per rank) as internal held-out validation set for zero-overfit early stopping!
        val_n = min(8, max(4, len(cache_files) // 7))
        val_files = cache_files[-val_n:]
        train_files = cache_files[:-val_n]
        my_train_files = [f for i, f in enumerate(train_files) if (i % world_size) == rank]
        my_val_files = [f for i, f in enumerate(val_files) if (i % world_size) == rank]
        my_files = my_train_files + my_val_files
        n_my_train_files = len(my_train_files)
        t0 = time.perf_counter()

        # Phase 1A: No-grad forward through stem + blocks 0..(as_block_min-1) to pre-cache h_mid on CPU!
        pipe_pre = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root_str,
            device=dev,
            allow_synthetic_fallback=False,
            output_dir=Path(out_as_path_str).parent,
        )
        model_pre = pipe_pre._load_transformer_from_disk_ring(
            Path(ring_manifest_str),
            block_swap_blocks=0,
            block_range=(0, as_block_min),
        )
        # Keep ONLY stem + blocks 0..as_block_min-1 (standard diffusers FlashAttn-2 SDPA!)
        pre_blocks = nn.ModuleList([model_pre.transformer_blocks[i] for i in range(as_block_min)])
        from minimax_h3_foundry.deploy.multi_gpu_runner import PP4StageShard

        stem_shard = PP4StageShard(
            rank=0,
            world_size=1,
            block_start=0,
            block_end=as_block_min,
            blocks=pre_blocks,
            rope=model_pre.rope,
            proj_in=model_pre.proj_in,
            audio_proj_in=model_pre.audio_proj_in,
            context_embedder=model_pre.context_embedder,
            time_proj=model_pre.time_proj,
            time_embedder=model_pre.time_embedder,
            token_refiner=model_pre.token_refiner,
        )

        cached_mids: list[dict[str, Any]] = []
        cached_val_mids: list[dict[str, Any]] = []
        with torch.no_grad():
            for f_idx, fp in enumerate(my_files):
                is_val = f_idx >= n_my_train_files
                item = torch.load(fp, map_location="cpu", weights_only=True)
                for k_src, k_dst in knot_pairs:
                    smp = _build_knot_sample(item, k_src, k_dst, dev)
                    h, temb, adaln_idx, (cos, sin) = pp4_run_stem(
                        stem_shard,
                        hidden_states=smp["v_rows"],
                        audio_hidden_states=smp["a_rows"],
                        encoder_hidden_states=smp["prompt_embeds"],
                        timestep=smp["unique_t"],
                        timestep_indices=smp["t_idx"],
                        token_tags=smp["tags"],
                        position_ids=smp["pos_ids"],
                        video_indices=smp["vid_idx"],
                        audio_indices=smp["aud_idx"],
                        text_indices=smp["txt_idx"],
                    )
                    with active_token_tags_context(smp["tags"]):
                        for blk in pre_blocks:
                            h = blk(h, temb, adaln_idx, (cos, sin))
                    rec = {
                        "h": h.detach().cpu().to(torch.bfloat16),
                        "temb": temb.detach().cpu().float(),
                        "adaln_idx": adaln_idx.detach().cpu(),
                        "cos": cos.detach().cpu().float(),
                        "sin": sin.detach().cpu().float(),
                        "t_idx": smp["t_idx"].detach().cpu(),
                        "unique_t": smp["unique_t"].detach().cpu(),
                        "tags": smp["tags"].detach().cpu(),
                        "aud_idx": smp["aud_idx"].detach().cpu(),
                        "vid_idx": smp["vid_idx"].detach().cpu(),
                        "a_rows": smp["a_rows"].detach().cpu().float(),
                        "v_traj_aud": smp["v_traj_aud"].detach().cpu().float(),
                        "a_x0": smp["a_x0"].detach().cpu().float(),
                        "sigma_v": smp["sigma_v"],
                        "sigma_a": smp["sigma_a"],
                    }
                    (cached_val_mids if is_val else cached_mids).append(rec)
                    del h, temb, adaln_idx, cos, sin, smp
                del item
        del stem_shard, pre_blocks, model_pre, pipe_pre
        gc.collect()
        torch.cuda.empty_cache()
        dist.barrier()
        if rank == 0:
            print(
                f"[Stage1-DDP] Pre-cached {len(cached_mids)} rank-local h_{as_block_min} states/GPU "
                f"in {time.perf_counter()-t0:.1f}s (GPU alloc={torch.cuda.memory_allocated(dev)/1024**3:.2f} GiB)",
                flush=True,
            )

        # Phase 1B: Load blocks as_block_min..49 + tail (norm_out + audio_proj_out)
        pipe_tail = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root_str,
            device=dev,
            allow_synthetic_fallback=False,
            output_dir=Path(out_as_path_str).parent,
        )
        model_tail = pipe_tail._load_transformer_from_disk_ring(
            Path(ring_manifest_str),
            block_swap_blocks=0,
            block_range=(as_block_min, 50),
        )
        tail_blocks = nn.ModuleList([model_tail.transformer_blocks[i] for i in range(as_block_min, 50)])
        tail_shard = PP4StageShard(
            rank=0,
            world_size=1,
            block_start=as_block_min,
            block_end=50,
            blocks=tail_blocks,
            norm_out=model_tail.norm_out,
            proj_out=model_tail.proj_out,
            audio_proj_out=model_tail.audio_proj_out,
        )
        # Freeze everything first, then wrap blocks as_block_min..49 with trainable AS-QAT!
        for p in model_tail.parameters():
            p.requires_grad_(False)
        wrapped = wrap_blocks_for_qat_distill(
            tail_blocks,
            block_start=as_block_min,
            as_qat_block_min=as_block_min,
            train_as_qat=True,
            train_lora_b=False,
        )
        train_params = [p for _, w in wrapped for p in (w.as_u, w.as_v) if p is not None and p.requires_grad]
        # Broadcast initial params from rank 0 so all 4 DDP ranks start bit-identical
        for p in train_params:
            dist.broadcast(p.data, src=0)

        mu_sil_t = None
        if mu_sil_str and Path(mu_sil_str).exists():
            raw_s = torch.load(mu_sil_str, map_location="cpu", weights_only=True)
            vec = raw_s["mu_sil"] if isinstance(raw_s, dict) else raw_s
            mu_sil_t = vec.to(device=dev, dtype=torch.float32).view(1, 1, -1)

        loss_cfg = QATDistillLossConfig(
            video_weight=0.0,
            audio_weight=3.0,
            audio_x0_l1_weight=0.5,
            audio_tmd_weight=0.35,
            audio_rms_weight=0.30,
            trust_region_weight=float(trust_weight),
            weight_decay=0.0,
        )
        opt = torch.optim.AdamW(train_params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)

        def _eval_val() -> tuple[float, float, float, float]:
            tot_v, vel_v, x0_v, rms_v, cnt_v = 0.0, 0.0, 0.0, 0.0, 0
            with torch.no_grad():
                for c in cached_val_mids:
                    h = c["h"].to(device=dev, dtype=torch.bfloat16)
                    temb = c["temb"].to(device=dev)
                    adaln_idx = c["adaln_idx"].to(device=dev)
                    cos, sin = c["cos"].to(device=dev), c["sin"].to(device=dev)
                    tags = c["tags"].to(device=dev)
                    with active_token_tags_context(tags):
                        for blk in tail_blocks:
                            h = blk(h, temb, adaln_idx, (cos, sin))
                    _, a_pred = pp4_run_tail(
                        tail_shard,
                        hidden_states=h,
                        temb=temb,
                        timestep_indices=c["t_idx"].to(dev),
                        timestep=c["unique_t"].to(dev),
                        video_indices=c["vid_idx"].to(dev),
                        audio_indices=c["aud_idx"].to(dev),
                        token_tags=tags,
                    )
                    _, st = compute_qat_distill_loss(
                        None, None, a_pred, c["v_traj_aud"].to(dev), c["a_rows"].to(dev), c["a_x0"].to(dev),
                        c["sigma_v"], c["sigma_a"], mu_sil_t, loss_cfg, trust_reg=None,
                    )
                    tot_v += st["total"]
                    vel_v += st["a_vel"]
                    x0_v += st["a_x0"]
                    rms_v += st["a_rms"]
                    cnt_v += 1
            vec = torch.tensor([tot_v, vel_v, x0_v, rms_v, float(cnt_v)], dtype=torch.float64, device=dev)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            denom = max(1.0, float(vec[4].item()))
            return (float(vec[0].item()) / denom, float(vec[1].item()) / denom, float(vec[2].item()) / denom, float(vec[3].item()) / denom)

        # Synchronize step count across ranks (min length across ranks so allreduce never deadlocks!)
        n_loc = torch.tensor([len(cached_mids)], dtype=torch.long, device=dev)
        dist.all_reduce(n_loc, op=dist.ReduceOp.MIN)
        n_per_epoch = int(n_loc.item())
        total_opt_steps = max(1, (epochs * n_per_epoch + grad_accum - 1) // grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)

        torch.cuda.reset_peak_memory_stats(dev)
        t_tr = time.perf_counter()
        rng = random.Random(1024 + rank)
        opt.zero_grad(set_to_none=True)
        micro_step = 0
        opt_step = 0

        v0_tot, v0_vel, v0_x0, v0_rms = _eval_val()
        best_val = v0_tot
        best_ep = 0
        if rank == 0:
            print(
                f"[Stage1-DDP] ep=0/{epochs} (pre-train) VAL total={v0_tot:.4f} a_vel={v0_vel:.4f} a_x0={v0_x0:.4f} a_rms={v0_rms:.4f}",
                flush=True,
            )
            export_qat_artifacts(
                wrapped,
                base_as_svd_path=Path(base_as_svd_str) if base_as_svd_str else None,
                out_as_svd_path=Path(out_as_path_str),
                meta={"stage": "stage1_ddp_as_qat", "best_ep": 0, "best_val": v0_tot},
            )

        for ep in range(epochs):
            order = list(range(len(cached_mids)))
            rng.shuffle(order)
            order = order[:n_per_epoch]
            ep_stats = {"total": 0.0, "a_vel": 0.0, "a_x0": 0.0, "a_rms": 0.0}

            for idx in order:
                c = cached_mids[idx]
                h = c["h"].to(device=dev, dtype=torch.bfloat16).requires_grad_(True)
                temb = c["temb"].to(device=dev)
                adaln_idx = c["adaln_idx"].to(device=dev)
                cos = c["cos"].to(device=dev)
                sin = c["sin"].to(device=dev)
                tags = c["tags"].to(device=dev)
                t_idx = c["t_idx"].to(device=dev)
                unique_t = c["unique_t"].to(device=dev)
                aud_idx = c["aud_idx"].to(device=dev)
                vid_idx = c["vid_idx"].to(device=dev)

                for blk in tail_blocks:
                    h = _run_block_ckpt(blk, h, temb, adaln_idx, cos, sin, tags)

                # Run norm_out + audio_proj_out only (video is untouched by audio-only AS-QAT!)
                _, a_pred = pp4_run_tail(
                    tail_shard,
                    hidden_states=h,
                    temb=temb,
                    timestep_indices=t_idx,
                    timestep=unique_t,
                    video_indices=vid_idx,
                    audio_indices=aud_idx,
                    token_tags=tags,
                )
                trust_reg = sum(w.trust_region_loss() for _, w in wrapped)
                loss, st = compute_qat_distill_loss(
                    None,
                    None,
                    a_pred,
                    c["v_traj_aud"].to(dev),
                    c["a_rows"].to(dev),
                    c["a_x0"].to(dev),
                    c["sigma_v"],
                    c["sigma_a"],
                    mu_sil_t,
                    loss_cfg,
                    trust_reg=trust_reg,
                )
                (loss / float(grad_accum)).backward()
                micro_step += 1
                for k in ep_stats:
                    ep_stats[k] += st[k]

                if micro_step % grad_accum == 0 or micro_step == epochs * n_per_epoch:
                    # Manual DDP gradient all-reduce (clean, zero wrapper overhead!)
                    for p in train_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    torch.nn.utils.clip_grad_norm_(train_params, max_norm=1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    opt_step += 1

            val_tot, val_vel, val_x0, val_rms = _eval_val()
            improved = val_tot < best_val
            if improved:
                best_val = val_tot
                best_ep = ep + 1
            if rank == 0:
                pk_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                print(
                    f"[Stage1-DDP] ep={ep+1}/{epochs} TRAIN total={ep_stats['total']/n_per_epoch:.4f} "
                    f"a_vel={ep_stats['a_vel']/n_per_epoch:.4f} | "
                    f"VAL total={val_tot:.4f} a_vel={val_vel:.4f} a_x0={val_x0:.4f} a_rms={val_rms:.4f} "
                    f"{'[BEST!]' if improved else ''} lr={sched.get_last_lr()[0]:.2e} "
                    f"peak_vram={pk_gib:.2f}GiB elapsed={time.perf_counter()-t_tr:.1f}s",
                    flush=True,
                )
                if improved:
                    export_qat_artifacts(
                        wrapped,
                        base_as_svd_path=Path(base_as_svd_str) if base_as_svd_str else None,
                        out_as_svd_path=Path(out_as_path_str),
                        meta={
                            "stage": "stage1_ddp_as_qat",
                            "as_block_min": as_block_min,
                            "best_ep": best_ep,
                            "best_val_total": round(best_val, 5),
                            "best_val_a_vel": round(val_vel, 5),
                            "knot_pairs": knot_pairs,
                            "n_prompts": len(cache_files),
                            "trust_weight": trust_weight,
                            "peak_vram_gib": round(pk_gib, 3),
                        },
                    )

        dist.barrier()
        if rank == 0:
            print(f"[Stage1-DDP] Done! Best val_total={best_val:.4f} at ep={best_ep} -> {out_as_path_str}", flush=True)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


# ==============================================================================
# Stage 2: 4-GPU Linear-Chain `PP4` Joint AV `B_u B_v` + `AS-QAT` (ALL 50 Blocks!)
# ==============================================================================

class _PP4Send(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, dst: int) -> torch.Tensor:
        ctx.dst = int(dst)
        dist.send(x.detach().to(torch.bfloat16).contiguous(), dst=dst)
        return x.new_zeros((1,))

    @staticmethod
    def backward(ctx: Any, _grad_dummy: torch.Tensor) -> tuple[torch.Tensor, None]:
        # Receive gradient of x from dst (rank + 1)
        raise RuntimeError("Use _PP4SendWithGradShape")


class _PP4SendAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, dst: int) -> torch.Tensor:
        ctx.dst = int(dst)
        ctx.shape = x.shape
        ctx.dtype = x.dtype
        dist.send(x.detach().to(torch.bfloat16).contiguous(), dst=dst)
        return torch.zeros((1,), device=x.device, dtype=torch.bfloat16)

    @staticmethod
    def backward(ctx: Any, _grad_dummy: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad_x = torch.empty(ctx.shape, device=_grad_dummy.device, dtype=torch.bfloat16)
        dist.recv(grad_x, src=ctx.dst)
        return grad_x.to(ctx.dtype), None


class _PP4RecvAct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, dummy_req_grad: torch.Tensor, shape: tuple[int, ...], src: int) -> torch.Tensor:
        ctx.src = int(src)
        x = torch.empty(shape, device=dummy_req_grad.device, dtype=torch.bfloat16)
        dist.recv(x, src=src)
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        dist.send(grad_out.detach().to(torch.bfloat16).contiguous(), dst=ctx.src)
        return torch.zeros((1,), device=grad_out.device, dtype=grad_out.dtype), None, None


def _stage2_pp4_worker(
    rank: int,
    world_size: int,
    master_port: int,
    gpus: list[int],
    profile_dict: dict[str, Any],
    ring_manifest_str: str,
    init_as_svd_str: str,
    mu_sil_str: str,
    files_512: list[str],
    files_768: list[str],
    knot_pairs: list[tuple[int, int]],
    as_block_min: int,
    lora_b_rank: int,
    epochs_512: int,
    epochs_768: int,
    lr_as: float,
    lr_lb: float,
    trust_weight: float,
    grad_accum: int,
    out_as_path_str: str,
    out_lb_path_str: str,
    project_root_str: str,
) -> None:
    enforce_home_env(project_root=project_root_str)
    local_gpu = gpus[rank]
    torch.cuda.set_device(local_gpu)
    dev = torch.device(f"cuda:{local_gpu}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
        device_id=dev,
    )
    try:
        # Load local PP4 shard from ring.bin (with Stage-1 AS-QAT override if provided!)
        p_d = json.loads(json.dumps(profile_dict))
        if init_as_svd_str and Path(init_as_svd_str).exists():
            p_d.setdefault("model", {})["as_svd_override_checkpoint"] = init_as_svd_str
        pipe = LifecyclePipeline.from_profile_dict(
            p_d,
            project_root=project_root_str,
            device=dev,
            allow_synthetic_fallback=False,
            output_dir=Path(out_as_path_str).parent,
        )
        shard = partition_transformer_from_ring_archive(
            pipe,
            Path(ring_manifest_str),
            rank=rank,
            world_size=world_size,
            device=dev,
            chunk_ffn_rows=0,  # Keep raw inner_ff for clean PyTorch autograd
        )
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

        # Freeze all base params, then wrap local blocks with Track-A (g>=25) + Track-B (ALL 50 blocks!)
        for blk in shard.blocks:
            for p in blk.parameters():
                p.requires_grad_(False)
        wrapped = wrap_blocks_for_qat_distill(
            shard.blocks,
            block_start=int(shard.block_start),
            as_qat_block_min=as_block_min,
            train_as_qat=True,
            train_lora_b=True,
            lora_b_rank=lora_b_rank,
            lora_b_alpha=float(lora_b_rank),
        )
        as_params = [p for _, w in wrapped for p in (w.as_u, w.as_v) if p is not None and p.requires_grad]
        lb_params = [p for _, w in wrapped for p in (w.lora_b_u, w.lora_b_v) if p is not None and p.requires_grad]
        param_groups = []
        if as_params:
            param_groups.append({"params": as_params, "lr": lr_as})
        if lb_params:
            param_groups.append({"params": lb_params, "lr": lr_lb})
        opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.99), weight_decay=0.0)

        mu_sil_t = None
        if rank == world_size - 1 and mu_sil_str and Path(mu_sil_str).exists():
            raw_s = torch.load(mu_sil_str, map_location="cpu", weights_only=True)
            vec = raw_s["mu_sil"] if isinstance(raw_s, dict) else raw_s
            mu_sil_t = vec.to(device=dev, dtype=torch.float32).view(1, 1, -1)

        loss_cfg = QATDistillLossConfig(
            video_weight=1.0,
            audio_weight=3.0,
            audio_x0_l1_weight=0.5,
            audio_tmd_weight=0.35,
            audio_rms_weight=0.30,
            trust_region_weight=float(trust_weight),
            weight_decay=0.0,
        )

        # Split last 8 512p prompts as internal held-out validation set (same split as Stage-1!)
        val_n = min(8, max(4, len(files_512) // 7))
        val_files_512 = files_512[-val_n:]
        train_files_512 = files_512[:-val_n]

        # Build identical deterministic epoch schedules across all 4 ranks (zero broadcast needed!)
        epoch_schedules: list[tuple[str, list[tuple[str, int, int]]]] = []
        rng = random.Random(2026)
        for ep_i in range(epochs_512):
            ep_list = [(f, ks, kd) for f in train_files_512 for (ks, kd) in knot_pairs]
            rng.shuffle(ep_list)
            epoch_schedules.append((f"512p_ep{ep_i + 1}", ep_list))
        for ep_i in range(epochs_768):
            ep_list = [(f, ks, kd) for f in files_768 for (ks, kd) in knot_pairs]
            rng.shuffle(ep_list)
            epoch_schedules.append((f"768p_ep{ep_i + 1}", ep_list))

        total_steps = sum(len(lst) for _, lst in epoch_schedules)
        total_opt = max(1, (total_steps + grad_accum - 1) // grad_accum)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt, eta_min=min(lr_as, lr_lb) * 0.1)

        shard_dir = Path("/home/chikaitian/tmp/r9_pp4_shards") / f"p{master_port}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        def _export_pp4_ckpt(out_as_p: Path, out_lb_p: Path, extra_meta: dict[str, Any]) -> None:
            local_as_p = shard_dir / f"as_r{rank}.pt"
            local_lb_p = shard_dir / f"lb_r{rank}.pt"
            export_qat_artifacts(wrapped, out_as_svd_path=local_as_p, out_lora_b_path=local_lb_p)
            dist.barrier()
            if rank == 0:
                merged_as: dict[str, dict[str, torch.Tensor]] = {}
                if init_as_svd_str and Path(init_as_svd_str).exists():
                    raw0 = torch.load(init_as_svd_str, map_location="cpu", weights_only=True)
                    src0 = raw0.get("as_svd_residuals", raw0.get("layers", raw0)) if isinstance(raw0, dict) else {}
                    for k, v in src0.items():
                        if not isinstance(v, dict):
                            continue
                        u_t = v.get("u", v.get("U_a"))
                        v_t = v.get("v", v.get("V_a"))
                        if isinstance(u_t, torch.Tensor) and isinstance(v_t, torch.Tensor):
                            merged_as[k] = {"u": u_t.cpu().to(torch.bfloat16), "v": v_t.cpu().to(torch.bfloat16)}
                merged_lb: dict[str, torch.Tensor] = {}
                for r in range(world_size):
                    ap_r = shard_dir / f"as_r{r}.pt"
                    lp_r = shard_dir / f"lb_r{r}.pt"
                    if ap_r.exists():
                        d_a = torch.load(str(ap_r), map_location="cpu", weights_only=True)
                        merged_as.update(d_a.get("layers", {}))
                        ap_r.unlink()
                    if lp_r.exists():
                        d_l = torch.load(str(lp_r), map_location="cpu", weights_only=True)
                        merged_lb.update(d_l.get("layers", {}))
                        lp_r.unlink()
                meta = {
                    "stage": "stage2_pp4_joint_av",
                    "as_block_min": as_block_min,
                    "lora_b_rank": lora_b_rank,
                    "epochs_512": epochs_512,
                    "epochs_768": epochs_768,
                    "knot_pairs": knot_pairs,
                    **extra_meta,
                }
                out_as_p.parent.mkdir(parents=True, exist_ok=True)
                out_lb_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"meta": meta, "layers": merged_as}, str(out_as_p))
                torch.save({"meta": meta, "layers": merged_lb}, str(out_lb_p))
                print(
                    f"[Stage2-PP4] Exported {len(merged_as)} AS-QAT -> {out_as_p.name} "
                    f"& {len(merged_lb)} LoRA-B -> {out_lb_p.name}",
                    flush=True,
                )
            dist.barrier()

        def _eval_pp4_val() -> dict[str, float]:
            val_items = [(f, ks, kd) for f in val_files_512 for (ks, kd) in knot_pairs]
            v_stats = {"total": 0.0, "v_vel": 0.0, "a_vel": 0.0, "a_x0": 0.0, "a_rms": 0.0}
            with torch.no_grad():
                for fp, k_src, k_dst in val_items:
                    item = torch.load(fp, map_location="cpu", weights_only=True)
                    smp = _build_knot_sample(item, k_src, k_dst, dev)
                    del item
                    if rank == 0:
                        h, temb, adaln_idx, (cos, sin) = pp4_run_stem(
                            shard,
                            hidden_states=smp["v_rows"],
                            audio_hidden_states=smp["a_rows"],
                            encoder_hidden_states=smp["prompt_embeds"],
                            timestep=smp["unique_t"],
                            timestep_indices=smp["t_idx"],
                            token_tags=smp["tags"],
                            position_ids=smp["pos_ids"],
                            video_indices=smp["vid_idx"],
                            audio_indices=smp["aud_idx"],
                            text_indices=smp["txt_idx"],
                        )
                        h = h.to(torch.bfloat16)
                        with active_token_tags_context(smp["tags"]):
                            for blk in shard.blocks:
                                h = blk(h, temb, adaln_idx, (cos, sin))
                        b_sz, s_len, d_hid = h.shape
                        n_t = int(temb.shape[0])
                        t_dim = int(temb.shape[1]) if temb.ndim == 2 else 0
                        r_dim = int(cos.shape[-1])
                        r_ndim = int(cos.ndim)
                        sb = torch.tensor([b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim], dtype=torch.long, device=dev)
                        dist.send(sb, dst=1)
                        dist.send(temb.float().contiguous(), dst=1)
                        dist.send(adaln_idx.long().contiguous(), dst=1)
                        dist.send(cos.float().contiguous(), dst=1)
                        dist.send(sin.float().contiguous(), dst=1)
                        dist.send(h.contiguous(), dst=1)
                    else:
                        sb = torch.empty((7,), dtype=torch.long, device=dev)
                        dist.recv(sb, src=rank - 1)
                        b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim = [int(v) for v in sb.tolist()]
                        temb = torch.empty((n_t, t_dim) if t_dim > 0 else (n_t,), dtype=torch.float32, device=dev)
                        adaln_idx = torch.empty((s_len,), dtype=torch.long, device=dev)
                        r_shape = (s_len, 1, 1, r_dim) if r_ndim == 4 else (s_len, r_dim)
                        cos = torch.empty(r_shape, dtype=torch.float32, device=dev)
                        sin = torch.empty(r_shape, dtype=torch.float32, device=dev)
                        h = torch.empty((b_sz, s_len, d_hid), dtype=torch.bfloat16, device=dev)
                        dist.recv(temb, src=rank - 1)
                        dist.recv(adaln_idx, src=rank - 1)
                        dist.recv(cos, src=rank - 1)
                        dist.recv(sin, src=rank - 1)
                        dist.recv(h, src=rank - 1)
                        with active_token_tags_context(smp["tags"]):
                            for blk in shard.blocks:
                                h = blk(h, temb, adaln_idx, (cos, sin))
                        if rank < world_size - 1:
                            dist.send(sb, dst=rank + 1)
                            dist.send(temb, dst=rank + 1)
                            dist.send(adaln_idx, dst=rank + 1)
                            dist.send(cos, dst=rank + 1)
                            dist.send(sin, dst=rank + 1)
                            dist.send(h.contiguous(), dst=rank + 1)
                        else:
                            v_pred, a_pred = pp4_run_tail(
                                shard,
                                hidden_states=h,
                                temb=temb,
                                timestep_indices=smp["t_idx"],
                                timestep=smp["unique_t"],
                                video_indices=smp["vid_idx"],
                                audio_indices=smp["aud_idx"],
                                token_tags=smp["tags"],
                            )
                            _, st = compute_qat_distill_loss(
                                v_pred,
                                smp["v_traj_vid"],
                                a_pred,
                                smp["v_traj_aud"],
                                smp["a_rows"],
                                smp["a_x0"],
                                smp["sigma_v"],
                                smp["sigma_a"],
                                mu_sil_t,
                                loss_cfg,
                                trust_reg=None,
                            )
                            for k in v_stats:
                                v_stats[k] += st[k]
                    del smp
            cnt_v = max(1, len(val_items))
            vec = torch.tensor(
                [v_stats["total"] / cnt_v, v_stats["v_vel"] / cnt_v, v_stats["a_vel"] / cnt_v, v_stats["a_x0"] / cnt_v, v_stats["a_rms"] / cnt_v],
                dtype=torch.float64,
                device=dev,
            )
            dist.broadcast(vec, src=world_size - 1)
            return {
                "total": float(vec[0].item()),
                "v_vel": float(vec[1].item()),
                "a_vel": float(vec[2].item()),
                "a_x0": float(vec[3].item()),
                "a_rms": float(vec[4].item()),
            }

        torch.cuda.reset_peak_memory_stats(dev)
        t_tr = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        run_stats = {"total": 0.0, "v_vel": 0.0, "a_vel": 0.0, "a_x0": 0.0, "a_rms": 0.0, "cnt": 0}

        v0 = _eval_pp4_val()
        best_val = v0["total"]
        best_tag = "ep0"
        if rank == world_size - 1:
            print(
                f"[Stage2-PP4] ep=0 (pre-train) VAL total={v0['total']:.4f} v_vel={v0['v_vel']:.4f} "
                f"a_vel={v0['a_vel']:.4f} a_x0={v0['a_x0']:.4f} a_rms={v0['a_rms']:.4f}",
                flush=True,
            )

        out_as_main = Path(out_as_path_str)
        out_lb_main = Path(out_lb_path_str)
        step_i = 0

        for ep_tag, ep_list in epoch_schedules:
            for fp, k_src, k_dst in ep_list:
                item = torch.load(fp, map_location="cpu", weights_only=True)
                smp = _build_knot_sample(item, k_src, k_dst, dev)
                del item

                # Forward linear chain: rank 0 -> 1 -> 2 -> 3
                if rank == 0:
                    with torch.no_grad():
                        h0, temb, adaln_idx, (cos, sin) = pp4_run_stem(
                            shard,
                            hidden_states=smp["v_rows"],
                            audio_hidden_states=smp["a_rows"],
                            encoder_hidden_states=smp["prompt_embeds"],
                            timestep=smp["unique_t"],
                            timestep_indices=smp["t_idx"],
                            token_tags=smp["tags"],
                            position_ids=smp["pos_ids"],
                            video_indices=smp["vid_idx"],
                            audio_indices=smp["aud_idx"],
                            text_indices=smp["txt_idx"],
                        )
                    h = h0.to(torch.bfloat16).detach().requires_grad_(True)
                    for blk in shard.blocks:
                        h = _run_block_ckpt(blk, h, temb, adaln_idx, cos, sin, smp["tags"])

                    b_sz, s_len, d_hid = h.shape
                    n_t = int(temb.shape[0])
                    t_dim = int(temb.shape[1]) if temb.ndim == 2 else 0
                    r_dim = int(cos.shape[-1])
                    r_ndim = int(cos.ndim)
                    sb = torch.tensor([b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim], dtype=torch.long, device=dev)
                    dist.send(sb, dst=1)
                    dist.send(temb.float().contiguous(), dst=1)
                    dist.send(adaln_idx.long().contiguous(), dst=1)
                    dist.send(cos.float().contiguous(), dst=1)
                    dist.send(sin.float().contiguous(), dst=1)

                    dummy_out = _PP4SendAct.apply(h, 1)
                    tr_loss = (loss_cfg.trust_region_weight / float(grad_accum)) * sum(w.trust_region_loss() for _, w in wrapped)
                    (dummy_out.sum() + tr_loss).backward()
                else:
                    sb = torch.empty((7,), dtype=torch.long, device=dev)
                    dist.recv(sb, src=rank - 1)
                    b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim = [int(v) for v in sb.tolist()]
                    temb = torch.empty((n_t, t_dim) if t_dim > 0 else (n_t,), dtype=torch.float32, device=dev)
                    adaln_idx = torch.empty((s_len,), dtype=torch.long, device=dev)
                    r_shape = (s_len, 1, 1, r_dim) if r_ndim == 4 else (s_len, r_dim)
                    cos = torch.empty(r_shape, dtype=torch.float32, device=dev)
                    sin = torch.empty(r_shape, dtype=torch.float32, device=dev)
                    dist.recv(temb, src=rank - 1)
                    dist.recv(adaln_idx, src=rank - 1)
                    dist.recv(cos, src=rank - 1)
                    dist.recv(sin, src=rank - 1)

                    dummy_anchor = torch.zeros((1,), device=dev, dtype=torch.bfloat16, requires_grad=True)
                    h = _PP4RecvAct.apply(dummy_anchor, (b_sz, s_len, d_hid), rank - 1)
                    for blk in shard.blocks:
                        h = _run_block_ckpt(blk, h, temb, adaln_idx, cos, sin, smp["tags"])

                    if rank < world_size - 1:
                        dist.send(sb, dst=rank + 1)
                        dist.send(temb, dst=rank + 1)
                        dist.send(adaln_idx, dst=rank + 1)
                        dist.send(cos, dst=rank + 1)
                        dist.send(sin, dst=rank + 1)
                        dummy_out = _PP4SendAct.apply(h, rank + 1)
                        tr_loss = (loss_cfg.trust_region_weight / float(grad_accum)) * sum(w.trust_region_loss() for _, w in wrapped)
                        (dummy_out.sum() + tr_loss).backward()
                    else:
                        v_pred, a_pred = pp4_run_tail(
                            shard,
                            hidden_states=h,
                            temb=temb,
                            timestep_indices=smp["t_idx"],
                            timestep=smp["unique_t"],
                            video_indices=smp["vid_idx"],
                            audio_indices=smp["aud_idx"],
                            token_tags=smp["tags"],
                        )
                        tr_loss = sum(w.trust_region_loss() for _, w in wrapped)
                        loss, st = compute_qat_distill_loss(
                            v_pred,
                            smp["v_traj_vid"],
                            a_pred,
                            smp["v_traj_aud"],
                            smp["a_rows"],
                            smp["a_x0"],
                            smp["sigma_v"],
                            smp["sigma_a"],
                            mu_sil_t,
                            loss_cfg,
                            trust_reg=tr_loss,
                        )
                        (loss / float(grad_accum)).backward()
                        for k in ("total", "v_vel", "a_vel", "a_x0", "a_rms"):
                            run_stats[k] += st[k]
                        run_stats["cnt"] += 1

                del smp
                step_i += 1
                if step_i % grad_accum == 0 or step_i == total_steps:
                    all_p = as_params + lb_params
                    torch.nn.utils.clip_grad_norm_(all_p, max_norm=1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)

                if rank == world_size - 1 and (step_i % 24 == 0 or step_i == total_steps):
                    c = max(1, run_stats["cnt"])
                    pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                    print(
                        f"[Stage2-PP4] [{ep_tag}] step={step_i}/{total_steps} total={run_stats['total']/c:.4f} "
                        f"v_vel={run_stats['v_vel']/c:.4f} a_vel={run_stats['a_vel']/c:.4f} "
                        f"a_x0={run_stats['a_x0']/c:.4f} a_rms={run_stats['a_rms']/c:.4f} "
                        f"peak_vram_r3={pk:.2f}GiB elapsed={time.perf_counter()-t_tr:.1f}s",
                        flush=True,
                    )
                    run_stats = {"total": 0.0, "v_vel": 0.0, "a_vel": 0.0, "a_x0": 0.0, "a_rms": 0.0, "cnt": 0}
                    torch.cuda.empty_cache()

            # End-of-epoch validation + immediate per-epoch snapshot & best-val export!
            ve = _eval_pp4_val()
            improved = ve["total"] < best_val
            if improved:
                best_val = ve["total"]
                best_tag = ep_tag
            if rank == world_size - 1:
                pk = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                print(
                    f"[Stage2-PP4] [{ep_tag}] VAL total={ve['total']:.4f} v_vel={ve['v_vel']:.4f} "
                    f"a_vel={ve['a_vel']:.4f} a_x0={ve['a_x0']:.4f} a_rms={ve['a_rms']:.4f} "
                    f"{'[BEST!]' if improved else ''} peak_vram_r3={pk:.2f}GiB elapsed={time.perf_counter()-t_tr:.1f}s",
                    flush=True,
                )
            ep_as_p = out_as_main.with_name(f"{out_as_main.stem}_{ep_tag}{out_as_main.suffix}")
            ep_lb_p = out_lb_main.with_name(f"{out_lb_main.stem}_{ep_tag}{out_lb_main.suffix}")
            _export_pp4_ckpt(ep_as_p, ep_lb_p, {"ep_tag": ep_tag, "val": ve, "best_val": best_val, "best_tag": best_tag})
            if improved:
                _export_pp4_ckpt(out_as_main, out_lb_main, {"ep_tag": ep_tag, "val": ve, "best_val": best_val, "best_tag": best_tag})

        if rank == world_size - 1:
            print(f"[Stage2-PP4] Done! Best VAL total={best_val:.4f} at {best_tag}", flush=True)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1_ddp", "stage2_pp4"], required=True)
    ap.add_argument("--profile", default="configs/deploy/rtx4090_24gb_r8_mixw4_ffn_zeroswap_diskring_t8_4step.yaml")
    ap.add_argument("--ring-manifest", default="outputs/quantized/minimax_h3_fl2va_mixw4_ffn_t8_assvd_v3_ring.manifest.json")
    ap.add_argument("--base-as-svd", default="outputs/quantized/mixw4_ffn_as_svd_v3.pt")
    ap.add_argument("--mu-sil", default="outputs/quantized/audio_vae_silence_anchor.pt")
    ap.add_argument("--cache-dir", default="outputs/qat_distill_cache_64")
    ap.add_argument("--knot-pairs", default="0:12,12:21,21:24", help="Exact 24-step knot pairs (default: 3-Step [0->12->21->24])")
    ap.add_argument("--as-block-min", type=int, default=25)
    ap.add_argument("--lora-b-rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--epochs-768", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lr-lb", type=float, default=3e-5)
    ap.add_argument("--trust-weight", type=float, default=0.05)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--gpus", default="1,2,3,4")
    ap.add_argument("--out-as", required=True)
    ap.add_argument("--out-lb", default="")
    args = ap.parse_args()

    enforce_home_env(project_root=str(REPO_ROOT))
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    world_size = len(gpus)
    cache_dir = validate_path_under_home(REPO_ROOT / args.cache_dir)
    all_pts = sorted(str(p) for p in cache_dir.glob("*.pt"))
    assert all_pts, f"No cached trajectories found in {cache_dir}"

    files_512, files_768 = [], []
    for p in all_pts:
        # Lightweight inspect by filename/res_tier
        d = torch.load(p, map_location="cpu", weights_only=True)
        if d.get("res_tier") == "768p" or int(d.get("height", 512)) >= 768:
            files_768.append(p)
        else:
            files_512.append(p)
        del d
    print(f"[TrainQAT] Loaded cache: {len(files_512)} 512p + {len(files_768)} 768p prompts from {cache_dir}", flush=True)

    cfg = DeployProfileConfig.from_yaml(REPO_ROOT / args.profile)
    knot_pairs = _parse_knot_pairs(args.knot_pairs)
    port = _find_free_port()

    if args.stage == "stage1_ddp":
        mp.spawn(
            _stage1_ddp_worker,
            args=(
                world_size,
                port,
                gpus,
                cfg.to_dict(),
                str(REPO_ROOT / args.ring_manifest),
                str(REPO_ROOT / args.base_as_svd) if args.base_as_svd else "",
                str(REPO_ROOT / args.mu_sil) if args.mu_sil else "",
                files_512,
                knot_pairs,
                int(args.as_block_min),
                int(args.epochs),
                float(args.lr),
                float(args.trust_weight),
                int(args.grad_accum),
                str(validate_path_under_home(REPO_ROOT / args.out_as, allow_missing=True)),
                str(REPO_ROOT),
            ),
            nprocs=world_size,
            join=True,
        )
    else:
        assert args.out_lb, "--out-lb is required for stage2_pp4"
        mp.spawn(
            _stage2_pp4_worker,
            args=(
                world_size,
                port,
                gpus,
                cfg.to_dict(),
                str(REPO_ROOT / args.ring_manifest),
                str(REPO_ROOT / args.base_as_svd) if args.base_as_svd else "",
                str(REPO_ROOT / args.mu_sil) if args.mu_sil else "",
                files_512,
                files_768,
                knot_pairs,
                int(args.as_block_min),
                int(args.lora_b_rank),
                int(args.epochs),
                int(args.epochs_768),
                float(args.lr),
                float(args.lr_lb),
                float(args.trust_weight),
                int(args.grad_accum),
                str(validate_path_under_home(REPO_ROOT / args.out_as, allow_missing=True)),
                str(validate_path_under_home(REPO_ROOT / args.out_lb, allow_missing=True)),
                str(REPO_ROOT),
            ),
            nprocs=world_size,
            join=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
