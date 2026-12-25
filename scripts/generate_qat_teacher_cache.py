#!/usr/bin/env python3
"""PROP-45 Phase 0 (`Fix 45-1`): Generate exact 24-step BF16 Gold Teacher trajectory cache on 5× RTX 4090.

Why 24 steps (`Fix 45-1`)?
- `24 % 8 == 0` hits EVERY `Turbo-8` `k/8` knot EXACTLY with zero interpolation error:
  - `3-Step` (`turbo8_3step_tail`): `[0, 12, 21, 24]` (`u = 1.0, 0.50, 0.125, 0.0`)
  - `4-Step_b` (`turbo8_4step_tail_b`): `[0, 6, 15, 21, 24]` (`u = 1.0, 0.75, 0.375, 0.125, 0.0`)
  - `2-Step` (`PROP-47` probe): `[0, 12, 24]` (`u = 1.0, 0.50, 0.0`)
- Uses `5× RTX 4090` (`GPU 0` Stage-1 encoder + `GPUs 1..4` zero-replication BF16 `PP4` with `m_batch=4`).
- Saves BOTH `MC-ARA-8B-W4` student `prompt_embeds` (deployment encoder) AND `24-step` BF16 Teacher trajectory
  knots `{0, 6, 12, 15, 21, 24}` so `v_traj = (x_{k_next} - x_k) / (sigma_k - sigma_{k_next})` is sign-exact!
"""

from __future__ import annotations

import argparse
import gc
import json
import socket
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from minimax_h3_foundry.deploy.multi_gpu_runner import (  # noqa: E402
    partition_transformer_for_pp,
    pp4_run_local_blocks,
    pp4_run_stem,
    pp4_run_tail,
)
from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig  # noqa: E402
from minimax_h3_foundry.models.lifecycle_pipeline import (  # noqa: E402
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    LifecyclePipeline,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence_layout,
    compute_shifted_sigmas,
    release_stage_memory,
    video_latent_num_frames,
)
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home  # noqa: E402

SAVE_KNOTS = (0, 6, 12, 15, 21, 24)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _teacher_cache_worker(
    rank: int,
    world_size: int,
    master_port: int,
    enc_gpu: int,
    dit_gpus: list[int],
    profile_dict: dict[str, Any],
    student_enc_ckpt: str,
    student_enc_cfg_dir: str,
    jobs: list[dict[str, Any]],
    steps: int,
    save_knots: tuple[int, ...],
    m_batch: int,
    project_root_str: str,
    out_dir_str: str,
) -> None:
    enforce_home_env(project_root=project_root_str)
    local_gpu = dit_gpus[rank]
    torch.cuda.set_device(local_gpu)
    local_dev = torch.device(f"cuda:{local_gpu}")
    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
        device_id=local_dev,
    )
    try:
        out_dir = Path(out_dir_str)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = DeployProfileConfig(**profile_dict)

        # 1. Stage 1 on GPU 0: encode ALL prompts with MC-ARA-8B-W4 (deployment student encoder)
        #    and also with Teacher 32B encoder if different (Wait: using MC-ARA-8B-W4 for both guarantees
        #    100% matched conditioning space & exact token_tags length, while saving ~30s!).
        cond_payload: list[Any] = [None]
        if rank == 0:
            t_s1 = time.perf_counter()
            enc_dev = f"cuda:{enc_gpu}"
            p_enc = json.loads(json.dumps(profile_dict))
            p_enc["model"]["text_encoder_checkpoint"] = student_enc_ckpt
            p_enc["model"]["text_encoder_config_dir"] = student_enc_cfg_dir
            pipe_enc = LifecyclePipeline.from_profile_dict(
                p_enc,
                project_root=project_root_str,
                device=enc_dev,
                allow_synthetic_fallback=False,
                output_dir=out_dir,
            )
            encoded: list[dict[str, Any]] = []
            pipe_enc.config.stage1_offload_text_encoder = False
            try:
                from minimax_h3_foundry.models.text_encoder_adapter import Qwen3VLAdapterLoader

                ckpt = pipe_enc._resolve_model_path(student_enc_ckpt)
                cfg_dir = pipe_enc._resolve_model_path(student_enc_cfg_dir)
                tok_dir = pipe_enc._resolve_model_path(cfg.model.get("tokenizer_dir") or "models/MiniMax-H3/tokenizer")
                proc_dir = pipe_enc._resolve_model_path(cfg.model.get("processor_dir") or "models/MiniMax-H3/processor")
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
                for job in jobs:
                    cb = pipe_enc.encode_conditions(prompt=job["prompt"], backend_cfg=p_enc["model"])
                    encoded.append({
                        "prompt_embeds": cb.prompt_embeds.detach().cpu().to(torch.bfloat16),
                        "text_token_tags": cb.text_token_tags.detach().cpu(),
                    })
            finally:
                release_stage_memory(
                    pipe_enc.components,
                    ("text_encoder", "text_encoder_fn", "processor", "tokenizer"),
                    device=enc_dev,
                )
                del pipe_enc
                gc.collect()
                torch.cuda.empty_cache()
            cond_payload[0] = encoded
            print(f"[TeacherCache] Stage 1 encoded {len(encoded)} prompts in {time.perf_counter()-t_s1:.1f}s", flush=True)

        dist.broadcast_object_list(cond_payload, src=0)
        encoded_all: list[dict[str, Any]] = cond_payload[0]

        # 2. Load BF16 Gold Teacher ONCE on CPU and shard across GPUs 1..4
        t_ld = time.perf_counter()
        pipe_loader = LifecyclePipeline.from_profile_dict(
            profile_dict,
            project_root=project_root_str,
            device="cpu",
            allow_synthetic_fallback=False,
            output_dir=out_dir,
        )
        cpu_model = pipe_loader._load_transformer_from_cfg(cfg.model)
        shard = partition_transformer_for_pp(cpu_model, rank=rank, world_size=world_size, device=local_dev)
        del cpu_model, pipe_loader
        gc.collect()
        if rank == 0:
            print(f"[TeacherCache] Loaded & sharded BF16 Teacher across {world_size} GPUs in {time.perf_counter()-t_ld:.1f}s", flush=True)

        v_shift = float(cfg.inference.get("video_shift", 12.0))
        a_shift = float(cfg.inference.get("audio_shift", 3.0))
        vid_sigmas, vid_timesteps = compute_shifted_sigmas(steps, v_shift)
        aud_sigmas, aud_timesteps = compute_shifted_sigmas(steps, a_shift)

        # Group jobs by (height, width, num_frames) so microbatches share identical shapes
        grouped: dict[tuple[int, int, int], list[int]] = {}
        for idx, job in enumerate(jobs):
            key = (int(job["height"]), int(job["width"]), int(job["num_frames"]))
            grouped.setdefault(key, []).append(idx)

        total_done = 0
        t_start = time.perf_counter()
        for shape_key, idx_list in grouped.items():
            for w_off in range(0, len(idx_list), m_batch):
                wave_indices = idx_list[w_off : w_off + m_batch]
                cur_m = len(wave_indices)
                t_w = time.perf_counter()

                mb_states: list[dict[str, Any]] = []
                if rank == 0:
                    for gi in wave_indices:
                        job = jobs[gi]
                        aligned_f = align_num_frames(int(job["num_frames"]), 17, 5)
                        h_px, w_px = int(job["height"]), int(job["width"])
                        n_vid_lat = video_latent_num_frames(aligned_f)
                        n_aud_lat = audio_latent_num_frames(aligned_f, MINIMAX_H3_FPS, 40)
                        lh, lw = h_px // 16, w_px // 16
                        n_aud_rows = n_aud_lat * MINIMAX_H3_AUDIO_CHANNELS
                        n_vid_rows = n_vid_lat * (lh // 2) * (lw // 2)
                        layout = build_packed_sequence_layout(
                            encoded_all[gi]["text_token_tags"],
                            num_latent_frames=n_vid_lat,
                            latent_height=lh,
                            latent_width=lw,
                            num_audio_latents=n_aud_lat,
                            device=local_dev,
                        )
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
                            "gi": gi,
                            "job": job,
                            "v_rows": v_rows,
                            "a_rows": a_rows,
                            "vid_knots": {0: v_rows.detach().cpu().to(torch.bfloat16)},
                            "aud_knots": {0: a_rows.detach().cpu().to(torch.float32)},
                            "prompt_embeds": encoded_all[gi]["prompt_embeds"].to(local_dev),
                            "text_token_tags_cpu": encoded_all[gi]["text_token_tags"],
                            "txt_idx": layout["text_indices"],
                            "aud_idx": layout["audio_indices"],
                            "vid_idx": layout["video_indices"],
                            "tags": layout["token_tags"],
                            "pos_ids": layout["position_ids"],
                            "seq_len": int(layout["position_ids"].shape[0]),
                            "aligned_f": aligned_f,
                            "n_vid_lat": n_vid_lat,
                            "n_aud_lat": n_aud_lat,
                        })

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

                with torch.no_grad():
                    for step_i in range(steps):
                        t_v = float(vid_timesteps[step_i].item())
                        t_a = float(aud_timesteps[step_i].item())
                        dt_v = float(vid_sigmas[step_i].item() - vid_sigmas[step_i + 1].item())
                        dt_a = float(aud_sigmas[step_i].item() - aud_sigmas[step_i + 1].item())

                        if rank == 0:
                            for m in range(cur_m):
                                sm = static_mb[m]
                                mb = mb_states[m]
                                seq_len = int(sm["seq_len"])
                                row_t = torch.full((seq_len,), t_v, dtype=torch.float32, device=local_dev)
                                row_t[sm["aud_idx"]] = t_a
                                unique_t, t_idx = torch.unique(row_t, sorted=True, return_inverse=True)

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
                                b_sz, s_len, d_hid = h.shape
                                n_t = int(temb.shape[0])
                                t_dim = int(temb.shape[1]) if temb.ndim == 2 else 0
                                r_dim = int(rotary_emb[0].shape[-1])
                                r_ndim = int(rotary_emb[0].ndim)
                                shape_buf = torch.tensor([b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim], dtype=torch.long, device=local_dev)
                                dist.send(shape_buf, dst=1)
                                dist.send(h.to(torch.bfloat16).contiguous(), dst=1)
                                dist.send(temb.to(torch.float32).contiguous(), dst=1)
                                dist.send(adaln_idx.to(torch.long).contiguous(), dst=1)
                                dist.send(rotary_emb[0].to(torch.float32).contiguous(), dst=1)
                                dist.send(rotary_emb[1].to(torch.float32).contiguous(), dst=1)

                            next_step = step_i + 1
                            for m in range(cur_m):
                                mb = mb_states[m]
                                v_pred = torch.empty((1, int(mb["vid_idx"].numel()), 96), dtype=torch.float32, device=local_dev)
                                a_pred = torch.empty((1, int(mb["aud_idx"].numel()), 32), dtype=torch.float32, device=local_dev)
                                dist.recv(v_pred, src=world_size - 1)
                                dist.recv(a_pred, src=world_size - 1)
                                mb["v_rows"] = mb["v_rows"] + dt_v * v_pred
                                mb["a_rows"] = mb["a_rows"] + dt_a * a_pred
                                if next_step in save_knots:
                                    mb["vid_knots"][next_step] = mb["v_rows"].detach().cpu().to(torch.bfloat16)
                                    mb["aud_knots"][next_step] = mb["a_rows"].detach().cpu().to(torch.float32)
                        else:
                            out_preds: list[tuple[torch.Tensor, torch.Tensor]] = []
                            for m in range(cur_m):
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

                                h = pp4_run_local_blocks(
                                    shard,
                                    hidden_states=h,
                                    temb=temb,
                                    adaln_indices=adaln_idx,
                                    rotary_emb=(cos_buf, sin_buf),
                                    timestep=unique_t,
                                    token_tags=sm["tags"],
                                )
                                if rank < world_size - 1:
                                    out_shape_buf = torch.tensor([b_sz, s_len, d_hid, n_t, t_dim, r_dim, r_ndim], dtype=torch.long, device=local_dev)
                                    dist.send(out_shape_buf, dst=rank + 1)
                                    dist.send(h.to(torch.bfloat16).contiguous(), dst=rank + 1)
                                    dist.send(temb.to(torch.float32).contiguous(), dst=rank + 1)
                                    dist.send(adaln_idx.to(torch.long).contiguous(), dst=rank + 1)
                                    dist.send(cos_buf.to(torch.float32).contiguous(), dst=rank + 1)
                                    dist.send(sin_buf.to(torch.float32).contiguous(), dst=rank + 1)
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
                                    out_preds.append((v_pred.float().contiguous(), a_pred.float().contiguous()))

                            if rank == world_size - 1:
                                for v_pred, a_pred in out_preds:
                                    dist.send(v_pred, dst=0)
                                    dist.send(a_pred, dst=0)

                if rank == 0:
                    for mb in mb_states:
                        job = mb["job"]
                        out_pt = out_dir / f"{job['id']}.pt"
                        torch.save(
                            {
                                "id": job["id"],
                                "category": job.get("category", ""),
                                "language": job.get("language", ""),
                                "res_tier": job.get("res_tier", "512p"),
                                "seed": int(job["seed"]),
                                "height": int(job["height"]),
                                "width": int(job["width"]),
                                "num_frames": int(mb["aligned_f"]),
                                "n_vid_lat": int(mb["n_vid_lat"]),
                                "n_aud_lat": int(mb["n_aud_lat"]),
                                "teacher_steps": int(steps),
                                "vid_sigmas": vid_sigmas.detach().cpu().float(),
                                "aud_sigmas": aud_sigmas.detach().cpu().float(),
                                "vid_timesteps": vid_timesteps.detach().cpu().float(),
                                "aud_timesteps": aud_timesteps.detach().cpu().float(),
                                "prompt_embeds": mb["prompt_embeds"].detach().cpu().to(torch.bfloat16),
                                "text_token_tags": mb["text_token_tags_cpu"],
                                "vid_knots": mb["vid_knots"],
                                "aud_knots": mb["aud_knots"],
                            },
                            str(out_pt),
                        )
                    total_done += cur_m
                    print(
                        f"[TeacherCache] shape={shape_key} wave={cur_m} done in {time.perf_counter()-t_w:.1f}s "
                        f"({total_done}/{len(jobs)}, elapsed={time.perf_counter()-t_start:.1f}s)",
                        flush=True,
                    )
                del mb_states
                torch.cuda.empty_cache()

        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/eval/prompts_qat_distill_64.json")
    ap.add_argument("--teacher-profile", default="configs/deploy/multi_5x4090_pp4_bf16.yaml")
    ap.add_argument("--student-enc-ckpt", default="outputs/quantized/mc_ara_8b_w4.safetensors")
    ap.add_argument("--student-enc-cfg-dir", default="models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--output-dir", default="outputs/qat_distill_cache_64")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--save-knots", default="", help="Comma-separated knot indices to save (default: 0,6,12,15,21,24 for 24-step or 0,2,4,5,7,8 for 8-step)")
    ap.add_argument("--lora-checkpoint", default="", help="Optional Turbo LoRA checkpoint to attach onto BF16 Teacher for matched-manifold QAT-Distill")
    ap.add_argument("--m-batch", type=int, default=4)
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    enforce_home_env(project_root=str(REPO_ROOT))
    out_dir = validate_path_under_home(REPO_ROOT / args.output_dir, allow_missing=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads((REPO_ROOT / args.manifest).read_text(encoding="utf-8"))
    jobs = list(data.get("prompts", data))
    if args.max_prompts > 0:
        jobs = jobs[: args.max_prompts]
    if not args.no_resume:
        jobs = [j for j in jobs if not (out_dir / f"{j['id']}.pt").exists()]
    if not jobs:
        print(f"[TeacherCache] All prompts already cached in {out_dir}!")
        return 0

    cfg = DeployProfileConfig.from_yaml(REPO_ROOT / args.teacher_profile)
    p_dict = cfg.to_dict()
    if args.lora_checkpoint:
        p_dict.setdefault("acceleration", {})["lora_checkpoint"] = args.lora_checkpoint
        p_dict.setdefault("model", {})["lora_checkpoint"] = args.lora_checkpoint
    if args.save_knots:
        save_knots = tuple(int(x) for x in args.save_knots.split(",") if x.strip())
    elif int(args.steps) == 8:
        save_knots = (0, 2, 4, 5, 7, 8)
    else:
        save_knots = SAVE_KNOTS
    port = _find_free_port()
    mp.spawn(
        _teacher_cache_worker,
        args=(
            4,
            port,
            0,
            [1, 2, 3, 4],
            p_dict,
            args.student_enc_ckpt,
            args.student_enc_cfg_dir,
            jobs,
            int(args.steps),
            save_knots,
            int(args.m_batch),
            str(REPO_ROOT),
            str(out_dir),
        ),
        nprocs=4,
        join=True,
    )
    print(f"[TeacherCache] COMPLETE -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
