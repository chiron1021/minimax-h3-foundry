#!/usr/bin/env python3
"""PROP-12: Closed-form `AS-SVD-Turbo` audio-subspace residual calibrator (`BF16` vs `W6A8`).

Follows Subagent B's mandatory audit fixes (`12-1..12-3`):
- Calibrates audio-token (`token_tags == 2`) input activations strictly on a **disjoint prompt set**
  (excluding evaluation holdout IDs such as `smoke_01` to prevent leakage).
- Keeps `delta_w = W_bf16_base_rot - W_w6a8_base_rot` strictly LoRA-free (since Buffer-Turbo LoRA
  executes at BF16), while sampling activations along the real Turbo-4/8 trajectory.
- Uses `residual_rank=32` on native fused `attn.to_qkv` and `residual_rank=16` on `attn.to_out.0`,
  `ff.net.0.proj`, and `ff.net.2`, saving a compact ~160 MB `.pt` artifact compatible with
  `UnifiedCheckpointLoader.apply_as_svd_residuals()`.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from minimax_h3_foundry.models.checkpoint_io import UnifiedCheckpointLoader
from minimax_h3_foundry.models.lifecycle_pipeline import LifecycleConfig, LifecyclePipeline
from minimax_h3_foundry.quant.ptq_engine import (
    QuantizedLinear,
    build_as_svd_residual,
    get_active_token_tags,
)
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Calibrate PROP-12/PROP-16 AS-SVD-Turbo residuals for W6A8 or INT8.")
    ap.add_argument(
        "--quant-mode",
        choices=["w6a8", "int8_convrot", "mixw4_convrot", "mixw4_ffn_convrot", "mixw4_audioguard_convrot"],
        default="w6a8",
    )
    ap.add_argument(
        "--bf16-checkpoint",
        default="models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
    )
    ap.add_argument(
        "--w6a8-checkpoint",
        default="models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
    )
    ap.add_argument(
        "--lora-checkpoint",
        default="models/Comfy-Org-MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
    )
    ap.add_argument(
        "--text-encoder-checkpoint",
        default="models/Comfy-Org-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    )
    ap.add_argument("--manifest", default="configs/eval/prompts_calib_disjoint.json")
    ap.add_argument("--exclude-ids", default="", help="Optional comma-separated prompt IDs held out from calibration.")
    ap.add_argument("--max-prompts", type=int, default=6)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--num-frames", type=int, default=56, help="Compact 17*3+5=56 frames for fast audio activation capture.")
    ap.add_argument("--short-edge", type=int, default=512)
    ap.add_argument("--max-audio-rows", type=int, default=1024)
    ap.add_argument("--block-swap", type=int, default=-1, help="-1 = auto (10 for int8_convrot, 0 for w6a8)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--qkv-rank", type=int, default=32)
    ap.add_argument("--w4-qkv-rank", type=int, default=-1, help="Optional override rank for W4P2 to_qkv layers (-1 = qkv-rank)")
    ap.add_argument("--fc1-rank", type=int, default=16)
    ap.add_argument("--fc2-rank", type=int, default=-1, help="Optional override rank for ff.net.2 (-1 = rank)")
    ap.add_argument("--schedule-preset", default="default", help="Optional schedule_preset (e.g. turbo8_4step_tail_b)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--output", default="outputs/quantized/w6a8_as_svd_turbo_r16.pt")
    return ap.parse_args()


@torch.no_grad()
def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(project_root))

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_path = validate_path_under_home(project_root / args.output, allow_missing=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exclude = {x.strip() for x in args.exclude_ids.split(",") if x.strip()}
    manifest = json.loads((project_root / args.manifest).read_text(encoding="utf-8"))
    calib_prompts = [p for p in manifest["prompts"] if str(p.get("id")) not in exclude][: args.max_prompts]
    if not calib_prompts:
        raise ValueError("No calibration prompts left after applying --exclude-ids.")

    # PROP-16: Strict disjointness assertion against all evaluation manifests (IDs + exact prompt text)
    eval_ids: set[str] = set()
    eval_texts: set[str] = set()
    for eval_rel in ("configs/eval/prompts_smoke.json", "configs/eval/prompts_core_30.json", "configs/eval/prompts_ref2va_12.json"):
        ep = project_root / eval_rel
        if ep.exists() and ep.resolve() != (project_root / args.manifest).resolve():
            ed = json.loads(ep.read_text(encoding="utf-8"))
            for item in ed.get("prompts", []):
                eval_ids.add(str(item.get("id", "")))
                eval_texts.add(str(item.get("prompt", "")).strip())
    for p in calib_prompts:
        if str(p.get("id", "")) in eval_ids or str(p.get("prompt", "")).strip() in eval_texts:
            raise ValueError(f"Calibration prompt leakage detected for id={p.get('id')!r} against eval manifests!")

    swap_blocks = int(args.block_swap)
    if swap_blocks < 0:
        swap_blocks = 10 if args.quant_mode == "int8_convrot" else 0
    print(
        f"[AS-SVD-Turbo] quant_mode={args.quant_mode} block_swap={swap_blocks} "
        f"on {len(calib_prompts)} strictly disjoint prompts: {[p['id'] for p in calib_prompts]}"
    )

    # 1. Capture audio-token input activations along real Turbo-4/8 trajectory on 1 GPU
    pipe = LifecyclePipeline(
        LifecycleConfig(
            num_inference_steps=args.steps,
            short_edge=args.short_edge,
            max_pixels=args.short_edge * 864,
            stage2_block_swap_blocks=swap_blocks,
            attention_backend="sageattn2",
            cache_mode="none",
            schedule_preset=args.schedule_preset,
            quant_mode=args.quant_mode,
            lora_checkpoint=str(project_root / args.lora_checkpoint),
            keep_fused_qkv=True,
            hoist_token_refiner=True,
            chunked_ffn_rows=8192,
            vram_cap_mib=23500,
        ),
        device=device,
        model_paths={
            "dit_checkpoint": str(project_root / args.w6a8_checkpoint),
            "text_encoder_checkpoint": str(project_root / args.text_encoder_checkpoint),
            "quant_mode": args.quant_mode,
        },
        project_root=project_root,
    )

    conds = []
    for p in calib_prompts:
        conds.append((p, pipe.encode_conditions(p["prompt"])))

    # Load W6A8 model with fused to_qkv & Turbo LoRA, register hooks to sample token_tags == 2 inputs
    dit = pipe._load_transformer_from_cfg(pipe.model_paths)
    pipe.components["transformer"] = dit

    audio_samples: dict[str, list[torch.Tensor]] = {}
    max_rows_per_layer = int(args.max_audio_rows)
    handles: list[Any] = []

    def _make_hook(layer_name: str):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0]
            tags = get_active_token_tags()
            if tags is None or x.ndim != 3 or x.shape[1] != tags.numel():
                return
            aud_mask = tags.to(device=x.device) == 2
            if not bool(aud_mask.any()):
                return
            buf = audio_samples.setdefault(layer_name, [])
            cur_rows = sum(int(t.shape[0]) for t in buf)
            if cur_rows >= max_rows_per_layer:
                return
            take = min(int(aud_mask.sum().item()), max_rows_per_layer - cur_rows)
            buf.append(x[0, aud_mask][:take].detach().to("cpu", dtype=torch.bfloat16))

        return _hook

    target_layers: dict[str, QuantizedLinear] = {}
    for name, mod in dit.named_modules():
        if name.startswith("transformer_blocks.") and isinstance(mod, QuantizedLinear):
            target_layers[name] = mod
            handles.append(mod.register_forward_pre_hook(_make_hook(name)))

    try:
        for p, cb in conds:
            gen = torch.Generator(device="cpu").manual_seed(int(p.get("seed", 42)))
            pipe.denoise_latents(
                cb,
                num_frames=args.num_frames,
                height=args.short_edge,
                width=864,
                num_inference_steps=args.steps,
                generator=gen,
                unload_after=False,  # Fix 16-3: keep hooked DiT resident across all 6 calibration prompts!
            )
    finally:
        for h in handles:
            h.remove()

    if pipe._block_swap_mgr is not None:
        pipe._block_swap_mgr.detach()
        pipe._block_swap_mgr = None
    dit.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[AS-SVD-Turbo] Captured audio activations for {len(audio_samples)}/{len(target_layers)} layers.")

    # 2. Load BF16 base state dict (LoRA-free!) with keep_fused_qkv=True to compute exact delta_w in ConvRot basis
    loader = UnifiedCheckpointLoader()
    bf16_bundle = loader.load_transformer_state_dict(
        project_root / args.bf16_checkpoint,
        allow_pruned_adaln=True,
        dequantize=False,
        device="cpu",
        keep_fused_qkv=True,
    )

    residuals: dict[str, dict[str, torch.Tensor]] = {}
    total_bytes = 0
    for idx, (name, qmod) in enumerate(target_layers.items()):
        w_key = f"{name}.weight"
        if name not in audio_samples or w_key not in bf16_bundle.state_dict:
            continue
        x_aud = torch.cat(audio_samples[name], dim=0).to(device=device, dtype=torch.float32)
        w_bf16 = bf16_bundle.state_dict.pop(w_key).to(device=device, dtype=torch.float32)
        qmod.to(device)
        w_q_rot = qmod.dequantize_weight(torch.float32).to(device=device)
        qmod.to("cpu")

        is_w4_layer = getattr(qmod, "_comfy_raw_format", None) == "w4p2_int8"
        if name.endswith(".attn.to_qkv"):
            r_eff = args.w4_qkv_rank if (is_w4_layer and args.w4_qkv_rank > 0) else args.qkv_rank
        elif name.endswith(".ff.net.0.proj"):
            r_eff = args.fc1_rank
        elif name.endswith(".ff.net.2") and args.fc2_rank > 0:
            r_eff = args.fc2_rank
        else:
            r_eff = args.rank
        u_a, v_a = build_as_svd_residual(
            w_bf16,
            w_q_rot,
            x_aud,
            basis_rank=max(64, r_eff * 2),
            residual_rank=r_eff,
            rotation_block_size=qmod.cfg.rotation_block_size if qmod._use_rotation else 0,
            convrot_kind=qmod.cfg.convrot_kind,
            smooth_scales=qmod.smooth_scales,
            pre_quant_scale=qmod.pre_quant_scale if qmod.pre_quant_scale.numel() > 0 else None,
        )
        u_cpu = u_a.cpu()
        v_cpu = v_a.cpu()
        residuals[name] = {"U_a": u_cpu, "V_a": v_cpu}
        total_bytes += u_cpu.numel() * u_cpu.element_size() + v_cpu.numel() * v_cpu.element_size()
        del x_aud, w_bf16, w_q_rot, u_a, v_a
        if (idx + 1) % 50 == 0:
            torch.cuda.empty_cache()
            print(f"[AS-SVD-Turbo] Computed {idx + 1}/{len(target_layers)} layers ({total_bytes / (1024**2):.1f} MiB)...")

    del dit, bf16_bundle
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    payload = {
        "as_svd_residuals": residuals,
        "meta": {
            "quant_mode": args.quant_mode,
            "calib_prompt_ids": [p["id"] for p in calib_prompts],
            "excluded_ids": sorted(exclude),
            "rank": args.rank,
            "qkv_rank": args.qkv_rank,
            "steps": args.steps,
            "num_layers": len(residuals),
            "total_mib": round(total_bytes / (1024**2), 2),
        },
    }
    torch.save(payload, str(out_path))
    print(f"[AS-SVD-Turbo] Saved {len(residuals)} layers ({total_bytes / (1024**2):.2f} MiB) -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
