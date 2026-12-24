#!/usr/bin/env python3
"""PROP-21 Fix 21-4: Zero-DiT-GPU `prompts_smoke.json` Embedding Gate for MC-ARA v1 vs v2 vs W4.

Computes exact cosine similarity & relative L2 against `Qwen3-VL-32B NVFP4` on all 8 held-out
`configs/eval/prompts_smoke.json` prompts in BOTH raw `5120-d` space AND downstream
`token_refiner(context_embedder(.))` space (~15s total on 1 GPU!).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from minimax_h3_foundry.models.text_encoder_adapter import Qwen3VLAdapterLoader
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home


def _load_frozen_refiner(project_root: Path, device: torch.device):
    from scripts.train_mc_ara import _load_frozen_context_refiner

    return _load_frozen_context_refiner(
        project_root,
        "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        device,
    )


@torch.no_grad()
def _encode_all(
    prompts: list[str],
    *,
    ckpt: Path,
    cfg_dir: Path,
    tok_dir: Path,
    proc_dir: Path,
    device: torch.device,
    mc_ara_ckpt: Path | None = None,
) -> tuple[list[torch.Tensor], float, float]:
    loader = Qwen3VLAdapterLoader()
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    results = loader.load_model_and_encode_batch(
        prompts,
        checkpoint_path=ckpt,
        config_path=cfg_dir,
        tokenizer_dir=tok_dir,
        processor_dir=proc_dir,
        device=device,
        torch_dtype=torch.bfloat16,
        keep_embed_on_cpu=True,
        low_vram_mode=False,
        mc_ara_checkpoint=mc_ara_ckpt,
        mc_ara_int8_trunk=False,
    )
    dt = time.perf_counter() - t0
    peak_gib = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    embs = [e[0].float().cpu() for e, _ in results]
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return embs, dt, peak_gib


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/eval/prompts_smoke.json")
    ap.add_argument("--candidates", nargs="+", required=True, help="List of `label=ckpt_path[:mc_ara_pt]` specs")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    data = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    prompts = [str(it["prompt"]) for it in data["prompts"]]
    tok_dir = root / "models/MiniMax-H3/tokenizer"
    proc_dir = root / "models/MiniMax-H3/processor"

    t_embs, t_dt, t_peak = _encode_all(
        prompts,
        ckpt=root / "models/Comfy-Org-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        cfg_dir=root / "models/MiniMax-H3/text_encoder",
        tok_dir=tok_dir,
        proc_dir=proc_dir,
        device=device,
    )
    print(f"[Teacher 32B] {len(prompts)} prompts encoded in {t_dt:.2f}s (peak={t_peak:.2f} GiB)")

    ctx_emb, tok_ref = _load_frozen_refiner(root, device)
    with torch.no_grad():
        t_refs = [tok_ref(ctx_emb(e.unsqueeze(0).to(device=device, dtype=torch.bfloat16)))[0].float().cpu() for e in t_embs]

    for spec in args.candidates:
        label, rhs = spec.split("=", 1)
        if ":" in rhs:
            c_rel, mc_rel = rhs.split(":", 1)
            mc_p = validate_path_under_home(root / mc_rel if not Path(mc_rel).is_absolute() else mc_rel)
        else:
            c_rel, mc_p = rhs, None
        c_p = validate_path_under_home(root / c_rel if not Path(c_rel).is_absolute() else c_rel)
        cfg_d = c_p if c_p.is_dir() else (root / ("models/Qwen3-VL-4B-Instruct" if "4b" in c_p.name.lower() else "models/Qwen3-VL-8B-Instruct"))
        c_embs, c_dt, c_peak = _encode_all(
            prompts,
            ckpt=c_p,
            cfg_dir=cfg_d,
            tok_dir=tok_dir,
            proc_dir=proc_dir,
            device=device,
            mc_ara_ckpt=mc_p,
        )
        raw_cos, ref_cos, rel_l2s = [], [], []
        with torch.no_grad():
            for ce, te, tr in zip(c_embs, t_embs, t_refs):
                m = min(ce.shape[0], te.shape[0])
                raw_cos.append(float(F.cosine_similarity(ce[:m], te[:m], dim=-1).mean().item()))
                rel_l2s.append(float(((ce[:m] - te[:m]).norm() / te[:m].norm().clamp(min=1e-6)).item()))
                cr = tok_ref(ctx_emb(ce[:m].unsqueeze(0).to(device=device, dtype=torch.bfloat16)))[0].float().cpu()
                ref_cos.append(float(F.cosine_similarity(cr, tr[:m], dim=-1).mean().item()))
        print(
            f"[{label:22s}] time={c_dt:5.2f}s peak={c_peak:4.2f}G | "
            f"raw_cos={np.mean(raw_cos):.5f} (min={np.min(raw_cos):.4f}) | "
            f"refined_cos={np.mean(ref_cos):.5f} (min={np.min(ref_cos):.4f}) | rel_l2={np.mean(rel_l2s):.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
