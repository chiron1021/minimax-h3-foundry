#!/usr/bin/env python3
"""PROP-20D (Fix 20-9): Offline tensorwise FP8 E4M3 export for MiniMax-H3 ViT3D Video VAE decoder.

Quantizes the 36 decoder transformer blocks' large `nn.Linear` weights (`to_q/k/v/out`, `fc1/fc2`)
to tensorwise `float8_e4m3fn` + scalar `float32` scale (`~2.26 GiB` vs `4.515 GiB` FP16),
while preserving `proj_in`, `proj_out`, `post_quant_conv`, and all FP32 norms/scales untouched.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from minimax_h3_foundry.utils.env_guard import enforce_home_env

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)  # 448.0


def _is_quantizable_vae_linear(key: str, tensor: torch.Tensor) -> bool:
    if not (key.startswith("decoder.transformer_blocks.") or key.startswith("decoder.blocks.")) or not key.endswith(".weight"):
        return False
    if tensor.ndim != 2:
        return False
    out_f, in_f = int(tensor.shape[0]), int(tensor.shape[1])
    if out_f < 1024 or in_f < 1024 or (out_f % 16 != 0) or (in_f % 16 != 0):
        return False
    # Exclude norms/scales/embeddings explicitly
    if any(tok in key for tok in ("norm", "scale", "proj_in", "proj_out")):
        return False
    return True


def export_decoder_only_vae_fp8(src_fp16: Path, dst_fp8: Path) -> dict[str, float]:
    sd = load_file(str(src_fp16), device="cpu")
    out_sd: dict[str, torch.Tensor] = {}
    quant_count = 0
    kept_count = 0
    for k, v in sd.items():
        if _is_quantizable_vae_linear(k, v):
            vf = v.float()
            amax = float(vf.abs().max().item())
            scale = max(amax / FP8_MAX, 1e-8)
            q = (vf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).contiguous()
            out_sd[k] = q
            out_sd[f"{k}.__fp8_scale__"] = torch.tensor(scale, dtype=torch.float32)
            quant_count += 1
        else:
            out_sd[k] = v.contiguous()
            kept_count += 1

    dst_fp8.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_sd, str(dst_fp8), metadata={"format": "minimax_h3_vae_decoder_fp8_tensorwise"})
    size_gib = dst_fp8.stat().st_size / (1024.0 ** 3)
    return {"quantized_linears": quant_count, "kept_tensors": kept_count, "size_gib": size_gib}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src",
        default="outputs/quantized/video_vae_decoder_fp16.safetensors",
        help="Source FP16 decoder-only Video VAE safetensors",
    )
    ap.add_argument(
        "--dst",
        default="outputs/quantized/video_vae_decoder_fp8.safetensors",
        help="Destination FP8 tensorwise decoder-only Video VAE safetensors",
    )
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    src = (root / args.src) if not Path(args.src).is_absolute() else Path(args.src)
    dst = (root / args.dst) if not Path(args.dst).is_absolute() else Path(args.dst)
    info = export_decoder_only_vae_fp8(src, dst)
    print(f"Exported {dst} -> {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
