#!/usr/bin/env python3
"""PROP-17 Upgrade B: Export decoder-only FP16 Video VAE safetensors (`4.51 GiB` vs `10.42 GB`).

Strips unused `encoder.*` and `quant_conv.*` weights (`0.672 GiB` FP32) and saves `decoder.*` +
`post_quant_conv.*` in native `float16` (preserving `_keep_in_fp32_modules` norms/scales in `float32`)
for `~4.5×` faster cold Stage-3 VAE loading.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home

_FP32_KEEP_SUBSTRS = ("norm1", "norm2", "norm_out", "scale1", "scale2")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export decoder-only FP16 MiniMax-H3 Video VAE safetensors.")
    ap.add_argument("--vae-dir", default="models/MiniMax-H3/vae")
    ap.add_argument("--output", default="outputs/quantized/video_vae_decoder_fp16.safetensors")
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(project_root))

    from diffusers.models.autoencoders import AutoencoderKLMiniMaxH3

    vae_dir = validate_path_under_home(project_root / args.vae_dir)
    out_path = validate_path_under_home(project_root / args.output, allow_missing=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(vae_dir), torch_dtype=torch.float32, local_files_only=True)
    sd_out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for k, v in vae.state_dict().items():
        if not (k.startswith("decoder.") or k.startswith("post_quant_conv.")):
            continue
        if v.is_floating_point():
            keep_fp32 = any(sub in k for sub in _FP32_KEEP_SUBSTRS)
            t = v.detach().to(torch.float32 if keep_fp32 else torch.float16).contiguous().cpu()
        else:
            t = v.detach().contiguous().cpu()
        sd_out[k] = t
        total_bytes += t.numel() * t.element_size()

    save_file(sd_out, str(out_path))
    dt = time.perf_counter() - t0
    print(f"[ExportDecoderVAE] Saved {len(sd_out)} tensors ({total_bytes / (1024**3):.3f} GiB) -> {out_path} in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
