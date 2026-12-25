#!/usr/bin/env python3
"""PROP-57A: Export decoder-only ConvRot-INT8 (B4, bs=256) FFN Video VAE safetensors (`~2.81 GiB` vs `4.51 GiB`).

Applies exact orthogonal B4^{⊗4} (256×256) Kronecker rotation offline to all 36 decoder FFN
linear weights (`decoder.transformer_blocks.*.ff.net.0.proj.weight` and `.ff.net.2.weight`)
and quantizes them per-output-channel to INT8 (`PSNR ~57.86 dB`, `-1.69 GiB` VRAM).
Attention linears (`to_q/k/v/out`) and convs stay FP16; norms/scales stay FP32.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from minimax_h3_foundry.quant.convrot import comfy_b4_kronecker_matrix
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home

_FP32_KEEP_SUBSTRS = ("norm1", "norm2", "norm_out", "scale1", "scale2")


def _is_decoder_ffn_weight(key: str) -> bool:
    return (
        key.startswith("decoder.transformer_blocks.")
        and (key.endswith(".ff.net.0.proj.weight") or key.endswith(".ff.net.2.weight"))
    )


def _is_decoder_ffn_bias(key: str) -> bool:
    return (
        key.startswith("decoder.transformer_blocks.")
        and (key.endswith(".ff.net.0.proj.bias") or key.endswith(".ff.net.2.bias"))
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Export ConvRot-INT8 FFN decoder-only MiniMax-H3 Video VAE.")
    ap.add_argument("--vae-dir", default="models/MiniMax-H3/vae")
    ap.add_argument("--output", default="outputs/quantized/video_vae_decoder_convrot_int8_ffn.safetensors")
    ap.add_argument("--block-size", type=int, default=256)
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(project_root))

    from diffusers.models.autoencoders import AutoencoderKLMiniMaxH3

    vae_dir = validate_path_under_home(project_root / args.vae_dir)
    out_path = validate_path_under_home(project_root / args.output, allow_missing=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    bs = int(args.block_size)
    b4 = comfy_b4_kronecker_matrix(bs, dtype=torch.float32, device="cpu")
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(vae_dir), torch_dtype=torch.float32, local_files_only=True)

    sd_out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    n_quant = 0
    rel_errs: list[float] = []

    for k, v in vae.state_dict().items():
        if not (k.startswith("decoder.") or k.startswith("post_quant_conv.")):
            continue
        if _is_decoder_ffn_weight(k):
            w = v.detach().to(torch.float32)
            out_f, in_f = int(w.shape[0]), int(w.shape[1])
            assert in_f % bs == 0, f"{k}: in_features={in_f} not divisible by {bs}"
            # Exact orthogonal B4 rotation along input dim: (x @ B4) @ (W @ B4)^T == x @ W^T
            w_rot = (w.reshape(out_f, in_f // bs, bs) @ b4).reshape(out_f, in_f)
            scale = (w_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8).to(torch.float32)
            wq = torch.clamp(torch.round(w_rot / scale.unsqueeze(1)), -127, 127).to(torch.int8).contiguous().cpu()
            w_deq = wq.float() * scale.unsqueeze(1)
            rel_err = float((w_deq - w_rot).norm() / w_rot.norm().clamp(min=1e-8))
            rel_errs.append(rel_err)

            sd_out[k] = wq
            scale_key = k[:-7] + ".__convrot_int8_scale__"
            sd_out[scale_key] = scale.contiguous().cpu()
            total_bytes += wq.numel() * wq.element_size() + scale.numel() * scale.element_size()
            n_quant += 1
        elif _is_decoder_ffn_bias(k):
            t = v.detach().to(torch.float32).contiguous().cpu()
            sd_out[k] = t
            total_bytes += t.numel() * t.element_size()
        elif v.is_floating_point():
            keep_fp32 = any(sub in k for sub in _FP32_KEEP_SUBSTRS)
            t = v.detach().to(torch.float32 if keep_fp32 else torch.float16).contiguous().cpu()
            sd_out[k] = t
            total_bytes += t.numel() * t.element_size()
        else:
            t = v.detach().contiguous().cpu()
            sd_out[k] = t
            total_bytes += t.numel() * t.element_size()

    save_file(sd_out, str(out_path))
    dt = time.perf_counter() - t0
    mean_err = sum(rel_errs) / max(1, len(rel_errs))
    print(
        f"[ExportVAEConvRotINT8] Saved {len(sd_out)} tensors ({n_quant} FFN INT8 matrices, "
        f"mean_rel_err={mean_err:.5f}, {total_bytes / (1024**3):.3f} GiB) -> {out_path} in {dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
