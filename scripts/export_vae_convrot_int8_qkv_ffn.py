#!/usr/bin/env python3
"""PROP-69A: Export decoder-only ConvRot-INT8 (B4, bs=256) QKV + FFN Video VAE safetensors (`~1.85 GiB`).

Extends `export_video_vae_convrot_int8_ffn.py` by ALSO fusing & ConvRot-INT8-quantizing
`decoder.transformer_blocks.*.attn.to_q/to_k/to_v` -> `.attn.to_qkv.weight` (`[6144, 2048]` int8)
+ `.attn.to_qkv.__convrot_int8_scale__` (`[6144]` fp32) + `.attn.to_qkv.bias` (if present).
`to_out` and convs stay FP16 (pre-falsification: keeping `to_out` FP16 preserves `46.82 dB` PSNR!);
norms and residual scales stay FP32.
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


def _quantize_convrot_int8(w: torch.Tensor, b4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    bs = int(b4.shape[0])
    w32 = w.detach().to(torch.float32)
    out_f, in_f = int(w32.shape[0]), int(w32.shape[1])
    assert in_f % bs == 0, f"in_features={in_f} not divisible by {bs}"
    w_rot = (w32.reshape(out_f, in_f // bs, bs) @ b4).reshape(out_f, in_f)
    scale = (w_rot.abs().amax(dim=1) / 127.0).clamp(min=1e-8).to(torch.float32)
    wq = torch.clamp(torch.round(w_rot / scale.unsqueeze(1)), -127, 127).to(torch.int8).contiguous().cpu()
    w_deq = wq.float() * scale.unsqueeze(1)
    rel_err = float((w_deq - w_rot).norm() / w_rot.norm().clamp(min=1e-8))
    return wq, scale.contiguous().cpu(), rel_err


def main() -> int:
    ap = argparse.ArgumentParser(description="Export ConvRot-INT8 QKV+FFN decoder-only MiniMax-H3 Video VAE.")
    ap.add_argument("--vae-dir", default="models/MiniMax-H3/vae")
    ap.add_argument("--output", default="outputs/quantized/video_vae_decoder_convrot_int8_qkv_ffn.safetensors")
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
    raw_sd = vae.state_dict()

    # Collect decoder attention prefixes that have to_q/to_k/to_v
    qkv_prefixes: list[str] = []
    qkv_skip_keys: set[str] = set()
    for k in sorted(raw_sd.keys()):
        if k.startswith("decoder.transformer_blocks.") and k.endswith(".attn.to_q.weight"):
            pref = k[: -len(".attn.to_q.weight")]
            if f"{pref}.attn.to_k.weight" in raw_sd and f"{pref}.attn.to_v.weight" in raw_sd:
                qkv_prefixes.append(pref)
                for sub in (".attn.to_q", ".attn.to_k", ".attn.to_v"):
                    qkv_skip_keys.add(f"{pref}{sub}.weight")
                    qkv_skip_keys.add(f"{pref}{sub}.bias")

    sd_out: dict[str, torch.Tensor] = {}
    total_bytes = 0
    n_ffn_quant = 0
    n_qkv_quant = 0
    ffn_errs: list[float] = []
    qkv_errs: list[float] = []

    for pref in qkv_prefixes:
        wq_cat = torch.cat(
            [
                raw_sd[f"{pref}.attn.to_q.weight"],
                raw_sd[f"{pref}.attn.to_k.weight"],
                raw_sd[f"{pref}.attn.to_v.weight"],
            ],
            dim=0,
        )
        wq, scale, rel_err = _quantize_convrot_int8(wq_cat, b4)
        qkv_errs.append(rel_err)
        sd_out[f"{pref}.attn.to_qkv.weight"] = wq
        sd_out[f"{pref}.attn.to_qkv.__convrot_int8_scale__"] = scale
        total_bytes += wq.numel() * wq.element_size() + scale.numel() * scale.element_size()
        if (
            f"{pref}.attn.to_q.bias" in raw_sd
            and f"{pref}.attn.to_k.bias" in raw_sd
            and f"{pref}.attn.to_v.bias" in raw_sd
        ):
            bq_cat = (
                torch.cat(
                    [
                        raw_sd[f"{pref}.attn.to_q.bias"],
                        raw_sd[f"{pref}.attn.to_k.bias"],
                        raw_sd[f"{pref}.attn.to_v.bias"],
                    ],
                    dim=0,
                )
                .detach()
                .to(torch.float32)
                .contiguous()
                .cpu()
            )
            sd_out[f"{pref}.attn.to_qkv.bias"] = bq_cat
            total_bytes += bq_cat.numel() * bq_cat.element_size()
        n_qkv_quant += 1

    for k, v in raw_sd.items():
        if not (k.startswith("decoder.") or k.startswith("post_quant_conv.")):
            continue
        if k in qkv_skip_keys:
            continue
        if _is_decoder_ffn_weight(k):
            wq, scale, rel_err = _quantize_convrot_int8(v, b4)
            ffn_errs.append(rel_err)
            sd_out[k] = wq
            scale_key = k[:-7] + ".__convrot_int8_scale__"
            sd_out[scale_key] = scale
            total_bytes += wq.numel() * wq.element_size() + scale.numel() * scale.element_size()
            n_ffn_quant += 1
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
    mean_ffn = sum(ffn_errs) / max(1, len(ffn_errs))
    mean_qkv = sum(qkv_errs) / max(1, len(qkv_errs))
    print(
        f"[ExportVAEConvRotQKVFFN] Saved {len(sd_out)} tensors ({n_qkv_quant} QKV + {n_ffn_quant} FFN INT8 matrices, "
        f"qkv_rel_err={mean_qkv:.5f}, ffn_rel_err={mean_ffn:.5f}, {total_bytes / (1024**3):.3f} GiB) -> {out_path} in {dt:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
