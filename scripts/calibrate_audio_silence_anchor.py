#!/usr/bin/env python3
"""PROP-30B (Fix 30-1): Calibrate exact 32-dim Audio VAE silence attractor `mu_sil` (< 2 s).

Encodes 5.17 s of zero stereo waveform through `AutoencoderKLMiniMaxH3Audio.encode(...).latent_dist.mode()`,
discards 8 Conv1d edge frames (`[..., 8:-8]`), normalizes with `(z - latents_mean) / latents_std`,
and averages across channels/time to yield `mu_sil: (32,)` in normalized diffusion latent space.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import AutoencoderKLMiniMaxH3Audio

from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate Audio VAE normalized silence attractor mu_sil.")
    ap.add_argument("--audio-vae-dir", default="models/MiniMax-H3/audio_vae")
    ap.add_argument("--output", default="outputs/quantized/audio_vae_silence_anchor.pt")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    vae_dir = Path(args.audio_vae_dir)
    if not vae_dir.is_absolute():
        vae_dir = root / vae_dir
    out_p = Path(args.output)
    if not out_p.is_absolute():
        out_p = root / out_p
    out_p = validate_path_under_home(out_p, allow_missing=True)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(vae_dir), torch_dtype=torch.float32, local_files_only=True)
    vae = vae.to(dev).eval()

    with torch.no_grad():
        # Stereo 5.17 s @ 32 kHz (audio VAE internal rate) -> (2, 1, 165333)
        zero_wav = torch.zeros((2, 1, 165333), dtype=torch.float32, device=dev)
        z_raw = vae.encode(zero_wav).latent_dist.mode()  # (2, 32, T_a)
        z_mid = z_raw[..., 8:-8] if z_raw.shape[-1] > 20 else z_raw
        a_mean = torch.tensor(vae.config.latents_mean, device=dev, dtype=torch.float32).view(1, -1, 1)
        a_std = torch.tensor(vae.config.latents_std, device=dev, dtype=torch.float32).view(1, -1, 1)
        z_norm = (z_mid - a_mean) / a_std
        mu_sil = z_norm.mean(dim=(0, 2)).cpu()
        std_sil = z_norm.std(dim=(0, 2)).cpu()

    payload = {
        "mu_sil": mu_sil,
        "std_sil": std_sil,
        "mu_sil_l2": float(mu_sil.norm().item()),
        "z_raw_shape": list(z_raw.shape),
    }
    torch.save(payload, str(out_p))
    print(f"Saved Audio VAE silence anchor -> {out_p} | ||mu_sil||_2={payload['mu_sil_l2']:.4f} max|mu|={mu_sil.abs().max().item():.4f} std_max={std_sil.max().item():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
