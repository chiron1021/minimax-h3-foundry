"""PROP-26B Verification: Measure cold Stage-2 load, `VmHWM`, and bit-exact parity of `disk_ring_buffer` vs `ring_buffer`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from minimax_h3_foundry.models.lifecycle_pipeline import ConditioningBundle, LifecyclePipeline  # noqa: E402


def _read_vmhwm_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return float(line.split()[1]) / 1024.0
    return 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--mode", choices=("disk_ring_buffer", "ring_buffer"), required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    args = ap.parse_args()

    prof = yaml.safe_load(args.profile.read_text(encoding="utf-8"))
    prof["lifecycle"]["host_ram_mode"] = args.mode
    if args.mode == "ring_buffer":
        prof["lifecycle"].pop("ring_archive_manifest", None)

    pipe = LifecyclePipeline.from_profile(prof, device="cuda:0", project_root=REPO_ROOT)
    t0 = time.perf_counter()
    tr = pipe._load_transformer_from_cfg(None)
    pipe.components["transformer"] = tr
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    ram_after_load = _read_vmhwm_mib()

    torch.manual_seed(1234)
    cond = ConditioningBundle(
        prompt_embeds=torch.randn((1, 24, 5120), dtype=torch.bfloat16) * 0.1,
        text_token_tags=torch.ones((24,), dtype=torch.long),
    )
    gen = torch.Generator(device="cpu").manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    t1 = time.perf_counter()
    lat = pipe.denoise_latents(
        cond,
        num_frames=22,  # 17*1 + 5 -> fast 1-step exact parity check across all 50 blocks!
        height=256,
        width=256,
        num_inference_steps=1,
        generator=gen,
        unload_after=True,
    )
    torch.cuda.synchronize()
    denoise_s = time.perf_counter() - t1
    vram_peak = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    ram_peak = _read_vmhwm_mib()

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"video": lat.video_latents.cpu(), "audio": lat.audio_latents.cpu()}, args.out_pt)
    print(
        json.dumps(
            {
                "mode": args.mode,
                "load_s": round(load_s, 3),
                "denoise_1step_s": round(denoise_s, 3),
                "vram_peak_mib": round(vram_peak, 2),
                "vmhwm_after_load_mib": round(ram_after_load, 2),
                "vmhwm_peak_mib": round(ram_peak, 2),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
