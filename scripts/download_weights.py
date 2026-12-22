#!/usr/bin/env python3
"""CLI entrypoint for staged zero-copy ModelScope downloads."""

from __future__ import annotations

import argparse
import sys

from minimax_h3_foundry.models.downloader import DEFAULT_MANIFEST_PATH, ModelScopeDownloader
from minimax_h3_foundry.utils.env_guard import enforce_home_env


def main(argv: list[str] | None = None) -> int:
    enforce_home_env(overwrite=False)
    parser = argparse.ArgumentParser(description="Download MiniMax-H3 tiers from ModelScope.")
    parser.add_argument(
        "--tier",
        default="tier0_minimal",
        help="Manifest tier to download: tier0_minimal (0), tier_a_ext (a), tier_b_teacher (b), tier_c_extensions (c), or all.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to models_manifest.yaml.",
    )
    parser.add_argument(
        "--models-root",
        default=None,
        help="Optional override for models directory (must remain under /home/chikaitian).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent HTTP range streams per large file (default: 8).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing files and symlinks without downloading.",
    )
    args = parser.parse_args(argv)

    dl = ModelScopeDownloader(
        manifest_path=args.manifest,
        models_root=args.models_root,
        workers=args.workers,
    )
    tiers = (
        ["tier0_minimal", "tier_a_ext", "tier_b_teacher", "tier_c_extensions"]
        if args.tier.strip().lower() == "all"
        else [args.tier]
    )

    grand_total = 0
    for tier in tiers:
        res = dl.download_tier(tier, verify_only=args.verify_only)
        grand_total += res.total_bytes
        print(f"[download_weights] tier={res.tier} files={len(res.files)} total_gb={res.total_bytes / 1e9:.3f}")
        for vf in res.files:
            if vf.actual_bytes >= 1_000_000 or vf.safetensors_ok is not None:
                print(
                    f"  - {vf.local_path} | {vf.actual_bytes:,} B ({vf.actual_bytes / 1e9:.3f} GB)"
                    + (f" | safetensors_ok={vf.safetensors_ok}" if vf.safetensors_ok is not None else "")
                )
        for name, lpath in res.symlinks.items():
            print(f"  [symlink] {lpath} -> {lpath.resolve()}")

    print(f"[download_weights] DONE grand_total_gb={grand_total / 1e9:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
