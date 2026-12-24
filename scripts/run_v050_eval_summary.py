#!/usr/bin/env python3
"""Generate reproducible Markdown leaderboard tables & verify zero broken README links for release reports."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from minimax_h3_foundry.utils.env_guard import enforce_home_env


def verify_markdown_links(md_path: Path, repo_root: Path) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    broken: list[str] = []
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
        href = match.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:", "#", "file://")):
            continue
        target = href.split("#", 1)[0]
        if not target:
            continue
        p = (md_path.parent / target).resolve()
        if not p.exists() and not (repo_root / target).exists():
            broken.append(href)
    return broken


def summarize_runs(run_ids: list[str], bench_root: Path) -> str:
    lines = [
        "| Run ID | Peak VRAM (S1/S2/S3) | Host RAM | E2E Amortized (Cold / Warm) | VBench-16 (Qual/Sem) | PickScore | `RAFT E_warp` ↓ | CLAP ↑ | RMS (SNR) | AV-Sync ↓ | Collapse |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rid in run_ids:
        rp = bench_root / rid / "report.json"
        if not rp.exists():
            continue
        d = json.loads(rp.read_text(encoding="utf-8"))
        se = d.get("system_efficiency", {})
        vm = d.get("visual_metrics", {})
        am = d.get("audio_av_metrics", {})
        pk = float(se.get("overall_vram_peak_mib", 0.0)) / 1024.0
        s1 = float(se.get("stage1_vram_peak_mib", 0.0)) / 1024.0
        s2 = float(se.get("stage2_vram_peak_mib", 0.0)) / 1024.0
        s3 = float(se.get("stage3_vram_peak_mib", 0.0)) / 1024.0
        ram = float(se.get("host_ram_peak_mib", 0.0)) / 1024.0
        e2e = float(se.get("e2e_latency_s", 0.0))
        cold = se.get("cold_e2e_s")
        warm = se.get("warm_steady_e2e_s")
        lat_str = f"`{e2e:.1f}s`"
        if cold is not None and warm is not None:
            lat_str = f"`{e2e:.1f}s` (`{float(cold):.1f}` / **`{float(warm):.1f}`**)"
        col = f"{len(d.get('audio_collapse_failures', []))}/{d.get('n_completed', 0)}"
        lines.append(
            f"| `{rid}` | `{pk:.2f}G` (`{s1:.1f}/{s2:.1f}/{s3:.1f}`) | `{ram:.1f}G` | {lat_str} | "
            f"`{vm.get('vbench16_total', 0):.2f}` (`{vm.get('vbench16_quality', 0):.2f}/{vm.get('vbench16_semantic', 0):.2f}`) | "
            f"`{vm.get('pickscore', 0):.2f}` | `{vm.get('raft_e_warp', 0):.5f}` | `{am.get('clap_score', 0):.4f}` | "
            f"`{am.get('audio_rms_db', 0):.2f}` (`{am.get('audio_snr_db', 0):.2f}`) | `{am.get('av_sync_abs_offset_ms', 0):.1f}ms` | `{col}` |"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--check-readme", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    if args.runs:
        print(summarize_runs(args.runs, root / "outputs" / "benchmarks"))
    if args.check_readme:
        broken = verify_markdown_links(root / "README.md", root)
        if broken:
            print("BROKEN README LINKS:", broken)
            return 1
        print("README.md link check: 0 broken links!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
