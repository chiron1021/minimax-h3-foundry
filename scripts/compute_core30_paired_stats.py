#!/usr/bin/env python3
"""Compute 30-prompt paired Bootstrap 95% CI & Wilcoxon statistics against a Gold Teacher report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from minimax_h3_foundry.eval.stats_engine import compare_benchmark_samples
from minimax_h3_foundry.utils.env_guard import enforce_home_env


def _load_samples(run_dir: Path) -> list[dict]:
    p = run_dir / "samples.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-run", required=True)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--write-back", action="store_true", help="Write paired_stats_vs_teacher back into candidate report.json")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    bench_root = root / "outputs" / "benchmarks"
    t_samples = _load_samples(bench_root / args.teacher_run)

    for cid in args.candidates:
        c_dir = bench_root / cid
        c_samples = _load_samples(c_dir)
        stats = compare_benchmark_samples(c_samples, t_samples)
        print(f"\n=== Paired Stats (N={len(c_samples)}): {cid} vs {args.teacher_run} ===")
        for k in (
            "vbench16_total",
            "vbench16_quality",
            "vbench16_semantic",
            "pickscore",
            "siglip_prob",
            "raft_e_warp",
            "clap_score",
            "audio_rms_db",
            "audio_snr_db",
            "av_sync_abs_offset_ms",
            "e2e_latency_s",
        ):
            if k in stats:
                st = stats[k]
                ci = st["bootstrap_ci95"]
                print(
                    f"  {k:22s}: cand={st['mean_candidate']:8.4f} vs base={st['mean_baseline']:8.4f} "
                    f"| diff={st['mean_diff']:+8.4f} CI95=[{ci[0]:+.4f}, {ci[1]:+.4f}] "
                    f"| win={st['win_rate_pct']:5.1f}% p_wilc={st['p_wilcoxon']:.4f}"
                )
        if args.write_back:
            rp = c_dir / "report.json"
            d = json.loads(rp.read_text(encoding="utf-8"))
            d["paired_stats_vs_teacher"] = stats
            rp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
