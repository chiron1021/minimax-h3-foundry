"""Paired statistical inference engine for MiniMax-H3 Foundry benchmarks.

Implements SPEC §6.1 paired comparison protocol against Teacher / Baseline:
  - Paired Bootstrap 95% Confidence Interval (default n_boot=1000, seed=42)
  - Paired Wilcoxon signed-rank p-value
  - Paired t-test p-value
  - Directional Win Rate & Tie Rate
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import stats


# (metric_key, higher_is_better)
DEFAULT_PAIRED_METRICS: list[tuple[str, bool]] = [
    ("vbench16_total", True),
    ("vbench16_quality", True),
    ("vbench16_semantic", True),
    ("pickscore", True),
    ("siglip_prob", True),
    ("raft_e_warp", False),
    ("psnr", True),
    ("ssim", True),
    ("lpips_alex", False),
    ("audio_snr_db", True),
    ("audio_clip_ratio", False),
    ("audio_rms_db", True),
    ("clap_score", True),
    ("av_sync_abs_offset_ms", False),
    ("e2e_latency_s", False),
]


def compute_paired_statistics(
    candidate_vals: Sequence[float | None],
    baseline_vals: Sequence[float | None],
    *,
    higher_is_better: bool = True,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired Bootstrap 95% CI, Wilcoxon signed-rank p, paired t-test p, and Win Rate."""
    pairs = [
        (float(a), float(b))
        for a, b in zip(candidate_vals, baseline_vals)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)
    ]
    n = len(pairs)
    if n < 2:
        return {
            "n": n,
            "higher_is_better": bool(higher_is_better),
            "error": "insufficient_paired_samples",
        }

    a = np.asarray([p[0] for p in pairs], dtype=np.float64)
    b = np.asarray([p[1] for p in pairs], dtype=np.float64)
    diff = a - b

    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))

    # Paired bootstrap 95% CI (default n_boot=1000, seed=42)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    # Paired t-test
    if std_diff < 1e-12:
        t_stat, p_ttest = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(a, b)
        t_stat = float(t_res.statistic)
        p_ttest = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0

    # Paired Wilcoxon signed-rank test
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) == 0:
        p_wilcoxon = 1.0
    else:
        try:
            w_res = stats.wilcoxon(nonzero, zero_method="wilcox")
            p_wilcoxon = float(w_res.pvalue)
        except Exception:
            p_wilcoxon = 1.0

    if higher_is_better:
        wins = float(np.mean(diff > 1e-12))
    else:
        wins = float(np.mean(diff < -1e-12))
    ties = float(np.mean(np.abs(diff) <= 1e-12))

    return {
        "n": n,
        "higher_is_better": bool(higher_is_better),
        "mean_candidate": round(mean_a, 5),
        "mean_baseline": round(mean_b, 5),
        "mean_diff": round(mean_diff, 5),
        "std_diff": round(std_diff, 5),
        "bootstrap_ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
        "n_boot": int(n_boot),
        "seed": int(seed),
        "t_stat": round(t_stat, 4),
        "p_ttest": float(f"{p_ttest:.6g}"),
        "p_wilcoxon": float(f"{p_wilcoxon:.6g}"),
        "win_rate": round(wins, 4),
        "win_rate_pct": round(100.0 * wins, 2),
        "tie_rate_pct": round(100.0 * ties, 2),
    }


def _extract_metric_value(sample: dict[str, Any], key: str) -> float | None:
    if key in sample and sample[key] is not None:
        return float(sample[key])
    for sub in ("visual", "audio_av", "telemetry"):
        sub_obj = sample.get(sub)
        if isinstance(sub_obj, dict) and sub_obj.get(key) is not None:
            return float(sub_obj[key])
    return None


def compare_benchmark_samples(
    candidate_samples: Sequence[dict[str, Any]],
    baseline_samples: Sequence[dict[str, Any]],
    *,
    metric_specs: Sequence[tuple[str, bool]] = DEFAULT_PAIRED_METRICS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Align candidate vs baseline per-sample dicts by prompt_id/id and compute paired stats."""
    cand_by_id = {
        str(s.get("prompt_id") or s.get("id") or i): s for i, s in enumerate(candidate_samples)
    }
    base_by_id = {
        str(s.get("prompt_id") or s.get("id") or i): s for i, s in enumerate(baseline_samples)
    }
    common_ids = [pid for pid in cand_by_id if pid in base_by_id]
    if not common_ids:
        return {}

    results: dict[str, dict[str, Any]] = {}
    for key, higher_is_better in metric_specs:
        c_vals = [_extract_metric_value(cand_by_id[pid], key) for pid in common_ids]
        b_vals = [_extract_metric_value(base_by_id[pid], key) for pid in common_ids]
        valid_pairs = sum(1 for a, b in zip(c_vals, b_vals) if a is not None and b is not None)
        if valid_pairs >= 2:
            results[key] = compute_paired_statistics(
                c_vals,
                b_vals,
                higher_is_better=higher_is_better,
                n_boot=n_boot,
                seed=seed,
            )
    return results
