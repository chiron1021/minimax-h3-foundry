"""Contract & regression tests for paired stats_engine, report.json schema, and iterate_optimize loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from minimax_h3_foundry.eval.benchmark_suite import (
    BenchmarkConfig,
    BenchmarkSuite,
    _benchmark_shard_worker,
)
from minimax_h3_foundry.eval.iterate_optimize import (
    IterateOptimizeController,
    OptimizationProposal,
    apply_config_patch,
    build_default_subagent_b_queue,
    evaluate_accept_gate,
)
from minimax_h3_foundry.eval.stats_engine import compare_benchmark_samples, compute_paired_statistics
from minimax_h3_foundry.eval.visual_metrics import VisualEvalConfig, VisualMetricsEvaluator, _unwrap_feature_tensor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_paired_stats_bootstrap_wilcoxon_ttest_and_winrate() -> None:
    cand = [0.85, 0.87, 0.84, 0.89, 0.86, 0.88, 0.83, 0.90]
    base = [0.80, 0.82, 0.81, 0.84, 0.82, 0.83, 0.80, 0.85]

    res1 = compute_paired_statistics(cand, base, higher_is_better=True, n_boot=1000, seed=42)
    res2 = compute_paired_statistics(cand, base, higher_is_better=True, n_boot=1000, seed=42)
    assert res1 == res2  # Exact seed reproducibility
    assert res1["n"] == 8
    assert res1["n_boot"] == 1000
    assert res1["mean_diff"] > 0.0
    ci_lo, ci_hi = res1["bootstrap_ci95"]
    assert ci_lo <= res1["mean_diff"] <= ci_hi
    assert ci_lo > 0.0
    assert res1["p_wilcoxon"] < 0.05
    assert res1["p_ttest"] < 0.01
    assert res1["win_rate"] == pytest.approx(1.0)

    # Lower-is-better metric (e.g., e2e_latency_s)
    lat_cand = [40.0, 42.0, 39.0, 41.0, 43.0, 38.0]
    lat_base = [60.0, 61.0, 59.0, 62.0, 60.0, 58.0]
    lat_res = compute_paired_statistics(lat_cand, lat_base, higher_is_better=False, n_boot=1000, seed=42)
    assert lat_res["mean_diff"] < 0.0
    assert lat_res["win_rate"] == pytest.approx(1.0)

    # Identical series -> ties 100%, p=1.0
    tie_res = compute_paired_statistics(base, base, higher_is_better=True)
    assert tie_res["mean_diff"] == 0.0
    assert tie_res["p_wilcoxon"] == 1.0
    assert tie_res["p_ttest"] == 1.0
    assert tie_res["tie_rate_pct"] == pytest.approx(100.0)

    # Nested benchmark sample comparison
    c_samples = [
        {"prompt_id": f"p{i}", "visual": {"vbench16_total": c}, "audio_av": {"av_sync_abs_offset_ms": 12.0}}
        for i, c in enumerate(cand)
    ]
    b_samples = [
        {"prompt_id": f"p{i}", "visual": {"vbench16_total": b}, "audio_av": {"av_sync_abs_offset_ms": 18.0}}
        for i, b in enumerate(base)
    ]
    paired = compare_benchmark_samples(c_samples, b_samples, n_boot=1000, seed=42)
    assert "vbench16_total" in paired
    assert "av_sync_abs_offset_ms" in paired
    assert paired["av_sync_abs_offset_ms"]["win_rate"] == pytest.approx(1.0)


def test_benchmark_report_json_schema_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Avoid slow Lustre import of `transformers` when CLAP weights are absent in CPU dry-run
    monkeypatch.setattr(
        "minimax_h3_foundry.eval.audio_av_metrics.AudioAVEvaluator._lazy_init_clap",
        lambda self: None,
    )
    tmp_root = tmp_path / "test_bench_schema"
    tmp_root.mkdir(parents=True, exist_ok=True)
    manifest_path = tmp_root / "tiny_manifest.json"
    smoke_data = json.loads((PROJECT_ROOT / "configs/eval/prompts_smoke.json").read_text(encoding="utf-8"))
    smoke_data["prompts"] = smoke_data["prompts"][:2]
    manifest_path.write_text(json.dumps(smoke_data), encoding="utf-8")

    run_id = "pytest_dry_schema"
    run_dir = tmp_root / run_id
    if (run_dir / "samples.jsonl").exists():
        (run_dir / "samples.jsonl").unlink()

    cfg = BenchmarkConfig(
        run_id=run_id,
        profile_path=PROJECT_ROOT / "configs/deploy/rtx4090_24gb_int8.yaml",
        manifest_path=manifest_path,
        output_root=tmp_root,
        gpus=[0],
        resume=True,
        dry_run=True,
        skip_guards=True,
        use_heavy_visual_backbones=False,
    )
    suite = BenchmarkSuite(cfg)
    report = suite.run()

    report_path = run_dir / "report.json"
    assert report_path.is_file()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))

    for top_key in (
        "run_id",
        "profile_name",
        "manifest_suite",
        "n_prompts",
        "n_completed",
        "system_efficiency",
        "visual_metrics",
        "audio_av_metrics",
        "audio_collapse_failures",
        "paired_stats_vs_teacher",
        "samples_jsonl_path",
        "samples",
    ):
        assert top_key in loaded, f"Missing top-level report key {top_key!r}"

    assert loaded["n_prompts"] == 2
    assert loaded["n_completed"] == 2

    eff = loaded["system_efficiency"]
    for k in (
        "stage1_vram_peak_mib",
        "stage2_vram_peak_mib",
        "stage3_vram_peak_mib",
        "host_ram_peak_mib",
        "ttff_s",
        "dit_s_per_nfe",
        "e2e_latency_s",
        "throughput_mp_s_per_min",
        "pcie_offload_ms",
    ):
        assert k in eff, f"Missing system_efficiency key {k!r}"

    vis = loaded["visual_metrics"]
    for k in ("vbench16_quality", "vbench16_semantic", "vbench16_total", "pickscore", "siglip_prob", "raft_e_warp"):
        assert k in vis, f"Missing visual_metrics key {k!r}"

    aud = loaded["audio_av_metrics"]
    for k in ("audio_snr_db", "audio_clip_ratio", "audio_rms_db", "clap_score", "av_sync_offset_ms", "fad"):
        assert k in aud, f"Missing audio_av_metrics key {k!r}"

    # Verify resume skips already-completed prompts
    calls = {"n": 0}
    monkeypatch.setattr(suite, "_default_execute_sample", lambda *a, **kw: calls.__setitem__("n", calls["n"] + 1) or {})
    resumed = suite.run()
    assert calls["n"] == 0
    assert resumed["n_completed"] == 2


def test_benchmark_shard_worker_spawn_picklability(tmp_path: Path) -> None:
    import multiprocessing as mp
    import pickle

    # Verify top-level worker & task payload are cleanly picklable for mp.get_context("spawn")
    reloaded_fn = pickle.loads(pickle.dumps(_benchmark_shard_worker))
    assert reloaded_fn is _benchmark_shard_worker

    tmp_root = tmp_path / "test_bench_spawn"
    run_dir = tmp_root / "spawn_dry"
    (run_dir / "media").mkdir(parents=True, exist_ok=True)
    task = {
        "prompt_item": {"id": "spawn_01", "prompt": "a calm lake", "seed": 42, "num_frames": 22},
        "profile_path": str(PROJECT_ROOT / "configs/deploy/rtx4090_24gb_int8.yaml"),
        "run_dir": str(run_dir),
        "gpus": [0],
        "dry_run": True,
        "skip_guards": True,
        "enable_tier2": False,
        "use_heavy_visual_backbones": False,
        "teacher_video_path": None,
    }
    assert pickle.loads(pickle.dumps(task))["prompt_item"]["id"] == "spawn_01"

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=1) as pool:
        res = pool.apply(_benchmark_shard_worker, (0, [task]))
    assert len(res) == 1 and res[0]["prompt_id"] == "spawn_01" and res[0]["status"] == "dry_run"


def _make_synthetic_report(
    *,
    vram_mib: float = 21000.0,
    e2e_s: float = 60.0,
    vbench_total: float = 82.0,
    av_sync_ms: float = 15.0,
    audio_rms_db: float = -22.0,
    audio_clip_ratio: float = 0.0,
    p_wilcoxon: float | None = 0.35,
) -> dict[str, Any]:
    return {
        "system_efficiency": {
            "overall_vram_peak_mib": vram_mib,
            "e2e_latency_s": e2e_s,
        },
        "visual_metrics": {"vbench16_total": vbench_total},
        "audio_av_metrics": {
            "audio_rms_db": audio_rms_db,
            "audio_clip_ratio": audio_clip_ratio,
            "av_sync_abs_offset_ms": av_sync_ms,
        },
        "audio_collapse_failures": [] if (audio_rms_db > -45.0 and audio_clip_ratio < 0.01) else ["smoke_01"],
        "paired_stats_vs_teacher": {"vbench16_total": {"p_wilcoxon": p_wilcoxon, "mean_diff": vbench_total - 82.5}},
    }


def test_accept_gate_verdicts_and_config_patch_safety() -> None:
    frontier = _make_synthetic_report(vram_mib=21500.0, e2e_s=60.0, vbench_total=82.0, av_sync_ms=15.0)

    # 1. Valid >=5% speedup + non-inferior quality -> ACCEPT
    good = _make_synthetic_report(vram_mib=21000.0, e2e_s=50.0, vbench_total=81.7, av_sync_ms=18.0)
    assert evaluate_accept_gate(good, frontier, target_tier="24gb").accepted is True

    # 2. VRAM violation (> 23.5 GiB = 24064 MiB) -> ROLLBACK
    oom = _make_synthetic_report(vram_mib=24300.0, e2e_s=45.0, vbench_total=82.2)
    g_oom = evaluate_accept_gate(oom, frontier, target_tier="24gb")
    assert g_oom.accepted is False and g_oom.vram_passed is False

    # 3. Audio collapse (silence or clipping) -> ROLLBACK
    silent = _make_synthetic_report(vram_mib=20000.0, e2e_s=40.0, audio_rms_db=-55.0)
    g_sil = evaluate_accept_gate(silent, frontier, target_tier="24gb")
    assert g_sil.accepted is False and g_sil.audio_collapse_passed is False

    # 4. Significant quality drop (> 1.0% and p<=0.05) -> ROLLBACK
    degraded = _make_synthetic_report(vram_mib=20000.0, e2e_s=40.0, vbench_total=79.5, p_wilcoxon=0.005)
    g_deg = evaluate_accept_gate(degraded, frontier, target_tier="24gb")
    assert g_deg.accepted is False and g_deg.quality_passed is False

    # 4b. Small-sample guard (n_paired == 5, p_wilcoxon == 0.0625 > 0.05) MUST reject -20% VBench drop!
    small_n_drop = _make_synthetic_report(vram_mib=20000.0, e2e_s=40.0, vbench_total=62.0, p_wilcoxon=0.0625)
    small_n_drop["paired_stats_vs_teacher"]["vbench16_total"]["n"] = 5
    g_small = evaluate_accept_gate(small_n_drop, frontier, target_tier="24gb")
    assert g_small.accepted is False and g_small.quality_passed is False

    # 5. Insufficient gain (< 5% speedup and < 10% VRAM drop) -> ROLLBACK
    no_gain = _make_synthetic_report(vram_mib=21200.0, e2e_s=59.0, vbench_total=81.9)
    g_nog = evaluate_accept_gate(no_gain, frontier, target_tier="24gb")
    assert g_nog.accepted is False and g_nog.gain_passed is False

    # Config patch auto-enforces cache_mode="none" when steps <= 4
    patched = apply_config_patch(
        {"inference": {"num_inference_steps": 20}, "acceleration": {"cache_mode": "easycache"}},
        {"inference.num_inference_steps": 4},
    )
    assert patched["acceleration"]["cache_mode"] == "none"


def test_iterate_optimize_accept_rollback_and_convergence_on_synthetic_trajectory(tmp_path: Path) -> None:
    tmp_root = tmp_path / "test_iter_opt_proj"
    (tmp_root / "configs/deploy").mkdir(parents=True, exist_ok=True)
    (tmp_root / "configs/eval").mkdir(parents=True, exist_ok=True)

    # Copy read-only YAML/JSON inputs into scratch project root so real repo is untouched
    for fname in ("multi_5x4090_usp_bf16.yaml", "rtx4090_24gb_int8.yaml", "pc_16gb_sim_w4a8.yaml"):
        (tmp_root / "configs/deploy" / fname).write_text(
            (PROJECT_ROOT / "configs/deploy" / fname).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    for fname in ("prompts_smoke.json", "prompts_core_30.json"):
        (tmp_root / "configs/eval" / fname).write_text(
            (PROJECT_ROOT / "configs/eval" / fname).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    proposals = [
        OptimizationProposal("P1-ACCEPT", "R1", "Good speedup", "GO", "24gb", {"acceleration.attention_backend": "sageattn2"}),
        OptimizationProposal("P2-ROLLBACK", "R2", "Audio collapse", "GO", "24gb", {"acceleration.cache_mode": "dual_spectrum"}),
        OptimizationProposal("P2B-ROLLBACK-GATE", "R2", "Non-marginal rollback should not count toward convergence", "GO", "24gb", {"acceleration.video_sparsity": 0.4}),
        OptimizationProposal("P3-MARGINAL-1", "R3", "Tiny <2% marginal accepted step 1", "GO", "24gb", {"acceleration.video_sparsity": 0.5}),
        OptimizationProposal("P4-MARGINAL-2", "R4", "Tiny <2% marginal accepted step 2", "GO", "24gb", {"acceleration.video_sparsity": 0.6}),
        OptimizationProposal("P5-NOGO-IGNORED", "R5", "Should be excluded", "NO-GO", "24gb", {"model.quant_mode": "nf4"}),
        OptimizationProposal("P6-NEVER-REACHED", "R5", "After convergence", "GO", "24gb", {"model.quant_mode": "fp8_scaled"}),
    ]

    def fake_runner(bcfg: BenchmarkConfig) -> dict[str, Any]:
        rid = bcfg.run_id
        if "r0_5x4090_teacher" in rid:
            rep = _make_synthetic_report(vram_mib=18000.0, e2e_s=70.0, vbench_total=83.0)
        elif "r0_24gb_baseline" in rid:
            rep = _make_synthetic_report(vram_mib=21500.0, e2e_s=62.0, vbench_total=82.2)
        elif "r0_16gb_baseline" in rid:
            rep = _make_synthetic_report(vram_mib=15200.0, e2e_s=82.0, vbench_total=81.5)
        elif "P1-ACCEPT" in rid:
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=48.0, vbench_total=82.1)
        elif "P2-ROLLBACK" in rid:
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=35.0, vbench_total=81.9, audio_rms_db=-58.0)
        elif "P2B-ROLLBACK-GATE" in rid:
            # Rolled back at Accept Gate (no gain) — must NOT increment consecutive_marginal_rounds
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=47.9, vbench_total=82.1, p_wilcoxon=0.50)
        elif "P3-MARGINAL-1" in rid:
            # Accepted via strict_quality_gain (+0.15% VBench, p=0.01) with <2% latency/VRAM/VBench delta
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=47.8, vbench_total=82.25, p_wilcoxon=0.01)
        elif "P4-MARGINAL-2" in rid:
            # Second consecutive accepted marginal step (<2% gain) -> triggers convergence!
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=47.6, vbench_total=82.40, p_wilcoxon=0.01)
        else:
            rep = _make_synthetic_report(vram_mib=21000.0, e2e_s=47.5, vbench_total=82.40, p_wilcoxon=0.01)

        out_dir = Path(bcfg.output_root) / bcfg.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    ctrl = IterateOptimizeController(
        run_id="pytest_loop",
        project_root=tmp_root,
        gpus=[0, 1, 2, 3, 4],
        max_rounds=6,
        proposals=proposals,
        dry_run=True,
        skip_guards=True,
        benchmark_runner_fn=fake_runner,
    )
    # NO-GO proposal must be excluded from queue; PROP-04-R1 uses dual_spectrum
    assert all(p.proposal_id != "P5-NOGO-IGNORED" for p in ctrl.queue)
    default_q = {p.proposal_id: p for p in build_default_subagent_b_queue()}
    assert len(default_q) >= 6
    assert default_q["PROP-04-R1-VEDA-SAGE"].config_patch["acceleration.cache_mode"] == "dual_spectrum"

    summary = ctrl.run()
    assert summary["convergence_reason"] == "two_consecutive_marginal_rounds_under_2pct"
    assert summary["rounds_executed"] == 5  # P1, P2, P2B, P3, P4 (stopped before P6-NEVER-REACHED)
    assert summary["targets_met"]["all_targets_met"] is True
    assert summary["targets_met"]["frontier_24gb_e2e_s"] == pytest.approx(47.6)

    statuses = {h["proposal_id"]: h["status"] for h in summary["history"]}
    assert statuses["P1-ACCEPT"] == "accepted"
    assert statuses["P2-ROLLBACK"] == "failed_smoke"
    assert statuses["P2B-ROLLBACK-GATE"] == "rolled_back"
    assert statuses["P3-MARGINAL-1"] == "accepted"
    assert statuses["P4-MARGINAL-2"] == "accepted"
    assert "P6-NEVER-REACHED" not in statuses

    # Frontier config kept P1-ACCEPT's sageattn2 and never adopted P2-ROLLBACK's dual_spectrum
    assert ctrl.frontier_configs["24gb"]["acceleration"]["attention_backend"] == "sageattn2"
    assert ctrl.frontier_configs["24gb"]["acceleration"]["cache_mode"] == "none"
    assert len(summary["rollback_diagnoses"]) >= 1
    assert (tmp_root / "outputs/iterate_optimize/pytest_loop/convergence_report.json").is_file()


def test_visual_metrics_no_proxy_fallback_in_real_mode() -> None:
    import torch

    ev = VisualMetricsEvaluator(
        VisualEvalConfig(device="cpu", use_heavy_backbones=False, allow_proxy_fallback=False)
    )
    frames = np.full((6, 32, 32, 3), 128, dtype=np.uint8)
    res = ev.evaluate_sample(frames=frames, prompt="a calm lake")
    assert res["proxy_used"] is False
    assert res["raft_e_warp"] is None
    assert "temporal_flickering" in res["scored_dims"]
    assert res["vbench16_total"] is not None

    # _unwrap_feature_tensor handles transformers >= 5.x BaseModelOutputWithPooling & bare Tensor
    t_pool = torch.randn(2, 16)
    t_img = torch.randn(2, 16)
    t_txt = torch.randn(2, 16)
    t_bare = torch.randn(2, 16)
    assert torch.equal(_unwrap_feature_tensor(t_bare), t_bare)
    assert torch.equal(
        _unwrap_feature_tensor(type("BaseModelOutputWithPooling", (), {"pooler_output": t_pool})()),
        t_pool,
    )
    assert torch.equal(
        _unwrap_feature_tensor(type("ImgOut", (), {"pooler_output": None, "image_embeds": t_img})()),
        t_img,
    )
    assert torch.equal(
        _unwrap_feature_tensor(type("TxtOut", (), {"pooler_output": None, "image_embeds": None, "text_embeds": t_txt})()),
        t_txt,
    )


def test_round0_baselines_normalize_sdpa_none_cache_and_null_lora(tmp_path: Path) -> None:
    import yaml

    tmp_root = tmp_path / "r0_norm_proj"
    (tmp_root / "configs/deploy").mkdir(parents=True, exist_ok=True)
    (tmp_root / "configs/eval").mkdir(parents=True, exist_ok=True)

    for fname in ("multi_5x4090_usp_bf16.yaml", "rtx4090_24gb_int8.yaml", "pc_16gb_sim_w4a8.yaml"):
        data = yaml.safe_load((PROJECT_ROOT / "configs/deploy" / fname).read_text(encoding="utf-8"))
        if fname in ("rtx4090_24gb_int8.yaml", "pc_16gb_sim_w4a8.yaml"):
            data.setdefault("acceleration", {})
            data["acceleration"]["attention_backend"] = "sageattn2"
            data["acceleration"]["cache_mode"] = "dual_spectrum"
            data["acceleration"]["lora_checkpoint"] = "models/turbo_lora.safetensors"
        (tmp_root / "configs/deploy" / fname).write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

    for fname in ("prompts_smoke.json", "prompts_core_30.json"):
        (tmp_root / "configs/eval" / fname).write_text(
            (PROJECT_ROOT / "configs/eval" / fname).read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    def fake_runner(bcfg: BenchmarkConfig) -> dict[str, Any]:
        rep = _make_synthetic_report()
        out_dir = Path(bcfg.output_root) / bcfg.run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(rep), encoding="utf-8")
        return rep

    ctrl = IterateOptimizeController(
        run_id="r0_norm_check",
        project_root=tmp_root,
        gpus=[0, 1, 2, 3, 4],
        dry_run=True,
        skip_guards=True,
        benchmark_runner_fn=fake_runner,
    )
    ctrl.run_round0_baselines()

    for tier in ("24gb", "16gb"):
        cfg_yaml = yaml.safe_load((ctrl.dynamic_cfg_dir / f"round0_{tier}_baseline.yaml").read_text(encoding="utf-8"))
        assert cfg_yaml["acceleration"]["attention_backend"] == "sdpa"
        assert cfg_yaml["acceleration"]["cache_mode"] == "none"
        assert cfg_yaml["acceleration"]["lora_checkpoint"] is None


def test_apply_config_patch_trap1_guard_and_r1a_queue_contracts() -> None:
    import yaml

    base_16gb = yaml.safe_load((PROJECT_ROOT / "configs/deploy/pc_16gb_sim_w4a8.yaml").read_text(encoding="utf-8"))
    base_16gb.setdefault("model", {})["dit_checkpoint"] = (
        "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors"
    )
    base_16gb["model"]["quant_mode"] = "w6a8"

    # Trap 1: patching quant_mode=w4a8* without updating incompatible w6a8 dit_checkpoint must fail
    with pytest.raises(ValueError, match="Trap 1 guard"):
        apply_config_patch(base_16gb, {"model.quant_mode": "w4a8_fwht32_svd"})

    # Updating both dit_checkpoint and quant_mode succeeds
    patched_ok = apply_config_patch(
        base_16gb,
        {
            "model.dit_checkpoint": "outputs/quantized/minimax_h3_fl2va_ma_w4a8_assvd.pt",
            "model.quant_mode": "w4a8_fwht32_svd",
        },
    )
    assert patched_ok["model"]["quant_mode"] == "w4a8_fwht32_svd"

    q = {p.proposal_id: p for p in build_default_subagent_b_queue()}
    assert "PROP-08A-R1A-W6A8-ASSVD" in q
    p8a = q["PROP-08A-R1A-W6A8-ASSVD"]
    assert p8a.verdict == "GO" and p8a.target_tier == "16gb"
    assert p8a.config_patch["model.quant_mode"] == "w6a8"
    assert "as_svd" in p8a.config_patch["model.as_svd_checkpoint"]
    assert "pruned_bf16" in p8a.config_patch["model.restore_protected_from_bf16"]

    assert "PROP-01-R1-W4A8-G128" in q
    p01 = q["PROP-01-R1-W4A8-G128"]
    assert p01.config_patch["model.quant_mode"] == "w4a8_fwht32_svd"
    assert "model.dit_checkpoint" in p01.config_patch
    # Applying PROP-01-R1-W4A8-G128 over w6a8 base must succeed because dit_checkpoint is updated
    applied_p01 = apply_config_patch(base_16gb, p01.config_patch)
    assert applied_p01["model"]["dit_checkpoint"] == p01.config_patch["model.dit_checkpoint"]


def test_owlv2_long_prompt_passes_truncation_max_length_16() -> None:
    """OWLv2 text encoder enforces max_position_embeddings=16; verify evaluator passes truncation=True, max_length=16."""
    import numpy as np
    from minimax_h3_foundry.eval.visual_metrics import VisualEvalConfig, VisualMetricsEvaluator

    seen_kwargs: list[dict[str, object]] = []

    class _DummyBatch(dict):
        def to(self, _dev: object) -> "_DummyBatch":
            return self

    class _SpyOwlProc:
        def __call__(self, **kwargs: object) -> _DummyBatch:
            seen_kwargs.append(dict(kwargs))
            return _DummyBatch({"input_ids": None})

        def post_process_grounded_object_detection(self, **kwargs: object) -> list[dict[str, list[float]]]:
            n = len(kwargs["text_labels"])  # type: ignore[arg-type]
            return [{"scores": [0.42]} for _ in range(n)]

    class _SpyOwlMod:
        def __call__(self, **_kwargs: object) -> dict[str, object]:
            return {}

    ev = VisualMetricsEvaluator(VisualEvalConfig(use_heavy_backbones=False))
    ev._initialized = True
    ev._owl_proc = _SpyOwlProc()
    ev._owl_mod = _SpyOwlMod()

    frames = np.zeros((8, 32, 32, 3), dtype=np.uint8)
    long_prompt = "Sunlight filtering through a glass pitcher as golden iced tea is poured over clinking ice cubes on a rustic wooden table in warm afternoon light"
    dims = ev._compute_real_vbench_dims(
        frames,
        long_prompt,
        raft_res={"motion_smoothness": 0.95, "dynamic_degree": 1.0},
        pref_res={},
    )
    assert len(seen_kwargs) == 1
    assert seen_kwargs[0].get("truncation") is True
    assert seen_kwargs[0].get("max_length") == 16
    assert dims.get("object_class") == pytest.approx(1.0)
    assert not ev._missing_backbones


def test_psnr_ssim_handles_cross_resolution_teacher_comparison() -> None:
    """Comparing 512p 16GB student against 768p BF16 Teacher must resize reference cleanly."""
    import numpy as np
    from minimax_h3_foundry.eval.visual_metrics import compute_psnr_ssim_numpy

    cand = np.full((6, 64, 96, 3), 128, dtype=np.uint8)
    ref = np.full((6, 96, 144, 3), 128, dtype=np.uint8)
    psnr, ssim = compute_psnr_ssim_numpy(cand, ref)
    assert psnr >= 99.0
    assert ssim >= 0.999


