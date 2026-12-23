"""Autonomous recursive `iterate optimize` controller for MiniMax-H3 Foundry (SPEC §6.2).

Orchestrates:
  - Round 0 mandatory baselines (5x4090 BF16 Teacher + 24GB INT8-ConvRot + 16GB-Sim)
  - Ranked subagent B GO/CONDITIONAL queue (R1..R5, excluding NO-GO / Design-Only)
  - Smoke pre-gate (prompts_smoke.json) + 5-GPU core benchmark (prompts_core_30.json)
  - Accept / Rollback Gate (VRAM tier, audio collapse guard, quality non-inferiority, >=5% speed or >=10% VRAM win)
  - Dynamic config emission strictly under outputs/ (never mutating configs/)
  - Convergence tracking & subagent A failure diagnosis logging
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig
from minimax_h3_foundry.eval.audio_av_metrics import CLIP_COLLAPSE_RATIO_MAX, SILENCE_COLLAPSE_RMS_DB_MIN
from minimax_h3_foundry.eval.benchmark_suite import BenchmarkConfig, BenchmarkSuite
from minimax_h3_foundry.utils.env_guard import DEFAULT_PROJECT_ROOT, enforce_home_env, validate_path_under_home
from minimax_h3_foundry.utils.gpu_pool import GPUPool

VRAM_LIMIT_MIB_BY_TIER: dict[str, float] = {
    "24gb": 23.5 * 1024.0,   # 24,064 MiB
    "16gb": 15.6 * 1024.0,   # 15,974.4 MiB
    "5x4090": 21.0 * 1024.0, # 21,504 MiB
}


@dataclass
class OptimizationProposal:
    """Queued innovation from subagent A vetted by subagent B."""

    proposal_id: str
    round_priority: str  # R1..R5
    title: str
    verdict: str  # GO | CONDITIONAL (NO-GO excluded)
    target_tier: str  # "24gb" | "16gb" | "5x4090"
    config_patch: dict[str, Any]
    conditional_trigger: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_default_subagent_b_queue() -> list[OptimizationProposal]:
    """Canonical ranked GO/CONDITIONAL queue from subagent_b_v031_update.md (Pre-R0 -> R6)."""
    return [
        OptimizationProposal(
            proposal_id="PROP-08A-R1A-W6A8-ASSVD",
            round_priority="R1",
            title="AS-SVD (r=16 Audio-Only) + BF16 Donor Restore on w6a8 (16GB)",
            verdict="GO",
            target_tier="16gb",
            config_patch={
                "model.dit_checkpoint": "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_w6a8.safetensors",
                "model.quant_mode": "w6a8",
                "model.as_svd_checkpoint": "outputs/quantized/w6a8_as_svd_r16.safetensors",
                "model.restore_protected_from_bf16": "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
            },
            notes="Zero-training audio subspace rescue (153.4 MB) + BF16 token_refiner/video_out donor restore.",
        ),
        OptimizationProposal(
            proposal_id="PROP-01-R1-W4A8-G128",
            round_priority="R1",
            title="Pre-Exported MA-W4A8 g128 + AS-SVD + Donor Restore (16GB Zero-Swap)",
            verdict="CONDITIONAL",
            target_tier="16gb",
            config_patch={
                "model.dit_checkpoint": "outputs/quantized/minimax_h3_fl2va_ma_w4a8_assvd.pt",
                "model.quant_mode": "w4a8_fwht32_svd",
                "model.as_svd_checkpoint": "outputs/quantized/ma_w4a8_as_svd_r16.safetensors",
                "model.restore_protected_from_bf16": "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                "lifecycle.stage2_block_swap_blocks": 0,
                "acceleration.attention_backend": "veda_modality_aware",
                "acceleration.cache_mode": "dual_spectrum",
            },
            notes="Explicitly updates dit_checkpoint to exported MA-W4A8-g128+AS-SVD (no silent w6a8 PTQ skip).",
        ),
        OptimizationProposal(
            proposal_id="PROP-04-R1-VEDA-SAGE",
            round_priority="R1",
            title="AP-VEDA-Sage (flex_attention/hybrid) + Wired Dual-Spectrum (24GB 20-NFE)",
            verdict="GO",
            target_tier="24gb",
            config_patch={
                "acceleration.attention_backend": "veda_modality_aware",
                "acceleration.cache_mode": "dual_spectrum",
                "model.quant_mode": "int8_convrot",
            },
            notes="Training-free AP-VEDA-Sage + wired Dual-Spectrum layer-wise K/V recompute on 20-NFE.",
        ),
        OptimizationProposal(
            proposal_id="PROP-08C-R1B-TRITON-GEMM",
            round_priority="R1",
            title="Triton Fused W4/W6 Dequant-in-SRAM GEMM (16GB R1b Speedup)",
            verdict="CONDITIONAL",
            target_tier="16gb",
            config_patch={
                "acceleration.use_triton_w4w6_gemm": True,
            },
            notes="R1b kernel speedup after R0/R1a AS-SVD quality gate; fp8_scaled demoted out of main R1 path.",
        ),
        OptimizationProposal(
            proposal_id="PROP-06-R1-FP8-USP",
            round_priority="R1",
            title="1+4 Ulysses CP with FP8 All-to-All (5x4090 Zero-Swap Quantized Demo)",
            verdict="CONDITIONAL",
            target_tier="5x4090",
            config_patch={
                "topology.parallel_mode": "ulysses_sequence_parallel",
                "topology.use_fp8_all_to_all": True,
                "model.dit_checkpoint": "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "model.quant_mode": "int8_convrot",
                "acceleration.attention_backend": "veda_modality_aware",
            },
            notes="Zero-swap Ulysses SP on quantized model; BF16 Teacher uses 1+4 PP4.",
        ),
        OptimizationProposal(
            proposal_id="PROP-03-R2-TURBO-8STEP",
            round_priority="R2",
            title="Official Comfy-Org 8-Step Turbo LoRA + AP-VEDA-Sage (Cache OFF)",
            verdict="CONDITIONAL",
            target_tier="24gb",
            config_patch={
                "inference.num_inference_steps": 8,
                "acceleration.attention_backend": "veda_modality_aware",
                "acceleration.cache_mode": "none",
                "acceleration.lora_checkpoint": "models/Comfy-Org-MiniMax-H3/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
            },
            notes="Zero-cost eval of official 8-step Turbo LoRA; Dual-Spectrum hard-disabled.",
        ),
        OptimizationProposal(
            proposal_id="PROP-03-R2-TURBO-4STEP",
            round_priority="R2",
            title="Official Comfy-Org 4-Step Turbo LoRA + AP-VEDA-Sage (16GB, Cache HARD OFF)",
            verdict="CONDITIONAL",
            target_tier="16gb",
            config_patch={
                "inference.num_inference_steps": 4,
                "acceleration.attention_backend": "veda_modality_aware",
                "acceleration.cache_mode": "none",
                "acceleration.lora_checkpoint": "models/Comfy-Org-MiniMax-H3/loras/minimax_h3_fl2v_turbo_4step_v1.0_comfyui_bf16.safetensors",
            },
            notes="4-NFE Turbo eval with cache_mode=none invariant enforced.",
        ),
        OptimizationProposal(
            proposal_id="PROP-05-R3-MC-ARA-8B",
            round_priority="R3",
            title="MC-ARA 8B Conditioner (16GB True Zero-Swap Stage 1)",
            verdict="CONDITIONAL",
            target_tier="16gb",
            config_patch={
                "model.text_encoder_checkpoint": "models/Qwen3-VL-8B-Instruct",
                "lifecycle.stage1_offload_text_encoder": False,
            },
            notes="Cuts Stage-1 latency ~12-18s -> ~1.5-2.5s; gated on cos>=0.990 and |dADR|<=1.2pp.",
        ),
        OptimizationProposal(
            proposal_id="PROP-02-R4-DF-QALORA",
            round_priority="R4",
            title="DF-QALoRA Block-AP + E2E-QP Recovery (16GB Conditional)",
            verdict="CONDITIONAL",
            target_tier="16gb",
            config_patch={
                "model.dit_checkpoint": "outputs/quantized/minimax_h3_fl2va_ma_w4a8_qat.pt",
                "model.quant_mode": "w4a8_fwht32_svd",
                "model.restore_protected_from_bf16": "models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors",
                "acceleration.qat_lora_merged": True,
            },
            conditional_trigger="prior_16gb_quality_gap",
            notes="Triggered only if R1 MA-W4A8+AS-SVD misses 16GB quality non-inferiority gate.",
        ),
        OptimizationProposal(
            proposal_id="PROP-03-R5-DDMD-TURBO",
            round_priority="R5",
            title="Tri-Role Nested D-DMD + Finite-Diff rCM (480p 39f Conditional)",
            verdict="CONDITIONAL",
            target_tier="24gb",
            config_patch={
                "inference.num_inference_steps": 8,
                "acceleration.cache_mode": "none",
                "acceleration.custom_ddmd_lora": True,
            },
            conditional_trigger="prior_turbo_quality_gap",
            notes="Triggered only if official R2 Turbo LoRA fails Flow5/AV-sync gate.",
        ),
    ]


@dataclass
class AcceptGateResult:
    """Structured Accept/Rollback verdict matching SPEC §6.2."""

    accepted: bool
    vram_passed: bool
    audio_collapse_passed: bool
    quality_passed: bool
    gain_passed: bool
    vram_peak_mib: float
    vram_limit_mib: float
    delta_vbench_total_pct: float
    delta_av_sync_ms: float
    speedup_pct: float
    vram_drop_pct: float
    p_wilcoxon_vbench: float | None = None
    failure_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_vram_peak_mib(report: dict[str, Any]) -> float:
    eff = report.get("system_efficiency", {})
    if eff.get("overall_vram_peak_mib") is not None:
        return float(eff["overall_vram_peak_mib"])
    peaks = [
        float(eff.get(k, 0.0) or 0.0)
        for k in ("stage1_vram_peak_mib", "stage2_vram_peak_mib", "stage3_vram_peak_mib")
    ]
    return max(peaks) if peaks else 0.0


def evaluate_accept_gate(
    candidate_report: dict[str, Any],
    frontier_report: dict[str, Any],
    *,
    target_tier: str = "24gb",
    vram_limit_mib: float | None = None,
    max_vbench_drop_pct: float = 1.0,
    max_av_sync_drift_ms: float = 20.0,
    min_speedup_pct: float = 5.0,
    min_vram_drop_pct: float = 10.0,
) -> AcceptGateResult:
    """Evaluate SPEC §6.2 Accept/Rollback Gate comparing candidate vs current Pareto frontier."""
    limit_mib = float(vram_limit_mib if vram_limit_mib is not None else VRAM_LIMIT_MIB_BY_TIER.get(target_tier, 24064.0))
    cand_vram = _extract_vram_peak_mib(candidate_report)
    prev_vram = _extract_vram_peak_mib(frontier_report)
    vram_passed = cand_vram <= limit_mib

    aud = candidate_report.get("audio_av_metrics", {})
    clip_ratio = float(aud.get("audio_clip_ratio") or 0.0)
    rms_db = float(aud.get("audio_rms_db") if aud.get("audio_rms_db") is not None else -20.0)
    collapse_list = candidate_report.get("audio_collapse_failures", [])
    audio_passed = (
        clip_ratio < CLIP_COLLAPSE_RATIO_MAX
        and rms_db > SILENCE_COLLAPSE_RMS_DB_MIN
        and len(collapse_list) == 0
    )

    c_vis = candidate_report.get("visual_metrics", {})
    f_vis = frontier_report.get("visual_metrics", {})
    c_vb = float(c_vis.get("vbench16_total") or 0.0)
    f_vb = float(f_vis.get("vbench16_total") or 0.0)
    delta_vb = round(c_vb - f_vb, 4)

    c_sync = float(aud.get("av_sync_abs_offset_ms") or 0.0)
    f_sync = float(frontier_report.get("audio_av_metrics", {}).get("av_sync_abs_offset_ms") or 0.0)
    delta_sync = round(abs(c_sync - f_sync), 3)

    paired = candidate_report.get("paired_stats_vs_teacher", {})
    vb_stat = paired.get("vbench16_total", {})
    p_wilcoxon = vb_stat.get("p_wilcoxon")
    n_paired = int(vb_stat.get("n") or 0)

    # Non-inferiority: delta_vb >= -1.0% OR statistically indistinguishable (p > 0.05 with n >= 8;
    # for N <= 5, 2-sided Wilcoxon minimum p >= 0.0625 > 0.05 and must NEVER override hard quality drops!),
    # AND |dAV-Sync| <= 20ms
    statistically_indistinguishable = (
        (n_paired >= 8) and (p_wilcoxon is not None) and (float(p_wilcoxon) > 0.05)
    )
    vb_non_inferior = (delta_vb >= -max_vbench_drop_pct) or statistically_indistinguishable
    sync_non_inferior = delta_sync <= max_av_sync_drift_ms
    quality_passed = vb_non_inferior and sync_non_inferior

    c_lat = float(candidate_report.get("system_efficiency", {}).get("e2e_latency_s") or 0.0)
    f_lat = float(frontier_report.get("system_efficiency", {}).get("e2e_latency_s") or 0.0)
    speedup_pct = ((f_lat - c_lat) / f_lat * 100.0) if f_lat > 0 else 0.0
    vram_drop_pct = ((prev_vram - cand_vram) / prev_vram * 100.0) if prev_vram > 0 else 0.0

    strict_quality_gain = (delta_vb > 0.0) and (c_lat <= f_lat or f_lat == 0.0) and (
        p_wilcoxon is None or float(p_wilcoxon) <= 0.05
    )
    measurable_efficiency_gain = (speedup_pct >= min_speedup_pct) or (vram_drop_pct >= min_vram_drop_pct)
    gain_passed = measurable_efficiency_gain or strict_quality_gain

    reasons: list[str] = []
    if not vram_passed:
        reasons.append(f"VRAM peak {cand_vram:.1f} MiB exceeds {target_tier} cap {limit_mib:.1f} MiB")
    if not audio_passed:
        reasons.append(
            f"Audio collapse guard failed (rms={rms_db:.2f} dBFS, clip={clip_ratio:.5f}, failures={collapse_list})"
        )
    if not quality_passed:
        reasons.append(
            f"Quality/AV-sync non-inferiority failed (dVBench={delta_vb:+.3f}%, dSync={delta_sync:.2f}ms, p={p_wilcoxon})"
        )
    if not gain_passed:
        reasons.append(
            f"Insufficient efficiency/quality gain (speedup={speedup_pct:.2f}%, vram_drop={vram_drop_pct:.2f}%, dVBench={delta_vb:+.3f}%)"
        )

    accepted = vram_passed and audio_passed and quality_passed and gain_passed
    return AcceptGateResult(
        accepted=accepted,
        vram_passed=vram_passed,
        audio_collapse_passed=audio_passed,
        quality_passed=quality_passed,
        gain_passed=gain_passed,
        vram_peak_mib=round(cand_vram, 2),
        vram_limit_mib=round(limit_mib, 2),
        delta_vbench_total_pct=delta_vb,
        delta_av_sync_ms=delta_sync,
        speedup_pct=round(speedup_pct, 3),
        vram_drop_pct=round(vram_drop_pct, 3),
        p_wilcoxon_vbench=float(p_wilcoxon) if p_wilcoxon is not None else None,
        failure_reasons=reasons,
    )


def apply_config_patch(base_cfg_dict: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied config dict with dotted-key overrides applied safely."""
    out = copy.deepcopy(base_cfg_dict)
    for dotted_key, val in patch.items():
        parts = dotted_key.split(".")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = val
    # Enforce SPEC §5.1 cache-vs-4step conflict invariant automatically
    steps = int(out.get("inference", {}).get("num_inference_steps", 20))
    if steps <= 4 and out.get("acceleration", {}).get("cache_mode", "none") != "none":
        out.setdefault("acceleration", {})["cache_mode"] = "none"
    # Guard Trap 1: changing quant_mode to w4a8_* must never silently reuse an incompatible w6a8/int8 checkpoint
    mod = out.get("model", {})
    q_mode = str(mod.get("quant_mode", ""))
    ckpt = str(mod.get("dit_checkpoint", "")).lower()
    if q_mode.startswith("w4a8") and any(bad in ckpt for bad in ("_w6a8", "_int8_convrot", "_fp8_scaled")):
        if not mod.get("force_requantize_from_bf16", False):
            raise ValueError(
                f"Trap 1 guard: quant_mode={q_mode!r} cannot be paired with incompatible Comfy checkpoint "
                f"{mod.get('dit_checkpoint')!r}; patch `model.dit_checkpoint` to exported W4A8 artifact."
            )
    return out


@dataclass
class RoundRecord:
    round_index: int
    proposal_id: str
    target_tier: str
    status: str  # "baseline" | "accepted" | "rolled_back" | "skipped_conditional" | "failed_smoke"
    dynamic_config_path: str
    report_path: str
    gate_result: dict[str, Any] | None = None
    failure_diagnosis: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IterateOptimizeController:
    """Autonomous Baseline -> Hypothesize -> Smoke Gate -> 5-GPU Eval -> Accept/Rollback -> Converge loop."""

    def __init__(
        self,
        *,
        run_id: str = "iter_opt_default",
        project_root: Path | str = DEFAULT_PROJECT_ROOT,
        gpus: Sequence[int] = (0, 1, 2, 3, 4),
        max_rounds: int = 6,
        smoke_manifest: Path | str | None = None,
        core_manifest: Path | str | None = None,
        proposals: Sequence[OptimizationProposal] | None = None,
        dry_run: bool = False,
        skip_guards: bool = False,
        gpu_pool: GPUPool | None = None,
        benchmark_runner_fn: Callable[[BenchmarkConfig], dict[str, Any]] | None = None,
    ) -> None:
        enforce_home_env(project_root=project_root)
        self.project_root = validate_path_under_home(project_root)
        self.run_id = run_id
        self.gpus = list(gpus)
        self.max_rounds = int(max_rounds)
        self.dry_run = bool(dry_run)
        self.skip_guards = bool(skip_guards)
        self.gpu_pool = gpu_pool or GPUPool()
        self._benchmark_runner_fn = benchmark_runner_fn

        self.smoke_manifest = Path(smoke_manifest or (self.project_root / "configs/eval/prompts_smoke.json"))
        self.core_manifest = Path(core_manifest or (self.project_root / "configs/eval/prompts_core_30.json"))

        self.run_dir = validate_path_under_home(self.project_root / "outputs/iterate_optimize" / run_id)
        self.dynamic_cfg_dir = self.run_dir / "configs"
        self.bench_out_dir = self.run_dir / "benchmarks"
        self.dynamic_cfg_dir.mkdir(parents=True, exist_ok=True)
        self.bench_out_dir.mkdir(parents=True, exist_ok=True)

        raw_queue = list(proposals) if proposals is not None else build_default_subagent_b_queue()
        # Hard-exclude any NO-GO or Design-Only proposals
        self.queue = [
            p
            for p in raw_queue
            if p.verdict.upper() in {"GO", "CONDITIONAL"} and "NO-GO" not in p.verdict.upper()
        ]

        self.base_profiles: dict[str, Path] = {
            "5x4090": self.project_root / "configs/deploy/multi_5x4090_usp_bf16.yaml",
            "24gb": self.project_root / "configs/deploy/rtx4090_24gb_int8.yaml",
            "16gb": self.project_root / "configs/deploy/pc_16gb_sim_w4a8.yaml",
        }
        self.history: list[RoundRecord] = []
        self.frontier_configs: dict[str, dict[str, Any]] = {}
        self.frontier_reports: dict[str, dict[str, Any]] = {}
        self.teacher_report_path: Path | None = None
        self.rollback_diagnoses: list[dict[str, Any]] = []

    def _run_benchmark(self, bcfg: BenchmarkConfig) -> dict[str, Any]:
        if self._benchmark_runner_fn is not None:
            return self._benchmark_runner_fn(bcfg)
        suite = BenchmarkSuite(bcfg, gpu_pool=self.gpu_pool)
        return suite.run()

    def _write_dynamic_config(self, name: str, cfg_dict: dict[str, Any]) -> Path:
        out_path = validate_path_under_home(self.dynamic_cfg_dir / f"{name}.yaml")
        out_path.write_text(yaml.safe_dump(cfg_dict, sort_keys=False), encoding="utf-8")
        return out_path

    def run_round0_baselines(self) -> None:
        """Execute Round 0 mandatory baselines: 1+4 PP4 BF16 Teacher, 24GB INT8-ConvRot, 16GB-Sim."""
        # 1. Multi-GPU 1+4 Zero-Swap Pipelined PP4 Pruned BF16 Teacher (PROP-09)
        pp4_profile = self.project_root / "configs/deploy/multi_5x4090_pp4_bf16.yaml"
        teacher_src = pp4_profile if pp4_profile.exists() else self.base_profiles["5x4090"]
        teacher_dict = DeployProfileConfig.from_yaml(teacher_src).to_dict()
        topo = teacher_dict.setdefault("topology", {})
        topo["parallel_mode"] = "pipeline_4gpu"
        topo["dit_pp_gpus"] = topo.get("dit_pp_gpus") or topo.get("dit_usp_gpus") or [1, 2, 3, 4]
        topo["pipeline_microbatch_size"] = int(topo.get("pipeline_microbatch_size", 4))
        teacher_cfg_path = self._write_dynamic_config("round0_5x4090_teacher", teacher_dict)
        teacher_report = self._run_benchmark(
            BenchmarkConfig(
                run_id=f"{self.run_id}_r0_5x4090_teacher",
                profile_path=teacher_cfg_path,
                manifest_path=self.core_manifest,
                output_root=self.bench_out_dir,
                gpus=self.gpus,
                dry_run=self.dry_run,
                skip_guards=self.skip_guards,
                use_heavy_visual_backbones=not self.dry_run,
            )
        )
        self.teacher_report_path = self.bench_out_dir / f"{self.run_id}_r0_5x4090_teacher" / "report.json"
        self.frontier_configs["5x4090"] = teacher_dict
        self.frontier_reports["5x4090"] = teacher_report
        self.history.append(
            RoundRecord(
                round_index=0,
                proposal_id="R0-TEACHER-5X4090-BF16",
                target_tier="5x4090",
                status="baseline",
                dynamic_config_path=str(teacher_cfg_path),
                report_path=str(self.teacher_report_path),
            )
        )

        # 2. 24GB INT8-ConvRot & 16GB-Sim unoptimized Round 0 baselines (sdpa + cache=none)
        # so Round 1+ gains (+sageattn2/+veda/+dual_spectrum) are measured fairly vs true R0 baseline.
        for tier, label in [("24gb", "R0-24GB-INT8-CONVROT"), ("16gb", "R0-16GB-SIM-W4A8")]:
            cfg_dict = DeployProfileConfig.from_yaml(self.base_profiles[tier]).to_dict()
            acc = cfg_dict.setdefault("acceleration", {})
            acc["attention_backend"] = "sdpa"
            acc["cache_mode"] = "none"
            acc["lora_checkpoint"] = None
            cfg_path = self._write_dynamic_config(f"round0_{tier}_baseline", cfg_dict)
            rep = self._run_benchmark(
                BenchmarkConfig(
                    run_id=f"{self.run_id}_r0_{tier}_baseline",
                    profile_path=cfg_path,
                    manifest_path=self.core_manifest,
                    output_root=self.bench_out_dir,
                    gpus=self.gpus,
                    teacher_report_path=self.teacher_report_path if self.teacher_report_path.exists() else None,
                    dry_run=self.dry_run,
                    skip_guards=self.skip_guards,
                    use_heavy_visual_backbones=not self.dry_run,
                )
            )
            self.frontier_configs[tier] = cfg_dict
            self.frontier_reports[tier] = rep
            self.history.append(
                RoundRecord(
                    round_index=0,
                    proposal_id=label,
                    target_tier=tier,
                    status="baseline",
                    dynamic_config_path=str(cfg_path),
                    report_path=str(self.bench_out_dir / f"{self.run_id}_r0_{tier}_baseline" / "report.json"),
                )
            )

    def _should_trigger_conditional(self, prop: OptimizationProposal) -> tuple[bool, str]:
        if not prop.conditional_trigger:
            return True, "unconditional_or_primary"
        if prop.conditional_trigger == "prior_16gb_quality_gap":
            rep_16 = self.frontier_reports.get("16gb", {})
            paired = rep_16.get("paired_stats_vs_teacher", {}).get("vbench16_total", {})
            mean_diff = paired.get("mean_diff")
            if mean_diff is not None and float(mean_diff) < -1.0:
                return True, f"Triggered: 16GB VBench gap {mean_diff:.2f}% < -1.0%"
            return False, "Skipped: 16GB quality already within 1.0% non-inferiority gate"
        if prop.conditional_trigger == "prior_turbo_quality_gap":
            for rec in self.history:
                if "TURBO" in rec.proposal_id and rec.status in {"rolled_back", "failed_smoke"}:
                    return True, f"Triggered: prior Turbo proposal {rec.proposal_id} failed gate"
            return False, "Skipped: official Turbo LoRAs did not trigger rollback fallback"
        return True, "triggered"

    def run(self) -> dict[str, Any]:
        """Run Round 0 baselines + up to max_rounds optimization proposals until convergence."""
        self.run_round0_baselines()

        consecutive_marginal_rounds = 0
        convergence_reason = "queue_exhausted"
        round_idx = 0

        for prop in self.queue:
            if round_idx >= self.max_rounds:
                convergence_reason = f"max_rounds_reached ({self.max_rounds})"
                break

            trigger_ok, trigger_msg = self._should_trigger_conditional(prop)
            if not trigger_ok:
                self.history.append(
                    RoundRecord(
                        round_index=round_idx + 1,
                        proposal_id=prop.proposal_id,
                        target_tier=prop.target_tier,
                        status="skipped_conditional",
                        dynamic_config_path="",
                        report_path="",
                        failure_diagnosis=trigger_msg,
                    )
                )
                continue

            round_idx += 1
            tier = prop.target_tier
            base_dict = self.frontier_configs[tier]
            cand_dict = apply_config_patch(base_dict, prop.config_patch)
            cand_dict["profile_name"] = f"{tier}_r{round_idx}_{prop.proposal_id.lower()}"
            cand_cfg_path = self._write_dynamic_config(f"round{round_idx}_{prop.proposal_id}", cand_dict)

            # 1. Smoke pre-gate (prompts_smoke.json)
            smoke_run_id = f"{self.run_id}_r{round_idx}_{prop.proposal_id}_smoke"
            smoke_rep = self._run_benchmark(
                BenchmarkConfig(
                    run_id=smoke_run_id,
                    profile_path=cand_cfg_path,
                    manifest_path=self.smoke_manifest,
                    output_root=self.bench_out_dir,
                    gpus=self.gpus,
                    dry_run=self.dry_run,
                    skip_guards=self.skip_guards,
                    use_heavy_visual_backbones=not self.dry_run,
                )
            )
            smoke_vram = _extract_vram_peak_mib(smoke_rep)
            smoke_limit = VRAM_LIMIT_MIB_BY_TIER.get(tier, 24064.0)
            smoke_collapse = smoke_rep.get("audio_collapse_failures", [])
            if smoke_vram > smoke_limit or smoke_collapse:
                diag = (
                    f"Smoke pre-gate failed for {prop.proposal_id}: "
                    f"vram={smoke_vram:.1f}/{smoke_limit:.1f} MiB, audio_collapse={smoke_collapse}"
                )
                self.rollback_diagnoses.append({"round": round_idx, "proposal_id": prop.proposal_id, "diagnosis": diag})
                self.history.append(
                    RoundRecord(
                        round_index=round_idx,
                        proposal_id=prop.proposal_id,
                        target_tier=tier,
                        status="failed_smoke",
                        dynamic_config_path=str(cand_cfg_path),
                        report_path=str(self.bench_out_dir / smoke_run_id / "report.json"),
                        failure_diagnosis=diag,
                    )
                )
                continue

            # 2. Full 5-GPU core evaluation (prompts_core_30.json)
            core_run_id = f"{self.run_id}_r{round_idx}_{prop.proposal_id}"
            core_rep = self._run_benchmark(
                BenchmarkConfig(
                    run_id=core_run_id,
                    profile_path=cand_cfg_path,
                    manifest_path=self.core_manifest,
                    output_root=self.bench_out_dir,
                    gpus=self.gpus,
                    teacher_report_path=self.teacher_report_path if (self.teacher_report_path and self.teacher_report_path.exists()) else None,
                    dry_run=self.dry_run,
                    skip_guards=self.skip_guards,
                    use_heavy_visual_backbones=not self.dry_run,
                )
            )
            core_rep_path = self.bench_out_dir / core_run_id / "report.json"

            # 3. Accept / Rollback Gate against current tier frontier
            gate = evaluate_accept_gate(core_rep, self.frontier_reports[tier], target_tier=tier)
            if gate.accepted:
                self.frontier_configs[tier] = cand_dict
                self.frontier_reports[tier] = core_rep
                status = "accepted"
                diag = None
                if gate.speedup_pct < 2.0 and gate.vram_drop_pct < 2.0 and abs(gate.delta_vbench_total_pct) < 0.5:
                    consecutive_marginal_rounds += 1
                else:
                    consecutive_marginal_rounds = 0
            else:
                status = "rolled_back"
                diag = "; ".join(gate.failure_reasons)
                self.rollback_diagnoses.append(
                    {"round": round_idx, "proposal_id": prop.proposal_id, "diagnosis": diag}
                )
                # Do NOT increment consecutive_marginal_rounds on rolled-back candidates;
                # convergence measures two consecutive accepted Pareto steps with <2% gain.

            self.history.append(
                RoundRecord(
                    round_index=round_idx,
                    proposal_id=prop.proposal_id,
                    target_tier=tier,
                    status=status,
                    dynamic_config_path=str(cand_cfg_path),
                    report_path=str(core_rep_path),
                    gate_result=gate.to_dict(),
                    failure_diagnosis=diag,
                )
            )

            # 4. Convergence criterion (2 consecutive <2% marginal rounds)
            if consecutive_marginal_rounds >= 2:
                convergence_reason = "two_consecutive_marginal_rounds_under_2pct"
                break

        # Check latency targets on 24GB (<60s) and 16GB (<90s)
        lat_24 = float(self.frontier_reports.get("24gb", {}).get("system_efficiency", {}).get("e2e_latency_s") or 0.0)
        lat_16 = float(self.frontier_reports.get("16gb", {}).get("system_efficiency", {}).get("e2e_latency_s") or 0.0)
        targets_met = (lat_24 > 0 and lat_24 < 60.0) and (lat_16 > 0 and lat_16 < 90.0)

        summary = {
            "run_id": self.run_id,
            "max_rounds": self.max_rounds,
            "rounds_executed": round_idx,
            "converged": True,
            "convergence_reason": convergence_reason,
            "targets_met": {
                "24gb_under_60s": lat_24 > 0 and lat_24 < 60.0,
                "16gb_under_90s": lat_16 > 0 and lat_16 < 90.0,
                "all_targets_met": targets_met,
                "frontier_24gb_e2e_s": lat_24,
                "frontier_16gb_e2e_s": lat_16,
            },
            "frontier_summary": {
                tier: {
                    "profile_name": cfg.get("profile_name"),
                    "system_efficiency": rep.get("system_efficiency", {}),
                    "visual_metrics": rep.get("visual_metrics", {}),
                    "audio_av_metrics": rep.get("audio_av_metrics", {}),
                }
                for tier, (cfg, rep) in zip(
                    self.frontier_configs.keys(),
                    zip(self.frontier_configs.values(), self.frontier_reports.values()),
                )
            },
            "rollback_diagnoses": self.rollback_diagnoses,
            "history": [r.to_dict() for r in self.history],
        }
        out_path = self.run_dir / "convergence_report.json"
        out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniMax-H3 Autonomous `iterate optimize` Controller")
    parser.add_argument("--run-id", type=str, default="iter_opt_default", help="Run identifier under outputs/iterate_optimize/")
    parser.add_argument("--max-rounds", type=int, default=6, help="Maximum optimization rounds beyond Round 0 baseline")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4", help="Comma-separated GPU indices")
    parser.add_argument("--smoke-manifest", type=str, default=None, help="Override prompts_smoke.json path")
    parser.add_argument("--core-manifest", type=str, default=None, help="Override prompts_core_30.json path")
    parser.add_argument("--dry-run", action="store_true", help="Verify full Baseline->Gate->Rollback->Converge loop without GPU weights")
    parser.add_argument("--skip-guards", action="store_true", help="Skip live nvidia-smi idle check (for dry-run/test)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ctrl = IterateOptimizeController(
        run_id=args.run_id,
        gpus=[int(g.strip()) for g in args.gpus.split(",") if g.strip()],
        max_rounds=args.max_rounds,
        smoke_manifest=args.smoke_manifest,
        core_manifest=args.core_manifest,
        dry_run=args.dry_run,
        skip_guards=args.skip_guards,
    )
    report = ctrl.run()
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
