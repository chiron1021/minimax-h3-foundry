"""End-to-end deterministic, resumable 5-GPU benchmark suite for MiniMax-H3 Foundry."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from minimax_h3_foundry.deploy.multi_gpu_runner import MultiGPURunner
from minimax_h3_foundry.deploy.single_gpu_runner import DeployProfileConfig, SingleGPURunner
from minimax_h3_foundry.eval.audio_av_metrics import AudioAVEvalConfig, AudioAVEvaluator, compute_fad
from minimax_h3_foundry.eval.stats_engine import compare_benchmark_samples
from minimax_h3_foundry.eval.visual_metrics import (
    VisualEvalConfig,
    VisualMetricsEvaluator,
    read_video_frames_np,
)
from minimax_h3_foundry.utils.env_guard import DEFAULT_PROJECT_ROOT, enforce_home_env, validate_path_under_home
from minimax_h3_foundry.utils.gpu_pool import GPUPool
from minimax_h3_foundry.utils.telemetry import aggregate_telemetry_records


def load_prompt_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Load prompt manifest JSON (prompts_smoke.json, prompts_core_30.json, prompts_ref2va_12.json)."""
    p = Path(manifest_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {"suite": p.stem, "fps": 24, "default_num_frames": 124, "prompts": data}
    return data


def _load_existing_jsonl(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not jsonl_path.exists():
        return records
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            pid = str(rec.get("prompt_id") or rec.get("id"))
            if pid:
                records[pid] = rec
        except json.JSONDecodeError:
            continue
    return records


def _append_jsonl_atomic(jsonl_path: Path, records: Sequence[dict[str, Any]]) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _synthetic_av_for_dry_run(seed: int, num_frames: int = 24, fps: int = 24, sr: int = 32000) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic synthetic video+audio arrays strictly for dry-run pipeline verification."""
    rng = np.random.default_rng(seed)
    n_f = min(num_frames, 24)
    t_idx = np.linspace(0.0, 1.0, n_f, dtype=np.float32)[:, None, None, None]
    base = rng.integers(40, 180, size=(1, 64, 64, 3), dtype=np.uint8).astype(np.float32)
    frames = np.clip(base + 35.0 * np.sin(2.0 * np.pi * t_idx), 0, 255).astype(np.uint8)
    n_aud = int(round((n_f / float(fps)) * sr))
    t_aud = np.linspace(0.0, n_f / float(fps), n_aud, dtype=np.float32)
    wav = (0.18 * np.sin(2.0 * np.pi * 440.0 * t_aud) * (0.6 + 0.4 * np.sin(2.0 * np.pi * t_aud))).astype(np.float32)
    stereo = np.stack([wav, wav], axis=1)
    return frames, stereo


def _mean_metrics(records: Sequence[dict[str, Any]], section: str, keys: Sequence[str]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for k in keys:
        vals: list[float] = []
        for r in records:
            sub = r.get(section, {})
            v = sub.get(k) if isinstance(sub, dict) else r.get(k)
            if v is not None and np.isfinite(float(v)):
                vals.append(float(v))
        out[k] = round(sum(vals) / len(vals), 5) if vals else None
    return out


def _execute_single_benchmark_item(
    task: dict[str, Any],
    gpu_id: int,
    *,
    gpu_pool: GPUPool | None = None,
) -> dict[str, Any]:
    """Top-level picklable single-prompt execution & Tier-1 evaluation helper."""
    prompt_item = task["prompt_item"]
    profile_path = Path(task["profile_path"])
    run_dir = Path(task["run_dir"])
    candidate_gpus = list(task["gpus"])
    dry_run = bool(task["dry_run"])
    skip_guards = bool(task["skip_guards"])
    enable_tier2 = bool(task["enable_tier2"])
    use_heavy_visual = bool(task["use_heavy_visual_backbones"])
    ref_vid = task.get("teacher_video_path")

    profile = DeployProfileConfig.from_yaml(profile_path)
    profile.validate_invariants()

    pid = str(prompt_item.get("id", "sample"))
    prompt_text = str(prompt_item.get("prompt", ""))
    seed = int(prompt_item.get("seed", 42))
    num_frames = int(prompt_item.get("num_frames", profile.inference.get("num_frames", 124)))

    vis_eval = VisualMetricsEvaluator(
        VisualEvalConfig(
            device="cpu" if dry_run else f"cuda:{gpu_id}",
            use_heavy_backbones=(not dry_run) and use_heavy_visual,
            allow_proxy_fallback=dry_run,
            enable_tier2=enable_tier2,
        )
    )
    aud_eval = AudioAVEvaluator(
        AudioAVEvalConfig(
            device="cpu",
            fps=int(profile.inference.get("fps", 24)),
            enable_tier2=enable_tier2,
        )
    )

    is_multi_usp = (
        bool(profile.topology.get("dit_usp_gpus"))
        or bool(profile.topology.get("dit_pp_gpus"))
        or profile.topology.get("parallel_mode") in ("ulysses_sequence_parallel", "pipeline_4gpu")
    )
    if is_multi_usp:
        mrunner = MultiGPURunner(profile, gpu_pool=gpu_pool)
        gen_res = mrunner.run_heterogeneous_prompt(
            prompt=prompt_text,
            prompt_id=pid,
            seed=seed,
            num_frames=num_frames,
            output_dir=run_dir / "media",
            candidate_gpus=candidate_gpus,
            dry_run=dry_run,
            skip_guards=skip_guards or dry_run,
        )
    else:
        srunner = SingleGPURunner(profile, device_index=gpu_id, gpu_pool=gpu_pool)
        gen_obj = srunner.run_prompt(
            prompt=prompt_text,
            prompt_id=pid,
            seed=seed,
            num_frames=num_frames,
            output_dir=run_dir / "media",
            # Pool checked centrally; ALWAYS keep pc_16gb_sim mem_fraction guard active!
            skip_pool_lock=True,
            skip_mem_guard=False,
            dry_run=dry_run,
        )
        gen_res = gen_obj.to_dict()
        # Lift simulated consumer-GPU VRAM cap strictly AFTER generation finishes (and telemetry is recorded)
        # so the 11-backbone offline Tier-1 evaluator (~12 GiB) can score 12 GB / 10 GB tier runs cleanly.
        if not dry_run:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.set_per_process_memory_fraction(1.0, gpu_id)
            except Exception:
                pass

    if dry_run:
        frames, stereo = _synthetic_av_for_dry_run(seed=seed, num_frames=num_frames)
        vis_scores = vis_eval.evaluate_sample(frames=frames, prompt=prompt_text)
        aud_scores = aud_eval.evaluate_sample(waveform=stereo, video_frames=frames, prompt=prompt_text)
    else:
        vpath = gen_res.get("muxed_mp4_path") or gen_res.get("video_path")
        apath = gen_res.get("audio_path")
        if vpath is None or not Path(vpath).exists():
            raise FileNotFoundError(
                f"Benchmark real-mode expected generated video file at {vpath!r} for prompt_id={pid!r}."
            )
        if apath is None or not Path(apath).exists():
            raise FileNotFoundError(
                f"Benchmark real-mode expected generated audio file at {apath!r} for prompt_id={pid!r}."
            )
        frames = read_video_frames_np(vpath)
        vis_scores = vis_eval.evaluate_sample(
            frames=frames,
            prompt=prompt_text,
            reference_video_path=ref_vid,
        )
        aud_scores = aud_eval.evaluate_sample(
            audio_path=apath,
            video_frames=frames,
            prompt=prompt_text,
        )

    return {
        "prompt_id": pid,
        "seed": seed,
        "task_type": prompt_item.get("task_type", "t2va"),
        "category": prompt_item.get("category", "general"),
        "language": prompt_item.get("language", "en"),
        "prompt": prompt_text,
        "gpu_id": gpu_id,
        "video_path": gen_res.get("video_path"),
        "audio_path": gen_res.get("audio_path"),
        "muxed_mp4_path": gen_res.get("muxed_mp4_path"),
        "telemetry": gen_res.get("telemetry", {}),
        "visual": vis_scores,
        "audio_av": aud_scores,
        "status": gen_res.get("status", "ok"),
    }


def _benchmark_shard_worker(gpu_id: int, shard: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Top-level picklable worker function for GPUPool.run_parallel_workers (spawn).

    Two-phase per shard:
      1. Generate ALL prompts in `shard` first while GPU has zero evaluator VRAM (prevents
         16 GB / 12 GB simulated VRAM guard self-contention on prompt #2+).
      2. Lift simulated mem_fraction cap, instantiate Tier-1 evaluators ONCE, and score all
         generated media in `shard` back-to-back (saves ~25s/prompt backbone reload!).
    """
    import gc

    enforce_home_env()
    if not shard:
        return []
    try:
        import torch

        if torch.cuda.is_available() and int(gpu_id) >= 0:
            torch.cuda.set_device(int(gpu_id))
    except Exception:
        pass
    if len(shard) == 1:
        return [_execute_single_benchmark_item(shard[0], gpu_id)]

    # Phase 1: Generation only
    staged: list[tuple[dict[str, Any], dict[str, Any], DeployProfileConfig]] = []
    use_stage_batched = bool(shard[0].get("stage_batched", False)) and not bool(shard[0].get("dry_run", False))
    first_prof = DeployProfileConfig.from_yaml(Path(shard[0]["profile_path"]))
    first_prof.validate_invariants()
    is_multi_first = (
        bool(first_prof.topology.get("dit_usp_gpus"))
        or bool(first_prof.topology.get("dit_pp_gpus"))
        or first_prof.topology.get("parallel_mode") in ("ulysses_sequence_parallel", "pipeline_4gpu")
    )

    if use_stage_batched and not is_multi_first:
        srunner = SingleGPURunner(first_prof, device_index=gpu_id, gpu_pool=None)
        gen_objs = srunner.run_prompts_stage_batched(
            [t["prompt_item"] for t in shard],
            output_dir=Path(shard[0]["run_dir"]) / "media",
            skip_pool_lock=True,
            skip_mem_guard=False,
            dry_run=False,
        )
        for task, gen_obj in zip(shard, gen_objs):
            staged.append((task, gen_obj.to_dict(), first_prof))
        del srunner, gen_objs
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        for task in shard:
            prompt_item = task["prompt_item"]
            profile_path = Path(task["profile_path"])
            run_dir = Path(task["run_dir"])
            candidate_gpus = list(task["gpus"])
            dry_run = bool(task["dry_run"])
            skip_guards = bool(task["skip_guards"])

            profile = DeployProfileConfig.from_yaml(profile_path)
            profile.validate_invariants()
            pid = str(prompt_item.get("id", "sample"))
            prompt_text = str(prompt_item.get("prompt", ""))
            seed = int(prompt_item.get("seed", 42))
            num_frames = int(prompt_item.get("num_frames", profile.inference.get("num_frames", 124)))

            is_multi_usp = (
                bool(profile.topology.get("dit_usp_gpus"))
                or bool(profile.topology.get("dit_pp_gpus"))
                or profile.topology.get("parallel_mode") in ("ulysses_sequence_parallel", "pipeline_4gpu")
            )
            if is_multi_usp:
                mrunner = MultiGPURunner(profile, gpu_pool=None)
                gen_res = mrunner.run_heterogeneous_prompt(
                    prompt=prompt_text,
                    prompt_id=pid,
                    seed=seed,
                    num_frames=num_frames,
                    output_dir=run_dir / "media",
                    candidate_gpus=candidate_gpus,
                    dry_run=dry_run,
                    skip_guards=skip_guards or dry_run,
                )
                del mrunner
            else:
                srunner = SingleGPURunner(profile, device_index=gpu_id, gpu_pool=None)
                gen_obj = srunner.run_prompt(
                    prompt=prompt_text,
                    prompt_id=pid,
                    seed=seed,
                    num_frames=num_frames,
                    output_dir=run_dir / "media",
                    skip_pool_lock=True,
                    skip_mem_guard=False,
                    dry_run=dry_run,
                )
                gen_res = gen_obj.to_dict()
                del srunner, gen_obj
            staged.append((task, gen_res, profile))
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    # Phase 2: Lift consumer VRAM cap and score all generated samples with 1 shared evaluator pair
    first_task, _, first_profile = staged[0]
    dry_run0 = bool(first_task["dry_run"])
    enable_tier20 = bool(first_task["enable_tier2"])
    use_heavy0 = bool(first_task["use_heavy_visual_backbones"])
    if not dry_run0:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.set_per_process_memory_fraction(1.0, gpu_id)
                torch.cuda.empty_cache()
        except Exception:
            pass

    vis_eval = VisualMetricsEvaluator(
        VisualEvalConfig(
            device="cpu" if dry_run0 else f"cuda:{gpu_id}",
            use_heavy_backbones=(not dry_run0) and use_heavy0,
            allow_proxy_fallback=dry_run0,
            enable_tier2=enable_tier20,
        )
    )
    aud_eval = AudioAVEvaluator(
        AudioAVEvalConfig(
            device="cpu",
            fps=int(first_profile.inference.get("fps", 24)),
            enable_tier2=enable_tier20,
        )
    )

    out: list[dict[str, Any]] = []
    for task, gen_res, profile in staged:
        prompt_item = task["prompt_item"]
        dry_run = bool(task["dry_run"])
        ref_vid = task.get("teacher_video_path")
        pid = str(prompt_item.get("id", "sample"))
        prompt_text = str(prompt_item.get("prompt", ""))
        seed = int(prompt_item.get("seed", 42))
        num_frames = int(prompt_item.get("num_frames", profile.inference.get("num_frames", 124)))

        if dry_run:
            frames, stereo = _synthetic_av_for_dry_run(seed=seed, num_frames=num_frames)
            vis_scores = vis_eval.evaluate_sample(frames=frames, prompt=prompt_text)
            aud_scores = aud_eval.evaluate_sample(waveform=stereo, video_frames=frames, prompt=prompt_text)
        else:
            vpath = gen_res.get("muxed_mp4_path") or gen_res.get("video_path")
            apath = gen_res.get("audio_path")
            if vpath is None or not Path(vpath).exists():
                raise FileNotFoundError(
                    f"Benchmark real-mode expected generated video file at {vpath!r} for prompt_id={pid!r}."
                )
            if apath is None or not Path(apath).exists():
                raise FileNotFoundError(
                    f"Benchmark real-mode expected generated audio file at {apath!r} for prompt_id={pid!r}."
                )
            frames = read_video_frames_np(vpath)
            vis_scores = vis_eval.evaluate_sample(
                frames=frames,
                prompt=prompt_text,
                reference_video_path=ref_vid,
            )
            aud_scores = aud_eval.evaluate_sample(
                audio_path=apath,
                video_frames=frames,
                prompt=prompt_text,
            )
        out.append(
            {
                "prompt_id": pid,
                "seed": seed,
                "task_type": prompt_item.get("task_type", "t2va"),
                "category": prompt_item.get("category", "general"),
                "language": prompt_item.get("language", "en"),
                "prompt": prompt_text,
                "gpu_id": gpu_id,
                "video_path": gen_res.get("video_path"),
                "audio_path": gen_res.get("audio_path"),
                "muxed_mp4_path": gen_res.get("muxed_mp4_path"),
                "telemetry": gen_res.get("telemetry", {}),
                "visual": vis_scores,
                "audio_av": aud_scores,
                "status": gen_res.get("status", "ok"),
            }
        )
    return out


@dataclass
class BenchmarkConfig:
    run_id: str
    profile_path: Path
    manifest_path: Path
    output_root: Path = field(default_factory=lambda: DEFAULT_PROJECT_ROOT / "outputs" / "benchmarks")
    gpus: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    teacher_report_path: Path | None = None
    resume: bool = True
    enable_tier2: bool = False
    dry_run: bool = False
    skip_guards: bool = False
    use_heavy_visual_backbones: bool = True
    stage_batched: bool = False


class BenchmarkSuite:
    """Orchestrates resumable 5-GPU generation, Tier-1 scoring, paired stats, and report.json."""

    def __init__(
        self,
        config: BenchmarkConfig,
        *,
        gpu_pool: GPUPool | None = None,
        sample_executor: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    ) -> None:
        enforce_home_env()
        self.cfg = config
        self.profile = DeployProfileConfig.from_yaml(config.profile_path)
        self.profile.validate_invariants()
        self.run_dir = validate_path_under_home(Path(config.output_root) / config.run_id)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.samples_jsonl_path = self.run_dir / "samples.jsonl"
        self.report_json_path = self.run_dir / "report.json"
        self.gpu_pool = gpu_pool or GPUPool()
        self._sample_executor = sample_executor

    def _default_execute_sample(
        self,
        prompt_item: dict[str, Any],
        gpu_id: int,
        teacher_samples_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if self._sample_executor is not None:
            return self._sample_executor(prompt_item, gpu_id)
        pid = str(prompt_item.get("id", "sample"))
        ref_entry = teacher_samples_by_id.get(pid, {})
        ref_vid = ref_entry.get("muxed_mp4_path") or ref_entry.get("video_path")
        task = {
            "prompt_item": prompt_item,
            "profile_path": str(self.cfg.profile_path),
            "run_dir": str(self.run_dir),
            "gpus": list(self.cfg.gpus),
            "dry_run": self.cfg.dry_run,
            "skip_guards": self.cfg.skip_guards,
            "enable_tier2": self.cfg.enable_tier2,
            "use_heavy_visual_backbones": self.cfg.use_heavy_visual_backbones,
            "teacher_video_path": ref_vid,
        }
        return _execute_single_benchmark_item(task, gpu_id, gpu_pool=self.gpu_pool)

    def run(self) -> dict[str, Any]:
        """Execute pending prompts (with optional 5-GPU parallelism & resume) and emit report.json."""
        t0 = time.perf_counter()
        manifest = load_prompt_manifest(self.cfg.manifest_path)
        prompts: list[dict[str, Any]] = list(manifest.get("prompts", []))

        existing = _load_existing_jsonl(self.samples_jsonl_path) if self.cfg.resume else {}
        if not self.cfg.resume and self.samples_jsonl_path.exists():
            self.samples_jsonl_path.unlink()

        teacher_samples: list[dict[str, Any]] = []
        teacher_by_id: dict[str, dict[str, Any]] = {}
        if self.cfg.teacher_report_path and Path(self.cfg.teacher_report_path).exists():
            t_data = json.loads(Path(self.cfg.teacher_report_path).read_text(encoding="utf-8"))
            teacher_samples = list(t_data.get("samples", []))
            if not teacher_samples and t_data.get("samples_jsonl_path"):
                teacher_samples = list(_load_existing_jsonl(Path(t_data["samples_jsonl_path"])).values())
            teacher_by_id = {str(s.get("prompt_id") or s.get("id")): s for s in teacher_samples}

        pending = [p for p in prompts if str(p.get("id")) not in existing]
        new_records: list[dict[str, Any]] = []

        if pending:
            parallel_mode = str(self.profile.topology.get("parallel_mode", ""))
            is_pp4_ring = parallel_mode == "pipeline_4gpu_ring"
            is_pp4 = parallel_mode == "pipeline_4gpu" or (not is_pp4_ring and bool(self.profile.topology.get("dit_pp_gpus")))
            is_multi_usp = bool(self.profile.topology.get("dit_usp_gpus")) or (
                parallel_mode == "ulysses_sequence_parallel"
            )
            if (is_pp4_ring or is_pp4 or (is_multi_usp and not self.cfg.dry_run)) and self._sample_executor is None:
                # 1+4 zero-swap pipelined PP4 / PROP-29 PP4-INT8 Continuous Ring / INT8 Ulysses SP!
                mb_size = int(self.profile.topology.get("pipeline_microbatch_size", 4))
                mrunner = MultiGPURunner(self.profile, gpu_pool=self.gpu_pool)
                active_gpu = self.cfg.gpus[0] if self.cfg.gpus else 0
                generated_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
                if is_pp4_ring:
                    gen_batch = mrunner.run_pp4_int8_ring_batch(
                        pending,
                        output_dir=self.run_dir / "media",
                        candidate_gpus=self.cfg.gpus,
                        microbatch_size=mb_size,
                        dry_run=self.cfg.dry_run,
                        skip_guards=self.cfg.skip_guards or self.cfg.dry_run,
                    )
                    generated_pairs.extend(zip(pending, gen_batch))
                elif is_pp4:
                    for b_start in range(0, len(pending), max(1, mb_size)):
                        batch_items = pending[b_start : b_start + max(1, mb_size)]
                        gen_batch = mrunner.run_pp4_batch_pipelined(
                            batch_items,
                            output_dir=self.run_dir / "media",
                            candidate_gpus=self.cfg.gpus,
                            microbatch_size=mb_size,
                            dry_run=self.cfg.dry_run,
                            skip_guards=self.cfg.skip_guards or self.cfg.dry_run,
                        )
                        generated_pairs.extend(zip(batch_items, gen_batch))
                else:
                    gen_batch = mrunner.run_ulysses_sp_batch(
                        pending,
                        output_dir=self.run_dir / "media",
                        candidate_gpus=self.cfg.gpus,
                        dry_run=self.cfg.dry_run,
                        skip_guards=self.cfg.skip_guards or self.cfg.dry_run,
                    )
                    generated_pairs.extend(zip(pending, gen_batch))

                vis_eval = VisualMetricsEvaluator(
                    VisualEvalConfig(
                        device="cpu" if self.cfg.dry_run else f"cuda:{active_gpu}",
                        use_heavy_backbones=(not self.cfg.dry_run) and self.cfg.use_heavy_visual_backbones,
                        allow_proxy_fallback=self.cfg.dry_run,
                        enable_tier2=self.cfg.enable_tier2,
                    )
                )
                aud_eval = AudioAVEvaluator(
                    AudioAVEvalConfig(
                        device="cpu",
                        fps=int(self.profile.inference.get("fps", 24)),
                        enable_tier2=self.cfg.enable_tier2,
                    )
                )
                batch_records: list[dict[str, Any]] = []
                for item, gen_res in generated_pairs:
                    pid = str(item.get("id", "sample"))
                    prompt_text = str(item.get("prompt", ""))
                    seed = int(item.get("seed", 42))
                    num_frames = int(item.get("num_frames", self.profile.inference.get("num_frames", 124)))
                    ref_entry = teacher_by_id.get(pid, {})
                    ref_vid = ref_entry.get("muxed_mp4_path") or ref_entry.get("video_path")
                    if self.cfg.dry_run:
                        frames, stereo = _synthetic_av_for_dry_run(seed=seed, num_frames=num_frames)
                        vis_scores = vis_eval.evaluate_sample(frames=frames, prompt=prompt_text)
                        aud_scores = aud_eval.evaluate_sample(waveform=stereo, video_frames=frames, prompt=prompt_text)
                    else:
                        vpath = gen_res.get("muxed_mp4_path") or gen_res.get("video_path")
                        apath = gen_res.get("audio_path")
                        if vpath is None or not Path(vpath).exists():
                            raise FileNotFoundError(f"PP4 real-mode missing generated video {vpath!r} for {pid!r}")
                        if apath is None or not Path(apath).exists():
                            raise FileNotFoundError(f"PP4 real-mode missing generated audio {apath!r} for {pid!r}")
                        frames = read_video_frames_np(vpath)
                        vis_scores = vis_eval.evaluate_sample(frames=frames, prompt=prompt_text, reference_video_path=ref_vid)
                        aud_scores = aud_eval.evaluate_sample(audio_path=apath, video_frames=frames, prompt=prompt_text)
                    rec = {
                        "prompt_id": pid,
                        "seed": seed,
                        "task_type": item.get("task_type", "t2va"),
                        "category": item.get("category", "general"),
                        "language": item.get("language", "en"),
                        "prompt": prompt_text,
                        "gpu_id": active_gpu,
                        "video_path": gen_res.get("video_path"),
                        "audio_path": gen_res.get("audio_path"),
                        "muxed_mp4_path": gen_res.get("muxed_mp4_path"),
                        "telemetry": gen_res.get("telemetry", {}),
                        "visual": vis_scores,
                        "audio_av": aud_scores,
                        "status": gen_res.get("status", "ok"),
                    }
                    batch_records.append(rec)
                    new_records.append(rec)
                _append_jsonl_atomic(self.samples_jsonl_path, batch_records)
            elif self.cfg.dry_run or is_multi_usp or self._sample_executor is not None:
                active_gpu = self.cfg.gpus[0] if self.cfg.gpus else 0
                for item in pending:
                    rec = self._default_execute_sample(item, active_gpu, teacher_by_id)
                    new_records.append(rec)
                    _append_jsonl_atomic(self.samples_jsonl_path, [rec])
            else:
                # 5-GPU data-parallel saturation via top-level picklable worker
                serializable_tasks = [
                    {
                        "prompt_item": item,
                        "profile_path": str(self.cfg.profile_path),
                        "run_dir": str(self.run_dir),
                        "gpus": list(self.cfg.gpus),
                        "dry_run": self.cfg.dry_run,
                        "skip_guards": self.cfg.skip_guards,
                        "enable_tier2": self.cfg.enable_tier2,
                        "use_heavy_visual_backbones": self.cfg.use_heavy_visual_backbones,
                        "stage_batched": self.cfg.stage_batched,
                        "teacher_video_path": (
                            teacher_by_id.get(str(item.get("id", "sample")), {}).get("muxed_mp4_path")
                            or teacher_by_id.get(str(item.get("id", "sample")), {}).get("video_path")
                        ),
                    }
                    for item in pending
                ]
                shard_outs = self.gpu_pool.run_parallel_workers(
                    serializable_tasks,
                    _benchmark_shard_worker,
                    candidate_gpus=self.cfg.gpus,
                    min_free_mib=self.profile.require_free_mib,
                    require_idle=not self.cfg.skip_guards,
                    use_processes=True,
                )
                for sr in shard_outs:
                    new_records.extend(sr)
                _append_jsonl_atomic(self.samples_jsonl_path, new_records)

        all_by_id = {**existing}
        for r in new_records:
            all_by_id[str(r["prompt_id"])] = r
        ordered_samples = [all_by_id[str(p.get("id"))] for p in prompts if str(p.get("id")) in all_by_id]

        sys_eff = aggregate_telemetry_records([s.get("telemetry", {}) for s in ordered_samples])
        vis_summary = _mean_metrics(
            ordered_samples,
            "visual",
            [
                "vbench16_quality",
                "vbench16_semantic",
                "vbench16_total",
                "pickscore",
                "siglip_prob",
                "siglip_cos",
                "raft_e_warp",
                "dynamic_degree",
                "motion_smoothness",
                "psnr",
                "ssim",
                "lpips_alex",
            ],
        )
        aud_summary = _mean_metrics(
            ordered_samples,
            "audio_av",
            [
                "audio_snr_db",
                "audio_clip_ratio",
                "audio_rms_db",
                "clap_score",
                "av_sync_offset_ms",
                "av_sync_abs_offset_ms",
                "av_sync_corr",
            ],
        )

        fad_val: float | None = None
        cand_embs = [
            s["audio_av"]["log_mel_embedding"]
            for s in ordered_samples
            if isinstance(s.get("audio_av"), dict) and s["audio_av"].get("log_mel_embedding") is not None
        ]
        ref_embs = [
            s["audio_av"]["log_mel_embedding"]
            for s in teacher_samples
            if isinstance(s.get("audio_av"), dict) and s["audio_av"].get("log_mel_embedding") is not None
        ]
        if len(cand_embs) >= 2 and len(ref_embs) >= 2:
            fad_val = round(compute_fad(np.asarray(cand_embs), np.asarray(ref_embs)), 5)
        aud_summary["fad"] = fad_val

        collapse_failures = [
            s["prompt_id"]
            for s in ordered_samples
            if not s.get("audio_av", {}).get("audio_collapse_passed", True)
        ]

        paired_stats = (
            compare_benchmark_samples(ordered_samples, teacher_samples, n_boot=1000, seed=42)
            if teacher_samples
            else {}
        )

        report = {
            "run_id": self.cfg.run_id,
            "profile_name": self.profile.profile_name,
            "target_tier": self.profile.target_tier,
            "manifest_suite": manifest.get("suite", Path(self.cfg.manifest_path).stem),
            "manifest_path": str(self.cfg.manifest_path),
            "n_prompts": len(prompts),
            "n_completed": len(ordered_samples),
            "wall_clock_s": round(time.perf_counter() - t0, 3),
            "system_efficiency": sys_eff,
            "visual_metrics": vis_summary,
            "audio_av_metrics": aud_summary,
            "audio_collapse_failures": collapse_failures,
            "paired_stats_vs_teacher": paired_stats,
            "tier2_enabled": self.cfg.enable_tier2,
            "samples_jsonl_path": str(self.samples_jsonl_path),
            "dry_run": self.cfg.dry_run,
            "samples": [
                {
                    **s,
                    "audio_av": {k: v for k, v in s.get("audio_av", {}).items() if k != "log_mel_embedding"},
                }
                for s in ordered_samples
            ],
        }
        tmp_path = self.report_json_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.report_json_path)
        return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MiniMax-H3 Resumable 5-GPU Benchmark Suite")
    parser.add_argument(
        "--profile",
        type=str,
        default=str(DEFAULT_PROJECT_ROOT / "configs/deploy/rtx4090_24gb_int8.yaml"),
        help="Deployment profile YAML path",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(DEFAULT_PROJECT_ROOT / "configs/eval/prompts_core_30.json"),
        help="Evaluation prompt manifest JSON path",
    )
    parser.add_argument("--run-id", type=str, default="bench_default", help="Unique run identifier under outputs/benchmarks/")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4", help="Comma-separated GPU indices")
    parser.add_argument("--teacher-report", type=str, default=None, help="Optional teacher report.json for paired stats & PSNR/SSIM/LPIPS/FAD")
    parser.add_argument("--no-resume", action="store_true", help="Restart run from scratch instead of resuming samples.jsonl")
    parser.add_argument("--enable-tier2", action="store_true", help="Enable gated Tier-2 scorers if weights exist locally")
    parser.add_argument("--dry-run", action="store_true", help="Run full resumable pipeline with synthetic AV & telemetry without GPU weights")
    parser.add_argument("--skip-guards", action="store_true", help="Skip live nvidia-smi idle check (16GB mem guard still enforced)")
    parser.add_argument("--stage-batched", action="store_true", help="PROP-19: Amortize Stage 1/2/3 loads across prompts per GPU shard")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = BenchmarkConfig(
        run_id=args.run_id,
        profile_path=Path(args.profile),
        manifest_path=Path(args.manifest),
        gpus=[int(g.strip()) for g in args.gpus.split(",") if g.strip()],
        teacher_report_path=Path(args.teacher_report) if args.teacher_report else None,
        resume=not args.no_resume,
        enable_tier2=args.enable_tier2,
        dry_run=args.dry_run,
        skip_guards=args.skip_guards,
        stage_batched=args.stage_batched,
    )
    suite = BenchmarkSuite(cfg)
    report = suite.run()
    summary = {k: v for k, v in report.items() if k != "samples"}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
