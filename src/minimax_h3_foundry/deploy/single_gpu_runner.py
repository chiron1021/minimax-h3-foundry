"""Single-GPU deployment runner for 24 GB (RTX 4090) & 16 GB simulated tiers."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from minimax_h3_foundry.models.lifecycle_pipeline import (
    LifecycleConfig,
    LifecyclePipeline,
    align_num_frames,
    audio_latent_num_frames,
    resolve_canvas_size,
)
from minimax_h3_foundry.utils.env_guard import DEFAULT_PROJECT_ROOT, enforce_home_env, validate_path_under_home
from minimax_h3_foundry.utils.gpu_pool import ContentionError, GPUPool
from minimax_h3_foundry.utils.telemetry import TelemetryRecord, TelemetryTracker, check_stage_released

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


MIB = 1024.0 * 1024.0
DEFAULT_16GB_REQUIRE_FREE_MIB = 16384.0
DEFAULT_16GB_NUMERATOR_MIB = 16000.0
DEFAULT_16GB_MAX_FRACTION = 0.65


@dataclass
class DeployProfileConfig:
    """Deployment configuration loaded from configs/deploy/*.yaml or outputs/."""

    profile_name: str = "rtx4090_24gb_int8"
    target_tier: str = "24 GB Consumer/Workstation (RTX 4090)"
    vram_cap_mib: float = 24000.0
    require_free_mib: float = 20480.0
    enforce_mem_fraction: bool = False
    mem_fraction_numerator_mib: float = DEFAULT_16GB_NUMERATOR_MIB
    max_mem_fraction: float = DEFAULT_16GB_MAX_FRACTION
    model: dict[str, Any] = field(default_factory=dict)
    lifecycle: dict[str, Any] = field(default_factory=dict)
    inference: dict[str, Any] = field(default_factory=dict)
    acceleration: dict[str, Any] = field(default_factory=dict)
    topology: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: Path | str) -> "DeployProfileConfig":
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return cls(
            profile_name=str(data.get("profile_name", p.stem)),
            target_tier=str(data.get("target_tier", "")),
            vram_cap_mib=float(data.get("vram_cap_mib", 24000.0)),
            require_free_mib=float(data.get("require_free_mib", 20480.0)),
            enforce_mem_fraction=bool(data.get("enforce_mem_fraction", False)),
            mem_fraction_numerator_mib=float(
                data.get("mem_fraction_numerator_mib", DEFAULT_16GB_NUMERATOR_MIB)
            ),
            max_mem_fraction=float(data.get("max_mem_fraction", DEFAULT_16GB_MAX_FRACTION)),
            model=dict(data.get("model", {})),
            lifecycle=dict(data.get("lifecycle", {})),
            inference=dict(data.get("inference", {})),
            acceleration=dict(data.get("acceleration", {})),
            topology=dict(data.get("topology", {})),
        )

    def validate_invariants(self) -> None:
        """Verify SPEC §5.1 non-negotiable invariants before execution."""
        if not self.inference.get("guidance_distilled_no_cfg", True):
            raise ValueError("MiniMax-H3 is guidance-distilled; dual-pass CFG is forbidden.")
        audio_dtype = str(self.lifecycle.get("audio_vae_dtype", "float32")).lower()
        if audio_dtype not in {"float32", "fp32"}:
            raise ValueError(f"Audio VAE must remain float32, got {audio_dtype!r}")
        steps = int(self.inference.get("num_inference_steps", 20))
        cache_mode = str(self.acceleration.get("cache_mode", "none")).lower()
        allow_unsafe = bool(self.acceleration.get("allow_unsafe_cache_on_fewstep", False))
        if steps <= 4 and cache_mode != "none" and not allow_unsafe:
            raise ValueError(
                f"Cannot combine cache_mode={cache_mode!r} with num_inference_steps={steps} <= 4 "
                "(SPEC §5.1 non-orthogonal cache collapse guard)."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def enforce_16gb_simulation_guard(
    device_index: int = 0,
    *,
    require_free_mib: float = DEFAULT_16GB_REQUIRE_FREE_MIB,
    numerator_mib: float = DEFAULT_16GB_NUMERATOR_MIB,
    max_fraction: float = DEFAULT_16GB_MAX_FRACTION,
    mem_get_info_fn: Callable[[int], tuple[int, int]] | None = None,
    set_mem_fraction_fn: Callable[[float, int], None] | None = None,
    gpu_pool: GPUPool | None = None,
) -> dict[str, float]:
    """Enforce SPEC §5.1 pc_16gb_sim guard: require free_mib >= 16384 BEFORE setting mem_fraction.

    Raises ContentionError with per-GPU diagnostics if external host jobs occupy VRAM.
    """
    if mem_get_info_fn is None:
        if torch is None or not torch.cuda.is_available():
            raise ContentionError(
                f"CUDA unavailable for pc_16gb_sim guard on device cuda:{device_index}."
            )
        free_b, total_b = torch.cuda.mem_get_info(device_index)
    else:
        free_b, total_b = mem_get_info_fn(device_index)

    free_mib = float(free_b) / MIB
    total_mib = float(total_b) / MIB

    if free_mib < float(require_free_mib):
        diag = ""
        if gpu_pool is not None:
            try:
                statuses = gpu_pool.probe_gpus(double_poll=False)
                diag = "\n" + "\n".join(s.diagnostic_line() for s in statuses)
            except Exception:
                diag = ""
        raise ContentionError(
            f"pc_16gb_sim VRAM guard failed on cuda:{device_index}: "
            f"free={free_mib:.1f} MiB < required {require_free_mib:.1f} MiB "
            f"(total={total_mib:.1f} MiB). External host jobs are occupying VRAM.{diag}"
        )

    fraction = min(float(max_fraction), float(numerator_mib) / max(total_mib, 1.0))
    effective_cap_mib = fraction * total_mib

    if set_mem_fraction_fn is not None:
        set_mem_fraction_fn(fraction, device_index)
    elif torch is not None and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(fraction, device_index)

    return {
        "device_index": float(device_index),
        "free_mib": round(free_mib, 2),
        "total_mib": round(total_mib, 2),
        "memory_fraction": round(fraction, 6),
        "effective_cap_mib": round(effective_cap_mib, 2),
    }


@dataclass
class SingleGPURunResult:
    """Output artifact and telemetry bundle from one SingleGPURunner invocation."""

    prompt_id: str
    prompt: str
    seed: int
    device_index: int
    profile_name: str
    video_path: str | None = None
    audio_path: str | None = None
    muxed_mp4_path: str | None = None
    aligned_num_frames: int = 124
    audio_latent_frames: int = 207
    telemetry: TelemetryRecord = field(default_factory=TelemetryRecord)
    mem_guard: dict[str, float] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["telemetry"] = self.telemetry.to_dict()
        return d


class SingleGPURunner:
    """Executes MiniMax-H3 Stage 1 -> Stage 2 -> Stage 3 lifecycle on 1 GPU with VRAM guards."""

    def __init__(
        self,
        profile: DeployProfileConfig,
        *,
        device_index: int = 0,
        project_root: Path | str = DEFAULT_PROJECT_ROOT,
        gpu_pool: GPUPool | None = None,
    ) -> None:
        enforce_home_env(project_root=project_root)
        self.project_root = validate_path_under_home(project_root)
        self.profile = profile
        self.profile.validate_invariants()
        self.device_index = int(device_index)
        self.gpu_pool = gpu_pool or GPUPool()
        self.mem_guard_info: dict[str, float] = {}
        self._pipeline: LifecyclePipeline | None = None

    def is_16gb_sim_profile(self) -> bool:
        return bool(self.profile.enforce_mem_fraction or "16gb" in self.profile.profile_name.lower())

    def check_and_apply_guards(
        self,
        *,
        require_idle: bool = True,
        skip_pool_lock: bool = False,
        skip_mem_guard: bool = False,
    ) -> dict[str, float]:
        """Run GPUPool contention check and (for pc_16gb_sim) enforce CUDA memory fraction.

        Note: `skip_pool_lock=True` skips only the GPUPool lock (for workers whose parent
        already acquired GPUs), while STILL enforcing `enforce_16gb_simulation_guard()`.
        """
        if not skip_pool_lock:
            self.gpu_pool.acquire_gpus(
                candidate_gpus=[self.device_index],
                count=1,
                require_idle=require_idle,
                min_free_mib=self.profile.require_free_mib,
            )
        if not skip_mem_guard and self.is_16gb_sim_profile():
            self.mem_guard_info = enforce_16gb_simulation_guard(
                self.device_index,
                require_free_mib=max(DEFAULT_16GB_REQUIRE_FREE_MIB, self.profile.require_free_mib),
                numerator_mib=self.profile.mem_fraction_numerator_mib,
                max_fraction=self.profile.max_mem_fraction,
                gpu_pool=self.gpu_pool,
            )
        return self.mem_guard_info

    def _resolve_model_path(self, raw_rel_or_abs: str | None) -> Path | None:
        if not raw_rel_or_abs:
            return None
        p = Path(raw_rel_or_abs)
        if not p.is_absolute():
            p = self.project_root / p
        return validate_path_under_home(p, allow_missing=True)

    def _validate_required_weights_exist(self) -> dict[str, Path]:
        """Fail loudly if required real-mode model checkpoints/dirs are missing."""
        mod = self.profile.model
        required_keys = (
            "dit_checkpoint",
            "text_encoder_checkpoint",
            "video_vae_dir",
            "audio_vae_dir",
        )
        resolved: dict[str, Path] = {}
        missing: list[str] = []
        for k in required_keys:
            p = self._resolve_model_path(mod.get(k))
            if p is None or not p.exists():
                missing.append(f"{k}={p}")
            else:
                resolved[k] = p
        if missing:
            raise FileNotFoundError(
                "Missing required MiniMax-H3 model artifacts for real execution "
                "(run scripts/download_weights.py or use --dry-run):\n  - " + "\n  - ".join(missing)
            )
        return resolved

    def _build_m3_pipeline(self, output_dir: Path | None = None) -> LifecyclePipeline:
        """Construct M3 LifecyclePipeline wired to real weights, quant, LoRA, and VAEs."""
        if self._pipeline is not None:
            if output_dir is not None:
                self._pipeline.config.output_dir = output_dir
            return self._pipeline

        self._validate_required_weights_exist()
        dev_str = f"cuda:{self.device_index}" if (torch and torch.cuda.is_available()) else "cpu"
        self._pipeline = LifecyclePipeline.from_profile_dict(
            self.profile.to_dict(),
            project_root=self.project_root,
            device=dev_str,
            allow_synthetic_fallback=False,
            output_dir=output_dir,
        )
        return self._pipeline

    def run_prompt(
        self,
        *,
        prompt: str,
        prompt_id: str = "sample_00",
        seed: int = 42,
        num_frames: int | None = None,
        output_dir: Path | str | None = None,
        skip_guards: bool = False,
        skip_pool_lock: bool = False,
        skip_mem_guard: bool = False,
        dry_run: bool = False,
        images: list[Any] | None = None,
        ref_videos: list[Any] | None = None,
        ref_audios: list[Any] | None = None,
    ) -> SingleGPURunResult:
        """Run one prompt through Stage 1 -> Stage 2 -> Stage 3 with strict telemetry."""
        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name
        )
        out_root.mkdir(parents=True, exist_ok=True)

        req_frames = int(num_frames if num_frames is not None else self.profile.inference.get("num_frames", 124))
        aligned_f = align_num_frames(req_frames, 17, 5)
        fps = int(self.profile.inference.get("fps", 24))
        aud_lat_f = audio_latent_num_frames(
            aligned_f,
            fps=fps,
            latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
        )
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 20))

        if not dry_run:
            self.check_and_apply_guards(
                require_idle=True,
                skip_pool_lock=(skip_pool_lock or skip_guards),
                skip_mem_guard=skip_mem_guard,
            )

        tracker = TelemetryTracker(device_indices=[self.device_index])
        tracker.begin_run()

        if dry_run:
            with tracker.track_stage(1):
                pass
            with tracker.track_stage(2):
                pass
            with tracker.track_stage(3):
                pass
            rec = tracker.end_run(
                height=height,
                width=width,
                num_frames=aligned_f,
                fps=fps,
                num_inference_steps=steps,
            )
            return SingleGPURunResult(
                prompt_id=prompt_id,
                prompt=prompt,
                seed=seed,
                device_index=self.device_index,
                profile_name=self.profile.profile_name,
                aligned_num_frames=aligned_f,
                audio_latent_frames=aud_lat_f,
                telemetry=rec,
                mem_guard=self.mem_guard_info,
                status="dry_run",
            )

        pipe = self._build_m3_pipeline(output_dir=out_root)
        ir_mode = str(self.profile.inference.get("context_ir_mode", "none"))
        eff_prompt = prompt
        if ir_mode != "none":
            from minimax_h3_foundry.models.context_ir import H3ContextIRCompiler

            ir_cache = self.profile.inference.get("context_ir_cache_path")
            eff_prompt = H3ContextIRCompiler(mode=ir_mode, cache_path=ir_cache).compile(prompt, prompt_id=prompt_id)

        with tracker.track_stage(1):
            cond = pipe.encode_conditions(
                prompt=eff_prompt,
                images=images,
                ref_videos=ref_videos,
                ref_audios=ref_audios,
                backend_cfg={
                    **self.profile.model,
                    "stage1_offload_text_encoder": bool(self.profile.lifecycle.get("stage1_offload_text_encoder", True)),
                },
            )
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            check_stage_released(self.device_index, max_allowed_allocated_mib=512.0, strict=False)

        gen = None
        if torch is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))

        with tracker.track_stage(2):
            latents = pipe.denoise_latents(
                cond,
                num_frames=aligned_f,
                height=height,
                width=width,
                num_inference_steps=steps,
                generator=gen,
                dit_cfg={
                    **self.profile.model,
                    "qat_lora_merged": bool(self.profile.acceleration.get("qat_lora_merged", False)),
                    "custom_ddmd_lora": bool(self.profile.acceleration.get("custom_ddmd_lora", False)),
                    "lora_checkpoint": self.profile.acceleration.get("lora_checkpoint"),
                    "fuse_lora_into_quantized": bool(self.profile.acceleration.get("fuse_lora_into_quantized", False)),
                },
                step_cfg={
                    "num_inference_steps": steps,
                    "schedule_preset": str(self.profile.inference.get("schedule_preset", "default")),
                    "num_frames": aligned_f,
                    "seed": seed,
                    "video_shift": float(self.profile.inference.get("video_shift", 12.0)),
                    "audio_shift": float(self.profile.inference.get("audio_shift", 3.0)),
                    "block_swap_blocks": int(self.profile.lifecycle.get("stage2_block_swap_blocks", 0)),
                    "attention_backend": self.profile.acceleration.get("attention_backend", "sdpa"),
                    "sparge_keep_ratio": float(self.profile.acceleration.get("sparge_keep_ratio", 0.45)),
                    "sparge_step0_keep_ratio": float(self.profile.acceleration.get("sparge_step0_keep_ratio", 0.70)),
                    "cache_mode": self.profile.acceleration.get("cache_mode", "none"),
                },
            )
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            check_stage_released(self.device_index, max_allowed_allocated_mib=512.0, strict=False)

        with tracker.track_stage(3):
            av_out = pipe.decode_av(
                latents,
                output_stem=prompt_id,
                vae_cfg={
                    "output_dir": str(out_root),
                    "sample_id": prompt_id,
                    "tiled_video_vae": bool(self.profile.lifecycle.get("stage3_tiled_video_vae", True)),
                    "audio_vae_dtype": "float32",
                    "fps": fps,
                },
            )

        rec = tracker.end_run(
            height=height,
            width=width,
            num_frames=aligned_f,
            fps=fps,
            num_inference_steps=steps,
        )
        v_path = getattr(av_out, "video_path", None)
        a_path = getattr(av_out, "audio_path", None)
        m_path = getattr(av_out, "muxed_mp4_path", None)
        return SingleGPURunResult(
            prompt_id=prompt_id,
            prompt=prompt,
            seed=seed,
            device_index=self.device_index,
            profile_name=self.profile.profile_name,
            video_path=str(v_path) if v_path is not None else None,
            audio_path=str(a_path) if a_path is not None else None,
            muxed_mp4_path=str(m_path) if m_path is not None else None,
            aligned_num_frames=aligned_f,
            audio_latent_frames=aud_lat_f,
            telemetry=rec,
            mem_guard=self.mem_guard_info,
            status="ok",
        )

    def run_prompts_stage_batched(
        self,
        prompt_items: list[dict[str, Any]],
        *,
        output_dir: Path | str | None = None,
        skip_guards: bool = False,
        skip_pool_lock: bool = False,
        skip_mem_guard: bool = False,
        dry_run: bool = False,
    ) -> list[SingleGPURunResult]:
        """PROP-19 BatchStageRunner: Amortize Stage 1 -> Stage 2 -> Stage 3 model loads across a shard of prompts.

        Enforces strict stage isolation (`check_stage_released(strict=True)`) between Phase 1, Phase 2, and Phase 3,
        preserving exact VRAM ceilings while reporting both Cold-1st and Warm-steady-state latencies.
        """
        import time

        if not prompt_items:
            return []
        if dry_run or len(prompt_items) == 1:
            return [
                self.run_prompt(
                    prompt=str(it.get("prompt", "")),
                    prompt_id=str(it.get("id", f"sample_{i:02d}")),
                    seed=int(it.get("seed", 42)),
                    num_frames=it.get("num_frames"),
                    output_dir=output_dir,
                    skip_guards=skip_guards,
                    skip_pool_lock=skip_pool_lock,
                    skip_mem_guard=skip_mem_guard,
                    dry_run=dry_run,
                )
                for i, it in enumerate(prompt_items)
            ]

        from minimax_h3_foundry.models.lifecycle_pipeline import release_stage_memory

        out_root = validate_path_under_home(
            Path(output_dir) if output_dir is not None else self.project_root / "outputs" / "deploy" / self.profile.profile_name
        )
        out_root.mkdir(parents=True, exist_ok=True)

        self.check_and_apply_guards(
            require_idle=True,
            skip_pool_lock=(skip_pool_lock or skip_guards),
            skip_mem_guard=skip_mem_guard,
        )

        fps = int(self.profile.inference.get("fps", 24))
        short_edge = int(self.profile.inference.get("short_edge", 768))
        max_pixels = int(self.profile.inference.get("max_pixels", 768 * 1344))
        canvas_mult = int(self.profile.inference.get("canvas_multiple", 32))
        height, width = resolve_canvas_size(16, 9, canvas_mult, short_edge, max_pixels)
        steps = int(self.profile.inference.get("num_inference_steps", 20))
        if str(self.profile.inference.get("schedule_preset", "default")) == "turbo8_6step_tail":
            steps = 6

        pipe = self._build_m3_pipeline(output_dir=out_root)
        ir_mode = str(self.profile.inference.get("context_ir_mode", "none"))
        eff_prompts: list[str] = []
        for idx, it in enumerate(prompt_items):
            p_txt = str(it.get("prompt", ""))
            pid = str(it.get("id", f"sample_{idx:02d}"))
            if ir_mode != "none":
                from minimax_h3_foundry.models.context_ir import H3ContextIRCompiler

                p_txt = H3ContextIRCompiler(
                    mode=ir_mode, cache_path=self.profile.inference.get("context_ir_cache_path")
                ).compile(p_txt, prompt_id=pid)
            eff_prompts.append(p_txt)

        n = len(prompt_items)
        s1_times = [0.0] * n
        s2_times = [0.0] * n
        s3_times = [0.0] * n
        s1_peaks = [0.0] * n
        s2_peaks = [0.0] * n
        s3_peaks = [0.0] * n

        def _reset_peak() -> None:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)
                torch.cuda.reset_peak_memory_stats(self.device_index)

        def _get_peak_gib() -> float:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize(self.device_index)
                return float(torch.cuda.max_memory_allocated(self.device_index)) / (1024.0**3)
            return 0.0

        # Phase 1: Batch Stage-1 encoding (load Qwen3-VL ONCE for entire shard)
        _reset_peak()
        t_s1 = time.perf_counter()
        conds = pipe.encode_conditions_batch(
            eff_prompts,
            backend_cfg={
                **self.profile.model,
                "stage1_offload_text_encoder": True,
            },
        )
        dt_s1_total = time.perf_counter() - t_s1
        pk_s1 = _get_peak_gib()
        # Attribute amortized Stage-1 time per prompt (cold load mostly on prompt 0, tiny forward on rest)
        for i in range(n):
            s1_times[i] = dt_s1_total / float(n)
            s1_peaks[i] = pk_s1
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            check_stage_released(self.device_index, max_allowed_allocated_mib=512.0, strict=True)

        # Phase 2: Batch Stage-2 denoising (load DiT ONCE, unload_after=False across shard!)
        latents_list = []
        meta_per_item = []
        dit_cfg = {
            **self.profile.model,
            "qat_lora_merged": bool(self.profile.acceleration.get("qat_lora_merged", False)),
            "custom_ddmd_lora": bool(self.profile.acceleration.get("custom_ddmd_lora", False)),
            "lora_checkpoint": self.profile.acceleration.get("lora_checkpoint"),
            "fuse_lora_into_quantized": bool(self.profile.acceleration.get("fuse_lora_into_quantized", False)),
        }
        try:
            for idx, (it, cond) in enumerate(zip(prompt_items, conds)):
                req_frames = int(it.get("num_frames") or self.profile.inference.get("num_frames", 124))
                aligned_f = align_num_frames(req_frames, 17, 5)
                aud_lat_f = audio_latent_num_frames(
                    aligned_f,
                    fps=fps,
                    latents_per_second=int(self.profile.inference.get("audio_latents_per_second", 40)),
                )
                seed = int(it.get("seed", 42))
                gen = torch.Generator(device="cpu").manual_seed(seed) if torch is not None else None
                _reset_peak()
                t0 = time.perf_counter()
                lat = pipe.denoise_latents(
                    cond,
                    num_frames=aligned_f,
                    height=height,
                    width=width,
                    num_inference_steps=steps,
                    generator=gen,
                    dit_cfg=dit_cfg,
                    step_cfg={
                        "num_inference_steps": steps,
                        "schedule_preset": str(self.profile.inference.get("schedule_preset", "default")),
                        "num_frames": aligned_f,
                        "seed": seed,
                        "video_shift": float(self.profile.inference.get("video_shift", 12.0)),
                        "audio_shift": float(self.profile.inference.get("audio_shift", 3.0)),
                        "block_swap_blocks": int(self.profile.lifecycle.get("stage2_block_swap_blocks", 0)),
                        "attention_backend": self.profile.acceleration.get("attention_backend", "sdpa"),
                        "sparge_keep_ratio": float(self.profile.acceleration.get("sparge_keep_ratio", 0.45)),
                        "sparge_step0_keep_ratio": float(self.profile.acceleration.get("sparge_step0_keep_ratio", 0.70)),
                        "cache_mode": self.profile.acceleration.get("cache_mode", "none"),
                    },
                    unload_after=False,
                )
                s2_times[idx] = time.perf_counter() - t0
                s2_peaks[idx] = _get_peak_gib()
                latents_list.append(lat)
                meta_per_item.append((aligned_f, aud_lat_f, seed))
        finally:
            if pipe._block_swap_mgr is not None:
                pipe._block_swap_mgr.detach()
                pipe._block_swap_mgr = None
            if hasattr(pipe, "_persistent_logm_cpu_pool"):
                pipe._persistent_logm_cpu_pool.clear()
            conds.clear()
            release_stage_memory(pipe.components, ("transformer",), device=pipe.device)
            gc.collect()
            try:
                from minimax_h3_foundry.models.lifecycle_pipeline import _trim_host_heap

                _trim_host_heap()
            except Exception:
                pass
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
                check_stage_released(self.device_index, max_allowed_allocated_mib=512.0, strict=True)

        # Phase 3: Batch Stage-3 decoding (load VAEs ONCE + PROP-57B async s3_mux_pool + PROP-59C release!)
        from concurrent.futures import ThreadPoolExecutor

        av_outs = []
        mux_futs: list[Any] = []
        s3_mux_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="h3_s3_mux")
        try:
            for idx, (it, lat) in enumerate(zip(prompt_items, latents_list)):
                pid = str(it.get("id", f"sample_{idx:02d}"))
                _reset_peak()
                t0 = time.perf_counter()
                av_out = pipe.decode_av(
                    lat,
                    output_stem=pid,
                    vae_cfg={
                        "output_dir": str(out_root),
                        "sample_id": pid,
                        "tiled_video_vae": bool(self.profile.lifecycle.get("stage3_tiled_video_vae", True)),
                        "audio_vae_dtype": "float32",
                        "fps": fps,
                    },
                    unload_after=False,
                    mux_executor=s3_mux_pool,
                    pending_mux_futures=mux_futs,
                )
                s3_times[idx] = time.perf_counter() - t0
                s3_peaks[idx] = _get_peak_gib()
                av_outs.append(av_out)
                # PROP-59C (Fix 59-2): Release prompt latents immediately after decode (-378 MiB across N=30!)
                latents_list[idx] = None  # type: ignore[call-overload]
            t_drain0 = time.perf_counter()
            while mux_futs:
                mux_futs.pop(0).result()
            if n > 0:
                s3_times[-1] += time.perf_counter() - t_drain0
        finally:
            while mux_futs:
                try:
                    mux_futs.pop(0).result()
                except Exception:
                    pass
            s3_mux_pool.shutdown(wait=True)
            release_stage_memory(pipe.components, ("video_vae", "audio_vae"), device=pipe.device)
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

        from minimax_h3_foundry.utils.telemetry import read_proc_meminfo_mib, read_proc_vmhwm_mib

        results: list[SingleGPURunResult] = []
        hwm_mib = read_proc_vmhwm_mib()
        mem_avail_mib = read_proc_meminfo_mib().get("mem_available_mib", 0.0)
        for idx, (it, av_out, (aligned_f, aud_lat_f, seed)) in enumerate(zip(prompt_items, av_outs, meta_per_item)):
            pid = str(it.get("id", f"sample_{idx:02d}"))
            p_txt = str(it.get("prompt", ""))
            e2e = s1_times[idx] + s2_times[idx] + s3_times[idx]
            rec = TelemetryRecord(
                stage1_vram_peak_mib=round(s1_peaks[idx] * 1024.0, 2),
                stage2_vram_peak_mib=round(s2_peaks[idx] * 1024.0, 2),
                stage3_vram_peak_mib=round(s3_peaks[idx] * 1024.0, 2),
                host_ram_peak_mib=hwm_mib,
                host_ram_available_min_mib=mem_avail_mib,
                e2e_latency_s=round(e2e, 4),
                stage1_latency_s=round(s1_times[idx], 4),
                stage2_latency_s=round(s2_times[idx], 4),
                stage3_latency_s=round(s3_times[idx], 4),
                extra={
                    "stage_batched": True,
                    "shard_size": n,
                    "shard_prompt_index": idx,
                    "is_cold_prompt": idx == 0,
                    "stage1_batch_total_s": round(dt_s1_total, 4),
                },
            )
            rec.compute_derived(
                height=height,
                width=width,
                num_frames=aligned_f,
                fps=fps,
                num_inference_steps=steps,
            )
            v_path = getattr(av_out, "video_path", None)
            a_path = getattr(av_out, "audio_path", None)
            m_path = getattr(av_out, "muxed_mp4_path", None)
            results.append(
                SingleGPURunResult(
                    prompt_id=pid,
                    prompt=p_txt,
                    seed=seed,
                    device_index=self.device_index,
                    profile_name=self.profile.profile_name,
                    video_path=str(v_path) if v_path is not None else None,
                    audio_path=str(a_path) if a_path is not None else None,
                    muxed_mp4_path=str(m_path) if m_path is not None else None,
                    aligned_num_frames=aligned_f,
                    audio_latent_frames=aud_lat_f,
                    telemetry=rec,
                    mem_guard=self.mem_guard_info,
                    status="ok",
                )
            )
        return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MiniMax-H3 Single-GPU Runner (RTX 4090 24GB & 16GB Simulated Profiles)"
    )
    parser.add_argument(
        "--profile",
        type=str,
        default=str(DEFAULT_PROJECT_ROOT / "configs/deploy/rtx4090_24gb_int8.yaml"),
        help="Path to deployment YAML profile (e.g. rtx4090_24gb_int8.yaml or pc_16gb_sim_w4a8.yaml)",
    )
    parser.add_argument("--gpu", type=int, default=0, help="Target CUDA device index")
    parser.add_argument("--prompt", type=str, default="A glass pitcher pours iced tea onto ice cubes.", help="Input prompt")
    parser.add_argument("--prompt-id", type=str, default="cli_01", help="Sample identifier")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--num-frames", type=int, default=None, help="Requested frames (snapped to 17k+5)")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory under /home/chikaitian/")
    parser.add_argument("--skip-guards", action="store_true", help="Skip GPUPool lock (mem guard still enforced for 16gb)")
    parser.add_argument("--dry-run", action="store_true", help="Validate profile, alignment, and telemetry without weights")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = DeployProfileConfig.from_yaml(args.profile)
    runner = SingleGPURunner(cfg, device_index=args.gpu)
    res = runner.run_prompt(
        prompt=args.prompt,
        prompt_id=args.prompt_id,
        seed=args.seed,
        num_frames=args.num_frames,
        output_dir=args.output_dir,
        skip_guards=args.skip_guards,
        dry_run=args.dry_run,
    )
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
