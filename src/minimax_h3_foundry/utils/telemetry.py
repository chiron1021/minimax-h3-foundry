"""System, VRAM, Host RAM, PCIe offload, and latency telemetry for MiniMax-H3 Foundry."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only / minimal fallback
    torch = None  # type: ignore[assignment]


MIB = 1024 * 1024


def read_proc_vmhwm_mib() -> float:
    """Read current process peak RSS (VmHWM) from /proc/self/status in MiB."""
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return 0.0
    try:
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = float(parts[1])
                    return round(kb / 1024.0, 2)
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
                # fallback only if VmHWM absent
                fallback_mib = round(rss_kb / 1024.0, 2)
    except OSError:
        return 0.0
    return locals().get("fallback_mib", 0.0)


def read_proc_meminfo_mib() -> dict[str, float]:
    """Read MemTotal and MemAvailable from /proc/meminfo in MiB."""
    meminfo_path = Path("/proc/meminfo")
    out = {"mem_total_mib": 0.0, "mem_available_mib": 0.0}
    if not meminfo_path.exists():
        return out
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                out["mem_total_mib"] = round(float(line.split()[1]) / 1024.0, 2)
            elif line.startswith("MemAvailable:"):
                out["mem_available_mib"] = round(float(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return out


def get_cuda_vram_stats_mib(device_index: int = 0) -> dict[str, float]:
    """Query PyTorch CUDA memory stats in MiB, safely returning zeros when CUDA is unavailable or uninitialized."""
    zero_stats = {
        "allocated_mib": 0.0,
        "reserved_mib": 0.0,
        "max_allocated_mib": 0.0,
        "max_reserved_mib": 0.0,
        "free_mib": 0.0,
        "total_mib": 0.0,
    }
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return zero_stats
    if not (0 <= int(device_index) < torch.cuda.device_count()):
        return zero_stats
    try:
        dev = torch.device(f"cuda:{device_index}")
        free_b, total_b = torch.cuda.mem_get_info(dev)
        return {
            "allocated_mib": round(torch.cuda.memory_allocated(dev) / MIB, 2),
            "reserved_mib": round(torch.cuda.memory_reserved(dev) / MIB, 2),
            "max_allocated_mib": round(torch.cuda.max_memory_allocated(dev) / MIB, 2),
            "max_reserved_mib": round(torch.cuda.max_memory_reserved(dev) / MIB, 2),
            "free_mib": round(free_b / MIB, 2),
            "total_mib": round(total_b / MIB, 2),
        }
    except RuntimeError:
        return zero_stats


def reset_cuda_peak_stats(device_indices: list[int] | None = None) -> None:
    """Reset CUDA peak memory trackers on initialized CUDA devices."""
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    n_devs = torch.cuda.device_count()
    indices = device_indices if device_indices is not None else list(range(n_devs))
    for idx in indices:
        if 0 <= idx < n_devs:
            try:
                torch.cuda.reset_peak_memory_stats(idx)
            except RuntimeError:
                # PyTorch 2.9+ raises Invalid device argument if device `idx` has no initialized allocator yet
                continue


def check_stage_released(
    device_index: int = 0,
    max_allowed_allocated_mib: float = 512.0,
    strict: bool = False,
) -> dict[str, Any]:
    """Verify VRAM was released between Stage 1->2 or Stage 2->3 (<512 MiB allocated)."""
    stats = get_cuda_vram_stats_mib(device_index)
    released = stats["allocated_mib"] <= max_allowed_allocated_mib
    result = {
        "device_index": device_index,
        "allocated_mib": stats["allocated_mib"],
        "max_allowed_allocated_mib": max_allowed_allocated_mib,
        "released": released,
    }
    if strict and not released:
        raise RuntimeError(
            f"Stage VRAM release check failed on cuda:{device_index}: "
            f"allocated={stats['allocated_mib']:.1f} MiB > limit={max_allowed_allocated_mib:.1f} MiB"
        )
    return result


@dataclass
class TelemetryRecord:
    """Canonical efficiency & resource telemetry schema required by SPEC §6.1."""

    stage1_vram_peak_mib: float = 0.0
    stage2_vram_peak_mib: float = 0.0
    stage3_vram_peak_mib: float = 0.0
    host_ram_peak_mib: float = 0.0
    host_ram_available_min_mib: float = 0.0
    ttff_s: float = 0.0
    dit_s_per_nfe: float = 0.0
    e2e_latency_s: float = 0.0
    throughput_mp_s_per_min: float = 0.0
    pcie_offload_ms: float = 0.0

    # Breakdown timings and extra context
    stage1_latency_s: float = 0.0
    stage2_latency_s: float = 0.0
    stage3_latency_s: float = 0.0
    num_inference_steps: int = 0
    num_frames: int = 0
    height: int = 0
    width: int = 0
    fps: int = 24
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def overall_vram_peak_mib(self) -> float:
        return max(
            self.stage1_vram_peak_mib,
            self.stage2_vram_peak_mib,
            self.stage3_vram_peak_mib,
        )

    def compute_derived(
        self,
        *,
        height: int | None = None,
        width: int | None = None,
        num_frames: int | None = None,
        fps: int | None = None,
        num_inference_steps: int | None = None,
    ) -> None:
        h = height if height is not None else self.height
        w = width if width is not None else self.width
        nf = num_frames if num_frames is not None else self.num_frames
        f = fps if fps is not None else self.fps
        steps = num_inference_steps if num_inference_steps is not None else self.num_inference_steps

        self.height, self.width, self.num_frames, self.fps, self.num_inference_steps = h, w, nf, f, steps
        if steps > 0 and self.stage2_latency_s > 0:
            self.dit_s_per_nfe = round(self.stage2_latency_s / float(steps), 4)
        if self.e2e_latency_s <= 0:
            self.e2e_latency_s = round(self.stage1_latency_s + self.stage2_latency_s + self.stage3_latency_s, 4)
        if self.ttff_s <= 0 and self.e2e_latency_s > 0:
            self.ttff_s = round(self.e2e_latency_s, 4)
        if self.e2e_latency_s > 0 and h > 0 and w > 0 and nf > 0 and f > 0:
            duration_s = float(nf) / float(f)
            mp_seconds = (float(h * w) / 1e6) * duration_s
            self.throughput_mp_s_per_min = round(mp_seconds / (self.e2e_latency_s / 60.0), 4)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["overall_vram_peak_mib"] = round(self.overall_vram_peak_mib, 2)
        return d


class TelemetryTracker:
    """Tracks per-stage VRAM peaks, host RAM VmHWM, PCIe offload time, and latency."""

    def __init__(self, device_indices: list[int] | None = None) -> None:
        self.device_indices = device_indices if device_indices is not None else [0]
        self.record = TelemetryRecord()
        self._run_start_t: float | None = None
        self._sample_host_ram()

    def _sample_host_ram(self) -> None:
        hwm = read_proc_vmhwm_mib()
        if hwm > self.record.host_ram_peak_mib:
            self.record.host_ram_peak_mib = hwm
        meminfo = read_proc_meminfo_mib()
        avail = meminfo.get("mem_available_mib", 0.0)
        if avail > 0.0:
            if self.record.host_ram_available_min_mib <= 0.0:
                self.record.host_ram_available_min_mib = avail
            else:
                self.record.host_ram_available_min_mib = min(self.record.host_ram_available_min_mib, avail)

    def _max_vram_peak_across_devices(self) -> float:
        peak = 0.0
        for idx in self.device_indices:
            st = get_cuda_vram_stats_mib(idx)
            peak = max(peak, st["max_allocated_mib"])
        return round(peak, 2)

    def begin_run(self) -> None:
        self._run_start_t = time.perf_counter()
        reset_cuda_peak_stats(self.device_indices)
        self._sample_host_ram()

    def end_run(
        self,
        *,
        height: int = 0,
        width: int = 0,
        num_frames: int = 0,
        fps: int = 24,
        num_inference_steps: int = 0,
    ) -> TelemetryRecord:
        if self._run_start_t is not None:
            self.record.e2e_latency_s = round(time.perf_counter() - self._run_start_t, 4)
        self._sample_host_ram()
        self.record.compute_derived(
            height=height,
            width=width,
            num_frames=num_frames,
            fps=fps,
            num_inference_steps=num_inference_steps,
        )
        return self.record

    def add_pcie_offload_ms(self, duration_ms: float) -> None:
        self.record.pcie_offload_ms = round(self.record.pcie_offload_ms + max(0.0, float(duration_ms)), 3)

    @contextmanager
    def measure_pcie_offload(self) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add_pcie_offload_ms((time.perf_counter() - t0) * 1000.0)

    @contextmanager
    def track_stage(self, stage: int) -> Iterator[None]:
        """Context manager for stage in {1, 2, 3} capturing peak VRAM and stage latency."""
        if stage not in (1, 2, 3):
            raise ValueError(f"stage must be 1, 2, or 3, got {stage}")
        reset_cuda_peak_stats(self.device_indices)
        if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
            n_devs = torch.cuda.device_count()
            for idx in self.device_indices:
                if 0 <= idx < n_devs:
                    try:
                        torch.cuda.synchronize(idx)
                    except RuntimeError:
                        continue
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
                n_devs = torch.cuda.device_count()
                for idx in self.device_indices:
                    if 0 <= idx < n_devs:
                        try:
                            torch.cuda.synchronize(idx)
                        except RuntimeError:
                            continue
            dt = round(time.perf_counter() - t0, 4)
            peak_mib = self._max_vram_peak_across_devices()
            self._sample_host_ram()
            if stage == 1:
                self.record.stage1_latency_s = dt
                self.record.stage1_vram_peak_mib = max(self.record.stage1_vram_peak_mib, peak_mib)
            elif stage == 2:
                self.record.stage2_latency_s = dt
                self.record.stage2_vram_peak_mib = max(self.record.stage2_vram_peak_mib, peak_mib)
            else:
                self.record.stage3_latency_s = dt
                self.record.stage3_vram_peak_mib = max(self.record.stage3_vram_peak_mib, peak_mib)
                if self.record.ttff_s <= 0 and self._run_start_t is not None:
                    self.record.ttff_s = round(time.perf_counter() - self._run_start_t, 4)


def aggregate_telemetry_records(records: list[TelemetryRecord | dict[str, Any]]) -> dict[str, float]:
    """Compute mean/max aggregates across a list of TelemetryRecord objects or dicts."""
    if not records:
        return {}
    dicts = [r.to_dict() if isinstance(r, TelemetryRecord) else dict(r) for r in records]
    peak_keys = [
        "stage1_vram_peak_mib",
        "stage2_vram_peak_mib",
        "stage3_vram_peak_mib",
        "host_ram_peak_mib",
        "overall_vram_peak_mib",
    ]
    mean_keys = [
        "ttff_s",
        "dit_s_per_nfe",
        "e2e_latency_s",
        "throughput_mp_s_per_min",
        "pcie_offload_ms",
        "stage1_latency_s",
        "stage2_latency_s",
        "stage3_latency_s",
    ]
    summary: dict[str, float] = {}
    for k in peak_keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        if vals:
            summary[k] = round(max(vals), 2)
    for k in mean_keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        if vals:
            summary[k] = round(sum(vals) / len(vals), 4)

    # PROP-19 Fix 19-3: Separate Cold-1st vs Warm-steady-state latency when stage_batched is used
    cold_e2e = [
        float(d["e2e_latency_s"])
        for d in dicts
        if isinstance(d.get("extra"), dict) and d["extra"].get("stage_batched") and d["extra"].get("is_cold_prompt")
    ]
    warm_e2e = [
        float(d["e2e_latency_s"])
        for d in dicts
        if isinstance(d.get("extra"), dict) and d["extra"].get("stage_batched") and not d["extra"].get("is_cold_prompt")
    ]
    if cold_e2e:
        summary["cold_e2e_s"] = round(sum(cold_e2e) / len(cold_e2e), 4)
        summary["batch_amortized_e2e_s"] = summary.get("e2e_latency_s", 0.0)
    if warm_e2e:
        summary["warm_steady_e2e_s"] = round(sum(warm_e2e) / len(warm_e2e), 4)
    return summary
