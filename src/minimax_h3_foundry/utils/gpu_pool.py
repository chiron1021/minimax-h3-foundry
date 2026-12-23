"""Contention-aware 5-GPU resource pool & topology guard for MiniMax-H3 Foundry.

Implements double-poll nvidia-smi verification (memory.used, memory.free,
utilization.gpu) paired with an fcntl advisory lock under /home/chikaitian/tmp/
so external host jobs (including invisible host PIDs) never trigger silent OOMs.
"""

from __future__ import annotations

import fcntl
import multiprocessing as mp
import os
import re
import subprocess
import time
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from minimax_h3_foundry.utils.env_guard import validate_path_under_home

DEFAULT_IDLE_MAX_MEM_USED_MIB = 1024.0
DEFAULT_IDLE_MAX_UTIL_PCT = 10.0
DEFAULT_LOCK_PATH = Path("/home/chikaitian/tmp/minimax_h3_gpu_pool.lock")


class ContentionError(RuntimeError):
    """Raised when GPUs fail idle or free-VRAM contention checks."""


@dataclass
class GPUStatus:
    """Snapshot of one GPU after double-poll nvidia-smi verification."""

    index: int
    name: str
    memory_total_mib: float
    memory_used_mib: float
    memory_free_mib: float
    utilization_gpu: float
    poll1_used_mib: float = 0.0
    poll2_used_mib: float = 0.0
    poll1_util: float = 0.0
    poll2_util: float = 0.0

    @property
    def is_idle(self) -> bool:
        """True only if both mem_used < 1024 MiB and util < 10% across double-poll."""
        return (
            max(self.memory_used_mib, self.poll1_used_mib, self.poll2_used_mib)
            < DEFAULT_IDLE_MAX_MEM_USED_MIB
            and max(self.utilization_gpu, self.poll1_util, self.poll2_util)
            < DEFAULT_IDLE_MAX_UTIL_PCT
        )

    def satisfies(
        self,
        *,
        require_idle: bool = True,
        min_free_mib: float = 0.0,
        max_used_mib: float = DEFAULT_IDLE_MAX_MEM_USED_MIB,
        max_util_pct: float = DEFAULT_IDLE_MAX_UTIL_PCT,
    ) -> bool:
        if self.memory_free_mib < min_free_mib:
            return False
        if require_idle:
            peak_used = max(self.memory_used_mib, self.poll1_used_mib, self.poll2_used_mib)
            peak_util = max(self.utilization_gpu, self.poll1_util, self.poll2_util)
            if peak_used >= max_used_mib or peak_util >= max_util_pct:
                return False
        return True

    def diagnostic_line(self) -> str:
        state = "IDLE" if self.is_idle else "OCCUPIED/BUSY"
        return (
            f"GPU {self.index} ({self.name}) [{state}]: "
            f"used={self.memory_used_mib:.0f}/{self.memory_total_mib:.0f} MiB, "
            f"free={self.memory_free_mib:.0f} MiB, util={self.utilization_gpu:.0f}% "
            f"(polls used=[{self.poll1_used_mib:.0f}, {self.poll2_used_mib:.0f}], "
            f"util=[{self.poll1_util:.0f}%, {self.poll2_util:.0f}%])"
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["is_idle"] = self.is_idle
        return d


@dataclass
class PoolAllocation:
    """Allocated GPU indices and snapshot diagnostics."""

    gpu_indices: list[int]
    statuses: list[GPUStatus]
    diagnostics: str = ""
    mode: str = "exclusive"
    metadata: dict[str, Any] = field(default_factory=dict)


def _default_smi_query() -> str:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    if proc.returncode != 0:
        raise ContentionError(f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return proc.stdout


def _default_topo_query() -> str:
    cmd = ["nvidia-smi", "topo", "-m"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=15)
    if proc.returncode != 0:
        return ""
    return proc.stdout


def parse_nvidia_smi_csv(raw_csv: str) -> dict[int, dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu` output."""
    parsed: dict[int, dict[str, Any]] = {}
    for line in raw_csv.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        idx = int(parts[0])
        name = parts[1]
        total_mib = float(parts[2])
        used_mib = float(parts[3])
        free_mib = float(parts[4])
        util_str = parts[5].replace("%", "").strip()
        util = float(util_str) if util_str not in {"[N/A]", "N/A", ""} else 0.0
        parsed[idx] = {
            "index": idx,
            "name": name,
            "memory_total_mib": total_mib,
            "memory_used_mib": used_mib,
            "memory_free_mib": free_mib,
            "utilization_gpu": util,
        }
    return parsed


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def parse_nvidia_smi_topo(raw_topo: str) -> dict[tuple[int, int], str]:
    """Parse `nvidia-smi topo -m` matrix into {(gpu_a, gpu_b): link_type}, stripping ANSI escapes."""
    links: dict[tuple[int, int], str] = {}
    if not raw_topo.strip():
        return links
    lines = raw_topo.splitlines()
    header_gpus: list[int] = []
    for line in lines:
        cleaned = _ANSI_ESCAPE_RE.sub("", line).strip()
        if not cleaned:
            continue
        if cleaned.startswith("GPU") and not header_gpus:
            tokens = cleaned.split()
            for tok in tokens:
                if tok.startswith("GPU") and tok[3:].isdigit():
                    header_gpus.append(int(tok[3:]))
            continue
        if cleaned.startswith("GPU"):
            tokens = cleaned.split()
            row_tok = tokens[0]
            if not row_tok[3:].isdigit():
                continue
            row_idx = int(row_tok[3:])
            for col_pos, col_idx in enumerate(header_gpus):
                tok_idx = col_pos + 1
                if tok_idx < len(tokens):
                    links[(row_idx, col_idx)] = tokens[tok_idx]
    return links


def format_diagnostics(statuses: Sequence[GPUStatus]) -> str:
    if not statuses:
        return "No GPUs detected by nvidia-smi."
    return "\n".join(s.diagnostic_line() for s in statuses)


class GPUPool:
    """Contention-aware GPU pool with double-poll nvidia-smi and fcntl locking."""

    def __init__(
        self,
        *,
        lock_path: Path | str | None = None,
        poll_interval_s: float = 0.5,
        max_used_mib: float = DEFAULT_IDLE_MAX_MEM_USED_MIB,
        max_util_pct: float = DEFAULT_IDLE_MAX_UTIL_PCT,
        smi_query_fn: Callable[[], str] | None = None,
        topo_query_fn: Callable[[], str] | None = None,
    ) -> None:
        raw_lock = Path(lock_path) if lock_path is not None else Path(
            os.environ.get("TMPDIR", "/home/chikaitian/tmp")
        ) / "minimax_h3_gpu_pool.lock"
        self.lock_path = validate_path_under_home(raw_lock)
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.poll_interval_s = float(poll_interval_s)
        self.max_used_mib = float(max_used_mib)
        self.max_util_pct = float(max_util_pct)
        self._smi_query_fn = smi_query_fn or _default_smi_query
        self._topo_query_fn = topo_query_fn or _default_topo_query

    @contextmanager
    def _file_lock(self, timeout_s: float = 30.0) -> Iterator[None]:
        """Advisory exclusive fcntl lock stored strictly under /home/chikaitian/."""
        fh = open(self.lock_path, "a+", encoding="utf-8")
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        acquired = False
        try:
            while True:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = True
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise ContentionError(
                            f"Timed out waiting for GPUPool fcntl lock at {self.lock_path}"
                        )
                    time.sleep(0.05)
            yield
        finally:
            if acquired:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            fh.close()

    def probe_gpus(self, double_poll: bool = True) -> list[GPUStatus]:
        """Query nvidia-smi twice (separated by poll_interval_s) to catch transient spikes."""
        p1 = parse_nvidia_smi_csv(self._smi_query_fn())
        if double_poll:
            if self.poll_interval_s > 0:
                time.sleep(self.poll_interval_s)
            p2 = parse_nvidia_smi_csv(self._smi_query_fn())
        else:
            p2 = p1

        statuses: list[GPUStatus] = []
        for idx in sorted(p1.keys()):
            d1 = p1[idx]
            d2 = p2.get(idx, d1)
            worst_used = max(d1["memory_used_mib"], d2["memory_used_mib"])
            worst_free = min(d1["memory_free_mib"], d2["memory_free_mib"])
            worst_util = max(d1["utilization_gpu"], d2["utilization_gpu"])
            statuses.append(
                GPUStatus(
                    index=idx,
                    name=d2["name"],
                    memory_total_mib=d2["memory_total_mib"],
                    memory_used_mib=worst_used,
                    memory_free_mib=worst_free,
                    utilization_gpu=worst_util,
                    poll1_used_mib=d1["memory_used_mib"],
                    poll2_used_mib=d2["memory_used_mib"],
                    poll1_util=d1["utilization_gpu"],
                    poll2_util=d2["utilization_gpu"],
                )
            )
        return statuses

    def probe_topology(self) -> dict[tuple[int, int], str]:
        return parse_nvidia_smi_topo(self._topo_query_fn())

    def find_pix_pairs(self, candidate_gpus: Sequence[int] | None = None) -> list[tuple[int, int]]:
        """Return GPU pairs connected over PIX (same PCIe switch / same NUMA socket)."""
        topo = self.probe_topology()
        pairs: list[tuple[int, int]] = []
        allowed = set(candidate_gpus) if candidate_gpus is not None else None
        for (a, b), link in sorted(topo.items()):
            if a >= b:
                continue
            if allowed is not None and (a not in allowed or b not in allowed):
                continue
            if link == "PIX":
                pairs.append((a, b))
        return pairs

    def acquire_gpus(
        self,
        *,
        candidate_gpus: Sequence[int] | None = None,
        count: int | None = None,
        min_count: int = 1,
        require_idle: bool = True,
        min_free_mib: float = 0.0,
        wait_timeout_s: float = 0.0,
        poll_sleep_s: float = 5.0,
        double_poll: bool = True,
    ) -> PoolAllocation:
        """Select eligible GPUs under fcntl lock, failing cleanly with per-GPU diagnostics on contention."""
        deadline = time.monotonic() + max(0.0, float(wait_timeout_s))
        while True:
            with self._file_lock():
                statuses = self.probe_gpus(double_poll=double_poll)
                cand_set = set(candidate_gpus) if candidate_gpus is not None else None
                filtered = [s for s in statuses if cand_set is None or s.index in cand_set]
                eligible = [
                    s
                    for s in filtered
                    if s.satisfies(
                        require_idle=require_idle,
                        min_free_mib=min_free_mib,
                        max_used_mib=self.max_used_mib,
                        max_util_pct=self.max_util_pct,
                    )
                ]
                if count is not None:
                    enough = len(eligible) >= count
                    selected = eligible[:count] if enough else []
                else:
                    enough = len(eligible) >= min_count
                    selected = eligible

                if enough and selected:
                    return PoolAllocation(
                        gpu_indices=[s.index for s in selected],
                        statuses=statuses,
                        diagnostics=format_diagnostics(statuses),
                        mode="idle_exclusive" if require_idle else "free_vram_guarded",
                    )

            if time.monotonic() >= deadline:
                diag = format_diagnostics(statuses)
                need_desc = f"count={count}" if count is not None else f"min_count={min_count}"
                raise ContentionError(
                    f"GPU contention/availability check failed ({need_desc}, "
                    f"require_idle={require_idle}, min_free_mib={min_free_mib:.0f} MiB, "
                    f"idle_thresh=(used<{self.max_used_mib:.0f} MiB, util<{self.max_util_pct:.0f}%)):\n{diag}"
                )
            time.sleep(min(poll_sleep_s, max(0.1, deadline - time.monotonic())))

    def acquire_all_idle(
        self,
        *,
        candidate_gpus: Sequence[int] | None = None,
        min_free_mib: float = 0.0,
        wait_timeout_s: float = 0.0,
    ) -> PoolAllocation:
        """Acquire all currently idle GPUs (saturates all 5x RTX 4090s when idle)."""
        return self.acquire_gpus(
            candidate_gpus=candidate_gpus,
            count=None,
            min_count=1,
            require_idle=True,
            min_free_mib=min_free_mib,
            wait_timeout_s=wait_timeout_s,
        )

    def run_parallel_workers(
        self,
        tasks: Sequence[Any],
        worker_fn: Callable[[int, list[Any]], Any],
        *,
        candidate_gpus: Sequence[int] | None = None,
        min_free_mib: float = 0.0,
        require_idle: bool = True,
        wait_timeout_s: float = 0.0,
        use_processes: bool = True,
    ) -> list[Any]:
        """Distribute tasks round-robin across all eligible GPUs concurrently."""
        if not tasks:
            return []
        alloc = self.acquire_gpus(
            candidate_gpus=candidate_gpus,
            count=None,
            min_count=1,
            require_idle=require_idle,
            min_free_mib=min_free_mib,
            wait_timeout_s=wait_timeout_s,
        )
        gpus = alloc.gpu_indices
        n_workers = min(len(gpus), len(tasks))
        active_gpus = gpus[:n_workers]
        shards: list[list[Any]] = [[] for _ in range(n_workers)]
        for i, item in enumerate(tasks):
            shards[i % n_workers].append(item)

        if not use_processes or n_workers == 1:
            return [worker_fn(active_gpus[i], shards[i]) for i in range(n_workers)]

        ctx = mp.get_context("spawn")
        results: list[Any] = [None] * n_workers
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            fut_to_slot: dict[Future[Any], int] = {}
            for slot, (gpu_id, shard) in enumerate(zip(active_gpus, shards)):
                fut = pool.submit(worker_fn, gpu_id, shard)
                fut_to_slot[fut] = slot
            for fut in as_completed(fut_to_slot):
                slot = fut_to_slot[fut]
                results[slot] = fut.result()
        return results
