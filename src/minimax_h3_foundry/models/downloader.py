"""Selective ModelScope downloader with zero-copy local_dir staging and symlinks."""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from minimax_h3_foundry.utils.env_guard import (
    DEFAULT_PROJECT_ROOT,
    assert_compliant_env,
    enforce_home_env,
    validate_path_under_home,
)

DEFAULT_MANIFEST_PATH = DEFAULT_PROJECT_ROOT / "configs" / "models_manifest.yaml"

TIER_ALIASES: dict[str, str] = {
    "0": "tier0_minimal",
    "tier0": "tier0_minimal",
    "tier0_minimal": "tier0_minimal",
    "a": "tier_a_ext",
    "a_ext": "tier_a_ext",
    "tier_a": "tier_a_ext",
    "tier_a_ext": "tier_a_ext",
    "b": "tier_b_teacher",
    "tier_b": "tier_b_teacher",
    "tier_b_teacher": "tier_b_teacher",
    "c": "tier_c_extensions",
    "tier_c": "tier_c_extensions",
    "tier_c_extensions": "tier_c_extensions",
}


@dataclass
class VerifiedFile:
    repo_id: str
    rel_path: str
    local_path: Path
    expected_bytes: int | None
    actual_bytes: int
    safetensors_ok: bool | None = None


@dataclass
class DownloadResult:
    tier: str
    models_root: Path
    files: list[VerifiedFile] = field(default_factory=list)
    symlinks: dict[str, Path] = field(default_factory=dict)

    @property
    def total_bytes(self) -> int:
        return sum(f.actual_bytes for f in self.files)


def verify_safetensors_header(path: Path) -> bool:
    """Validate safetensors 8-byte header size and JSON metadata without loading tensor payloads."""
    file_size = path.stat().st_size
    if file_size < 10:
        return False
    with path.open("rb") as fh:
        header_len = struct.unpack("<Q", fh.read(8))[0]
        if header_len == 0 or header_len > min(file_size - 8, 256 * 1024 * 1024):
            return False
        raw_header = fh.read(header_len)
    meta = json.loads(raw_header.decode("utf-8"))
    return isinstance(meta, dict) and len(meta) > 0


class ModelScopeDownloader:
    """Downloads pinned MiniMax-H3 artifacts from ModelScope with zero duplicate storage."""

    def __init__(
        self,
        manifest_path: str | os.PathLike[str] = DEFAULT_MANIFEST_PATH,
        models_root: str | os.PathLike[str] | None = None,
        workers: int = 8,
    ) -> None:
        enforce_home_env(overwrite=False)
        assert_compliant_env(strict=True)

        self.manifest_path = validate_path_under_home(manifest_path, allow_missing=False)
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            self.manifest: dict[str, Any] = yaml.safe_load(fh)

        raw_root = models_root or self.manifest.get("models_root") or (DEFAULT_PROJECT_ROOT / "models")
        self.models_root = validate_path_under_home(raw_root)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(workers))

    def resolve_tier(self, tier: str) -> str:
        key = tier.strip().lower()
        if key not in TIER_ALIASES:
            valid = ", ".join(sorted(set(TIER_ALIASES.values())))
            raise ValueError(f"Unknown download tier {tier!r}; valid tiers: {valid}")
        return TIER_ALIASES[key]

    def _direct_opener(self) -> Any:
        """Build a urllib opener bypassing local proxy env vars for domestic ModelScope CDN only."""
        import urllib.request

        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _download_chunk_range(
        self,
        url: str,
        fd: int,
        start: int,
        end: int,
        retries: int = 4,
    ) -> int:
        import time
        import urllib.request

        opener = self._direct_opener()
        expected_len = end - start + 1
        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": "minimax-h3-foundry/0.2.0",
                        "Range": f"bytes={start}-{end}",
                    },
                )
                with opener.open(req, timeout=90) as resp:
                    if getattr(resp, "status", 200) != 206:
                        raise RuntimeError(f"Expected 206 Partial Content, got {getattr(resp, 'status', None)}")
                    offset = start
                    received = 0
                    while received < expected_len:
                        buf = resp.read(min(1024 * 1024, expected_len - received))
                        if not buf:
                            break
                        os.pwrite(fd, buf, offset)
                        offset += len(buf)
                        received += len(buf)
                    if received != expected_len:
                        raise RuntimeError(f"Short range read: expected {expected_len}, got {received}")
                    return expected_len
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"Failed range {start}-{end} after {retries} retries: {last_err}")

    def _download_via_modelscope_api(
        self,
        repo_id: str,
        rel_path: str,
        target_path: Path,
        expected_bytes: int | None = None,
    ) -> Path:
        """Stream directly from ModelScope repo API with parallel HTTP Range chunking."""
        import concurrent.futures
        import threading
        import time
        import urllib.parse
        import urllib.request

        opener = self._direct_opener()
        encoded_path = urllib.parse.quote(rel_path, safe="/")
        api_url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo?Revision=master&FilePath={encoded_path}"
        part_path = target_path.with_name(f".{target_path.name}.part")
        meta_path = target_path.with_name(f".{target_path.name}.part.meta.json")

        # Probe Range support & final CDN URL
        probe_req = urllib.request.Request(
            api_url,
            headers={"User-Agent": "minimax-h3-foundry/0.2.0", "Range": "bytes=0-0"},
        )
        range_ok = False
        total_bytes = expected_bytes
        cdn_url = api_url
        with opener.open(probe_req, timeout=60) as probe_resp:
            cdn_url = probe_resp.geturl() or api_url
            status = getattr(probe_resp, "status", 200)
            cr = probe_resp.headers.get("Content-Range", "")
            if status == 206 and "/" in cr:
                range_ok = True
                total_str = cr.rsplit("/", 1)[-1]
                if total_str.isdigit():
                    total_bytes = int(total_str)
            else:
                cl = probe_resp.headers.get("Content-Length", "")
                if cl.isdigit():
                    total_bytes = int(cl)

        # Parallel Range mode for files >= 64 MiB
        if range_ok and total_bytes and total_bytes >= 64 * 1024 * 1024 and self.workers > 1:
            chunk_size = 16 * 1024 * 1024
            start_offset = 0
            completed_ranges: set[str] = set()

            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta.get("total_bytes") == total_bytes:
                        start_offset = int(meta.get("start_offset", 0))
                        completed_ranges = set(meta.get("completed", []))
                except Exception:  # noqa: BLE001
                    completed_ranges = set()
            elif part_path.exists():
                existing = part_path.stat().st_size
                if 0 < existing < total_bytes:
                    start_offset = existing

            chunks: list[tuple[int, int]] = []
            pos = start_offset
            while pos < total_bytes:
                end = min(pos + chunk_size - 1, total_bytes - 1)
                key = f"{pos}-{end}"
                if key not in completed_ranges:
                    chunks.append((pos, end))
                pos = end + 1

            fd = os.open(part_path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                os.ftruncate(fd, total_bytes)
                lock = threading.Lock()
                initial_done = start_offset + sum(
                    int(k.split("-")[1]) - int(k.split("-")[0]) + 1 for k in completed_ranges
                )
                done_bytes = initial_done
                last_print = [time.monotonic()]
                completed_since_save = [0]
                t0 = time.monotonic()

                def _save_meta() -> None:
                    meta_tmp = meta_path.with_suffix(".tmp")
                    meta_tmp.write_text(
                        json.dumps(
                            {
                                "total_bytes": total_bytes,
                                "start_offset": start_offset,
                                "completed": sorted(completed_ranges),
                            }
                        ),
                        encoding="utf-8",
                    )
                    os.replace(meta_tmp, meta_path)

                if chunks:
                    print(
                        f"[downloader] {repo_id}/{rel_path}: parallel {self.workers}-stream direct "
                        f"({len(chunks)} chunks, resume_from={done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB)",
                        flush=True,
                    )
                    try:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
                            futs = {
                                pool.submit(self._download_chunk_range, cdn_url, fd, c_start, c_end): (c_start, c_end)
                                for c_start, c_end in chunks
                            }
                            for fut in concurrent.futures.as_completed(futs):
                                c_start, c_end = futs[fut]
                                nbytes = fut.result()
                                with lock:
                                    completed_ranges.add(f"{c_start}-{c_end}")
                                    done_bytes += nbytes
                                    completed_since_save[0] += 1
                                    if completed_since_save[0] >= 4 or done_bytes >= total_bytes:
                                        _save_meta()
                                        completed_since_save[0] = 0
                                    now = time.monotonic()
                                    if now - last_print[0] >= 5.0 or done_bytes >= total_bytes:
                                        last_print[0] = now
                                        elapsed = max(now - t0, 1e-3)
                                        speed = (done_bytes - initial_done) / elapsed / 1e6
                                        pct = 100.0 * done_bytes / total_bytes
                                        print(
                                            f"[downloader] {repo_id}/{rel_path}: {done_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB "
                                            f"({pct:.1f}%, {speed:.1f} MB/s)",
                                            flush=True,
                                        )
                    except BaseException:
                        with lock:
                            _save_meta()
                        raise
            finally:
                os.close(fd)

            if part_path.stat().st_size != total_bytes:
                raise RuntimeError(
                    f"Incomplete parallel download for {rel_path}: {part_path.stat().st_size} != {total_bytes}"
                )
            if meta_path.exists():
                meta_path.unlink()
            os.replace(part_path, target_path)
            return target_path

        # Single-stream fallback (small files or servers without Range support)
        existing = part_path.stat().st_size if part_path.exists() else 0
        headers: dict[str, str] = {"User-Agent": "minimax-h3-foundry/0.2.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

        req = urllib.request.Request(api_url, headers=headers)
        with opener.open(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            mode = "ab" if (existing > 0 and status == 206) else "wb"
            if mode == "wb":
                existing = 0
            total_hdr = resp.headers.get("Content-Length")
            total_stream = existing + int(total_hdr) if total_hdr and total_hdr.isdigit() else total_bytes
            written = existing
            last_report = written
            chunk_read = 8 * 1024 * 1024
            with part_path.open(mode) as out:
                while True:
                    chunk = resp.read(chunk_read)
                    if not chunk:
                        break
                    out.write(chunk)
                    written += len(chunk)
                    if written - last_report >= 256 * 1024 * 1024:
                        last_report = written
                        pct = f" ({100.0 * written / total_stream:.1f}%)" if total_stream else ""
                        print(f"[downloader] {repo_id}/{rel_path}: {written / 1e9:.2f} GB{pct}", flush=True)
        os.replace(part_path, target_path)
        return target_path

    def _download_single_file(
        self,
        repo_id: str,
        rel_path: str,
        local_repo_dir: Path,
        expected_bytes: int | None = None,
    ) -> Path:
        target_path = local_repo_dir / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        # Use parallel Range API streaming for large weights (avoids slow single-stream or cache copies)
        if expected_bytes is not None and expected_bytes >= 64 * 1024 * 1024:
            return self._download_via_modelscope_api(repo_id, rel_path, target_path, expected_bytes=expected_bytes)

        try:
            from modelscope.hub.file_download import model_file_download
        except ImportError:
            return self._download_via_modelscope_api(repo_id, rel_path, target_path, expected_bytes=expected_bytes)

        downloaded = model_file_download(
            model_id=repo_id,
            file_path=rel_path,
            local_dir=str(local_repo_dir),
        )
        dl_path = Path(downloaded)

        # Ensure zero duplicate copies between cache and target_path:
        # If modelscope returned a path outside local_repo_dir, move/symlink cleanly.
        if dl_path.resolve() != target_path.resolve():
            if dl_path.exists() and not target_path.exists():
                os.symlink(dl_path.resolve(), target_path)
        return target_path if target_path.exists() else dl_path

    def _verify_file(self, repo_id: str, rel_path: str, local_path: Path, expected_bytes: int | None) -> VerifiedFile:
        if not local_path.exists():
            raise FileNotFoundError(f"Missing downloaded file: {local_path}")
        actual_bytes = local_path.stat().st_size
        if expected_bytes is not None and actual_bytes != expected_bytes:
            raise ValueError(
                f"Size mismatch for {repo_id}/{rel_path}: expected {expected_bytes} B, got {actual_bytes} B"
            )
        st_ok: bool | None = None
        if local_path.suffix == ".safetensors":
            st_ok = verify_safetensors_header(local_path)
            if not st_ok:
                raise ValueError(f"Invalid safetensors header in {local_path}")
        return VerifiedFile(
            repo_id=repo_id,
            rel_path=rel_path,
            local_path=local_path,
            expected_bytes=expected_bytes,
            actual_bytes=actual_bytes,
            safetensors_ok=st_ok,
        )

    def _refresh_symlinks(self) -> dict[str, Path]:
        links: dict[str, Path] = {}
        symlink_cfg = self.manifest.get("symlinks", {}) or {}
        for link_name, rel_target in symlink_cfg.items():
            target = self.models_root / rel_target
            if not target.exists():
                continue
            ext = target.suffix if target.is_file() else ""
            link_path = self.models_root / f"{link_name}{ext}"
            rel_from_link = os.path.relpath(target, start=link_path.parent)
            if link_path.is_symlink() or link_path.exists():
                if link_path.is_symlink() and os.readlink(link_path) == rel_from_link:
                    links[link_name] = link_path
                    continue
                if link_path.is_symlink():
                    link_path.unlink()
            os.symlink(rel_from_link, link_path)
            links[link_name] = link_path
        return links

    def download_tier(self, tier: str = "tier0_minimal", *, verify_only: bool = False) -> DownloadResult:
        canonical_tier = self.resolve_tier(tier)
        tiers = self.manifest.get("tiers", {})
        if canonical_tier not in tiers:
            raise KeyError(f"Tier {canonical_tier!r} missing from {self.manifest_path}")

        tier_cfg = tiers[canonical_tier]
        result = DownloadResult(tier=canonical_tier, models_root=self.models_root)

        for repo_key, repo_cfg in (tier_cfg.get("repos") or {}).items():
            repo_id = repo_cfg["repo_id"]
            local_subdir = repo_cfg["local_subdir"]
            local_repo_dir = validate_path_under_home(self.models_root / local_subdir)
            local_repo_dir.mkdir(parents=True, exist_ok=True)

            for entry in repo_cfg.get("files", []):
                rel_path = entry["path"]
                expected_bytes = entry.get("size_bytes")
                target_path = local_repo_dir / rel_path

                already_valid = (
                    target_path.exists()
                    and expected_bytes is not None
                    and target_path.stat().st_size == expected_bytes
                )
                if not verify_only and not already_valid:
                    target_path = self._download_single_file(
                        repo_id, rel_path, local_repo_dir, expected_bytes=expected_bytes
                    )

                verified = self._verify_file(repo_id, rel_path, target_path, expected_bytes)
                result.files.append(verified)

        result.symlinks = self._refresh_symlinks()
        return result
