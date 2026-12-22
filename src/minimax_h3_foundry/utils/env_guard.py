"""Runtime environment compliance guard enforcing /home/chikaitian/ storage and domestic mirrors."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

HOME_ROOT = Path("/home/chikaitian")
DEFAULT_PROJECT_ROOT = HOME_ROOT / "project" / "minimax-h3-foundry"

REQUIRED_HOME_ENV_VARS: dict[str, str] = {
    "HOME": "/home/chikaitian",
    "XDG_CACHE_HOME": "/home/chikaitian/.cache",
    "PIP_CACHE_DIR": "/home/chikaitian/.cache/pip",
    "CONDA_ENVS_DIRS": "/home/chikaitian/envs",
    "CONDA_PKGS_DIRS": "/home/chikaitian/.cache/conda/pkgs",
    "MODELSCOPE_CACHE": "/home/chikaitian/.cache/modelscope",
    "HF_HOME": "/home/chikaitian/.cache/huggingface",
    "TORCH_HOME": "/home/chikaitian/.cache/torch",
    "TRITON_CACHE_DIR": "/home/chikaitian/.cache/triton",
    "TORCHINDUCTOR_CACHE_DIR": "/home/chikaitian/.cache/torchinductor",
    "CUDA_CACHE_PATH": "/home/chikaitian/.cache/nv",
    "TMPDIR": "/home/chikaitian/tmp",
    "TEMP": "/home/chikaitian/tmp",
    "TMP": "/home/chikaitian/tmp",
    "PYTEST_DEBUG_TEMPROOT": "/home/chikaitian/tmp/pytest",
    "GIT_CONFIG_GLOBAL": "/home/chikaitian/.gitconfig",
    "GH_CONFIG_DIR": "/home/chikaitian/.config/gh",
}

ALLOWED_DOMESTIC_MIRRORS: dict[str, tuple[str, ...]] = {
    "HF_ENDPOINT": ("https://hf-mirror.com",),
    "PIP_INDEX_URL": (
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.ustc.edu.cn/pypi/simple",
        "https://mirrors.aliyun.com/pypi/simple",
    ),
}


def validate_path_under_home(path: str | os.PathLike[str], *, allow_missing: bool = True) -> Path:
    """Validate that a path resides strictly under /home/chikaitian and never /root or /tmp."""
    raw = Path(os.path.expandvars(str(path))).expanduser()
    resolved = raw.resolve() if (raw.exists() or not allow_missing) else Path(os.path.abspath(raw))
    resolved_str = str(resolved)
    if resolved_str == "/root" or resolved_str.startswith("/root/"):
        raise ValueError(f"Forbidden /root path detected: {resolved_str}")
    if resolved_str == "/tmp" or resolved_str.startswith("/tmp/"):
        raise ValueError(f"Forbidden /tmp path detected: {resolved_str}")
    if resolved != HOME_ROOT and not resolved_str.startswith(f"{HOME_ROOT}/"):
        raise ValueError(f"Path must reside under {HOME_ROOT}: {resolved_str}")
    return resolved


def enforce_home_env(
    *,
    project_root: str | os.PathLike[str] | None = None,
    overwrite: bool = True,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Redirect all caches, temp dirs, git/gh configs, and domestic mirrors under /home/chikaitian."""
    root = Path(project_root) if project_root is not None else DEFAULT_PROJECT_ROOT
    validate_path_under_home(root)

    applied: dict[str, str] = {}
    for var, default_val in REQUIRED_HOME_ENV_VARS.items():
        current = os.environ.get(var)
        target = default_val
        if not overwrite and current:
            try:
                validate_path_under_home(current)
                target = current
            except ValueError:
                target = default_val
        os.environ[var] = target
        applied[var] = target

        if create_dirs and var not in {"HOME", "GIT_CONFIG_GLOBAL"}:
            Path(target).mkdir(parents=True, exist_ok=True)

    # Ensure /home/chikaitian/bin is ahead in PATH for git & gh wrappers
    bin_dir = "/home/chikaitian/bin"
    current_path = os.environ.get("PATH", "")
    path_parts = [p for p in current_path.split(":") if p]
    if bin_dir not in path_parts:
        os.environ["PATH"] = f"{bin_dir}:{current_path}" if current_path else bin_dir

    # Domestic mirrors (never unset Clash proxy settings)
    if overwrite or not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = ALLOWED_DOMESTIC_MIRRORS["HF_ENDPOINT"][0]
    if overwrite or not os.environ.get("PIP_INDEX_URL"):
        os.environ["PIP_INDEX_URL"] = ALLOWED_DOMESTIC_MIRRORS["PIP_INDEX_URL"][0]
    if overwrite or not os.environ.get("PIP_TRUSTED_HOST"):
        os.environ["PIP_TRUSTED_HOST"] = "pypi.tuna.tsinghua.edu.cn"

    applied["HF_ENDPOINT"] = os.environ["HF_ENDPOINT"]
    applied["PIP_INDEX_URL"] = os.environ["PIP_INDEX_URL"]
    applied["PROJECT_ROOT"] = str(root)
    os.environ["PROJECT_ROOT"] = str(root)

    # Force Python stdlib tempfile to use /home/chikaitian/tmp
    tempfile.tempdir = os.environ["TMPDIR"]
    return applied


def assert_compliant_env(*, strict: bool = True) -> dict[str, Any]:
    """Verify environment variables, tempfile.gettempdir(), and domestic mirrors."""
    violations: list[str] = []
    checked: dict[str, str] = {}

    for var, expected_prefix in REQUIRED_HOME_ENV_VARS.items():
        val = os.environ.get(var, "")
        checked[var] = val
        if not val:
            violations.append(f"Missing env var {var} (expected under {expected_prefix})")
            continue
        try:
            validate_path_under_home(val)
        except ValueError as exc:
            violations.append(f"Non-compliant {var}={val}: {exc}")

    tmp_dir = tempfile.gettempdir()
    checked["tempfile.gettempdir()"] = tmp_dir
    try:
        validate_path_under_home(tmp_dir)
    except ValueError as exc:
        violations.append(f"Non-compliant tempfile.gettempdir()={tmp_dir}: {exc}")

    hf_ep = os.environ.get("HF_ENDPOINT", "")
    checked["HF_ENDPOINT"] = hf_ep
    if hf_ep not in ALLOWED_DOMESTIC_MIRRORS["HF_ENDPOINT"]:
        violations.append(
            f"HF_ENDPOINT={hf_ep!r} is not in domestic mirrors {ALLOWED_DOMESTIC_MIRRORS['HF_ENDPOINT']}"
        )

    pip_idx = os.environ.get("PIP_INDEX_URL", "")
    checked["PIP_INDEX_URL"] = pip_idx
    if pip_idx and pip_idx not in ALLOWED_DOMESTIC_MIRRORS["PIP_INDEX_URL"]:
        violations.append(
            f"PIP_INDEX_URL={pip_idx!r} is not in domestic mirrors {ALLOWED_DOMESTIC_MIRRORS['PIP_INDEX_URL']}"
        )

    report: dict[str, Any] = {
        "compliant": len(violations) == 0,
        "violations": violations,
        "checked": checked,
    }
    if strict and violations:
        raise RuntimeError("Environment compliance check failed:\n  - " + "\n  - ".join(violations))
    return report
