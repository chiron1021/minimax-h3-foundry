"""Contract & regression tests for environment compliance, path guards, and domestic mirrors."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

from minimax_h3_foundry.utils.env_guard import (
    ALLOWED_DOMESTIC_MIRRORS,
    DEFAULT_PROJECT_ROOT,
    HOME_ROOT,
    REQUIRED_HOME_ENV_VARS,
    assert_compliant_env,
    enforce_home_env,
    validate_path_under_home,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_SETUP_SH = PROJECT_ROOT / "configs" / "env_setup.sh"
MANIFEST_YAML = PROJECT_ROOT / "configs" / "models_manifest.yaml"
GITIGNORE_PATH = PROJECT_ROOT / ".gitignore"


@pytest.mark.parametrize(
    "bad_path",
    [
        "/root",
        "/root/.cache",
        "/root/.cache/huggingface",
        "/tmp",
        "/tmp/minimax_test",
        "/var/tmp/something",
        "/etc/passwd",
    ],
)
def test_validate_path_rejects_root_tmp_and_outside_home(bad_path: str) -> None:
    with pytest.raises(ValueError):
        validate_path_under_home(bad_path)


@pytest.mark.parametrize(
    "good_path",
    [
        "/home/chikaitian",
        "/home/chikaitian/.cache/triton",
        "/home/chikaitian/.cache/torchinductor",
        "/home/chikaitian/.cache/nv",
        "/home/chikaitian/tmp",
        "/home/chikaitian/tmp/pytest",
        "/home/chikaitian/project/minimax-h3-foundry/models",
    ],
)
def test_validate_path_accepts_home_subpaths(good_path: str) -> None:
    resolved = validate_path_under_home(good_path)
    assert str(resolved) == "/home/chikaitian" or str(resolved).startswith("/home/chikaitian/")


def test_required_cache_and_temp_vars_covered() -> None:
    expected_vars = {
        "HOME",
        "XDG_CACHE_HOME",
        "PIP_CACHE_DIR",
        "CONDA_ENVS_DIRS",
        "CONDA_PKGS_DIRS",
        "MODELSCOPE_CACHE",
        "HF_HOME",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TMPDIR",
        "TEMP",
        "TMP",
        "PYTEST_DEBUG_TEMPROOT",
        "GIT_CONFIG_GLOBAL",
        "GH_CONFIG_DIR",
    }
    assert expected_vars.issubset(REQUIRED_HOME_ENV_VARS.keys())
    for var, default_val in REQUIRED_HOME_ENV_VARS.items():
        assert default_val.startswith(str(HOME_ROOT)), f"{var}={default_val} outside {HOME_ROOT}"


def test_enforce_home_env_overrides_poisoned_root_and_tmp(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_tempdir = tempfile.tempdir
    try:
        for var in REQUIRED_HOME_ENV_VARS:
            monkeypatch.setenv(var, f"/root/poison/{var}" if hash(var) % 2 == 0 else f"/tmp/poison/{var}")
        monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
        monkeypatch.setenv("PIP_INDEX_URL", "https://pypi.org/simple")

        applied = enforce_home_env(project_root=PROJECT_ROOT, overwrite=True, create_dirs=False)
        report = assert_compliant_env(strict=True)

        assert report["compliant"] is True
        assert report["violations"] == []
        assert tempfile.gettempdir().startswith("/home/chikaitian/")
        assert applied["HF_ENDPOINT"] == "https://hf-mirror.com"
        assert applied["PIP_INDEX_URL"] in ALLOWED_DOMESTIC_MIRRORS["PIP_INDEX_URL"]
        assert "/home/chikaitian/bin" in os.environ["PATH"].split(":")
    finally:
        tempfile.tempdir = saved_tempdir


def test_enforce_home_env_overwrite_false_still_repairs_bad_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_tempdir = tempfile.tempdir
    try:
        monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/bad_triton")
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/root/.cache/inductor")
        monkeypatch.setenv("CUDA_CACHE_PATH", "/tmp/bad_nv")
        monkeypatch.setenv("PYTEST_DEBUG_TEMPROOT", "/tmp/bad_pytest")
        monkeypatch.setenv("TMPDIR", "/tmp")
        monkeypatch.setenv("TEMP", "/tmp")
        monkeypatch.setenv("TMP", "/tmp")

        enforce_home_env(project_root=PROJECT_ROOT, overwrite=False, create_dirs=False)

        for var in (
            "TRITON_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "CUDA_CACHE_PATH",
            "PYTEST_DEBUG_TEMPROOT",
            "TMPDIR",
            "TEMP",
            "TMP",
        ):
            assert os.environ[var].startswith("/home/chikaitian/"), f"{var} was not repaired: {os.environ[var]}"
    finally:
        tempfile.tempdir = saved_tempdir


def test_assert_compliant_env_detects_non_domestic_mirror_and_tmp(monkeypatch: pytest.MonkeyPatch) -> None:
    saved_tempdir = tempfile.tempdir
    try:
        enforce_home_env(project_root=PROJECT_ROOT, overwrite=True, create_dirs=False)
        monkeypatch.setenv("HF_ENDPOINT", "https://huggingface.co")
        monkeypatch.setenv("TRITON_CACHE_DIR", "/root/.triton")

        report = assert_compliant_env(strict=False)
        assert report["compliant"] is False
        assert any("TRITON_CACHE_DIR" in v for v in report["violations"])
        assert any("HF_ENDPOINT" in v for v in report["violations"])

        with pytest.raises(RuntimeError):
            assert_compliant_env(strict=True)
    finally:
        tempfile.tempdir = saved_tempdir


def test_env_setup_sh_exports_all_required_paths_and_keeps_proxy() -> None:
    assert ENV_SETUP_SH.is_file()
    text = ENV_SETUP_SH.read_text(encoding="utf-8")

    # Never disable Clash proxy globally
    assert "unset http_proxy" not in text.lower()
    assert "unset https_proxy" not in text.lower()
    assert "unset all_proxy" not in text.lower()

    # Domestic mirrors
    assert "https://hf-mirror.com" in text
    assert "pypi.tuna.tsinghua.edu.cn" in text

    # Source configs/env_setup.sh in an isolated bash subprocess and verify env vars
    cmd = (
        f"set -e; source {str(ENV_SETUP_SH)!r}; "
        "python3 -c 'import os; "
        "keys = [\"HOME\",\"XDG_CACHE_HOME\",\"PIP_CACHE_DIR\",\"CONDA_ENVS_DIRS\","
        "\"CONDA_PKGS_DIRS\",\"MODELSCOPE_CACHE\",\"HF_HOME\",\"TORCH_HOME\","
        "\"TRITON_CACHE_DIR\",\"TORCHINDUCTOR_CACHE_DIR\",\"CUDA_CACHE_PATH\","
        "\"TMPDIR\",\"TEMP\",\"TMP\",\"PYTEST_DEBUG_TEMPROOT\","
        "\"GIT_CONFIG_GLOBAL\",\"GH_CONFIG_DIR\",\"HF_ENDPOINT\",\"PIP_INDEX_URL\"]; "
        "print(\"|\".join(f\"{k}={os.environ.get(k, str())}\" for k in keys))'"
    )
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
    kv = dict(item.split("=", 1) for item in proc.stdout.strip().split("|"))

    for var in REQUIRED_HOME_ENV_VARS:
        assert kv[var].startswith("/home/chikaitian"), f"{var}={kv[var]} from env_setup.sh"
    assert kv["HF_ENDPOINT"] == "https://hf-mirror.com"
    assert "tuna.tsinghua.edu.cn" in kv["PIP_INDEX_URL"]


def test_manifest_and_gitignore_compliance() -> None:
    manifest = yaml.safe_load(MANIFEST_YAML.read_text(encoding="utf-8"))
    assert manifest["source_priority"][0] == "modelscope"
    assert "hf-mirror" in manifest["source_priority"]
    assert str(manifest["models_root"]).startswith(str(DEFAULT_PROJECT_ROOT))

    gitignore = GITIGNORE_PATH.read_text(encoding="utf-8")
    for pattern in ("models/", "*.safetensors", "*.gguf", "*.pt", "*.mp4", "*.wav", "logs/", "outputs/", "caches/"):
        assert pattern in gitignore, f"Missing {pattern!r} in .gitignore"
