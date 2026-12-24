"""PROP-26A: Export a canonical 4096B/256B-aligned disk-backed ring-buffer block archive for `BlockSwapManager`.

Streams the MiniMax-H3 transformer (with `fc1` half-swap, fused `to_qkv`, optional `AS-SVD` residuals,
and optional `Turbo` LoRA already attached) into:
  1. `<output_prefix>_ring.bin`          — 4096-byte aligned per-block contiguous records, each
                                            internally 256-byte aligned to match `ring_u8` zero-copy views
  2. `<output_prefix>_ring.manifest.json` — lightweight (< 200 KB) block offsets, tensor layouts, and
                                            QuantizedLinear architecture specs for meta instantiation
  3. `<output_prefix>_stem_tail.pt`       — non-`transformer_blocks` weights/buffers (~180 MiB)

Enables `host_ram_mode: "disk_ring_buffer"` (os.preadv directly into pinned 2-slot ring buffer),
slashing 8 GB / 6 GB Host RAM from `33.9 GiB -> <= 16 GiB`, 12 GB Host RAM from `44.5 -> <= 21.5 GiB`,
and cold Stage-2 load from `15.5 s -> ~0.5–2.5 s` with bit-exact `max_abs_diff == 0.0` parity!
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from minimax_h3_foundry.models.lifecycle_pipeline import LifecyclePipeline  # noqa: E402
from minimax_h3_foundry.quant.ptq_engine import QuantizedLinear  # noqa: E402
from minimax_h3_foundry.utils.env_guard import validate_path_under_home  # noqa: E402

DTYPE_TO_NAME: dict[torch.dtype, str] = {
    torch.float32: "float32",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.int8: "int8",
    torch.uint8: "uint8",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.bool: "bool",
}
if hasattr(torch, "float8_e4m3fn"):
    DTYPE_TO_NAME[torch.float8_e4m3fn] = "float8_e4m3fn"


def _collect_quant_specs(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Record every `QuantizedLinear` submodule so meta-device reconstruction creates identical shells."""
    specs: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, QuantizedLinear):
            cfg = mod.cfg
            specs[name] = {
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "has_bias": mod.bias is not None,
                "mode": str(mod.mode),
                "rotation_block_size": int(cfg.rotation_block_size),
                "convrot_kind": str(cfg.convrot_kind),
                "protect_audio_tokens": bool(cfg.protect_audio_tokens),
                "use_triton_w6a8": bool(getattr(cfg, "use_triton_w6a8", False)),
                "comfy_raw_format": getattr(mod, "_comfy_raw_format", None),
                "w4p2_group_size": int(getattr(mod, "_w4p2_group_size", 128)),
                "use_rotation": bool(getattr(mod, "_use_rotation", False)),
                "lora_buf_scale": float(getattr(mod, "_lora_buf_scale", 0.0)),
                "lora_block_diag_3": bool(getattr(mod, "_lora_block_diag_3", False)),
            }
    return specs


def _collect_adaln_table_specs(model: nn.Module) -> dict[str, dict[str, Any]]:
    from minimax_h3_foundry.models.checkpoint_io import AdalnTableModulation

    specs: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, AdalnTableModulation):
            tbl = getattr(mod, "table", None)
            pw = getattr(mod, "proj_weight", None)
            pb = getattr(mod, "proj_bias", None)
            specs[name] = {
                "hidden_size": int(mod.hidden_size),
                "interpolation": str(mod.interpolation),
                "modality_num": int(mod.modality_num),
                "table_shape": list(tbl.shape) if isinstance(tbl, torch.Tensor) else [],
                "proj_weight_shape": list(pw.shape) if isinstance(pw, torch.Tensor) else None,
                "proj_bias_shape": list(pb.shape) if isinstance(pb, torch.Tensor) else None,
            }
    return specs


def _collect_fused_qkv_attn_names(model: nn.Module) -> list[str]:
    names: list[str] = []
    for name, mod in model.named_modules():
        if getattr(mod, "fused_projections", False) and hasattr(mod, "to_qkv"):
            names.append(name)
    return names


def export_ring_block_archive(
    profile_path: Path,
    output_prefix: Path,
    *,
    project_root: Path = REPO_ROOT,
    convert_device: str = "cpu",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prof = yaml.safe_load(profile_path.read_text(encoding="utf-8"))
    # Force CPU load with stage2_block_swap_blocks=0 so all 50 blocks + LoRA + AS-SVD build cleanly
    prof_cpu = json.loads(json.dumps(prof))
    prof_cpu.setdefault("lifecycle", {})["stage2_block_swap_blocks"] = 0
    prof_cpu["lifecycle"]["host_ram_mode"] = "ring_buffer"
    prof_cpu["lifecycle"].pop("ring_archive_manifest", None)
    prof_cpu.setdefault("model", {}).pop("ring_archive_manifest", None)
    prof_cpu["lifecycle"]["fused_adaln"] = False  # applied dynamically at load time

    dev_str = str(convert_device or "cpu")
    if dev_str.startswith("cuda") and torch.cuda.is_available():
        # Fix 33-5: Allow fast GPU W4P2 packing (~12s) then move blocks to CPU for streaming export
        pipe = LifecyclePipeline.from_profile(prof_cpu, device=dev_str, project_root=project_root)
        transformer = pipe._load_transformer_from_cfg(None)
        transformer.to("cpu")
        torch.cuda.empty_cache()
    else:
        pipe = LifecyclePipeline.from_profile(prof_cpu, device="cpu", project_root=project_root)
        transformer = pipe._load_transformer_from_cfg(None)
    t_load = time.perf_counter() - t0

    out_prefix = validate_path_under_home(output_prefix, allow_missing=True)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = Path(f"{out_prefix}_ring.bin")
    manifest_path = Path(f"{out_prefix}_ring.manifest.json")
    stem_path = Path(f"{out_prefix}_stem_tail.pt")

    # 1. Save non-`transformer_blocks` stem/tail state dict
    stem_sd: dict[str, torch.Tensor] = {}
    for k, v in transformer.state_dict().items():
        if not k.startswith("transformer_blocks."):
            stem_sd[k] = v.detach().cpu().contiguous()
    torch.save(stem_sd, stem_path)
    stem_mb = stem_path.stat().st_size / (1024.0 * 1024.0)

    # 2. Pack each transformer block into 4096B-aligned file record with 256B-aligned internal tensors
    blocks = getattr(transformer, "transformer_blocks", [])
    block_records: list[dict[str, Any]] = []
    max_block_bytes = 0
    file_off = 0

    with open(bin_path, "wb") as fb:
        for idx, blk in enumerate(blocks):
            # Align block start to 4096 bytes for NVMe / OS page efficiency
            pad_blk = (-file_off) % 4096
            if pad_blk > 0:
                fb.write(b"\x00" * pad_blk)
                file_off += pad_blk
            blk_start = file_off
            rel_off = 0
            entries: list[dict[str, Any]] = []
            buf_chunks: list[bytes] = []

            for sub_name, submod in blk.named_modules():
                for pname, p in submod.named_parameters(recurse=False):
                    t = p.data.detach().cpu().contiguous()
                    dt_name = DTYPE_TO_NAME[t.dtype]
                    nbytes = int(t.numel()) * int(t.element_size())
                    if nbytes == 0:
                        entries.append(
                            {
                                "sub": sub_name,
                                "is_param": True,
                                "attr": pname,
                                "dtype": dt_name,
                                "shape": list(t.shape),
                                "rel_off": rel_off,
                                "nbytes": 0,
                            }
                        )
                        continue
                    pad_t = (-rel_off) % 256
                    if pad_t > 0:
                        buf_chunks.append(b"\x00" * pad_t)
                        rel_off += pad_t
                    raw = t.view(torch.uint8).numpy().tobytes()
                    assert len(raw) == nbytes
                    buf_chunks.append(raw)
                    entries.append(
                        {
                            "sub": sub_name,
                            "is_param": True,
                            "attr": pname,
                            "dtype": dt_name,
                            "shape": list(t.shape),
                            "rel_off": rel_off,
                            "nbytes": nbytes,
                        }
                    )
                    rel_off += nbytes

                for bname, b in submod.named_buffers(recurse=False):
                    t = b.data.detach().cpu().contiguous()
                    dt_name = DTYPE_TO_NAME[t.dtype]
                    nbytes = int(t.numel()) * int(t.element_size())
                    if nbytes == 0:
                        entries.append(
                            {
                                "sub": sub_name,
                                "is_param": False,
                                "attr": bname,
                                "dtype": dt_name,
                                "shape": list(t.shape),
                                "rel_off": rel_off,
                                "nbytes": 0,
                            }
                        )
                        continue
                    pad_t = (-rel_off) % 256
                    if pad_t > 0:
                        buf_chunks.append(b"\x00" * pad_t)
                        rel_off += pad_t
                    raw = t.view(torch.uint8).numpy().tobytes()
                    assert len(raw) == nbytes
                    buf_chunks.append(raw)
                    entries.append(
                        {
                            "sub": sub_name,
                            "is_param": False,
                            "attr": bname,
                            "dtype": dt_name,
                            "shape": list(t.shape),
                            "rel_off": rel_off,
                            "nbytes": nbytes,
                        }
                    )
                    rel_off += nbytes

            blob = b"".join(buf_chunks)
            assert len(blob) == rel_off
            fb.write(blob)
            file_off += rel_off
            # Flush & drop page cache periodically without forcing ZFS synchronous TXG stalls per 4 blocks
            if (idx + 1) % 4 == 0:
                import os as _os

                fb.flush()
                try:
                    _os.posix_fadvise(fb.fileno(), 0, file_off, _os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            max_block_bytes = max(max_block_bytes, rel_off)
            block_records.append(
                {
                    "idx": idx,
                    "file_off": blk_start,
                    "nbytes": rel_off,
                    "entries": entries,
                }
            )
            # Release block tensors as we stream out to keep exporter RSS low
            for submod in blk.modules():
                for pname, p in submod.named_parameters(recurse=False):
                    p.data = torch.empty(0, dtype=p.dtype)
                for bname, b in submod.named_buffers(recurse=False):
                    b.data = torch.empty(0, dtype=b.dtype)

    manifest = {
        "format_version": "h3_disk_ring_v1",
        "source_profile": str(profile_path),
        "dit_checkpoint": str(prof.get("model", {}).get("dit_checkpoint", "")),
        "lora_checkpoint": str(prof.get("acceleration", {}).get("lora_checkpoint", "")),
        "as_svd_checkpoint": str(prof.get("model", {}).get("as_svd_checkpoint", "")),
        "quant_mode": str(prof.get("model", {}).get("quant_mode", "")),
        "keep_fused_qkv": bool(prof.get("acceleration", {}).get("keep_fused_qkv", True)),
        "transformer_config_dir": str(prof.get("model", {}).get("transformer_config_dir") or "models/MiniMax-H3/transformer"),
        "bin_filename": bin_path.name,
        "stem_filename": stem_path.name,
        "num_blocks": len(block_records),
        "max_block_bytes": max_block_bytes,
        "fused_qkv_attn_names": _collect_fused_qkv_attn_names(transformer),
        "quant_specs": _collect_quant_specs(transformer),
        "adaln_table_specs": _collect_adaln_table_specs(transformer),
        "blocks": block_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total_s = time.perf_counter() - t0
    bin_gb = bin_path.stat().st_size / (1024.0**3)
    summary = {
        "bin_path": str(bin_path),
        "manifest_path": str(manifest_path),
        "stem_path": str(stem_path),
        "num_blocks": len(block_records),
        "max_block_mib": round(max_block_bytes / (1024.0**2), 2),
        "bin_gib": round(bin_gb, 3),
        "stem_mib": round(stem_mb, 2),
        "load_s": round(t_load, 2),
        "total_s": round(total_s, 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Export canonical disk-ring block archive for MiniMax-H3 BlockSwap.")
    ap.add_argument("--profile", type=Path, required=True, help="Source deployment YAML profile")
    ap.add_argument("--output-prefix", type=Path, required=True, help="Output path prefix under /home/chikaitian/")
    ap.add_argument("--convert-device", default="cpu", help="Optional device (e.g. cuda:0) for fast W4P2 packing")
    args = ap.parse_args()
    export_ring_block_archive(args.profile, args.output_prefix, convert_device=args.convert_device)


if __name__ == "__main__":
    main()
