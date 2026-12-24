#!/usr/bin/env python3
"""PROP-21 Part C (Fix 21-3): Export single-file `mc_ara_8b_w4.safetensors` (`~3.6 GiB` disk, `~4.1 GiB` VRAM, `< 2 s` cold).

1. Loads `Qwen3-VL-8B-Instruct` (or `4B`) + merges trained `MC-ARA v2` LoRA deltas in FP32.
2. Strips `lm_head.weight` completely (`-1.16 GiB`).
3. Quantizes all `model.language_model.layers.*` and `model.visual.*` linears via `bitsandbytes` `NF4`
   (`compress_statistics=True`, `quant_state.as_dict(packed=True)`).
4. Keeps `model.language_model.embed_tokens.weight` in FP16 (loaded into `_CPUOffloadedEmbedding` at `0 GiB` VRAM).
5. Embeds `MultiLayerGatedAdapter` v2 state dict under `__adapter__.*` + JSON metadata header.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn as nn
from safetensors.torch import save_file
from transformers import Qwen3VLForConditionalGeneration

from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home


def export_mc_ara_w4(
    student_dir: Path,
    mc_ara_ckpt: Path,
    out_safetensors: Path,
    *,
    device: str = "cuda:0",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    exec_dev = torch.device(device if torch.cuda.is_available() else "cpu")
    payload = torch.load(str(mc_ara_ckpt), map_location="cpu", weights_only=False)
    meta = dict(payload["meta"])
    lora_sd = payload.get("lora_state_dict", {})
    adapter_sd = payload["adapter_state_dict"]

    print(f"[Export MC-ARA W4] Loading {student_dir}...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(student_dir), torch_dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    )
    model.eval()

    # 1. Merge LoRA deltas in FP32
    name_to_mod = dict(model.named_modules())
    merged_lora = 0
    for mod_name, entry in lora_sd.items():
        mod = name_to_mod.get(mod_name)
        if isinstance(mod, nn.Linear):
            la = entry["lora_a"].float()
            lb = entry["lora_b"].float()
            sc = float(entry["scale"])
            with torch.no_grad():
                mod.weight.data = (mod.weight.data.float() + sc * (lb @ la)).to(mod.weight.dtype)
            merged_lora += 1
    print(f"[Export MC-ARA W4] Merged {merged_lora} LoRA modules.")

    # 2. Quantize transformer & visual nn.Linear layers to NF4 (double-quantized) and pack into flat state_dict
    out_sd: dict[str, torch.Tensor] = {}
    quant_lang = 0
    quant_vis = 0
    quant_module_names: set[str] = set()

    for mod_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if mod_name == "lm_head" or mod_name.endswith(".lm_head"):
            continue
        is_lang = mod_name.startswith("model.language_model.layers.")
        is_vis = mod_name.startswith("model.visual.")
        if not (is_lang or is_vis):
            continue
        if mod.in_features < 256 or mod.out_features < 256:
            continue

        quant_module_names.add(mod_name)
        p4 = bnb.nn.Params4bit(
            mod.weight.detach().to(dtype=torch.bfloat16).contiguous(),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
        ).to(exec_dev)
        out_sd[f"{mod_name}.weight"] = p4.data.cpu().contiguous()
        qs_dict = p4.quant_state.as_dict(packed=True)
        for qk, qv in qs_dict.items():
            if isinstance(qv, torch.Tensor):
                out_sd[f"{mod_name}.weight.{qk}"] = qv.cpu().contiguous()
        if mod.bias is not None:
            out_sd[f"{mod_name}.bias"] = mod.bias.detach().to(torch.bfloat16).cpu().contiguous()
        del p4
        if is_lang:
            quant_lang += 1
        else:
            quant_vis += 1

    # 3. Copy remaining non-quantized params (embed_tokens -> fp16, norms, patch_embed, etc.), skipping lm_head!
    for k, v in model.state_dict().items():
        if k.startswith("lm_head"):
            continue
        base = k.rsplit(".", 1)[0]
        if base in quant_module_names:
            continue
        if k == "model.language_model.embed_tokens.weight":
            out_sd[k] = v.detach().to(torch.float16).cpu().contiguous()
        else:
            out_sd[k] = v.detach().cpu().contiguous()

    # 4. Embed MultiLayerGatedAdapter state dict under `__adapter__.*`
    for ak, av in adapter_sd.items():
        out_sd[f"__adapter__.{ak}"] = av.detach().to(torch.float32).cpu().contiguous()

    out_safetensors.parent.mkdir(parents=True, exist_ok=True)
    header_meta = {
        "format": "mc_ara_w4_nf4",
        "student_dir": str(student_dir.name),
        "mc_ara_adapter_meta": json.dumps(meta),
    }
    save_file(out_sd, str(out_safetensors), metadata=header_meta)
    size_gib = out_safetensors.stat().st_size / (1024.0**3)
    dt = time.perf_counter() - t0
    del model, out_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    info = {
        "path": str(out_safetensors),
        "size_gib": round(size_gib, 3),
        "quant_lang_linears": quant_lang,
        "quant_visual_linears": quant_vis,
        "merged_lora": merged_lora,
        "elapsed_s": round(dt, 1),
    }
    print(f"[Export MC-ARA W4] Done -> {info}")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-dir", default="models/Qwen3-VL-8B-Instruct")
    ap.add_argument("--mc-ara-ckpt", required=True)
    ap.add_argument("--out", default="outputs/quantized/mc_ara_8b_w4.safetensors")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    s_dir = validate_path_under_home(root / args.student_dir if not Path(args.student_dir).is_absolute() else args.student_dir)
    ckpt = validate_path_under_home(root / args.mc_ara_ckpt if not Path(args.mc_ara_ckpt).is_absolute() else args.mc_ara_ckpt)
    out = validate_path_under_home(root / args.out if not Path(args.out).is_absolute() else args.out, allow_missing=True)
    export_mc_ara_w4(s_dir, ckpt, out, device=f"cuda:{args.gpu}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
