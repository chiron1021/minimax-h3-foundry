#!/usr/bin/env python3
"""PROP-18: Fast `< 30 min` 5x4090 `MC-ARA-4B/8B` Conditioner Distillation (`Stage 1: 12-14s -> 1.6-2.4s`).

Two-phase workflow:
  Phase A (`--phase cache`): Shards a strictly disjoint 1,200-prompt bilingual EN/ZH (+ 100 vision keyframe)
    corpus across 4x RTX 4090 GPUs and caches Qwen3-VL-32B pre-norm `hidden_states[50]` targets (~2-3 min).
  Phase B (`--phase train`): Trains `MultiLayerGatedAdapter` (`layers {24, 28, 32, 34}` -> 5120, no `out_norm`)
    + top-6L `r=16` LoRA on `Qwen3-VL-4B-Instruct` or `Qwen3-VL-8B-Instruct` with `3x` acoustic/speech/vision
    token weighting (~10-15 min on 1x RTX 4090), saving a compact `.pt` artifact (`adapter` + `lora_deltas`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from minimax_h3_foundry.models.text_encoder_adapter import (
    MINIMAX_H3_TEXT_DIM,
    MINIMAX_H3_TEXT_ENCODER_LAYER,
    MultiLayerGatedAdapter,
    Qwen3VLAdapterLoader,
    detect_qwen3vl_hidden_size,
)
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home

ACOUSTIC_KEYWORDS = (
    "sound", "audio", "voice", "speak", "says", "whisper", "laugh", "music", "guitar", "piano",
    "violin", "drum", "rain", "thunder", "wind", "splash", "clink", "footstep", "siren", "engine",
    "chirp", "bark", "meow", "applause", "echo", "melody", "rhythm", "crackle", "sizzle", "hum",
    "声", "音", "说", "唱", "笑", "哭", "雨", "风", "雷", "琴", "鼓", "歌", "喊", "叹", "滴", "响", "鸣",
)
FOLEY_KEYWORDS = (
    "rain", "pour", "clink", "breeze", "rustle", "whisper", "drip", "trickle", "splash", "water",
    "wind", "simmer", "crackle", "footstep", "page", "brush", "chime", "steam", "hiss", "quiet",
    "雨", "风", "水", "滴", "轻", "沙沙", "倒", "茶", "冰", "叶", "纸", "微", "溪", "潮",
)


def _load_eval_forbidden_texts(project_root: Path) -> set[str]:
    forbidden: set[str] = set()
    for rel in (
        "configs/eval/prompts_smoke.json",
        "configs/eval/prompts_core_30.json",
        "configs/eval/prompts_ref2va_12.json",
        "configs/eval/prompts_calib_disjoint.json",
    ):
        p = project_root / rel
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            for item in data.get("prompts", []):
                forbidden.add(str(item.get("prompt", "")).strip().lower())
    return forbidden


def build_disjoint_corpus(project_root: Path, *, num_text: int = 1100, num_vision: int = 100, seed: int = 2026) -> list[dict[str, Any]]:
    """Deterministically generate a rich bilingual AV prompt corpus strictly disjoint from all eval manifests."""
    rng = random.Random(seed)
    forbidden = _load_eval_forbidden_texts(project_root)

    en_shots = [
        "Wide establishing shot", "Handheld close-up", "Slow dolly-in", "Low-angle tracking shot",
        "Overhead macro shot", "Steadicam medium shot", "Static tripod frame", "Sweeping drone pan",
        "Shallow depth-of-field portrait", "Anamorphic widescreen shot",
    ]
    en_subjects = [
        "a veteran blacksmith hammering glowing iron on a steel anvil",
        "a barista steaming velvety milk beside an espresso machine",
        "a jazz trumpeter improvising beneath a brick railway arch",
        "a skateboarder grinding along a concrete ledge at dusk",
        "a young violinist tuning strings inside a sunlit rehearsal studio",
        "a baker slicing warm sourdough crust on a maple board",
        "a coastal lighthouse keeper turning a brass lantern crank",
        "a street drummer performing rapid syncopated fills on plastic buckets",
        "a glassblower rotating molten amber glass over a roaring furnace",
        "a kayaker paddling smoothly across misty mountain water",
        "a vinyl DJ scratching records on twin turntables in a neon booth",
        "a watchmaker assembling tiny brass gears under a magnifying lamp",
        "a hiker stepping across crisp autumn leaves along a ridge trail",
        "a ceramic potter shaping wet stoneware clay on a spinning wheel",
        "a rain-soaked cyclist ringing a chrome bell down a narrow alley",
        "a chef tossing sizzling garlic and noodles in a seasoned carbon-steel wok",
        "a symphony conductor raising a wooden baton in a grand concert hall",
        "a mechanic revving a vintage motorcycle engine inside a concrete garage",
        "a botanist misting tropical ferns inside a humid Victorian conservatory",
        "a news reporter speaking briskly into a foam microphone during a street parade",
    ]
    en_settings = [
        "at golden hour with warm amber rim light",
        "under flickering fluorescent subway lights at midnight",
        "during a steady spring downpour with reflective wet pavement",
        "inside a quiet cedar workshop lit by dusty window beams",
        "along a windswept Atlantic boardwalk at dawn",
        "on a bustling night market street glowing with lanterns",
        "inside an echoic stone courtyard surrounded by ivy",
        "under crisp winter twilight with drifting snowflakes",
    ]
    en_audio = [
        "Crisp metallic clangs echo cleanly while faint workshop chatter hums in the distance.",
        "Hissing steam, rhythmic tapping, and warm acoustic room ambience align with every gesture.",
        "Deep resonant brass notes swell and decay naturally over subtle footsteps and passing traffic.",
        "Sharp percussive impacts sync tightly with rolling wheels and breezy evening air.",
        "Clear spoken English dialogue: \"Listen closely to the tempo before we start the final take,\" framed by gentle indoor acoustics.",
        "Expressive dialogue in a calm tone: \"Everything is ready, let's roll cameras now,\" accompanied by soft cloth rustle.",
        "Crackling fire, bubbling water, and distinct rhythmic scrapes fill the stereo soundstage.",
        "Steady raindrops patter on glass panes alongside distant thunder and low harbor horns.",
        "Bright acoustic strumming intertwines with soft breathing and wooden fret slides.",
        "Sharp crunching footsteps, fluttering bird wings, and whispering pine needles surround the frame.",
    ]

    zh_shots = [
        "电影感特写镜头", "缓慢推进的中景镜头", "手持跟拍镜头", "俯拍微距镜头",
        "固定机位全景", "低角度仰拍镜头", "柔和逆光特写", "平稳滑轨横移镜头",
    ]
    zh_subjects = [
        "一位穿亚麻长衫的茶艺师在青石茶台前缓缓注入沸水冲泡乌龙茶",
        "一位年轻女歌手坐在老旧木屋窗边轻拨民谣吉他并低声清唱",
        "一位老师傅在灯火通明的深夜面馆里熟练地甩面并下入沸腾汤锅",
        "一位穿浅蓝衬衫的男解说员在现代科技展厅中面带自信微笑直视镜头",
        "一位京剧琴师在古戏台侧幕专注拉动京胡伴奏",
        "一位女孩撑着透明雨伞走在江南青石板古镇的小巷里",
        "一位木雕匠人在洒满午后阳光的工作室里用刻刀雕琢樟木纹理",
        "一位穿红色运动服的乒乓球选手在室内球馆里快速对拉弧圈球",
        "一位古筝演奏者在竹林水榭间轻抚琴弦弹奏清越曲调",
        "一位街头烤栗子摊主在寒风中用铁铲翻炒冒着热气的糖炒板栗",
        "一位身穿白大褂的咖啡烘焙师观察旋转滚筒中逐渐变深的咖啡豆",
        "一位摄影师在雪后的北京胡同口按下老式胶片相机的机械快门",
    ]
    zh_audio = [
        "清晰的水流倾注声、瓷杯轻碰声与远处微风拂过竹叶的沙沙声层次分明。",
        "用标准普通话清晰说道：\"欢迎来到今天的新品发布现场，让我们共同见证这一刻。\" 背景伴有轻微室内回响与掌声。",
        "清脆的金属碰撞声、锅气翻炒滋滋声与市井交谈声紧密同步。",
        "富有感染力的普通话旁白说道：\"听见雨滴敲打青瓦的声音了吗，这就是江南的夜晚。\" 伴随细密雨声与屋檐滴水声。",
        "饱满的弦乐共鸣、手指滑弦细节与自然混响在立体声场中清晰呈现。",
        "清脆的乒乓球弹跳撞击声、球鞋摩擦木地板声与教练简短喊声精准对齐。",
        "细碎的木屑剥落声、刻刀轻推声与窗外清脆鸟鸣交织成宁静氛围。",
        "清脆的快门机械声、踩雪咯吱声与远处胡同自行车铃铛声自然融合。",
    ]

    items: list[dict[str, Any]] = []
    seen: set[str] = set(forbidden)

    # 60% EN, 40% ZH rich text prompts
    n_en = int(round(num_text * 0.6))
    attempts = 0
    while len(items) < n_en and attempts < num_text * 20:
        attempts += 1
        p = f"{rng.choice(en_shots)} of {rng.choice(en_subjects)} {rng.choice(en_settings)}. {rng.choice(en_audio)}"
        key = p.strip().lower()
        if key not in seen:
            seen.add(key)
            items.append({"id": f"mc_en_{len(items):04d}", "language": "en", "has_vision": False, "prompt": p})

    attempts = 0
    while len(items) < num_text and attempts < num_text * 20:
        attempts += 1
        p = f"{rng.choice(zh_shots)}，{rng.choice(zh_subjects)}。{rng.choice(zh_audio)}"
        key = p.strip().lower()
        if key not in seen:
            seen.add(key)
            items.append({"id": f"mc_zh_{len(items):04d}", "language": "zh", "has_vision": False, "prompt": p})

    # 100 vision-conditioned prompts (Fix 18-4: keeps Ref2VA/FL2VA vision token space aligned!)
    for v_idx in range(num_vision):
        is_zh = (v_idx % 2 == 1)
        if is_zh:
            p = f"参考第一帧画面构图与光影，{rng.choice(zh_subjects)}。{rng.choice(zh_audio)}"
        else:
            p = f"Continuing smoothly from the opening keyframe, {rng.choice(en_subjects)} {rng.choice(en_settings)}. {rng.choice(en_audio)}"
        items.append({"id": f"mc_vis_{v_idx:04d}", "language": "zh" if is_zh else "en", "has_vision": True, "vision_seed": v_idx + 1000, "prompt": p})

    rng.shuffle(items)
    return items


def _make_procedural_keyframe(seed: int, size: tuple[int, int] = (224, 224)) -> Image.Image:
    rng = random.Random(seed)
    w, h = size
    bg = (rng.randint(20, 220), rng.randint(20, 220), rng.randint(20, 220))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for _ in range(5):
        x0, y0 = rng.randint(0, w - 40), rng.randint(0, h - 40)
        x1, y1 = rng.randint(x0 + 20, w), rng.randint(y0 + 20, h)
        col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if rng.random() < 0.5:
            draw.ellipse([x0, y0, x1, y1], fill=col)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=col)
    return img


def _compute_acoustic_token_mask(tokenizer: Any, token_ids: list[int], token_tags: list[int]) -> torch.Tensor:
    """Mark audio/dialogue/vision tokens for 3x MC-ARA weighting."""
    mask = torch.zeros(len(token_ids), dtype=torch.bool)
    for idx, (tid, tag) in enumerate(zip(token_ids, token_tags)):
        if tag != 1:
            mask[idx] = True
            continue
        piece = tokenizer.decode([tid]).lower()
        if any(kw in piece for kw in ACOUSTIC_KEYWORDS) or '"' in piece or "“" in piece or "”" in piece:
            mask[idx] = True
    return mask


def _compute_token_weight_vector(tokenizer: Any, token_ids: list[int], token_tags: list[int]) -> torch.Tensor:
    """Per-token weights: `4.0` on subtle foley/ambient tokens, `3.0` on speech/audio/vision tokens, `1.0` else."""
    w = torch.ones(len(token_ids), dtype=torch.float16)
    for idx, (tid, tag) in enumerate(zip(token_ids, token_tags)):
        if tag != 1:
            w[idx] = 3.0
            continue
        piece = tokenizer.decode([tid]).lower()
        if any(kw in piece for kw in FOLEY_KEYWORDS):
            w[idx] = 4.0
        elif any(kw in piece for kw in ACOUSTIC_KEYWORDS) or '"' in piece or "“" in piece or "”" in piece:
            w[idx] = 3.0
    return w


@torch.no_grad()
def run_cache_phase(args: argparse.Namespace, project_root: Path) -> int:
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cache_dir = validate_path_under_home(project_root / args.cache_dir, allow_missing=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.corpus_json:
        cpath = validate_path_under_home(
            project_root / args.corpus_json if not Path(args.corpus_json).is_absolute() else args.corpus_json
        )
        raw_c = json.loads(cpath.read_text(encoding="utf-8"))
        corpus = raw_c["records"] if isinstance(raw_c, dict) else raw_c
    else:
        corpus = build_disjoint_corpus(project_root, num_text=args.num_text, num_vision=args.num_vision, seed=args.seed)
    shard_items = [it for idx, it in enumerate(corpus) if idx % args.num_shards == args.shard_idx]
    print(f"[MC-ARA Cache] GPU {args.gpu} shard {args.shard_idx}/{args.num_shards}: {len(shard_items)} prompts")

    loader = Qwen3VLAdapterLoader()
    ckpt = project_root / args.teacher_checkpoint
    cfg_dir = project_root / "models/MiniMax-H3/text_encoder"
    tok_dir = project_root / "models/MiniMax-H3/tokenizer"
    proc_dir = project_root / "models/MiniMax-H3/processor"

    t0 = time.perf_counter()
    model, tokenizer, processor = loader._load_model_tokenizer_processor(
        checkpoint_path=ckpt,
        config_path=cfg_dir,
        tokenizer_dir=tok_dir,
        processor_dir=proc_dir,
        device=device,
        torch_dtype=torch.bfloat16,
        keep_embed_on_cpu=True,
        low_vram_mode=False,
    )
    print(f"[MC-ARA Cache] Loaded 32B teacher in {time.perf_counter() - t0:.1f}s")

    records: list[dict[str, Any]] = []
    t_enc = time.perf_counter()
    for i, item in enumerate(shard_items):
        kfs = [_make_procedural_keyframe(int(item["vision_seed"]))] if item["has_vision"] else None
        prompt = str(item["prompt"])
        # Extract exact teacher hidden_states[50] using identical tokenization to inference
        embeds, tags = loader._encode_with_loaded(
            model,
            tokenizer,
            processor,
            prompt,
            keyframes=kfs,
            device=device,
            torch_dtype=torch.bfloat16,
            target_layer=MINIMAX_H3_TEXT_ENCODER_LAYER,
        )
        # Recompute token_ids to build acoustic mask
        token_ids: list[int] = []
        if kfs:
            vis = processor.image_processor(images=kfs, return_tensors="pt")
            grid_thw = vis["image_grid_thw"]
            merge_size = processor.image_processor.merge_size**2
            num_img = int(grid_thw[0].prod()) // merge_size
            token_ids += tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
            token_ids += (
                [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * num_img
                + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
            )
        token_ids += tokenizer(prompt, add_special_tokens=False)["input_ids"]
        ac_mask = _compute_acoustic_token_mask(tokenizer, token_ids, tags.tolist())
        tok_weights = _compute_token_weight_vector(tokenizer, token_ids, tags.tolist())

        records.append(
            {
                "id": item["id"],
                "prompt": prompt,
                "language": item.get("language", "en"),
                "domain": item.get("domain", "default"),
                "split": item.get("split", "train"),
                "has_vision": bool(item.get("has_vision", False)),
                "vision_seed": item.get("vision_seed"),
                "token_tags": tags.to(torch.int8),
                "acoustic_mask": ac_mask,
                "token_weights": tok_weights,
                "target": embeds[0].to(torch.float16).contiguous(),  # (S, 5120)
            }
        )
        if (i + 1) % 50 == 0 or (i + 1) == len(shard_items):
            print(f"[MC-ARA Cache] shard {args.shard_idx}: {i + 1}/{len(shard_items)} ({time.perf_counter() - t_enc:.1f}s)")

    out_file = cache_dir / f"teacher_shard_{args.shard_idx}.pt"
    torch.save({"records": records, "shard_idx": args.shard_idx, "num_shards": args.num_shards}, str(out_file))
    print(f"[MC-ARA Cache] Saved {len(records)} teacher targets -> {out_file} ({out_file.stat().st_size / (1024**2):.1f} MiB)")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


class _SimpleLoRALinear(nn.Module):
    """Lightweight bf16 LoRA wrapper for top-K student transformer blocks."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.scale = float(alpha) / float(r)
        dev = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_a), self.lora_b) * self.scale
        return base_out + delta.to(base_out.dtype)


def _attach_top_layer_lora(
    model: nn.Module,
    *,
    top_layers: int = 6,
    max_layer_idx: int = 34,
    r: int = 16,
    alpha: float = 32.0,
) -> dict[str, _SimpleLoRALinear]:
    lang_layers = model.model.language_model.layers
    end_idx = min(len(lang_layers), int(max_layer_idx) + 1)
    start_idx = max(0, end_idx - int(top_layers))
    wrapped: dict[str, _SimpleLoRALinear] = {}
    targets = (
        ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
        ("mlp", ("gate_proj", "up_proj", "down_proj")),
    )
    for l_idx in range(start_idx, end_idx):
        blk = lang_layers[l_idx]
        for sub_name, proj_names in targets:
            sub = getattr(blk, sub_name, None)
            if sub is None:
                continue
            for p_name in proj_names:
                lin = getattr(sub, p_name, None)
                if isinstance(lin, nn.Linear):
                    mod = _SimpleLoRALinear(lin, r=r, alpha=alpha)
                    setattr(sub, p_name, mod)
                    wrapped[f"model.language_model.layers.{l_idx}.{sub_name}.{p_name}"] = mod
    return wrapped


def _normalized_mc_ara_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    acoustic_mask: torch.Tensor,
    *,
    token_weights: torch.Tensor | None = None,
    acoustic_weight: float = 3.0,
    cka_weight: float = 0.0,
) -> tuple[torch.Tensor, float, float]:
    """Scale-balanced MC-ARA loss: weighted (1 - cos) + normalized MSE + norm-ratio + optional CKA."""
    pred_f = pred.float()
    tgt_f = target.float()
    if token_weights is not None:
        w = token_weights.to(device=pred_f.device, dtype=torch.float32)
    else:
        w = torch.where(acoustic_mask.to(pred_f.device), float(acoustic_weight), 1.0)
    w_norm = w / w.mean().clamp(min=1e-8)

    cos_tok = F.cosine_similarity(pred_f, tgt_f, dim=-1)
    cos_loss = ((1.0 - cos_tok) * w_norm).mean()

    tgt_rms2 = tgt_f.pow(2).mean().clamp(min=1e-6)
    rel_mse_tok = (pred_f - tgt_f).pow(2).mean(dim=-1) / tgt_rms2
    l2_loss = (rel_mse_tok * w_norm).mean()

    p_norm = pred_f.norm(dim=-1)
    t_norm = tgt_f.norm(dim=-1).clamp(min=1e-4)
    mag_loss = (((p_norm - t_norm) / t_norm).pow(2) * w_norm).mean()

    loss = cos_loss + 0.5 * l2_loss + 0.15 * mag_loss
    if cka_weight > 0.0 and pred_f.shape[0] >= 4:
        from minimax_h3_foundry.models.text_encoder_adapter import _centered_linear_cka

        loss = loss + float(cka_weight) * (1.0 - _centered_linear_cka(pred_f, tgt_f))
    mean_cos = float(cos_tok.detach().mean().item())
    rel_l2 = float(((pred_f - tgt_f).norm() / tgt_f.norm().clamp(min=1e-6)).detach().item())
    return loss, mean_cos, rel_l2


def _load_frozen_context_refiner(project_root: Path, dit_ckpt_rel: str, device: torch.device) -> tuple[nn.Module, nn.Module]:
    """PROP-21 Fix 21-1: Load ONLY frozen BF16 `context_embedder` + `token_refiner` (`~1.49 GiB`, `keep_fused_qkv=False`)."""
    from accelerate import init_empty_weights
    from diffusers.models.transformers import MiniMaxH3Transformer3DModel
    from safetensors import safe_open

    from minimax_h3_foundry.models.checkpoint_io import convert_minimax_h3_state_dict

    t_cfg_dir = project_root / "models/MiniMax-H3/transformer"
    cfg = MiniMaxH3Transformer3DModel.load_config(str(t_cfg_dir), local_files_only=True)
    with init_empty_weights(include_buffers=False):
        full_m = MiniMaxH3Transformer3DModel.from_config(cfg)
    ctx_emb = full_m.context_embedder
    tok_ref = full_m.token_refiner
    del full_m

    ckpt_p = project_root / dit_ckpt_rel
    raw_sub: dict[str, torch.Tensor] = {}
    with safe_open(str(ckpt_p), framework="pt", device="cpu") as f:
        for k in f.keys():
            if (
                "condition_proj" in k
                or "txt_in" in k
                or "context_embedder" in k
                or "token_refiner" in k
                or "txt_refiner" in k
            ):
                raw_sub[k] = f.get_tensor(k)
    conv, _ = convert_minimax_h3_state_dict(
        raw_sub, qkv_layout="stacked", allow_pruned_adaln=True, dequantize=True, keep_fused_qkv=False
    )
    ce_sd = {k[len("context_embedder.") :]: v for k, v in conv.items() if k.startswith("context_embedder.")}
    tr_sd = {k[len("token_refiner.") :]: v for k, v in conv.items() if k.startswith("token_refiner.")}
    ctx_emb.load_state_dict(ce_sd, strict=True, assign=True)
    tok_ref.load_state_dict(tr_sd, strict=True, assign=True)
    ctx_emb = ctx_emb.to(device=device, dtype=torch.bfloat16).eval()
    tok_ref = tok_ref.to(device=device, dtype=torch.bfloat16).eval()
    for p in list(ctx_emb.parameters()) + list(tok_ref.parameters()):
        p.requires_grad_(False)
    print(f"[MC-ARA v2] Loaded frozen BF16 context_embedder ({len(ce_sd)} keys) + token_refiner ({len(tr_sd)} keys).")
    return ctx_emb, tok_ref


def run_train_phase(args: argparse.Namespace, project_root: Path) -> int:
    from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cache_dir = validate_path_under_home(project_root / args.cache_dir, allow_missing=False)
    shard_files = sorted(cache_dir.glob("teacher_shard_*.pt"))
    if not shard_files:
        raise FileNotFoundError(f"No cached teacher shards found in {cache_dir}")

    all_records: list[dict[str, Any]] = []
    for sf in shard_files:
        all_records.extend(torch.load(str(sf), map_location="cpu", weights_only=False)["records"])
    print(f"[MC-ARA Train] Loaded {len(all_records)} cached teacher samples from {len(shard_files)} shards.")

    ood_records = [r for r in all_records if r.get("split") == "val_ood"]
    if ood_records:
        val_records = ood_records
        train_records = [r for r in all_records if r.get("split") != "val_ood"]
        print(f"[MC-ARA Train] Using concept-disjoint OOD split: train={len(train_records)}, val_ood={len(val_records)}")
    else:
        val_size = min(100, max(20, len(all_records) // 10))
        val_records = all_records[:val_size]
        train_records = all_records[val_size:]

    student_dir = project_root / (
        "models/Qwen3-VL-4B-Instruct" if args.student == "4b" else "models/Qwen3-VL-8B-Instruct"
    )
    tok_dir = project_root / "models/MiniMax-H3/tokenizer"
    proc_dir = project_root / "models/MiniMax-H3/processor"
    tokenizer = Qwen2TokenizerFast.from_pretrained(str(tok_dir), local_files_only=True)
    processor = Qwen3VLProcessor.from_pretrained(str(proc_dir), local_files_only=True)

    print(f"[MC-ARA Train] Loading student {student_dir} on cuda:{args.gpu}...")
    student = Qwen3VLForConditionalGeneration.from_pretrained(
        str(student_dir), torch_dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    ).to(device)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    in_dim = detect_qwen3vl_hidden_size(student.config)
    layer_indices = (24, 28, 32, 35)
    is_v2 = bool(args.v2)
    adapter_hidden = int(args.adapter_hidden_dim) if int(args.adapter_hidden_dim) > 0 else (2048 if is_v2 else max(in_dim * 2, MINIMAX_H3_TEXT_DIM))
    adapter_dropout = float(args.dropout) if is_v2 else 0.0
    adapter = MultiLayerGatedAdapter(
        in_dim=in_dim,
        out_dim=MINIMAX_H3_TEXT_DIM,
        hidden_dim=adapter_hidden,
        layer_indices=layer_indices,
        preserve_input_norm=is_v2,
        dropout=adapter_dropout,
    ).to(device=device, dtype=torch.float32)

    ctx_emb: nn.Module | None = None
    tok_ref: nn.Module | None = None
    if is_v2 and args.refiner_weight > 0.0:
        ctx_emb, tok_ref = _load_frozen_context_refiner(project_root, args.dit_refiner_checkpoint, device)

    lora_modules = _attach_top_layer_lora(
        student,
        top_layers=args.lora_top_layers,
        max_layer_idx=max(layer_indices) - 1,
        r=args.lora_rank,
        alpha=args.lora_rank * 2.0,
    )
    lora_params = [p for m in lora_modules.values() for p in (m.lora_a, m.lora_b)]
    print(
        f"[MC-ARA Train] v2={is_v2} student={args.student} in_dim={in_dim} hidden={adapter_hidden} "
        f"adapter_params={sum(p.numel() for p in adapter.parameters())/1e6:.2f}M "
        f"lora_modules={len(lora_modules)} lora_params={sum(p.numel() for p in lora_params)/1e6:.2f}M"
    )

    wd = float(args.weight_decay) if is_v2 else 1e-4
    optimizer = torch.optim.AdamW(
        [
            {"params": list(adapter.parameters()), "lr": args.lr_adapter, "weight_decay": wd},
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": wd},
        ]
    )
    grad_accum = int(args.grad_accum)
    total_steps = max(1, (len(train_records) * args.epochs) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)

    def _extract_student_states(rec: dict[str, Any]) -> list[torch.Tensor]:
        prompt = str(rec["prompt"])
        kfs = [_make_procedural_keyframe(int(rec["vision_seed"]))] if rec["has_vision"] else None
        vis_kwargs: dict[str, Any] = {}
        token_ids: list[int] = []
        if kfs:
            vis = processor.image_processor(images=kfs, return_tensors="pt")
            grid_thw = vis["image_grid_thw"]
            vis_kwargs = {
                "pixel_values": vis["pixel_values"].to(device=device, dtype=torch.bfloat16),
                "image_grid_thw": grid_thw.to(device=device),
            }
            num_img = int(grid_thw[0].prod()) // (processor.image_processor.merge_size**2)
            token_ids += tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
            token_ids += (
                [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
                + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * num_img
                + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
            )
        token_ids += tokenizer(prompt, add_special_tokens=False)["input_ids"]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        mm_type = torch.tensor(processor.create_mm_token_type_ids([token_ids]), dtype=torch.long, device=device)

        outputs = student.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_type,
            use_cache=False,
            output_hidden_states=True,
            **vis_kwargs,
        )
        return [outputs.hidden_states[li][0].float() for li in layer_indices]

    # PROP-21 Fix 21-2: Streaming FP64 closed-form Ridge initialization for proj_res before Epoch 1!
    if is_v2 and isinstance(adapter.adapter.proj_res, nn.Linear):
        t_ridge = time.perf_counter()
        xtx = torch.zeros((in_dim, in_dim), dtype=torch.float64, device=device)
        xty = torch.zeros((in_dim, MINIMAX_H3_TEXT_DIM), dtype=torch.float64, device=device)
        n_tok_ridge = 0
        ridge_subset = train_records[: min(len(train_records), int(args.ridge_samples))]
        with torch.no_grad():
            for rec in ridge_subset:
                states = _extract_student_states(rec)
                fused = adapter.fuse_layers(states).to(torch.float64)
                tgt = rec["target"].to(device=device, dtype=torch.float64)
                m_len = min(int(fused.shape[0]), int(tgt.shape[0]))
                xf, yf = fused[:m_len], tgt[:m_len]
                xtx.add_(xf.T @ xf)
                xty.add_(xf.T @ yf)
                n_tok_ridge += m_len
            reg = float(args.ridge_lambda) * torch.eye(in_dim, dtype=torch.float64, device=device)
            w_sol = torch.linalg.solve(xtx + reg, xty)  # (in_dim, 5120)
            adapter.adapter.proj_res.weight.data.copy_(w_sol.T.to(torch.float32))
            nn.init.zeros_(adapter.adapter.w_down.weight)
        del xtx, xty, reg, w_sol
        print(f"[MC-ARA v2] Closed-form FP64 Ridge init solved over {n_tok_ridge} tokens ({len(ridge_subset)} prompts) in {time.perf_counter() - t_ridge:.1f}s!")

    def _forward_student(rec: dict[str, Any]) -> torch.Tensor:
        return adapter(_extract_student_states(rec))  # (S, 5120) fp32

    @torch.no_grad()
    def _evaluate() -> dict[str, float]:
        adapter.eval()
        for m in lora_modules.values():
            m.eval()
        cos_all, rel_all, cos_aud, cos_vis, cos_ref = [], [], [], [], []
        for rec in val_records:
            pred = _forward_student(rec)
            tgt = rec["target"].to(device=device, dtype=torch.float32)
            m_len = min(int(pred.shape[0]), int(tgt.shape[0]))
            pred, tgt = pred[:m_len], tgt[:m_len]
            ac = rec["acoustic_mask"][:m_len].to(device=device)
            c = F.cosine_similarity(pred, tgt, dim=-1)
            cos_all.append(float(c.mean().item()))
            rel_all.append(float(((pred - tgt).norm() / tgt.norm().clamp(min=1e-6)).item()))
            if bool(ac.any()):
                cos_aud.append(float(c[ac].mean().item()))
            if rec["has_vision"]:
                cos_vis.append(float(c.mean().item()))
            if ctx_emb is not None and tok_ref is not None:
                # Fix 21-1: Strictly batch_size=1 unpadded through MiniMaxH3TokenRefiner!
                r_pred = tok_ref(ctx_emb(pred.unsqueeze(0).to(torch.bfloat16)))[0].float()
                r_tgt = tok_ref(ctx_emb(tgt.unsqueeze(0).to(torch.bfloat16)))[0].float()
                cos_ref.append(float(F.cosine_similarity(r_pred, r_tgt, dim=-1).mean().item()))
        return {
            "val_cos": round(float(np.mean(cos_all)), 5),
            "val_rel_l2": round(float(np.mean(rel_all)), 5),
            "val_aud_cos": round(float(np.mean(cos_aud)) if cos_aud else 0.0, 5),
            "val_vis_cos": round(float(np.mean(cos_vis)) if cos_vis else 0.0, 5),
            "val_refined_cos": round(float(np.mean(cos_ref)) if cos_ref else 0.0, 5),
        }

    t_start = time.perf_counter()
    rng = random.Random(args.seed)
    best_score = -1.0
    best_state: dict[str, Any] = {}

    if is_v2:
        ep0_m = _evaluate()
        print(f"[MC-ARA v2] Epoch 0 (Post-Ridge Init): {ep0_m}")

    for epoch in range(1, args.epochs + 1):
        adapter.train()
        for m in lora_modules.values():
            m.train()
        order = list(range(len(train_records)))
        rng.shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        ep_loss, ep_cos = 0.0, 0.0

        for step_i, idx in enumerate(order, start=1):
            rec = train_records[idx]
            pred = _forward_student(rec)
            tgt = rec["target"].to(device=device, dtype=torch.float32)
            m_len = min(int(pred.shape[0]), int(tgt.shape[0]))
            p_m, t_m = pred[:m_len], tgt[:m_len]
            tw = rec.get("token_weights")
            tw_m = tw[:m_len] if tw is not None else None
            loss, c_val, _ = _normalized_mc_ara_loss(
                p_m,
                t_m,
                rec["acoustic_mask"][:m_len],
                token_weights=tw_m,
                cka_weight=float(args.cka_weight) if is_v2 else 0.0,
            )
            if ctx_emb is not None and tok_ref is not None and args.refiner_weight > 0.0:
                # Fix 21-1: batch_size=1 unpadded through frozen BF16 context_embedder + token_refiner
                r_pred = tok_ref(ctx_emb(p_m.unsqueeze(0).to(torch.bfloat16)))[0].float()
                with torch.no_grad():
                    r_tgt = tok_ref(ctx_emb(t_m.unsqueeze(0).to(torch.bfloat16)))[0].float()
                ref_loss, _, _ = _normalized_mc_ara_loss(
                    r_pred, r_tgt, rec["acoustic_mask"][:m_len], token_weights=tw_m, cka_weight=0.0
                )
                loss = loss + float(args.refiner_weight) * ref_loss

            (loss / float(grad_accum)).backward()
            ep_loss += float(loss.detach().item())
            ep_cos += c_val

            if step_i % grad_accum == 0 or step_i == len(order):
                torch.nn.utils.clip_grad_norm_(list(adapter.parameters()) + lora_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        val_metrics = _evaluate()
        elapsed = time.perf_counter() - t_start
        print(
            f"[MC-ARA Train] Epoch {epoch}/{args.epochs} ({elapsed:.1f}s): "
            f"train_loss={ep_loss/len(order):.4f} train_cos={ep_cos/len(order):.4f} "
            f"val_cos={val_metrics['val_cos']:.5f} val_ref_cos={val_metrics['val_refined_cos']:.5f} "
            f"val_aud_cos={val_metrics['val_aud_cos']:.5f} val_rel_l2={val_metrics['val_rel_l2']:.4f}"
        )
        score = (0.5 * val_metrics["val_cos"] + 0.5 * val_metrics["val_refined_cos"]) if val_metrics["val_refined_cos"] > 0 else val_metrics["val_cos"]
        if score > best_score:
            best_score = score
            best_state = {
                "adapter_state_dict": {k: v.detach().cpu().to(torch.float16) for k, v in adapter.state_dict().items()},
                "lora_state_dict": {
                    k: {"lora_a": m.lora_a.detach().cpu().to(torch.float16), "lora_b": m.lora_b.detach().cpu().to(torch.float16), "scale": m.scale}
                    for k, m in lora_modules.items()
                },
                "meta": {
                    "student": args.student,
                    "student_dir": str(student_dir.relative_to(project_root)),
                    "in_dim": in_dim,
                    "out_dim": MINIMAX_H3_TEXT_DIM,
                    "hidden_dim": adapter_hidden,
                    "layer_indices": list(layer_indices),
                    "preserve_input_norm": is_v2,
                    "v2": is_v2,
                    "lora_top_layers": args.lora_top_layers,
                    "lora_rank": args.lora_rank,
                    "n_train": len(train_records),
                    "n_val": len(val_records),
                    **val_metrics,
                    "train_wall_s": round(elapsed, 2),
                },
            }

    out_path = validate_path_under_home(project_root / args.output, allow_missing=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(out_path))
    print(f"[MC-ARA Train] Saved best checkpoint (score={best_score:.5f}) -> {out_path} ({out_path.stat().st_size / (1024**2):.1f} MiB)")
    return 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="PROP-18 / PROP-21 MC-ARA-4B/8B Conditioner Distillation")
    ap.add_argument("--phase", choices=["cache", "train"], required=True)
    ap.add_argument("--student", choices=["4b", "8b"], default="4b")
    ap.add_argument("--v2", action="store_true", help="Enable PROP-21 MC-ARA v2 (norm-preserving Ridge + token_refiner + CKA)")
    ap.add_argument("--corpus-json", default="", help="Optional open-domain corpus JSON from generate_mc_ara_v2_corpus.py")
    ap.add_argument("--teacher-checkpoint", default="models/Comfy-Org-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors")
    ap.add_argument("--dit-refiner-checkpoint", default="models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    ap.add_argument("--cache-dir", default="outputs/mc_ara_cache")
    ap.add_argument("--output", default="outputs/quantized/mc_ara_4b.pt")
    ap.add_argument("--num-text", type=int, default=1100)
    ap.add_argument("--num-vision", type=int, default=100)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr-adapter", type=float, default=4e-4)
    ap.add_argument("--lr-lora", type=float, default=1.5e-4)
    ap.add_argument("--lora-top-layers", type=int, default=6)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--adapter-hidden-dim", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--refiner-weight", type=float, default=0.50)
    ap.add_argument("--cka-weight", type=float, default=0.20)
    ap.add_argument("--ridge-samples", type=int, default=2000)
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(project_root))
    if args.phase == "cache":
        return run_cache_phase(args, project_root)
    return run_train_phase(args, project_root)


if __name__ == "__main__":
    raise SystemExit(main())
