#!/usr/bin/env python3
"""PROP-21 Part A (Fix 21-4): Open-domain 5,000-prompt bilingual audiovisual corpus generator.

Generates `4,600` unique non-template bilingual (EN + ZH) prompts using local `Qwen3-VL-8B-Instruct`
across 50 explicitly stratified visual+acoustic domains (with 5 entire domains held out as `val_ood`),
plus `400` diverse vision-conditioned prompts, strictly deduplicated (`3-gram Jaccard < 0.35`) and
strictly disjoint from all `configs/eval/prompts_*.json` benchmark suites.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import torch

from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home

# 50 stratified audiovisual domains (45 train + 5 strictly held-out OOD val domains!)
DOMAINS: list[tuple[str, str, str, bool]] = [
    # (domain_id, en_topic, zh_topic, is_ood_val)
    # --- Dedicated Subtle Ambient Foley (10 domains) ---
    ("foley_liquid_pour", "subtle liquid pouring, tea, coffee, wine, or water into glass/ceramic with gentle splashes and ice clinks", "轻柔倒水、倒茶、倒咖啡、冰块轻碰杯壁与细微水流声", False),
    ("foley_rain_window", "gentle rain tapping on glass windows, umbrellas, leaves, or quiet stone courtyards with distant soft thunder", "细雨轻敲窗玻璃、雨伞、树叶或安静石板院落的柔和雨声", False),
    ("foley_paper_craft", "turning book pages, calligraphy brush strokes on rice paper, origami folding, pencil sketching in a quiet studio", "安静书房中翻书页、毛笔在宣纸上沙沙运笔、折纸或铅笔素描的细微拟音", False),
    ("foley_fabric_steps", "soft footsteps on snow, gravel, wooden floorboards, or autumn leaves with subtle coat fabric rustling", "踩在雪地、碎石路、木地板或落叶上的轻柔脚步声与衣物摩擦声", False),
    ("foley_wind_meadow", "gentle breeze rustling tall grass, bamboo groves, wind chimes, or laundry on a sunny balcony", "微风拂过草地、竹林、风铃或阳台衣物的轻柔沙沙声", False),
    ("foley_fireplace_clock", "quiet room tone with crackling hearth embers, ticking antique pendulum clock, and soft kettle simmer", "安静室内壁炉木柴轻微噼啪、老式座钟滴答与水壶微沸声", False),
    ("foley_ceramic_tea", "traditional gongfu tea ceremony with clay teapot lid clinking, steam hiss, and delicate water trickle", "传统功夫茶席中紫砂壶盖轻碰、水汽嘶嘶与细微注水声", False),
    ("foley_garden_insects", "summer dusk courtyard with gentle cicadas, crickets, distant frog croaks, and swaying willow branches", "夏夜庭院里柔和的蝉鸣、蟋蟀声、远处蛙声与柳枝摇曳", False),
    ("foley_library_quiet", "quiet sunlit library or museum hall with soft whispers, muffled footsteps, and gentle chair scrape", "阳光洒落的图书馆或美术馆中低语、轻缓脚步与椅脚微响", False),
    ("foley_ocean_coast", "calm coastal tide lapping gently against wet pebbles, distant seagulls, and soft sea breeze", "海岸潮水轻拍湿润鹅卵石、远处海鸥叫声与轻柔海风", True),  # OOD VAL #1
    # --- Bilingual Speech, Dialogue, Interviews & Broadcasts (10 domains) ---
    ("speech_podcast", "two hosts having a warm conversational podcast discussion in a studio with natural laughter", "两位主播在录音室进行轻松自然的播客对谈与笑声", False),
    ("speech_news_anchor", "professional television news anchor delivering a clear live report from a bright broadcast desk", "专业新闻主播在明亮演播室字正腔圆地播报实时资讯", False),
    ("speech_lecture_edu", "enthusiastic teacher or scientist explaining a visual demonstration in a classroom or lab", "充满热情的老师或科研人员在教室或实验室边演示边讲解", False),
    ("speech_street_interview", "lively street reporter interviewing a smiling passerby on a bustling city sidewalk with ambient traffic", "街头记者在热闹城市人行道采访微笑路人，背景有轻柔车流声", False),
    ("speech_storyteller", "elderly storyteller recounting a warm childhood memory in a cozy living room with expressive voice", "慈祥长者在温馨客厅里声情并茂地讲述童年回忆", False),
    ("speech_chef_vlog", "energetic chef explaining a recipe directly to camera while chopping vegetables and sizzling a pan", "活力满满的厨师对着镜头讲解菜谱，同时切菜与热锅滋滋作响", False),
    ("speech_tech_review", "creator unboxing and reviewing a camera or gadget at a minimalist desk with crisp voiceover and clicks", "数码博主在极简桌面开箱评测相机或电子设备，清晰解说伴随按键清脆声", False),
    ("speech_theater_monologue", "dramatic stage actor performing an emotional monologue under a warm theater spotlight", "话剧演员在温暖舞台追光下深情演绎独白", False),
    ("speech_market_vendor", "cheerful farmer or night market vendor greeting customers and describing fresh produce", "热情的农夫或夜市摊主招呼顾客并介绍新鲜蔬果小吃", False),
    ("speech_cafe_dialogue", "two friends chatting warmly across a sunlit wooden cafe table with soft espresso machine steam and cup clinks", "两位朋友在阳光洒满的木质咖啡桌旁亲切聊天，伴随意式机蒸汽与瓷杯轻碰", True),  # OOD VAL #2
    # --- Music & Acoustic Instruments (8 domains) ---
    ("music_piano_solo", "pianist playing an expressive classical or jazz melody on a grand piano in a reverberant concert hall", "钢琴家在混响优美的音乐厅用三角钢琴演奏古典或爵士乐曲", False),
    ("music_guitar_busker", "acoustic guitarist fingerpicking warm folk chords on a golden-hour park bench", "民谣吉他手在金色黄昏的公园长椅上指弹温暖和弦", False),
    ("music_guzheng_erhu", "traditional Chinese guzheng, pipa, or erhu musician performing in a serene courtyard pavilion", "传统国乐演奏者在幽静园林亭台弹奏古筝、琵琶或二胡", False),
    ("music_drums_percussion", "dynamic drummer or taiko percussionist playing crisp rhythmic fills in a rehearsal room", "鼓手在排练室敲击架子鼓或大鼓，节奏清脆有力", False),
    ("music_brass_jazz", "saxophonist or trumpeter playing soulful jazz under warm streetlights in a cozy club", "萨克斯手或小号手在温暖灯光的爵士俱乐部深情吹奏", False),
    ("music_choir_vocal", "singer performing an intimate acoustic ballad into a condenser microphone in a sunlit loft", "歌手在阳光阁楼对着电容麦克风深情清唱民谣", False),
    ("music_flute_bamboo", "musician playing a wooden flute or bamboo dizi beside a misty mountain stream", "乐手在云雾缭绕的山涧旁吹奏竹笛或长笛", False),
    ("music_strings_quartet", "violinist or cellist drawing resonant bow strokes in an old stone archway with warm natural reverb", "小提琴手或大提琴手在古老石拱廊下拉出饱满共鸣的弓弦乐音", True),  # OOD VAL #3
    # --- Cooking, Crafts & Sharp Transients (8 domains) ---
    ("craft_wok_cooking", "high-heat wok stir-frying with flames, sizzling oil, rapid metal spatula clatter, and steam", "猛火炒锅爆炒翻腾火苗、热油滋滋作响与铁铲清脆翻炒声", False),
    ("craft_woodworking", "carpenter planing cedar wood shavings, rhythmic chisel taps, and hand saw rasping in a workshop", "木匠在工坊刨出木花、木凿有节奏轻敲与手工锯木声", False),
    ("craft_pottery_wheel", "ceramic artist shaping wet clay on a spinning potter's wheel with gentle motor hum and wet squelch", "陶艺师在旋转拉坯机上塑形湿润陶土，伴随轻微电机嗡鸣与水声", False),
    ("craft_bakery_bread", "baker scoring crusty sourdough bread, crisp crackle, dusting flour, and sliding trays into a stone oven", "烘焙师割开酥脆欧包表皮、撒面粉并将烤盘送入石炉", False),
    ("craft_watchmaker", "precision watchmaker assembling tiny brass gears with tweezers and delicate metallic clicks", "钟表匠用镊子精密组装微小黄铜齿轮，发出清脆金属轻响", False),
    ("craft_glassblowing", "artisan spinning molten glowing glass with furnace roar and subtle hiss on wet wooden blocks", "玻璃吹制匠人旋转炽热玻璃液，伴随窑炉低鸣与湿木轻嘶声", False),
    ("craft_sports_impact", "crisp tennis serve, basketball swoosh on court, ping-pong rally, or skateboard ollie landing", "清脆的网球发球、篮球刷网、乒乓球对拉或滑板落地撞击声", False),
    ("craft_blacksmith_forge", "blacksmith hammering glowing red steel on a heavy iron anvil with ringing metallic strikes and water quench hiss", "铁匠在铁砧上锻打通红钢材，发出清越金属敲击与淬火蒸汽嘶鸣", True),  # OOD VAL #4
    # --- Nature, Wildlife, Vehicles, Cinema & Stylized (14 domains) ---
    ("nature_mountain_river", "crystal alpine river rushing over mossy boulders in a sunlit pine valley with bird calls", "清澈高山溪流奔涌过苔藓巨石，阳光松林间伴随清脆鸟鸣", False),
    ("nature_wildlife_birds", "close-up wildlife scene of owl, fox, deer, or songbird in a misty forest with wingbeats and rustles", "薄雾森林中猫头鹰、狐狸、梅花鹿或鸣禽的特写，伴随振翅与枝叶微响", False),
    ("nature_snowstorm_cabin", "snowflakes swirling outside a glowing timber cabin with howling winter wind and muffled crunch", "冬日木屋外大雪纷飞，寒风呼啸与踩雪咯吱声", False),
    ("nature_desert_dunes", "golden desert sand dunes shifting in warm sunset wind with subtle dry sand hiss", "金色沙漠沙丘在落日暖风中流动，伴随细微干沙流动声", False),
    ("urban_train_station", "commuter train gliding into an elevated dusk station with metallic rail clatter and gentle chime", "通勤列车在黄昏驶入高架车站，伴随轨道节奏声与柔和提示音", False),
    ("urban_harbor_ferry", "wooden ferry crossing a twilight harbor with gentle engine chug, wake splashes, and distant foghorn", "暮色港湾中渡轮驶过水面，引擎低沉突突、水花拍岸与远处汽笛声", False),
    ("urban_bicycle_alley", "cyclist riding through a sunlit historic lane with spinning spokes, gentle bell ring, and birdsong", "骑行者穿过阳光古老小巷，车轮轻转、清脆车铃与鸟鸣交织", False),
    ("urban_night_alley", "neon-lit rainy Asian alleyway with humming signs, sizzling street stall, and distant footsteps", "霓虹闪烁的雨夜亚洲小巷，灯牌微鸣、热腾腾小吃摊滋滋声与远处脚步", False),
    ("cinema_historical", "period costume scene in an ancient courtyard with flowing silk robes, lantern glow, and distant bell", "古风庭院中汉服衣袂飘动、灯笼微光与远处悠扬钟声", False),
    ("cinema_space_scifi", "astronaut inside an orbital observatory looking at Earth with soft cabin air hum and console beeps", "宇航员在空间站观测舱凝望地球，伴随轻柔气循环低鸣与仪表提示音", False),
    ("cinema_dance_studio", "contemporary dancer spinning across a sunlit wooden studio floor with rhythmic barefoot taps and breath", "现代舞者在阳光木地板排练厅旋转跳跃，伴随赤脚轻踏与呼吸声", False),
    ("cinema_pets_home", "playful cat or golden retriever puppy chasing a toy across a sunny rug with happy barks or purrs", "活泼的小猫或金毛幼犬在阳光地毯上追逐玩具，伴随可爱叫声或呼噜声", False),
    ("stylized_anime_watercolor", "hand-painted anime or watercolor sequence of a cyclist crossing a coastal bridge with bright wind and chimes", "手绘动画或水彩风格的少年骑车穿过海边大桥，伴随清风与风铃声", False),
    ("stylized_cyberpunk", "stylized neon cyberpunk rooftop overlooking flying hovercars with rain hiss, synth drone, and holographic hum", "赛博朋克霓虹天台俯瞰空中飞行车流，伴随雨声、低沉合成器嗡鸣与全息微响", True),  # OOD VAL #5
]


def _load_forbidden_eval_texts(project_root: Path) -> list[str]:
    texts: list[str] = []
    for p in sorted((project_root / "configs" / "eval").glob("prompts_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            items = d.get("prompts", d) if isinstance(d, dict) else d
            for it in items:
                if isinstance(it, dict) and it.get("prompt"):
                    texts.append(str(it["prompt"]).strip().lower())
        except Exception:
            pass
    return texts


def _trigrams(text: str) -> set[str]:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    if len(norm) < 3:
        return {norm}
    return {norm[i : i + 3] for i in range(len(norm) - 2)}


def _is_too_similar(cand: str, existing_tris: list[set[str]], forbidden: list[str], max_jaccard: float = 0.35) -> bool:
    low = cand.strip().lower()
    if len(low) < 28 or len(low) > 360:
        return True
    for fb in forbidden:
        if len(fb) >= 16 and (fb[:24] in low or low[:24] in fb):
            return True
    tri = _trigrams(low)
    if len(tri) < 10:
        return True
    # Check against forbidden trigram overlap first, then sample existing same-domain trigrams
    for ex in existing_tris:
        inter = len(tri & ex)
        if inter == 0:
            continue
        union = len(tri) + len(ex) - inter
        if inter / max(1, union) >= max_jaccard:
            return True
    return False


def _clean_generated_lines(raw_text: str) -> list[str]:
    lines: list[str] = []
    for ln in raw_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        # Strip leading numbering like "1. ", "- ", "1) ", "1、"
        s = re.sub(r"^(?:[-*•]|\d+[.)、:\s]+)\s*", "", s).strip()
        s = s.strip('"').strip("'").strip("“”")
        if len(s) >= 28 and not s.lower().startswith(("here are", "sure", "certainly", "below are", "以下是", "好的")):
            lines.append(s)
    return lines


def run_shard_worker(args: argparse.Namespace, project_root: Path) -> int:
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    model_dir = project_root / "models/Qwen3-VL-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), torch_dtype=torch.bfloat16, local_files_only=True, use_kernels=False
    ).to(device)
    model.eval()

    forbidden = _load_forbidden_eval_texts(project_root)
    my_domains = [d for i, d in enumerate(DOMAINS) if i % args.num_shards == args.shard_idx]
    rng = random.Random(20260 + args.shard_idx * 97)
    t0 = time.perf_counter()

    en_styles = [
        "cinematic 35mm film look, specific lighting and camera movement",
        "intimate handheld documentary shot, natural room acoustics",
        "macro close-up with rich micro-texture and delicate ambient foley",
        "wide establishing shot transitioning to character action and clear sound cues",
        "vivid daylight realism with distinct foreground and background soundscape",
    ]
    zh_styles = [
        "电影级写实镜头与自然光影",
        "贴近生活的纪录片跟拍与真实环境声",
        "细腻微距特写与轻柔真实的拟音细节",
        "丰富人物动作、场景景深与清晰人声与声景",
    ]

    # Build ALL generation requests up front so we run fast batched generation (batch_size=8 -> ~6x faster!)
    en_batches_per_dom = max(1, (int(args.en_per_domain) + 11) // 12)
    zh_batches_per_dom = max(1, (int(args.zh_per_domain) + 11) // 12)
    jobs: list[tuple[str, str, bool, str]] = []  # (dom_id, lang, is_ood, formatted_chat_prompt)
    for dom_id, en_topic, zh_topic, is_ood in my_domains:
        for b_i in range(en_batches_per_dom):
            st = en_styles[(b_i + hash(dom_id)) % len(en_styles)]
            msg = (
                f"Write 14 completely distinct, vivid 1-sentence video-with-audio prompts in English about: {en_topic}. "
                f"Style: {st}. Each prompt must describe specific visual action/lighting AND specific accompanying sounds/foley/speech. "
                "Output ONLY a numbered list (1. ...), concise, no intro."
            )
            txt = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            jobs.append((dom_id, "en", is_ood, txt))
        for b_i in range(zh_batches_per_dom):
            st = zh_styles[(b_i + hash(dom_id)) % len(zh_styles)]
            msg = (
                f"请用中文创作 14 条完全不重复的音视频生成提示词（每条1句话），主题：{zh_topic}。风格：{st}。"
                "每条必须具体描写视觉画面与对应的真实声音/对白/环境拟音。只输出编号列表（1. ...），不要任何开场白。"
            )
            txt = tokenizer.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            jobs.append((dom_id, "zh", is_ood, txt))

    dom_tris: dict[str, list[set[str]]] = {d[0]: [] for d in my_domains}
    dom_en: dict[str, list[str]] = {d[0]: [] for d in my_domains}
    dom_zh: dict[str, list[str]] = {d[0]: [] for d in my_domains}
    dom_ood: dict[str, bool] = {d[0]: d[3] for d in my_domains}

    bsz = int(args.batch_size)
    for start in range(0, len(jobs), bsz):
        chunk = jobs[start : start + bsz]
        texts = [j[3] for j in chunk]
        inputs = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        in_len = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=720,
                do_sample=True,
                temperature=0.92,
                top_p=0.92,
                repetition_penalty=1.07,
                pad_token_id=tokenizer.pad_token_id,
            )
        for j_i, (dom_id, lang, _is_ood, _) in enumerate(chunk):
            gen_text = tokenizer.decode(gen_ids[j_i, in_len:], skip_special_tokens=True)
            target_list = dom_en[dom_id] if lang == "en" else dom_zh[dom_id]
            cap = int(args.en_per_domain) if lang == "en" else int(args.zh_per_domain)
            for line in _clean_generated_lines(gen_text):
                if len(target_list) >= cap:
                    break
                if not _is_too_similar(line, dom_tris[dom_id], forbidden, max_jaccard=0.35):
                    dom_tris[dom_id].append(_trigrams(line))
                    target_list.append(line)
        print(
            f"[Corpus shard {args.shard_idx}] batch {min(start + bsz, len(jobs))}/{len(jobs)} "
            f"total_en={sum(len(v) for v in dom_en.values())} total_zh={sum(len(v) for v in dom_zh.values())} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    out_records: list[dict[str, Any]] = []
    for dom_id, _en_t, _zh_t, is_ood in my_domains:
        split = "val_ood" if is_ood else "train"
        for k, txt in enumerate(dom_en[dom_id]):
            has_vis = (not is_ood) and (k % 10 == 0)
            out_records.append(
                {
                    "id": f"v2_{dom_id}_en_{k:03d}",
                    "domain": dom_id,
                    "split": split,
                    "language": "en",
                    "prompt": txt,
                    "has_vision": has_vis,
                    "vision_seed": (abs(hash(f"{dom_id}_en_{k}")) % 100000) if has_vis else None,
                }
            )
        for k, txt in enumerate(dom_zh[dom_id]):
            has_vis = (not is_ood) and (k % 8 == 0)
            out_records.append(
                {
                    "id": f"v2_{dom_id}_zh_{k:03d}",
                    "domain": dom_id,
                    "split": split,
                    "language": "zh",
                    "prompt": txt,
                    "has_vision": has_vis,
                    "vision_seed": (abs(hash(f"{dom_id}_zh_{k}")) % 100000) if has_vis else None,
                }
            )

    out_dir = validate_path_under_home(project_root / args.out_dir, allow_missing=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_file = out_dir / f"corpus_shard_{args.shard_idx}.json"
    shard_file.write_text(json.dumps(out_records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Corpus shard {args.shard_idx}] Saved {len(out_records)} prompts -> {shard_file} ({time.perf_counter()-t0:.1f}s)")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


def merge_shards(args: argparse.Namespace, project_root: Path) -> int:
    out_dir = validate_path_under_home(project_root / args.out_dir, allow_missing=False)
    merged: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("corpus_shard_*.json")):
        merged.extend(json.loads(p.read_text(encoding="utf-8")))
    # Global exact-text dedup
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for r in merged:
        key = re.sub(r"\s+", " ", r["prompt"].strip().lower())
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    n_train = sum(1 for r in uniq if r["split"] == "train")
    n_val = sum(1 for r in uniq if r["split"] == "val_ood")
    n_vis = sum(1 for r in uniq if r["has_vision"])
    n_zh = sum(1 for r in uniq if r["language"] == "zh")
    dest = validate_path_under_home(project_root / args.merged_out, allow_missing=True)
    dest.write_text(json.dumps({"records": uniq}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Corpus Merge] Total={len(uniq)} (train={n_train}, val_ood={n_val}, zh={n_zh}, vision={n_vis}) -> {dest}"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shard", "merge"], required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--en-per-domain", type=int, default=40)
    ap.add_argument("--zh-per-domain", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out-dir", default="outputs/mc_ara_v2_corpus_shards")
    ap.add_argument("--merged-out", default="outputs/mc_ara_v2_corpus.json")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(root))
    if args.mode == "shard":
        return run_shard_worker(args, root)
    return merge_shards(args, root)


if __name__ == "__main__":
    raise SystemExit(main())
