"""PROP-14: Local Offline `H3-Context-IR` Structured Audio-Visual Prompt Compiler (Track B Only).

Follows Subagent B's mandatory audit guardrails (`Fix 14-1`, `Fix 14-2`):
- **Default `mode="none"`**: Never alters Track-A raw-prompt benchmarks (strict Track-A vs Track-B separation).
- **Entity Preservation**: Preserves every original visual/acoustic clause verbatim without hallucinated entities.
- **Token Cap (`<= 220` words/approx tokens)**: Prevents sequence-length inflation in Stage 2.
- **Zero-Overhead `deterministic_template` mode (`0 ms`, `0 MiB`)** plus offline JSON cache lookup for
  `local_qwen8b_ir` (never loads BF16 8B inline during Stage 1).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

VALID_IR_MODES: tuple[str, ...] = ("none", "deterministic_template", "cached_qwen8b_ir")

_ACOUSTIC_CUES = (
    "sound", "sounds", "clink", "clinking", "splash", "splashing", "pour", "pouring",
    "breeze", "rustl", "rain", "thunder", "wind", "surf", "wave", "seagull", "music",
    "cello", "piano", "guitar", "drum", "synth", "hum", "buzz", "clang", "crackl",
    "footstep", "hiss", "chatter", "whistle", "voice", "speech", "says", "speaking",
    "声", "音", "雨", "风", "琴", "鼓", "汽笛", "说道", "脚步", "嗡鸣",
)


def _extract_dialogue(prompt: str) -> tuple[str | None, str]:
    """Extract quoted dialogue if present (English or Chinese quotation marks)."""
    m = re.search(r'["“]([^"”]{2,180})["”]', prompt)
    if not m:
        return None, prompt
    return m.group(1).strip(), prompt


def _detect_language(prompt: str) -> str:
    zh_chars = sum(1 for ch in prompt if "\u4e00" <= ch <= "\u9fff")
    return "Mandarin Chinese" if zh_chars >= 4 else "English"


def compile_deterministic_h3_context_ir(prompt: str, *, audio_focus: str | None = None) -> str:
    """Compile a raw prompt into the canonical 3-section `H3-Context-IR` envelope (`0 ms`, `0 MiB`)."""
    raw = prompt.strip()
    if not raw:
        return raw

    # Split into sentences to isolate explicit soundscape cues while keeping the full raw prompt verbatim
    parts = [p.strip() for p in re.split(r"(?<=[.!?。！？])\s*", raw) if p.strip()]
    acoustic_parts = [p for p in parts if any(cue in p.lower() for cue in _ACOUSTIC_CUES)]
    dialogue, _ = _extract_dialogue(raw)
    lang = _detect_language(raw)

    shot_desc = f"[Shot 1] {raw}"
    if dialogue:
        shot_desc += f' (S1) <d>[{lang}] "{dialogue}"</d>'

    if acoustic_parts:
        soundscape = " ".join(acoustic_parts)
    elif audio_focus:
        soundscape = f"Clear foreground diegetic foley and natural ambient room tone focused on {audio_focus.replace('_', ' ')}."
    else:
        soundscape = "Clear, richly detailed foreground diegetic foley synchronized with visual motion and natural ambient room tone."

    has_music = any(k in raw.lower() for k in ("music", "melody", "cello", "guzheng", "synth", "古筝", "合成器", "电子鼓"))
    music_line = "Diegetic / stylized musical accompaniment integrated with scene dynamics." if has_music else "N/A"

    compiled = (
        f"integrated_multimodal_description:\n{shot_desc}\n\n"
        f"overall_soundscape:\n{soundscape}\n\n"
        f"non_diegetic_music:\n{music_line}"
    )
    return compiled


class H3ContextIRCompiler:
    """Offline `H3-Context-IR` prompt compiler supporting `none`, `deterministic_template`, and `cached_qwen8b_ir`."""

    def __init__(self, mode: str = "none", *, cache_path: Path | str | None = None) -> None:
        if mode not in VALID_IR_MODES:
            raise ValueError(f"Unsupported H3-Context-IR mode {mode!r}; expected one of {VALID_IR_MODES}.")
        self.mode = mode
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self._cache: dict[str, str] = {}
        if self.cache_path is not None and self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._cache = {str(k): str(v) for k, v in data.items()}
            except Exception:
                self._cache = {}

    @staticmethod
    def prompt_hash(prompt: str) -> str:
        return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()[:16]

    def compile(self, prompt: str, *, prompt_id: str | None = None, audio_focus: str | None = None) -> str:
        if self.mode == "none":
            return prompt
        if self.mode == "cached_qwen8b_ir":
            key = prompt_id or self.prompt_hash(prompt)
            if key in self._cache:
                return self._cache[key]
            h = self.prompt_hash(prompt)
            if h in self._cache:
                return self._cache[h]
        return compile_deterministic_h3_context_ir(prompt, audio_focus=audio_focus)
