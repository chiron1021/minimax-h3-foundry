#!/usr/bin/env python3
"""Render side-by-side 4-frame contact sheets comparing generated MiniMax-H3 `.mp4` videos."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from minimax_h3_foundry.eval.visual_metrics import read_video_frames_np
from minimax_h3_foundry.utils.env_guard import enforce_home_env, validate_path_under_home


def render_contact_sheet(
    video_specs: list[tuple[str, Path]],
    output_path: Path,
    *,
    num_cols: int = 4,
    thumb_width: int = 336,
) -> Path:
    rows_imgs: list[Image.Image] = []
    label_h = 26
    for label, vpath in video_specs:
        frames = read_video_frames_np(vpath)
        n_f = int(frames.shape[0])
        indices = np.linspace(0, max(0, n_f - 1), num_cols).round().astype(int)
        thumbs = []
        for idx in indices:
            im = Image.fromarray(frames[int(idx)])
            tw = thumb_width
            th = max(1, int(round(im.height * (tw / float(im.width)))))
            thumbs.append(im.resize((tw, th), Image.Resampling.BILINEAR))
        row_w = sum(t.width for t in thumbs)
        row_h = thumbs[0].height + label_h
        row = Image.new("RGB", (row_w, row_h), (18, 18, 22))
        draw = ImageDraw.Draw(row)
        draw.text((8, 6), f"{label} ({vpath.name})", fill=(240, 240, 245))
        x = 0
        for t in thumbs:
            row.paste(t, (x, label_h))
            x += t.width
        rows_imgs.append(row)

    total_w = max(r.width for r in rows_imgs)
    total_h = sum(r.height for r in rows_imgs)
    sheet = Image.new("RGB", (total_w, total_h), (12, 12, 16))
    y = 0
    for r in rows_imgs:
        sheet.paste(r, (0, y))
        y += r.height

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(str(output_path))
    return output_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Create side-by-side contact sheet from label=path specs.")
    ap.add_argument("--spec", action="append", required=True, help="LABEL=/path/to/video.mp4")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    enforce_home_env(project_root=str(project_root))
    specs: list[tuple[str, Path]] = []
    for raw in args.spec:
        label, path_s = raw.split("=", 1)
        p = Path(path_s)
        if not p.is_absolute():
            p = project_root / p
        specs.append((label, validate_path_under_home(p, allow_missing=False)))
    out_p = Path(args.output)
    if not out_p.is_absolute():
        out_p = project_root / out_p
    out_p = validate_path_under_home(out_p, allow_missing=True)
    render_contact_sheet(specs, out_p, num_cols=args.cols)
    print(f"Saved contact sheet -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
