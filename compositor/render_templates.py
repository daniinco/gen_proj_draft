#!/usr/bin/env python3
"""Render procedural single-line Russian license-plate templates."""

from __future__ import annotations

import argparse
from functools import lru_cache
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PIL import Image, ImageDraw, ImageFont

from utils import (
    ALLOWED_LETTERS,
    CYRILLIC_MAP,
    load_config,
    resolve_font,
    sha256_file,
    write_csv,
    write_json,
)


def random_text(rng: random.Random) -> tuple[str, str, str]:
    series_left = rng.choice(ALLOWED_LETTERS)
    digits = f"{rng.randint(0, 999):03d}"
    series_right = "".join(rng.choice(ALLOWED_LETTERS) for _ in range(2))
    region = rng.choice(REGIONS)
    latin = f"{series_left}{digits}{series_right}"
    cyrillic = (
        f"{CYRILLIC_MAP[series_left]}{digits}"
        f"{CYRILLIC_MAP[series_right[0]]}{CYRILLIC_MAP[series_right[1]]}"
    )
    return latin, cyrillic, region


PLATE_SIZE = (480, 104)
RENDER_SCALE = 3
RENDERER_VERSION = "white_plate_v2"
REGIONS = "01 02 03 16 23 25 42 50 52 54 59 61 63 66 70 71 72 74 77 78 86 89 90 96 97 99 102 116 123 150 152 159 161 163 177 178 197 199 750 777 797 799".split()


@lru_cache(maxsize=128)
def glyph_mask(text, font_path, stroke):
    font = (ImageFont.truetype(str(font_path), size=144) if font_path
            else ImageFont.load_default(size=144))
    left, top, right, bottom = font.getbbox(text, stroke_width=stroke)
    padding = 2
    mask = Image.new("L", (right - left + 2 * padding, bottom - top + 2 * padding))
    ImageDraw.Draw(mask).text((padding - left, padding - top), text, font=font,
                              fill=255, stroke_width=stroke, stroke_fill=255)
    return mask.crop(mask.getbbox())


def place_text(plate, text, bounds, color, font_path, stroke=2):
    left, top, right, bottom = (value * RENDER_SCALE for value in bounds)
    mask = glyph_mask(text, font_path, stroke)
    height = bottom - top
    # Give the characters a common baseline, keeping narrow glyphs such as 1 narrow.
    width = min(right - left, max(1, round(height * mask.width / mask.height)))
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    plate.paste(color, ((left + right - width) // 2, bottom - height), mask)


def render_plate(width, height, cyrillic, region, font_path):
    w, h = PLATE_SIZE
    scale = RENDER_SCALE
    paper = (255, 255, 255)
    ink = (8, 8, 9)
    plate = Image.new("RGB", (w * scale, h * scale), paper)
    draw = ImageDraw.Draw(plate)

    def scaled(bounds):
        return tuple(round(value * scale) for value in bounds)

    draw.rounded_rectangle(scaled((2, 2, w - 2, h - 2)), radius=10 * scale,
                           outline=ink, width=3 * scale)
    draw.line(scaled((354, 5, 354, h - 5)), fill=ink, width=3 * scale)
    for center in (23, 457):
        draw.ellipse(scaled((center - 3, 49, center + 3, 55)), fill=ink)

    if len(cyrillic) != 6 or not region.isdigit() or len(region) not in (2, 3):
        raise ValueError("Expected a single-line six-character plate and a two/three-digit region")
    prefix, serial, tail = cyrillic[0], cyrillic[1:4], cyrillic[4:]
    place_text(plate, prefix, (48, 32, 90, 86), ink, font_path)
    for digit, left in zip(serial, (100, 145, 190)):
        place_text(plate, digit, (left, 18, left + 42, 86), ink, font_path)
    for letter, left in zip(tail, (244, 291)):
        place_text(plate, letter, (left, 34, left + 43, 86), ink, font_path)
    place_text(plate, region, (362, 15, 450, 63), ink, font_path)
    place_text(plate, "RUS", (360, 72, 409, 87), ink, font_path, stroke=0)
    draw.rectangle(scaled((414, 69, 451, 88)), fill=ink)
    for row, color in enumerate(("#fcfcfc", "#07549d", "#d9162a")):
        draw.rectangle(scaled((415.25, 70.25 + 5.5 * row, 449.75, 75.75 + 5.5 * row)),
                       fill=color)
    return plate.resize((width, height), Image.Resampling.LANCZOS)


def export_templates(config: dict) -> dict:
    rng = random.Random(config["seed"])
    font_path = resolve_font(bold=False)
    width, height = config["plate_width"], config["plate_height"]
    out_dir = config["templates_dir"]
    train_dir = out_dir / "train"
    h1_dir = out_dir / "h1"
    train_dir.mkdir(parents=True, exist_ok=True)
    h1_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    seen = set()

    def make_unique() -> tuple[str, str, str]:
        for _ in range(10_000):
            latin, cyrillic, region = random_text(rng)
            key = (latin, region)
            if key not in seen:
                seen.add(key)
                return latin, cyrillic, region
        raise RuntimeError("Could not sample unique plate texts")

    for index in range(config["n_train_templates"]):
        latin, cyrillic, region = make_unique()
        template_id = f"tpl_{index:04d}"
        image = render_plate(width, height, cyrillic, region, font_path)
        relative = f"train/{template_id}.png"
        image.save(out_dir / relative)
        rows.append({
            "template_id": template_id,
            "pool": "train",
            "text_latin": latin,
            "text_cyrillic": cyrillic,
            "region": region,
            "path": relative,
            "width": width,
            "height": height,
        })

    for index in range(config["n_h1_templates"]):
        latin, cyrillic, region = make_unique()
        template_id = f"h1_{index:04d}"
        image = render_plate(width, height, cyrillic, region, font_path)
        relative = f"h1/{template_id}.png"
        image.save(out_dir / relative)
        rows.append({
            "template_id": template_id,
            "pool": "h1",
            "text_latin": latin,
            "text_cyrillic": cyrillic,
            "region": region,
            "path": relative,
            "width": width,
            "height": height,
        })

    write_csv(out_dir / "templates.csv", rows)
    summary = {
        "plate_size": [width, height],
        "font": Path(font_path).name,
        "font_sha256": sha256_file(Path(font_path)),
        "renderer": RENDERER_VERSION,
        "train_templates": config["n_train_templates"],
        "h1_templates": config["n_h1_templates"],
        "seed": config["seed"],
    }
    write_json(out_dir / "templates_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    summary = export_templates(config)
    print(
        f"Templates: {summary['train_templates']} train + "
        f"{summary['h1_templates']} H1 → {config['templates_dir']}"
    )


if __name__ == "__main__":
    main()
