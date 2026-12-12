#!/usr/bin/env python3
"""Render procedural single-line Russian license-plate templates."""

from __future__ import annotations

import argparse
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
    write_csv,
    write_json,
)


def random_text(rng: random.Random) -> tuple[str, str, str]:
    series_left = rng.choice(ALLOWED_LETTERS)
    digits = f"{rng.randint(0, 999):03d}"
    series_right = "".join(rng.choice(ALLOWED_LETTERS) for _ in range(2))
    region_len = 3 if rng.random() < 0.35 else 2
    region = f"{rng.randint(1, 199):0{region_len}d}" if region_len == 3 else f"{rng.randint(1, 99):02d}"
    latin = f"{series_left}{digits}{series_right}"
    cyrillic = (
        f"{CYRILLIC_MAP[series_left]}{digits}"
        f"{CYRILLIC_MAP[series_right[0]]}{CYRILLIC_MAP[series_right[1]]}"
    )
    return latin, cyrillic, region


def fit_font(path: str, text: str, max_width: int, max_height: int, start: int) -> ImageFont.FreeTypeFont:
    size = start
    font = ImageFont.truetype(path, size=size)
    while size > 8:
        bbox = font.getbbox(text)
        width = bbox[2] - bbox[0]
        height = bbox[3] - bbox[1]
        if width <= max_width and height <= max_height:
            return font
        size -= 1
        font = ImageFont.truetype(path, size=size)
    return font


def draw_centered(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.ImageFont,
    fill,
) -> None:
    left, top, right, bottom = box
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = left + (right - left - text_w) / 2 - bbox[0]
    y = top + (bottom - top - text_h) / 2 - bbox[1]
    draw.text((x, y), text, font=font, fill=fill)


def render_plate(width: int, height: int, cyrillic: str, region: str, font_path: str) -> Image.Image:
    # Approximate GOST R 50577 single-line layout in relative units.
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    margin = max(2, round(0.02 * height))
    outer = [margin, margin, width - margin - 1, height - margin - 1]
    draw.rounded_rectangle(outer, radius=max(4, height // 16), outline=(20, 20, 20), width=max(2, height // 32))

    region_left = int(width * 0.72)
    draw.rectangle([region_left, outer[1] + 1, outer[2] - 1, outer[3] - 1], fill=(20, 70, 180))

    # Main series area.
    main_box = (outer[0] + margin, outer[1] + margin, region_left - margin, outer[3] - margin)
    main_font = fit_font(font_path, cyrillic, main_box[2] - main_box[0], int(0.72 * height), start=int(0.62 * height))
    draw_centered(draw, main_box, cyrillic, main_font, fill=(15, 15, 15))

    # Region code.
    flag_h = max(8, int(0.18 * height))
    rus_h = max(10, int(0.18 * height))
    region_top = outer[1] + margin
    region_bottom = outer[3] - margin - flag_h - rus_h - margin
    region_box = (region_left + margin, region_top, outer[2] - margin, region_bottom)
    region_font = fit_font(font_path, region, region_box[2] - region_box[0], region_box[3] - region_box[1], start=int(0.42 * height))
    draw_centered(draw, region_box, region, region_font, fill=(255, 255, 255))

    # RUS label.
    rus_top = region_bottom + 1
    rus_box = (region_left + margin, rus_top, outer[2] - margin, rus_top + rus_h)
    rus_font = fit_font(font_path, "RUS", rus_box[2] - rus_box[0], rus_box[3] - rus_box[1], start=int(0.16 * height))
    draw_centered(draw, rus_box, "RUS", rus_font, fill=(255, 255, 255))

    # Tricolor under RUS.
    flag_top = rus_top + rus_h + 1
    flag_box = [region_left + 2 * margin, flag_top, outer[2] - 2 * margin, min(outer[3] - margin, flag_top + flag_h)]
    if flag_box[3] > flag_box[1] + 3 and flag_box[2] > flag_box[0] + 3:
        band = (flag_box[3] - flag_box[1]) / 3
        colors = [(255, 255, 255), (0, 57, 166), (213, 43, 30)]
        for index, color in enumerate(colors):
            y0 = flag_box[1] + int(round(index * band))
            y1 = flag_box[1] + int(round((index + 1) * band))
            draw.rectangle([flag_box[0], y0, flag_box[2], y1], fill=color)
        draw.rectangle(flag_box, outline=(255, 255, 255), width=1)

    # Thin separator before the region strip.
    draw.line([(region_left, outer[1] + 2), (region_left, outer[3] - 2)], fill=(30, 30, 30), width=max(1, height // 64))
    return image


def export_templates(config: dict) -> dict:
    rng = random.Random(config["seed"])
    font_path = resolve_font(bold=True)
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
        "font": font_path,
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
