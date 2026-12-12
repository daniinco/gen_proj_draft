#!/usr/bin/env python3
"""Prepare rectified training crops and paired img2img inputs from the fixed train split."""

import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


CANVAS_SIZE = 512
PLATE_SIZE = (480, 104)
LEFT = (CANVAS_SIZE - PLATE_SIZE[0]) // 2
TOP = (CANVAS_SIZE - PLATE_SIZE[1]) // 2
CANVAS_BOX = (LEFT, TOP, LEFT + PLATE_SIZE[0], TOP + PLATE_SIZE[1])
CAPTION = "a front view of a single-line white Russian-style vehicle license plate, black characters"
PROMPT = CAPTION + ", realistic photographed plate, dark border, region field on the right"
LETTERS = "ABEKMHOPCTYX"
RENDER_SCALE = 3
TEMPLATE_RENDERER = "bold_plate_v1"


@dataclass(frozen=True)
class Placement:
    crop_id: str
    frame_id: str
    source_image: str
    source_label: str
    quad: list


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def source_rows(manifest):
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == "train"]
    indexes = {}
    frame_ids = set()
    for row in rows:
        name, frame_id = row["coco_member"], row["frame_id"]
        path = PurePosixPath(name)
        if (path.is_absolute() or path.parts[:1] != ("train",) or ".." in path.parts
                or not re.fullmatch(r"[a-f0-9]{64}", frame_id)):
            raise ValueError(f"Invalid train manifest entry: {name}")
        if name in indexes or frame_id in frame_ids:
            raise ValueError(f"Duplicate train manifest entry: {name}")
        indexes[name] = row
        frame_ids.add(frame_id)
    if not indexes:
        raise ValueError("The manifest has no train rows.")
    return indexes


def plate_quad(segmentation):
    polygons = [part for part in segmentation if len(part) >= 8 and len(part) % 2 == 0]
    if len(polygons) != 1:
        return None
    points = np.reshape(polygons[0], (-1, 2)).astype(np.float32)
    if not np.isfinite(points).all():
        return None
    hull = cv2.convexHull(points)
    perimeter = cv2.arcLength(hull, True)
    quad = cv2.approxPolyDP(hull, .025 * perimeter, True).reshape(-1, 2)
    if len(quad) != 4 or cv2.contourArea(quad) < 150:
        return None
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    edge = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    first = quad[[edge, (edge + 1) % 4]]
    second = quad[[(edge + 2) % 4, (edge + 3) % 4]]
    top, bottom = sorted((first, second), key=lambda pair: pair[:, 1].mean())
    top, bottom = (pair[np.argsort(pair[:, 0])] for pair in (top, bottom))
    result = np.asarray([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)
    if not cv2.isContourConvex(result):
        return None
    return result


def rectify(frame, quad):
    heights = np.linalg.norm(quad[[0, 1]] - quad[[3, 2]], axis=1)
    widths = np.linalg.norm(quad[[0, 3]] - quad[[1, 2]], axis=1)
    width, height = float(widths.mean()), float(heights.mean())
    if width < 48 or height < 12 or not 2.7 <= width / height <= 6.5:
        return None, "small_or_aspect_ratio"
    if (quad[:, 0].min() < -1 or quad[:, 1].min() < -1
            or quad[:, 0].max() > frame.shape[1] or quad[:, 1].max() > frame.shape[0]):
        return None, "out_of_frame"
    w, h = PLATE_SIZE
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    transform = cv2.getPerspectiveTransform(quad, corners)
    crop = cv2.warpPerspective(frame, transform, PLATE_SIZE, flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    center = hsv[8:-8, 24:-24]
    if np.percentile(center[:, :, 1], 75) > 85 or np.percentile(center[:, :, 2], 65) < 65:
        return None, "color_or_dark"
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), None


def canvas(plate):
    image = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), (96, 96, 96))
    image.paste(plate, (LEFT, TOP))
    return image


def read_crops(archive, manifest, output):
    frames = source_rows(manifest)
    placements = []
    stats = Counter()
    output.mkdir()
    with ZipFile(archive) as source:
        coco = json.loads(source.read("train/_annotations.coco.json"))
        annotations = defaultdict(list)
        for item in coco["annotations"]:
            annotations[item["image_id"]].append(item)
        visited = set()
        for image in sorted(coco["images"], key=lambda row: row["file_name"]):
            member = f"train/{image['file_name']}"
            if member not in frames:
                continue
            visited.add(member)
            row = frames[member]
            frame_id = row["frame_id"]
            payload = source.read(member)
            if hashlib.sha256(payload).hexdigest() != frame_id:
                raise ValueError(f"Image hash differs from frozen train manifest: {frame_id}")
            frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (image["height"], image["width"]):
                raise ValueError(f"COCO image dimensions do not match: {frame_id}")
            frame_items = sorted(annotations[image["id"]], key=lambda ann: ann["id"])
            for item in frame_items:
                stats["annotations_seen"] += 1
                segmentation = item.get("segmentation")
                if not isinstance(segmentation, list) or not segmentation:
                    stats["no_polygon"] += 1
                    continue
                quad = plate_quad(segmentation)
                if quad is None:
                    stats["invalid_quad"] += 1
                    continue
                crop, skip = rectify(frame, quad)
                if skip:
                    stats[skip] += 1
                    continue
                crop_id = f"{frame_id}_{item['id']}"
                canvas(crop).save(output / f"{crop_id}.jpg", quality=94, subsampling=0)
                placements.append(Placement(crop_id, frame_id, row["image"], row["label"],
                                            quad.astype(float).round(3).tolist()))
        if visited != frames.keys():
            raise ValueError(f"{len(frames.keys() - visited)} train frames are absent from the COCO export.")
    if not placements:
        raise ValueError("No usable rectified train crops were found.")
    save_jsonl(output / "metadata.jsonl",
               ({"file_name": f"{placement.crop_id}.jpg", "text": CAPTION} for placement in placements))
    return placements, {"train_frames": len(frames), **stats}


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


def place_text(plate, text, bounds, color, font_path, stroke=5):
    left, top, right, bottom = (value * RENDER_SCALE for value in bounds)
    mask = glyph_mask(text, font_path, stroke)
    height = bottom - top
    # Give the characters a common baseline, keeping narrow glyphs such as 1 narrow.
    width = min(right - left, max(1, round(height * mask.width / mask.height)))
    mask = mask.resize((width, height), Image.Resampling.LANCZOS)
    plate.paste(color, ((left + right - width) // 2, bottom - height), mask)


def render_plate(rng, index, font_path):
    w, h = PLATE_SIZE
    scale = RENDER_SCALE
    brightness = rng.randint(226, 249)
    paper = tuple(min(255, round(246 + (brightness - 226) / 3) + rng.randint(-3, 3))
                  for _ in range(3))
    ink = (8, 8, 9)
    plate = Image.new("RGB", (w * scale, h * scale), paper)
    draw = ImageDraw.Draw(plate)

    def scaled(bounds):
        return tuple(round(value * scale) for value in bounds)

    draw.rounded_rectangle(scaled((2, 2, w - 2, h - 2)), radius=16 * scale,
                           outline=ink, width=6 * scale)
    draw.line(scaled((354, 5, 354, h - 5)), fill=ink, width=3 * scale)
    for center in (23, 457):
        draw.ellipse(scaled((center - 7, 45, center + 7, 59)), fill=ink)

    # A fictitious region and a unique serial keep the supplied templates distinct.
    prefix = rng.choice(LETTERS)
    serial = (index * 137 + 271) % 1000
    tail = "".join(rng.choices(LETTERS, k=2))
    place_text(plate, prefix, (48, 32, 90, 86), ink, font_path)
    for digit, left in zip(f"{serial:03d}", (100, 145, 190)):
        place_text(plate, digit, (left, 18, left + 42, 86), ink, font_path)
    for letter, left in zip(tail, (244, 291)):
        place_text(plate, letter, (left, 34, left + 43, 86), ink, font_path)
    for left in (367, 404):
        place_text(plate, "0", (left, 15, left + 34, 63), ink, font_path)
    place_text(plate, "RUS", (360, 72, 409, 87), ink, font_path, stroke=2)
    draw.rectangle(scaled((414, 69, 451, 88)), fill=ink)
    for row, color in enumerate(("#fcfcfc", "#07549d", "#d9162a")):
        draw.rectangle(scaled((415.25, 70.25 + 5.5 * row, 449.75, 75.75 + 5.5 * row)),
                       fill=color)
    return plate.resize((w, h), Image.Resampling.LANCZOS)


def write_templates(placements, output, count, seed, font_path):
    output.mkdir()
    rng = random.Random(seed)
    # Spread cases across distinct vehicle frames before repeating any of them.
    by_frame = {}
    for item in placements:
        by_frame.setdefault(item.frame_id, item)
    backgrounds = list(by_frame.values())
    rng.shuffle(backgrounds)
    caption_rows = []
    cases = []
    for index in range(count):
        placement = backgrounds[index % len(backgrounds)]
        case_seed = rng.randrange(2**32)
        case_id = f"plate_{index:05d}"
        filename = f"{case_id}.png"
        plate = render_plate(random.Random(case_seed), index, font_path)
        canvas(plate).save(output / filename)
        caption_rows.append({"file_name": filename, "text": CAPTION})
        cases.append({
            "case_id": case_id, "template": f"img2img_templates/{filename}", "prompt": PROMPT,
            "seed": case_seed, "split": "train", "frame_id": placement.frame_id,
            "image": placement.source_image, "label": placement.source_label,
            "quad_xy": placement.quad, "canvas_box_xyxy": CANVAS_BOX,
        })
    save_jsonl(output / "metadata.jsonl", caption_rows)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--templates", type=int, default=400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    if not 1 <= args.templates <= 1000:
        parser.error("--templates must be between 1 and 1000")
    if args.out.exists():
        parser.error("Choose a new --out directory.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        placements, stats = read_crops(args.archive, args.manifest, bundle / "lora_train")
        cases = write_templates(placements, bundle / "img2img_templates",
                                args.templates, args.seed, args.font)
        save_jsonl(bundle / "cases.jsonl", cases)
        summary = {
            "archive_sha256": sha256(args.archive), "split_manifest_sha256": sha256(args.manifest),
            "seed": args.seed, "canvas_px": CANVAS_SIZE, "plate_box_xyxy": CANVAS_BOX,
            "template_renderer": TEMPLATE_RENDERER,
            "real_crops": len(placements), "template_count": len(cases),
            "distinct_backgrounds": len({case["frame_id"] for case in cases}),
            "font_sha256": sha256(args.font) if args.font else None, "crop_statistics": stats,
        }
        (bundle / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        bundle.rename(args.out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
