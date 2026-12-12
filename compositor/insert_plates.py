#!/usr/bin/env python3
"""Insert plate images into train frames and export YOLO sets for modes B/C/D."""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import yaml

from utils import (
    composite_plate,
    load_coco,
    load_config,
    project_root,
    sha256_file,
    write_csv,
    write_json,
    yolo_box_from_quad,
)


def load_crop_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def quad_from_row(row: dict) -> np.ndarray:
    return np.array(
        [
            [float(row["quad_tl_x"]), float(row["quad_tl_y"])],
            [float(row["quad_tr_x"]), float(row["quad_tr_y"])],
            [float(row["quad_br_x"]), float(row["quad_br_y"])],
            [float(row["quad_bl_x"]), float(row["quad_bl_y"])],
        ],
        dtype=np.float32,
    )


def select_insertions(crop_rows: list[dict], templates: list[dict], config: dict) -> list[dict]:
    rng = random.Random(config["seed"])
    scenes = [row for row in crop_rows if int(row["is_scene"]) == 1]
    closeups = [row for row in crop_rows if int(row["is_scene"]) == 0]
    rng.shuffle(scenes)
    rng.shuffle(closeups)

    chosen = scenes[: config["n_insertions"]]
    if len(chosen) < config["n_insertions"]:
        need = config["n_insertions"] - len(chosen)
        chosen.extend(closeups[:need])
    if len(chosen) < config["n_insertions"]:
        raise ValueError(
            f"Need {config['n_insertions']} insertion slots, found only {len(chosen)} valid quads"
        )
    if len(templates) < config["n_insertions"]:
        raise ValueError(
            f"Need {config['n_insertions']} train templates, found {len(templates)}"
        )

    # One background frame should not appear twice: keep first occurrence.
    unique = []
    seen_frames = set()
    for row in chosen:
        if row["frame_id"] in seen_frames:
            continue
        seen_frames.add(row["frame_id"])
        unique.append(row)
    if len(unique) < config["n_insertions"]:
        # Top up from remaining unused instances on other frames.
        leftover = [
            row for row in scenes + closeups
            if row["frame_id"] not in seen_frames
        ]
        for row in leftover:
            if len(unique) >= config["n_insertions"]:
                break
            seen_frames.add(row["frame_id"])
            unique.append(row)
    if len(unique) < config["n_insertions"]:
        raise ValueError(
            f"After de-duplicating frames, only {len(unique)} insertions remain "
            f"(need {config['n_insertions']}). Lower n_insertions in config.yaml."
        )

    unique = unique[: config["n_insertions"]]
    train_templates = templates[: config["n_insertions"]]
    protocol = []
    for index, (crop_row, template) in enumerate(zip(unique, train_templates)):
        protocol.append({
            "insertion_id": f"ins_{index:04d}",
            "template_id": template["template_id"],
            "template_path": template["path"],
            "instance_id": crop_row["instance_id"],
            "frame_id": crop_row["frame_id"],
            "plate_index": int(crop_row["plate_index"]),
            "is_scene": int(crop_row["is_scene"]),
            "coco_member": crop_row["coco_member"],
            "quad_tl_x": crop_row["quad_tl_x"],
            "quad_tl_y": crop_row["quad_tl_y"],
            "quad_tr_x": crop_row["quad_tr_x"],
            "quad_tr_y": crop_row["quad_tr_y"],
            "quad_br_x": crop_row["quad_br_x"],
            "quad_br_y": crop_row["quad_br_y"],
            "quad_bl_x": crop_row["quad_bl_x"],
            "quad_bl_y": crop_row["quad_bl_y"],
            "image_width": int(crop_row["image_width"]),
            "image_height": int(crop_row["image_height"]),
        })
    return protocol


def write_mode_yaml(path: Path, real_images: str, synthetic_images: str) -> None:
    # detector/data.py accepts a list of image folders for train.
    config = {
        "path": ".",
        "train": [real_images, synthetic_images],
        "val": "real/images/val",
        "test": "real/images/test",
        "names": {0: "license_plate"},
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def labels_after_insertion(label_path: Path, box: tuple, item: dict, config: dict) -> str:
    lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    source_boxes = []
    overlaps = []
    x, y, w, h = box
    for index, line in enumerate(lines):
        cls, cx, cy, bw, bh = map(float, line.split())
        if cls != 0:
            raise ValueError(f"{label_path}: unexpected class {cls}")
        source_boxes.append((cx, cy, bw, bh))
        if abs(cx - x) < (bw + w) / 2 and abs(cy - y) < (bh + h) / 2:
            overlaps.append(index)

    if len(overlaps) == 1:
        target = overlaps[0]
    else:
        # YOLO rows are sorted by coordinates, while plate_index refers to COCO order.
        # Use the annotated object's exact bbox to distinguish overlapping plates.
        member = Path(item["coco_member"])
        folder = member.parts[0]
        images, annotations = load_coco(config["coco_root"], "val" if folder == "valid" else folder)
        image = images[member.name]
        annotation = annotations[image["id"]][int(item["plate_index"])]
        left, top, width, height = annotation["bbox"]
        iw, ih = image["width"], image["height"]
        right, bottom = min(left + width, iw), min(top + height, ih)
        left, top = max(left, 0), max(top, 0)
        original = ((left + right) / (2 * iw), (top + bottom) / (2 * ih),
                    (right - left) / iw, (bottom - top) / ih)
        matches = [i for i, source in enumerate(source_boxes)
                   if np.allclose(source, original, rtol=0, atol=1e-6)]
        if len(matches) != 1:
            raise ValueError(f"{label_path}: cannot identify original box for {item['instance_id']}")
        target = matches[0]

    lines[target] = "0 " + " ".join(f"{value:.6f}" for value in box)
    return "\n".join(lines) + "\n"


def render_frames(
    mode: str,
    protocol: list[dict],
    plate_lookup: dict[str, Path],
    config: dict,
    synth_root: Path,
) -> None:
    detector_root = config["detector_data"]
    images_dir = synth_root / "images"
    labels_dir = synth_root / "labels"
    images_dir.mkdir(parents=True)
    labels_dir.mkdir(parents=True)

    real_root = detector_root / "real"
    root = project_root()
    rows = []
    for item in protocol:
        frame_id = item["frame_id"]
        background_path = real_root / "images" / "train" / f"{frame_id}.jpg"
        if not background_path.exists():
            matches = list((real_root / "images" / "train").glob(f"{frame_id}.*"))
            if not matches:
                raise FileNotFoundError(f"Missing real train frame for {frame_id}")
            background_path = matches[0]
        background = cv2.imread(str(background_path), cv2.IMREAD_COLOR)
        if background is None:
            raise FileNotFoundError(background_path)

        template_id = item["template_id"]
        plate_path = plate_lookup[template_id].absolute()
        plate = cv2.imread(str(plate_path), cv2.IMREAD_COLOR)
        if plate is None:
            raise FileNotFoundError(plate_path)

        quad = quad_from_row(item)
        composited = composite_plate(
            background,
            plate,
            quad,
            feather_px=config["feather_px"],
            brightness_match=config["brightness_match"],
        )
        out_name = f"{item['insertion_id']}_{frame_id[:12]}.jpg"
        out_image = images_dir / out_name
        out_label = labels_dir / f"{Path(out_name).stem}.txt"
        if not cv2.imwrite(str(out_image), composited, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise RuntimeError(f"Failed to write {out_image}")

        height, width = composited.shape[:2]
        box = yolo_box_from_quad(quad, width, height)
        original_label = real_root / "labels" / "train" / f"{frame_id}.txt"
        out_label.write_text(labels_after_insertion(original_label, box, item, config), encoding="utf-8")
        source = plate_path.relative_to(root) if plate_path.is_relative_to(root) else plate_path
        rows.append({
            **item,
            "mode": mode,
            "plate_source": str(source),
            "output_image": str(out_image.relative_to(synth_root.parent)),
            "output_label": str(out_label.relative_to(synth_root.parent)),
            "output_sha256": sha256_file(out_image),
        })

    write_csv(synth_root / "insertions.csv", rows)


def export_mode(
    mode: str, protocol: list[dict], plate_lookup: dict[str, Path], config: dict,
) -> dict:
    detector_root = config["detector_data"]
    synth_root = detector_root / f"synthetic_{mode}"
    yaml_name = detector_root / f"{mode}.yaml"
    with TemporaryDirectory(dir=detector_root) as scratch:
        stage = Path(scratch) / synth_root.name
        previous = Path(scratch) / "previous"
        render_frames(mode, protocol, plate_lookup, config, stage)
        staged_yaml = Path(scratch) / yaml_name.name
        write_mode_yaml(staged_yaml, "real/images/train", f"{synth_root.name}/images")
        if synth_root.exists():
            synth_root.rename(previous)
        try:
            stage.rename(synth_root)
            staged_yaml.replace(yaml_name)
        except OSError:
            if not stage.exists():
                synth_root.rename(stage)
            if previous.exists():
                previous.rename(synth_root)
            raise
    return {
        "mode": mode,
        "frames": len(protocol),
        "yaml": str(yaml_name.relative_to(project_root())),
        "synthetic_dir": str(synth_root.relative_to(project_root())),
    }


def build_protocol(config: dict) -> list[dict]:
    crop_rows = load_crop_rows(config["crops_dir"] / "crops_manifest.csv")
    with (config["templates_dir"] / "templates.csv").open(newline="", encoding="utf-8") as stream:
        templates = [row for row in csv.DictReader(stream) if row["pool"] == "train"]
    protocol = select_insertions(crop_rows, templates, config)
    insertions_dir = config["insertions_dir"]
    insertions_dir.mkdir(parents=True, exist_ok=True)
    write_csv(insertions_dir / "insertion_protocol.csv", protocol)
    write_json(
        insertions_dir / "insertion_protocol_summary.json",
        {
            "n_insertions": len(protocol),
            "scene_insertions": sum(int(row["is_scene"]) for row in protocol),
            "closeup_insertions": sum(1 - int(row["is_scene"]) for row in protocol),
            "seed": config["seed"],
            "feather_px": config["feather_px"],
            "brightness_match": config["brightness_match"],
        },
    )
    return protocol


def plate_sources_for_mode(mode: str, protocol: list[dict], config: dict, generations: Path | None) -> dict[str, Path]:
    if mode == "B":
        root = config["templates_dir"]
        return {
            item["template_id"]: root / item["template_path"]
            for item in protocol
        }
    if generations is None:
        raise ValueError(f"Mode {mode} requires --generations directory from Role 2")
    lookup = {}
    for item in protocol:
        template_id = item["template_id"]
        matches = list(generations.glob(f"{template_id}.*"))
        if not matches:
            matches = list(generations.glob(f"*{template_id}*.*"))
        if not matches:
            raise FileNotFoundError(
                f"{mode}: missing generation for template {template_id} in {generations}"
            )
        lookup[template_id] = matches[0]
    return lookup


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument(
        "--mode",
        choices=("B", "C", "D", "protocol"),
        default="B",
        help="protocol = only freeze insertion slots; B uses procedural templates; "
             "C/D expect --generations from Role 2",
    )
    parser.add_argument(
        "--generations",
        type=Path,
        help="Directory with Role 2 outputs named by template_id (required for C/D)",
    )
    args = parser.parse_args()
    config = load_config(args.config)

    protocol_path = config["insertions_dir"] / "insertion_protocol.csv"
    if args.mode == "protocol" or not protocol_path.exists():
        protocol = build_protocol(config)
        print(f"Protocol: {len(protocol)} insertions → {protocol_path}")
        if args.mode == "protocol":
            return
    else:
        with protocol_path.open(newline="", encoding="utf-8") as stream:
            protocol = list(csv.DictReader(stream))

    plate_lookup = plate_sources_for_mode(args.mode, protocol, config, args.generations)
    summary = export_mode(args.mode, protocol, plate_lookup, config)
    print(
        f"Mode {summary['mode']}: {summary['frames']} synthetic frames, "
        f"config {summary['yaml']}"
    )


if __name__ == "__main__":
    main()
