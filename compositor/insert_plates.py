#!/usr/bin/env python3
"""Insert plate images into train frames and export YOLO sets for modes B/C/D."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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


def freeze_compositing(protocol: list[dict], config: dict) -> str:
    """Use exactly the same backgrounds, geometry, templates and compositor for B/C/D."""
    root = config["detector_data"]
    with config["manifest"].open(newline="", encoding="utf-8") as stream:
        splits = {row["frame_id"]: row["split"] for row in csv.DictReader(stream)}
    with (config["templates_dir"] / "templates.csv").open(newline="", encoding="utf-8") as stream:
        templates = {row["template_id"]: row for row in csv.DictReader(stream) if row["pool"] == "train"}
    if len(protocol) != config["n_insertions"] or len({r["frame_id"] for r in protocol}) != len(protocol):
        raise ValueError("Insertion count or unique background count differs from the frozen design")
    if {r["template_id"] for r in protocol} != set(templates) or len(templates) != len(protocol):
        raise ValueError("Insertion slots must match the complete train template pool")
    inputs = []
    for row in protocol:
        frame_id = row["frame_id"]
        if splits.get(frame_id) != "train":
            raise ValueError("An insertion background is outside train")
        background = root / "real/images/train" / f"{frame_id}.jpg"
        label = root / "real/labels/train" / f"{frame_id}.txt"
        digest = sha256_file(background)
        if digest != frame_id:
            raise ValueError("A source frame differs from its fixed SHA-256 ID")
        template = config["templates_dir"] / templates[row["template_id"]]["path"]
        if row["template_path"] != templates[row["template_id"]]["path"]:
            raise ValueError("Insertion template path changed")
        quad = quad_from_row(row)
        width, height = int(row["image_width"]), int(row["image_height"])
        if not np.isfinite(quad).all() or not cv2.isContourConvex(quad) or cv2.contourArea(quad) <= 0:
            raise ValueError("Invalid insertion quadrilateral")
        if (quad[:, 0].min() < -1 or quad[:, 1].min() < -1 or
                quad[:, 0].max() > width or quad[:, 1].max() > height):
            raise ValueError("Insertion is outside the source frame")
        inputs.append({"frame_id": frame_id, "background_sha256": digest,
                       "label_sha256": sha256_file(label), "template_id": row["template_id"],
                       "template_sha256": sha256_file(template)})
    value = {"schema": 1, "slots": [{key: str(value) for key, value in row.items()} for row in protocol], "inputs": inputs,
             "settings": {key: config[key] for key in ("plate_width", "plate_height", "feather_px", "brightness_match")},
             "implementation": {name: sha256_file(Path(__file__).with_name(name))
                                for name in ("utils.py", "insert_plates.py")}}
    digest = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    value["sha256"] = digest
    path = config["insertions_dir"] / "compositing_protocol.json"
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError("Compositing inputs changed. Start a new B/C/D data version together.")
    write_json(path, value)
    return digest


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
            if row["frame_id"] in seen_frames:
                continue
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
            "output_label_sha256": sha256_file(out_label),
        })

    write_csv(synth_root / "insertions.csv", rows)


def export_mode(
    mode: str, protocol: list[dict], plate_lookup: dict[str, Path], config: dict,
) -> dict:
    detector_root = config["detector_data"]
    synth_root = detector_root / f"synthetic_{mode}"
    yaml_name = detector_root / f"{mode}.yaml"
    common_sha256 = freeze_compositing(protocol, config)
    with TemporaryDirectory(dir=detector_root) as scratch:
        stage = Path(scratch) / synth_root.name
        previous = Path(scratch) / "previous"
        render_frames(mode, protocol, plate_lookup, config, stage)
        generation = (json.loads((config["insertions_dir"] / "generation_protocol.json").read_text())
                      if mode != "B" else None)
        write_json(stage / "protocol.json", {"mode": mode, "compositing_sha256": common_sha256,
                                             "generation": generation,
                                             "plate_sha256": {key: sha256_file(path) for key, path in sorted(plate_lookup.items())}})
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
        "yaml": str(yaml_name),
        "synthetic_dir": str(synth_root),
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
    generation_protocol = json.loads((generations / "protocol.json").read_text())
    expected = {row["template_id"] for row in protocol}
    if generation_protocol["mode"] != mode or {r["template_id"] for r in generation_protocol["templates"]} != expected:
        raise ValueError("Generation mode or train template IDs differ from insertion slots")
    if any(row["pool"] != "train" for row in generation_protocol["templates"]):
        raise ValueError("Only production train generations can be inserted")
    pair = {key: generation_protocol[key] for key in ("parent_sha256", "base_model", "generation")}
    pair_path = config["insertions_dir"] / "generation_protocol.json"
    if pair_path.exists() and json.loads(pair_path.read_text()) != pair:
        raise ValueError("C and D must share generation settings and base model")
    source_templates = {row["template_id"]: row for row in generation_protocol["templates"]}
    lookup = {}
    for item in protocol:
        template_id = item["template_id"]
        path = generations / f"{template_id}.png"
        if not path.is_file():
            raise FileNotFoundError(
                f"{mode}: missing generation for template {template_id} in {generations}"
            )
        record = json.loads((generations / "records" / f"{template_id}.json").read_text())
        protocol_digest = hashlib.sha256(json.dumps(generation_protocol, sort_keys=True,
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        if record["protocol_sha256"] != protocol_digest or record["template_id"] != template_id or record["mode"] != mode:
            raise ValueError("Generation record does not match its protocol")
        original = config["templates_dir"] / item["template_path"]
        if source_templates[template_id]["sha256"] != sha256_file(original):
            raise ValueError("Generation used a different template version")
        if record["status"] != "complete" or record["output_sha256"] != sha256_file(path):
            raise ValueError("Generated plate is incomplete or changed")
        plate = cv2.imread(str(path))
        if plate is None or plate.shape[:2] != (config["plate_height"], config["plate_width"]):
            raise ValueError("Generated plate has the wrong size")
        lookup[template_id] = path
    write_json(pair_path, pair)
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
