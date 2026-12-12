#!/usr/bin/env python3
"""Extract and rectify Russian plate crops from the fixed train split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2

from utils import (
    edge_lengths,
    laplacian_variance,
    load_coco,
    load_config,
    parse_polygon,
    plate_aspect,
    read_manifest,
    warp_plate,
    write_csv,
    write_json,
)


def collect_train_instances(config: dict) -> list[dict]:
    rows = [row for row in read_manifest(config["manifest"]) if row["split"] == "train"]
    coco_cache = {}
    instances = []
    for row in rows:
        source_split = row["source_split"]
        if source_split not in coco_cache:
            coco_cache[source_split] = load_coco(config["coco_root"], source_split)
        images, annotations = coco_cache[source_split]
        member = Path(row["coco_member"])
        file_name = member.name
        folder = member.parts[0]
        image_path = config["coco_root"] / folder / file_name
        if file_name not in images:
            continue
        info = images[file_name]
        width, height = int(info["width"]), int(info["height"])
        for plate_index, annotation in enumerate(annotations.get(info["id"], [])):
            quad = parse_polygon(annotation.get("segmentation"))
            if quad is None:
                continue
            long_side, short_side = edge_lengths(quad)
            aspect = plate_aspect(quad)
            if not (config["min_aspect"] <= aspect <= config["max_aspect"]):
                continue
            bbox = annotation["bbox"]
            plate_area = float(bbox[2] * bbox[3]) / float(width * height)
            instance_id = f"{row['frame_id']}_{plate_index:02d}"
            instances.append({
                "instance_id": instance_id,
                "frame_id": row["frame_id"],
                "plate_index": plate_index,
                "source_split": source_split,
                "coco_member": row["coco_member"],
                "image_path": str(image_path),
                "image_width": width,
                "image_height": height,
                "quad": quad,
                "plate_length_px": round(long_side, 2),
                "plate_height_px": round(short_side, 2),
                "aspect": round(aspect, 4),
                "plate_area_ratio": round(plate_area, 6),
                "is_scene": (
                    width >= config["scene_min_width"]
                    and plate_area <= config["scene_max_plate_area"]
                ),
            })
    return instances


def export_crops(config: dict) -> dict:
    width, height = config["plate_width"], config["plate_height"]
    crops_dir = config["crops_dir"]
    all_dir = crops_dir / "all"
    lora_dir = crops_dir / "lora"
    all_dir.mkdir(parents=True, exist_ok=True)
    lora_dir.mkdir(parents=True, exist_ok=True)

    instances = collect_train_instances(config)
    rows = []
    for item in instances:
        image = cv2.imread(item["image_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(item["image_path"])
        crop = warp_plate(image, item["quad"], width, height)
        sharpness = laplacian_variance(crop)
        relative = f"all/{item['instance_id']}.png"
        out_path = crops_dir / relative
        if not cv2.imwrite(str(out_path), crop):
            raise RuntimeError(f"Failed to write {out_path}")
        row = {
            "instance_id": item["instance_id"],
            "frame_id": item["frame_id"],
            "plate_index": item["plate_index"],
            "source_split": item["source_split"],
            "coco_member": item["coco_member"],
            "image_width": item["image_width"],
            "image_height": item["image_height"],
            "plate_length_px": item["plate_length_px"],
            "plate_height_px": item["plate_height_px"],
            "aspect": item["aspect"],
            "plate_area_ratio": item["plate_area_ratio"],
            "is_scene": int(item["is_scene"]),
            "laplacian_var": round(sharpness, 3),
            "quad_tl_x": round(float(item["quad"][0, 0]), 2),
            "quad_tl_y": round(float(item["quad"][0, 1]), 2),
            "quad_tr_x": round(float(item["quad"][1, 0]), 2),
            "quad_tr_y": round(float(item["quad"][1, 1]), 2),
            "quad_br_x": round(float(item["quad"][2, 0]), 2),
            "quad_br_y": round(float(item["quad"][2, 1]), 2),
            "quad_bl_x": round(float(item["quad"][3, 0]), 2),
            "quad_bl_y": round(float(item["quad"][3, 1]), 2),
            "crop_path": relative,
            "for_lora": 0,
            "lora_path": "",
        }
        rows.append((row, sharpness, crop))

    ranked = sorted(
        rows,
        key=lambda entry: (
            -(entry[0]["plate_height_px"] >= config["min_plate_height_px"]),
            -entry[1],
            -entry[0]["plate_height_px"],
            entry[0]["instance_id"],
        ),
    )
    selected = 0
    for row, sharpness, crop in ranked:
        if selected >= config["max_lora_crops"]:
            break
        if row["plate_height_px"] < config["min_plate_height_px"]:
            continue
        if sharpness < config["min_laplacian_var"]:
            continue
        lora_name = f"lora/{row['instance_id']}.png"
        lora_path = crops_dir / lora_name
        if not cv2.imwrite(str(lora_path), crop):
            raise RuntimeError(f"Failed to write {lora_path}")
        row["for_lora"] = 1
        row["lora_path"] = lora_name
        selected += 1

    manifest_rows = [row for row, _sharpness, _crop in rows]
    write_csv(crops_dir / "crops_manifest.csv", manifest_rows)
    summary = {
        "plate_size": [width, height],
        "total_quads": len(manifest_rows),
        "scene_quads": sum(int(row["is_scene"]) for row in manifest_rows),
        "lora_crops": selected,
        "min_plate_height_px": config["min_plate_height_px"],
        "min_laplacian_var": config["min_laplacian_var"],
        "min_aspect": config["min_aspect"],
        "max_aspect": config["max_aspect"],
    }
    write_json(crops_dir / "crops_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    summary = export_crops(config)
    print(
        f"Crops: {summary['total_quads']} quads, "
        f"{summary['scene_quads']} scene-like, "
        f"{summary['lora_crops']} selected for LoRA → {config['crops_dir']}"
    )


if __name__ == "__main__":
    main()
