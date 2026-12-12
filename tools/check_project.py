#!/usr/bin/env python3
"""Read-only verification of the assembled project; standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def csv_rows(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    provenance = json.loads((ROOT / "docs/provenance.json").read_text(encoding="utf-8"))
    errors = []
    missing_data = []
    for record in provenance["files"]:
        path = ROOT / record["destination"]
        if record["destination"].startswith(("data/", "archive/")):
            continue  # Working data use data_inventory.json; handoff archives are optional.
        expected = record.get("assembled_sha256", record["sha256"])
        if not path.is_file():
            errors.append(f"missing: {record['destination']}")
        elif digest(path) != expected:
            errors.append(f"changed: {record['destination']}")
    for record in provenance.get("added_files", []):
        path = ROOT / record["path"]
        if not path.is_file():
            errors.append(f"missing: {record['path']}")
        elif digest(path) != record["sha256"]:
            errors.append(f"changed: {record['path']}")
    preserved = {}
    for directory, group in (("compositor", "role1-code"), ("detector", "role3-code")):
        entries = [r for r in provenance["files"] if r["group"] == group]
        preserved[directory] = {"files": len(entries),
                                "unchanged": all(
                                    (ROOT / r["destination"]).is_file() and
                                    digest(ROOT / r["destination"]) == r["sha256"] for r in entries)}

    crop_rows = csv_rows(ROOT / "data/crops/crops_manifest.csv")
    selected = [r for r in crop_rows if r["for_lora"] == "1"]
    templates = csv_rows(ROOT / "data/templates/templates.csv")
    insertions = csv_rows(ROOT / "data/insertions/insertion_protocol.csv")
    split_rows = csv_rows(ROOT / "report/split_ids_v2.csv")
    splits = {r["frame_id"]: r["split"] for r in split_rows}
    if any(splits.get(r["frame_id"]) != "train" for r in selected + insertions):
        errors.append("A crop or insertion is not from the fixed train split")
    if {r["template_id"] for r in templates if r["pool"] == "train"} != {
        r["template_id"] for r in insertions
    }:
        errors.append("Template IDs differ from insertion slots")
    if len({r["frame_id"] for r in insertions}) != len(insertions):
        errors.append("Insertion protocol repeats a frame")
    expected_stems = {Path(r["lora_path"]).stem for r in selected}
    actual_stems = {p.stem for p in (ROOT / "data/crops/lora").glob("*.png")}
    if not expected_stems <= actual_stems:
        errors.append("LoRA files differ from the selected crop manifest")

    real = {}
    blockers = []
    for split in ("train", "val", "test"):
        expected = {key for key, value in splits.items() if value == split}
        images = {p.stem for p in (ROOT / "data/detector/real/images" / split).glob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
        labels = {p.stem for p in (ROOT / "data/detector/real/labels" / split).glob("*.txt")}
        real[split] = {"expected": len(expected), "images": len(images), "labels": len(labels),
                       "missing_images": len(expected - images), "missing_labels": len(expected - labels),
                       "unexpected_ids": len((images | labels) - expected)}
        if images != expected or labels != expected:
            blockers.append(f"real/{split}: images {len(images)}/{len(expected)}, labels {len(labels)}/{len(expected)}")
    for relative in ("data/detector/A.yaml", "data/detector/split_manifest.csv",
                     "data/crops/crops_manifest.csv", "data/templates/templates.csv",
                     "data/insertions/insertion_protocol.csv", "data/insertions/compositing_protocol.json"):
        if not (ROOT / relative).is_file():
            blockers.append(f"missing input: {relative}")
    b = ROOT / "data/detector/synthetic_B"
    b_images = {p.stem for p in (b / "images").glob("*.jpg")}
    b_labels = {p.stem for p in (b / "labels").glob("*.txt")}
    if b_images != b_labels or len(b_images) != len(insertions):
        errors.append("Synthetic B images, labels and insertion count differ")
    inventory_path = ROOT / "docs/data_inventory.json"
    if inventory_path.is_file():
        for record in json.loads(inventory_path.read_text())["files"]:
            path = ROOT / record["path"]
            if not path.is_file():
                missing_data.append(record["path"])
            elif digest(path) != record["sha256"]:
                errors.append(f"changed data: {record['path']}")
    else:
        errors.append("Missing docs/data_inventory.json")
    if missing_data:
        blockers.append(f"Missing {len(missing_data)} working data files; import the data bundle")
    if not crop_rows or not templates or not insertions:
        blockers.append("Working crop/template/insertion manifests are incomplete")
    return {
        "assembly_ok": not errors,
        "copied_files": len(provenance["files"]),
        "preserved_modules": preserved,
        "inputs": {"lora_crops": len(selected), "templates": dict(Counter(r["pool"] for r in templates)),
                   "synthetic_B_images": len(b_images), "synthetic_B_labels": len(b_labels),
                   "insertion_slots": len(insertions), "real": real},
        "role1_and_role3_inputs_complete": not blockers,
        "remaining_input_blockers": blockers,
        "known_method_issues": "See docs/KNOWN_ISSUES.md for dataset limitations and experiment status.",
        "raw_coco_available": (ROOT / "Russian_License_Plates_Detector_v2_accurate_polygon_annotation_coco/train/_annotations.coco.json").is_file(),
        "missing_data_files": len(missing_data),
        "errors": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print a machine-readable report")
    parser.add_argument("--require-complete", action="store_true",
                        help="Also fail if role-1/3 input data are incomplete")
    args = parser.parse_args()
    result = check()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print("Assembly:", "OK" if result["assembly_ok"] else "FAILED")
        for name, state in result["preserved_modules"].items():
            print(f"{name}: {state['files']} files; unchanged={state['unchanged']}")
        print("LoRA crops:", result["inputs"]["lora_crops"], "templates:", result["inputs"]["templates"])
        print("Synthetic B:", result["inputs"]["synthetic_B_images"], "images")
        print("Full role-1/3 inputs:", "complete" if result["role1_and_role3_inputs_complete"] else "INCOMPLETE")
        for item in result["remaining_input_blockers"] + result["errors"]:
            print(" -", item)
        print(result["known_method_issues"])
    return int(not result["assembly_ok"] or (args.require_complete and not result["role1_and_role3_inputs_complete"]))


if __name__ == "__main__":
    raise SystemExit(main())
