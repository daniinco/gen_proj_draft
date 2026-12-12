#!/usr/bin/env python3
"""Apply a complete, hash-bound visual review to a crop manifest."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def apply(crops, review):
    with review.open(newline="", encoding="utf-8") as stream:
        decisions = list(csv.DictReader(stream))
    with (crops / "crops_manifest.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    by_id = {row["instance_id"]: row for row in rows}
    if len({r["instance_id"] for r in decisions}) != len(decisions):
        raise ValueError("Duplicate review IDs")
    for decision in decisions:
        if decision["accepted"] not in {"0", "1"}:
            raise ValueError("Every review decision must be 0 or 1")
        row = by_id[decision["instance_id"]]
        path = (crops / row["lora_path"]).resolve()
        if not path.is_relative_to(crops.resolve()):
            raise ValueError("Crop path escapes the dataset")
        if hashlib.sha256(path.read_bytes()).hexdigest() != decision["sha256"]:
            raise ValueError("Reviewed image changed; repeat the visual review")
        row["for_lora"] = decision["accepted"]
    reviewed = {r["instance_id"] for r in decisions}
    if any(r["for_lora"] == "1" and r["instance_id"] not in reviewed for r in rows):
        raise ValueError("Some selected crops have no review")
    target = crops / "crops_manifest.csv"
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    selected = sum(r["for_lora"] == "1" for r in rows)
    summary_path = crops / "crops_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        summary.update(lora_crops=selected, reviewed_crops=len(decisions),
                       excluded_by_review=sum(r["accepted"] == "0" for r in decisions),
                       review_sha256=hashlib.sha256(review.read_bytes()).hexdigest())
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crops", type=Path, default=Path("data/crops"))
    parser.add_argument("--review", type=Path, default=Path("docs/crop_quality_review.csv"))
    args = parser.parse_args()
    print("Selected LoRA crops:", apply(args.crops, args.review))
