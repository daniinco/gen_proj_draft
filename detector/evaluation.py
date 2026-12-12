"""Operating-point metrics, error samples and comparison tables."""

import csv
import statistics
from pathlib import Path

from PIL import Image, ImageDraw

from data import MODES, read_labels

METRICS = ("ap50_95", "ap50", "precision", "recall", "small_recall")


def area(box):
    a, b, c, d = box
    return max(0, c - a) * max(0, d - b)


def iou(first, second):
    cross = (max(first[0], second[0]), max(first[1], second[1]),
             min(first[2], second[2]), min(first[3], second[3]))
    intersection = area(cross)
    union = area(first) + area(second) - intersection
    return intersection / union if union else 0


def predict(model, images, options):
    result_iter = model.predict(source=str(images), stream=True, verbose=False, **options)
    records = []
    for result in result_iter:
        image = Path(result.path)
        truth = [(x-w/2, y-h/2, x+w/2, y+h/2) for x, y, w, h in read_labels(image)]
        boxes = result.boxes.xyxyn.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        detections = sorted(zip(scores, boxes), key=lambda item: -item[0])
        records.append((image, truth, detections))
    return records


def evaluate_at(records, threshold, small_area):
    tp = fp = fn = small_total = small_tp = 0
    errors = []
    for image, truth, detections in records:
        available = set(range(len(truth)))
        incorrect = []
        for score, box in detections:
            if score < threshold:
                break
            best = max(sorted(available), key=lambda index: iou(box, truth[index]), default=None)
            if best is not None and iou(box, truth[best]) >= 0.5:
                available.remove(best)
            else:
                incorrect.append((score, box))
        missed = [truth[index] for index in sorted(available)]
        small = {index for index, box in enumerate(truth) if area(box) <= small_area}
        small_total += len(small)
        small_tp += len(small - available)
        tp += len(truth) - len(missed)
        fp += len(incorrect)
        fn += len(missed)
        if missed or incorrect:
            errors.append({"image": str(image), "truth": truth, "missed": missed,
                           "false_positives": incorrect})
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "small_count": small_total,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "small_recall": small_tp / small_total if small_total else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }, errors


def select_threshold(records, small_area):
    # Ties at positive F1 prefer higher confidence. A zero F1 across the grid uses 0.25.
    scores = [(evaluate_at(records, step / 100, small_area)[0]["f1"], step / 100)
              for step in (1, *range(5, 100, 5))]
    best_f1, threshold = max(scores)
    return threshold if best_f1 else 0.25


def save_error_examples(errors, target, limit=8):
    target.mkdir(exist_ok=True)
    errors = sorted(errors, key=lambda row: (-len(row["missed"]) - len(row["false_positives"]),
                                            Path(row["image"]).name))
    for index, error in enumerate(errors[:limit], 1):
        with Image.open(error["image"]) as source:
            image = source.convert("RGB")
        image.thumbnail((960, 960))
        draw = ImageDraw.Draw(image)
        width, height = image.size
        # Mask annotated real plates in previews, after inference and scoring.
        for x1, y1, x2, y2 in error["truth"]:
            margin = max(2, round(0.06 * (y2 - y1) * height))
            draw.rectangle((x1*width - margin, y1*height - margin,
                            x2*width + margin, y2*height + margin), fill="#202020")
        boxes = [(box, "#00dffd", "FN") for box in error["missed"]]
        boxes.extend((box, "#ff5049", f"FP {score:.2f}") for score, box in error["false_positives"])
        for (x1, y1, x2, y2), color, label in boxes:
            draw.rectangle((x1*width, y1*height, x2*width, y2*height), outline=color, width=3)
            draw.text((x1*width, max(0, y1*height - 12)), label, fill=color, stroke_width=2,
                      stroke_fill="black")
        image.save(target / f"{index:02d}_{Path(error['image']).stem}.jpg", quality=90)


def write_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(output, rows):
    write_csv(output / "per_seed.csv", rows)
    summary = []
    by_mode = {}
    for mode in MODES:
        runs = {run["seed"]: run for run in rows if run["mode"] == mode}
        if not runs:
            continue
        by_mode[mode] = runs
        stats = {"mode": mode, "seeds": len(runs)}
        for metric in METRICS:
            values = [run[metric] for run in runs.values() if run[metric] is not None]
            stats[f"{metric}_mean"] = statistics.mean(values) if values else None
            stats[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(stats)
    write_csv(output / "summary.csv", summary)

    differences = []
    for baseline in ("A", "B", "C"):
        first, second = by_mode.get(baseline, {}), by_mode.get("D", {})
        seeds = sorted(first.keys() & second.keys())
        if seeds:
            delta = [100 * (second[seed]["ap50_95"] - first[seed]["ap50_95"]) for seed in seeds]
            differences.append({"comparison": f"D-{baseline}", "paired_seeds": len(seeds),
                                "ap50_95_delta_pp_mean": statistics.mean(delta),
                                "ap50_95_delta_pp_sd": statistics.stdev(delta) if len(delta) > 1 else None})
    write_csv(output / "paired_deltas.csv", differences)
