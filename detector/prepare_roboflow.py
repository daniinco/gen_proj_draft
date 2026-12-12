"""Prepare baseline A from a COCO JSON export of Russian License Plates Detector v2."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml
from PIL import Image

from data import EXTENSIONS, sha256, write_json

SPLITS = ("test", "val", "train")
SOURCE_SPLITS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
SOURCE_URL = "https://universe.roboflow.com/ru-anrp/russian-license-plates-detector/dataset/2"


@dataclass(frozen=True)
class Frame:
    member: str
    split: str
    digest: str
    image_hash: int
    aspect: float
    boxes: tuple
    polygon_count: int


def coco_splits(archive):
    configs = {}
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if path.name != "_annotations.coco.json" or path.parent.name not in SOURCE_SPLITS:
            continue
        split = SOURCE_SPLITS[path.parent.name]
        if split in configs:
            raise ValueError(f"В архиве несколько COCO-разметок для {split}")
        configs[split] = path
    if set(configs) != set(SPLITS):
        raise ValueError("Нужен экспорт COCO JSON с каталогами train, valid и test.")
    return configs


def normalized_box(bbox, width, height):
    x, y, w, h = map(float, bbox)
    if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
        raise ValueError(f"Некорректная рамка COCO: {bbox}")
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + w, width), min(y + h, height)
    if right <= left or bottom <= top:
        raise ValueError(f"Рамка целиком за границами кадра: {bbox}")
    return ((left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height)


def difference_hash(image):
    raster = list(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes())
    return sum((raster[9 * y + x] > raster[9 * y + x + 1]) << (8 * y + x)
               for y in range(8) for x in range(8))


def read_frames(archive):
    frames = []
    for split, metadata in coco_splits(archive).items():
        coco = json.loads(archive.read(str(metadata)))
        categories = {entry["id"]: "".join(c for c in entry["name"].lower() if c.isalnum())
                      for entry in coco["categories"]}
        annotations = defaultdict(list)
        for item in coco["annotations"]:
            if categories[item["category_id"]] not in {"licenseplate", "licenseplates"}:
                raise ValueError(f"{metadata}: неожиданный класс {categories[item['category_id']]}")
            annotations[item["image_id"]].append(item)
        image_ids = {row["id"] for row in coco["images"]}
        if len(image_ids) != len(coco["images"]) or annotations.keys() - image_ids:
            raise ValueError(f"{metadata}: несогласованные идентификаторы изображения")
        for row in coco["images"]:
            relative = PurePosixPath(row["file_name"])
            if relative.is_absolute() or ".." in relative.parts or relative.suffix.lower() not in EXTENSIONS:
                raise ValueError(f"Неподдерживаемый путь в COCO: {relative}")
            member = str(metadata.parent / relative)
            payload = archive.read(member)
            with Image.open(io.BytesIO(payload)) as image:
                width, height = image.size
                if (width, height) != (row["width"], row["height"]):
                    raise ValueError(f"{member}: размеры кадра отличаются от COCO")
                image_hash = difference_hash(image)
            items = annotations[row["id"]]
            boxes = tuple(sorted({normalized_box(ann["bbox"], width, height) for ann in items}))
            polygons = sum(isinstance(ann.get("segmentation"), list)
                           and any(isinstance(points, list) and len(points) >= 6
                                   for points in ann["segmentation"]) for ann in items)
            frames.append(Frame(member, split, hashlib.sha256(payload).hexdigest(),
                                image_hash, width / height, boxes, polygons))
    return sorted(frames, key=lambda frame: frame.member)


def duplicate_groups(frames, max_distance):
    parent = list(range(len(frames)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for i, current in enumerate(frames):
        for j in range(i):
            other = frames[j]
            exact = current.digest == other.digest
            similar = (abs(current.aspect / other.aspect - 1) <= 0.06
                       and (current.image_hash ^ other.image_hash).bit_count() <= max_distance)
            if exact or similar:
                parent[root(i)] = root(j)
    groups = defaultdict(list)
    for index, frame in enumerate(frames):
        groups[root(index)].append(frame)
    return list(groups.values())


def assign_splits(groups, counts, seed):
    rng = random.Random(seed)
    pools = {split: [] for split in SPLITS}
    for group in groups:
        representative = min(group, key=lambda frame: (SPLITS.index(frame.split), frame.member))
        pools[representative.split].append((representative, group))
    for pool in pools.values():
        rng.shuffle(pool)
    heldout = pools["test"][:counts["test"]]
    additional = counts["test"] - len(heldout)
    # Expand the published test from the validation pool before training.
    heldout += pools["val"][:additional]
    selected = {
        "test": heldout,
        "val": pools["val"][additional:additional + counts["val"]],
        "train": pools["train"][:counts["train"]],
    }
    for split in SPLITS:
        if len(selected[split]) != counts[split]:
            raise ValueError(f"{split}: доступно {len(selected[split])}, запрошено {counts[split]}")
        if not any(frame.boxes for frame, _ in selected[split]):
            raise ValueError(f"{split}: в выбранных кадрах нет рамок")
    return selected


def write_baseline(archive, temporary, splits):
    index = []
    for split, rows in splits.items():
        images = temporary / "real" / "images" / split
        labels = temporary / "real" / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for frame, group in rows:
            name = frame.digest
            image = images / f"{name}{PurePosixPath(frame.member).suffix.lower()}"
            image.write_bytes(archive.read(frame.member))
            label = labels / f"{name}.txt"
            label.write_text("".join("0 " + " ".join(map(str, box)) + "\n" for box in frame.boxes),
                             encoding="utf-8")
            index.append({
                "frame_id": name, "split": split, "source_split": frame.split,
                "coco_member": frame.member, "image": image.relative_to(temporary),
                "label": label.relative_to(temporary), "boxes": len(frame.boxes),
                "polygons": frame.polygon_count, "near_duplicate_group_size": len(group),
            })
    with (temporary / "split_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    config = {"path": "real", **{split: f"images/{split}" for split in SPLITS},
              "names": {0: "license_plate"}}
    (temporary / "A.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path, help="new directory for A.yaml and its data")
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--val", type=int, default=120)
    parser.add_argument("--test", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--duplicate-distance", type=int, default=4, choices=range(9))
    args = parser.parse_args()
    counts = {split: getattr(args, split) for split in SPLITS}
    if min(counts.values()) < 1:
        parser.error("Нужен хотя бы один кадр в каждой выборке")
    if args.out.exists():
        parser.error(f"Выберите новый каталог: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ZipFile(args.archive) as archive, tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
            frames = read_frames(archive)
            groups = duplicate_groups(frames, args.duplicate_distance)
            splits = assign_splits(groups, counts, args.seed)
            temporary = Path(scratch) / "baseline"
            write_baseline(archive, temporary, splits)
            stats = {
                "source": SOURCE_URL, "format": "Roboflow COCO JSON",
                "archive_sha256": sha256(args.archive), "seed": args.seed,
                "max_dhash_distance": args.duplicate_distance,
                "source_counts": Counter(frame.split for frame in frames),
                "source_polygons": sum(frame.polygon_count for frame in frames),
                "duplicate_groups": len(groups), "selected_counts": counts,
            }
            write_json(temporary / "baseline_provenance.json", stats)
            temporary.rename(args.out)
    except (ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    print(f"A.yaml: {args.out / 'A.yaml'}")
    print(f"Кадры: {counts}. Полигонов в исходном архиве: {stats['source_polygons']}.")


if __name__ == "__main__":
    main()
