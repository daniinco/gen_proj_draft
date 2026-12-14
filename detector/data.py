"""Validate prepared YOLO data and stage equally sized training sets."""

import csv
import hashlib
import json
import math
import random
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

MODES = ("A", "B", "C", "D")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    image: Path
    digest: str
    boxes: tuple


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def read_labels(image):
    parts = list(image.parts)
    if "images" not in parts[:-1]:
        raise ValueError(f"{image}: нужен родительский каталог images")
    index = max(i for i, part in enumerate(parts[:-1]) if part == "images")
    parts[index] = "labels"
    label = Path(*parts).with_suffix(".txt")
    boxes = []
    for line in label.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}: ожидалось пять полей YOLO detect")
        cls, x, y, w, h = map(float, fields)
        if not (cls == 0 and all(math.isfinite(v) for v in (x, y, w, h))
                and w > 0 and h > 0
                and min(x - w/2, y - h/2) >= -1e-5
                and max(x + w/2, y + h/2) <= 1 + 1e-5):
            raise ValueError(f"{label}: недопустимая рамка класса 0: {line}")
        boxes.append((x, y, w, h))
    if len(set(boxes)) != len(boxes):
        raise ValueError(f"{label}: дубли рамок")
    return tuple(sorted(boxes))


def split_paths(entries, root):
    images = []
    for entry in entries if isinstance(entries, list) else [entries]:
        path = (root / entry).absolute()
        if path.is_dir():
            # AppleDouble metadata can retain the image suffix after a macOS tar transfer.
            # Ignore only these sidecars; genuinely invalid images must still fail validation.
            images.extend(p for p in path.rglob("*") if p.is_file()
                          and not p.name.startswith("._")
                          and "__MACOSX" not in p.relative_to(path).parts
                          and p.suffix.lower() in EXTENSIONS)
        elif path.suffix == ".txt":
            images.extend((path.parent / row.strip()).absolute()
                          for row in path.read_text(encoding="utf-8").splitlines() if row.strip())
        else:
            raise ValueError(f"{path}: ожидается каталог изображений или список .txt")
    if not images:
        raise ValueError(f"В {entries!r} нет изображений")
    return sorted(images)


def load_split(paths, verify):
    samples = {}
    for path in paths:
        if path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f"Неподдерживаемый тип изображения: {path}")
        digest = sha256(path)
        if digest in samples:
            raise ValueError(f"Дубль внутри выборки: {path} и {samples[digest].image}")
        if verify:
            with Image.open(path) as image:
                image.verify()
        samples[digest] = Sample(path, digest, read_labels(path))
    if not any(sample.boxes for sample in samples.values()):
        raise ValueError("В выборке нет размеченных номеров")
    return samples


def labels_by_digest(samples):
    return {digest: sample.boxes for digest, sample in samples.items()}


def inventory(samples):
    return sorted((digest, boxes) for digest, boxes in labels_by_digest(samples).items())


def inventory_digest(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def verify_holdouts(root, manifest):
    for split in ("val", "test"):
        samples = load_split(split_paths(f"images/{split}", root), verify=False)
        if inventory_digest(inventory(samples)) != manifest[f"{split}_sha256"]:
            raise ValueError(f"{split}: changed since preparation. Re-create the staged dataset.")


def load_modes(data_dir, modes):
    datasets = {}
    composition = []
    generation = []
    for mode in MODES:
        if mode not in {*modes, "A"}:
            continue
        location = data_dir / f"{mode}.yaml"
        if not location.exists() and mode not in {*modes, "A"}:
            continue
        config = yaml.safe_load(location.read_text(encoding="utf-8"))
        root = location.parent / config.get("path", ".")
        if mode == "A" and ("val" not in config or "test" not in config):
            raise ValueError("A.yaml должен задавать train, val и test")
        names = config["names"]
        if not (len(names) == 1 and (isinstance(names, list) or set(map(str, names)) == {"0"})):
            raise ValueError(f"{location}: нужен единственный класс с индексом 0")
        datasets[mode] = {}
        if mode != "A":
            synthetic = data_dir / f"synthetic_{mode}"
            proof = synthetic / "protocol.json"
            if proof.exists():
                record = read_json(proof)
                if record["mode"] != mode:
                    raise ValueError(f"{mode}: wrong synthetic provenance")
                composition.append(record["compositing_sha256"])
                if record.get("generation") is not None:
                    generation.append(record["generation"])
                with (synthetic / "insertions.csv").open(newline="", encoding="utf-8") as stream:
                    slots = list(csv.DictReader(stream))
                for slot in slots:
                    image = synthetic / "images" / Path(slot["output_image"]).name
                    if sha256(image) != slot["output_sha256"]:
                        raise ValueError(f"{mode}: a synthetic frame changed")
                    label = synthetic / "labels" / Path(slot["output_label"]).name
                    if sha256(label) != slot["output_label_sha256"]:
                        raise ValueError(f"{mode}: a synthetic label changed")
        for split in ("train", "val", "test"):
            if split in config:
                paths = split_paths(config[split], root)
                datasets[mode][split] = load_split(paths, verify=(mode == "A" or split == "train"))
            elif mode != "A":
                datasets[mode][split] = datasets["A"][split]
            else:
                raise ValueError("A.yaml должен задавать train, val и test")
        for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
            if datasets[mode][first].keys() & datasets[mode][second].keys():
                raise ValueError(f"{mode}: одинаковые файлы в {first} и {second}")

    baseline = labels_by_digest(datasets["A"]["train"])
    extra_counts = set()
    for mode, subsets in datasets.items():
        if mode == "A":
            continue
        train = labels_by_digest(subsets["train"])
        if any(train.get(digest) != boxes for digest, boxes in baseline.items()):
            raise ValueError(f"{mode}: реальные train-кадры и рамки должны совпадать с A")
        extra_counts.add(len(train) - len(baseline))
        for split in ("val", "test"):
            if labels_by_digest(subsets[split]) != labels_by_digest(datasets["A"][split]):
                raise ValueError(f"{mode}: {split} отличается от {split} варианта A")
    if 0 in extra_counts or len(extra_counts) > 1:
        raise ValueError("В B, C и D нужно одинаковое ненулевое число дополнительных кадров")
    if len(set(composition)) > 1 or (composition and len(composition) != len(datasets) - 1):
        raise ValueError("B/C/D must share one complete compositing provenance")
    if generation and any(value != generation[0] for value in generation[1:]):
        raise ValueError("C/D generation settings differ")
    return datasets


def balanced(samples, size):
    ordered = [samples[digest] for digest in sorted(samples)]
    if size < len(ordered):
        raise ValueError(f"samples_per_epoch={size}, train содержит {len(ordered)} кадров")
    repeats, remainder = divmod(size, len(ordered))
    # Give each original image either floor or ceil(size / original_count) entries.
    return ordered * repeats + random.Random(42).sample(ordered, remainder)


def copy_split(root, split, samples):
    images = root / "images" / split
    labels = root / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index, sample in enumerate(samples):
        stem = f"{index:05d}_{sample.digest[:12]}"
        shutil.copyfile(sample.image, images / f"{stem}{sample.image.suffix.lower()}")
        (labels / f"{stem}.txt").write_text(
            "".join("0 " + " ".join(map(str, box)) + "\n" for box in sample.boxes),
            encoding="utf-8",
        )


def prepare_data(data_dir, output, modes, samples_per_epoch):
    datasets = load_modes(data_dir, modes)
    baseline = datasets["A"]
    staged = output / "data"
    staged.mkdir(parents=True, exist_ok=True)
    # A owns the shared holdouts. All other YAML files point to these exact copies.
    for mode in MODES:
        if mode not in {*modes, "A"}:
            continue
        subsets = datasets[mode]
        target = staged / mode
        records = {split: inventory(samples) for split, samples in subsets.items()}
        manifest = {
            "inventory_sha256": inventory_digest(records),
            "val_sha256": inventory_digest(records["val"]),
            "test_sha256": inventory_digest(records["test"]),
            "unique_train": len(subsets["train"]),
            "val": len(subsets["val"]),
            "test": len(subsets["test"]),
            "samples_per_epoch": samples_per_epoch,
        }
        if target.exists():
            if read_json(target / "manifest.json") != manifest:
                raise ValueError(f"{target}: изменились данные или настройки. Выберите новый --out.")
            continue
        training_samples = balanced(subsets["train"], samples_per_epoch)
        with tempfile.TemporaryDirectory(dir=staged) as scratch:
            temporary = Path(scratch) / mode
            copy_split(temporary, "train", training_samples)
            if mode == "A":
                for split in ("val", "test"):
                    samples = baseline[split]
                    copy_split(temporary, split, [samples[key] for key in sorted(samples)])
            for name, include_test in (("train.yaml", False), ("eval.yaml", True)):
                config = {
                    "path": str(target),
                    "train": str(target / "images/train"),
                    "val": str(staged / "A/images/val"),
                    "names": {0: "license_plate"},
                }
                if include_test:
                    config["test"] = str(staged / "A/images/test")
                (temporary / name).write_text(yaml.safe_dump(config), encoding="utf-8")
            write_json(temporary / "manifest.json", manifest)
            temporary.rename(target)
    return staged
