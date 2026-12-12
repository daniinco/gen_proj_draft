"""Reproduce the small CPU pilot from the published Hugging Face val.zip."""

import argparse
import hashlib
import io
import math
import random
import zipfile
from pathlib import Path

import yaml
from PIL import Image

SPLITS = {"train": 128, "val": 48, "test": 64}


def valid_annotation(annotation):
    rows = annotation.split()
    if not rows or len(rows) % 5:
        return False
    try:
        values = [float(field) for field in rows]
    except ValueError:
        return False
    for offset in range(0, len(values), 5):
        cls, x, y, w, h = values[offset:offset+5]
        if not (cls == 0 and all(math.isfinite(v) for v in (x, y, w, h))
                and w > 0 and h > 0 and min(x-w/2, y-h/2) >= -1e-5
                and max(x+w/2, y+h/2) <= 1 + 1e-5):
            return False
    return all(not line.split() or len(line.split()) == 5 for line in annotation.splitlines())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with zipfile.ZipFile(args.archive) as archive:
        names = set(archive.namelist())
        candidates = sorted(name for name in names if name.startswith("val/images/")
                            and Path(name).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})
        random.Random(2026).shuffle(candidates)
        for split, expected in SPLITS.items():
            images = args.out / "images" / split
            labels = args.out / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            written = 0
            while written < expected and candidates:
                name = candidates.pop()
                annotation_name = f"val/labels/{Path(name).stem}.txt"
                if annotation_name not in names:
                    continue
                payload = archive.read(name)
                digest = hashlib.sha256(payload).hexdigest()
                if digest in seen:
                    continue
                annotation = archive.read(annotation_name).decode("utf-8")
                if not valid_annotation(annotation):
                    continue
                try:
                    with Image.open(io.BytesIO(payload)) as image:
                        image.verify()
                except OSError:
                    continue
                seen.add(digest)
                (images / Path(name).name).write_bytes(payload)
                (labels / Path(annotation_name).name).write_text(annotation, encoding="utf-8")
                written += 1
            if written != expected:
                raise ValueError(f"{split}: found only {written} valid examples")
    (args.out / "A.yaml").write_text(yaml.safe_dump({
        "names": {0: "license_plate"}, **{split: f"images/{split}" for split in SPLITS},
    }), encoding="utf-8")


if __name__ == "__main__":
    main()
