"""Validate role-1 handoffs and create an immutable training inventory."""
from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from common import (SCHEMA, SIZE, contained_file, fingerprint, lock, read_csv,
                    read_json, safe_id, sha256, write_json)


def check_image(path):
    with Image.open(path) as image:
        if image.size != SIZE or image.format != "PNG":
            raise ValueError(f"Expected a {SIZE[0]}x{SIZE[1]} PNG: {path}")
        image.verify()
    with Image.open(path) as image:
        image.convert("RGB").load()


def prepare(crops, splits, output, caption):
    crops, output = Path(crops).resolve(), Path(output).resolve()
    split_rows = read_csv(splits)
    split_map = {}
    for row in split_rows:
        if row["frame_id"] in split_map:
            raise ValueError("Duplicate frame_id in the fixed split manifest")
        split_map[row["frame_id"]] = row["split"]
    selected, ids, hashes = [], set(), set()
    for row in read_csv(crops / "crops_manifest.csv"):
        if row["for_lora"] not in {"0", "1"}:
            raise ValueError("for_lora must contain 0 or 1")
        if row["for_lora"] != "1":
            continue
        instance = safe_id(row["instance_id"])
        if instance in ids:
            raise ValueError(f"Duplicate crop ID: {instance}")
        if row["source_split"] != "train" or split_map.get(row["frame_id"]) != "train":
            raise ValueError(f"Crop is not from the fixed train split: {instance}")
        path = contained_file(crops, row["lora_path"])
        check_image(path)
        digest = sha256(path)
        if digest in hashes:
            raise ValueError(f"Exact duplicate crop: {instance}")
        selected.append({"instance_id": instance, "frame_id": row["frame_id"],
                         "path": f"images/{instance}.png", "sha256": digest,
                         "source_path": row["lora_path"], "caption": caption})
        ids.add(instance)
        hashes.add(digest)
    if not selected:
        raise ValueError("No crops selected for LoRA")
    selected.sort(key=lambda row: row["instance_id"])
    manifest = {"schema": SCHEMA, "size": list(SIZE), "caption": caption,
                "source_manifest_sha256": sha256(crops / "crops_manifest.csv"),
                "split_manifest_sha256": sha256(splits), "images": selected}
    manifest["sha256"] = fingerprint(manifest)
    with lock(output):
        target = output / "manifest.json"
        if target.exists():
            if read_json(target) != manifest:
                raise ValueError("Prepared data changed; use a new output directory")
            load_prepared(output)
            return manifest
        (output / "images").mkdir(exist_ok=True)
        for row in selected:
            source = contained_file(crops, row["source_path"])
            shutil.copyfile(source, output / row["path"])
        write_json(target, manifest)
    return manifest


def load_prepared(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    contents = {key: value for key, value in manifest.items() if key != "sha256"}
    if manifest["schema"] != SCHEMA or fingerprint(contents) != manifest["sha256"]:
        raise ValueError("Prepared manifest is corrupted or unsupported")
    for row in manifest["images"]:
        path = contained_file(root, row["path"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Prepared image changed: {path}")
        check_image(path)
    return manifest


def load_templates(manifest_path, root=None):
    """CSV path/template_path is relative to --template-root, or to the CSV."""
    manifest_path = Path(manifest_path).resolve()
    root = Path(root).resolve() if root else manifest_path.parent
    result, ids, content_pools = [], set(), {}
    for row in read_csv(manifest_path):
        template_id = safe_id(row["template_id"])
        if template_id in ids:
            raise ValueError(f"Duplicate template_id: {template_id}")
        paths = {row[key] for key in ("path", "template_path") if row.get(key)}
        if len(paths) != 1:
            raise ValueError("Provide one unambiguous path or template_path column")
        relative = paths.pop()
        inferred = set(Path(relative).parts) & {"train", "h1", "dev"}
        pool = row.get("pool", "").strip()
        if not pool and len(inferred) == 1:
            pool = inferred.pop()
        if pool not in {"train", "h1", "dev"} or (inferred and inferred != {pool}):
            raise ValueError(f"Missing or ambiguous pool: {template_id}")
        path = contained_file(root, relative)
        check_image(path)
        digest = sha256(path)
        if digest in content_pools and content_pools[digest] != pool:
            raise ValueError("Identical template images overlap pools")
        content_pools[digest] = pool
        ids.add(template_id)
        result.append({"template_id": template_id, "pool": pool, "path": str(path),
                       "sha256": digest,
                       "text": (row.get("text") or row.get("текст") or
                                row.get("text_cyrillic") or row.get("text_latin") or ""),
                       "text_latin": row.get("text_latin", ""),
                       "text_cyrillic": row.get("text_cyrillic", ""),
                       "region": row.get("region", row.get("регион", ""))})
    if not result:
        raise ValueError("Empty template manifest")
    return sorted(result, key=lambda row: (row["pool"], row["template_id"]))


def template_inventory(rows):
    # Absolute input paths do not change experiment identity after moving a dataset.
    return [{key: value for key, value in row.items() if key != "path"} for row in rows]
