"""Shared helpers for plate crop extraction and compositing."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")
SOURCE_FOLDERS = {"train": "train", "val": "valid", "test": "test"}
ALLOWED_LETTERS = "ABEKMHOPCTYX"
CYRILLIC_MAP = {
    "A": "А", "B": "В", "E": "Е", "K": "К", "M": "М", "H": "Н",
    "O": "О", "P": "Р", "C": "С", "T": "Т", "Y": "У", "X": "Х",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config(path: Path | None = None) -> dict:
    location = path or Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(location.read_text(encoding="utf-8"))
    root = project_root()
    for key in (
        "coco_root", "detector_data", "manifest", "crops_dir",
        "templates_dir", "insertions_dir", "synthetic_root",
    ):
        config[key] = (root / config[key]).resolve()
    return config


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write into {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def load_coco(coco_root: Path, source_split: str) -> tuple[dict, dict]:
    folder = SOURCE_FOLDERS[source_split]
    coco = json.loads((coco_root / folder / "_annotations.coco.json").read_text(encoding="utf-8"))
    images = {row["file_name"]: row for row in coco["images"]}
    annotations: dict[int, list] = {}
    for item in coco["annotations"]:
        annotations.setdefault(item["image_id"], []).append(item)
    return images, annotations


def ordered_quad(points: np.ndarray) -> np.ndarray:
    """Order four corners as TL, TR, BR, BL."""
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    if not np.isfinite(pts).all() or len(np.unique(pts, axis=0)) != 4:
        raise ValueError("A plate needs four distinct finite corners")
    quad = cv2.convexHull(pts).reshape(-1, 2)
    if len(quad) != 4 or cv2.contourArea(quad) <= 0:
        raise ValueError("Degenerate plate polygon")
    # Ported from the alternative preparer: preserve four distinct corners even
    # when sum/difference heuristics tie (e.g. a rotated plate).
    lengths = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    edge = 0 if lengths[0] + lengths[2] >= lengths[1] + lengths[3] else 1
    sides = (quad[[edge, (edge + 1) % 4]], quad[[(edge + 2) % 4, (edge + 3) % 4]])
    top, bottom = sorted(sides, key=lambda pair: pair[:, 1].mean())
    top, bottom = (pair[np.argsort(pair[:, 0])] for pair in (top, bottom))
    result = np.asarray([top[0], top[1], bottom[1], bottom[0]], dtype=np.float32)
    if not cv2.isContourConvex(result):
        raise ValueError("Plate corners do not form a convex quadrilateral")
    return result


def parse_polygon(segmentation) -> np.ndarray | None:
    """Return an ordered 4-corner polygon, or None if unavailable."""
    if not isinstance(segmentation, list) or not segmentation:
        return None
    if len(segmentation) != 1:
        return None
    ring = segmentation[0]
    if not isinstance(ring, list) or len(ring) < 8 or len(ring) % 2:
        return None
    try:
        coords = np.asarray(ring, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(coords).all():
        return None
    if math.hypot(coords[0][0] - coords[-1][0], coords[0][1] - coords[-1][1]) < 1e-2:
        coords = coords[:-1]
    if len(coords) < 4:
        return None
    contour = cv2.convexHull(np.asarray(coords, dtype=np.float32))
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    if len(approx) != 4:
        return None
    try:
        return ordered_quad(approx.reshape(4, 2))
    except ValueError:
        return None


def edge_lengths(quad: np.ndarray) -> tuple[float, float]:
    edges = [float(np.linalg.norm(quad[(i + 1) % 4] - quad[i])) for i in range(4)]
    long_side = 0.5 * (edges[0] + edges[2])
    short_side = 0.5 * (edges[1] + edges[3])
    if short_side > long_side:
        long_side, short_side = short_side, long_side
    return long_side, short_side


def plate_aspect(quad: np.ndarray) -> float:
    long_side, short_side = edge_lengths(quad)
    return long_side / short_side if short_side > 1e-6 else 0.0


def warp_plate(image: np.ndarray, quad: np.ndarray, width: int, height: int) -> np.ndarray:
    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), destination)
    return cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def laplacian_variance(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def yolo_box_from_quad(quad: np.ndarray, width: int, height: int) -> tuple[float, float, float, float]:
    xs = quad[:, 0]
    ys = quad[:, 1]
    left, right = float(xs.min()), float(xs.max())
    top, bottom = float(ys.min()), float(ys.max())
    left = max(0.0, min(left, width - 1))
    right = max(0.0, min(right, width - 1))
    top = max(0.0, min(top, height - 1))
    bottom = max(0.0, min(bottom, height - 1))
    if right <= left or bottom <= top:
        raise ValueError("Degenerate YOLO box from polygon")
    return (
        ((left + right) / 2) / width,
        ((top + bottom) / 2) / height,
        (right - left) / width,
        (bottom - top) / height,
    )


def match_brightness(source: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Match mean brightness of source to reference inside the mask."""
    src = source.astype(np.float32)
    ref = reference.astype(np.float32)
    area = mask > 0
    if not np.any(area):
        return source
    src_mean = src[area].mean(axis=0)
    ref_mean = ref[area].mean(axis=0)
    scale = np.ones(3, dtype=np.float32)
    for channel in range(3):
        if src_mean[channel] > 1e-3:
            scale[channel] = ref_mean[channel] / src_mean[channel]
    scale = np.clip(scale, 0.55, 1.75)
    adjusted = np.clip(src * scale, 0, 255).astype(np.uint8)
    return adjusted


def soft_mask(quad: np.ndarray, width: int, height: int, feather_px: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
    if feather_px > 0:
        kernel = 2 * feather_px + 1
        mask = cv2.GaussianBlur(mask, (kernel, kernel), 0)
    return mask


def composite_plate(
    background: np.ndarray,
    plate: np.ndarray,
    quad: np.ndarray,
    feather_px: int = 2,
    brightness_match: bool = True,
) -> np.ndarray:
    height, width = background.shape[:2]
    plate_h, plate_w = plate.shape[:2]
    source = np.array(
        [[0, 0], [plate_w - 1, 0], [plate_w - 1, plate_h - 1], [0, plate_h - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, quad.astype(np.float32))
    # Extend edge colours under the feathered mask; zero padding created a black halo.
    warped = cv2.warpPerspective(plate, matrix, (width, height), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
    mask = soft_mask(quad, width, height, feather_px)
    if brightness_match:
        warped = match_brightness(warped, background, mask)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    blended = background.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def resolve_font(bold: bool = True) -> str:
    # Matplotlib ships the same licensed DejaVu font on Linux/macOS/Windows.
    from matplotlib import get_data_path
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(get_data_path()) / "fonts/ttf" / name
    if not path.is_file():
        raise FileNotFoundError("Install the project requirements (Matplotlib fonts are required)")
    return str(path)
