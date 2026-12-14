"""Shared, CPU-only experiment bookkeeping. No model imports on prepare/H1 paths."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path

import yaml

SIZE = (512, 128)
SCHEMA = 1
PACKAGES = ("torch", "diffusers", "transformers", "peft", "accelerate", "numpy", "Pillow")


def working_size(settings):
    """Model resolution may exceed the unchanged 512x128 handoff format."""
    scale = settings.get('working_scale', 1)
    if type(scale) is not int or not 1 <= scale <= 4:
        raise ValueError('working_scale must be an integer from 1 to 4')
    return tuple(value * scale for value in SIZE)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_bytes(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
                        + "\n").encode())


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Invalid CSV header: {path}")
        rows = list(reader)
        if any(None in row or any(v is None for v in row.values()) for row in rows):
            raise ValueError(f"Invalid CSV row: {path}")
        return rows


def write_csv(path, rows, fields):
    import io
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode("utf-8"))


@contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process is writing {directory}") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def versions():
    return {name: importlib.metadata.version(name) for name in PACKAGES}


def _merge(base, update):
    result = dict(base)
    for key, value in update.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(
            result.get(key), dict) else value
    return result


def load_config(path, seen=None):
    path = Path(path).resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError("Cyclic config inheritance")
    seen.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Config must be a mapping")
    parent = config.pop("extends", None)
    if parent:
        config = _merge(load_config(path.parent / parent, seen), config)
    config.setdefault("validation", {"seed": 137, "noise_samples": 2})
    if isinstance(config.get('generation'), dict):
        config['generation'].setdefault('safety_checker', 'replace')
    if isinstance(config.get("train"), dict):
        for key, value in {"variant": "lora", "conv_rank": 4, "conv_alpha": 4}.items():
            config["train"].setdefault(key, value)
    if set(config) != {"model", "caption", "train", "generation", "validation"}:
        raise ValueError("Config needs model, caption, train, generation, validation")
    expected = {
        "model": {"id", "revision", "local_files_only"},
        "train": {"seed", "rank", "alpha", "learning_rate", "batch_size", "max_steps",
                  "checkpoint_every", "precision", "max_grad_norm", "variant", "conv_rank", "conv_alpha"},
        "generation": {"seed", "prompt", "negative_prompt", "scheduler", "steps", "strength",
                       "guidance_scale", "lora_scale", "precision", "safety_checker"},
        "validation": {"seed", "noise_samples"},
    }
    for group, fields in expected.items():
        optional = ({'working_scale'} if group == 'train' else
                    {'working_scale', 'mode', 'controlnet'} if group == 'generation' else set())
        if not isinstance(config[group], dict) or not fields <= set(config[group]) or set(config[group]) - fields - optional:
            raise ValueError(f"Unknown or missing fields in {group}")
    working_size(config['train'])
    working_size(config['generation'])
    if not isinstance(config["model"]["local_files_only"], bool):
        raise ValueError("model.local_files_only must be boolean")
    for field in ("id", "revision"):
        if not isinstance(config["model"][field], str) or not config["model"][field].strip():
            raise ValueError(f"model.{field} must be a nonempty string")
    for field in ("prompt", "negative_prompt"):
        if not isinstance(config["generation"][field], str):
            raise ValueError(f"generation.{field} must be a string")
    for group in ("train", "generation"):
        for key, value in config[group].items():
            if isinstance(value, (int, float)) and (isinstance(value, bool) or not math.isfinite(value)):
                raise ValueError(f"Invalid {group}.{key}")
    train, gen = config["train"], config["generation"]
    mode = gen.get('mode', 'img2img')
    if mode not in {'img2img', 'text2img', 'controlnet'}:
        raise ValueError('generation.mode must be img2img, text2img or controlnet')
    if mode != 'img2img' and gen['strength'] != 1:
        raise ValueError('strength must be 1 for generation from pure noise')
    if mode == 'controlnet':
        control = gen.get('controlnet')
        fields = {'id', 'revision', 'scale', 'start', 'end', 'low_threshold', 'high_threshold'}
        if not isinstance(control, dict) or set(control) != fields:
            raise ValueError('A complete pinned ControlNet configuration is required')
        if not isinstance(control['id'], str) or not control['id'].strip() or not re.fullmatch(r'[0-9a-f]{40}', str(control['revision'])):
            raise ValueError('ControlNet needs a model ID and immutable commit revision')
        for key in ('scale', 'start', 'end'):
            if type(control[key]) not in (int, float) or not math.isfinite(control[key]):
                raise ValueError('Invalid ControlNet scale or guidance interval')
        if control['scale'] <= 0 or not 0 <= control['start'] < control['end'] <= 1:
            raise ValueError('Invalid ControlNet scale or guidance interval')
        if any(type(control[k]) is not int for k in ('low_threshold', 'high_threshold')) or not 0 <= control['low_threshold'] < control['high_threshold'] <= 255:
            raise ValueError('Invalid Canny thresholds')
    elif 'controlnet' in gen:
        raise ValueError('ControlNet settings require generation.mode=controlnet')
    if gen['safety_checker'] not in {'replace', 'flag_only'}:
        raise ValueError('generation.safety_checker must be replace or flag_only')
    if train["variant"] not in {"lora", "dora", "locon"}:
        raise ValueError("train.variant must be lora, dora or locon")
    for key in ("rank", "alpha", "conv_rank", "conv_alpha", "batch_size", "max_steps", "checkpoint_every"):
        if not isinstance(train[key], int) or train[key] < 1:
            raise ValueError(f"train.{key} must be a positive integer")
    if train["learning_rate"] <= 0 or train["max_grad_norm"] <= 0:
        raise ValueError("Learning rate and gradient norm must be positive")
    if gen["scheduler"] != "DDIM" or not isinstance(gen["steps"], int) or gen["steps"] < 1:
        raise ValueError("Use DDIM with positive integer steps")
    if not 0 < gen["strength"] <= 1 or int(gen["steps"] * gen["strength"]) < 1:
        raise ValueError("strength * steps must give at least one denoising step")
    if gen["guidance_scale"] < 0 or gen["lora_scale"] <= 0:
        raise ValueError("Invalid generation scales")
    for group in (train, gen):
        if group["precision"] not in ("bf16", "fp32"):
            raise ValueError("Supported precisions: bf16, fp32")
        if not isinstance(group["seed"], int) or not 0 <= group["seed"] < 2**32:
            raise ValueError("Seed must be an integer in [0, 2**32)")
    if not isinstance(config["caption"], str) or not config["caption"].strip():
        raise ValueError("A nonempty caption is required")
    for key in ("seed", "noise_samples"):
        value = config["validation"][key]
        if type(value) is not int or value < (1 if key == "noise_samples" else 0):
            raise ValueError(f"Invalid validation.{key}")
    return config


def safe_id(value):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe image ID: {value!r}")
    return value


def contained_file(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing file or path outside data directory: {relative}")
    return path


def model_reference(config, previous=None):
    """Resolve HF branches once; fingerprint local model directories by content."""
    spec = config["model"]
    candidate = Path(spec["id"]).expanduser()
    if previous:
        expected_id = str(candidate.resolve()) if candidate.is_dir() else spec["id"]
        if previous["id"] != expected_id:
            raise ValueError("Base model changed; use a new experiment directory")
    if candidate.is_dir():
        root = candidate.resolve()
        files = {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}
        if not files:
            raise ValueError("Local model directory is empty")
        reference = {"kind": "local", "id": str(root), "sha256": fingerprint(files)}
    else:
        from huggingface_hub import snapshot_download
        revision = previous["revision"] if previous else spec["revision"]
        root = Path(snapshot_download(
            spec["id"], revision=revision, local_files_only=spec.get("local_files_only", False),
            allow_patterns=["*.json", "tokenizer/*", "text_encoder/model.safetensors",
                            "unet/diffusion_pytorch_model.safetensors",
                            "vae/diffusion_pytorch_model.safetensors", "safety_checker/model.safetensors"],
        ))
        reference = {"kind": "hub", "id": spec["id"], "revision": root.name}
    if previous and reference != previous:
        raise ValueError("Base model changed; use a new experiment directory")
    return root, reference


def torch_device(name, precision):
    import torch
    device = torch.device(name)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Supported devices: cuda:N or cpu (technical tests)")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable")
        torch.cuda.set_device(device)
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 is not supported on this GPU; choose fp32")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU checks require precision: fp32")
    return device, torch.bfloat16 if precision == "bf16" else torch.float32
