#!/usr/bin/env python3
"""Train and evaluate the plate detector in separate stages."""

import argparse
import os
import platform
import sys
import time
from pathlib import Path

import yaml

from data import MODES, prepare_data, read_json, sha256, verify_holdouts, write_json
from evaluation import evaluate_at, predict, save_error_examples, select_threshold, summarize

DEFAULT_CONFIG = Path(__file__).with_name("experiment.yaml")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("--data", type=Path, help="directory with A.yaml, B.yaml, C.yaml, D.yaml")
    parser.add_argument("--out", type=Path, required=True, help="directory for one experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--device", help="one GPU index or cpu/mps")
    args = parser.parse_args()
    if args.stage in {"prepare", "train"} and not args.data:
        parser.error("--data is required for prepare and train")
    if args.stage != "prepare" and not args.device:
        parser.error("--device is required for train and evaluate")
    if args.device and args.device not in {"cpu", "mps"} and not args.device.isdecimal():
        parser.error("--device must select one GPU, cpu or mps")
    args.out = args.out.resolve()
    args.modes = list(dict.fromkeys(args.modes))
    return args


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("samples_per_epoch", "batch", "epochs", "imgsz"):
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["samples_per_epoch"] % config["batch"]:
        raise ValueError("samples_per_epoch must be divisible by batch")
    if config["imgsz"] % 32:
        raise ValueError("imgsz must be divisible by 32")
    if not 0 < config["small_area"] <= 1:
        raise ValueError("small_area must be in (0, 1]")
    return config


def train(YOLO, torch, version, config, args, data, mode, seed):
    run = args.out / "train" / mode / str(seed)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "trained.json").exists():
        completed = read_json(run / "trained.json")
        if completed["inventory_sha256"] != read_json(data / "manifest.json")["inventory_sha256"] or (
            sha256(run / "weights/best.pt") != completed["checkpoint_sha256"]
        ):
            raise ValueError(f"Completed run {mode}/{seed} has changed data or weights")
        print(f"Already trained: {mode}/{seed}")
        return
    lock = run / ".training"
    lock.mkdir()
    try:
        if (run / "weights").exists():
            raise ValueError(f"Incomplete run {run}. Move it aside before retrying.")
        initial = Path(config["model"]).expanduser()
        model = YOLO(str(initial), task="detect")
        # A post-hook counts actual optimizer updates, including any skipped AMP updates.
        completed_steps = 0

        def count_step(*_):
            nonlocal completed_steps
            completed_steps += 1

        def register_counter(trainer):
            trainer.optimizer.register_step_post_hook(count_step)

        model.add_callback("on_train_start", register_counter)
        start = time.monotonic()
        model.train(
            data=str(data / "train.yaml"), device=args.device,
            project=str(run.parent), name=run.name, exist_ok=True,
            epochs=config["epochs"], imgsz=config["imgsz"], batch=config["batch"],
            nbs=config["batch"], seed=seed, workers=config["workers"],
            optimizer="AdamW", lr0=config["lr0"], lrf=0.1, cos_lr=True,
            warmup_epochs=0, patience=0, save=True, val=True, amp=False,
            deterministic=True, cache=False, plots=False, rect=False, max_det=100,
            hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, degrees=3, translate=0.1,
            scale=0.35, fliplr=0.0, mosaic=0.0, mixup=0.0, close_mosaic=0,
        )
        elapsed = time.monotonic() - start
        expected = config["epochs"] * config["samples_per_epoch"] // config["batch"]
        if completed_steps != expected:
            raise ValueError(f"{mode}/{seed}: {completed_steps} optimizer steps, expected {expected}")
        best = run / "weights" / "best.pt"
        write_json(run / "trained.json", {
            "mode": mode, "seed": seed, "optimizer_steps": completed_steps,
            "training_seconds": round(elapsed, 2),
            "checkpoint_sha256": sha256(best),
            "torch": torch.__version__, "ultralytics": version,
            "platform": platform.platform(), "device": str(model.trainer.device),
            "hardware": (torch.cuda.get_device_name(model.trainer.device) if model.trainer.device.type == "cuda"
                         else platform.machine()),
            "inventory_sha256": read_json(data / "manifest.json")["inventory_sha256"],
        })
    finally:
        lock.rmdir()


def evaluate(YOLO, config, args, data, mode, seed):
    run = args.out / "train" / mode / str(seed)
    info_path = run / "trained.json"
    if not info_path.is_file():
        raise ValueError(f"{mode}/{seed}: train stage has not finished")
    target = args.out / "evaluation" / mode / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    info = read_json(info_path)
    manifest = read_json(data / "manifest.json")
    weights = run / "weights" / "best.pt"
    if info["inventory_sha256"] != manifest["inventory_sha256"] or sha256(weights) != info["checkpoint_sha256"]:
        raise ValueError(f"{mode}/{seed}: prepared dataset or checkpoint was replaced")
    if (target / "metrics.json").exists():
        previous = read_json(target / "metrics.json")
        if (previous.get("checkpoint_sha256") != info["checkpoint_sha256"] or
                previous.get("inventory_sha256") != manifest["inventory_sha256"]):
            raise ValueError(f"{mode}/{seed}: saved evaluation does not match this run")
        print(f"Already evaluated: {mode}/{seed}")
        return
    model = YOLO(str(weights), task="detect")
    options = dict(device=args.device, imgsz=config["imgsz"], batch=config["batch"],
                   conf=0.001, iou=0.7, max_det=100, half=False)
    dataset = args.out / "data" / "A" / "images"
    validation = predict(model, dataset / "val", options)
    if len(validation) != manifest["val"]:
        raise ValueError(f"{mode}/{seed}: not all validation frames were read")
    threshold = select_threshold(validation, config["small_area"])
    ap = model.val(data=str(data / "eval.yaml"), split="test", workers=config["workers"],
                   plots=False, project=str(target), name="ap", exist_ok=True, **options)
    predictions = predict(model, dataset / "test", options)
    if len(predictions) != manifest["test"]:
        raise ValueError(f"{mode}/{seed}: not all test frames were read")
    metrics, errors = evaluate_at(predictions, threshold, config["small_area"])
    write_json(target / "errors.json", errors)
    save_error_examples(errors, target / "examples")
    write_json(target / "metrics.json", {
        "mode": mode, "seed": seed, "unique_train": manifest["unique_train"],
        "optimizer_steps": info["optimizer_steps"], "test_images": len(predictions),
        "test_sha256": manifest["test_sha256"], "threshold": threshold,
        "checkpoint_sha256": info["checkpoint_sha256"],
        "inventory_sha256": manifest["inventory_sha256"],
        "ap50_95": float(ap.box.map), "ap50": float(ap.box.map50),
        **metrics, "training_seconds": info["training_seconds"],
    })


def main():
    args = parse_args()
    config = load_config(args.config)
    args.seeds = list(dict.fromkeys(args.seeds or config["seeds"]))
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = args.out / "protocol.json"
    # Seeds can be added later. Hyperparameters and initial weights are fixed after training starts.
    locked = {key: value for key, value in config.items() if key != "seeds"}
    model_path = Path(config["model"]).expanduser()
    if args.stage != "prepare" and not model_path.is_file():
        raise FileNotFoundError(f"Initial weights not found: {model_path}. See detector/README.md.")
    if model_path.is_file():
        locked["initial_weights_sha256"] = sha256(model_path)
    if protocol.exists() and read_json(protocol) != locked:
        raise ValueError("Experiment settings changed. Use the same config or choose a new --out.")
    if args.stage != "evaluate":
        staged = prepare_data(args.data.resolve(), args.out, args.modes, config["samples_per_epoch"])
        if args.stage == "prepare":
            print(f"Prepared data: {staged}")
            return
        if not protocol.exists():
            write_json(protocol, locked)
    elif not protocol.exists():
        raise ValueError("Train before evaluating.")

    (args.out / ".ultralytics").mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(args.out / ".ultralytics")
    os.environ["MPLCONFIGDIR"] = str(args.out / ".matplotlib")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    import torch
    import ultralytics
    from ultralytics import YOLO

    ultralytics.settings.update({"sync": False, "wandb": False, "mlflow": False})
    if args.stage == "evaluate":
        baseline = args.out / "data" / "A"
        verify_holdouts(baseline, read_json(baseline / "manifest.json"))
    for mode in args.modes:
        data = args.out / "data" / mode
        for seed in args.seeds:
            if args.stage == "train":
                train(YOLO, torch, ultralytics.__version__, config, args, data, mode, seed)
            else:
                evaluate(YOLO, config, args, data, mode, seed)
    if args.stage == "evaluate":
        rows = [read_json(path) for path in (args.out / "evaluation").glob("*/*/metrics.json")]
        if len({row["test_sha256"] for row in rows}) != 1:
            raise ValueError("Summary requires identical test data for all runs")
        summarize(args.out, sorted(rows, key=lambda row: (row["mode"], row["seed"])))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as error:
        sys.exit(str(error))
