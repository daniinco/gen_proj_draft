#!/usr/bin/env python3
"""Commands for role 2. Run from final_project, or supply absolute paths."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common import load_config


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    default_config = Path(__file__).with_name("config.yaml")
    prepare = commands.add_parser("prepare", help="Validate and copy real train crops")
    prepare.add_argument("--crops", type=Path, required=True)
    prepare.add_argument("--splits", type=Path, required=True)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.add_argument("--config", type=Path, default=default_config)
    train = commands.add_parser("train", help="Train or resume a single-GPU LoRA")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--config", type=Path, default=default_config)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--stop-after", type=int, help="Diagnostic pause after this global step")
    generate = commands.add_parser("generate", help="Generate paired C/D images")
    generate.add_argument("--templates", type=Path, required=True)
    generate.add_argument("--template-root", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--config", type=Path, default=default_config)
    generate.add_argument("--pool", choices=["train", "h1"], required=True)
    generate.add_argument("--modes", choices=["C", "D"], nargs="+", default=["C", "D"])
    generate.add_argument("--adapter", type=Path)
    generate.add_argument("--device", default="cuda:0")
    generate.add_argument("--limit", type=int, help="Pilot only; use a separate output directory")
    pack = commands.add_parser("h1-pack", help="Build an anonymous H1 gallery and rating forms")
    pack.add_argument("--generation", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--expected-pairs", type=int, default=100)
    pack.add_argument("--seed", type=int, default=42)
    report = commands.add_parser("h1-report", help="Compare two raters and compute H1")
    report.add_argument("--pack", type=Path, required=True)
    report.add_argument("--rater-1", type=Path, required=True)
    report.add_argument("--rater-2", type=Path, required=True)
    report.add_argument("--consensus", type=Path)
    report.add_argument("--out", type=Path, required=True)
    return root


def main():
    args = parser().parse_args()
    # Must be set before the first CUDA context for deterministic GEMM.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.command == "prepare":
        from data import prepare
        value = prepare(args.crops, args.splits, args.out, load_config(args.config)["caption"])
        result = {"images": len(value["images"]), "manifest_sha256": value["sha256"]}
    elif args.command == "train":
        from training import train
        if args.stop_after is not None and args.stop_after < 1:
            raise ValueError("stop-after must be positive")
        result = train(args.data, args.out, load_config(args.config), args.device, args.resume, args.stop_after)
    elif args.command == "generate":
        from generation import generate
        result = generate(args.templates, args.out, load_config(args.config), args.pool, args.modes,
                          args.adapter, args.template_root, args.device, args.limit)
    elif args.command == "h1-pack":
        from h1 import make_pack
        result = make_pack(args.generation, args.out, args.expected_pairs, args.seed)
    else:
        from h1 import report
        result = report(args.pack, args.rater_1, args.rater_2, args.out, args.consensus)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if isinstance(result, dict) and result.get("status") == "needs_consensus" else 0


if __name__ == "__main__":
    raise SystemExit(main())
