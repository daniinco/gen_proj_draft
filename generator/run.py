#!/usr/bin/env python3
"""Commands for role 2. Run from united, or supply absolute paths."""
from __future__ import annotations

import argparse
import json
import os
import sys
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
    train.add_argument("--validation-data", type=Path, help="Disjoint prepared crops for checkpoint selection")
    train.add_argument("--stop-after", type=int, help="Diagnostic pause after this global step")
    generate = commands.add_parser("generate", help="Generate paired C/D images")
    generate.add_argument("--templates", type=Path, required=True)
    generate.add_argument("--template-root", type=Path)
    generate.add_argument("--out", type=Path, required=True)
    generate.add_argument("--config", type=Path, default=default_config)
    generate.add_argument("--pool", choices=["train", "dev", "h1"], required=True)
    generate.add_argument("--modes", choices=["C", "D"], nargs="+", default=["C", "D"])
    generate.add_argument("--adapter", type=Path)
    generate.add_argument("--device", default="cuda:0")
    generate.add_argument("--limit", type=int, help="Pilot only; use a separate output directory")
    pack = commands.add_parser("h1-pack", help="Build an anonymous H1 gallery and rating forms")
    pack.add_argument("--generation", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--expected-pairs", type=int, default=100)
    pack.add_argument("--seed", type=int, default=42)
    pack.add_argument("--pool", choices=["dev", "h1"], default="h1")
    report = commands.add_parser("h1-report", help="Compute H1 with explicit assessor provenance")
    report.add_argument("--pack", type=Path, required=True)
    report.add_argument("--rater-1", type=Path, required=True)
    report.add_argument("--rater-2", type=Path)
    report.add_argument("--assessor", choices=["human", "assistant"], default="human")
    report.add_argument("--consensus", type=Path)
    report.add_argument("--out", type=Path, required=True)
    init = commands.add_parser("study-init", help="Freeze grouped CV folds and development templates")
    init.add_argument("--data", type=Path, required=True)
    init.add_argument("--templates", type=Path, required=True)
    init.add_argument("--template-root", type=Path)
    init.add_argument("--config", type=Path, default=default_config)
    init.add_argument("--study-config", type=Path, default=Path(__file__).with_name("study.yaml"))
    init.add_argument("--out", type=Path, required=True)
    for name in ("study-run", "study-select", "study-final", "study-report"):
        command = commands.add_parser(name)
        command.add_argument("--study", type=Path, required=True)
        if name in {"study-run", "study-final"}:
            command.add_argument("--device", default="cuda:0")
        if name == "study-report":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--pdf", action="store_true", help="Build PDF using requirements-report.txt")
    init = commands.add_parser("comparison-init", help="Freeze adapter/rank/LR screening and shared CV inputs")
    init.add_argument("--data", type=Path, required=True)
    init.add_argument("--templates", type=Path, required=True)
    init.add_argument("--template-root", type=Path)
    init.add_argument("--config", type=Path, default=default_config)
    init.add_argument("--study-config", type=Path, default=Path(__file__).with_name("study.yaml"))
    init.add_argument("--grid", type=Path, default=Path(__file__).with_name("comparison.yaml"))
    init.add_argument("--out", type=Path, required=True)
    for name in ("comparison-run", "comparison-refit", "comparison-select", "comparison-final", "comparison-report"):
        command = commands.add_parser(name)
        command.add_argument("--comparison", type=Path, required=True)
        if name in {"comparison-run", "comparison-refit", "comparison-final"}:
            command.add_argument("--device", default="cuda:0")
        if name == "comparison-report":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--pdf", action="store_true")
    for name in ("train", "generate", "study-run", "study-final", "comparison-run", "comparison-refit", "comparison-final"):
        commands.choices[name].add_argument("--deadline", help="Stop the worker at an ISO timestamp with timezone; exit 124")
    return root


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parser().parse_args(argv)
    if getattr(args, "deadline", None):
        from budget import supervise, without_deadline
        code = supervise([sys.executable, str(Path(__file__).resolve()), *without_deadline(argv)], args.deadline)
        if code == 124:
            print(json.dumps({"status": "deadline_or_interrupt", "resume": "Rerun with a future deadline; completed checkpoints and images are reused."}))
        return code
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
        result = train(args.data, args.out, load_config(args.config), args.device, args.resume, args.stop_after,
                       args.validation_data)
    elif args.command == "generate":
        from generation import generate
        result = generate(args.templates, args.out, load_config(args.config), args.pool, args.modes,
                          args.adapter, args.template_root, args.device, args.limit)
    elif args.command == "h1-pack":
        from h1 import make_pack
        result = make_pack(args.generation, args.out, args.expected_pairs, args.seed, args.pool)
    elif args.command == "h1-report":
        from h1 import report
        result = report(args.pack, args.rater_1, args.rater_2, args.out, args.consensus, args.assessor)
    elif args.command == "study-init":
        from study import initialize, load_settings
        plan = initialize(args.data, args.templates, args.out, load_config(args.config),
                          load_settings(args.study_config), args.template_root)
        result = {"folds": len(plan["folds"]), "trials": len(plan["trials"]), "sha256": plan["sha256"]}
    elif args.command == "study-run":
        from study import run_development
        result = run_development(args.study, args.device)
    elif args.command == "study-select":
        from study import select
        result = select(args.study)
    elif args.command == "study-final":
        from study import run_final
        result = run_final(args.study, args.device)
    elif args.command == "comparison-init":
        from comparison import initialize_comparison, load_grid
        from study import load_settings
        plan = initialize_comparison(args.data, args.templates, args.out, load_config(args.config),
                                     load_settings(args.study_config), load_grid(args.grid), args.template_root)
        result = {"candidates": len(plan["candidates"]), "max_optimizer_steps": plan["max_optimizer_steps"], "sha256": plan["sha256"]}
    elif args.command.startswith("comparison-"):
        from comparison import run_comparison, refit_comparison, select_comparison, final_comparison, report_comparison
        if args.command == "comparison-run":
            result = run_comparison(args.comparison, args.device)
        elif args.command == "comparison-refit":
            result = refit_comparison(args.comparison, args.device)
        elif args.command == "comparison-select":
            result = select_comparison(args.comparison)
        elif args.command == "comparison-final":
            result = final_comparison(args.comparison, args.device)
        else:
            result = report_comparison(args.comparison, args.out, args.pdf)
    else:
        from reporting import build_report
        result = build_report(args.study, args.out, args.pdf)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if isinstance(result, dict) and result.get("status") == "needs_consensus" else 0


if __name__ == "__main__":
    raise SystemExit(main())
