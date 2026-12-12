"""Synthetic end-to-end evidence fixtures; never project experiment results."""
import shutil
from pathlib import Path

import pytest
import torch
from pypdf import PdfReader
from safetensors.torch import load_file

from common import read_csv, read_json, write_csv
from data import prepare
from h1 import CRITERIA, RATING_FIELDS, report
from research_stats import clustered_delta, mean_ci
from reporting import build_report
from study import (grouped_folds, initialize, load_selection, load_study, materialize,
                   run_development, run_final, select, summarize_final)
from validation import disjoint
from training import train
from test_diffusion import tiny_model, tiny_config
from test_workflow import crops_fixture, templates_fixture


def settings():
    return {"folds": 2, "split_seed": 2026, "training_seeds": [42],
            "development_templates": 1, "development_seed": 42, "strengths": [0.5, 1.0],
            "final_training_seed": 42, "final_generation_seeds": [11, 22], "h1_pairs": 1}


def dummy_ratings(directory, d_usable=True, c_usable=True):
    # Deliberately fabricated labels for code tests, not human project evaluation.
    mapping = read_csv(directory / "pack/private/key.csv")
    rows = []
    for item in mapping:
        value = int(d_usable if item["mode"] == "D" else c_usable)
        rows.append({"sample_id": item["sample_id"], **{field: value for field in CRITERIA},
                     "notes": "SYNTHETIC TEST LABEL"})
    for name in ("one.csv", "two.csv"):
        write_csv(directory / name, rows, RATING_FIELDS)
    report(directory / "pack", directory / "one.csv", directory / "two.csv", directory / "report")


def test_grouped_cv_keeps_all_crops_of_a_frame_together():
    rows = [{"frame_id": str(i // 2), "instance_id": str(i)} for i in range(12)]
    folds = grouped_folds(rows, 3, 42)
    assert folds == grouped_folds(rows, 3, 42)
    seen = []
    for fit, validation in folds:
        assert not {r['frame_id'] for r in fit} & {r['frame_id'] for r in validation}
        seen.extend(r['instance_id'] for r in validation)
    assert sorted(seen) == sorted(r['instance_id'] for r in rows)


def test_cluster_bootstrap_does_not_count_seeds_as_new_templates():
    rows = [{"template_id": str(i), "C": 0, "D": i % 2} for i in range(10)]
    once, repeated = clustered_delta(rows), clustered_delta(rows * 3)
    assert once == repeated
    assert once["units"] == 10
    assert mean_ci([1, 1, 1], scale=100)["ci95"] == [100, 100]


def test_validation_resume_and_leakage(tmp_path, tiny_model):
    config = tiny_config(tiny_model)
    crops, splits = crops_fixture(tmp_path)
    inventory = prepare(crops, splits, tmp_path / "all", config["caption"])
    with pytest.raises(ValueError, match="leakage"):
        disjoint(inventory, inventory)
    for name, rows in (("fit", inventory["images"][:1]), ("valid", inventory["images"][1:])):
        materialize(tmp_path / "all", inventory, rows, tmp_path / name, name)
    train(tmp_path / "fit", tmp_path / "full", config, "cpu", validation_data=tmp_path / "valid")
    train(tmp_path / "fit", tmp_path / "resumed", config, "cpu", stop_after=1, validation_data=tmp_path / "valid")
    train(tmp_path / "fit", tmp_path / "resumed", config, "cpu", resume=True, validation_data=tmp_path / "valid")
    a = load_file(tmp_path / "full/adapter/pytorch_lora_weights.safetensors")
    b = load_file(tmp_path / "resumed/adapter/pytorch_lora_weights.safetensors")
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert read_csv(tmp_path / "full/validation.csv") == read_csv(tmp_path / "resumed/validation.csv")
    metadata = read_json(tmp_path / "full/adapter/metadata.json")
    assert metadata["selection"]["method"] == "minimum_fixed_noise_mse"
    assert metadata["selection"]["completed_steps"] == 2


def test_complete_study_locks_selection_and_builds_pdf(tmp_path, tiny_model):
    config = tiny_config(tiny_model)
    crops, splits = crops_fixture(tmp_path)
    prepared = tmp_path / "prepared"
    prepare(crops, splits, prepared, config["caption"])
    templates = templates_fixture(tmp_path / "templates")
    root = tmp_path / "study"
    plan = initialize(prepared, templates, root, config, settings())
    assert len(plan["trials"]) == 4
    assert initialize(prepared, templates, root, config, settings()) == plan
    assert all(r["pool"] == "dev" for r in read_csv(root / "templates/development/templates.csv"))
    with pytest.raises(FileNotFoundError):
        run_final(root, "cpu")
    result = run_development(root, "cpu")
    assert result["status"] == "awaiting_independent_ratings"
    assert not (root / "final").exists()
    with pytest.raises(FileNotFoundError):
        select(root)
    for trial in plan["trials"]:
        dummy_ratings(root / "trials" / trial["id"], d_usable=trial["strength"] == 1.0)
    # A complete pack/report/generation copied from another strength must fail.
    first, second = [root / "trials" / t["id"] for t in plan["trials"][:2]]
    backup = root / "saved-trial"
    first.rename(backup)
    shutil.copytree(second, first)
    with pytest.raises(ValueError, match="trial design"):
        select(root)
    shutil.rmtree(first)
    backup.rename(first)
    chosen = select(root)
    assert chosen["strength"] == 1.0
    assert select(root) == chosen
    with pytest.raises(ValueError, match="locked"):
        run_development(root, "cpu")
    run_final(root, "cpu")
    for seed in settings()["final_generation_seeds"]:
        dummy_ratings(root / f"final/h1/seed_{seed}", c_usable=False)
    result = summarize_final(root, tmp_path / "summary")
    assert result["generation_runs"] == 2
    assert result["training_runs"] == 1
    assert result["independent_templates"] == 1
    assert result["delta_pp_mean"] == 100
    output = tmp_path / "pdf-report"
    build_report(root, output, pdf=True)
    pdf = PdfReader(output / "report.pdf")
    text = "\n".join(page.extract_text() for page in pdf.pages)
    assert "Генератор российских номеров" in text
    assert "100.00" in text
    assert len(pdf.pages) >= 3
    assert (output / "figures/method.png").exists()
    assert "2099" not in text
    # The team report requires every declared mode/seed. Synthetic H2 values
    # below are test fixtures and are never exported as project measurements.
    import hashlib
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location("team_report", Path(__file__).resolve().parents[2] / "tools/build_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector = tmp_path / "detector-fixture"
    with pytest.raises(FileNotFoundError):
        module.build(output, detector, tmp_path / "team-report", ["TEST FIXTURE"], [42, 137])
    detector.mkdir()
    (detector / "protocol.json").write_text(json.dumps(dict(model="test-fixture", imgsz=32, batch=1, epochs=1, samples_per_epoch=2, lr0=.001, small_area=.01)))
    for mode in "ABCD":
        for seed in [42, 137]:
            directory = detector / "train" / mode / str(seed)
            (directory / "weights").mkdir(parents=True)
            (directory / "weights/best.pt").write_bytes(b"SYNTHETIC TEST CHECKPOINT")
            (directory / "trained.json").write_text(json.dumps({"checkpoint_sha256": hashlib.sha256(b"SYNTHETIC TEST CHECKPOINT").hexdigest(), "inventory_sha256": "fixture", "optimizer_steps": 2}))
            target = detector / "evaluation" / mode / str(seed)
            target.mkdir(parents=True)
            (target / "metrics.json").write_text(json.dumps(dict(mode=mode, seed=seed, test_sha256="test-fixture", optimizer_steps=2, ap50_95=.5, ap50=.5, precision=.5, recall=.5, small_recall=None, unique_train=2, inventory_sha256="fixture", checkpoint_sha256=hashlib.sha256(b"SYNTHETIC TEST CHECKPOINT").hexdigest())))
    team_pdf = module.build(output, detector, tmp_path / "team-report", ["TEST FIXTURE"], [42, 137])
    assert len(PdfReader(team_pdf).pages) > len(pdf.pages)
    import re
    for relative in re.findall(r'!\[[^\]]*\]\(([^)]+)\)', (team_pdf.parent / "report.md").read_text()):
        assert (team_pdf.parent / relative).is_file()
    changed = detector / "evaluation/A/42/metrics.json"
    row = json.loads(changed.read_text())
    row["checkpoint_sha256"] = "wrong"
    changed.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Metrics do not match"):
        module.build(output, detector, tmp_path / "bad-report", ["TEST FIXTURE"], [42, 137])

    # Selection is bound to the exact development evidence.
    evidence = next(iter(chosen["evidence"]))
    with (root / evidence).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="evidence changed"):
        load_selection(root, plan)
