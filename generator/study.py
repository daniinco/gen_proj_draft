"""Grouped CV, blinded development ablations and locked final H1 evaluation."""
from __future__ import annotations

import copy
import math
import random
import shutil
import statistics
from pathlib import Path

import yaml

from common import (fingerprint, lock, model_reference, read_csv, read_json, sha256,
                    write_csv, write_json)
from data import load_prepared, load_templates, template_inventory
from generation import adapter_metadata, generate
from h1 import CRITERIA, make_pack, read_ratings, verify_pack
from research_stats import clustered_delta
from training import train


def load_settings(path):
    settings = yaml.safe_load(Path(path).read_text())
    keys = {"folds", "split_seed", "training_seeds", "development_templates", "development_seed",
            "strengths", "final_training_seed", "final_generation_seeds", "h1_pairs"}
    if not isinstance(settings, dict) or set(settings) != keys:
        raise ValueError("Invalid study settings")
    for key in ("folds", "development_templates", "h1_pairs"):
        if type(settings[key]) is not int or settings[key] < (2 if key == "folds" else 1):
            raise ValueError(f"Invalid {key}")
    for key in ("split_seed", "development_seed", "final_training_seed"):
        if type(settings[key]) is not int or not 0 <= settings[key] < 2**32:
            raise ValueError(f"Invalid {key}")
    for key in ("training_seeds", "final_generation_seeds"):
        values = settings[key]
        if not isinstance(values, list) or not values or len(set(values)) != len(values) or any(
            type(v) is not int or not 0 <= v < 2**32 for v in values
        ):
            raise ValueError(f"Invalid {key}")
    values = settings["strengths"]
    if not isinstance(values, list) or not values or len(set(values)) != len(values) or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1 for v in values
    ):
        raise ValueError("Invalid strengths")
    return settings


def grouped_folds(rows, count, seed):
    groups = sorted({row["frame_id"] for row in rows})
    if len(groups) < count:
        raise ValueError("Fewer frame groups than folds")
    random.Random(seed).shuffle(groups)
    assignment = {group: index % count for index, group in enumerate(groups)}
    return [([row for row in rows if assignment[row["frame_id"]] != fold],
             [row for row in rows if assignment[row["frame_id"]] == fold]) for fold in range(count)]


def materialize(source, inventory, rows, target, partition):
    target.mkdir(parents=True, exist_ok=True)
    manifest = {k: v for k, v in inventory.items() if k != "sha256"}
    manifest.update(images=rows, partition=partition, parent_sha256=inventory["sha256"])
    manifest["sha256"] = fingerprint(manifest)
    for row in rows:
        destination = target / row["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / row["path"], destination)
    write_json(target / "manifest.json", manifest)
    return manifest["sha256"]


def initialize(data, templates, output, config, settings, template_root=None):
    data, output = Path(data).resolve(), Path(output).resolve()
    inventory = load_prepared(data)
    source_templates = load_templates(templates, template_root)
    training_templates = [r for r in source_templates if r["pool"] == "train"]
    h1_templates = [r for r in source_templates if r["pool"] == "h1"]
    if len(h1_templates) != settings["h1_pairs"]:
        raise ValueError("The final H1 pool must have the predeclared number of pairs")
    if any(r["pool"] == "dev" for r in source_templates):
        raise ValueError("Study initialization needs original train/h1 pools, not an earlier dev selection")
    if settings["development_templates"] > len(training_templates):
        raise ValueError("Not enough train templates for development")
    if any(int(config["generation"]["steps"] * s) < 1 for s in settings["strengths"]):
        raise ValueError("Each strength must retain at least one denoising step")
    dev = random.Random(settings["split_seed"]).sample(training_templates, settings["development_templates"])
    input_identity = {"data_sha256": inventory["sha256"],
                      "templates_sha256": fingerprint(template_inventory(source_templates)),
                      "config": config, "settings": settings}
    with lock(output):
        if (output / "study.json").exists():
            plan = load_study(output)
            if plan["input"] != input_identity:
                raise ValueError("Study inputs changed; use a new directory")
            return plan
        snapshots = {}
        snapshots["data/full"] = materialize(data, inventory, inventory["images"], output / "data/full", "full-train")
        folds = []
        for index, (fit, validation) in enumerate(grouped_folds(inventory["images"], settings["folds"], settings["split_seed"])):
            for name, rows in (("train", fit), ("validation", validation)):
                relative = f"data/fold_{index:02d}/{name}"
                snapshots[relative] = materialize(data, inventory, rows, output / relative, relative)
            folds.append({"fold": index, "train_images": len(fit), "validation_images": len(validation),
                          "train_groups": len({r['frame_id'] for r in fit}),
                          "validation_groups": len({r['frame_id'] for r in validation})})
        registries = {}
        for name, rows in (("final", source_templates), ("development", dev)):
            records = []
            for row in rows:
                pool = "dev" if name == "development" else row["pool"]
                relative = f"{pool}/{row['template_id']}.png"
                destination = output / "templates" / name / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(row["path"], destination)
                records.append({**row, "pool": pool, "path": relative})
            csv_path = output / "templates" / name / "templates.csv"
            write_csv(csv_path, records, list(records[0]))
            registries[name] = fingerprint(template_inventory(load_templates(csv_path)))
        trials = []
        for fold in folds:
            for seed in settings["training_seeds"]:
                training_id = f"fold_{fold['fold']:02d}_seed_{seed}"
                for strength in settings["strengths"]:
                    trial_id = f"{training_id}_strength_{str(strength).replace('.', 'p')}"
                    trials.append({"id": trial_id, "training_id": training_id,
                                   "fold": fold["fold"], "training_seed": seed, "strength": strength})
        plan = {"schema": 1, "input": input_identity, "datasets": snapshots,
                "template_registries": registries, "folds": folds, "trials": trials,
                "selection_rule": "max mean dev D usability; then D realism; then lower strength; median CV best step"}
        plan["sha256"] = fingerprint(plan)
        write_json(output / "study.json", plan)
        write_csv(output / "folds.csv", folds, list(folds[0]))
        return plan


def load_study(root):
    root = Path(root)
    plan = read_json(root / "study.json")
    if fingerprint({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]:
        raise ValueError("Study manifest changed")
    for relative, expected in plan["datasets"].items():
        if load_prepared(root / relative)["sha256"] != expected:
            raise ValueError("Study crop data changed")
    for name, expected in plan["template_registries"].items():
        rows = load_templates(root / "templates" / name / "templates.csv")
        if fingerprint(template_inventory(rows)) != expected:
            raise ValueError("Study templates changed")
    return plan


def execution_config(root, plan):
    """All folds and refits share one immutable base-model commit."""
    config = copy.deepcopy(plan["input"]["config"])
    path = root / "execution.json"
    with lock(root / ".execution"):
        previous = read_json(path) if path.exists() else None
        _, reference = model_reference(config, previous["base_model"] if previous else None)
        if previous and previous["study_sha256"] != plan["sha256"]:
            raise ValueError("Execution belongs to another study")
        write_json(path, {"study_sha256": plan["sha256"], "base_model": reference})
    if reference["kind"] == "hub":
        config["model"]["revision"] = reference["revision"]
    return config


def run_development(root, device="cuda:0"):
    root = Path(root).resolve()
    plan = load_study(root)
    if (root / "selection.json").exists():
        raise ValueError("Selection is already locked; use final-run or a new study")
    config = execution_config(root, plan)
    settings = plan["input"]["settings"]
    trained = set()
    for trial in plan["trials"]:
        training_dir = root / "training" / trial["training_id"]
        candidate = copy.deepcopy(config)
        candidate["train"]["seed"] = trial["training_seed"]
        if trial["training_id"] not in trained:
            data = root / f"data/fold_{trial['fold']:02d}"
            train(data / "train", training_dir, candidate, device,
                  resume=(training_dir / "protocol.json").exists(), validation_data=data / "validation")
            trained.add(trial["training_id"])
        candidate["generation"].update(strength=trial["strength"], seed=settings["development_seed"])
        directory = root / "trials" / trial["id"]
        generate(root / "templates/development/templates.csv", directory / "generation", candidate,
                 "dev", ["C", "D"], training_dir / "adapter", device_name=device)
        make_pack(directory / "generation", directory / "pack", settings["development_templates"],
                  seed=settings["split_seed"], pool="dev")
    return {"status": "awaiting_independent_ratings", "trials": len(plan["trials"]),
            "instruction": "Rate each trials/<id>/pack/blind and run h1-report into trials/<id>/report"}


def verified_report(directory, generation):
    """Reject copied reports from another fold, strength, adapter or seed."""
    summary = read_json(directory / "summary.json")
    inputs = read_json(directory / "inputs.json")
    mapping, pack = verify_pack(directory.parent / "pack")
    if summary.get("status") != "complete" or inputs["pack_sha256"] != fingerprint(pack):
        raise ValueError("Incomplete or mismatched human report")
    pool = summary["pool"]
    if pool != pack["pool"]:
        raise ValueError("Report pool changed")
    for mode in ("C", "D"):
        protocol = read_json(generation / pool / mode / "protocol.json")
        if fingerprint(protocol) != pack["source_protocols"][mode]:
            raise ValueError("Report does not belong to this generation")
    if summary["design"] != pack["design"]:
        raise ValueError("Report design changed")
    ids = {r["sample_id"] for r in mapping}
    evaluation = inputs.get('evaluation')
    single = evaluation in {'single_human_dev', 'single_assistant_h1'}
    expected_pool = 'h1' if evaluation == 'single_assistant_h1' else 'dev'
    if single and (pool != expected_pool or inputs.get('rater_count') != 1 or
                   summary.get('evaluation') != evaluation or summary.get('rater_count') != 1 or
                   inputs.get('rater_2_sha256') is not None or summary.get('agreement') is not None):
        raise ValueError('Invalid single-observer assessment evidence')
    if evaluation == 'single_assistant_h1' and (
            inputs.get('assessor') != 'assistant' or summary.get('assessor') != 'assistant'):
        raise ValueError('Assistant assessment must identify the assessor')
    ratings = []
    for name in (("rater_1",) if single else ("rater_1", "rater_2")):
        path = directory / f"{name}.csv"
        if sha256(path) != inputs[f"{name}_sha256"]:
            raise ValueError("Source ratings changed")
        ratings.append(read_ratings(path, ids))
    disputed = set() if single else {key for key in ids if any(ratings[0][key][f] != ratings[1][key][f] for f in CRITERIA)}
    consensus = {}
    if disputed:
        path = directory / "consensus.csv"
        if sha256(path) != inputs["consensus_sha256"]:
            raise ValueError("Consensus ratings changed")
        consensus = read_ratings(path, disputed)
    chosen = {key: consensus.get(key, ratings[0][key]) for key in ids}
    expected_pairs = {}
    for row in mapping:
        expected_pairs.setdefault(row["template_id"], {})[row["mode"]] = int(
            all(chosen[row["sample_id"]][f] for f in CRITERIA[:3]))
    pairs = read_csv(directory / "paired.csv")
    if len(pairs) != summary["pairs"] or len({r['template_id'] for r in pairs}) != len(pairs):
        raise ValueError("Invalid paired results")
    if any(r[k] not in {"0", "1"} for r in pairs for k in ("C", "D")):
        raise ValueError("Invalid paired rating value")
    if {r['template_id']: {m: int(r[m]) for m in ("C", "D")} for r in pairs} != expected_pairs:
        raise ValueError("Paired results differ from source ratings")
    if {r['template_id'] for r in pairs} != {r['template_id'] for r in protocol['templates']}:
        raise ValueError("Report template IDs changed")
    for mode in ("C", "D"):
        metric = next(m for m in summary["metrics"] if m["mode"] == mode)
        usable = sum(int(r[mode]) for r in pairs)
        if metric["total"] != len(pairs) or metric["usable"] != usable or abs(
            metric["usable_rate"] - usable / len(pairs)) > 1e-8:
            raise ValueError("Aggregate ratings differ from the pairs")
        realistic = sum(chosen[r["sample_id"]]["realistic"] for r in mapping if r["mode"] == mode)
        if abs(metric["realistic_rate"] - realistic / len(pairs)) > 1e-8:
            raise ValueError("Realism aggregate differs from source ratings")
    actual_delta = 100 * sum(int(r['D']) - int(r['C']) for r in pairs) / len(pairs)
    if abs(actual_delta - summary["usable_delta_pp"]) > 1e-8:
        raise ValueError("Paired results differ from the summary")
    return summary, pairs


def verified_training(root, directory, plan, settings, data_sha256, validation_sha256=None):
    execution = read_json(root / "execution.json")
    if execution["study_sha256"] != plan["sha256"]:
        raise ValueError("Model execution belongs to another study")
    metadata = adapter_metadata(directory / "adapter", execution["base_model"])
    protocol = read_json(directory / "protocol.json")
    completed = read_json(directory / "trained.json")
    if metadata["train"] != settings or protocol["train"] != settings or (
        protocol["data_sha256"] != data_sha256 or protocol["caption"] != plan["input"]["config"]["caption"]
    ) or metadata["protocol_sha256"] != fingerprint(protocol) or (
        completed["status"] != "complete" or completed["adapter_sha256"] != metadata["weights_sha256"]
        or completed["protocol_sha256"] != fingerprint(protocol)
    ):
        raise ValueError("Training does not match the study fold, seed or budget")
    selection = metadata["selection"]
    if validation_sha256 is not None:
        expected = {"data_sha256": validation_sha256, **plan["input"]["config"]["validation"],
                    "selection": "minimum_fixed_noise_mse"}
        if protocol.get("validation") != expected or selection["method"] != "minimum_fixed_noise_mse":
            raise ValueError("CV training needs held-out checkpoint selection")
    elif selection["method"] != "fixed_budget" or metadata["step"] != settings["max_steps"]:
        raise ValueError("Final training must use the frozen budget")
    return metadata


def verify_design(root, plan, summary, metadata, pool, seed, strength):
    generation = {**plan["input"]["config"]["generation"], "seed": seed, "strength": strength}
    registry = "development" if pool == "dev" else "final"
    templates = load_templates(root / "templates" / registry / "templates.csv")
    expected = {"generation": generation, "base_model": metadata["base_model"], "adapter": metadata,
                "templates_sha256": fingerprint(template_inventory([r for r in templates if r["pool"] == pool]))}
    if summary["pool"] != pool or summary["design"] != expected:
        raise ValueError("Report does not match the frozen trial design")


def select(root):
    root = Path(root).resolve()
    plan = load_study(root)
    rows, evidence, steps = [], {"execution.json": sha256(root / "execution.json")}, {}
    for trial in plan["trials"]:
        directory = root / "trials" / trial["id"]
        summary, _ = verified_report(directory / "report", directory / "generation")
        if summary["pool"] != "dev":
            raise ValueError("Final H1 cannot be used for selection")
        metrics = {m["mode"]: m for m in summary["metrics"]}
        fold = f"data/fold_{trial['fold']:02d}"
        metadata = verified_training(root, root / "training" / trial["training_id"], plan,
                                     {**plan["input"]["config"]["train"], "seed": trial["training_seed"]},
                                     plan["datasets"][f"{fold}/train"], plan["datasets"][f"{fold}/validation"])
        verify_design(root, plan, summary, metadata, "dev", plan["input"]["settings"]["development_seed"], trial["strength"])
        rows.append({**trial, "C_usable": metrics["C"]["usable_rate"], "D_usable": metrics["D"]["usable_rate"],
                     "D_realistic": metrics["D"]["realistic_rate"], "delta_pp": summary["usable_delta_pp"],
                     "best_step": metadata["step"], "validation_mse": metadata["selection"]["validation_loss"]})
        steps[trial["training_id"]] = metadata["step"]
        for name in ("adapter/metadata.json", "adapter/pytorch_lora_weights.safetensors", "protocol.json", "trained.json", "validation.csv"):
            path = root / "training" / trial["training_id"] / name
            evidence[str(path.relative_to(root))] = sha256(path)
        for name in ("summary.json", "paired.csv", "inputs.json", "rater_1.csv", "rater_2.csv", "consensus.csv"):
            path = directory / "report" / name
            if path.exists():
                evidence[str(path.relative_to(root))] = sha256(path)
    groups = []
    for strength in plan["input"]["settings"]["strengths"]:
        chosen = [r for r in rows if r["strength"] == strength]
        groups.append({"strength": strength, "runs": len(chosen),
                       "D_usable_mean": statistics.mean(r["D_usable"] for r in chosen),
                       "D_usable_sd": statistics.stdev(r["D_usable"] for r in chosen) if len(chosen) > 1 else None,
                       "D_realistic_mean": statistics.mean(r["D_realistic"] for r in chosen),
                       "delta_pp_mean": statistics.mean(r["delta_pp"] for r in chosen)})
    winner = sorted(groups, key=lambda r: (-r["D_usable_mean"], -r["D_realistic_mean"], r["strength"]))[0]
    selection = {"study_sha256": plan["sha256"], "strength": winner["strength"],
                 "training_steps": int(statistics.median(steps.values())),
                 "rule": plan["selection_rule"], "evidence": evidence, "development": groups}
    selection["sha256"] = fingerprint(selection)
    with lock(root):
        path = root / "selection.json"
        if path.exists() and read_json(path) != selection:
            raise ValueError("Selection is frozen; create a new study to change development results")
        write_csv(root / "development_runs.csv", rows, list(rows[0]))
        write_csv(root / "development_summary.csv", groups, list(groups[0]))
        write_json(path, selection)
    return selection


def load_selection(root, plan):
    selection = read_json(root / "selection.json")
    if selection["study_sha256"] != plan["sha256"] or fingerprint(
        {k: v for k, v in selection.items() if k != "sha256"}) != selection["sha256"]:
        raise ValueError("Frozen selection changed")
    for relative, expected in selection["evidence"].items():
        if sha256(root / relative) != expected:
            raise ValueError("Development evidence changed after selection")
    return selection


def refit_config(root, plan):
    """The final training budget depends on CV, not on visual ratings."""
    steps = {}
    for trial in plan['trials']:
        if trial['training_id'] in steps:
            continue
        fold = f"data/fold_{trial['fold']:02d}"
        metadata = verified_training(
            root, root / 'training' / trial['training_id'], plan,
            {**plan['input']['config']['train'], 'seed': trial['training_seed']},
            plan['datasets'][f'{fold}/train'], plan['datasets'][f'{fold}/validation'])
        steps[trial['training_id']] = metadata['step']
    config = execution_config(root, plan)
    config['train'].update(max_steps=int(statistics.median(steps.values())),
                           seed=plan['input']['settings']['final_training_seed'])
    return config


def run_final(root, device="cuda:0"):
    root = Path(root).resolve()
    plan = load_study(root)
    selection = load_selection(root, plan)  # Cannot evaluate H1 before selection.
    settings = plan["input"]["settings"]
    config = refit_config(root, plan)
    if config['train']['max_steps'] != selection['training_steps']:
        raise ValueError('Final training budget differs from the frozen selection')
    config["generation"]["strength"] = selection["strength"]
    training_dir = root / "final/training"
    train(root / "data/full", training_dir, config, device, resume=(training_dir / "protocol.json").exists())
    write_json(root / "final/protocol.json", {"selection_sha256": selection["sha256"], "config": config,
                                              "generation_seeds": settings["final_generation_seeds"]})
    config["generation"]["seed"] = settings["final_generation_seeds"][0]
    generate(root / "templates/final/templates.csv", root / "final/production", config,
             "train", ["C", "D"], training_dir / "adapter", device_name=device)
    for seed in settings["final_generation_seeds"]:
        config["generation"]["seed"] = seed
        directory = root / "final/h1" / f"seed_{seed}"
        generate(root / "templates/final/templates.csv", directory / "generation", config,
                 "h1", ["C", "D"], training_dir / "adapter", device_name=device)
        make_pack(directory / "generation", directory / "pack", settings["h1_pairs"],
                  seed=settings["split_seed"] + seed, pool="h1")
    return {"status": "awaiting_final_human_ratings", "selection_sha256": selection["sha256"]}


def summarize_final(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    plan = load_study(root)
    selection = load_selection(root, plan)
    settings = plan["input"]["settings"]
    rows, all_pairs, evidence = [], [], {}
    expected_ids = None
    expected_adapter = verified_training(root, root / "final/training", plan,
                                        {**plan["input"]["config"]["train"], "seed": settings["final_training_seed"],
                                         "max_steps": selection["training_steps"]}, plan["datasets"]["data/full"])
    final_protocol = read_json(root / "final/protocol.json")
    if final_protocol["selection_sha256"] != selection["sha256"]:
        raise ValueError("Final run uses another selection")
    expected_config = copy.deepcopy(plan["input"]["config"])
    expected_config["train"] = expected_adapter["train"]
    expected_config["generation"]["strength"] = selection["strength"]
    if expected_adapter["base_model"]["kind"] == "hub":
        expected_config["model"]["revision"] = expected_adapter["base_model"]["revision"]
    if final_protocol["config"] != expected_config or final_protocol["generation_seeds"] != settings["final_generation_seeds"]:
        raise ValueError("Final configuration changed")
    for seed in settings["final_generation_seeds"]:
        directory = root / "final/h1" / f"seed_{seed}"
        summary, pairs = verified_report(directory / "report", directory / "generation")
        verify_design(root, plan, summary, expected_adapter, "h1", seed, selection["strength"])
        ids = {r["template_id"] for r in pairs}
        if expected_ids is not None and ids != expected_ids:
            raise ValueError("Final seed runs must use the same H1 templates")
        expected_ids = ids
        metrics = {r["mode"]: r for r in summary["metrics"]}
        rows.append({"generation_seed": seed, "training_seed": settings["final_training_seed"],
                     "C_usable": metrics["C"]["usable_rate"], "D_usable": metrics["D"]["usable_rate"],
                     "C_realistic": metrics["C"]["realistic_rate"], "D_realistic": metrics["D"]["realistic_rate"],
                     "evaluation": summary.get("evaluation", "two_human_raters"),
                     "rater_agreement_mean": (statistics.mean(summary["agreement"].values())
                                              if summary["agreement"] is not None else None),
                     "disputed_images": summary["disagreements"],
                     "delta_pp": summary["usable_delta_pp"], "ci_low": summary["usable_delta_ci95_pp"][0],
                     "ci_high": summary["usable_delta_ci95_pp"][1]})
        all_pairs.extend({**r, "generation_seed": seed} for r in pairs)
        for name in ("summary.json", "paired.csv", "inputs.json", "rater_1.csv", "rater_2.csv", "consensus.csv"):
            path = directory / "report" / name
            if path.exists():
                evidence[str(path.relative_to(root))] = sha256(path)
    result = {"status": "complete", "selection_sha256": selection["sha256"], "generation_runs": len(rows),
              "training_runs": 1, "independent_templates": len(expected_ids),
              "delta_pp_mean": statistics.mean(r["delta_pp"] for r in rows),
              "delta_pp_sd": statistics.stdev(r["delta_pp"] for r in rows) if len(rows) > 1 else None,
              "cluster_bootstrap": clustered_delta(all_pairs), "per_seed": rows, "evidence": evidence,
              "limitation": "Generation-seed repeats share one refitted LoRA. They do not measure training-seed variance."}
    with lock(output):
        path = output / "summary.json"
        if path.exists() and read_json(path) != result:
            raise ValueError("Summary inputs changed; choose another output directory")
        write_csv(output / "per_seed.csv", rows, list(rows[0]))
        write_csv(output / "paired_all_seeds.csv", all_pairs, ["template_id", "C", "D", "generation_seed"])
        write_json(path, result)
    return result
