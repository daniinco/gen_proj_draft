import copy
import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from common import fingerprint, load_config, read_csv, read_json, sha256, write_csv, write_json
from data import load_prepared, load_templates, prepare
from generation import pair_seed, verified_records
from h1 import CRITERIA, RATING_FIELDS, make_pack, report


def plate(path, color="white", offset=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (512, 128), color)
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 507, 123), outline="black", width=3)
    draw.rectangle((30 + offset, 30, 50 + offset, 95), fill="black")
    image.save(path)


def crops_fixture(root):
    crops = root / "source"
    plate(crops / "lora" / "crop1.png")
    plate(crops / "lora" / "crop2.png", offset=20)
    rows = [{"instance_id": f"crop{i}", "frame_id": f"frame{i}", "for_lora": "1",
             "source_split": "train", "lora_path": f"lora/crop{i}.png"} for i in (1, 2)]
    write_csv(crops / "crops_manifest.csv", rows, list(rows[0]))
    splits = root / "splits.csv"
    write_csv(splits, [{"frame_id": f"frame{i}", "split": "train"} for i in (1, 2)], ["frame_id", "split"])
    return crops, splits


def test_prepare_train_only_and_immutable(tmp_path):
    crops, splits = crops_fixture(tmp_path)
    result = prepare(crops, splits, tmp_path / "prepared", "plate")
    assert len(result["images"]) == 2
    assert prepare(crops, splits, tmp_path / "prepared", "plate") == result
    plate(tmp_path / "prepared" / "images" / "crop1.png", offset=12)
    with pytest.raises(ValueError, match="changed"):
        load_prepared(tmp_path / "prepared")
    write_csv(splits, [{"frame_id": "frame1", "split": "test"}], ["frame_id", "split"])
    with pytest.raises(ValueError, match="train split"):
        prepare(crops, splits, tmp_path / "bad", "plate")


@pytest.mark.parametrize("problem", ["missing", "size", "duplicate", "escape"])
def test_invalid_training_inputs_fail(tmp_path, problem):
    crops, splits = crops_fixture(tmp_path)
    if problem == "missing":
        (crops / "lora/crop1.png").unlink()
    elif problem == "size":
        Image.new("RGB", (128, 128)).save(crops / "lora/crop1.png")
    elif problem == "duplicate":
        (crops / "lora/crop2.png").write_bytes((crops / "lora/crop1.png").read_bytes())
    else:
        rows = read_csv(crops / "crops_manifest.csv")
        rows[0]["lora_path"] = "../../outside.png"
        write_csv(crops / "crops_manifest.csv", rows, list(rows[0]))
    with pytest.raises(ValueError):
        prepare(crops, splits, tmp_path / "prepared", "plate")


def templates_fixture(root):
    plate(root / "train/tpl_0001.png")
    plate(root / "h1/tpl_0002.png", offset=10)
    rows = [{"template_id": "tpl_0001", "path": "train/tpl_0001.png"},
            {"template_id": "tpl_0002", "path": "h1/tpl_0002.png"}]
    write_csv(root / "templates.csv", rows, ["template_id", "path"])
    return root / "templates.csv"


def test_template_pools_and_order_independent_seeds(tmp_path):
    manifest = templates_fixture(tmp_path)
    rows = load_templates(manifest)
    assert {row["pool"] for row in rows} == {"train", "h1"}
    expected = {r["template_id"]: pair_seed(42, r["pool"], r["template_id"]) for r in rows}
    assert {r["template_id"]: pair_seed(42, r["pool"], r["template_id"]) for r in reversed(rows)} == expected
    (tmp_path / "h1/tpl_0002.png").write_bytes((tmp_path / "train/tpl_0001.png").read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        load_templates(manifest)


def test_role1_text_columns_are_preserved(tmp_path):
    manifest = templates_fixture(tmp_path)
    rows = read_csv(manifest)
    for row in rows:
        row.update(text_latin="A123BC", text_cyrillic="А123ВС", region="77")
    write_csv(manifest, rows, list(rows[0]))
    loaded = load_templates(manifest)
    assert all(row["text"] == "А123ВС" and row["text_cyrillic"] == "А123ВС"
               and row["text_latin"] == "A123BC" and row["region"] == "77" for row in loaded)


def generation_fixture(root):
    templates = [{"template_id": f"tpl_{i}", "pool": "h1", "sha256": f"input{i}"} for i in (1, 2)]
    for mode in ("C", "D"):
        directory = root / "h1" / mode
        protocol = {"mode": mode, "templates": templates, "generation": {"seed": 42},
                    "parent_sha256": "same-common-protocol"}
        write_json(directory / "protocol.json", protocol)
        for i, template in enumerate(templates):
            path = directory / f"{template['template_id']}.png"
            plate(path, offset=i * 10 + (1 if mode == "D" else 0))
            row = {"template_id": template["template_id"], "pool": "h1", "mode": mode,
                   "template_sha256": template["sha256"], "protocol_sha256": fingerprint(protocol),
                   "seed": pair_seed(42, "h1", template["template_id"]), "status": "complete",
                   "output_sha256": sha256(path), "safety_flagged": False, "seconds": 0.1}
            row["record_sha256"] = fingerprint(row)
            write_json(directory / "records" / f"{template['template_id']}.json", row)
    return root


def test_blind_pack_and_paired_h1_disagreements(tmp_path):
    gen = generation_fixture(tmp_path / "generation")
    pack = tmp_path / "pack"
    with pytest.raises(ValueError, match="all 100"):
        make_pack(gen, pack)
    make_pack(gen, pack, expected_pairs=2)
    assert "tpl_" not in (pack / "blind/index.html").read_text()
    assert len(list((pack / "blind/images").glob("*.png"))) == 4
    mapping = read_csv(pack / "private/key.csv")
    ratings = [{"sample_id": row["sample_id"], **{field: 1 for field in CRITERIA}, "notes": ""}
               for row in mapping]
    # C fails for one pair; D passes both. Expected paired delta: +50 pp.
    failed = next(row["sample_id"] for row in mapping if row["mode"] == "C")
    for row in ratings:
        if row["sample_id"] == failed:
            row["no_artifacts"] = 0
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    write_csv(first, ratings, RATING_FIELDS)
    write_csv(second, ratings, RATING_FIELDS)
    result = report(pack, first, second, tmp_path / "report")
    assert result["usable_delta_pp"] == 50
    assert result["improved_pairs"] == 1
    assert result["metrics"][0]["usable"] == 1
    other = copy.deepcopy(ratings)
    other[0]["realistic"] = 0
    write_csv(second, other, RATING_FIELDS)
    with pytest.raises(ValueError, match="inputs changed"):
        report(pack, first, second, tmp_path / "report")
    result = report(pack, first, second, tmp_path / "disputed")
    assert result["status"] == "needs_consensus"
    assert not (tmp_path / "disputed/summary.json").exists()
    consensus = tmp_path / "consensus.csv"
    write_csv(consensus, [ratings[0]], RATING_FIELDS)
    result = report(pack, first, second, tmp_path / "disputed", consensus)
    assert result["status"] == "complete"
    assert result["disagreements"] == 1


def test_h1_refuses_missing_or_tampered_images(tmp_path):
    gen = generation_fixture(tmp_path / "generation")
    (gen / "h1/D/records/tpl_1.json").unlink()
    with pytest.raises(ValueError, match="all 2"):
        make_pack(gen, tmp_path / "pack", 2)
    gen = generation_fixture(tmp_path / "another")
    plate(gen / "h1/C/tpl_1.png", offset=100)
    with pytest.raises(ValueError, match="changed"):
        make_pack(gen, tmp_path / "pack", 2)


def test_configuration_pilot_and_bad_strength(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / "pilot.yaml")
    assert config["train"]["max_steps"] == 50
    assert config["train"]["rank"] == 8
    config["generation"]["strength"] = 0.001
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="denoising step"):
        load_config(path)


def test_unfinished_ratings_cannot_produce_a_result(tmp_path):
    gen = generation_fixture(tmp_path / "generation")
    pack = tmp_path / "pack"
    make_pack(gen, pack, expected_pairs=2)
    with pytest.raises(ValueError, match="Unfinished"):
        report(pack, pack / "blind/ratings_1.csv", pack / "blind/ratings_2.csv", tmp_path / "report")
    assert not (tmp_path / "report/summary.json").exists()
