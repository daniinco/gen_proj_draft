"""Anonymous evaluation packs and explicit, paired human quality measurements."""
from __future__ import annotations

import html
import random
import shutil
from pathlib import Path

from common import (atomic_bytes, fingerprint, lock, read_csv, read_json, sha256,
                    write_csv, write_json)
from generation import verified_records
from research_stats import mean_ci

CRITERIA = ["whole_plate", "layout", "no_artifacts", "realistic"]
RATING_FIELDS = ["sample_id", *CRITERIA, "notes"]
KEY_FIELDS = ["sample_id", "template_id", "mode", "output_sha256"]
LABELS = {"whole_plate": "Табличка целая", "layout": "Компоновка узнаваема",
          "no_artifacts": "Нет крупных артефактов", "realistic": "Правдоподобный внешний вид"}


def gallery(cards, instructions):
    return """<!doctype html><html lang="ru"><meta charset="utf-8">
<title>Оценка изображений номеров</title><style>
body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 20px;background:#f5f5f5}
article{background:white;padding:18px;margin:16px 0;border-radius:10px}img{max-width:100%;height:auto}
label{display:inline-block;margin:8px}select,input{font:inherit}button{padding:10px;font:inherit}
</style><h1>Оценка изображений номеров</h1>""" + instructions + "\n".join(cards) + "</html>"


def make_pack(generation, output, expected_pairs=100, seed=42, pool="h1"):
    generation, output = Path(generation), Path(output)
    if expected_pairs < 1:
        raise ValueError("expected_pairs must be positive")
    if pool not in {"dev", "h1"}:
        raise ValueError("Blind evaluation pool must be dev or h1")
    protocols, records = {}, {}
    for mode in ("C", "D"):
        directory = generation / pool / mode
        protocol = read_json(directory / "protocol.json")
        if protocol["mode"] != mode or any(row["pool"] != pool for row in protocol["templates"]):
            raise ValueError("Evaluation pack contains the wrong pool")
        verified = verified_records(directory, protocol)
        if len(verified) != expected_pairs or len(protocol["templates"]) != expected_pairs:
            raise ValueError(f"H1 needs all {expected_pairs} pairs, including unsuccessful-looking images")
        protocols[mode] = protocol
        records[mode] = {row["template_id"]: row for row in verified}
    if protocols["C"]["parent_sha256"] != protocols["D"]["parent_sha256"] or (
        protocols["C"]["templates"] != protocols["D"]["templates"]):
        raise ValueError("C and D did not use the same generation protocol and templates")
    for key in records["C"]:
        if records["C"][key]["seed"] != records["D"][key]["seed"]:
            raise ValueError("Paired seeds differ")
    ordered = [(mode, key) for mode in ("C", "D") for key in sorted(records[mode])]
    random.Random(seed).shuffle(ordered)
    mapping = [{"sample_id": f"sample_{index:04d}", "template_id": key, "mode": mode,
                "output_sha256": records[mode][key]["output_sha256"]}
               for index, (mode, key) in enumerate(ordered, 1)]
    identity = {"expected_pairs": expected_pairs, "shuffle_seed": seed,
                "source_protocols": {mode: fingerprint(value) for mode, value in protocols.items()},
                "key_sha256": fingerprint(mapping), "pool": pool,
                "design": {"generation": protocols["D"]["generation"],
                           "base_model": protocols["D"].get("base_model"),
                           "adapter": protocols["D"].get("adapter"),
                           "templates_sha256": fingerprint(protocols["D"]["templates"])}}
    with lock(output):
        if (output / "pack.json").exists():
            if read_json(output / "pack.json") != identity:
                raise ValueError("Evaluation pack changed; use a new directory")
            verify_pack(output)
            return identity
        blind = output / "blind"
        images = blind / "images"
        images.mkdir(parents=True, exist_ok=True)
        cards = []
        for row in mapping:
            source = generation / pool / row["mode"] / f"{row['template_id']}.png"
            shutil.copyfile(source, images / f"{row['sample_id']}.png")
            controls = "".join(f'<label>{label} <select data-field="{field}">'
                               '<option value=""></option><option value="1">Да</option>'
                               '<option value="0">Нет</option></select></label>'
                               for field, label in LABELS.items())
            cards.append(f'<article data-id="{row["sample_id"]}"><h2>{row["sample_id"]}</h2>'
                         f'<img src="images/{row["sample_id"]}.png" alt="Номер"><div>{controls}</div>'
                         '<label>Комментарий <input data-field="notes"></label></article>')
        instructions = """<p>Оценивайте независимо. Все поля — 1 (да) или 0 (нет).
Пригодность: целая табличка, узнаваемая компоновка и отсутствие крупных артефактов.
Правдоподобие текстуры и освещения оценивается отдельно. Совпадение символов с исходным
шаблоном не оценивается. Не открывайте ключ соответствия до завершения оценки.</p>
<p>Можно заполнить поля здесь и скачать CSV либо заполнить выданную таблицу.
Страница не сохраняет ответы после закрытия: скачивайте CSV перед выходом.</p>
<button id="download">Скачать оценки CSV</button>
<script>
document.addEventListener('DOMContentLoaded',()=>{
 document.getElementById('download').onclick=()=>{
  const fields=['whole_plate','layout','no_artifacts','realistic','notes'];
  const quote=s=>'"'+String(s).replaceAll('"','""')+'"';
  const rows=[['sample_id',...fields],...Array.from(document.querySelectorAll('article')).map(card=>
   [card.dataset.id,...fields.map(f=>card.querySelector('[data-field="'+f+'"]').value)])];
  const blob=new Blob(['\\uFEFF'+rows.map(row=>row.map(quote).join(',')).join('\\r\\n')],{type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob), a=document.createElement('a');
  a.href=url; a.download='ratings.csv'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
 };
});
</script>"""
        # JS escape sequences in the Python literal above must be actual JS escapes.
        atomic_bytes(blind / "index.html", gallery(cards, instructions).encode())
        blank = [{"sample_id": row["sample_id"], **{field: "" for field in CRITERIA}, "notes": ""}
                 for row in mapping]
        for rater in (1, 2):
            write_csv(blind / f"ratings_{rater}.csv", blank, RATING_FIELDS)
        write_csv(output / "private" / "key.csv", mapping, KEY_FIELDS)
        write_json(output / "pack.json", identity)
    return identity


def verify_pack(output):
    output = Path(output)
    metadata = read_json(output / "pack.json")
    mapping = read_csv(output / "private" / "key.csv")
    if fingerprint(mapping) != metadata["key_sha256"] or len(mapping) != 2 * metadata["expected_pairs"]:
        raise ValueError("Evaluation key was modified")
    for row in mapping:
        image = output / "blind" / "images" / f"{row['sample_id']}.png"
        if sha256(image) != row["output_sha256"]:
            raise ValueError("Anonymous image was modified")
    return mapping, metadata


def read_ratings(path, expected):
    result = {}
    for row in read_csv(path):
        key = row["sample_id"]
        if key in result or key not in expected:
            raise ValueError(f"Unknown or duplicate rating ID: {key}")
        if any(row.get(field) not in {"0", "1"} for field in CRITERIA):
            raise ValueError(f"Unfinished or invalid ratings: {key}")
        result[key] = {field: int(row[field]) for field in CRITERIA}
        result[key]["notes"] = row.get("notes", "")
    if set(result) != set(expected):
        raise ValueError("Ratings must include exactly the required image IDs")
    return result


def report(pack, first, second, output, consensus=None, assessor="human"):
    pack, output = Path(pack).resolve(), Path(output).resolve()
    mapping, metadata = verify_pack(pack)
    ids = {row["sample_id"] for row in mapping}
    single = second is None
    if assessor not in {"human", "assistant"}:
        raise ValueError("Unknown assessor type")
    if assessor == "assistant" and (not single or metadata.get('pool') != 'h1'):
        raise ValueError("Assistant assessment requires one rater and the final H1 pool")
    if single and metadata.get('pool') != 'dev' and assessor != "assistant":
        raise ValueError('Single-observer ratings are supported only for development, not final H1')
    evaluation = 'single_assistant_h1' if assessor == 'assistant' else 'single_human_dev'
    a = read_ratings(first, ids)
    b = read_ratings(second, ids) if not single else None
    disputed = sorted(key for key in ids if b is not None and any(a[key][field] != b[key][field] for field in CRITERIA))
    inputs = {"pack_sha256": fingerprint(metadata), "rater_1_sha256": sha256(first),
              "rater_2_sha256": sha256(second) if second else None, "consensus_sha256": sha256(consensus) if consensus else None}
    if single:
        if consensus is not None:
            raise ValueError('Single-observer assessment has no consensus ratings')
        inputs.update(evaluation=evaluation, rater_count=1)
        if assessor == 'assistant':
            inputs['assessor'] = assessor
    with lock(output):
        if (output / "inputs.json").exists() and read_json(output / "inputs.json") != inputs:
            raise ValueError("Report inputs changed; use a new report output directory")
        disagreements = []
        for key in disputed:
            row = {"sample_id": key}
            for field in CRITERIA:
                row[field + "_rater1"], row[field + "_rater2"] = a[key][field], b[key][field]
            disagreements.append(row)
        write_csv(output / "disagreements.csv", disagreements,
                  ["sample_id", *[f"{field}_rater{rater}" for field in CRITERIA for rater in (1, 2)]])
        if disputed and consensus is None:
            write_csv(output / "consensus_needed.csv", [{"sample_id": key} for key in disputed], RATING_FIELDS)
            return {"status": "needs_consensus", "disagreements": len(disputed),
                    "total_images": len(ids)}
        resolved = read_ratings(consensus, set(disputed)) if consensus else {}
        chosen = {key: resolved.get(key, a[key]) for key in ids}
        # Keep the actual evidence, not only hashes of CSVs on another machine.
        for source, name in ((first, "rater_1.csv"), (second, "rater_2.csv"), (consensus, "consensus.csv")):
            if source is not None:
                atomic_bytes(output / name, Path(source).read_bytes())
        metrics, paired, cards = [], {}, []
        for mode in ("C", "D"):
            rows = [row for row in mapping if row["mode"] == mode]
            ratings = [chosen[row["sample_id"]] for row in rows]
            fit = [all(rating[field] for field in CRITERIA[:3]) for rating in ratings]
            metrics.append({"mode": mode, "total": len(rows), "usable": sum(fit),
                            "usable_rate": sum(fit) / len(rows),
                            "usable_ci95": mean_ci(fit)["ci95"],
                            "realistic_rate": sum(rating["realistic"] for rating in ratings) / len(rows),
                            **{f"{field}_failures": sum(not rating[field] for rating in ratings)
                               for field in CRITERIA}})
            for row, rating, usable in zip(rows, ratings, fit):
                paired.setdefault(row["template_id"], {})[mode] = int(usable)
                source = pack / "blind" / "images" / f"{row['sample_id']}.png"
                destination = output / "examples" / f"{row['sample_id']}.png"
                destination.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, destination)
                cards.append(f'<article><h2>{html.escape(row["template_id"])} / {mode} — '
                             f'{"пригоден" if usable else "непригоден"}</h2>'
                             f'<img src="examples/{row["sample_id"]}.png" alt="Номер">'
                             f'<p>{html.escape(rating["notes"])}</p></article>')
        deltas = [row["D"] - row["C"] for row in paired.values()]
        summary = {"status": "complete", "pairs": len(paired), "metrics": metrics,
                   "pool": metadata.get("pool", "h1"), "design": metadata.get("design", {}),
                   "usable_delta_pp": 100 * sum(deltas) / len(deltas),
                   "usable_delta_ci95_pp": mean_ci(deltas, scale=100)["ci95"],
                   "uncertainty": "paired percentile bootstrap; 10000 resamples of templates; seed 42",
                   "improved_pairs": deltas.count(1), "worsened_pairs": deltas.count(-1),
                   "unchanged_pairs": deltas.count(0), "disagreements": len(disputed),
                   "agreement": None if single else {field: sum(a[key][field] == b[key][field] for key in ids) / len(ids)
                                 for field in CRITERIA}}
        if single:
            summary.update(evaluation=evaluation, rater_count=1)
            if assessor == 'assistant':
                summary['assessor'] = assessor
        write_csv(output / "metrics.csv", metrics, list(metrics[0]))
        write_csv(output / "paired.csv", [{"template_id": key, **value} for key, value in sorted(paired.items())],
                  ["template_id", "C", "D"])
        write_json(output / "summary.json", summary)
        write_json(output / "inputs.json", inputs)
        atomic_bytes(output / "gallery.html", gallery(cards, "<p>Результаты после завершения слепой оценки.</p>").encode())
        text = (f"# Слепая оценка {summary['pool']}\n\nОценены {len(paired)} пар до фильтрации.\n\n"
                f"Пригодность C: {metrics[0]['usable']}/{metrics[0]['total']}; "
                f"D: {metrics[1]['usable']}/{metrics[1]['total']}.\n\n"
                f"Разница D−C: {summary['usable_delta_pp']:.2f} п.п.\n\n"
                f"95% парный bootstrap-интервал: {summary['usable_delta_ci95_pp']}.\n\n" +
                ("H1 оценил один AI-ассистент, участвовавший в разработке проекта. Это не независимая человеческая оценка; межэкспертное согласие не измерялось.\n\n" if assessor == 'assistant' else
                 "Один человек оценил dev; межэкспертное согласие не измерялось.\n\n" if single else
                 f"Расхождения по изображениям: {len(disputed)} из {len(ids)}; итог учитывает согласованные оценки.\n\n") +
                "Правдоподобие оценивается отдельно.\n\n"
                "Эти результаты описывают качество генератора. Пользу для детектора проверяет H2.\n")
        atomic_bytes(output / "report.md", text.encode())
        return summary
