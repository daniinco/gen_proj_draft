#!/usr/bin/env python3
"""Recompute report numbers and check split membership without training or changing results."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def audit(root=ROOT):
    evidence = root / 'report/final_v2_20261213/evidence'
    checked = 0
    for prefix, key in [('initial', 'mode'), ('revision', 'arm')]:
        per = rows(evidence / f'{prefix}_h2_per_seed.csv')
        summary = rows(evidence / f'{prefix}_h2_summary.csv')
        for record in summary:
            vals = [float(r['ap50_95']) for r in per if r[key] == record[key]]
            assert len(vals) == 3, (prefix, record[key])
            assert abs(statistics.mean(vals)-float(record['ap50_95_mean'])) < 1e-10
            assert abs(statistics.stdev(vals)-float(record['ap50_95_sd'])) < 1e-10
            checked += 1
    review = root / 'report/revision_20261213/evidence/h1_review'
    ratings = {r['sample_id']: r for r in rows(review / 'ratings.csv')}
    mapping = json.loads((review / 'private_key.json').read_text())
    assert len(mapping) == len(ratings) == 500
    totals = {}
    for row in mapping:
        rating = ratings[row['sample_id']]
        group = totals.setdefault(row['group'], {'n':0, 'usable':0, 'realistic':0, 'joint':0})
        usable = all(int(rating[k]) for k in ['whole_plate','layout','no_artifacts'])
        real = bool(int(rating['realistic']))
        group['n'] += 1; group['usable'] += usable; group['realistic'] += real; group['joint'] += usable and real
    saved = json.loads((review / 'summary.json').read_text())['groups']
    for name,g in totals.items():
        assert g['n'] == 100
        for key,source in [('usable','usable'),('realistic','realistic'),('joint','usable_and_realistic')]:
            assert g[key] == saved[name][source]['successes']
    splits = rows(root / 'report/split_ids_v2.csv')
    groups = {s:{r['frame_id'] for r in splits if r['split']==s} for s in ['train','val','test']}
    assert [len(groups[s]) for s in ['train','val','test']] == [500,120,250]
    assert sum(map(len,groups.values())) == len(set.union(*groups.values())) == len(splits)
    selected = [r for r in rows(root / 'data/crops/crops_manifest.csv') if r['for_lora']=='1']
    assert len(selected)==145 and all(r['frame_id'] in groups['train'] for r in selected)
    slots = rows(root / 'data/insertions/insertion_protocol.csv')
    assert len(slots)==350 and all(r['frame_id'] in groups['train'] for r in slots)
    orig = rows(root / 'data/templates/templates.csv')
    fresh = rows(root / 'artifacts/reproduction_assets/fresh_holdout/templates.csv')
    def texts(rs): return {(r['text_latin'],r['region']) for r in rs}
    assert len(fresh)==100 and not (texts(orig)&texts(fresh))
    # detector.data.balanced uses sorted content digests and Random(42).
    real = groups['train']
    synthetic = {hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'data/detector/synthetic_B/images').glob('*.jpg')}
    assert len(synthetic)==350 and not real&synthetic
    all_b = sorted(real|synthetic)
    chosen = all_b + random.Random(42).sample(all_b,150)
    real_exposures = sum(d in real for d in chosen)
    return {'status':'passed','h2_summary_rows_recomputed':checked,'h1_images_recomputed':500,
            'h1':totals,'split_frame_ids':{s:len(v) for s,v in groups.items()},
            'selected_train_crops':145,'train_insertions':350,'fresh_template_pairs_disjoint':True,
            'per_epoch_exposures':{'A_real':1000,'B_real':real_exposures,'B_synthetic':1000-real_exposures},
            'limitations':['Frame IDs/content disjointness does not rule out different views of the same car.',
                            'Cannot establish chronological independence of every historical decision.',
                            'Repeated test use and non-nested CV remain limitations; no new model training performed.']}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);a=p.parse_args()
    result=audit()
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
