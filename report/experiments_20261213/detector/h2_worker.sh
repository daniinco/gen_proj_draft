#!/usr/bin/env bash
set -euo pipefail
cd /home/edu/gen_proj_draft_20261212
.venv/bin/python compositor/insert_plates.py --mode C --generations runs/role2/comparison/studies/locon/final/production/train/C
.venv/bin/python compositor/insert_plates.py --mode D --generations runs/role2/comparison/studies/locon/final/production/train/D
.venv/bin/python detector/run.py prepare --data data/detector --out runs/detector --modes A B C D
.venv/bin/python detector/run.py train --data data/detector --out runs/detector_pilot_20261213 --config runs/role2/ops/h2_pilot.yaml --modes A --seeds 42 --device 0
.venv/bin/python - <<'PY'
import json,math
from datetime import datetime,timezone
import yaml
from pathlib import Path
v=json.loads(Path('runs/detector_pilot_20261213/train/A/42/trained.json').read_text())
print('H2 pilot:',v,flush=True)
remaining=(datetime.fromisoformat('2026-12-13T13:58:00+03:00')-datetime.now(timezone.utc)).total_seconds()-900
config=yaml.safe_load(Path('detector/experiment.yaml').read_text())
config['epochs']=min(config['epochs'],math.floor(remaining/(v['training_seconds']*12*1.25)))
if config['epochs']<3:raise SystemExit('Not enough GPU time for 3 seeds x 4 modes')
Path('runs/role2/ops/h2_main.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
Path('runs/role2/ops/h2_budget.json').write_text(json.dumps({'pilot_seconds':v['training_seconds'],'epochs':config['epochs'],'runs':12,'evaluation_reserve_seconds':900,'timing_factor':1.25},indent=2)+'\n')
print('Frozen H2 epochs:',config['epochs'],flush=True)
PY
for seed in 42 137 2026; do
  .venv/bin/python detector/run.py train --data data/detector --out runs/detector --config runs/role2/ops/h2_main.yaml --modes A B C D --seeds "$seed" --device 0
done
.venv/bin/python detector/run.py evaluate --out runs/detector --config runs/role2/ops/h2_main.yaml --modes A B C D --device 0
