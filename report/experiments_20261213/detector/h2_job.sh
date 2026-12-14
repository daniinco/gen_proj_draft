#!/usr/bin/env bash
set -u
cd /home/edu/gen_proj_draft_20261212 || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-6e3b3eb5-f64f-b3f0-e651-6bc2f1f6c6c3
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
exec >logs/h2.log 2>&1
.venv/bin/python - <<'PY'
import subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path('generator').resolve()))
from budget import supervise
uuid='GPU-6e3b3eb5-f64f-b3f0-e651-6bc2f1f6c6c3'
active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
if uuid in active:raise SystemExit('GPU 0 is occupied; H2 not started')
raise SystemExit(supervise(['bash','runs/role2/ops/h2_worker.sh'],'2026-12-13T13:58:00+03:00'))
PY
result=$?
echo "$result" >logs/h2.exit
exit "$result"
