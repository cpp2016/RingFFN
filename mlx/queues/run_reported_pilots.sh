#!/bin/bash
# Re-run the five arms reported in the technical report, sequentially.
#
#   ./mlx/queues/run_reported_pilots.sh
#
# Each arm is 954 steps x 524,288 tokens = 0.5B tokens.  Runs are skipped when
# runs/<tag>/DONE exists; interrupted runs resume from runs/<tag>/resume.json.
# Expect ~93 GPU-hours in total on a Mac Studio M4 Max (64 GB).

set -u
cd "$(dirname "$0")/../.." || exit 1
ROOT=$(pwd)
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "missing venv: $PY"; exit 1; }

run_one () {
    kind=$1
    tag=$2
    if [ -f "$ROOT/runs/$tag/DONE" ]; then
        echo "[skip] $tag already complete"
        return
    fi
    echo "[run ] $kind $tag  $(date '+%F %T')"
    "$PY" -u "$ROOT/mlx/train.py" --kind "$kind" --seed 0 --steps 954 \
        --tag "$tag" --micro-seqs 32 --save-every 200 --eval-every 50 --log-every 25
    echo "[exit] $? $(date '+%F %T')"
}

run_one A     pilot_A_s1
run_one R4S   pilot_R4S_s0
run_one D0    pilot_D0_s0
run_one S4    pilot_S4_s0
run_one S4H12 pilot_S4H12_s0

echo "[done] $(date '+%F %T')"
