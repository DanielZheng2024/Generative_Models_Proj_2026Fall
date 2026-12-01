#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
project="$(cd "$here/../../.." && pwd)"
out="$1"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9 || exit 68
echo "$$" > "$out/pid"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit-status"' EXIT
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="$project/.venv/bin:$PATH"
echo "Starting full paired generation on $(hostname)"
"$project/.venv/bin/python" -u "$here/run_full.py" --output "$out"
assets="$project/geneval-assets"
for job in setup-evaluator detector-weight clip-weight; do
    while [[ ! -f "$assets/$job.status" ]]; do sleep 10; done
    if [[ "$(cat "$assets/$job.status")" != 0 ]]; then
        echo "Evaluator preparation failed: $assets/$job.log" >&2
        exit 1
    fi
done
echo "Starting official GenEval scoring"
/usr/local/miniconda3/envs/lazyvar-geneval/bin/python -u "$here/score_full.py" "$out"
echo "Full generation, latency ablations and scoring completed"
