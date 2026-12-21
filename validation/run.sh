#!/usr/bin/env bash
# Test installed wheels from outside the checkout and collect machine-readable logs.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
out="${EMEPY_RESULTS:-$PWD/.results}"
mkdir -p "$out"
export WHEEL_OUT="$out/dist"
git rev-parse HEAD | tee "$out/revision.txt"
git status --porcelain | tee "$out/working-tree.txt"
for version in 3.11 3.12; do
    bash validation/wheel.sh "$version" 2>&1 | tee "$out/wheel-$version.log"
done
if [[ ${1:-} == --numerical ]]; then
    export PYTHONPATH="$PWD"
    uv=${UV:-uv}
    "$uv" venv --python 3.11 "$out/analysis"
    py="$out/analysis/bin/python"
    "$uv" pip install --python "$py" -r requirements-cpu-3.11.txt
    "$py" validation/benchmark.py | tee "$out/timings.jsonl"
    "$py" validation/grating.py > "$out/grating.csv"
    "$py" validation/reports.py 33,200,10 33,201,10 35,200,10 > "$out/ports.jsonl"
fi
