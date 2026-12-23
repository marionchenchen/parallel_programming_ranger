#!/usr/bin/env bash
# Data-level only, node-level only and the hybrid on four datasets.
# Run after ./run_all_exps.sh hybrid, which builds ranger, prepares the data and finds the hybrid's threshold.
# Usage: ./run_hybrid_mappings.sh [full|smoke]     -> results/hybrid/mappings[-smoke]/
# Environment: RANGER_GPU_INDEX (0), CONDA_ENV (pp-all), REPS (1)
set -eo pipefail
mode=${1:-full}
[[ $mode == full || $mode == smoke ]] || { sed -n '2,5p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
source "$root/exps_env.sh"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1

table=$root/results/hybrid/$mode/1_threshold_covertype.csv
[[ -f $table ]] || { echo "ERROR: run ./run_all_exps.sh hybrid${mode/full/} first (missing $table)"; exit 1; }
threshold=$(awk -F, '$1 == "hybrid-api" && $8 ~ /best/ {print $2}' "$table")
out=$root/results/hybrid/mappings
args=(--reps "${REPS:-1}")
if [[ $mode == smoke ]]; then
  out+=-smoke
  rm -rf "$out"
  args=(--rows 10000 --trees 5 --reps 1)
fi
mkdir -p "$out"
{ date -Iseconds; git -C "$root" log -1 --format='commit %H'; lscpu | grep 'Model name'
  nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version --format=csv,noheader; } | tee -a "$out/env.txt"
python "$root/experiments/hybrid/mappings.py" --ranger "$root/build-hybrid/ranger" --covertype "$root/data_prepare/data/prepared" \
  --table1 "$root/data/table1" --out "$out" --hybrid-threshold "$threshold" "${args[@]}" 2>&1 | tee -a "$out/run.log"
echo "done: $out"
