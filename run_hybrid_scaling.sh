#!/usr/bin/env bash
# Supplementary hybrid experiments: data size, contribution of each data-level part, CPU threads, and every
# method of the project on the same file (complete Covertype, original row order).
# Run after ./run_all_exps.sh hybrid: the best thresholds are read from its table.
# Usage: ./run_hybrid_scaling.sh [full|smoke]     -> results/hybrid/scaling[-smoke]/
# Environment: RANGER_GPU_INDEX (0), CONDA_ENV (pp-all)
set -eo pipefail
mode=${1:-full}
[[ $mode == full || $mode == smoke ]] || { sed -n '2,5p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
source "$root/exps_env.sh"
prepare_covertype_samples "$root"
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

table=$root/results/hybrid/$mode/1_threshold_covertype.csv
[[ ! -f $root/results/hybrid/$mode-local/1_threshold_covertype.csv ]] || table=$root/results/hybrid/$mode-local/1_threshold_covertype.csv
[[ -f $table ]] || { echo "ERROR: run ./run_all_exps.sh hybrid${mode/full/} first (missing $table)"; exit 1; }
best() { awk -F, -v m="$1" '$1 == m && $8 ~ /best/ {print $2}' "$table"; }
out=$root/results/hybrid/scaling
args=()
if [[ $mode == smoke ]]; then
  out+=-smoke
  rm -rf "$out"
  args=(--sizes 1000 5000 --threads 2 --trees 5 --reps 1)
fi
mkdir -p "$out"
full_csv=$root/data/table1/covertype/rows_581012.csv
[[ -f $full_csv ]] || python "$root/data_prepare/prepare_benchmark_datasets.py" --datasets covertype --sizes 0
data_build=$root/build/data-level-team/sm$arch/ranger-optimized  # same directory and options as run_team_experiments.sh
{ (cd "$root/cpp_version/data_level" && cmake --preset pp -B "$data_build" "-DCMAKE_CUDA_ARCHITECTURES=$arch" \
     -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_CUDA_SERIAL_GPU_RANKS=ON)
  cmake --build "$data_build" --parallel "${PP_BUILD_JOBS:-4}" --target pp_ranger_cli
  cmake --build "$root/build-hybrid" --parallel "${PP_BUILD_JOBS:-4}" --target ranger-cli
} > "$out/build.log" 2>&1 || { tail -30 "$out/build.log"; echo "ERROR: build failed"; exit 1; }
{ date -Iseconds; git -C "$root" log -1 --format='commit %H'; lscpu | grep 'Model name'
  nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version --format=csv,noheader; } | tee -a "$out/env.txt"
python "$root/experiments/hybrid/scaling.py" --ranger "$root/build-hybrid/ranger" --data "$root/data_prepare/data/prepared" \
  --cudatree-worker "$root/experiments/data_level/cudatree/benchmark_worker.py" --out "$out" \
  --full-csv "$full_csv" --data-level "$data_build/pp_ranger_cli" \
  --hybrid-threshold "$(best hybrid-api)" --cudatree-threshold "$(best cudatree)" "${args[@]}" 2>&1 | tee -a "$out/run.log"
rm -rf "$out/work"/npy-*
echo "done: $out"
