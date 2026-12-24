#!/usr/bin/env bash
# Hybrid experiments: 1. find the best threshold on Covertype; 2. hybrid vs CudaTree on four datasets;
# 3. hybrid vs only data-level and only node-level on the same datasets.
# Usage: ./run_hybrid_exps.sh [full|smoke]      (an interrupted full run continues where it stopped)
# Environment: RANGER_GPU_INDEX (0), DATA (directory with Covertype's train_<rows>.csv),
#              DATALEVEL (checkout with the CudaTree port, default this one), CONDA_ENV (pp-all)
set -eo pipefail
mode=${1:-full}
[[ $mode == full || $mode == smoke ]] || { sed -n '2,6p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
data=${DATA:-$root/data_prepare/data/prepared}
datalevel=${DATALEVEL:-$root}
worker=$datalevel/experiments/data_level/cudatree/benchmark_worker.py
[[ -f $worker ]] || { echo "ERROR: CudaTree worker not found: $worker (set DATALEVEL)"; exit 1; }

source "$root/exps_env.sh"
[[ -n ${DATA:-} ]] || prepare_covertype_samples "$root"
[[ -f $data/train_10000.csv && -f $data/train_500000.csv ]] || { echo "ERROR: no training data in $data (set DATA)"; exit 1; }
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

out=$root/results/hybrid/$mode
# results/hybrid/full holds the team's measurements. Another checkout or machine writes to full-local instead.
if [[ $mode == full && -f $out/config.json ]] && ! grep -qF "\"out\": \"$out\"" "$out/config.json"; then out+=-local; fi
mkdir -p "$out"
[[ $mode == full ]] || rm -rf "${out:?}"/*
exec > >(tee -a "$out/run.log") 2>&1

echo "== building (sm_$arch)"
build=$root/build-hybrid
{
  cmake -S "$root/cpp_version" -B "$build" -DCMAKE_BUILD_TYPE=Release -DRANGER_NODE_LEVEL_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
    -DCMAKE_CUDA_ARCHITECTURES="$arch"
  cmake --build "$build" -j 8 --target ranger-cli
} > "$out/build.log" 2>&1 || { tail -30 "$out/build.log"; echo "ERROR: build failed"; exit 1; }

{
  date -Iseconds
  git -C "$root" log -1 --format='commit %H'
  git -C "$root" status --short --untracked-files=no
  lscpu | grep 'Model name'
  nvidia-smi -i "$gpu" --query-gpu=name,uuid,driver_version,utilization.gpu --format=csv
  uptime
  nvcc --version | tail -1
} | tee -a "$out/env.txt"

args=()
[[ $mode == full ]] || args=(--rows 10000 --thresholds 512 4096 --trees 5 --reps 1)
echo "== data"
sizes=(10000 500000)
for name in poker pamap2 intrusion; do
  [[ -f $root/data/table1/$name/rows_10000.json && -f $root/data/table1/$name/rows_500000.json ]] ||
    python "$root/data_prepare/prepare_benchmark_datasets.py" --datasets "$name" --sizes "${sizes[@]}"
done
echo "== running"
python "$root/experiments/hybrid/run.py" --ranger "$build/ranger" --covertype "$data" --table1 "$root/data/table1" --cudatree-worker "$worker" \
  --out "$out" "${args[@]}"
rm -rf "$out/work"/npy-*
echo "done: $out"
