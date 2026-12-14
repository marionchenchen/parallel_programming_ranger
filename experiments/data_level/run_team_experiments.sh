#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || ! $1 =~ ^(smoke|threshold|ablation|ablation-fixed|ablation-mixed|all)$ || ! $2 =~ ^[0-9]+$ ||
      ( $# -gt 3 && $1 != ablation-fixed ) ]]; then
  echo "Usage: bash $0 {smoke|threshold|ablation|ablation-fixed|ablation-mixed|all} CUDA_ARCH OUTPUT_DIR [NODE_SIZE ...]" >&2
  exit 2
fi
mode=$1
arch=$2
output=$(realpath -m "$3")
shift 3
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
if [[ "$mode" == ablation-mixed ]]; then
  runner="$root/experiments/data_level/run_team_experiments.sh"
  bash "$runner" ablation "$arch" "$output"
  bash "$runner" ablation-fixed "$arch" "$output" 400000 500000
  MPLCONFIGDIR="$output/ablation-mixed/matplotlib-cache" python experiments/data_level/cudatree/paired_dfs.py \
    --combine "$output/ablation-real-nodes" "$output/ablation-fixed-nodes" --output "$output/ablation-mixed"
  exit
fi
build="$root/build/data-level-team/sm$arch"
python_bin=$(command -v python)
cudatree_python=$(realpath -m -s "${PP_CUDATREE_PYTHON:-experiments/data_level/cudatree/env/bin/python}")
: "${CONDA_PREFIX:?Activate the PPfinal Conda environment first}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ ! -x "$cudatree_python" ]]; then
  echo "CudaTree Python not found: $cudatree_python" >&2
  exit 2
fi

build_target() {
  local directory=$1
  shift
  local targets=$1
  shift
  local -a options
  read -ra options <<<"$targets"
  (cd cpp_version/data_level && cmake --preset pp -B "$build/$directory" "-DCMAKE_CUDA_ARCHITECTURES=$arch" "$@")
  cmake --build "$build/$directory" --parallel "${PP_BUILD_JOBS:-4}" --target "${options[@]}"
}

csv="$root/data/table1/covertype/rows_581012.csv"
if [[ ! -f "$csv" || ! -f "${csv%.csv}.json" ]]; then
  "$python_bin" data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
fi

if [[ "$mode" != ablation && "$mode" != ablation-fixed ]]; then
  build_target cudatree-optimized cudatree_data_level -DPP_CUDA_SERIAL_FOUR_OPT=ON \
    -DPP_CUDA_SERIAL_GPU_RANKS=ON -DPP_BUILD_CUDATREE_BRIDGE=ON
  build_target ranger-original pp_ranger_cli -DPP_CUDA_SERIAL_NO_OPT=ON
  build_target ranger-optimized pp_ranger_cli -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_CUDA_SERIAL_GPU_RANKS=ON
  build_target cudatree-original cudatree_data_level -DPP_CUDA_SERIAL_NO_OPT=ON -DPP_BUILD_CUDATREE_BRIDGE=ON
  arguments=()
  if [[ "$mode" == smoke ]]; then
    arguments=(--trees 1 --thresholds 300000 500000)
  fi
  "$python_bin" experiments/data_level/threshold/run_covertype_data_level.py --build "$build" \
    --cudatree-python "$cudatree_python" --output "$output/threshold" "${arguments[@]}"
fi

if [[ "$mode" != threshold ]]; then
  paired="$output/ablation-real-nodes"
  node_arguments=()
  extra_targets=""
  trees=100
  if [[ "$mode" == smoke ]]; then
    trees=1
  fi
  if [[ "$mode" == ablation-fixed ]]; then
    paired="$output/ablation-fixed-nodes"
    sizes=("$@")
    if [[ ${#sizes[@]} -eq 0 ]]; then
      mapfile -t sizes < <(seq 5000 5000 100000)
      sizes+=(200000 300000 400000 500000)
    fi
    for size in "${sizes[@]}"; do
      if [[ ! "$size" =~ ^[1-9][0-9]{0,5}$ ]] || (( size < 2 || size > 581012 )); then
        echo "Node sizes must be integers between 2 and 581012" >&2
        exit 2
      fi
    done
    node_arguments=(--node-selection-exporter "$build/paired-ablation/export_node_selection"
                    --fixed-node-sizes "${sizes[@]}")
    extra_targets=" export_node_selection"
  fi
  if [[ -f "$paired/record.json" ]]; then
    "$python_bin" -c 'import json, sys
with open(sys.argv[1]) as handle:
    record = json.load(handle)
if sys.argv[3] == "ablation-fixed":
    matches = (record["details"]["fixed_sizes"] == sorted(set(map(int, sys.argv[4:]))) and
               record["details"].get("feature_selection") == "redrawn per round, shared across sizes")
else:
    matches = record["trees"] == int(sys.argv[2])
if not matches:
    sys.exit("Existing ablation has different settings. Choose a different output directory.")
' "$paired/record.json" "$trees" "$mode" "${sizes[@]:-}"
  fi
  if [[ ! -f "$paired/manifest.json" ]]; then
    if [[ ! -f "$paired/record.json" ]]; then
      targets=""
      for variant in ranger original workspace blockscan rank histogram all; do
        targets+=" paired_dfs_$variant"
      done
      build_target paired-ablation "$targets$extra_targets" -DPP_BUILD_ABLATION=ON -DPP_BUILD_PAIRED_DFS=ON
      "$python_bin" experiments/data_level/cudatree/paired_dfs.py --prepare-csv "$csv" --output "$paired/numpy"
      PYCUDA_CACHE_DIR="$paired/pycuda-cache" "$cudatree_python" -u \
        experiments/data_level/cudatree/benchmark_worker.py --method gpu --trees "$trees" --mtry 7 --seed 42 \
        --bfs-threshold 5000 --data-dir "$paired/numpy" --output "$paired/record.json" \
        --paired-dfs-build "$build/paired-ablation" "${node_arguments[@]}" >"$paired/cudatree.log" 2>&1 || {
        tail -30 "$paired/cudatree.log" >&2
        exit 1
      }
    fi
    MPLCONFIGDIR="$paired/matplotlib-cache" "$python_bin" experiments/data_level/cudatree/paired_dfs.py --output "$paired"
  fi
fi
