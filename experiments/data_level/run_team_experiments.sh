#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 || ! $1 =~ ^(smoke|threshold|ablation|all)$ || ! $2 =~ ^[0-9]+$ ]]; then
  echo "Usage: bash $0 {smoke|threshold|ablation|all} CUDA_ARCH OUTPUT_DIR" >&2
  exit 2
fi
mode=$1
arch=$2
output=$(realpath -m "$3")
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$root"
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
  (cd cpp_version/data_level && cmake --preset pp -B "$build/$directory" "-DCMAKE_CUDA_ARCHITECTURES=$arch" "-DRANGER_ROOT=$root/third_party/ranger" "$@")
  cmake --build "$build/$directory" --parallel "${PP_BUILD_JOBS:-4}" --target "${options[@]}"
}

completed() {
  local manifest="$1/manifest.json"
  [[ -f "$manifest" ]] && "$python_bin" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "passed")' "$manifest"
}

csv="$root/data/table1/covertype/rows_581012.csv"
if [[ ! -f "$csv" || ! -f "${csv%.csv}.json" ]]; then
  "$python_bin" data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
fi

if [[ "$mode" != ablation ]]; then
  build_target ranger-original pp_ranger_cli -DPP_CUDA_SERIAL_NO_OPT=ON
  build_target ranger-optimized pp_ranger_cli -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_CUDA_SERIAL_GPU_RANKS=ON
  build_target cudatree-original cudatree_data_level -DPP_CUDA_SERIAL_NO_OPT=ON -DPP_BUILD_CUDATREE_BRIDGE=ON
  build_target cudatree-optimized cudatree_data_level -DPP_CUDA_SERIAL_FOUR_OPT=ON \
    -DPP_CUDA_SERIAL_GPU_RANKS=ON -DPP_BUILD_CUDATREE_BRIDGE=ON
  arguments=()
  if [[ "$mode" == smoke ]]; then
    arguments=(--trees 1 --thresholds 300000 500000)
  fi
  "$python_bin" experiments/data_level/threshold/run_covertype_data_level.py --build "$build" \
    --cudatree-python "$cudatree_python" --output "$output/threshold" "${arguments[@]}"
fi

if [[ "$mode" != threshold ]]; then
  targets=export_node_selection
  for variant in original workspace blockscan rank histogram all; do
    targets+=" split_tests_ablation_$variant split_benchmark_ablation_$variant"
  done
  build_target ablation "$targets" -DPP_BUILD_ABLATION=ON
  arguments=()
  if [[ "$mode" == smoke ]]; then
    arguments=(--sizes 5000 10000)
  fi
  if ! completed "$output/ablation-data-level"; then
    "$python_bin" experiments/data_level/ablation/benchmark_node_ablation.py --build "$build/ablation" \
      --data "$csv" --rounds 3 --output "$output/ablation-data-level" "${arguments[@]}"
  fi
  if ! completed "$output/ablation-cudatree"; then
    "$cudatree_python" experiments/data_level/cudatree/benchmark_cudatree_node.py \
      --reference "$output/ablation-data-level" --selection-exporter "$build/ablation/export_node_selection" \
      --output "$output/ablation-cudatree"
  fi
  if ! completed "$output/ablation"; then
    "$python_bin" experiments/data_level/cudatree/merge_cudatree_node.py --base "$output/ablation-data-level" \
      --cudatree "$output/ablation-cudatree" --output "$output/ablation"
  fi
fi
