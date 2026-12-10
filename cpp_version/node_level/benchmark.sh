#!/usr/bin/env bash
# Sequential 100-tree runs with paired seeds, one profile prefix per run.
set -euo pipefail
if (( $# != 5 )); then
  echo "Usage: $0 RANGER TRAIN_1K TRAIN_10K OUTPUT_DIR cpu|gpu" >&2
  exit 2
fi

ranger=$1
train1k=$2
train10k=$3
out=$4
case $5 in
  cpu) modes=(native batch-cpu) ;;
  gpu) modes=(native batch-cpu node-v2) ;;
  *) echo "Expected cpu or gpu" >&2; exit 2 ;;
esac
script_dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
if [[ -e $out/environment.txt ]]; then
  echo "Choose a fresh benchmark output directory" >&2
  exit 2
fi
{
  date -Iseconds
  hostname
  lscpu
  git -C "$script_dir" rev-parse HEAD
  git -C "$script_dir" status --short
  sha256sum "$ranger" "$train1k" "$train10k"
  if [[ $5 == gpu ]]; then
    nvidia-smi -L
    nvcc --version
    nvcc --list-gpu-code
  fi
} >"$out/environment.txt"
if [[ $5 == gpu ]]; then
  export RANGER_GPU_UUID
  RANGER_GPU_UUID=$(nvidia-smi -i "${RANGER_GPU_INDEX:-0}" --query-gpu=uuid --format=csv,noheader,nounits)
fi

for size in 1000 10000; do
  train=$train1k
  if [[ $size == 10000 ]]; then
    train=$train10k
  fi
  for seed in 42 43 44 45 46; do
    for mode in "${modes[@]}"; do
      prefix="$out/${size}-${seed}-${mode}"
      command=("$ranger" --file "$train" --depvarname label --ntree 100 --mtry 8 --minbucket 1
        --seed "$seed" --nthreads 1 --outprefix "$prefix" --split-backend "$mode" --split-profile "$prefix")
      if [[ $mode == node-v2 ]]; then
        "$script_dir/gpu.sh" "${command[@]}" 2>"$prefix.gpu.txt"
      else
        CUDA_VISIBLE_DEVICES= "${command[@]}"
      fi
    done
  done
done
