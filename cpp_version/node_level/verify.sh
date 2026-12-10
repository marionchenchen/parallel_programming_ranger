#!/usr/bin/env bash
# Cross-check the saved forest, OOB confusion matrix and held-out predictions.
set -euo pipefail
if (( $# != 5 )); then
  echo "Usage: $0 RANGER TRAIN_CSV TEST_CSV OUTPUT_DIR cpu|gpu" >&2
  exit 2
fi
ranger=$1
train=$2
test=$3
out=$4
modes=(native batch-cpu)
case $5 in
  cpu) ;;
  gpu) modes+=(verify node-v2) ;;
  *) echo "Expected cpu or gpu" >&2; exit 2 ;;
esac
script_dir=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
for mode in "${modes[@]}"; do
  prefix="$out/$mode"
  command=("$ranger" --file "$train" --depvarname label --mtry 8 --minbucket 1 --ntree 5 --seed 42
    --nthreads 1 --split-backend "$mode" --split-profile "$prefix" --write --outprefix "$prefix")
  if [[ $mode == verify || $mode == node-v2 ]]; then
    "$script_dir/gpu.sh" "${command[@]}" 2>"$prefix.gpu.txt"
  else
    CUDA_VISIBLE_DEVICES= "${command[@]}"
  fi
  "$ranger" --predict "$prefix.forest" --file "$test" --seed 42 --nthreads 1 --outprefix "$prefix-test"
  if [[ $mode != native ]]; then
    cmp "$out/native.forest" "$prefix.forest"
    cmp "$out/native.confusion" "$prefix.confusion"
    cmp "$out/native-test.prediction" "$prefix-test.prediction"
  fi
done
echo "PASS forest bytes, OOB confusion matrix and held-out predictions"
