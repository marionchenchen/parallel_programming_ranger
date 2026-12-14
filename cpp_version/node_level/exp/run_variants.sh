#!/usr/bin/env bash
# Sequential Ranger runs: 100 trees, mtry=8, seed=42, one host thread. Every forest and OOB confusion matrix is
# compared with the same size's native run; any difference stops the script.
# usage: run_variants.sh RANGER_BINARY EXPERIMENTS_DIR SIZE...
set -euo pipefail
ranger=$1
out=$2
shift 2
root=$(cd "$(dirname "$0")/../../.." && pwd)
gpu=$root/cpp_version/node_level/gpu.sh
raw=$out/raw
check=$out/exp0_total_time/forest_check.txt
mkdir -p "$raw" "$(dirname "$check")"
for rows in "$@"; do
  # label|backend|prepare|partition
  variants=("native|native|sort|host" "gpusort-device|node-v2|gpusort|device")
  if ((rows >= 50000)) || [[ ${DETAIL_ALL:-0} == 1 ]]; then
    # CPU reference for the speedup analyses, and the intermediate optimisation steps for stage profiling
    variants+=("batch-cpu-fused|batch-cpu|fused|host" "node-v2-resident|node-v2|resident|host" "gpusort-host|node-v2|gpusort|host")
  fi
  for v in "${variants[@]}"; do
    IFS='|' read -r label backend prep part <<<"$v"
    p="$raw/$rows-100-$label"
    echo "$(date +%T)  $rows  $label"
    cmd=("$ranger" --file "$root/data_prepare/data/prepared/train_$rows.csv" --depvarname label --ntree 100 --mtry 8
         --minbucket 1 --nthreads 1 --seed 42 --write --split-backend "$backend" --split-prepare "$prep"
         --split-partition "$part" --split-profile "$p" --outprefix "$p")
    if [[ $backend == node-v2 ]]; then
      "$gpu" "${cmd[@]}" >"$p.log" 2>"$p.gpu.txt" || { cat "$p.log" "$p.gpu.txt" | tail -20; exit 1; }
    else
      CUDA_VISIBLE_DEVICES= "${cmd[@]}" >"$p.log" 2>&1 || { tail -20 "$p.log"; exit 1; }
    fi
    for kind in forest confusion; do
      cmp "$raw/$rows-100-native.$kind" "$p.$kind" || { echo "MISMATCH: $rows $label $kind" | tee -a "$check"; exit 1; }
    done
    echo "$rows $label identical-to-native $(sha256sum "$p.forest" | cut -d' ' -f1)" >>"$check"
  done
done
