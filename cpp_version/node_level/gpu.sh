#!/usr/bin/env bash
# Run COMMAND with exactly one GPU visible (the node-v2 backend refuses to start otherwise).
# Select the card with RANGER_GPU_INDEX (default 0). Optionally set RANGER_GPU_UUID to the UUID you expect
# the index to resolve to; the script aborts if the card at that index changed (useful on shared machines).
# The GPU state is printed to stderr before launch.
set -euo pipefail
if (( $# == 0 )); then
  echo "Usage: [RANGER_GPU_INDEX=N] $0 COMMAND [ARGS...]" >&2
  exit 2
fi
index=${RANGER_GPU_INDEX:-0}
uuid=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader,nounits)
if [[ ! $uuid =~ ^GPU-([[:xdigit:]]{8}-)([[:xdigit:]]{4}-){3}[[:xdigit:]]{12}$ ]]; then
  echo "Could not resolve a single UUID for physical GPU $index" >&2
  exit 1
fi
expected=${RANGER_GPU_UUID:-${RANGER_GPU3_UUID:-}}
if [[ -n $expected && $uuid != "$expected" ]]; then
  echo "Physical GPU $index UUID changed from $expected to $uuid" >&2
  exit 1
fi
{
  date -Iseconds
  nvidia-smi -i "$uuid" --query-gpu=index,uuid,name,compute_cap,driver_version,utilization.gpu,memory.used,pstate,temperature.gpu --format=csv
  nvidia-smi -i "$uuid"
} >&2
export CUDA_VISIBLE_DEVICES="$uuid"
exec "$@"
