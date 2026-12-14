#!/usr/bin/env bash
# Run the team's experiments one after the other, all from this folder, on one GPU.
# Usage: ./run_all_exps.sh [all|node|data|hybrid] [smoke]
#   all     hybrid, then node-level, then data-level (default)
#   hybrid  threshold on Covertype; hybrid vs CudaTree on 4 datasets   -> results/hybrid/
#   node    node-level experiments                                     -> results/node_level/
#   data    data-level experiments 1, 2 and 3                          -> results/data_level/
#   smoke   quick check with tiny settings; its numbers are not for the report
# GPU: index 1 (RTX 5070 Ti) unless RANGER_GPU_INDEX=N is set.
set -o pipefail
what=${1:-all}
size=${2:-full}
[[ $what =~ ^(all|node|data|hybrid)$ && $size =~ ^(full|smoke)$ ]] || { sed -n '3,9p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
cd "$root" || exit 1
gpu=${RANGER_GPU_INDEX:-1}

source /opt/conda/etc/profile.d/conda.sh
conda activate "${CONDA_ENV:-$HOME/.conda/envs/pp-all}" || { echo "ERROR: cannot activate pp-all"; exit 1; }
export RANGER_GPU_INDEX=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
export PP_CUDATREE_PYTHON=$CONDA_PREFIX/bin/python
arch=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader) || { echo "ERROR: no GPU $gpu"; exit 1; }
arch=${arch//./}

mkdir -p logs
log=$root/logs/exps-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$log") 2>&1
echo "log: $log"
nvidia-smi -i "$gpu" --query-gpu=index,name,utilization.gpu,memory.used --format=csv
uptime

names=()
declare -A result
run() { # name command...
  local name=$1 started=$SECONDS
  shift
  names+=("$name")
  echo; echo "===== $(date +%T) start: $name"
  if "$@"; then result[$name]=OK; else result[$name]=FAILED; fi
  result[$name]+=" ($(( (SECONDS - started) / 60 )) min)"
  echo "===== $(date +%T) $name: ${result[$name]}"
}

if [[ $what == all || $what == hybrid ]]; then
  run hybrid ./run_hybrid_exps.sh "$size"
fi
if [[ $what == all || $what == node ]]; then
  if [[ $size == smoke ]]; then export EXP_SIZES="1000 5000"; else unset EXP_SIZES; fi
  run node-level ./run_node_level_exps.sh
fi
if [[ $what == all || $what == data ]]; then
  if [[ $size == smoke ]]; then mode=smoke out=team-smoke; else mode=all out=team-covertype; fi
  run data-level bash experiments/data_level/run_team_experiments.sh "$mode" "$arch" "results/data_level/$out"
fi

echo; echo "===== summary (results are under $root/results)"
status=0
for name in "${names[@]}"; do
  echo "$name: ${result[$name]}"
  [[ ${result[$name]} == OK* ]] || status=1
done
exit $status
