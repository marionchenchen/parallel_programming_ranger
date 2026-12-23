#!/usr/bin/env bash
# Run the team's experiments one after the other, all from this folder, on one GPU.
# Usage: ./run_all_exps.sh [all|node|data|hybrid|scaling|mappings] [smoke]
#   all     hybrid, node-level, scaling, data-level, then mappings (default)
#   hybrid  threshold on Covertype; hybrid vs CudaTree on 4 datasets   -> results/hybrid/
#   node    node-level experiments                                     -> results/node_level/
#   scaling data size, parts of the hybrid, CPU threads, all methods on one file (needs hybrid first)
#                                                                      -> results/hybrid/scaling/
#   data    data-level experiments 1, 2 and 3                          -> results/data_level/
#   mappings  data-level only vs node-level only vs hybrid on 4 datasets (needs hybrid first)
#                                                                      -> results/hybrid/mappings/
#   smoke   quick check with tiny settings; its numbers are not for the report
# Environment: RANGER_GPU_INDEX (default 0), CONDA_ENV (default pp-all, see environment.yml)
set -o pipefail
what=${1:-all}
size=${2:-full}
[[ $what =~ ^(all|node|data|hybrid|scaling|mappings)$ && $size =~ ^(full|smoke)$ ]] || { sed -n '3,13p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
cd "$root" || exit 1
source ./exps_env.sh
export CUDA_VISIBLE_DEVICES=$gpu
export PP_CUDATREE_PYTHON=$CONDA_PREFIX/bin/python

mkdir -p logs
log=$root/logs/exps-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$log") 2>&1
echo "log: $log"
nvidia-smi -i "$gpu" --query-gpu=index,name,utilization.gpu,memory.used --format=csv
uptime

prepare_covertype_samples "$root" || { echo "ERROR: cannot prepare Covertype"; exit 1; }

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
if [[ $what == all || $what == scaling ]]; then
  run scaling ./run_hybrid_scaling.sh "$size"
fi
if [[ $what == all || $what == data ]]; then
  if [[ $size == smoke ]]; then mode=smoke out=team-smoke; else mode=all out=team-covertype; fi
  run data-level bash experiments/data_level/run_team_experiments.sh "$mode" "$arch" "results/data_level/$out"
fi
if [[ $what == all || $what == mappings ]]; then
  run mappings ./run_hybrid_mappings.sh "$size"
fi

echo; echo "===== summary (results are under $root/results)"
status=0
for name in "${names[@]}"; do
  echo "$name: ${result[$name]}"
  [[ ${result[$name]} == OK* ]] || status=1
done
exit $status
