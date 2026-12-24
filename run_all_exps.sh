#!/usr/bin/env bash
# Run every experiment of the report from start to finish on one GPU:
#   conda env create -f environment.yml      (once)
#   ./run_all_exps.sh all smoke              (quick check of the whole chain)
#   ./run_all_exps.sh                        (the real runs, several hours)
# Usage: ./run_all_exps.sh [all|hybrid|node|data|scaling|collect] [smoke]
#   all      hybrid, node, then data (default)
#   hybrid   threshold on Covertype; ranger, CudaTree, hybrid and each single mapping on 4 data sets
#   node     node-level experiments
#   data     data-level experiments 1, 2 and 3
#   scaling  extra, not in the report: data size, parts of the hybrid, CPU threads (run hybrid first)
#   collect  only pack the existing results again
#   smoke    tiny settings in separate folders; the numbers are not for the report
# Results: results/{hybrid/full,node_level,data_level/team-covertype}-local/. The same folders without -local hold
# the team's measurements and are never changed.
# It activates the environment, downloads the data, builds, runs, and packs tables and figures into one archive.
# A failed group does not stop the others. After an interruption, run the same command again: hybrid and data
# continue where they stopped, node starts over (its former results are renamed, not deleted).
# Environment: RANGER_GPU_INDEX (default 0), CONDA_ENV (default pp-all, see environment.yml)
set -o pipefail
what=${1:-all}
size=${2:-full}
[[ $# -le 2 && $what =~ ^(all|hybrid|node|data|scaling|collect)$ && $size =~ ^(full|smoke)$ ]] || { sed -n '6,19p' "$0"; exit 2; }
root=$(cd "$(dirname "$0")" && pwd)
cd "$root" || exit 1

collect() { # pack tables, figures and settings, but no forests, data or caches
  local archive=results/exps-$size-$(date +%Y%m%d-%H%M%S).tar.gz
  local -a skip=(-path results/figures -o -path results/tests -o -name work -o -name numpy -o -name '*cache*')
  [[ $size == smoke ]] || skip+=(-o -name '*smoke*')
  local folder  # leave out the team's measurements where this machine has its own
  for folder in hybrid/full node_level data_level/team-covertype; do
    [[ ! -d results/$folder-local ]] || skip+=(-o -path "results/$folder")
  done
  local -a only=(-true)
  [[ $size == full ]] || only=(-path '*smoke*')
  find results \( "${skip[@]}" \) -prune -o -type f \( -name '*.csv' -o -name '*.json' -o -name '*.png' -o -name '*.txt' \) \
    -size -20M "${only[@]}" -print0 | tar czf "$archive" --null -T - && echo "archive: $root/$archive ($(du -h "$archive" | cut -f1))"
}
if [[ $what == collect ]]; then collect; exit; fi

source ./exps_env.sh
export CUDA_VISIBLE_DEVICES=$gpu
export PP_CUDATREE_PYTHON=$CONDA_PREFIX/bin/python

mkdir -p logs
log=$root/logs/exps-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$log") 2>&1
echo "log: $log"
nvidia-smi -i "$gpu" --query-gpu=index,name,utilization.gpu,memory.used --format=csv
uptime
free=$(df -Pk "$root" | awk 'NR == 2 {print int($4 / 1048576)}')
((free >= 15)) || echo "WARNING: only $free GB free, the data and results need about 15 GB"

wants() { [[ $what == "$1" || ( $what == all && $1 != scaling ) ]]; }
# Everything that needs the network comes first, so that a download problem shows up now and not hours later.
echo; echo "===== $(date +%T) data"
prepare_covertype_samples "$root" || { echo "ERROR: cannot prepare Covertype"; exit 1; }
if wants hybrid; then prepare_table1 "$root" poker pamap2 intrusion || { echo "ERROR: cannot prepare the data sets"; exit 1; }; fi
if wants data || wants scaling; then prepare_table1 "$root" covertype || { echo "ERROR: cannot prepare Covertype"; exit 1; }; fi
echo "data ready"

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

if wants hybrid; then
  run hybrid ./run_hybrid_exps.sh "$size"
fi
if wants node; then
  if [[ $size == smoke ]]; then
    rm -rf results/node_level-smoke
    run node-level env EXP_SIZES="1000 5000" EXP_OUT=node_level-smoke ./run_node_level_exps.sh
  else
    run node-level ./run_node_level_exps.sh
  fi
fi
if wants scaling; then
  run scaling ./run_hybrid_scaling.sh "$size"
fi
if wants data; then
  data_level=(bash experiments/data_level/run_team_experiments.sh)
  if [[ $size == smoke ]]; then
    rm -rf results/data_level/team-smoke
    run data-level "${data_level[@]}" smoke "$arch" results/data_level/team-smoke
    run data-level-ablation "${data_level[@]}" ablation "$arch" results/data_level/team-smoke 5000 50000
  else
    run data-level "${data_level[@]}" all "$arch" results/data_level/team-covertype-local
  fi
fi

echo; echo "===== summary (results are under $root/results)"
status=0
for name in "${names[@]}"; do
  echo "$name: ${result[$name]}"
  [[ ${result[$name]} == OK* ]] || status=1
done
collect || status=1
exit $status
