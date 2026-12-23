#!/usr/bin/env bash
# Build everything and check correctness: CPU and GPU split searches, and forests against the original ranger.
# Usage: ./run_tests.sh          (needs a GPU; a skipped GPU test counts as a failure)
# Environment: RANGER_GPU_INDEX (0), CONDA_ENV (pp-all), PP_BUILD_JOBS (parallel jobs per build, 3)
# Logs: results/tests/
set -o pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root" || exit 1
source ./exps_env.sh
# The node-level backend insists on a UUID, so that it cannot run on the wrong card.
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES
prepare_covertype_samples "$root" || exit 1
out=$root/results/tests
rm -rf "$out"
mkdir -p "$out"
jobs=${PP_BUILD_JOBS:-3}
data=$root/data_prepare/data/prepared
failed=0

run() { # name command...
  local name=$1 started=$SECONDS
  shift
  if "$@" >"$out/$name.log" 2>&1 && ! grep -qE 'SKIP CUDA|\*\*\*Skipped' "$out/$name.log"; then
    echo "PASS  $name ($((SECONDS - started)) s)"
  else
    echo "FAIL  $name, see results/tests/$name.log"; tail -15 "$out/$name.log"; return 1
  fi
}

build_ranger() {
  cmake -S cpp_version -B build-hybrid -DCMAKE_BUILD_TYPE=Release -DRANGER_NODE_LEVEL_CUDA=ON \
    -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX" \
    -DCMAKE_CUDA_ARCHITECTURES="$arch" && cmake --build build-hybrid -j "$jobs"
}
build_data_level() {
  (cd cpp_version/data_level && cmake --preset pp -DCMAKE_CUDA_ARCHITECTURES="$arch") &&
    cmake --build build/data-level -j "$jobs"
}

# Every GPU configuration must write the same forest and OOB confusion matrix as native ranger.
forests() { # rows
  local rows=$1 dir=$out/forests-$1 name options
  mkdir -p "$dir"
  local common=(--file "$data/train_$rows.csv" --depvarname label --ntree 10 --mtry 8 --minbucket 1 --nthreads 1 --seed 42 --write)
  build-hybrid/ranger "${common[@]}" --outprefix "$dir/native" || return 1
  while IFS='|' read -r name options; do
    # shellcheck disable=SC2086
    build-hybrid/ranger "${common[@]}" $options --outprefix "$dir/$name" </dev/null || return 1
    cmp "$dir/native.forest" "$dir/$name.forest" && cmp "$dir/native.confusion" "$dir/$name.confusion" || return 1
    echo "identical to native: $name"
  done <<'CONFIGS'
batch-cpu|--split-backend batch-cpu --split-prepare fused
node-resident|--split-backend node-v2 --split-prepare resident
node-gpusort|--split-backend node-v2 --split-prepare gpusort
node-device|--split-backend node-v2 --split-prepare gpusort --split-partition device
hybrid-verify|--split-backend verify --split-prepare gpusort --split-hybrid-threshold 256
hybrid-api-host|--split-backend node-v2 --split-prepare gpusort --split-hybrid-threshold 512
hybrid-api-0|--split-backend node-v2 --split-prepare gpusort --split-partition device --split-hybrid-threshold 0
hybrid-api-512|--split-backend node-v2 --split-prepare gpusort --split-partition device --split-hybrid-threshold 512 --split-partition-threshold 2048
hybrid-api-off|--split-backend node-v2 --split-prepare gpusort --split-partition device --split-hybrid-threshold 1000000 --split-partition-threshold 0
hybrid-chunked-512|--split-backend node-v2 --split-prepare gpusort --split-partition device --split-hybrid-engine chunked --split-hybrid-threshold 512 --split-partition-threshold 2048
CONFIGS
}

run build-ranger build_ranger & a=$!
run build-data-level build_data_level & b=$!
wait $a || failed=1
wait $b || failed=1
((failed == 0)) || exit 1

tests=("node-ctest|ctest --test-dir build-hybrid --output-on-failure"
  "node-split-gpu|build-hybrid/ranger-split-test --gpu"
  "node-verify|cpp_version/node_level/verify.sh build-hybrid/ranger $data/train_1000.csv $data/test_5000.csv $out/verify gpu"
  "hybrid-forests-1000|forests 1000"
  "hybrid-forests-10000|forests 10000"
  "data-ctest|ctest --test-dir build/data-level --output-on-failure"
  "data-python|python -m unittest discover -s cpp_version/data_level/tests -p test_*.py"
  "data-threads|python cpp_version/data_level/tests/test_threaded_forest.py --binary build/data-level/pp_ranger_cli --output $out/threads"
  "data-routing|python cpp_version/data_level/tests/test_threshold_routing.py --binary build/data-level/pp_ranger_cli --output $out/routing"
  "data-gpu-prepared|python cpp_version/data_level/tests/test_gpu_prepared_forest.py --binary build/data-level/pp_ranger_cli --output $out/gpu-prepared")
# These check results, not time, so a few run side by side.
pids=()
for test in "${tests[@]}"; do
  while (($(jobs -rp | wc -l) >= 4)); do sleep 0.2; done
  # shellcheck disable=SC2086
  (set -f; run "${test%%|*}" ${test#*|}) & pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
((failed == 0)) && echo "ALL PASS" || echo "SOME TESTS FAILED"
exit $failed
