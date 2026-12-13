#!/usr/bin/env bash
# One-click rerun of the node-level experiments: check the environment, build, run, plot. No arguments.
# Results go to experiments/ (an existing one is renamed, never deleted).
#
# Optional environment variables:
#   RANGER_GPU_INDEX  physical GPU to use (default: 3 if present, else 0)
#   EXP_SIZES         data sizes, e.g. "1000 5000" for a quick smoke test (default: all six)
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root"
exp_dir=$root/cpp_version/node_level/exp
data=$root/data_prepare/data
sizes=${EXP_SIZES:-"1000 5000 10000 50000 100000 500000"}
fail() { echo "ERROR: $*" >&2; exit 1; }

echo "== 1/5 checking environment"
missing=()
for tool in cmake make g++ nvcc nvidia-smi; do
  command -v "$tool" >/dev/null || missing+=("$tool")
done
((${#missing[@]} == 0)) || fail "missing commands: ${missing[*]} (nvcc: add the CUDA toolkit's bin/ to PATH)"
cmake_version=$(cmake --version | head -1 | awk '{print $3}')
[[ $(printf '3.16\n%s\n' "$cmake_version" | sort -V | head -1) == 3.16 ]] || fail "CMake >= 3.16 required, found $cmake_version"
nvidia-smi -L >/dev/null || fail "nvidia-smi cannot talk to the driver"
gpus=$(nvidia-smi -L | wc -l)
export RANGER_GPU_INDEX=${RANGER_GPU_INDEX:-$((gpus > 3 ? 3 : 0))}
((RANGER_GPU_INDEX < gpus)) || fail "RANGER_GPU_INDEX=$RANGER_GPU_INDEX but only $gpus GPU(s) present"
cap=$(nvidia-smi -i "$RANGER_GPU_INDEX" --query-gpu=compute_cap --format=csv,noheader)
arch=${cap//./}
export CUDA_ROOT=${CUDA_ROOT:-$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")}

python=python3
[[ -x $root/.venv/bin/python ]] && python=$root/.venv/bin/python
command -v "$python" >/dev/null || fail "python3 not found"
"$python" - <<'PY' || fail "Python packages or font missing; see the message above"
import importlib, sys
bad = []
for name in ("numpy", "pandas", "matplotlib", "sklearn", "pycuda.driver"):
    try:
        importlib.import_module(name)
    except Exception as error:
        bad.append(f"  {name}: {type(error).__name__}: {error}")
if bad:
    print("Cannot import:\n" + "\n".join(bad), file=sys.stderr)
    print(f"Install with: {sys.executable} -m pip install -r requirements-exps.txt", file=sys.stderr)
    sys.exit(1)
from matplotlib import font_manager
if not any("NotoSansCJK-Regular" in f for f in font_manager.findSystemFonts()):
    sys.exit("Missing font NotoSansCJK-Regular (Ubuntu: sudo apt install fonts-noto-cjk)")
PY
"$root/cpp_version/node_level/gpu.sh" "$python" -c 'import pycuda.autoinit' 2>/dev/null \
  || fail "pycuda cannot open a CUDA context on GPU $RANGER_GPU_INDEX"

# Data: generate the CSVs from the Covertype archive if any is absent.
need=0
for n in $sizes; do [[ -f $data/prepared/train_$n.csv ]] || need=1; done
[[ -f $data/prepared/test_5000.csv ]] || need=1
if ((need)); then
  [[ -f $data/raw/covertype.zip ]] || fail "download https://archive.ics.uci.edu/static/public/31/covertype.zip to $data/raw/covertype.zip"
  echo "   preparing data"
  "$python" data_prepare/prepare.py >/dev/null
fi
for n in $sizes; do [[ -f $data/prepared/train_$n.csv ]] || fail "no data set of size $n"; done

busy=$(nvidia-smi -i "$RANGER_GPU_INDEX" --query-compute-apps=pid --format=csv,noheader | wc -l)
((busy == 0)) || echo "WARNING: GPU $RANGER_GPU_INDEX already runs $busy compute process(es); timings will be affected" >&2

out=$root/experiments
if [[ -e $out ]]; then
  old=$out.prev-$(date +%Y%m%d-%H%M%S)
  mv "$out" "$old"
  echo "   previous results moved to ${old##*/}"
fi
mkdir -p "$out/raw"
exec > >(tee "$out/run.log") 2>&1

{
  echo "date: $(date -Iseconds)"
  echo "commit: $(git rev-parse HEAD)"
  echo "uncommitted changes:"
  git status --short --untracked-files=no
  echo "data sizes: $sizes"
  echo "host: $(uname -sr)"
  echo "cpu: $(lscpu | sed -n 's/^Model name: *//p')"
  echo "GPU index: $RANGER_GPU_INDEX (sm_$arch), compute processes at start: $busy"
  nvidia-smi -i "$RANGER_GPU_INDEX" --query-gpu=name,uuid,driver_version,memory.total --format=csv
  echo "CUDA toolkit ($CUDA_ROOT):"
  nvcc --version | tail -2
  cmake --version | head -1
  g++ --version | head -1
  "$python" -c 'import numpy, pandas, matplotlib, sklearn, pycuda; print("python packages: numpy", numpy.__version__, "pandas", pandas.__version__, "matplotlib", matplotlib.__version__, "sklearn", sklearn.__version__, "pycuda", pycuda.VERSION_TEXT)'
} >"$out/env.txt"
cat "$out/env.txt"

echo "== 2/5 building (sm_$arch)"
build=$root/build-exps
{
  cmake -S cpp_version -B "$build" -DCMAKE_BUILD_TYPE=Release -DRANGER_NODE_LEVEL_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch"
  cmake --build "$build" -- -j"$(nproc)"
} >"$out/build.log" 2>&1 || { tail -30 "$out/build.log"; fail "build failed, see experiments/build.log"; }

echo "== 3/5 Ranger runs (forest compared with native)"
# With only small sizes (smoke test) every variant still runs, so that every figure is exercised.
largest=$(printf '%s\n' $sizes | sort -n | tail -1)
DETAIL_ALL=$((largest < 50000)) "$exp_dir/run_variants.sh" "$build/ranger" "$out" $sizes

echo "== 4/5 CudaTree"
for rep in 1 2 3; do
  for n in $sizes; do
    echo "$(date +%T)  $n  cudatree rep $rep"
    log=$out/raw/cudatree-$n-$rep.log
    "$root/cpp_version/node_level/gpu.sh" "$python" "$exp_dir/bench_cudatree.py" "$n" 100 --warm >"$log" 2>&1 \
      || { tail -30 "$log"; fail "CudaTree failed on size $n"; }
    grep "^cudatree rows" "$log" | sed "s/^/rep=$rep /" >>"$out/raw/cudatree.txt"
  done
done

echo "== 5/5 plotting"
"$python" "$exp_dir/analyze.py" "$out"
cp "$out/raw/cudatree.txt" "$out/exp0_total_time/"
for n in $sizes; do cp "$out/raw/$n-100-native.log" "$out/exp0_total_time/" ; done
cp "$out"/raw/*-gpusort-device.levels.csv "$out/exp3_level_breakdown/"
echo "done: $out"
