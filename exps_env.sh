# Sourced by run_all_exps.sh and run_hybrid_exps.sh: activate the Conda environment and pick one GPU.
#   CONDA_ENV         environment name or path (default pp-all, see environment.yml)
#   RANGER_GPU_INDEX  physical GPU, see nvidia-smi -L (default 0)
if [[ ${CONDA_DEFAULT_ENV:-} != "${CONDA_ENV:-pp-all}" ]]; then
  conda_base=${CONDA_EXE:+$(dirname "$(dirname "$CONDA_EXE")")}
  for candidate in "$conda_base" "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" /opt/conda; do
    [[ -n $candidate && -f $candidate/etc/profile.d/conda.sh ]] && { source "$candidate/etc/profile.d/conda.sh"; break; }
  done
  conda activate "${CONDA_ENV:-pp-all}" || { echo "ERROR: run 'conda env create -f environment.yml' first"; exit 1; }
fi
gpu=${RANGER_GPU_INDEX:-0}
arch=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader) || { echo "ERROR: nvidia-smi finds no GPU $gpu (a laptop may switch it off on battery)"; exit 1; }
arch=${arch//./}
export RANGER_GPU_INDEX=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID

# Covertype train/test samples used by the node-level and hybrid experiments.
prepare_covertype_samples() {
  local data=$1/data_prepare/data n
  for n in train_1000 train_5000 train_10000 train_50000 train_100000 train_500000 test_5000; do
    [[ -f $data/prepared/$n.csv ]] && continue
    mkdir -p "$data/raw"
    [[ -f $data/raw/covertype.zip ]] ||
      curl -fL --retry 3 -o "$data/raw/covertype.zip" https://archive.ics.uci.edu/static/public/31/covertype.zip || return 1
    python "$1/data_prepare/prepare.py" >/dev/null
    return
  done
}

# The other data sets: Poker Hand, PAMAP2 and KDD Cup 99 for the hybrid, complete Covertype for data-level.
prepare_table1() { # root dataset...
  local root=$1 name
  shift
  for name in "$@"; do
    if [[ $name == covertype ]]; then
      [[ -f $root/data/table1/covertype/rows_581012.json ]] ||
        python "$root/data_prepare/prepare_benchmark_datasets.py" --datasets covertype --sizes 0 || return 1
    else
      [[ -f $root/data/table1/$name/rows_10000.json && -f $root/data/table1/$name/rows_500000.json ]] ||
        python "$root/data_prepare/prepare_benchmark_datasets.py" --datasets "$name" --sizes 10000 500000 || return 1
    fi
  done
}
