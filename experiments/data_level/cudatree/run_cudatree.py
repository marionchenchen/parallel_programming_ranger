"""Run the reference CudaTree on the prepared Covertype sample.

Python 3/CUDA 12 compatibility changes are applied to a generated copy under
this directory's compat/, leaving reference/CudaTree untouched. CPU Parakeet helpers run
as ordinary Python, so timings are not comparable to the original Python 2 JIT.

From this directory:
Create: conda env create -p ./env -f environment.yml
Run: conda run --no-capture-output -p ./env python run_cudatree.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import json
import os
import re
import time

HERE = Path(__file__).resolve().parent


def retain_bootstrap_duplicates(code):
    start = code.index('  def __init_bootstrap_kernel(')
    end = code.index('  def _allocate_arrays(', start)
    return code[:start] + '''  def __init_bootstrap_kernel(self):
    self.bootstrap_expand = mk_kernel((dtype_to_ctype(self.dtype_indices),),
                                      "bootstrap_expand", "bootstrap_expand.cu", "PPPI")

  def _get_sorted_indices(self, sorted_indices):
    if not self.bootstrap:
      return self.sorted_indices_gpu.copy(), sorted_indices.shape[1]
    external_draws = getattr(self, 'bootstrap_draws', None)
    draws = (np.random.randint(0, self.stride, size=self.stride)
             if external_draws is None else next(external_draws))
    multiplicity = np.bincount(draws, minlength=self.stride).astype(np.uint32)
    multiplicity_gpu = gpuarray.to_gpu(multiplicity)
    indices = gpuarray.empty_like(self.sorted_indices_gpu)
    self.bootstrap_expand.prepared_call((self.n_features, 1), (128, 1, 1),
                                        multiplicity_gpu.ptr, self.sorted_indices_gpu.ptr,
                                        indices.ptr, self.stride)
    # Keep the counts buffer alive until the expansion has finished.
    driver.Context.synchronize()
    return indices, self.stride

''' + code[end:]


def prepare_reference(compat_root=None, *, bootstrap_mode='unique'):
    from lib2to3.refactor import RefactoringTool, get_fixers_from_package

    source = ROOT / "third_party/CudaTree/cudatree"
    with_replacement = bootstrap_mode == 'with-replacement'
    default_root = HERE / ('compat/bootstrap-with-replacement' if with_replacement else 'compat')
    destination = (Path(compat_root) if compat_root is not None else default_root) / "cudatree"
    destination.mkdir(parents=True, exist_ok=True)
    converter = RefactoringTool(get_fixers_from_package("lib2to3.fixes"))
    for path in source.glob("*.py"):
        code = str(converter.refactor_string(path.read_text(), str(path)))
        code = code.replace("from parakeet import jit", "def jit(fn): return fn")
        code = code.replace("import parakeet\n", "")
        code = code.replace("j = np.fmod(r[i], i)", "j = int(r[i] % i)")
        code = code.replace('int(math.ceil(np.sqrt(self.n_features)))',
                            'int(np.sqrt(self.n_features))')
        # Feature IDs are uint16 arrays; promote before pointer arithmetic under NumPy 2.
        code = code.replace('row = self.features_array[row]', 'row = int(self.features_array[row])')
        # Reused metadata contains internal-node entries from previous trees.
        # Bootstrap changes tree sample counts; decorate() reads every entry.
        code = code.replace('self.values_idx_array = f.values_idx_array',
                            'self.values_idx_array = f.values_idx_array\n'
                            '    self.values_idx_array.fill(0)')
        code = code.replace('self.values_si_idx_array = f.values_si_idx_array',
                            'self.values_si_idx_array = f.values_si_idx_array\n'
                            '    self.values_si_idx_array.fill(0)')
        # The CSV is loaded directly; sklearn is only needed by load_data().
        if path.name == "datasource.py":
            code = code.replace("from sklearn.datasets import", "# from sklearn.datasets import")
            code = code.replace("import sklearn", "# import sklearn")
        if with_replacement and path.name == 'random_forest.py':
            code = retain_bootstrap_duplicates(code)
        elif path.name == 'random_forest.py':
            code = code.replace('      random_sample_idx = np.unique(np.random.randint(\n'
                                '        0, self.stride, size = self.stride)).astype(self.dtype_indices)',
                                '      external_draws = getattr(self, "bootstrap_draws", None)\n'
                                '      draws = (np.random.randint(0, self.stride, size=self.stride)\n'
                                '               if external_draws is None else next(external_draws))\n'
                                '      random_sample_idx = np.unique(draws).astype(self.dtype_indices)')
        if path.name == 'random_tree.py':
            code = code.replace('  def __gini(self, n_samples, indices_offset, si_gpu_in):\n',
                                '  def __gini(self, n_samples, indices_offset, si_gpu_in):\n'
                                '    splitter = getattr(getattr(self, "forest", None), "data_level_splitter", None)\n'
                                '    if splitter is not None:\n'
                                '      return splitter.split(self, n_samples, indices_offset, si_gpu_in)\n')
        code = re.sub(r'(\w+)\.get_texref\(([^)]+)\)', r'\1.get_global(\2)[0]', code)
        code = code.replace(
            "self.mark_table.bind_to_texref_ext(tex_ref)",
            "driver.memcpy_htod(tex_ref, np.asarray(self.mark_table.ptr, dtype=np.uintp))",
        )
        # util imports SourceModule directly; headers must support CUDA 12.
        code = code.replace("SourceModule(src, include_dirs = [kernels_dir])",
                            "SourceModule(src, include_dirs = [kernels_dir], "
                            "options=['-std=c++14'])")
        (destination / path.name).write_text(code)
    kernels = destination / "cuda_kernels"
    kernels.mkdir(exist_ok=True)
    for path in (source / "cuda_kernels").glob("*.cu"):
        code = path.read_text()
        code = code.replace("texture<char, 1> tex_mark;", "__device__ const unsigned char *tex_mark;")
        code = re.sub(r"tex1Dfetch\(tex_mark, ([^)]+)\)", r"tex_mark[\1]", code)
        code = code.replace("__shfl_up(", "__shfl_up_sync(__activemask(), ")
        if with_replacement and path.name == 'dfs_module.cu':
            # Equal feature values cannot straddle a split, so one occurrence can mark the whole group.
            code = code.replace('for(int i = threadIdx.x; i < n_samples; i += blockDim.x)\n      if(i <= split_idx)',
                                'for(int i = threadIdx.x; i < n_samples; i += blockDim.x)\n'
                                '      if(i > 0 && sorted_indices[i] == sorted_indices[i - 1]) continue;\n'
                                '      else if(i <= split_idx)')
        if with_replacement and path.name == 'bfs_module.cu':
            code = code.replace('    if(t <= reg_split)\n      mark_table',
                                '    if(t > reg_start_idx && p_sorted_indices[offset + t] == '
                                'p_sorted_indices[offset + t - 1]) continue;\n'
                                '    if(t <= reg_split)\n      mark_table')
            # With repeated IDs, a large BFS root can overflow 32-bit squared label counts.
            for name in ('left_sqr_sum', 'right_sqr_sum_origin', 'right_sqr_sum'):
                code = code.replace(f'int32_t {name}', f'int64_t {name}')
            code = code.replace('int32_t temp = shared_count_total[i]', 'int64_t temp = shared_count_total[i]')
        (kernels / path.name).write_text(code)
    if with_replacement:
        (kernels / 'bootstrap_expand.cu').write_text((HERE / 'bootstrap_expand.cu').read_text())
    sys.path.insert(0, str(destination.parent))
    hybrid_source = ROOT / 'third_party/CudaTree/hybridforest'
    hybrid_destination = destination.parent / 'hybridforest'
    hybrid_destination.mkdir(exist_ok=True)
    for path in hybrid_source.glob('*.py'):
        code = str(converter.refactor_string(path.read_text(), str(path)))
        code = code.replace('max_features = "auto"', 'max_features = "sqrt"')
        # Upstream accepts the threshold but forgot to pass it to the GPU forest.
        code = code.replace('    forest.fit_init(X, Y)',
                            '    forest.fit_init(X, Y)\n'
                            '    if bfs_threshold is not None: forest.bfs_threshold = bfs_threshold')
        code = code.replace('    self._cuda_forest.fit_init(X, Y)',
                            '    self._cuda_forest.fit_init(X, Y)\n'
                            '    if bfs_threshold is not None: self._cuda_forest.bfs_threshold = bfs_threshold')
        (hybrid_destination / path.name).write_text(code)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trees", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bfs-threshold", type=int, default=500000)
    parser.add_argument("--output", type=Path, default=ROOT / "results/data_level/covertype_10000.json")
    args = parser.parse_args()
    prefix = Path(sys.prefix)
    os.environ["PATH"] = str(prefix / "bin") + os.pathsep + os.environ["PATH"]
    os.environ.setdefault("PYCUDA_CACHE_DIR", str(HERE / "pycuda-cache"))
    Path(os.environ["PYCUDA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
    prepare_reference()
    import numpy as np
    import pycuda.driver as cuda
    from cudatree import RandomForestClassifier

    np.random.seed(args.seed)
    csv = ROOT / "data/table1/covertype/rows_10000.csv"
    data = np.loadtxt(csv, delimiter=",", skiprows=1, dtype=np.float32)
    x = np.ascontiguousarray(data[:, :-1])
    y = data[:, -1].astype(np.int32)
    assert x.shape == (10000, 54), x.shape
    mtry = int(np.sqrt(x.shape[1]))
    forest = RandomForestClassifier(n_estimators=args.trees, max_features=mtry, bootstrap=False, verbose=True)
    cuda.Context.synchronize()
    start = time.perf_counter()
    forest.fit(x, y, bfs_threshold=args.bfs_threshold)
    cuda.Context.synchronize()
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predictions = forest.predict(x)
    cuda.Context.synchronize()
    predict_seconds = time.perf_counter() - start
    wrong = int(np.count_nonzero(predictions != y))
    result = dict(dataset=str(csv.relative_to(ROOT)), samples=len(y), features=x.shape[1],
                  classes=len(np.unique(y)), trees=args.trees, mtry=mtry, seed=args.seed,
                  bootstrap=False, bfs_threshold=args.bfs_threshold,
                  gpu=cuda.Context.get_device().name(), python=sys.version,
                  conda_prefix=sys.prefix, train_seconds=train_seconds,
                  predict_seconds=predict_seconds, training_errors=wrong,
                  training_accuracy=float(np.mean(predictions == y)),
                  validation="Training-set memorization smoke test; no held-out accuracy.",
                  compatibility="Python 3, CUDA 12 global loads instead of legacy textures, "
                                "synchronized shuffle intrinsics, CPU helpers without Parakeet JIT. "
                                "Training includes first-use CUDA compilation.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"Saved: {args.output}")
    if wrong:
        raise RuntimeError(f"CudaTree memorization check failed: {wrong}/{len(y)} incorrect")


if __name__ == "__main__":
    main()
