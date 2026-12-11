"""One timed forest per process; Python 2 compatible for historical wiseRF."""


from __future__ import print_function
import argparse
import json
import os
import sys
import time


def clock():
    return getattr(time, 'perf_counter', time.time)()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['sklearn', 'wiserf', 'gpu', 'hybrid'], required=True)
    p.add_argument('--rows', type=int, default=581012)
    p.add_argument('--trees', type=int, default=100)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--mtry', type=int)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--bfs-threshold', type=int)
    p.add_argument('--data-dir', default='data')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    os.chdir(here)
    os.environ['PATH'] = os.path.join(sys.prefix, 'bin') + os.pathsep + os.environ['PATH']
    os.environ.setdefault('PYCUDA_CACHE_DIR', os.path.join(here, 'pycuda-cache'))
    os.makedirs(os.environ['PYCUDA_CACHE_DIR'], exist_ok=True)
    host_compiler = os.path.join(sys.prefix, 'bin', 'x86_64-conda-linux-gnu-g++')
    if os.path.isfile(host_compiler):
        os.environ.setdefault('PYCUDA_DEFAULT_NVCC_FLAGS', '-ccbin=' + host_compiler)
        # Some upstream SourceModule calls supply their own options, bypassing
        # PyCUDA defaults. nvcc applies this to every invocation, including -E.
        os.environ['NVCC_PREPEND_FLAGS'] = (os.environ.get('NVCC_PREPEND_FLAGS', '')
                                            + ' -ccbin=' + host_compiler).strip()
    import numpy as np
    x = np.load(os.path.join(a.data_dir, 'x.npy'))[:a.rows].copy()
    y = np.load(os.path.join(a.data_dir, 'y.npy'))[:a.rows].copy()
    np.random.seed(a.seed)
    print('Loaded', x.shape, 'method', a.method, flush=True) if sys.version_info[0] >= 3 else None
    assert x.shape == (a.rows, 54)
    if a.mtry is None:
        a.mtry = int(np.sqrt(x.shape[1]))
    threshold = min(50000, max(2000, int(3702 + 1.58*7 + 0.0577*a.rows + 21.84*a.mtry)))
    if a.bfs_threshold is not None:
        if a.bfs_threshold < 1:
            p.error('--bfs-threshold must be positive')
        threshold = a.bfs_threshold
    extra = {}
    if a.method == 'wiserf':
        from PyWiseRF import WiseRF
        factory = lambda trees: WiseRF(n_estimators=trees, max_features=a.mtry,
                                       n_jobs=a.threads, random_state=a.seed)
        version = '1.1 (official Anaconda archive; paper used 1.5.11)'
    elif a.method == 'sklearn':
        import sklearn
        from sklearn.ensemble import RandomForestClassifier
        factory = lambda trees: RandomForestClassifier(n_estimators=trees, max_features=a.mtry,
                                n_jobs=a.threads, random_state=a.seed, bootstrap=True,
                                min_samples_split=2, min_samples_leaf=1, criterion='gini')
        version = sklearn.__version__
    else:
        from run_cudatree import prepare_reference
        prepare_reference()
        import pycuda.driver as cuda
        from cudatree import RandomForestClassifier
        version = 'CudaTree 0.6 with Python 3 / CUDA 12 compatibility patches'
        # Warm a full-size tree so uint32-index kernels and all dataset-specific
        # modules are compiled before formal timing, as in upstream benchmarks.
        warmup = RandomForestClassifier(n_estimators=1, max_features=a.mtry, bootstrap=True)
        warm_start = clock()
        warmup.fit(x, y, bfs_threshold=threshold)
        cuda.Context.synchronize()
        extra['warmup_seconds'] = clock()-warm_start
        del warmup
        if a.method == 'gpu':
            factory = lambda trees: RandomForestClassifier(n_estimators=trees, max_features=a.mtry,
                                              bootstrap=True, verbose=True)
        else:
            import hybridforest
            factory = lambda trees: hybridforest.RandomForestClassifier(n_estimators=trees,
                                    max_features=a.mtry, bootstrap=True, n_gpus=1, n_jobs=a.threads+1)
        extra['gpu'] = cuda.Context.get_device().name()
        extra['bfs_threshold'] = threshold
        extra['cpu_helpers'] = 'ordinary Python in place of Parakeet JIT'
    if a.method in ('sklearn', 'wiserf'):
        # Initialization warmup outside the measured fit, using 10k rows.
        warmup = factory(1)
        warmup.fit(x[:10000], y[:10000].copy())
        del warmup
    np.random.seed(a.seed)
    forest = factory(a.trees)
    start = clock()
    if a.method in ('gpu', 'hybrid'):
        forest.fit(x, y, bfs_threshold=threshold)
        cuda.Context.synchronize()
    else:
        forest.fit(x, y)
    seconds = clock()-start
    if a.method == 'hybrid':
        assert forest._cuda_forest.bfs_threshold == threshold
        extra['gpu_trees'] = len(forest._cuda_forest._trees)
        extra['cpu_trees'] = sum(len(f.estimators_) for f in (forest._cpu_forests or []))
        assert extra['gpu_trees'] + extra['cpu_trees'] == a.trees
        assert extra['gpu_trees'] > 0 and extra['cpu_trees'] > 0
        extra['cpu_backend'] = 'scikit-learn (upstream hybrid default)'
        extra['cpu_workers'] = a.threads
        extra['gpu_host_workers'] = 1
        extra['timing_scope'] = 'fit wall time, including fit_init/upload and CPU/GPU scheduling; excludes CSV/NPY loading, warmup and prediction'
    elif a.method == 'gpu':
        assert forest.bfs_threshold == threshold
        assert len(forest._trees) == a.trees
        extra['gpu_trees'] = len(forest._trees)
        extra['cpu_trees'] = 0
        extra['cpu_workers'] = 0
        extra['gpu_host_workers'] = 1
        extra['timing_scope'] = 'fit wall time including fit_init/upload; excludes data loading, warmup and prediction'
    elif a.method == 'sklearn':
        assert len(forest.estimators_) == a.trees
    elif a.method == 'wiserf':
        assert len(forest.forest) == a.trees
    # Sanity check on training examples, outside timing. This is not test accuracy.
    indices = np.random.RandomState(a.seed).choice(len(y), min(4096, len(y)), replace=False)
    predictions = forest.predict(x[indices])
    assert predictions.shape == y[indices].shape
    assert np.isin(predictions, np.unique(y)).all() if hasattr(np, 'isin') else np.in1d(predictions, np.unique(y)).all()
    extra['training_probe_rows'] = len(indices)
    extra['training_probe_accuracy'] = float(np.mean(predictions == y[indices]))
    result = dict(method=a.method, status='ok', train_seconds=seconds, samples=len(y), features=54,
                  trees=a.trees, mtry=a.mtry, bootstrap=True, seed=a.seed,
                  threads=a.threads if a.method != 'gpu' else 1, version=version,
                  python=sys.version, conda_prefix=sys.prefix, details=extra)
    with open(a.output, 'w') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import multiprocessing
        for child in multiprocessing.active_children():
            child.terminate()
            child.join(timeout=2)
        raise
