"""One timed forest per process; Python 2 compatible for historical wiseRF."""


from __future__ import print_function
import argparse
import hashlib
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
    p.add_argument('--bootstrap-mode', choices=['unique', 'with-replacement'], default='unique',
                   help='CudaTree GPU bootstrap: retain unique IDs or all occurrences')
    p.add_argument('--bootstrap-draws-dir', help='Directory of bootstrap_<tree>.u32 files')
    p.add_argument('--data-level-library', help='Replace CudaTree DFS Gini with a serial GPU splitter')
    p.add_argument('--data-level-variant', choices=['original', 'four_optimizations'], default='four_optimizations')
    p.add_argument('--data-level-device-input', action='store_true', help='Pass CudaTree device buffers to the splitter')
    p.add_argument('--paired-dfs-build', help='Time native and GPU-direct splitters on each native DFS node')
    p.add_argument('--fixed-node-sizes', type=int, nargs='+', help='Pair splitters on exact sampled node sizes')
    p.add_argument('--node-selection-exporter', help='Export the original Covertype ablation sample and features')
    p.add_argument('--time-dfs-splits', action='store_true')
    p.add_argument('--time-fit-init', action='store_true', help='Profile synchronized GPU fit initialization')
    p.add_argument('--profile-fit-phases', action='store_true', help='Profile GPU training phases and workload counts')
    p.add_argument('--profile-bfs-stages', action='store_true', help='Also time BFS kernels and CPU queue processing')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--output', required=True)
    a = p.parse_args()
    if a.profile_bfs_stages:
        a.profile_fit_phases = True
    if a.profile_fit_phases:
        a.time_fit_init = a.time_dfs_splits = True
    if a.time_dfs_splits and a.method != 'gpu':
        p.error('--time-dfs-splits requires --method gpu')
    if a.time_fit_init and a.method != 'gpu':
        p.error('--time-fit-init requires --method gpu')
    if a.bootstrap_mode == 'with-replacement' and a.method != 'gpu':
        p.error('--bootstrap-mode with-replacement requires --method gpu')
    if (a.bootstrap_draws_dir or a.data_level_library) and a.method != 'gpu':
        p.error('Explicit bootstrap draws and DFS splitter replacement require --method gpu')
    if a.data_level_device_input and not a.data_level_library:
        p.error('--data-level-device-input requires --data-level-library')
    if a.paired_dfs_build and (a.method != 'gpu' or a.data_level_library or a.time_dfs_splits or
                                 a.time_fit_init or a.bootstrap_mode != 'unique' or a.bootstrap_draws_dir):
        p.error('--paired-dfs-build requires a standalone native GPU run with unique bootstrap')
    if a.paired_dfs_build:
        a.paired_dfs_build = os.path.abspath(a.paired_dfs_build)
    if a.fixed_node_sizes:
        if not a.paired_dfs_build or not a.node_selection_exporter:
            p.error('--fixed-node-sizes requires --paired-dfs-build and --node-selection-exporter')
        a.fixed_node_sizes = sorted(set(a.fixed_node_sizes))
        if a.fixed_node_sizes[0] < 2 or a.fixed_node_sizes[-1] > a.rows:
            p.error('Fixed node sizes must be between 2 and the number of rows')
        a.node_selection_exporter = os.path.abspath(a.node_selection_exporter)
    if a.bootstrap_draws_dir:
        a.bootstrap_draws_dir = os.path.abspath(a.bootstrap_draws_dir)
    if a.data_level_library:
        a.data_level_library = os.path.abspath(a.data_level_library)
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
    assert x.ndim == 2 and x.shape[0] == a.rows
    if a.mtry is None:
        a.mtry = int(np.sqrt(x.shape[1]))
    threshold = min(50000, max(2000, int(3702 + 1.58*7 + 0.0577*a.rows + 21.84*a.mtry)))
    if a.bfs_threshold is not None:
        if a.bfs_threshold < 1:
            p.error('--bfs-threshold must be positive')
        threshold = a.bfs_threshold
    extra = {}
    setup_timings = {} if a.time_fit_init else None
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
        prepare_reference(bootstrap_mode=a.bootstrap_mode)
        import pycuda.driver as cuda
        from cudatree import RandomForestClassifier
        if a.data_level_library:
            from data_level_bridge import forest_with_data_level
            RandomForestClassifier = forest_with_data_level(RandomForestClassifier, a.data_level_library,
                                                           a.data_level_device_input, setup_timings)
        version = 'CudaTree 0.6 with Python 3 / CUDA 12 compatibility patches'
        # Warm a full-size tree so uint32-index kernels and all dataset-specific
        # modules are compiled before formal timing, as in upstream benchmarks.
        if not a.fixed_node_sizes:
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
    if a.fixed_node_sizes:
        from cudatree import RandomClassifierTree
        from paired_dfs import PairedDfs

        forest = RandomForestClassifier(n_estimators=1, max_features=a.mtry, bootstrap=False)
        paired = PairedDfs(forest, RandomClassifierTree, a.paired_dfs_build, a.seed, a.rows, fixed=True)
        try:
            extra.update(paired.measure_fixed(x, y, a.fixed_node_sizes, a.node_selection_exporter,
                                              a.output, a.seed))
        finally:
            paired.close()
        extra.pop('bfs_threshold')
        result = dict(method='gpu', status='ok', samples=len(y), features=x.shape[1],
                      mtry=a.mtry, seed=a.seed, bootstrap=False, version=version,
                      python=sys.version, conda_prefix=sys.prefix, details=extra)
        with open(a.output, 'w') as handle:
            json.dump(result, handle, indent=2)
        return
    forest = factory(a.trees)
    phase_profile = None
    if a.profile_fit_phases:
        from cudatree import RandomClassifierTree
        from fit_phase_profile import FitPhaseProfile
        phase_profile = FitPhaseProfile(forest, RandomClassifierTree, cuda, np, a.profile_bfs_stages)
    if setup_timings is not None:
        setup_timings.clear()
        fit_init = forest.fit_init

        def timed_fit_init(samples, target):
            cuda.Context.synchronize()
            started = clock()
            result = fit_init(samples, target)
            cuda.Context.synchronize()
            setup_timings['fit_init_seconds'] = clock() - started
            if phase_profile is not None:
                phase_profile.install_partition_timers()
            return result

        forest.fit_init = timed_fit_init
    if a.bootstrap_draws_dir:
        digest = hashlib.sha256()
        draws = []
        root_sizes = []
        for tree in range(a.trees):
            path = os.path.join(a.bootstrap_draws_dir, 'bootstrap_%d.u32' % tree)
            with open(path, 'rb') as handle:
                raw_ids = handle.read()
            ids = np.frombuffer(raw_ids, dtype=np.uint32)
            if ids.size != a.rows or np.any(ids >= a.rows):
                raise ValueError('Invalid bootstrap draws in %s' % path)
            digest.update(raw_ids)
            draws.append(ids)
            root_sizes.append(int(np.count_nonzero(np.bincount(ids))) if a.bootstrap_mode == 'unique' else len(ids))
        forest.bootstrap_draws = iter(draws)
        forest.bootstrap_root_max_samples = max(root_sizes)
        extra['bootstrap_draws_sha256'] = digest.hexdigest()
        extra['bootstrap_draws_per_tree'] = a.rows
        extra['bootstrap_root_min_samples'] = min(root_sizes)
        extra['bootstrap_root_max_samples'] = max(root_sizes)
    if a.time_dfs_splits:
        from cudatree import RandomClassifierTree
        gini = RandomClassifierTree._RandomClassifierTree__gini
        dfs_times = []
        dfs_sizes = []

        def timed_gini(tree, samples, offset, indices):
            started = clock()
            result = gini(tree, samples, offset, indices)
            dfs_times.append(clock() - started)
            dfs_sizes.append(samples)
            return result

        RandomClassifierTree._RandomClassifierTree__gini = timed_gini
    paired = None
    if a.paired_dfs_build:
        from cudatree import RandomClassifierTree
        from paired_dfs import PairedDfs
        paired = PairedDfs(forest, RandomClassifierTree, a.paired_dfs_build, a.seed, a.rows)
    start = clock()
    try:
        if a.method in ('gpu', 'hybrid'):
            forest.fit(x, y, bfs_threshold=threshold)
            cuda.Context.synchronize()
        else:
            forest.fit(x, y)
    finally:
        if paired is not None:
            paired.close()
    seconds = clock()-start
    if phase_profile is not None:
        extra['fit_phases'] = phase_profile.results()
    if setup_timings is not None:
        setup_timings.setdefault('data_level_init_seconds', 0.0)
        extra.update(setup_timings)
    if a.bootstrap_draws_dir:
        assert next(forest.bootstrap_draws, None) is None, 'Not all prescribed bootstrap draws were used'
        extra['root_splits'] = [dict(feature=int(tree.feature_idx_array[0]),
                                     threshold=float(tree.feature_threshold_array[0]))
                                if tree.left_children[0] else None for tree in forest._trees]
    if a.time_dfs_splits:
        RandomClassifierTree._RandomClassifierTree__gini = gini
        assert all(size > threshold for size in dfs_sizes)
        extra['dfs_split_wall_seconds'] = sum(dfs_times)
        extra['dfs_split_calls'] = len(dfs_sizes)
        extra['dfs_min_node_samples'] = int(min(dfs_sizes)) if dfs_sizes else None
    if paired is not None:
        extra.update(paired.results(a.output, threshold, a.trees))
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
        extra['bootstrap_mode'] = a.bootstrap_mode
        extra['dfs_splitter'] = a.data_level_variant if a.data_level_library else 'cudatree'
        if a.data_level_library:
            extra['data_level_device_input'] = a.data_level_device_input
        extra['timing_scope'] = ('instrumented fit including ablation splitters and rank initialization'
                                 if paired is not None else
                                 'fit wall time including fit_init/upload; excludes data loading, warmup and prediction')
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
    result = dict(method=a.method, status='ok', train_seconds=seconds, samples=len(y), features=x.shape[1],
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
