"""Reproduce the six Covertype data-level methods on one GPU."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from compare_hybrid_four import ROOT, THRESHOLDS, SAVE, gpu, read

sys.path.insert(0, str(ROOT/'experiments/data_level/cudatree'))
from compare_dfs_replacement import prepare_draws


RANGER = ('ranger', 'ranger_original', 'ranger_optimized')
CUDATREE = ('cudatree', 'cudatree_original', 'cudatree_optimized')
LABELS = {
    'ranger': ('Native Ranger', '#586174'),
    'ranger_original': ('Ranger + original data-level (GPU prep)', '#187e76'),
    'ranger_optimized': ('Ranger + four optimizations (GPU prep)', '#b45319'),
    'cudatree': ('Native CudaTree GPU', '#7666a7'),
    'cudatree_original': ('CudaTree + original data-level (GPU prep)', '#2672a6'),
    'cudatree_optimized': ('CudaTree + four optimizations (GPU prep)', '#aa3f71'),
}


def run_logged(command, log, env=None):
    print(f'Run {log.parent.name} · {log}', flush=True)
    with log.open('w') as handle:
        result = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}). See {log}')


def measure_ranger(method, threshold, config, folder):
    native = method == 'ranger'
    binary = config['builds'][method]
    prefix = folder/'model'
    trace = folder/'native_splits.csv'
    command = [binary, '--file', config['csv'], '--depvarname', 'label',
        '--ntree', str(config['trees']), '--mtry', '7', '--seed', '42',
        '--nthreads', '1', '--minbucket', '1', '--targetpartitionsize', '1',
        '--maxdepth', '0', '--fraction', '1', '--write', '--outprefix', str(prefix)]
    env = dict(os.environ, PP_RF_BACKEND='ranger' if native else 'cuda', PP_RF_TRAVERSAL='dfs',
        PP_RF_PROFILE='0', PP_RF_PROGRESS='0', PP_RF_GPU_PREPARE='0', PP_RF_FOUR_OPT_NODE_CACHE='0',
        PP_RF_SERIAL_NODE_CACHE='0' if native else '1', PP_RF_CUDA_THRESHOLD=str(threshold or 0),
        PP_RF_NATIVE_SPLIT_CSV=str(trace) if native else '',
        PP_RF_NATIVE_SPLIT_MIN_SAMPLES=str(config['thresholds'][0]))
    SAVE(folder/'command.json', command)
    run_logged(command, folder/'run.log', env)
    with (folder/'run.log').open() as log:
        metrics = next(json.loads(line.removeprefix('PP_METRICS ')) for line in log
                       if line.startswith('PP_METRICS '))
    assert metrics['trees_completed'] == config['trees'] and metrics['workers_used'] == 1
    if not native:
        assert metrics['four_opt_node_cache'] and metrics['split_calls'] == metrics['cuda_split_calls']
        assert not metrics['cuda_split_calls'] or metrics['cuda_min_node_samples'] > threshold
        assert metrics['ranger_max_node_samples'] <= threshold
    return dict(fit_seconds=metrics['grow_ms']/1000,
        split_seconds=metrics['split_wall_ms']/1000, split_calls=metrics['cuda_split_calls'],
        model_sha256=gpu.sha(prefix.with_suffix('.forest')),
        confusion_sha256=gpu.sha(prefix.with_suffix('.confusion')))


def measure_cudatree(method, threshold, config, folder, output):
    command = [config['cudatree_python'], '-u',
        str(ROOT/'experiments/data_level/cudatree/benchmark_worker.py'), '--method', 'gpu',
        '--rows', '581012', '--trees', str(config['trees']), '--mtry', '7', '--seed', '42', '--threads', '1',
        '--bfs-threshold', str(threshold), '--bootstrap-mode', 'unique', '--bootstrap-draws-dir',
        str(output/'draws'), '--time-dfs-splits', '--data-dir', str(output/'numpy'),
        '--output', str(folder/'cudatree.json')]
    variant = dict(zip(CUDATREE, ('cudatree', 'original', 'four_optimizations')))[method]
    if method != 'cudatree':
        command += ['--data-level-library', config['builds'][method], '--data-level-device-input',
                    '--data-level-variant', variant]
    SAVE(folder/'command.json', command)
    run_logged(command, folder/'run.log')
    record = read(folder/'cudatree.json')
    details = record['details']
    assert record['status'] == 'ok' and details['gpu_trees'] == config['trees'] and details['cpu_trees'] == 0
    assert details['bfs_threshold'] == threshold and details['dfs_splitter'] == variant
    assert details['bootstrap_draws_sha256'] == config['draws_sha256']
    assert not details['dfs_split_calls'] or details['dfs_min_node_samples'] > threshold
    return dict(fit_seconds=record['train_seconds'], split_seconds=details['dfs_split_wall_seconds'],
                split_calls=details['dfs_split_calls'])


def outputs(output, rows, config):
    path = output/'comparison.csv'
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=('method', 'threshold', 'fit_seconds', 'split_seconds',
                                         'split_calls', 'fit_scope'), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    render(output, rows, config)


def render(output, rows, config):
    os.environ.setdefault('MPLCONFIGDIR', str(output/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plots = (
        ('01_forest_all', RANGER+CUDATREE, 'fit_seconds', 'Forest training time'),
        ('01_forest_ranger', RANGER, 'fit_seconds', 'Ranger forest growth'),
        ('01_forest_cudatree', CUDATREE, 'fit_seconds', 'CudaTree forest fit'),
        ('02_split_all', RANGER+CUDATREE, 'split_seconds', 'Split search above the threshold'),
        ('02_split_without_native_ranger', RANGER[1:]+CUDATREE, 'split_seconds', 'Split search above the threshold'),
    )
    thresholds = config['thresholds']
    by_key = {(row['method'], int(row['threshold'])): row for row in rows}
    for filename, methods, field, title in plots:
        fig, ax = plt.subplots(figsize=(12, 5))
        for method in methods:
            label, color = LABELS[method]
            values = [float(by_key[method, n][field]) for n in thresholds]
            style = dict(linestyle='--', linewidth=2, marker='o', markerfacecolor='white') if '_' in method else {}
            ax.plot(range(len(thresholds)), values, color=color, label=label, **style)
        ax.set(xticks=range(len(thresholds)), xticklabels=[f'{n:,}' for n in thresholds], ylim=(0, None),
               xlabel='Threshold (node samples, categorical spacing)', ylabel='Wall time (seconds)',
               title=f'Covertype · {title}')
        ax.grid(axis='y', alpha=.22)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=2 if len(methods) > 3 else 1)
        note = ('Ranger: Forest::grow. CudaTree: fit including initialization.'
                if field == 'fit_seconds' else 'Cumulative split search for nodes with samples > threshold.')
        fig.text(.5, .02, f'{config["trees"]} trees · mtry = 7 · {note}', ha='center', fontsize=9)
        fig.tight_layout(rect=(0, .065, 1, 1))
        fig.savefig(output/f'{filename}.png', dpi=170)
        plt.close(fig)


def measure(args, output):
    build = args.build.resolve()
    builds = {RANGER[0]: build/'ranger-original/pp_ranger_cli', RANGER[1]: build/'ranger-original/pp_ranger_cli',
              RANGER[2]: build/'ranger-optimized/pp_ranger_cli',
              CUDATREE[1]: build/'cudatree-original/libcudatree_data_level.so',
              CUDATREE[2]: build/'cudatree-optimized/libcudatree_data_level.so'}
    builds = {name: str(path.resolve(strict=True)) for name, path in builds.items()}
    device = subprocess.check_output([str(args.cudatree_python.absolute()), '-c',
        'import pycuda.autoinit as c; assert c.cuda.Device.count() == 1; print(c.device.name(), c.device.pci_bus_id())'],
        text=True).strip()
    data = ROOT/'data/table1/covertype/rows_581012.csv'
    data_sha = gpu.sha(data)
    assert data_sha == read(data.with_suffix('.json'))['csv_sha256']
    config = dict(device=device, csv=str(data), data_sha256=data_sha, samples=581012,
        thresholds=sorted(set(args.thresholds)), trees=args.trees, mtry=7, seed=42,
        cudatree_python=str(args.cudatree_python.absolute()), builds=builds,
        binary_sha256={key: gpu.sha(Path(path)) for key, path in builds.items()},
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'))
    manifest = output/'manifest.json'
    if manifest.exists():
        previous = read(manifest)
        assert all(previous[key] == value for key, value in config.items()), 'Resume configuration changed'
    numpy_dir = output/'numpy'
    numpy_dir.mkdir(exist_ok=True)
    if not all((numpy_dir/name).is_file() for name in ('x.npy', 'y.npy')):
        raw = np.loadtxt(data, delimiter=',', skiprows=1, dtype=np.float32)
        assert raw.shape == (581012, 55)
        np.save(numpy_dir/'x.npy', np.ascontiguousarray(raw[:, :-1]))
        np.save(numpy_dir/'y.npy', np.unique(raw[:, -1], return_inverse=True)[1].astype(np.int32))
    config['numpy_sha256'] = {name: gpu.sha(numpy_dir/name) for name in ('x.npy', 'y.npy')}
    config['draws_sha256'] = prepare_draws(output/'draws', config)
    if manifest.exists():
        assert read(manifest) == config, 'Prepared data or bootstrap draws changed'
    SAVE(manifest, config)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    def setting(method, threshold):
        folder = output/(method if threshold is None else f'{method}_{threshold}')
        folder.mkdir(exist_ok=True)
        path = folder/'record.json'
        if path.exists():
            return read(path)
        result = (measure_ranger(method, threshold, config, folder) if method in RANGER
                  else measure_cudatree(method, threshold, config, folder, output))
        SAVE(path, result)
        (folder/'model.forest').unlink(missing_ok=True)
        return result

    baseline = setting('ranger', None)
    with (output/'ranger/native_splits.csv').open(newline='') as handle:
        times = [(int(row['node_samples']), float(row['split_wall_ms'])/1000) for row in csv.DictReader(handle)]
    rows = []
    for i, threshold in enumerate(config['thresholds']):
        eligible = [seconds for count, seconds in times if count > threshold]
        settings = dict(ranger=dict(baseline, split_seconds=math.fsum(eligible), split_calls=len(eligible)))
        methods = RANGER[1:]+CUDATREE
        for method in (methods if i % 2 == 0 else methods[::-1]):
            record = setting(method, threshold)
            if method in RANGER:
                for key in ('model_sha256', 'confusion_sha256', 'split_calls'):
                    assert record[key] == settings['ranger'][key], (method, threshold, key)
            settings[method] = record
        for method, record in settings.items():
            assert 0 <= record['split_seconds'] <= record['fit_seconds']
            rows.append(dict(method=method, threshold=threshold,
                **{key: record[key] for key in ('fit_seconds', 'split_seconds', 'split_calls')},
                fit_scope='Forest::grow' if method in RANGER else 'fit including initialization'))
    outputs(output, rows, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build', type=Path, default=ROOT/'build/data-level-team')
    parser.add_argument('--cudatree-python', type=Path, default=ROOT/'experiments/data_level/cudatree/env/bin/python')
    parser.add_argument('--trees', type=gpu.positive, default=100)
    parser.add_argument('--thresholds', type=gpu.positive, nargs='+', default=THRESHOLDS)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.plot_only:
        with (output/'comparison.csv').open(newline='') as handle:
            render(output, list(csv.DictReader(handle)), read(output/'manifest.json'))
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        measure(args, output)


if __name__ == '__main__':
    main()
