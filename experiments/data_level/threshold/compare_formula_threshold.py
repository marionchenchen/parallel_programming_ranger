"""Measure one Covertype forest per method using the formula-based threshold."""

import argparse
import csv
import math
import os
from decimal import Decimal
from pathlib import Path
import subprocess

import benchmark_data_level_threshold as benchmark
from compare_hybrid_four import read, SAVE, validate_gpu
from extend_same_machine_sweep import render_cudatree_pair


ROOT = benchmark.ROOT
DATA_LEVEL = ROOT / 'experiments/data_level'
GPU_PREP_METHOD = 'cudatree_data_level_gpu_prep'
PLOT_METHODS = {
    'cudatree_gpu': ('CudaTree\nGPU-only', '#7554a3'),
    'ranger': ('Native ranger\nCPU', '#637186'),
    'four_optimizations': ('Data-level + ranger\nFour optimizations', '#dc842b'),
    'original_data_level': ('Data-level + ranger\nNo optimizations', '#168a84'),
    GPU_PREP_METHOD: ('CudaTree + four optimizations\nGPU ranks and direct DFS', '#385b9b'),
}


def render(output, rows, threshold, split_only=False):
    os.environ.setdefault('MPLCONFIGDIR', str(output / 'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 5.5))
    seconds = [float(row['seconds']) for row in rows]
    labels, colors = zip(*(PLOT_METHODS[row['method']] for row in rows))
    bars = ax.bar(labels, seconds, color=colors, width=.58)
    annotations = [f'{value:.2f} s\n{int(row["split_calls"]):,} splits' if split_only else f'{value:.2f} s'
                   for value, row in zip(seconds, rows)]
    ax.bar_label(bars, labels=annotations, padding=5, fontsize=10)
    ax.set_ylim(0, max(seconds) * (1.21 if split_only else 1.16))
    ax.set_ylabel('Cumulative split-search time (seconds)' if split_only else 'Measured time (seconds)')
    title = (f'Split search on nodes with > {threshold:,} samples' if split_only
             else f'Forest training · Formula threshold {threshold:,}')
    ax.set_title(f'Covertype · {title}\n100 trees · mtry = 7 · one run per method', pad=15)
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    note = ('Cumulative search time excludes dataset initialization and partitioning.'
            if split_only else 'CudaTree: fit including initialization/upload. Ranger and data-level: forest grow.')
    fig.text(.5, .025, note, ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    for extension in ('png', 'svg', 'pdf'):
        stem = 'split-time-above-threshold' if split_only else 'formula_threshold_comparison'
        fig.savefig(output / f'{stem}.{extension}', dpi=180)
    plt.close(fig)


def render_formula_cudatree(output, fit_rows, split_rows, threshold):
    import matplotlib.pyplot as plt

    methods = ('cudatree_gpu', GPU_PREP_METHOD)
    fits = {row['method']: row for row in fit_rows}
    splits = {row['method']: row for row in split_rows}
    render_cudatree_pair(output/f'cudatree_{threshold}_comparison.png', threshold,
        [float(fits[method]['seconds']) for method in methods],
        [float(splits[method]['seconds']) for method in methods],
        [int(splits[method]['split_calls']) for method in methods],
        'RTX 2080 Ti · 100 trees · original CudaTree fit and DFS timings are from separate runs', plt)


def add_gpu_prepared(args):
    source, output = args.source_summary.resolve(), args.output.resolve()
    library = args.gpu_prepared_library.resolve(strict=True)
    python = str(args.cudatree_python.absolute())
    manifest = read(source/'manifest.json')
    completion = read(source/'completion.json')
    threshold = manifest['threshold']
    assert completion['status'] == 'passed' and completion['threshold'] == threshold
    data = DATA_LEVEL/'cudatree/data'
    for name in ('x', 'y'):
        assert benchmark.sha(data/f'{name}.npy') == manifest[f'numpy_{name}_sha256']
    for key in ('cuda_device_order', 'cuda_visible_devices'):
        assert os.environ.get(key.upper()) == manifest[key], f'Use the original {key}'
    device = subprocess.check_output([python, '-c',
        'import pycuda.autoinit as c; print(c.device.name(), c.device.pci_bus_id())'], text=True).strip()
    assert device == 'NVIDIA GeForce RTX 2080 Ti 0000:18:00.0', device
    config = dict(device=device, library=str(library), library_sha256=benchmark.sha(library),
                  bootstrap_mode='unique', data_level_device_input=True,
                  gpu_rank_preparation=True, timed_dfs_splits=True)
    # Retain the original rows when reproducing from the published five-method snapshot.
    inputs = {}
    for name in ('comparison.csv', 'split-time-above-threshold.csv'):
        with (source/name).open(newline='') as handle:
            inputs[name] = [row for row in csv.DictReader(handle) if row['method'] != GPU_PREP_METHOD]
        assert set(row['method'] for row in inputs[name]) == set(PLOT_METHODS) - {GPU_PREP_METHOD}
    output.mkdir(parents=True, exist_ok=False)
    result_path = output/'cudatree_gpu_prepared.json'
    command = [python, '-u', str(DATA_LEVEL/'cudatree/benchmark_worker.py'), '--method', 'gpu',
               '--rows', str(manifest['samples']), '--trees', str(manifest['trees']),
               '--mtry', str(manifest['mtry']), '--seed', str(manifest['seed']), '--threads', '1',
               '--bfs-threshold', str(threshold), '--bootstrap-mode', 'unique',
               '--data-dir', str(data), '--data-level-library', str(library), '--data-level-device-input',
               '--time-dfs-splits', '--output', str(result_path)]
    config['command'] = command
    SAVE(output/'manifest.json', dict(manifest, cudatree_gpu_preparation=config))
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    print(f'START {GPU_PREP_METHOD}, threshold={threshold}', flush=True)
    with (output/'cudatree_gpu_prepared.log').open('w') as log:
        subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    record = read(result_path)
    validate_gpu(record, threshold)
    details = record['details']
    assert details['bootstrap_mode'] == 'unique' and details['data_level_device_input']
    assert details['dfs_splitter'] == 'four_optimizations'
    seconds, calls = details['dfs_split_wall_seconds'], details['dfs_split_calls']
    assert math.isfinite(seconds) and 0 < seconds <= record['train_seconds']
    assert calls > 0 and details['dfs_min_node_samples'] > threshold
    inputs['comparison.csv'].append(dict(method=GPU_PREP_METHOD, threshold=threshold,
        seconds=record['train_seconds'], timing_scope='fit including GPU ranks and initialization/upload',
        gpu_split_calls='', ranger_split_calls=''))
    inputs['split-time-above-threshold.csv'].append(dict(method=GPU_PREP_METHOD,
        min_samples_exclusive=threshold, split_calls=calls, seconds=seconds, measurement='instrumented GPU-prepared run',
        timing_scope='GPU-direct DFS split search including child impurity; excludes GPU partition'))
    for name, rows in inputs.items():
        with (output/name).open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        render(output, rows, threshold, split_only=name == 'split-time-above-threshold.csv')
    render_formula_cudatree(output, inputs['comparison.csv'], inputs['split-time-above-threshold.csv'], threshold)
    SAVE(output/'completion.json', dict(completion, runs=len(inputs['comparison.csv']),
        cudatree_gpu_preparation=dict(fit_seconds=record['train_seconds'], dfs_split_wall_seconds=seconds,
            dfs_split_calls=calls, dfs_min_node_samples=details['dfs_min_node_samples'],
            training_probe_accuracy=details['training_probe_accuracy'])))
    print(f'COMPLETE {GPU_PREP_METHOD}: fit={record["train_seconds"]:.3f}s, DFS={seconds:.3f}s, calls={calls}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cudatree-python', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--add-original', action='store_true',
                        help='Measure the original backend and update a completed three-method run')
    parser.add_argument('--gpu-prepared-library', type=Path,
                        help='Add a CudaTree GPU-rank and direct DFS run using this bridge build')
    parser.add_argument('--source-summary', type=Path, default=DATA_LEVEL/'summaries/covertype-formula-threshold')
    args = parser.parse_args()
    if args.gpu_prepared_library:
        if args.add_original or args.cudatree_python is None:
            parser.error('--gpu-prepared-library requires --cudatree-python and a separate output directory')
        add_gpu_prepared(args)
        return
    if not args.add_original and args.cudatree_python is None:
        parser.error('--cudatree-python is required for a new run')
    output = args.output.resolve()
    data = ROOT / 'data/table1/covertype/rows_581012.csv'
    numpy_data = DATA_LEVEL / 'cudatree/data'
    binary = ROOT / 'build/data-level-four/pp_ranger_cli'
    original_binary = ROOT / 'build/data-level-original/pp_ranger_cli'
    original_sha = benchmark.sha(original_binary)
    four_sha = benchmark.sha(binary)
    assert original_sha != four_sha, 'The original and four-optimization builds must be distinct'
    classes, samples, mtry, trees, seed = 7, 581012, 7, 100, 42
    formula = '3702 + 1.58*c + 0.0577*n + 21.84*f'
    value = 3702 + Decimal('1.58')*classes + Decimal('0.0577')*samples + Decimal('21.84')*mtry
    threshold = int(value)
    inputs = dict(data_sha256=benchmark.sha(data), numpy_x_sha256=benchmark.sha(numpy_data/'x.npy'),
                  numpy_y_sha256=benchmark.sha(numpy_data/'y.npy'))
    reference = read(DATA_LEVEL / 'summaries/covertype-gpu-only/manifest.json')
    assert all(reference[key] == digest for key, digest in inputs.items()), 'Covertype inputs changed'
    os.environ.update(PP_RF_GPU_PREPARE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    if args.add_original:
        manifest = read(output/'manifest.json')
        assert read(output/'completion.json')['status'] == 'passed'
        assert manifest['threshold'] == threshold and manifest['binary_sha256'] == four_sha
        assert all(manifest[key] == digest for key, digest in inputs.items())
        assert manifest['cuda_device_order'] == os.environ.get('CUDA_DEVICE_ORDER')
        assert manifest['cuda_visible_devices'] == os.environ.get('CUDA_VISIBLE_DEVICES')
        assert manifest.get('original_binary_sha256', original_sha) == original_sha
    else:
        output.mkdir(parents=True)
        manifest = run_first_three(output, args.cudatree_python, data, numpy_data, binary, four_sha, inputs,
                                   formula, value, threshold, classes, samples, mtry, trees, seed)
    gpu = read(output/'cudatree.json')
    validate_gpu(gpu, threshold)
    ranger = read(output/'ranger.json')
    four = read(output/'four.json')
    assert ranger['backend'] == 'ranger' and four['backend'] == 'cuda'
    assert four['threshold'] == threshold and ranger['threshold'] is None
    original_path = output/'original.json'
    if original_path.exists():
        original = read(original_path)
        assert original['status'] == 'passed', f'Inspect incomplete attempt: {original_path}'
    else:
        print(f'START original data-level, threshold={threshold}', flush=True)
        original = benchmark.run(original_binary, data, output, 'original', threshold, trees, mtry, seed)
    assert original['backend'] == 'cuda' and original['threshold'] == threshold
    assert ranger['model_sha256'] == four['model_sha256'] == original['model_sha256']
    for record in (ranger, four, original):
        assert record['status'] == 'passed'
        assert record['metrics']['trees_completed'] == trees and record['metrics']['workers_used'] == 1
    for key in ('cuda_split_calls', 'ranger_split_calls', 'cuda_min_node_samples', 'ranger_max_node_samples'):
        assert four['metrics'][key] == original['metrics'][key]
    rows = [dict(method='cudatree_gpu', threshold=threshold, seconds=gpu['train_seconds'],
                 timing_scope='fit including initialization/upload', gpu_split_calls='', ranger_split_calls='')]
    for method, record in (('ranger', ranger), ('four_optimizations', four), ('original_data_level', original)):
        metrics = record['metrics']
        rows.append(dict(method=method, threshold=record['threshold'], seconds=record['grow_seconds'],
                         timing_scope='Forest::grow', gpu_split_calls=metrics['cuda_split_calls'],
                         ranger_split_calls=metrics['ranger_split_calls']))
    with (output/'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    render(output, rows, threshold)
    manifest.update(original_binary_sha256=original_sha, original_binary=str(original_binary),
                    original_command=original['command'], original_gpu_optimizations=[])
    SAVE(output/'manifest.json', manifest)
    SAVE(output/'completion.json', dict(status='passed', runs=len(rows), threshold=threshold,
         matching_ranger_model_sha256=four['model_sha256'], gpu_trees=gpu['details']['gpu_trees'],
         cpu_trees=gpu['details']['cpu_trees'], cuda_min_node_samples=four['metrics']['cuda_min_node_samples'],
         ranger_max_node_samples=four['metrics']['ranger_max_node_samples'], matched_data_level_routing=True))
    print(f'COMPLETE: {output / "comparison.csv"}', flush=True)


def run_first_three(output, cudatree_python, data, numpy_data, binary, binary_sha, inputs,
                    formula, value, threshold, classes, samples, mtry, trees, seed):
    with (output / 'hardware.csv').open('w') as log:
        subprocess.run(['nvidia-smi', '--query-gpu=index,name,pci.bus_id,driver_version',
                        '--format=csv'], check=True, stdout=log)
    command = [str(cudatree_python.absolute()), '-u', str(DATA_LEVEL/'cudatree/benchmark_worker.py'),
               '--method', 'gpu', '--rows', str(samples), '--trees', str(trees), '--mtry', str(mtry),
               '--threads', '1', '--seed', str(seed), '--bfs-threshold', str(threshold),
               '--data-dir', str(numpy_data), '--output', str(output/'cudatree.json')]
    manifest = dict(formula=formula, formula_value=str(value), threshold=threshold,
         classes=classes, samples=samples, mtry=mtry, trees=trees, seed=seed, bootstrap=True,
         cpu_workers=1, cudatree_warmup_trees=1, runs_per_method=1, binary_sha256=binary_sha,
         cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
         cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), cudatree_command=command, **inputs)
    SAVE(output/'manifest.json', manifest)
    print(f'START CudaTree GPU-only, threshold={threshold}', flush=True)
    with (output/'cudatree.log').open('w') as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    validate_gpu(read(output/'cudatree.json'), threshold)
    print('START native ranger', flush=True)
    benchmark.run(binary, data, output, 'ranger', None, trees, mtry, seed)
    print(f'START four optimizations, threshold={threshold}', flush=True)
    benchmark.run(binary, data, output, 'four', threshold, trees, mtry, seed)
    return manifest


if __name__ == '__main__':
    main()
