"""Measure one Covertype forest per method using the formula-based threshold."""

import argparse
import csv
import os
from decimal import Decimal
from pathlib import Path
import subprocess

import benchmark_data_level_threshold as benchmark
from compare_hybrid_four import read, SAVE, validate_gpu


ROOT = benchmark.ROOT
DATA_LEVEL = ROOT / 'experiments/data_level'
LABELS = ('CudaTree\nGPU-only', 'Native ranger\nCPU', 'Data-level + ranger\nFour optimizations',
          'Data-level + ranger\nNo optimizations')


def render(output, rows, threshold):
    os.environ.setdefault('MPLCONFIGDIR', str(output / 'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5.5))
    seconds = [row['seconds'] for row in rows]
    bars = ax.bar(LABELS, seconds, color=['#7554a3', '#637186', '#dc842b', '#168a84'], width=.58)
    ax.bar_label(bars, labels=[f'{value:.2f} s' for value in seconds], padding=5, fontsize=11)
    ax.set_ylim(0, max(seconds) * 1.16)
    ax.set_ylabel('Measured time (seconds)')
    ax.set_title(f'Covertype forest training · Formula threshold {threshold:,}\n'
                 '100 trees · mtry = 7 · one run per method', pad=15)
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(.5, .025, 'CudaTree: fit including initialization/upload. Ranger and data-level: forest grow.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, 1))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'formula_threshold_comparison.{extension}', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cudatree-python', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--add-original', action='store_true',
                        help='Measure the original backend and update a completed three-method run')
    args = parser.parse_args()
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
