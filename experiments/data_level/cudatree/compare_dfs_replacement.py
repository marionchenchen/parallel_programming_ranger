"""Compare original CudaTree DFS and the four-optimization splitter on shared draws."""

import argparse
import csv
import fcntl
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'threshold'))
from compare_hybrid_four import ROOT, SAVE, THRESHOLDS, gpu, read, validate_gpu


METHODS = ('cudatree_unique_control', 'cudatree_data_level')
DEVICE_METHOD = 'cudatree_data_level_device'


def prepare_draws(folder, config):
    folder.mkdir(exist_ok=True)
    rng = np.random.RandomState(config['seed'])
    digest = hashlib.sha256()
    for tree in range(config['trees']):
        path = folder/f'bootstrap_{tree}.u32'
        draws = rng.randint(0, config['samples'], size=config['samples'], dtype=np.uint32).tobytes()
        if path.exists():
            assert path.read_bytes() == draws, f'Bootstrap draws differ: {path}'
        else:
            temporary = path.with_suffix('.tmp')
            temporary.write_bytes(draws)
            temporary.replace(path)
        digest.update(draws)
    return digest.hexdigest()


def run(source, output, library, max_new_runs, device_input=False, draws_from=None):
    config = read(source/'manifest.json')
    for key in ('cuda_device_order', 'cuda_visible_devices'):
        assert config[key] == os.environ.get(key.upper()), f'Use the original setting for {key}'
    device = subprocess.check_output([config['cudatree_python'], '-c',
        'import pycuda.autoinit as cuda; print(cuda.device.name(), cuda.device.pci_bus_id())'], text=True).strip()
    assert device == (source/'cudatree_preflight.txt').read_text().splitlines()[0]
    numpy_data = ROOT/'experiments/data_level/cudatree/data'
    for name in ('x', 'y'):
        assert gpu.sha(numpy_data/f'{name}.npy') == config[f'numpy_{name}_sha256']
    draws = draws_from or output/'draws'
    draws_sha = prepare_draws(draws, config)
    manifest = dict(device=device, bootstrap_mode='unique', shared_bootstrap_draws_sha256=draws_sha,
        thresholds=THRESHOLDS, trees=config['trees'], samples=config['samples'], features=config['features'],
        mtry=config['mtry'], seed=config['seed'], source_manifest_sha256=gpu.sha(source/'manifest.json'),
        cuda_device_order=config['cuda_device_order'], cuda_visible_devices=config['cuda_visible_devices'],
        numpy_x_sha256=config['numpy_x_sha256'], numpy_y_sha256=config['numpy_y_sha256'],
        data_level_library=str(library), library_sha256=gpu.sha(library))
    if device_input:
        manifest.update(data_level_device_input=True, bootstrap_draws_dir=str(draws))
    path = output/'manifest.json'
    if path.exists():
        assert read(path) == manifest, 'Resume configuration changed'
    SAVE(path, manifest)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               NUMEXPR_NUM_THREADS='1')
    new_runs = 0
    rows = []
    for index, threshold in enumerate(THRESHOLDS):
        settings = (DEVICE_METHOD,) if device_input else (METHODS if index % 2 == 0 else METHODS[::-1])
        for method in settings:
            folder = output/f'{method}_{threshold:06d}'
            record_path = folder/'cudatree.json'
            if not record_path.exists():
                if max_new_runs and new_runs >= max_new_runs:
                    return
                folder.mkdir()
                command = [config['cudatree_python'], '-u', str(ROOT/'experiments/data_level/cudatree/benchmark_worker.py'),
                           '--method', 'gpu', '--bootstrap-mode', 'unique', '--bootstrap-draws-dir', str(draws),
                           '--rows', str(config['samples']), '--trees', str(config['trees']), '--threads', '1',
                           '--mtry', str(config['mtry']), '--seed', str(config['seed']), '--bfs-threshold', str(threshold),
                           '--time-dfs-splits', '--data-dir', str(numpy_data), '--output', str(record_path)]
                if method != 'cudatree_unique_control':
                    command.extend(['--data-level-library', str(library)])
                if device_input:
                    command.append('--data-level-device-input')
                SAVE(folder/'command.json', command)
                print(f'START {index+1}/{len(THRESHOLDS)} {method} threshold={threshold}', flush=True)
                with (folder/'cudatree.log').open('w') as log:
                    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                new_runs += 1
            record = read(record_path)
            validate_gpu(record, threshold)
            details = record['details']
            assert details['bootstrap_mode'] == 'unique' and details['bootstrap_draws_sha256'] == draws_sha
            assert details['dfs_splitter'] == ('cudatree' if method == 'cudatree_unique_control' else 'four_optimizations')
            assert details.get('data_level_device_input', False) == device_input
            seconds, calls = details['dfs_split_wall_seconds'], details['dfs_split_calls']
            assert math.isfinite(seconds) and 0 <= seconds <= record['train_seconds'] and (seconds > 0) == (calls > 0)
            if calls:
                assert details['dfs_min_node_samples'] > threshold
            else:
                assert details['bootstrap_root_max_samples'] <= threshold
            rows.append(dict(method=method, threshold=threshold, fit_seconds=record['train_seconds'],
                             split_wall_seconds=seconds, split_calls=calls,
                             root_min_samples=details['bootstrap_root_min_samples'],
                             root_max_samples=details['bootstrap_root_max_samples']))
            print(f"DONE {index+1}/{len(THRESHOLDS)} {method} threshold={threshold}: "
                  f"fit={record['train_seconds']:.4f}s, DFS={seconds:.4f}s, calls={calls}", flush=True)
    rows.sort(key=lambda row: (row['threshold'], row['method'] != METHODS[0]))
    with (output/'paired_comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    SAVE(output/'completion.json', dict(status='passed', measured_fits=len(rows), shared_bootstrap_draws_sha256=draws_sha))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Completed same-device CudaTree sweep')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--library', type=Path)
    parser.add_argument('--max-new-runs', type=gpu.positive)
    parser.add_argument('--device-input', action='store_true', help='Measure only the GPU-direct replacement')
    parser.add_argument('--draws-from', type=Path, help='Reuse an existing directory of bootstrap draws')
    args = parser.parse_args()
    output = args.output.resolve()
    build = 'cudatree-data-level-device' if args.device_input else 'cudatree-data-level-bridge'
    library = args.library or ROOT/'build'/build/'libcudatree_data_level.so'
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.source.resolve(), output, library.resolve(), args.max_new_runs, args.device_input,
            args.draws_from.resolve() if args.draws_from else None)


if __name__ == '__main__':
    main()
