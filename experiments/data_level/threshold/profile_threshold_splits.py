"""Profile native ranger and GPU CudaTree split searches above the sweep thresholds."""

import argparse
import csv
import fcntl
import math
import os
from pathlib import Path
import subprocess

from compare_hybrid_four import ROOT, SAVE, THRESHOLDS, gpu, read, validate_gpu


def profile_cudatree(source, output, config, max_new_runs, bootstrap_mode):
    for key in ('cuda_device_order', 'cuda_visible_devices'):
        assert os.environ.get(key.upper()) == config[key], f'Use the original device selection: {key}'
    device = subprocess.check_output([config['cudatree_python'], '-c',
        'import pycuda.autoinit as cuda; print(cuda.device.name(), cuda.device.pci_bus_id())'], text=True).strip()
    assert device == (source/'cudatree_preflight.txt').read_text().splitlines()[0]
    numpy_data = ROOT/'experiments/data_level/cudatree/data'
    for name in ('x', 'y'):
        assert gpu.sha(numpy_data/f'{name}.npy') == config[f'numpy_{name}_sha256']
    manifest_path = output/'cudatree_manifest.json'
    manifest = dict(bootstrap_mode=bootstrap_mode, device=device, thresholds=THRESHOLDS,
                    source_manifest_sha256=gpu.sha(source/'manifest.json'), dfs_split_timing=True,
                    **{key: config[key] for key in ('samples', 'features', 'trees', 'mtry', 'seed',
                                                   'numpy_x_sha256', 'numpy_y_sha256', 'cuda_device_order',
                                                   'cuda_visible_devices')})
    if manifest_path.exists():
        assert read(manifest_path) == manifest, 'CudaTree profile configuration changed'
    for path in output.glob('cudatree_*/cudatree.json'):
        assert read(path)['details'].get('bootstrap_mode', 'unique') == bootstrap_mode
    SAVE(manifest_path, manifest)
    new_runs = 0
    for threshold in THRESHOLDS:
        original = read(source/f'gpu_{threshold:06d}/gpu.json')
        validate_gpu(original, threshold)
        folder = output/f'cudatree_{threshold:06d}'
        path = folder/'cudatree.json'
        if not path.exists():
            if max_new_runs and new_runs >= max_new_runs:
                return
            print(f'START CudaTree threshold={threshold}, bootstrap={bootstrap_mode}', flush=True)
            folder.mkdir()
            command = [config['cudatree_python'], '-u',
                       str(ROOT/'experiments/data_level/cudatree/benchmark_worker.py'),
                       '--method', 'gpu', '--rows', str(config['samples']), '--trees', str(config['trees']),
                       '--mtry', str(config['mtry']), '--threads', '1', '--seed', str(config['seed']),
                       '--bfs-threshold', str(threshold), '--time-dfs-splits', '--bootstrap-mode', bootstrap_mode,
                       '--data-dir', str(numpy_data), '--output', str(path)]
            SAVE(folder/'command.json', command)
            with (folder/'cudatree.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            new_runs += 1
        record = read(path)
        validate_gpu(record, threshold)
        details = record['details']
        seconds, calls = details['dfs_split_wall_seconds'], details['dfs_split_calls']
        assert math.isfinite(seconds) and 0 <= seconds <= record['train_seconds']
        assert (seconds > 0) == (calls > 0)
        if calls:
            assert details['dfs_min_node_samples'] > threshold
        else:
            assert details['dfs_min_node_samples'] is None
        print(f"DONE CudaTree threshold={threshold}: fit {record['train_seconds']:.6f}s, "
              f'DFS {seconds:.6f}s, {calls} split calls', flush=True)


def profile_ranger(source, output, config, binary):
    record_path = output/'ranger.json'
    if record_path.exists():
        assert read(record_path)['binary_sha256'] == gpu.sha(binary)
        return
    assert gpu.sha(Path(config['data'])) == config['data_sha256']
    reference = read(source/'ranger_reference/ranger.json')
    command = reference['command'].copy()
    command[0] = str(binary)
    command[command.index('--outprefix')+1] = str(output/'ranger')
    trace = output/'ranger_native_splits.csv'
    env = dict(os.environ, PP_RF_BACKEND='ranger', PP_RF_TRAVERSAL='dfs', PP_RF_PROFILE='0',
               PP_RF_PROGRESS='1', PP_RF_CUDA_THRESHOLD='0', PP_RF_NATIVE_SPLIT_CSV=str(trace),
               PP_RF_NATIVE_SPLIT_MIN_SAMPLES=str(THRESHOLDS[0]))
    print('START native ranger per-node split timing', flush=True)
    with (output/'ranger.log').open('w') as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    model_sha = gpu.sha(output/'ranger.forest')
    assert model_sha == reference['model_sha256']
    assert gpu.sha(output/'ranger.confusion') == gpu.sha(source/'ranger_reference/ranger.confusion')
    with trace.open(newline='') as handle:
        measurements = [(int(row['node_samples']), float(row['split_wall_ms'])) for row in csv.DictReader(handle)]
    assert all(samples > THRESHOLDS[0] and math.isfinite(ms) and ms >= 0 for samples, ms in measurements)
    rows = []
    for threshold in THRESHOLDS:
        selected = [ms for samples, ms in measurements if samples > threshold]
        four = read(source/f'four_{threshold:06d}/four.json')
        assert len(selected) == four['metrics']['cuda_split_calls'], f'{threshold}: node count differs'
        rows.append(dict(threshold=threshold, split_calls=len(selected), split_wall_seconds=math.fsum(selected)/1000))
    SAVE(record_path, dict(status='passed', binary_sha256=gpu.sha(binary), model_sha256=model_sha,
                           data_sha256=config['data_sha256'], command=command, timings=rows))
    (output/'ranger.forest').unlink()
    print(f'DONE native ranger: {len(measurements):,} measured split searches', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--method', choices=['cudatree', 'ranger'], default='cudatree')
    parser.add_argument('--ranger-binary', type=Path, default=ROOT/'build/data-level-ranger-profile/pp_ranger_cli')
    parser.add_argument('--max-new-runs', type=gpu.positive)
    parser.add_argument('--bootstrap-mode', choices=['unique', 'with-replacement'], default='unique')
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    config = read(source/'manifest.json')
    assert config['cudatree_method'] == 'gpu' and config['thresholds'] == THRESHOLDS
    output.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.method == 'ranger':
            profile_ranger(source, output, config, args.ranger_binary.resolve())
        else:
            profile_cudatree(source, output, config, args.max_new_runs, args.bootstrap_mode)


if __name__ == '__main__':
    main()
