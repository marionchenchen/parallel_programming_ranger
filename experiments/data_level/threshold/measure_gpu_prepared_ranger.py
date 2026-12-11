"""Measure original and four-opt ranger with GPU-resident child sample IDs."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess

from compare_hybrid_four import ROOT, SAVE, THRESHOLDS, gpu, read, sweep


METHODS = ('original_data_level_gpu_prep', 'four_optimizations_gpu_prep')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--four', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    binaries = dict(zip(METHODS, [args.original.resolve(strict=True), args.four.resolve(strict=True)]))
    config = read(source/'manifest.json')
    for key in ('cuda_device_order', 'cuda_visible_devices'):
        assert os.environ.get(key.upper()) == config[key]
    device = subprocess.check_output([config['cudatree_python'], '-c',
        'import pycuda.autoinit as cuda; print(cuda.device.name(), cuda.device.pci_bus_id())'], text=True).strip()
    assert device == (source/'cudatree_preflight.txt').read_text().splitlines()[0]
    data = Path(config['data'])
    assert gpu.sha(data) == config['data_sha256']
    manifest = dict(source_manifest_sha256=gpu.sha(source/'manifest.json'), device=device,
        thresholds=THRESHOLDS, data_sha256=config['data_sha256'], trees=config['trees'],
        mtry=config['mtry'], seed=config['seed'], cpu_workers=1, traversal='dfs', bootstrap=True,
        builds={method: dict(binary=str(binary), binary_sha256=gpu.sha(binary),
                             gpu_rank_preparation=method == METHODS[1])
                for method, binary in binaries.items()})
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output/'manifest.json'
        if path.exists():
            assert read(path) == manifest, 'Resume configuration changed'
        SAVE(path, manifest)
        os.environ.update(PP_RF_GPU_PREPARE='0', PP_RF_FOUR_OPT_NODE_CACHE='0',
                          PP_RF_SERIAL_NODE_CACHE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        for index, threshold in enumerate(THRESHOLDS, 1):
            reference = read(source/f'four_{threshold:06d}/four.json')
            for method in (METHODS if index % 2 else METHODS[::-1]):
                folder = output/f'{method}_{threshold:06d}'
                record_path = folder/f'{method}.json'
                record = read(record_path) if record_path.exists() else None
                if not record or record['status'] != 'passed':
                    if folder.exists():
                        retry = 1
                        while folder.with_name(folder.name + f'_attempt{retry}').exists():
                            retry += 1
                        folder.rename(folder.with_name(folder.name + f'_attempt{retry}'))
                    print(f'START {index}/{len(THRESHOLDS)} {method} {threshold}', flush=True)
                    args = gpu.parser(__doc__).parse_args(['--data', str(data),
                        '--binary', str(binaries[method]), '--output', str(folder),
                        '--trees', str(config['trees']), '--seed', str(config['seed']),
                        '--mtry', str(config['mtry']), '--node-threshold', str(threshold)])
                    record = gpu.train(args, *gpu.prepare(args, method), method)
                sweep.validate(record, threshold, manifest['builds'][method] | {'data_sha256': manifest['data_sha256']})
                metrics, old = record['metrics'], reference['metrics']
                for key in ('model_sha256', 'confusion_sha256'):
                    assert record[key] == reference[key], (method, threshold, key)
                for key in ('cuda_split_calls', 'ranger_split_calls', 'cuda_min_node_samples', 'ranger_max_node_samples'):
                    assert metrics[key] == old[key], (method, threshold, key)
                assert metrics['four_opt_node_cache'] and metrics['sample_id_uploads'] == config['trees']
                assert metrics['sample_id_uploads'] + metrics['four_opt_node_cache_hits'] == metrics['cuda_split_calls']
                (folder/f'{method}.forest').unlink(missing_ok=True)
                print(f'DONE {index}/{len(THRESHOLDS)} {method} {threshold}: '
                      f'grow={metrics["grow_ms"]/1000:.3f}s, split={metrics["split_wall_ms"]/1000:.3f}s', flush=True)
        SAVE(output/'completion.json', dict(status='passed', runs=len(METHODS)*len(THRESHOLDS)))


if __name__ == '__main__':
    main()
