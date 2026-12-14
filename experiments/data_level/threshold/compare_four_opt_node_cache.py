"""Compare per-node uploads and resident IDs in the same four-opt ranger build."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'cpp_version/data_level/scripts'))
import gpu_common as gpu
from sweep_data_level_threshold import save_json, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--thresholds', nargs='+', type=gpu.positive, default=[5000, 37390])
    parser.add_argument('--pairs', type=gpu.positive, default=2)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    output = args.output.resolve()
    data = gpu.ROOT / 'data/table1/covertype/rows_581012.csv'
    data_sha = gpu.sha(data)
    assert data_sha == json.loads(data.with_suffix('.json').read_text())['csv_sha256']
    gpu_selection = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not gpu_selection.startswith('GPU-') or ',' in gpu_selection:
        parser.error('select a single GPU UUID via CUDA_VISIBLE_DEVICES')
    device = subprocess.check_output(['nvidia-smi', '-i', gpu_selection,
        '--query-gpu=name,pci.bus_id', '--format=csv,noheader'], text=True).strip()
    cpu = next(line.partition(':')[2].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
               if line.startswith('model name'))
    config = dict(binary=str(binary), binary_sha256=gpu.sha(binary), data=str(data),
                  data_sha256=data_sha, cpu=cpu, device=device, thresholds=args.thresholds,
                  cuda_visible_devices=gpu_selection, cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
                  trees=100, mtry=7, seed=42, cpu_workers=1, traversal='dfs', bootstrap=True,
                  pairs=args.pairs, order='upload first in odd pairs; resident first in even pairs',
                  warmup_runs=0)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / 'manifest.json', config)
    os.environ.update(PP_RF_GPU_PREPARE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    reference = None
    rows = []
    for threshold in args.thresholds:
        for pair in range(1, args.pairs + 1):
            order = ('upload', 'resident') if pair % 2 else ('resident', 'upload')
            signatures = {}
            for order_index, mode in enumerate(order, 1):
                os.environ['PP_RF_FOUR_OPT_NODE_CACHE'] = str(int(mode == 'resident'))
                folder = output / f'{threshold:06d}_pair{pair}_{mode}'
                cli_args = gpu.parser(__doc__).parse_args(['--binary', str(binary), '--data', str(data),
                    '--output', str(folder), '--node-threshold', str(threshold), '--trees', '100', '--mtry', '7'])
                record = gpu.train(cli_args, *gpu.prepare(cli_args, 'four_opt_node_cache'), mode)
                validate(record, threshold, config)
                metrics = record['metrics']
                uploads = metrics['sample_id_uploads']
                hits = metrics['four_opt_node_cache_hits']
                assert metrics['four_opt_node_cache'] == (mode == 'resident')
                assert uploads + hits == metrics['cuda_split_calls']
                if mode == 'resident':
                    assert uploads == 100 and hits > 0
                else:
                    assert hits == 0
                hashes = (record['model_sha256'], record['confusion_sha256'])
                if reference is None:
                    reference = hashes
                assert hashes == reference, f'Forest or OOB output changed at {folder}'
                signatures[mode] = (metrics['cuda_split_calls'], metrics['ranger_split_calls'],
                                    metrics['cuda_min_node_samples'], metrics['ranger_max_node_samples'])
                row = dict(threshold=threshold, pair=pair, order=order_index, mode=mode,
                    grow_seconds=metrics['grow_ms']/1000, pipeline_seconds=metrics['four_opt_pipeline_ms']/1000,
                    partition_seconds=metrics['four_opt_partition_ms']/1000,
                    sample_id_uploads=uploads, sample_id_upload_bytes=metrics['sample_id_upload_bytes'],
                    node_cache_hits=hits, cuda_split_calls=metrics['cuda_split_calls'],
                    ranger_split_calls=metrics['ranger_split_calls'], oob_error=record['oob_error'])
                rows.append(row)
                with (output / 'comparison.csv').open('w', newline='') as report:
                    writer = csv.DictWriter(report, fieldnames=row.keys())
                    writer.writeheader()
                    writer.writerows(rows)
                (folder / f'{mode}.forest').unlink()
                print(f'DONE {threshold} pair {pair} {mode}: grow={row["grow_seconds"]:.3f}s, '
                      f'pipeline={row["pipeline_seconds"]:.3f}s, uploads={uploads}, hits={hits}', flush=True)
            assert signatures['upload'] == signatures['resident']
    save_json(output / 'completion.json', dict(status='passed', runs=len(rows),
              model_sha256=reference[0], confusion_sha256=reference[1]))


if __name__ == '__main__':
    main()
