"""Plot synchronized CudaTree initialization profiles alongside fit and DFS times."""

import argparse
import csv
import math
import os
from pathlib import Path

from compare_hybrid_four import read, validate_gpu
from extend_same_machine_sweep import render_cudatree_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--formula-rerun', type=Path,
                        help='Use original.json and optimized.json here for the 37,390 chart')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(args.output/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = []
    for threshold, stem in ((5000, 'cudatree_5k_comparison'), (37390, 'cudatree_37390_comparison')):
        rerun = args.formula_rerun if threshold == 37390 else None
        pair = []
        for variant in ('original', 'optimized'):
            path = rerun/f'{variant}.json' if rerun else args.source/f'{threshold}_{variant}.json'
            record = read(path)
            validate_gpu(record, threshold)
            details = record['details']
            used_library = variant == 'optimized'
            assert details.get('data_level_device_input', False) == used_library
            assert details['bootstrap_mode'] == 'unique'
            assert details['dfs_min_node_samples'] > threshold
            fit = record['train_seconds']
            init = details['fit_init_seconds']
            extra = details['data_level_init_seconds']
            split = details['dfs_split_wall_seconds']
            assert all(map(math.isfinite, (fit, init, extra, split)))
            assert 0 <= extra <= init and (extra > 0) == used_library
            assert init > 0 and split > 0 and init + split < fit
            pair.append(dict(threshold=threshold, variant=variant, fit_seconds=fit, fit_init_seconds=init,
                             data_level_init_seconds=extra, dfs_split_seconds=split,
                             dfs_split_calls=details['dfs_split_calls'],
                             other_fit_seconds=fit - init - split,
                             bootstrap_draws_sha256=details.get('bootstrap_draws_sha256', '')))
        if threshold == 5000:
            assert pair[0]['bootstrap_draws_sha256']
            assert pair[0]['bootstrap_draws_sha256'] == pair[1]['bootstrap_draws_sha256']
        rows.extend(pair)
        note = ('RTX 2080 Ti · 100 trees · confirmation rerun; initialization is included in fit' if rerun
                else 'RTX 2080 Ti · 100 trees · one profiled run per method; initialization is included in fit')
        render_cudatree_pair(args.output/f'{stem}.png', threshold,
            [row['fit_seconds'] for row in pair], [row['dfs_split_seconds'] for row in pair],
            [row['dfs_split_calls'] for row in pair], note, plt,
            setup=([row['fit_init_seconds'] for row in pair], [row['data_level_init_seconds'] for row in pair]))
    with (args.output/'initialization_profile.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
