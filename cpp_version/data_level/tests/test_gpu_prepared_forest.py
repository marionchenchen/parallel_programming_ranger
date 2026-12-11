"""Real ranger integration: GPU-resident IDs preserve exact forests and OOB."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from project_paths import ROOT

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--four-opt-cache', action='store_true',
                   help='test the serial four-optimization node cache')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    data = a.output / 'synthetic.csv'
    with data.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n'); writer.writerow([f'x{i}' for i in range(8)] + ['label'])
        for _ in range(1024): writer.writerow([rng.randrange(101) for _ in range(8)] + [rng.randrange(3)])
    records = []
    for traversal in ['dfs', 'bfs']:
        reference = None
        for backend, prepare, threshold, threads in [('ranger', '0', 0, 1), ('cuda', '0', 0, 1), ('cuda', '1', 0, 1),
                                                      ('cuda', '1', 0, 2), ('cuda', '1', 256, 2)]:
            if backend == 'cuda' and prepare == '0' and not a.four_opt_cache:
                continue
            prefix = a.output / f'{traversal}_{backend}_{prepare}_{threshold}_{threads}'
            cmd = [str(a.binary.resolve()), '--file', str(data.resolve()), '--depvarname', 'label',
                   '--ntree', '4', '--mtry', '3', '--nthreads', str(threads), '--seed', '42',
                   '--maxdepth', '5', '--targetpartitionsize', '1', '--minbucket', '1',
                   '--fraction', '1', '--write', '--outprefix', str(prefix.resolve())]
            env = dict(os.environ, PP_RF_BACKEND=backend, PP_RF_GPU_PREPARE=prepare, PP_RF_CUDA_THRESHOLD=str(threshold),
                       PP_RF_TRAVERSAL=traversal, PP_RF_PROGRESS='0', PP_RF_PROFILE='1' if threads == 2 else '0')
            env['PP_RF_FOUR_OPT_NODE_CACHE'] = prepare if a.four_opt_cache else '0'
            if a.four_opt_cache:
                env['PP_RF_GPU_PREPARE'] = '0'
            run = subprocess.run(cmd, env=env, text=True, capture_output=True, timeout=120)
            prefix.with_suffix('.log').write_text(run.stdout + run.stderr)
            if run.returncode: raise RuntimeError(run.stderr)
            metrics = next(json.loads(s.removeprefix('PP_METRICS ')) for s in run.stdout.splitlines() if s.startswith('PP_METRICS '))
            signature = (prefix.with_suffix('.forest').read_bytes(), prefix.with_suffix('.confusion').read_bytes())
            if reference is None: reference = signature
            if signature != reference: raise AssertionError(f'exact model/OOB differs: {prefix}')
            if prepare == '1':
                active, uploads, hits = (
                    ('four_opt_node_cache', 'sample_id_uploads', 'four_opt_node_cache_hits')
                    if a.four_opt_cache else ('gpu_preparation', 'gpu_node_uploads', 'gpu_node_cache_hits'))
                assert metrics[active] is True
                assert metrics[uploads] == 4
                assert metrics[hits] > 0
                assert metrics[uploads] + metrics[hits] == metrics['cuda_split_calls'] == metrics['split_calls']
                if threshold: assert metrics['ranger_split_calls'] > 0
            records.append(dict(traversal=traversal, backend=backend, prepare=prepare, threads=threads, threshold=threshold,
                                metrics=metrics, model_sha256=hashlib.sha256(signature[0]).hexdigest()))
            print('PASS', prefix.name, 'exact model/OOB and GPU node cache', flush=True)
    (a.output / 'verification.json').write_text(json.dumps(dict(status='passed', runs=records), indent=2) + '\n')


if __name__ == '__main__': main()
