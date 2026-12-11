"""Verify real CUDA/native routing boundaries and serialized forest equivalence."""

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
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    rows = [[rng.randrange(101) for _ in range(8)]+[rng.randrange(3)] for _ in range(30001)]
    checks = []
    for threshold in (10000, 20000, 30000):
        for n in (threshold, threshold+1):
            data = a.output/f'rows_{n}.csv'
            with data.open('w', newline='') as f:
                w = csv.writer(f, lineterminator='\n')
                w.writerow([f'x{i}' for i in range(8)]+['label'])
                w.writerows(rows[:n])
            for traversal in ('dfs', 'bfs'):
                signatures = []
                for backend in ('ranger', 'cuda'):
                    prefix = a.output/f'{n}_{traversal}_{backend}'
                    cmd = [str(a.binary.resolve()), '--file', str(data.resolve()), '--depvarname', 'label',
                           '--ntree', '2', '--mtry', '3', '--nthreads', '1', '--seed', '42',
                           '--minbucket', '1', '--targetpartitionsize', '1', '--maxdepth', '4',
                           '--fraction', '1', '--write', '--outprefix', str(prefix.resolve())]
                    env = dict(os.environ, PP_RF_BACKEND=backend, PP_RF_TRAVERSAL=traversal,
                               PP_RF_CUDA_THRESHOLD=str(threshold), PP_RF_PROGRESS='0', PP_RF_PROFILE='0')
                    run = subprocess.run(cmd, env=env, capture_output=True, text=True)
                    prefix.with_suffix('.log').write_text(run.stdout+run.stderr)
                    if run.returncode:
                        raise RuntimeError(f'{prefix}: {run.stderr}')
                    metrics = next(json.loads(line.removeprefix('PP_METRICS '))
                                   for line in run.stdout.splitlines() if line.startswith('PP_METRICS '))
                    if backend == 'cuda':
                        assert metrics['cuda_split_calls'] == metrics['split_calls']
                        assert metrics['ranger_split_calls'] > 0
                        assert metrics['ranger_max_node_samples'] <= threshold
                        if n == threshold:
                            assert metrics['cuda_split_calls'] == 0
                            assert metrics['ranger_max_node_samples'] == threshold
                        else:
                            assert metrics['cuda_split_calls'] > 0
                            assert metrics['cuda_min_node_samples'] > threshold
                    model = prefix.with_suffix('.forest').read_bytes()
                    oob = prefix.with_suffix('.confusion').read_bytes()
                    signatures.append((model,oob))
                assert signatures[0] == signatures[1], f'Forest/OOB differs at {n}/{traversal}'
                checks.append(dict(threshold=threshold, rows=n, traversal=traversal,
                                   model_sha256=hashlib.sha256(signatures[0][0]).hexdigest(), status='passed'))
                print('PASS', n, traversal, 'strict threshold and exact forest/OOB', flush=True)
    (a.output/'verification.json').write_text(json.dumps(dict(status='passed',checks=checks),indent=2)+'\n')


if __name__ == '__main__':
    main()
