"""Run matched Covertype training benchmarks sequentially and retain raw logs."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import hashlib
import json
import math
import statistics
import os
import re
import subprocess
import time

HERE = Path(__file__).resolve().parent

METHODS = ['wiserf', 'sklearn', 'ranger', 'gpu', 'hybrid']


def prepare_data():
    import numpy as np
    folder = HERE / 'data'
    folder.mkdir(exist_ok=True)
    csv = ROOT / 'data/table1/covertype/rows_581012.csv'
    if not (folder/'x.npy').exists():
        data = np.loadtxt(csv, delimiter=',', skiprows=1, dtype=np.float32)
        assert data.shape == (581012, 55)
        x = np.ascontiguousarray(data[:, :-1])
        _, y = np.unique(data[:, -1], return_inverse=True)
        np.save(folder/'x.npy', x, allow_pickle=False)
        np.save(folder/'y.npy', y.astype(np.int32), allow_pickle=False)
    return csv


def ranger_command(csv, trees, threads, mtry, output, seed=42):
    return [str(HERE/'build/ranger/ranger'), '--file', str(csv), '--depvarname', 'label',
            '--treetype', '1', '--ntree', str(trees), '--mtry', str(mtry),
            '--nthreads', str(threads), '--seed', str(seed), '--targetpartitionsize', '1',
            '--minbucket', '1', '--fraction', '1', '--skipoob', '--verbose',
            '--memmode', '1', '--outprefix', str(output/'ranger')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--trees', type=int, default=100)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--rows', type=int, default=581012)
    p.add_argument('--mtry', type=int)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-new-runs', type=int, default=0,
                   help='Pause after this many new formal fits; 0 completes all remaining fits')
    p.add_argument('--output', type=Path, default=ROOT/'results/data_level/benchmark_floor_sqrt_3rounds')
    a = p.parse_args()
    if a.mtry is None:
        a.mtry = math.isqrt(54)
    if a.rounds < 1 or a.threads < 1 or a.trees < 1 or a.max_new_runs < 0:
        p.error('rounds, threads and trees must be positive')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    csv = prepare_data()
    if a.rows != 581012:
        # A short verification uses the same source order in every implementation.
        import numpy as np
        csv = HERE / 'data'/f'rows_{a.rows}.csv'
        if not csv.exists():
            x = np.load(HERE/'data/x.npy')[:a.rows]
            y = np.load(HERE/'data/y.npy')[:a.rows]
            np.savetxt(csv, np.column_stack((x,y)), delimiter=',', comments='',
                       header=','.join([f'x{i}' for i in range(54)]+['label']), fmt='%.9g')
    manifest = dict(samples=a.rows, features=54, trees=a.trees, mtry=a.mtry, threads=a.threads,
                    seed=a.seed, rounds=a.rounds, mtry_rule='floor(sqrt(n_features))' if a.mtry == math.isqrt(54) else 'explicit',
                    bootstrap=True, dataset=str(csv),
                    dataset_sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
                    cpu='Intel Core i5-11300H (4 physical cores, 8 logical CPUs)',
                    round_order='Rotate method order by one position each round; same seed in every round.',
                    timing=f'Arithmetic mean of {a.rounds} formal fits per method, each after warmup; exclude CSV parsing, compilation, '
                           'prediction, OOB evaluation and model serialization. Include per-fit preprocessing.',
                    cpu_gpu=f'Upstream hybridforest with sklearn CPU backend, {a.threads} CPU workers plus one GPU host worker. All share the same 8 logical CPUs.',
                    caveats=['wiseRF 1.1 instead of paper 1.5.11.',
                             'CudaTree bootstrap discards repeated draw indices, unlike weighted bootstrap in sklearn/ranger.',
                             'CudaTree CPU helpers run as Python instead of original Parakeet JIT.',
                             'Same seed and mtry do not produce identical forests across implementations.'])
    if (output/'manifest.json').exists():
        existing = json.loads((output/'manifest.json').read_text())
        if not a.resume or existing != manifest:
            raise RuntimeError('Output already exists; use --resume with identical settings or choose another output directory')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    env['MPLCONFIGDIR'] = str(HERE/'build/matplotlib-cache')
    env['LD_LIBRARY_PATH'] = str(HERE/'env/lib')+os.pathsep+env.get('LD_LIBRARY_PATH','')
    new_runs = 0
    for round_number in range(1, a.rounds+1):
        round_output = output/f'round_{round_number:02d}'
        round_output.mkdir(exist_ok=True)
        offset = (round_number-1) % len(a.methods)
        ordered_methods = a.methods[offset:]+a.methods[:offset]
        for method in ordered_methods:
            print('START', 'round', round_number, method, flush=True)
            log = round_output/f'{method}.log'
            result_path = round_output/f'{method}.json'
            if a.resume and result_path.exists() and json.loads(result_path.read_text()).get('status') == 'ok':
                print('RESUME skip', round_number, method, flush=True)
                continue
            (output/'progress.json').write_text(json.dumps(dict(status='running',
                round=round_number, method=method, rounds=a.rounds, cpu_workers=a.threads), indent=2)+'\n')
            if method == 'ranger':
                warmup = ranger_command(csv, 1, a.threads, a.mtry, round_output, a.seed)
                with (round_output/'ranger_warmup.log').open('w') as f:
                    subprocess.run(warmup, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
                cmd = ranger_command(csv, a.trees, a.threads, a.mtry, round_output, a.seed)
            else:
                prefix = HERE/('env-wiserf' if method == 'wiserf' else 'env')
                cmd = [str(prefix/'bin/python'), '-u', str(HERE/'benchmark_worker.py'),
                       '--method', method, '--rows', str(a.rows), '--trees', str(a.trees),
                       '--threads', str(a.threads), '--mtry', str(a.mtry), '--seed', str(a.seed), '--output', str(result_path)]
            start = time.perf_counter()
            with log.open('w') as f:
                completed = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            if completed.returncode:
                result = dict(method=method, status='failed', returncode=completed.returncode,
                              log=str(log), wall_seconds=time.perf_counter()-start)
                result_path.write_text(json.dumps(result, indent=2)+'\n')
            elif method == 'ranger':
                text = log.read_text()
                timings = {key:float(value) for key,value in re.findall(r'BENCH_(\w+) ([0-9.eE+-]+)',text)}
                assert int(timings['TREES']) == a.trees
                result = dict(method=method, status='ok', train_seconds=timings['INIT_RUN_SECONDS']-timings['IO_SECONDS'],
                              samples=a.rows, features=54, trees=a.trees, mtry=a.mtry, threads=a.threads,
                              bootstrap=True, seed=a.seed, version='ranger 0.18.0 native C++ core', details=timings)
                result_path.write_text(json.dumps(result, indent=2)+'\n')
            else:
                result = json.loads(result_path.read_text())
            print('DONE', 'round', round_number, method, json.dumps(result), flush=True)
            new_runs += 1
            if result['status'] != 'ok':
                raise RuntimeError(f'Failed {method}, round {round_number}; inspect {log}')
            if a.max_new_runs and new_runs >= a.max_new_runs:
                remaining = any(not (output/f'round_{r:02d}'/f'{m}.json').exists()
                                or json.loads((output/f'round_{r:02d}'/f'{m}.json').read_text()).get('status') != 'ok'
                                for r in range(1,a.rounds+1) for m in a.methods)
                if remaining:
                    (output/'progress.json').write_text(json.dumps(dict(status='partial',
                        last_round=round_number,last_method=method),indent=2)+'\n')
                    print('BATCH COMPLETE; continue with --resume',flush=True)
                    return
    for method in a.methods:
        runs = [dict(json.loads((output/f'round_{r:02d}'/f'{method}.json').read_text()),
                     round=r) for r in range(1, a.rounds+1)]
        successful = [r for r in runs if r['status'] == 'ok']
        aggregate = dict(method=method, status='ok' if len(successful)==a.rounds else 'incomplete',
                         rounds=a.rounds, runs=runs)
        if len(successful) == a.rounds:
            values = [r['train_seconds'] for r in runs]
            aggregate.update(train_seconds=statistics.mean(values),
                             mean_seconds=statistics.mean(values),
                             stdev_seconds=statistics.stdev(values) if len(values)>1 else 0.0,
                             min_seconds=min(values), max_seconds=max(values),
                             samples=a.rows, features=54, trees=a.trees, mtry=a.mtry,
                             threads=a.threads if method!='gpu' else 1,
                             bootstrap=True, seed=a.seed, version=runs[0]['version'])
        (output/f'{method}.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    subprocess.run([sys.executable, str(HERE/'render_table.py'), str(output)], check=True)
    failures = [m for m in a.methods if json.loads((output/f'{m}.json').read_text())['status'] != 'ok']
    if failures:
        raise RuntimeError('Benchmark methods failed; inspect raw logs: '+', '.join(failures))
    (output/'progress.json').write_text(json.dumps(dict(status='passed',
        completed_fits=len(a.methods)*a.rounds,rounds=a.rounds,cpu_workers=a.threads),indent=2)+'\n')


if __name__ == '__main__':
    main()
