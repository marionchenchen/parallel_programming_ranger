"""Real CLI: 1/2/8 workers must preserve native forests, OOB and routing."""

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
import re
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
    data=a.output/'synthetic.csv'
    rng=random.Random(42)
    with data.open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n'); w.writerow([f'x{i}' for i in range(8)]+['label'])
        for i in range(2048):
            w.writerow([rng.randrange(101) for _ in range(8)]+[rng.randrange(3)])
    records=[]
    for traversal in ['dfs','bfs']:
        for seed in [17,42]:
            reference=None; searches=None
            for backend,threshold in [('ranger',0),('cpu',0),('cuda',0),('cuda',512)]:
                for threads in [1,2,8]:
                    prefix=a.output/f'{traversal}_{seed}_{backend}_{threshold}_{threads}'
                    command=[str(a.binary.resolve()),'--file',str(data.resolve()),'--depvarname','label',
                             '--ntree','16','--mtry','3','--nthreads',str(threads),'--seed',str(seed),
                             '--maxdepth','4','--targetpartitionsize','1','--minbucket','1',
                             '--fraction','1','--write','--outprefix',str(prefix.resolve())]
                    env=dict(os.environ,PP_RF_BACKEND=backend,PP_RF_TRAVERSAL=traversal,
                             PP_RF_CUDA_THRESHOLD=str(threshold),PP_RF_PROGRESS='1',
                             PP_RF_PROFILE='1' if threads==2 else '0')
                    run=subprocess.run(command,env=env,text=True,capture_output=True,timeout=120)
                    prefix.with_suffix('.log').write_text(run.stdout+run.stderr)
                    if run.returncode: raise RuntimeError(f'{prefix}: {run.stderr}')
                    m=next(json.loads(line.removeprefix('PP_METRICS '))
                           for line in run.stdout.splitlines() if line.startswith('PP_METRICS '))
                    assert m['workers_used']==threads and m['trees_completed']==16
                    completions=[int(v) for v in re.findall(r'\[Train\] Completed (\d+)/16 trees',run.stderr)]
                    assert completions==list(range(1,17)),f'Out-of-order progress: {prefix}'
                    signature=(prefix.with_suffix('.forest').read_bytes(),prefix.with_suffix('.confusion').read_bytes())
                    if reference is None: reference=signature
                    assert signature==reference,f'Forest or OOB differs: {prefix}'
                    if backend!='cpu':
                        total=m['ranger_split_calls']+m['cuda_split_calls']
                        if searches is None: searches=total
                        assert total==searches
                    if backend=='cuda':
                        assert m['cuda_split_calls']==m['split_calls'] and m['cuda_split_calls']>0
                        assert m['cuda_min_node_samples']>threshold
                        if threshold:
                            assert m['ranger_split_calls']>0 and m['ranger_max_node_samples']<=threshold
                    records.append(dict(traversal=traversal,seed=seed,backend=backend,threshold=threshold,
                                        threads=threads,metrics=m,model_sha256=hashlib.sha256(signature[0]).hexdigest()))
                    print('PASS',prefix.name,'exact forest/OOB, worker count and progress',flush=True)
    (a.output/'verification.json').write_text(json.dumps(dict(status='passed',runs=records),indent=2)+'\n')


if __name__=='__main__': main()
