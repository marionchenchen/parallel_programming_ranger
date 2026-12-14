"""Single-run Covertype threshold sweep using the public training CLI defaults."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
import subprocess

HERE = Path(__file__).resolve().parent


import gpu_common as gpu

THRESHOLDS = list(range(5000,100001,5000))


def save_json(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def validate(record, threshold, config):
    assert record['status']=='passed' and record['trees']==100 and record['mtry']==7
    assert record['cpu_workers']==1 and record['node_threshold']==threshold
    assert record['seed']==42 and record['bootstrap'] and record['max_depth']==0
    assert record['traversal']=='dfs'
    assert record['binary_sha256']==config['binary_sha256']
    assert record['data_sha256']==config['data_sha256']
    metrics=record['metrics']
    assert metrics['backend']=='cuda' and metrics['cuda_threshold']==threshold
    assert metrics['workers_used']==1 and metrics['trees_completed']==100
    assert metrics['cuda_split_calls']==metrics['split_calls']>0
    assert metrics['ranger_split_calls']>0
    assert metrics['cuda_min_node_samples']>threshold
    assert metrics['ranger_max_node_samples']<=threshold
    assert math.isfinite(metrics['grow_ms']) and metrics['grow_ms']>0
    assert record['oob_error'] is not None and 0<=record['oob_error']<=1
    command=record['command']
    for option,value in [('--nthreads','1'),('--ntree','100'),('--mtry','7'),('--seed','42'),
                         ('--maxdepth','0'),('--fraction','1'),('--minbucket','1')]:
        assert command[command.index(option)+1]==value
    assert '--skipoob' not in command and '--noreplace' not in command


def render(output, records, config):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build/data-level/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]
    for threshold,record in sorted(records.items()):
        m=record['metrics']
        rows.append(dict(threshold=threshold,threshold_k=threshold/1000,
                         grow_seconds=m['grow_ms']/1000,total_seconds=m['total_ms']/1000,
                         cuda_split_calls=m['cuda_split_calls'],ranger_split_calls=m['ranger_split_calls'],
                         cuda_min_node_samples=m['cuda_min_node_samples'],
                         ranger_max_node_samples=m['ranger_max_node_samples'],
                         oob_error=record['oob_error'],model_sha256=record['model_sha256'],
                         cpu_workers=record['cpu_workers'],trees=record['trees'],mtry=record['mtry']))
    if not rows: return
    with (output/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    save_json(output/'summary.json',rows)
    best=min(rows,key=lambda r:r['grow_seconds'])
    complete=len(rows)==len(THRESHOLDS)
    fig,(time_ax,count_ax)=plt.subplots(2,1,figsize=(11,7.5),sharex=True,
                                       gridspec_kw={'height_ratios':[2,1]})
    x=[r['threshold_k'] for r in rows]
    time_ax.plot(x,[r['grow_seconds'] for r in rows],'-o',color='#087f8c',markersize=5,
                 label='Forest growth (best-split search + tree construction)')
    time_ax.plot(x,[r['total_seconds'] for r in rows],'--',color='#888888',linewidth=1.3,
                 label='Total CLI time (includes loading, initialization, OOB and model output)')
    time_ax.scatter([best['threshold_k']],[best['grow_seconds']],color='#c4473d',s=60,zorder=4)
    time_ax.annotate(f"Lowest observed: {best['threshold_k']:g}k, {best['grow_seconds']:.2f} s",
                     (best['threshold_k'],best['grow_seconds']),xytext=(.02,.95),
                     textcoords='axes fraction',ha='left',va='top',fontsize=10,
                     arrowprops={'arrowstyle':'->','color':'#c4473d'})
    time_ax.set_ylabel('Training time (seconds)')
    time_ax.set_ylim(0,max(r['total_seconds'] for r in rows)*1.2)
    time_ax.legend(loc='upper right',fontsize=8)
    count_ax.plot(x,[r['cuda_split_calls'] for r in rows],'-o',color='#a76419',markersize=4)
    count_ax.set_ylabel('GPU split searches')
    count_ax.set_xlabel('Node sample-count threshold (thousands)')
    count_ax.set_xticks(list(range(5,101,5))); count_ax.set_xlim(3,102)
    for ax in (time_ax,count_ax):
        ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.2); ax.set_axisbelow(True)
    status='complete' if complete else f'partial: {len(rows)}/20 thresholds'
    fig.suptitle(f'Covertype CUDA data-level / native ranger threshold sweep ({status})\n'
                 '581,012 rows · 54 features · ntree=100 · mtry=7 · CPU worker=1 · one run per threshold',fontsize=12)
    fig.text(.5,.012,'node samples > threshold: CUDA data-level best split; otherwise native ranger. '
             'Bootstrap, seed=42, DFS; no warmup or repeated fits.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,.94))
    for suffix in ['png','pdf','svg']: fig.savefig(output/f'threshold_sweep.{suffix}',dpi=200)
    plt.close(fig)
    report='# Covertype threshold sweep: 5k to 100k, step 5k\n\n'
    report+=f"Status: {'complete' if complete else 'partial'}, {len(rows)}/20 settings. Each setting has exactly one measured training run and no separate warmup.\n\n"
    report+='Full Covertype: 581,012 rows / 54 predictors; ntree=100, mtry=7. Other public training defaults: CPU worker=1, bootstrap on, seed=42, DFS, unlimited depth, minbucket=1, minimum node size=1, sample fraction=1, OOB enabled.\n\n'
    report+='GPU computes the best split only when the number of sample IDs in the node is strictly greater than the threshold. Equal or smaller nodes use original ranger SmallQ/LargeQ. Bootstrap repetitions count toward node size.\n\n'
    report+=f"Lowest observed forest growth time: threshold {best['threshold']:,}, {best['grow_seconds']:.6f} seconds. This is a single-run observation; no standard deviation or uncertainty intervals are estimated.\n\n"
    report+='| Threshold | Growth (s) | Total (s) | GPU searches | Ranger searches | OOB error |\n|---|---|---|---|---|---|\n'
    for r in rows:
        report+=f"| {r['threshold']:,} | {r['grow_seconds']:.6f} | {r['total_seconds']:.6f} | {r['cuda_split_calls']} | {r['ranger_split_calls']} | {r['oob_error']:.8f} |\n"
    report+='\nGrowth time is `PP_METRICS.grow_ms`: tree construction, partitioning, GPU queueing, per-node transfers and split searches. It excludes CSV loading, global preprocessing, initial GPU upload, OOB evaluation and model output. Total CLI time includes those costs.\n\n'
    report+='Per-threshold commands, metrics, OOB matrices and raw logs are saved under `threshold_XXXXX/`. Identical serialized forest and OOB hashes are required across thresholds. Models are removed after hash verification to avoid retaining identical copies.\n'
    hardware=output/'hardware.json'
    if hardware.exists():
        info=json.loads(hardware.read_text())
        report+=f"\nHardware: {info['cpu']}; {info['gpu']}.\n"
    interrupted=list((output/'interrupted_attempts').glob('*/cuda.json'))
    if interrupted:
        report+=f"\nRecovery: {len(interrupted)} incomplete attempt(s) were terminated and excluded. Their logs are retained in `interrupted_attempts/`; each threshold still has exactly one completed measurement.\n"
    (output/'report.md').write_text(report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'results/data_level/data_level_sweep_5k_100k_worker1')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--max-new-runs',type=int,default=0,
                   help='Exit after this many new completed settings; 0 runs the remaining sweep')
    a=p.parse_args(); output=a.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    if a.max_new_runs<0: p.error('--max-new-runs must be nonnegative')
    with (output/'run.lock').open('w') as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('This sweep is already running')
        defaults=gpu.parser('Covertype threshold sweep').parse_args([])
        data=ROOT/'data/table1/covertype/rows_581012.csv'
        metadata=json.loads(data.with_suffix('.json').read_text())
        data_sha=gpu.sha(data)
        assert data_sha==metadata['csv_sha256'] and metadata['rows']==581012 and metadata['features']==54
        config=dict(dataset=str(data),data_sha256=data_sha,binary=str(defaults.binary),
                    binary_sha256=gpu.sha(defaults.binary),samples=581012,features=54,trees=100,mtry=7,
                    cpu_workers=defaults.threads,seed=defaults.seed,bootstrap=defaults.bootstrap,
                    max_depth=defaults.depth,traversal=defaults.traversal,oob=True,
                    thresholds=THRESHOLDS,runs_per_threshold=1,warmup_runs=0)
        assert (config['cpu_workers'],config['seed'],config['bootstrap'],config['max_depth'],config['traversal'])==(1,42,True,0,'dfs')
        manifest=output/'manifest.json'
        if manifest.exists() and (not a.resume or json.loads(manifest.read_text())!=config):
            raise RuntimeError('Output exists; use --resume with identical settings')
        save_json(manifest,config)
        reference=None; records={}; new_runs=0
        for threshold in THRESHOLDS:
            folder=output/f'threshold_{threshold:06d}'
            record_path=folder/'cuda.json'
            record=json.loads(record_path.read_text()) if record_path.exists() else None
            if record and record.get('status')=='passed' and a.resume:
                print('RESUME',threshold,flush=True)
            else:
                if folder.exists():
                    raise RuntimeError(f'Incomplete setting retained at {folder}; inspect it before retrying')
                save_json(output/'progress.json',dict(status='running',threshold=threshold,
                          completed=len(records),total=20,started_utc=datetime.now(timezone.utc).isoformat()))
                args=gpu.parser('threshold sweep').parse_args(['--dataset','covertype','--trees','100','--mtry','7',
                      '--node-threshold',str(threshold),'--output',str(folder)])
                selected,prepared=gpu.prepare(args,'threshold_sweep')
                print('START THRESHOLD',threshold,flush=True)
                record=gpu.train(args,selected,prepared,'cuda')
                new_runs+=1
            validate(record,threshold,config)
            signature=(record['model_sha256'],record['confusion_sha256'],
                       record['metrics']['cuda_split_calls']+record['metrics']['ranger_split_calls'])
            if reference is None: reference=signature
            assert signature==reference,f'Forest, OOB or search count mismatch at {threshold}'
            records[threshold]=record
            (folder/'cuda.forest').unlink(missing_ok=True)
            save_json(folder/'model_retention.json',dict(model_retained=False,model_sha256=record['model_sha256']))
            render(output,records,config)
            print('DONE THRESHOLD',threshold,'grow_seconds',record['metrics']['grow_ms']/1000,
                  'completed',len(records),'/20',flush=True)
            if a.max_new_runs and new_runs>=a.max_new_runs and len(records)<20:
                save_json(output/'progress.json',dict(status='partial',completed=len(records),total=20))
                print('BATCH COMPLETE',len(records),'/20; use --resume to continue',flush=True)
                return
        save_json(output/'completion.json',dict(status='passed',thresholds=len(records),
                  measured_runs=20,warmup_runs=0,model_sha256=reference[0],
                  confusion_sha256=reference[1],split_searches=reference[2],
                  interrupted_attempts=len(list((output/'interrupted_attempts').glob('*/cuda.json')))))
        save_json(output/'progress.json',dict(status='passed',completed=20,total=20))


if __name__=='__main__': main()
