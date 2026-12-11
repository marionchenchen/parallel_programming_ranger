"""Benchmark native ranger versus per-node CUDA data-level thresholds with configurable CPU workers."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(binary, data, folder, name, threshold, trees, mtry, seed, warmup=False, threads=1):
    prefix = folder/(name+('_warmup' if warmup else ''))
    backend = 'ranger' if threshold is None else 'cuda'
    cmd = [str(binary), '--file', str(data), '--depvarname', 'label', '--ntree', str(trees),
           '--mtry', str(mtry), '--nthreads', str(threads), '--seed', str(seed),
           '--minbucket', '1', '--targetpartitionsize', '1', '--fraction', '1',
           '--maxdepth', '0', '--skipoob', '--write', '--verbose', '--outprefix', str(prefix)]
    env = dict(os.environ, PP_RF_BACKEND=backend, PP_RF_TRAVERSAL='dfs',
               PP_RF_CUDA_THRESHOLD=str(threshold or 0), PP_RF_PROFILE='0', PP_RF_PROGRESS='1')
    record = dict(status='running', condition=name, threshold=threshold, backend=backend,
                  trees=trees, mtry=mtry, seed=seed, cpu_workers=threads, bootstrap=True, command=cmd)
    record_path = prefix.with_suffix('.json')
    record_path.write_text(json.dumps(record,indent=2)+'\n')
    start = time.perf_counter()
    with prefix.with_suffix('.log').open('w') as f:
        process = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    try:
        if process.returncode:
            raise RuntimeError(f'Exit {process.returncode}; see {prefix}.log')
        text = prefix.with_suffix('.log').read_text()
        metrics = next(json.loads(line.removeprefix('PP_METRICS '))
                       for line in text.splitlines() if line.startswith('PP_METRICS '))
        assert metrics['backend']==backend and metrics['traversal']=='dfs'
        assert metrics['cuda_split_calls']==metrics['split_calls']
        assert metrics['ranger_split_calls']>0
        if threshold is None:
            assert metrics['cuda_split_calls']==0
        else:
            assert metrics['cuda_split_calls']>0
            assert metrics['cuda_min_node_samples']>threshold
            assert metrics['ranger_max_node_samples']<=threshold
        model = prefix.with_suffix('.forest')
        record.update(status='passed',metrics=metrics, grow_seconds=metrics['grow_ms']/1000,
                      total_seconds=metrics['total_ms']/1000, model_sha256=sha(model),
                      model_bytes=model.stat().st_size, wall_seconds=time.perf_counter()-start)
        # Hashes retain proof of forest equality without storing twelve copies.
        model.unlink()
    except Exception as error:
        record.update(status='failed',error=str(error),wall_seconds=time.perf_counter()-start)
        raise
    finally:
        record_path.write_text(json.dumps(record,indent=2)+'\n')
    return record


def render(output, conditions, rounds):
    os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build/data-level/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    manifest = json.loads((output/'manifest.json').read_text())
    summaries=[]
    measurements=[]
    for name,threshold in conditions:
        records=[json.loads((output/f'round_{r:02d}'/f'{name}.json').read_text()) for r in range(1,rounds+1)]
        values=[r['grow_seconds'] for r in records]
        summary=dict(condition=name,threshold=threshold,rounds=rounds,
                     mean_seconds=statistics.mean(values),
                     stdev_seconds=statistics.stdev(values) if rounds>1 else 0,
                     min_seconds=min(values),max_seconds=max(values),
                     mean_total_seconds=statistics.mean(r['total_seconds'] for r in records),
                     cuda_split_calls=records[0]['metrics']['cuda_split_calls'],
                     ranger_split_calls=records[0]['metrics']['ranger_split_calls'])
        for index,record in enumerate(records,1):
            measurements.append(dict(round=index,condition=name,threshold=threshold,
                                     grow_seconds=record['grow_seconds'],total_seconds=record['total_seconds'],
                                     cuda_split_calls=record['metrics']['cuda_split_calls'],
                                     ranger_split_calls=record['metrics']['ranger_split_calls'],
                                     model_sha256=record['model_sha256']))
        summary['speedup_vs_ranger']=summaries[0]['mean_seconds']/summary['mean_seconds'] if summaries else 1.0
        summaries.append(summary)
    for filename,rows in [('summary.csv',summaries),('rounds.csv',measurements)]:
        with (output/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    (output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    labels=['Ranger CPU']+[f'CUDA if node > {threshold//1000}k' for _,threshold in conditions[1:]]
    fig,ax=plt.subplots(figsize=(10,5.2))
    bars=ax.bar(labels,[r['mean_seconds'] for r in summaries],
                yerr=[r['stdev_seconds'] for r in summaries],capsize=6,
                color=['#6b7280']+['#168a84']*(len(summaries)-1),width=.6)
    top=max(r['mean_seconds']+r['stdev_seconds'] for r in summaries)
    ax.set_ylim(0,top*1.25)
    for bar,row in zip(bars,summaries):
        ax.text(bar.get_x()+bar.get_width()/2,row['mean_seconds']+row['stdev_seconds']+top*.025,
                f"{row['mean_seconds']:.2f} s\n{row['speedup_vs_ranger']:.2f}×",ha='center',fontsize=10)
    ax.set_ylabel('Forest growth time (seconds; mean ± sample SD)')
    ax.set_title(f"Covertype: native ranger / CUDA data-level threshold\n{manifest['samples']:,} rows · {manifest['features']} features · {manifest['trees']} trees · mtry={manifest['mtry']} · CPU workers={manifest['cpu_workers']} · {rounds} rounds")
    ax.spines[['top','right']].set_visible(False)
    ax.yaxis.grid(True,alpha=.2); ax.set_axisbelow(True)
    fig.text(.5,.015,'Node ≤ threshold: native ranger. CSV/preprocessing/upload, OOB and model I/O excluded.',
             ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.035,1,1))
    for ext in ['png','pdf','svg']:
        fig.savefig(output/f'threshold_times.{ext}',dpi=200)
    table_fig,table_ax=plt.subplots(figsize=(12,2.8)); table_ax.axis('off')
    cells=[['covertype']+[f"{r['mean_seconds']:.2f} ± {r['stdev_seconds']:.2f} s" for r in summaries]]
    table=table_ax.table(cellText=cells,colLabels=['Dataset']+labels,cellLoc='center',loc='center')
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1,2)
    table_ax.set_title(f"Forest growth time: mean ± sample SD, {rounds} rounds, CPU workers={manifest['cpu_workers']}, mtry={manifest['mtry']}")
    table_fig.tight_layout(); table_fig.savefig(output/'threshold_table.png',dpi=200)
    report='# Per-node CUDA data-level threshold experiment\n\n'
    report+=f"Covertype {manifest['samples']:,} rows, 54 features, {manifest['trees']} trees, mtry={manifest['mtry']}, seed={manifest['seed']}, bootstrap enabled, DFS, {manifest['cpu_workers']} CPU worker(s). {rounds} rounds per setting, same seed in every round.\n\n"
    report+='| Setting | Mean ± sample SD (s) | Speedup vs ranger | GPU searches | Native ranger searches |\n|---|---|---|---|---|\n'
    for label,row in zip(labels,summaries):
        report+=f"| {label} | {row['mean_seconds']:.6f} ± {row['stdev_seconds']:.6f} | {row['speedup_vs_ranger']:.3f}× | {row['cuda_split_calls']} | {row['ranger_split_calls']} |\n"
    report+='\nTiming uses `PP_METRICS.grow_ms`: tree construction, partitioning, node transfers and split search. Excludes CSV parsing, global ranger preprocessing, initial GPU upload, OOB, and model I/O. `total_seconds` in CSV includes initialization and model output. This differs from the earlier sklearn/CudaTree fit-time comparison.\n\n'
    report+='Routing uses the number of sample IDs in each node, including bootstrap repetitions: GPU iff n > threshold, otherwise the original ranger SmallQ/LargeQ search. Pure/terminal nodes are handled by ranger before split search.\n\n'
    report+='All settings use the same current project CUDA data-level splitter; no CudaTree or GPU BFS batching is used. Native ranger and threshold runs must produce identical serialized forest SHA256 values. GPU errors fail the experiment, with no automatic CPU retry.\n\n'
    hardware=output/'hardware.json'
    if hardware.exists():
        info=json.loads(hardware.read_text())
        report+=f"Hardware: {info['cpu']}; {info['gpu']}. CPU workers={manifest['cpu_workers']}.\n\n"
    report+='Each run saves routing counters and actual minimum GPU / maximum native node sizes. Model binaries are hashed then deleted. Per-round raw measurements are in `rounds.csv`; logs and full metrics are under `round_01/` etc. Error bars show sample SD, not confidence intervals.\n'
    (output/'report.md').write_text(report)
    print(report,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,default=ROOT/'build/data-level/pp_ranger_cli')
    p.add_argument('--data',type=Path,default=ROOT/'data/table1/covertype/rows_581012.csv')
    p.add_argument('--output',type=Path)
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--thresholds',type=int,nargs='+',default=[10000,20000,30000])
    p.add_argument('--trees',type=int,default=100)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.threads<1: p.error('--threads must be positive')
    a.binary=a.binary.resolve(); a.data=a.data.resolve()
    a.output=(a.output or ROOT/f'results/data_level/data_level_threshold_worker{a.threads}').resolve()
    a.output.mkdir(parents=True,exist_ok=True)
    with a.data.open() as f: features=len(next(csv.reader(f)))-1
    with a.data.open() as f: samples=sum(1 for _ in f)-1
    assert features==54 and all(t>0 and t<samples for t in a.thresholds)
    mtry=math.isqrt(features)
    config=dict(data=str(a.data),data_sha256=sha(a.data),binary=str(a.binary),binary_sha256=sha(a.binary),
                samples=samples,features=features,trees=a.trees,rounds=a.rounds,seed=a.seed,mtry=mtry,
                cpu_workers=a.threads,thresholds=a.thresholds,traversal='dfs',bootstrap=True)
    manifest=a.output/'manifest.json'
    if manifest.exists():
        if not a.resume or json.loads(manifest.read_text())!=config:
            raise RuntimeError('Existing output; use --resume with identical configuration')
    manifest.write_text(json.dumps(config,indent=2)+'\n')
    conditions=[('ranger',None)]+[(f'threshold_{t}',t) for t in a.thresholds]
    expected=None
    for round_number in range(1,a.rounds+1):
        folder=a.output/f'round_{round_number:02d}'; folder.mkdir(exist_ok=True)
        offset=(round_number-1)%len(conditions)
        for name,threshold in conditions[offset:]+conditions[:offset]:
            target=folder/f'{name}.json'
            if a.resume and target.exists() and json.loads(target.read_text()).get('status')=='passed':
                record=json.loads(target.read_text())
            else:
                print('WARMUP',round_number,name,flush=True)
                warm=run(a.binary,a.data,folder,name,threshold,1,mtry,a.seed,True,threads=a.threads)
                print('WARMUP DONE',name,'grow seconds',warm['grow_seconds'],flush=True)
                print('START',round_number,name,flush=True)
                record=run(a.binary,a.data,folder,name,threshold,a.trees,mtry,a.seed,threads=a.threads)
            signature=(record['model_sha256'],record['metrics']['cuda_split_calls']+record['metrics']['ranger_split_calls'])
            if expected is None: expected=signature
            assert signature==expected, f'Forest or number of split searches differs: {round_number}/{name}'
            print('DONE',round_number,name,record['grow_seconds'],'GPU',record['metrics']['cuda_split_calls'],
                  'native',record['metrics']['ranger_split_calls'],flush=True)
    render(a.output,conditions,a.rounds)
    (a.output/'completion.json').write_text(json.dumps(dict(status='passed',runs=len(conditions)*a.rounds,
                                                        model_sha256=expected[0],split_searches=expected[1]),indent=2)+'\n')


if __name__=='__main__':
    main()
