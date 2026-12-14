"""Export benchmark measurements as a paper-style table and Markdown report."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import csv
import json
import os


def main():
    os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'build/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(sys.argv[1])
    manifest = json.loads((folder/'manifest.json').read_text())
    methods = ['wiserf','sklearn','ranger','gpu','hybrid']
    labels = ['wiseRF','scikit-learn','ranger','CudaTree GPU\nDFS → BFS','CPU + GPU\nsklearn + CudaTree']
    results = [json.loads((folder/f'{m}.json').read_text()) if (folder/f'{m}.json').exists()
               else dict(method=m,status='not_run') for m in methods]
    rounds = manifest.get('rounds', 1)
    times = [r.get('train_seconds') if r.get('status')=='ok' else None for r in results]
    cells = [f'{v:,.2f}s' if v is not None else 'N/A' for v in times]
    with (folder/'summary.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset','samples','features','trees','mtry']+methods)
        writer.writerow(['covertype',manifest['samples'],54,manifest['trees'],manifest['mtry']]+times)
    with (folder/'rounds.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method','round','train_seconds','cpu_workers','cpu_trees','gpu_trees'])
        for result in results:
            for run in result.get('runs', [result]):
                detail = run.get('details', {})
                writer.writerow([run['method'],run.get('round',1),run.get('train_seconds'),
                                 detail.get('cpu_workers',run.get('threads')),
                                 detail.get('cpu_trees'),detail.get('gpu_trees')])
    with (folder/'statistics.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method','rounds','mean_seconds','sample_stdev_seconds','min_seconds','max_seconds'])
        for result in results:
            writer.writerow([result['method'],result.get('rounds',1),result.get('train_seconds'),
                             result.get('stdev_seconds',0),result.get('min_seconds',result.get('train_seconds')),
                             result.get('max_seconds',result.get('train_seconds'))])
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':14})
    fig, ax = plt.subplots(figsize=(14,3.3))
    ax.axis('off')
    centers = [.09,.255,.405,.535,.70,.895]
    for x, label in zip(centers,['DATASET']+labels):
        ax.text(x,.77,label,ha='center',va='center',transform=ax.transAxes)
    values = ['covertype']+cells
    best = min([v for v in times if v is not None],default=None)
    for index,(x,value) in enumerate(zip(centers,values)):
        bold = index>0 and times[index-1] is not None and times[index-1]==best
        ax.text(x,.48,value,ha='center',va='center',weight='bold' if bold else 'normal',transform=ax.transAxes)
    for y,lw in [(.94,2.0),(.61,.8),(.32,1.0)]:
        ax.plot([.015,.99],[y,y],color='black',lw=lw,transform=ax.transAxes)
    for x in [.175,.605,.80]:
        ax.plot([x,x],[.32,.90],color='black',lw=.65,transform=ax.transAxes)
    subtitle = f"Random Forest Training Times — {manifest['samples']:,} samples, 54 features, {manifest['trees']} trees, mtry {manifest['mtry']}"
    ax.text(.5,.13,subtitle,ha='center',va='center',fontsize=12,transform=ax.transAxes)
    worker_label = f"{manifest['threads']} worker" + ('s' if manifest['threads'] != 1 else '')
    ax.text(.5,.01,f"CPU: i5-11300H ({worker_label}) · GPU: RTX 3060 Laptop · mean of {rounds} round(s)",
            ha='center',va='center',fontsize=10,transform=ax.transAxes)
    ax.text(.5,-.10,'wiseRF 1.1 (paper: 1.5.11) · CudaTree CPU helpers use Python · bootstrap semantics differ',
            ha='center',va='center',fontsize=9,transform=ax.transAxes)
    cpu_worker_label = f"{manifest['threads']} CPU training worker" + ('s' if manifest['threads'] != 1 else '')
    ax.text(.5,-.18,f"Hybrid: {cpu_worker_label} + 1 GPU host worker",
            ha='center',va='center',fontsize=9,transform=ax.transAxes)
    for suffix in ['png','pdf','svg']:
        fig.savefig(folder/f'training_times.{suffix}',dpi=200,bbox_inches='tight',facecolor='white')
    headers = ['Dataset']+[s.replace('\n',' ') for s in labels]
    report = '# Covertype Random Forest training times\n\n'
    report += '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'
    report += '| covertype | '+' | '.join(cells)+' |\n\n'
    report += f"{manifest['samples']:,} rows; 54 predictors; {manifest['trees']} trees; mtry={manifest['mtry']} ({manifest.get('mtry_rule','explicit')}); seed={manifest['seed']}; bootstrap enabled. Table shows the arithmetic mean of {rounds} round(s).\n\n"
    report += manifest['timing']+'\n\n'+manifest['cpu_gpu']+'\n\n'
    hybrid = results[-1].get('details', {})
    if 'cpu_trees' in hybrid:
        report += f"Measured allocation: CPU {hybrid['cpu_trees']} trees; GPU {hybrid['gpu_trees']} trees.\n\n"
    if rounds > 1:
        report += 'Per-round training seconds and sample standard deviation:\n\n'
        report += '| Method | '+' | '.join(f'Round {r}' for r in range(1,rounds+1))+' | Mean | Sample SD |\n'
        report += '|'+'|'.join(['---']*(rounds+3))+'|\n'
        for result in results:
            measurements = [f"{r['train_seconds']:.6f}" for r in result.get('runs',[]) if r['status']=='ok']
            report += '| '+result['method']+' | '+' | '.join(measurements)+f" | {result.get('train_seconds',float('nan')):.6f} | {result.get('stdev_seconds',float('nan')):.6f} |\n"
        report += '\n'
        for run in results[-1].get('runs', []):
            detail = run.get('details', {})
            if 'cpu_trees' in detail:
                report += f"CPU+GPU round {run['round']}: CPU {detail['cpu_trees']} trees / GPU {detail['gpu_trees']} trees, CPU workers={detail['cpu_workers']}.\n\n"
        report += manifest.get('round_order','')+'\n\n'
    report += 'Limitations:\n\n'+'\n'.join('- '+x for x in manifest['caveats'])+'\n\n'
    report += 'CPU: '+manifest['cpu']+'. GPU: RTX 3060 Laptop GPU (6 GB).\n\n'
    report += 'Software versions:\n\n'+'\n'.join(
        '- '+r['method']+': '+r.get('version',r['status']) for r in results)+'\n\n'
    report += 'Per-method JSON and logs retain versions, validation probes and timing details. '
    report += 'Training probe accuracy is not held-out test accuracy. GPU+CPU tree allocation depends on measured worker progress.\n'
    failed_attempts = list((folder/'failed_attempts').glob('round_*_attempt_*/*.json'))
    if failed_attempts:
        report += f'\nExcluded {len(failed_attempts)} incomplete formal attempt(s), retained under failed_attempts/. '
        report += 'Diagnostic runs in that directory are also excluded. Only successful complete fits '
        report += 'are included in the per-round statistics and mean.\n'
    (folder/'report.md').write_text(report)
    print(report)


if __name__ == '__main__':
    main()
