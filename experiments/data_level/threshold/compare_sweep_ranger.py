"""Compare the completed one-run threshold sweep with a matching native ranger run."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import csv
import json
import math
import os

import sweep_data_level_threshold as sweep

gpu = sweep.gpu
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / 'results/data_level/data_level_sweep_5k_100k_worker1'


def main(extra_output=None):
    destination = Path(extra_output) if extra_output else OUTPUT
    config = json.loads((OUTPUT / 'manifest.json').read_text())
    completion = json.loads((OUTPUT / 'completion.json').read_text())
    assert completion['status'] == 'passed' and completion['thresholds'] == 20
    assert gpu.sha(Path(config['binary'])) == config['binary_sha256']
    assert gpu.sha(Path(config['dataset'])) == config['data_sha256']
    records = []
    for threshold in sweep.THRESHOLDS:
        record = json.loads((OUTPUT / f'threshold_{threshold:06d}/cuda.json').read_text())
        sweep.validate(record, threshold, config)
        assert record['model_sha256'] == completion['model_sha256']
        assert record['confusion_sha256'] == completion['confusion_sha256']
        records.append(record)

    thresholds = list(sweep.THRESHOLDS)
    if extra_output:
        extra_config = json.loads((destination/'manifest.json').read_text())
        for key in config:
            if key != 'thresholds':
                assert extra_config[key] == config[key]
        for threshold in extra_config['thresholds']:
            assert threshold not in thresholds
            record = json.loads((destination/f'threshold_{threshold:06d}/cuda.json').read_text())
            sweep.validate(record, threshold, config)
            assert record['model_sha256'] == completion['model_sha256']
            assert record['confusion_sha256'] == completion['confusion_sha256']
            records.append(record)
            thresholds.append(threshold)

    folder = OUTPUT / 'ranger_baseline_single_run'
    path = folder / 'ranger.json'
    if path.exists():
        baseline = json.loads(path.read_text())
        assert baseline['status'] == 'passed', 'Inspect incomplete baseline before retrying'
    else:
        folder.mkdir(exist_ok=False)
        command = records[0]['command'].copy()
        command[command.index('--outprefix') + 1] = str(folder / 'ranger')
        baseline = {key: records[0][key] for key in (
            'data_sha256', 'binary_sha256', 'seed', 'traversal', 'trees',
            'max_depth', 'mtry', 'bootstrap', 'cpu_workers')}
        baseline.update(status='running', backend='ranger', command=command,
                        runs=1, warmup_runs=0)
        sweep.save_json(path, baseline)
        env = dict(os.environ, PP_RF_BACKEND='ranger', PP_RF_TRAVERSAL='dfs',
                   PP_RF_PROFILE='0', PP_RF_PROGRESS='1', PP_RF_CUDA_THRESHOLD='0')
        try:
            run = gpu.run_live(command, env=env, log_path=folder/'ranger.stdout', timeout=None)
            baseline['returncode'] = run.returncode
            assert run.returncode == 0, 'Native ranger process failed'
            metrics = next(json.loads(line[len('PP_METRICS '):]) for line in run.stdout.splitlines()
                           if line.startswith('PP_METRICS '))
            model, confusion = folder/'ranger.forest', folder/'ranger.confusion'
            baseline.update(metrics=metrics, model_sha256=gpu.sha(model),
                            confusion_sha256=gpu.sha(confusion),
                            oob_error=float(confusion.read_text().splitlines()[0].rsplit(':', 1)[1]))
            assert baseline['model_sha256'] == completion['model_sha256']
            assert baseline['confusion_sha256'] == completion['confusion_sha256']
            baseline['status'] = 'passed'
        except Exception as error:
            baseline.update(status='failed', error=str(error))
            raise
        finally:
            sweep.save_json(path, baseline)

    assert baseline['backend'] == baseline['metrics']['backend'] == 'ranger'
    assert baseline['model_sha256'] == completion['model_sha256']
    assert baseline['confusion_sha256'] == completion['confusion_sha256']
    for key in ('data_sha256', 'binary_sha256', 'seed', 'traversal', 'trees',
                'max_depth', 'mtry', 'bootstrap', 'cpu_workers'):
        assert baseline[key] == records[0][key]
    metrics = baseline['metrics']
    assert metrics['cuda_split_calls'] == metrics['split_calls'] == 0
    assert metrics['ranger_split_calls'] == completion['split_searches']
    assert metrics['workers_used'] == 1 and metrics['trees_completed'] == 100
    assert math.isfinite(metrics['grow_ms']) and metrics['grow_ms'] > 0
    (folder/'ranger.forest').unlink(missing_ok=True)
    sweep.save_json(folder/'model_retention.json', dict(model_retained=False,
                    model_sha256=baseline['model_sha256']))

    seconds = metrics['grow_ms']/1000
    rows = []
    for label, threshold, record in [('Ranger CPU', None, baseline)] + [
        (f'CUDA if node > {t//1000}k', t, r) for t, r in zip(thresholds, records)]:
        grow = record['metrics']['grow_ms']/1000
        rows.append(dict(setting=label, threshold=threshold, grow_seconds=grow,
                         total_seconds=record['metrics']['total_ms']/1000,
                         speedup_vs_ranger=seconds/grow, runs=1,
                         gpu_best_split_calls=record['metrics']['cuda_split_calls'],
                         ranger_best_split_calls=record['metrics']['ranger_split_calls'],
                         oob_error=record['oob_error'], model_sha256=record['model_sha256']))
    with (destination/'ranger_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    os.environ.setdefault('MPLCONFIGDIR', str(sweep.ROOT/'build/data-level/matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax, count_ax) = plt.subplots(2, 1, figsize=(max(18, len(rows)*.8), 9.5),
                                     sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    values = [r['grow_seconds'] for r in rows]
    ax.plot(range(len(rows)), values, '-o', color='#168a84', linewidth=2, markersize=5,
            label='Measured forest growth time (one run per setting)')
    ax.scatter([0], [seconds], color='#6b7280', s=70, zorder=4)
    ax.axhline(seconds, color='#6b7280', linestyle='--', linewidth=1.3,
               label=f'Ranger CPU reference: {seconds:.2f} s')
    best = min(range(1, len(rows)), key=lambda i: values[i])
    ax.scatter([best], [values[best]], color='#c4473d', s=70, zorder=5,
               label=f'Lowest observed: {rows[best]["threshold"]//1000}k, '
                     f'{values[best]:.2f} s ({rows[best]["speedup_vs_ranger"]:.2f}×)')
    for i, value in enumerate(values):
        ax.annotate(f'{value:.2f}', (i, value), xytext=(0, 10), textcoords='offset points',
                    ha='center', fontsize=8)
    labels = ['Ranger\nCPU'] + [f'CUDA if\nnode > {t//1000}k' for t in thresholds]
    count_ax.set_xticks(range(len(rows)), labels, rotation=45, ha='right', fontsize=9)
    ax.set_xlim(-.5, len(rows)-.5)
    ax.set_ylim(0, max(values)*1.25)
    ax.set_ylabel('Forest growth time (seconds)', fontsize=12)
    ax.set_title('Covertype: native ranger / CUDA data-level threshold\n'
                 '581,012 rows · 54 features · 100 trees · mtry=7 · CPU worker=1 · one run per setting',
                 fontsize=15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc='lower left', fontsize=9)
    counts = [r['gpu_best_split_calls'] for r in rows]
    count_ax.plot(range(1, len(rows)), counts[1:], '-o', color='#a76419', markersize=4)
    count_ax.scatter([0], [0], color='#6b7280', s=40, zorder=4)
    for i, count in enumerate(counts):
        count_ax.annotate(f'{count:,}', (i, count), xytext=(0, 8 + (i % 2)*7),
                          textcoords='offset points', ha='center', fontsize=7)
    count_ax.set_ylim(0, max(counts)*1.2)
    count_ax.set_ylabel('GPU best split calls', fontsize=12)
    count_ax.set_xlabel('Split-search setting (categorical; thresholds shown in thousands)')
    count_ax.spines[['top', 'right']].set_visible(False)
    count_ax.grid(alpha=.2)
    count_ax.set_axisbelow(True)
    fig.text(.5, .012, 'Node ≤ threshold: native ranger. Data loading, global preprocessing, '
             'initial GPU upload, OOB and model I/O excluded. No error bars: single runs.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(destination/f'ranger_comparison_line.{ext}', dpi=200)
    plt.close(fig)
    report = '# Native ranger versus the one-run CUDA threshold sweep\n\n'
    report += f'All {len(rows)} settings use full Covertype, 100 trees, mtry=7, one CPU worker, '
    report += 'seed=42, bootstrap, DFS, unlimited depth, minbucket=1, sample fraction=1, OOB enabled. '
    report += 'Each setting has one measured run and no warmup. Threshold measurements reuse '
    report += 'the completed 5k–100k sweep and any requested additional thresholds; native ranger is measured separately with the same '
    report += 'binary, dataset and CLI arguments. This does not use the earlier three-round average.\n\n'
    report += 'Time is PP_METRICS.grow_ms / 1000. CSV loading, global preprocessing, initial '
    report += 'GPU upload, OOB and model output are excluded. Dashed line repeats the single '
    report += 'CPU reference value, not additional CPU measurements. Adjacent categories are '
    report += 'connected for display; Ranger CPU has no numerical threshold.\n\n'
    report += 'The lower panel shows actual CUDA best-split calls (not kernel launches), '
    report += 'summed over all 100 trees. Native ranger has zero GPU calls.\n\n'
    report += '| Setting | Growth (s) | Speedup vs ranger | GPU best split calls |\n|---|---:|---:|---:|\n'
    for row in rows:
        report += f'| {row["setting"]} | {row["grow_seconds"]:.6f} | {row["speedup_vs_ranger"]:.3f}× | {row["gpu_best_split_calls"]} |\n'
    report += '\nAll serialized forests and OOB outputs have identical SHA256 hashes. '
    report += 'Single-run differences do not establish a statistically optimal threshold.\n'
    if (OUTPUT/'ranger_baseline_interrupted_attempts').exists():
        report += '\nAn incomplete CPU attempt inside the execution sandbox was stopped to '
        report += 'match the unrestricted execution context of the CUDA sweep. Its record is '
        report += 'retained in ranger_baseline_interrupted_attempts and excluded from this figure.\n'
    (destination/'ranger_comparison.md').write_text(report)
    sweep.save_json(destination/'ranger_comparison_verification.json', dict(status='passed',
                    settings=len(rows), runs_per_setting=1, ranger_gpu_calls=0,
                    model_sha256=completion['model_sha256'],
                    confusion_sha256=completion['confusion_sha256'],
                    best_setting=rows[best], ranger_seconds=seconds))
    print(f'COMPARISON COMPLETE: ranger={seconds:.6f}s; best={rows[best]}', flush=True)


if __name__ == '__main__':
    main()
