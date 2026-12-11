"""One measured fit per threshold: CudaTree hybrid and serial four-opt data-level.

Run from the repository root with PPfinal Python. CudaTree uses its own Python
environment. Existing successful settings are verified and resumed, never rerun.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'cpp_version/data_level/scripts'))
from project_paths import ROOT
import gpu_common as gpu
import sweep_data_level_threshold as sweep

THRESHOLDS = [5000] + list(range(10000, 100001, 10000)) + [200000, 300000, 400000, 500000]
SAVE = sweep.save_json


def read(path):
    return json.loads(path.read_text())


def historical(folder):
    source = folder / 'data_level_extra_200k_500k_worker1/ranger_comparison.csv'
    with source.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 25
    assert [int(r['threshold']) for r in rows[1:]] == list(range(5000,100001,5000)) + [200000,300000,400000,500000]
    for row in rows:
        assert row['model_sha256'] == rows[0]['model_sha256']
    return source, [rows[0]] + [r for r in rows[1:] if int(r['threshold']) in THRESHOLDS]


def render(output):
    config = read(output / 'manifest.json')
    old = config['historical_rows']
    rows = []
    for i, t in enumerate(THRESHOLDS):
        for method in ('four', 'hybrid'):
            path = output / f'{method}_{t:06d}' / f'{method}.json'
            if not path.exists():
                continue
            r = read(path)
            if r['status'] not in ('passed', 'ok'):
                continue
            m = r.get('metrics', {})
            d = r.get('details', {})
            rows.append(dict(method=method, threshold=t,
                seconds=m['grow_ms']/1000 if method == 'four' else r['train_seconds'],
                timing_scope='Forest::grow' if method == 'four' else 'hybrid.fit',
                cuda_split_calls=m.get('cuda_split_calls'), ranger_split_calls=m.get('ranger_split_calls'),
                gpu_trees=d.get('gpu_trees'), cpu_trees=d.get('cpu_trees'),
                total_seconds=m.get('total_ms', 0)/1000 if method == 'four' else r['train_seconds'],
                source=str(path)))
    with (output / 'comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['method','threshold','seconds'])
        writer.writeheader()
        writer.writerows(rows)
    SAVE(output / 'summary.json', rows)
    os.environ.setdefault('MPLCONFIGDIR', str(output / 'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax, calls, trees) = plt.subplots(3, 1, figsize=(24, 13), sharex=True,
        gridspec_kw={'height_ratios': [2.7, 1.1, .8]})
    x = list(range(1, len(THRESHOLDS)+1))
    baseline = float(old[0]['grow_seconds'])
    ax.axhline(baseline, color='#6b7280', ls='--', label=f'Original ranger reference: {baseline:.2f} s (historical)')
    ax.scatter([0], [baseline], color='#6b7280', zorder=4)
    ax.annotate(f'{baseline:.2f}', (0, baseline), xytext=(0, 8), textcoords='offset points', ha='center')
    ax.plot(x, [float(r['grow_seconds']) for r in old[1:]], '-o', color='#168a84',
        label='Original data-level + ranger: grow time (historical attachment data)', markersize=5)
    calls.plot(x, [int(r['gpu_best_split_calls']) for r in old[1:]], '-o',
        color='#168a84', label='Original data-level GPU split calls', markersize=4)
    for method, color, label, marker in (
        ('four', '#e68121', '4 optimizations + native ranger: grow time (new)', 's'),
        ('hybrid', '#7554a3', 'CudaTree hybrid: fit time including initialization (new)', '^')):
        selected = [r for r in rows if r['method'] == method]
        xx = [THRESHOLDS.index(r['threshold']) + 1 for r in selected]
        yy = [r['seconds'] for r in selected]
        ax.plot(xx, yy, '-'+marker, color=color, label=label, markersize=5)
        for j, v in zip(xx, yy):
            ax.annotate(f'{v:.1f}', (j, v), xytext=(0, -15 if method=='hybrid' else 8),
                textcoords='offset points', ha='center', fontsize=8, color=color)
        if selected:
            best = min(selected, key=lambda r:r['seconds'])
            j = THRESHOLDS.index(best['threshold']) + 1
            ax.scatter([j], [best['seconds']], facecolors='none', edgecolors=color, s=160, linewidths=2, zorder=5)
        if method == 'four':
            calls.plot(xx, [r['cuda_split_calls'] for r in selected], '--s', color=color,
                label='4 optimizations GPU split calls', markersize=4)
        else:
            trees.plot(xx, [r['gpu_trees'] for r in selected], '-^', color=color, label='CudaTree GPU trees')
            trees.plot(xx, [r['cpu_trees'] for r in selected], '-v', color='#af71ac', label='sklearn CPU trees')
    fresh = output / 'ranger_reference/ranger.json'
    if fresh.exists() and read(fresh)['status'] == 'passed':
        seconds = read(fresh)['metrics']['grow_ms']/1000
        ax.axhline(seconds, color='#555555', ls=':', label=f'Fresh ranger reference: {seconds:.2f} s (new)')
    combined = [dict(method='original_data_level', threshold=int(r['threshold']),
        seconds=float(r['grow_seconds']), timing_scope='Forest::grow (historical)',
        cuda_split_calls=int(r['gpu_best_split_calls']), ranger_split_calls=int(r['ranger_best_split_calls']),
        gpu_trees=None, cpu_trees=None, total_seconds=float(r['total_seconds']),
        source=config['historical_source']) for r in old[1:]] + rows
    combined.append(dict(method='ranger_historical', threshold=None, seconds=baseline,
        timing_scope='Forest::grow (historical)', cuda_split_calls=0,
        ranger_split_calls=int(old[0]['ranger_best_split_calls']), gpu_trees=None, cpu_trees=None,
        total_seconds=float(old[0]['total_seconds']), source=config['historical_source']))
    if fresh.exists() and read(fresh)['status']=='passed':
        m = read(fresh)['metrics']
        combined.append(dict(method='ranger_fresh', threshold=None, seconds=m['grow_ms']/1000,
            timing_scope='Forest::grow', cuda_split_calls=0, ranger_split_calls=m['ranger_split_calls'],
            gpu_trees=None, cpu_trees=None, total_seconds=m['total_ms']/1000, source=str(fresh)))
    with (output/'comparison_all_methods.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    ax.set_ylim(bottom=0)
    ax.set_ylabel('Forest construction time (seconds)')
    ax.legend(loc='lower left', fontsize=9, ncol=2)
    ax.set_title('Covertype: threshold sweep — original data-level, 4 optimizations, CudaTree hybrid\n'
        '581,012 rows · 54 features · 100 trees · mtry=7 · bootstrap · seed=42 · one measured run per setting\n'
        f'New measurements completed: {len(rows)}/{2*len(THRESHOLDS)}', fontsize=17)
    calls.set_ylabel('GPU split-search calls\n(data-level only)')
    calls.legend(fontsize=9)
    calls.set_ylim(bottom=0)
    trees.set_ylabel('Trees\n(hybrid only)')
    trees.set_ylim(0, 105)
    trees.legend(fontsize=9, loc='upper right', ncol=2)
    trees.set_xticks(range(len(THRESHOLDS)+1), ['Ranger\nCPU']+[f'{t//1000}k' for t in THRESHOLDS])
    trees.set_xlabel('Threshold (categorical spacing; thousands of node samples)')
    ax.set_xlim(-.5, len(THRESHOLDS)+.5)
    for a in (ax, calls, trees):
        a.spines[['top', 'right']].set_visible(False)
        a.grid(alpha=.18)
        a.set_axisbelow(True)
    fig.text(.5, .055, 'Data-level: node > threshold → GPU data-level; node ≤ threshold → native ranger. Four opts: workspace, block scan, integer ranks, block histogram.', ha='center', fontsize=10)
    fig.text(.5, .035, 'CudaTree threshold switches GPU DFS/BFS (not CPU/GPU); hybrid adds 1 sklearn CPU worker + 1 GPU host worker. Ranger/data-level use 1 CPU worker.', ha='center', fontsize=10)
    fig.text(.5, .015, 'Grow excludes global preparation, initial upload, OOB and model I/O; hybrid fit includes fit_init/upload. Hybrid has one warmup tree per setting. Single runs: no error bars.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, 1))
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'threshold_comparison.{ext}', dpi=170)
    plt.close(fig)
    report = ['# Covertype threshold 實驗', '',
        '保留附圖的既有 data-level 曲線，新增四項優化與 CudaTree hybrid；每個 threshold 各正式量一次。', '',
        '固定 581,012 rows、54 features、100 trees、mtry=7、seed=42、bootstrap。',
        '四項優化為 workspace、block scan、integer ranks、block histogram；features 逐一處理，未啟用額外 feature parallel 或 GPU preparation。', '',
        '## 比較方式', '',
        '- 原版與四項優化：節點 sample IDs 數量嚴格大於 threshold 才用 data-level，否則用 ranger 原生 SmallQ/LargeQ；bootstrap 重複 ID 也計入大小。',
        '- data-level 使用一個 CPU tree worker；建樹時間為 `grow_ms / 1000`，排除 CSV 讀取、全域前處理、初次 upload、OOB、模型輸出。',
        '- CudaTree hybrid 的 threshold 控制 GPU DFS/BFS；小節點不是轉交 ranger。它另外以一個 sklearn CPU worker 建立完整樹，與一個 GPU host worker 同時運作。',
        '- hybrid 計時為 `fit` wall time，包含 fit_init/upload 及排程，排除讀取 NumPy、暖機與 predict。每個門檻先以一棵完整 CudaTree GPU 樹暖機，不納入正式時間。',
        '- CudaTree 使用 float32 與其自己的 bootstrap／split 實作；CPU helpers 使用一般 Python 代替舊 Parakeet JIT，沒有宣稱重現原論文效能。',
        '- hybrid 的 CPU/GPU 樹數受執行排程影響，seed 並不保證樹數分配完全重現；training probe 僅做訓練資料 sanity check，不是測試準確率。',
        '- 兩個新方法依門檻交替先後量測，沒有同時執行 GPU 工作。原圖數字保留為歷史資料，另補一次新的 ranger baseline。',
        '- 單輪無誤差棒；最低觀測值不等於統計上最優門檻。不同計時邊界與 CPU 資源使 hybrid／data-level 比值不能當作同條件演算法加速比。', '',
        '## 實測秒數', '',
        '| Threshold | 原圖 data-level grow (s) | 四項優化 grow (s) | CudaTree hybrid fit (s) | hybrid GPU / CPU trees |',
        '|---:|---:|---:|---:|---:|']
    for i, t in enumerate(THRESHOLDS):
        a = next((r for r in rows if r['method']=='four' and r['threshold']==t), None)
        b = next((r for r in rows if r['method']=='hybrid' and r['threshold']==t), None)
        av = f"{a['seconds']:.6f}" if a else 'pending'
        bv = f"{b['seconds']:.6f}" if b else 'pending'
        n = f"{b['gpu_trees']} / {b['cpu_trees']}" if b else 'pending'
        report.append(f"| {t:,} | {float(old[i+1]['grow_seconds']):.6f} | {av} | {bv} | {n} |")
    report += ['', f'歷史 ranger grow：{baseline:.6f} 秒。']
    if fresh.exists() and read(fresh)['status']=='passed':
        report += [f"新 ranger grow：{read(fresh)['metrics']['grow_ms']/1000:.6f} 秒。"]
    for method in ('four','hybrid'):
        selected = [r for r in rows if r['method']==method]
        if selected:
            best = min(selected, key=lambda r:r['seconds'])
            report += [f"{method} 最低觀測值（已完成 {len(selected)}/{len(THRESHOLDS)}）：threshold={best['threshold']:,}，{best['seconds']:.6f} 秒。"]
    report += ['', '## 驗證與產物', '',
        '四項優化每次驗證模型 SHA256、OOB SHA256 與歷史 ranger 完全一致；GPU/ranger split 次數也須一致，且核對實際節點大小符合嚴格 threshold 邊界。',
        'CSV 與 NumPy features、列順序相同，標籤 1..7 對應到 0..6；見 `input_validation.json`。',
        '原始指令、stdout、metrics 保留在各方法／門檻目錄；森林完成 hash 檢查後移除以節省空間。',
        '設定、binary／data SHA256 見 `manifest.json`；完整完成狀態見 `completion.json`，逐項資料見 `comparison.csv`。',
        f"歷史曲線來源：`{config['historical_source']}`，SHA256 `{config['historical_sha256']}`。", '']
    if (output/'scope_change.json').exists():
        report += ['使用者於實驗途中指定只畫 5、10、20、30、40、50、60、70、80、90、100、200、300、400、500k。',
            '先前已量完、但不在新清單內的門檻仍保留原始紀錄，不納入這張圖與最低值比較；詳見 `scope_change.json`。', '']
    if (output/'gpu_observations.csv').exists():
        report += ['本輪各門檻間出現明顯耗時波動；曾觀測 GPU 時脈為 210 MHz 與 345 MHz。',
            '間歇性時脈快照不能證明變慢原因，未做時間校正；詳見 `gpu_observations.csv`。各點為當時環境的單次觀測，不能把差異全部歸因於 threshold。', '']
    (output/'report.md').write_text('\n'.join(report))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--historical-results', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--numpy-data', type=Path, required=True)
    p.add_argument('--hybrid-python', type=Path, required=True)
    p.add_argument('--binary', type=Path, default=ROOT/'build/data-level-four/pp_ranger_cli')
    p.add_argument('--render-only', action='store_true')
    a = p.parse_args()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if a.render_only:
        render(output)
        return
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source, old = historical(a.historical_results.resolve())
        source_hash = gpu.sha(source)
        config = dict(thresholds=THRESHOLDS, trees=100, mtry=7, samples=581012, features=54,
            seed=42, bootstrap=True, data=str(a.data.resolve()), data_sha256=gpu.sha(a.data),
            binary=str(a.binary.resolve()), binary_sha256=gpu.sha(a.binary),
            historical_source=str(source), historical_sha256=source_hash, historical_rows=old,
            numpy_x_sha256=gpu.sha(a.numpy_data/'x.npy'), numpy_y_sha256=gpu.sha(a.numpy_data/'y.npy'),
            hybrid_python=str(a.hybrid_python.resolve()),
            four_optimizations=['workspace','block scan','integer ranks','block histogram'],
            extra_feature_parallel=False, gpu_preparation=False, runs_per_setting=1,
            four_cpu_workers=1, hybrid_cpu_workers=1, hybrid_gpu_host_workers=1,
            four_warmup_trees=0, hybrid_warmup_trees_per_setting=1)
        assert config['data_sha256'] == read(a.historical_results/'data_level_sweep_5k_100k_worker1/manifest.json')['data_sha256']
        if (output/'manifest.json').exists():
            assert read(output/'manifest.json') == config, 'Resume configuration changed'
        SAVE(output/'manifest.json', config)
        subprocess.run(['nvidia-smi', '-q'], stdout=(output/'hardware.txt').open('w'), check=True)
        env = dict(os.environ, PP_RF_GPU_PREPARE='0', OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
        os.environ.update(env)
        for i, t in enumerate(THRESHOLDS):
            # Alternate method order by threshold, with no overlapping GPU work.
            for method in (('four','hybrid') if i % 2 == 0 else ('hybrid','four')):
                folder = output/f'{method}_{t:06d}'
                record = folder/f'{method}.json'
                if record.exists():
                    r = read(record)
                    assert r['status'] in ('passed','ok'), f'Inspect failed attempt: {record}'
                else:
                    assert not folder.exists(), f'Inspect incomplete attempt: {folder}'
                    SAVE(output/'progress.json', dict(status='running', threshold=t, method=method,
                        completed=sum((output/f'{m}_{n:06d}'/f'{m}.json').exists()
                                      for m in ('four','hybrid') for n in THRESHOLDS),
                        total=2*len(THRESHOLDS), updated_utc=datetime.now(timezone.utc).isoformat()))
                    print(f'START {method} threshold={t}', flush=True)
                    if method == 'four':
                        args = gpu.parser('four-opt threshold').parse_args(['--data', str(a.data.resolve()),
                            '--binary', str(a.binary.resolve()), '--trees','100','--mtry','7',
                            '--node-threshold',str(t),'--output',str(folder)])
                        data, prepared = gpu.prepare(args, 'four_threshold')
                        r = gpu.train(args, data, prepared, 'four')
                    else:
                        folder.mkdir()
                        cmd = [str(a.hybrid_python), str(ROOT/'experiments/data_level/cudatree/benchmark_worker.py'),
                            '--method','hybrid','--rows','581012','--trees','100','--mtry','7','--threads','1',
                            '--seed','42','--bfs-threshold',str(t),'--data-dir',str(a.numpy_data.resolve()),
                            '--output',str(record)]
                        SAVE(folder/'command.json', cmd)
                        with (folder/'hybrid.stdout').open('w') as log:
                            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                        r = read(record)
                if method == 'four':
                    sweep.validate(r, t, config)
                    assert r['model_sha256'] == old[0]['model_sha256']
                    expected = old[i+1]
                    assert r['metrics']['cuda_split_calls'] == int(expected['gpu_best_split_calls'])
                    assert r['metrics']['ranger_split_calls'] == int(expected['ranger_best_split_calls'])
                    expected_oob = read(a.historical_results/'data_level_sweep_5k_100k_worker1/completion.json')['confusion_sha256']
                    assert r['confusion_sha256'] == expected_oob
                    (folder/'four.forest').unlink(missing_ok=True)
                    seconds = r['metrics']['grow_ms']/1000
                else:
                    assert r['status']=='ok' and r['trees']==100 and r['threads']==1 and r['mtry']==7
                    assert r['details']['bfs_threshold']==t
                    assert r['details']['gpu_trees'] + r['details']['cpu_trees']==100
                    seconds = r['train_seconds']
                render(output)
                print(f'DONE {method} threshold={t}: {seconds:.6f}s', flush=True)
        # Fresh reference separates a changed machine state from algorithm gains.
        folder = output/'ranger_reference'
        path = folder/'ranger.json'
        if not path.exists():
            folder.mkdir()
            r = read(output/'four_005000/four.json')
            cmd = r['command'].copy()
            cmd[cmd.index('--outprefix')+1] = str(folder/'ranger')
            run = gpu.run_live(cmd, env=dict(env, PP_RF_BACKEND='ranger', PP_RF_TRAVERSAL='dfs',
                PP_RF_PROFILE='0', PP_RF_PROGRESS='1', PP_RF_CUDA_THRESHOLD='0'),
                log_path=folder/'ranger.stdout', timeout=None)
            assert run.returncode == 0
            metrics = next(json.loads(line[len('PP_METRICS '):]) for line in run.stdout.splitlines() if line.startswith('PP_METRICS '))
            assert gpu.sha(folder/'ranger.forest') == old[0]['model_sha256']
            assert gpu.sha(folder/'ranger.confusion') == read(output/'four_005000/four.json')['confusion_sha256']
            SAVE(path, dict(status='passed', command=cmd, metrics=metrics, model_sha256=gpu.sha(folder/'ranger.forest')))
            (folder/'ranger.forest').unlink()
        render(output)
        SAVE(output/'completion.json', dict(status='passed', new_threshold_runs=2*len(THRESHOLDS),
            new_ranger_runs=1, historical_threshold_runs=len(THRESHOLDS), thresholds=THRESHOLDS,
            model_sha256=old[0]['model_sha256'], completed_utc=datetime.now(timezone.utc).isoformat()))
        SAVE(output/'progress.json', dict(status='passed', completed=2*len(THRESHOLDS), total=2*len(THRESHOLDS)))
        print(f'COMPLETE: {2*len(THRESHOLDS)} threshold fits + 1 fresh ranger baseline', flush=True)


if __name__ == '__main__':
    main()
