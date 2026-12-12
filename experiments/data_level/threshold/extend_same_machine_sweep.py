"""Complete a GPU-only Covertype sweep with the original data-level backend."""

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess

from compare_hybrid_four import ROOT, SAVE, THRESHOLDS, gpu, read, sweep, validate_gpu
from measure_gpu_prepared_ranger import METHODS as PREPARED_RANGER_METHODS


GPU_PREP_SERIES = (
    ('original_data_level_gpu_prep', 'Ranger + original data-level · GPU node prep', '#00655f', 'D'),
    ('four_optimizations_gpu_prep', 'Ranger + four optimizations · GPU ranks and node prep', '#b34300', 's'),
    ('cudatree_data_level_gpu_prep', 'CudaTree + four optimizations · GPU ranks and direct DFS', '#503184', 'o'),
)
GPU_PREP_METHODS = {item[0] for item in GPU_PREP_SERIES}


def curve_style(method, highlight_gpu_prep):
    if method in GPU_PREP_METHODS:
        return dict(linestyle=(0, (6, 3)), linewidth=2.6, markersize=6.5,
                    markerfacecolor='white', markeredgewidth=1.4, zorder=4)
    return dict(linewidth=1.8, markersize=4.5, alpha=.65 if highlight_gpu_prep else 1)


def read_measurement(path, partial):
    if not partial:
        return read(path)
    try:
        return read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        # A live benchmark may still be writing this record.
        return None


def validate_original(record, threshold, config, four, ranger):
    sweep.validate(record, threshold, config)
    assert record['model_sha256'] == four['model_sha256'] == ranger['model_sha256']
    assert record['confusion_sha256'] == four['confusion_sha256']
    metrics = record['metrics']
    for key in ('cuda_split_calls', 'ranger_split_calls', 'cuda_min_node_samples', 'ranger_max_node_samples'):
        assert metrics[key] == four['metrics'][key], f'{threshold}: {key} changed'


def measure(source, output, original_binary, max_new_runs):
    config = read(source/'manifest.json')
    assert config['cudatree_method'] == 'gpu' and config['thresholds'] == THRESHOLDS
    assert read(source/'completion.json')['status'] == 'passed'
    ranger = read(source/'ranger_reference/ranger.json')
    assert ranger['status'] == 'passed' and ranger['metrics']['cuda_split_calls'] == 0
    assert ranger['metrics']['backend'] == 'ranger' and ranger['metrics']['trees_completed'] == config['trees']
    for threshold in THRESHOLDS:
        validate_gpu(read(source/f'gpu_{threshold:06d}/gpu.json'), threshold)
        record = read(source/f'four_{threshold:06d}/four.json')
        sweep.validate(record, threshold, config)
        assert record['model_sha256'] == ranger['model_sha256']

    data = Path(config['data'])
    assert gpu.sha(data) == config['data_sha256']
    for key in ('cuda_device_order', 'cuda_visible_devices'):
        assert os.environ.get(key.upper()) == config[key], f'Use the original CUDA device selection: {key}'
    device = subprocess.check_output([config['cudatree_python'], '-c',
        'import pycuda.autoinit as cuda; print(cuda.device.name(), cuda.device.pci_bus_id())'], text=True).strip()
    assert device == (source/'cudatree_preflight.txt').read_text().splitlines()[0], 'GPU differs from the prior sweep'

    original_sha = gpu.sha(original_binary)
    assert original_sha != config['binary_sha256'], 'Use the separate original-backend build'
    original_config = dict(config, binary_sha256=original_sha)
    manifest = dict(source=str(source), source_manifest_sha256=gpu.sha(source/'manifest.json'),
        thresholds=THRESHOLDS, trees=config['trees'], samples=config['samples'], features=config['features'],
        seed=config['seed'], mtry=config['mtry'], bootstrap=config['bootstrap'], runs_per_setting=1,
        data_sha256=config['data_sha256'], original_binary=str(original_binary),
        original_binary_sha256=original_sha, four_binary_sha256=config['binary_sha256'],
        original_gpu_optimizations=[], gpu_preparation=False, device=device,
        cuda_device_order=config['cuda_device_order'], cuda_visible_devices=config['cuda_visible_devices'])
    manifest_path = output/'manifest.json'
    if manifest_path.exists():
        assert read(manifest_path) == manifest, 'Resume configuration changed'
    SAVE(manifest_path, manifest)
    os.environ.update(PP_RF_GPU_PREPARE='0', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                      MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    new_runs = 0
    for index, threshold in enumerate(THRESHOLDS, 1):
        folder = output/f'original_{threshold:06d}'
        path = folder/'original.json'
        if path.exists():
            record = read(path)
        else:
            if max_new_runs and new_runs >= max_new_runs:
                print(f'PAUSED: {index-1}/{len(THRESHOLDS)} original thresholds verified', flush=True)
                return False
            print(f'START {index}/{len(THRESHOLDS)} original threshold={threshold}', flush=True)
            args = gpu.parser(__doc__).parse_args(['--data', str(data), '--binary', str(original_binary),
                '--trees', str(config['trees']), '--mtry', str(config['mtry']), '--seed', str(config['seed']),
                '--node-threshold', str(threshold), '--output', str(folder)])
            record = gpu.train(args, *gpu.prepare(args, 'original_threshold'), 'original')
            new_runs += 1
        four = read(source/f'four_{threshold:06d}/four.json')
        validate_original(record, threshold, original_config, four, ranger)
        (folder/'original.forest').unlink(missing_ok=True)
        print(f'DONE {index}/{len(THRESHOLDS)} original threshold={threshold}: '
              f"{record['metrics']['grow_ms']/1000:.6f}s", flush=True)
    SAVE(output/'measurements_complete.json', dict(status='passed', original_runs=len(THRESHOLDS),
         prior_threshold_runs=2*len(THRESHOLDS), ranger_runs=1, model_sha256=ranger['model_sha256']))
    return True


def render(source, output, split_profile=None, bootstrap_profile=None, replacement_profile=None,
           device_replacement_profile=None, ranger_gpu_prep=None, cudatree_gpu_prep=None,
           figures_output=None, partial=False):
    completion = read(output/'measurements_complete.json')
    assert completion['status'] == 'passed' and completion['original_runs'] == len(THRESHOLDS)
    manifest = read(output/'manifest.json')
    assert manifest['source_manifest_sha256'] == gpu.sha(source/'manifest.json')
    expected = dict(read(source/'manifest.json'), binary_sha256=manifest['original_binary_sha256'])
    destination = figures_output or device_replacement_profile or replacement_profile or bootstrap_profile or output
    destination.mkdir(parents=True, exist_ok=True)
    bootstrap_mode = 'unique'
    if bootstrap_profile:
        profile_config = read(bootstrap_profile/'cudatree_manifest.json')
        assert profile_config['source_manifest_sha256'] == manifest['source_manifest_sha256']
        assert profile_config['device'] == manifest['device'] and profile_config['thresholds'] == THRESHOLDS
        assert profile_config['dfs_split_timing'] and profile_config['bootstrap_mode'] == 'with-replacement'
        bootstrap_mode = profile_config['bootstrap_mode']
    ranger = read(source/'ranger_reference/ranger.json')
    rows = []
    checks = []
    split_rows = []
    gpu_prep_checks = []
    for threshold in THRESHOLDS:
        original = read(output/f'original_{threshold:06d}/original.json')
        four = read(source/f'four_{threshold:06d}/four.json')
        validate_original(original, threshold, expected, four, ranger)
        for method, record in (('original_data_level', original), ('four_optimizations', four)):
            metrics = record['metrics']
            split_ms = metrics['split_wall_ms']
            assert math.isfinite(split_ms) and 0 < split_ms <= metrics['grow_ms']
            split_rows.append(dict(method=method, threshold=threshold,
                                   split_wall_seconds=split_ms/1000,
                                   split_calls=metrics['cuda_split_calls'], timing_scope='CudaSplitter::split'))
            rows.append(dict(method=method, threshold=threshold, seconds=metrics['grow_ms']/1000,
                        timing_scope='Forest::grow', cuda_split_calls=metrics['cuda_split_calls'],
                        ranger_split_calls=metrics['ranger_split_calls'], gpu_trees='', cpu_trees=''))
        cudatree_path = (bootstrap_profile/f'cudatree_{threshold:06d}/cudatree.json' if bootstrap_profile
                         else source/f'gpu_{threshold:06d}/gpu.json')
        cudatree = read(cudatree_path)
        validate_gpu(cudatree, threshold)
        assert cudatree['details'].get('bootstrap_mode', 'unique') == bootstrap_mode
        rows.append(dict(method='cudatree_gpu', threshold=threshold, seconds=cudatree['train_seconds'],
                    timing_scope='fit including initialization/upload', cuda_split_calls='',
                    ranger_split_calls='', gpu_trees=100, cpu_trees=0))
        checks.append(dict(threshold=threshold, model_sha256=original['model_sha256'],
            confusion_sha256=original['confusion_sha256'], cuda_split_calls=original['metrics']['cuda_split_calls'],
            ranger_split_calls=original['metrics']['ranger_split_calls'],
            cuda_min_node_samples=original['metrics']['cuda_min_node_samples'],
            ranger_max_node_samples=original['metrics']['ranger_max_node_samples']))
    baseline = ranger['metrics']['grow_ms']/1000
    rows.append(dict(method='ranger', threshold='', seconds=baseline, timing_scope='Forest::grow',
                cuda_split_calls=0, ranger_split_calls=ranger['metrics']['ranger_split_calls'],
                gpu_trees='', cpu_trees=''))
    if split_profile:
        split_rows.extend(read_split_profiles(split_profile, bootstrap_profile or split_profile,
                                              expected, checks, bootstrap_mode))
    if replacement_profile:
        replacement = read(replacement_profile/'manifest.json')
        assert replacement['source_manifest_sha256'] == manifest['source_manifest_sha256']
        assert replacement['device'] == manifest['device'] and replacement['thresholds'] == THRESHOLDS
        assert replacement['bootstrap_mode'] == 'unique'
        replacement_completion = read(replacement_profile/'completion.json')
        assert replacement_completion['status'] == 'passed' and replacement_completion['measured_fits'] == 30
        shared_draws = replacement['shared_bootstrap_draws_sha256']
        assert replacement_completion['shared_bootstrap_draws_sha256'] == shared_draws
        variants = [('cudatree_unique_control', 'cudatree', replacement_profile),
                    ('cudatree_data_level', 'four_optimizations', replacement_profile)]
        if device_replacement_profile:
            device_profile = read(device_replacement_profile/'manifest.json')
            assert device_profile['source_manifest_sha256'] == manifest['source_manifest_sha256']
            assert device_profile['device'] == manifest['device'] and device_profile['thresholds'] == THRESHOLDS
            assert device_profile['bootstrap_mode'] == 'unique' and device_profile['data_level_device_input']
            assert device_profile['shared_bootstrap_draws_sha256'] == shared_draws
            device_completion = read(device_replacement_profile/'completion.json')
            assert device_completion['status'] == 'passed' and device_completion['measured_fits'] == len(THRESHOLDS)
            variants.append(('cudatree_data_level_device', 'four_optimizations', device_replacement_profile))
        if cudatree_gpu_prep:
            gpu_prep = read(cudatree_gpu_prep/'manifest.json')
            assert gpu_prep['source_manifest_sha256'] == manifest['source_manifest_sha256']
            assert gpu_prep['device'] == manifest['device'] and gpu_prep['thresholds'] == THRESHOLDS
            assert gpu_prep['data_level_device_input'] and gpu_prep['shared_bootstrap_draws_sha256'] == shared_draws
            if not partial:
                assert read(cudatree_gpu_prep/'completion.json')['measured_fits'] == len(THRESHOLDS)
            variants.append(('cudatree_data_level_gpu_prep', 'four_optimizations', cudatree_gpu_prep))
        for threshold in THRESHOLDS:
            root_sizes = []
            for method, backend, profile in variants:
                prepared = method == 'cudatree_data_level_gpu_prep'
                record_method = 'cudatree_data_level_device' if prepared else method
                path = profile/f'{record_method}_{threshold:06d}/cudatree.json'
                record = read_measurement(path, prepared and partial)
                if record is None:
                    continue
                validate_gpu(record, threshold)
                details = record['details']
                assert details['bootstrap_draws_sha256'] == shared_draws and details['bootstrap_mode'] == 'unique'
                assert details['dfs_splitter'] == backend
                device_input = record_method == 'cudatree_data_level_device'
                assert details.get('data_level_device_input', False) == device_input
                if prepared:
                    prior = read(device_replacement_profile/f'{record_method}_{threshold:06d}/cudatree.json')
                    for field in ('root_splits', 'dfs_split_calls', 'dfs_min_node_samples', 'training_probe_accuracy'):
                        assert details[field] == prior['details'][field], (threshold, field)
                    gpu_prep_checks.append(dict(method=method, threshold=threshold,
                        dfs_split_calls=details['dfs_split_calls'],
                        shared_bootstrap_draws_sha256=shared_draws, matches_gpu_direct=True))
                root_sizes.append((details['bootstrap_root_min_samples'], details['bootstrap_root_max_samples']))
                rows.append(dict(method=method, threshold=threshold, seconds=record['train_seconds'],
                            timing_scope='fit including initialization/upload', cuda_split_calls='',
                            ranger_split_calls='', gpu_trees=100, cpu_trees=0))
                split_rows.append(dict(method=method, threshold=threshold,
                    split_wall_seconds=details['dfs_split_wall_seconds'], split_calls=details['dfs_split_calls'],
                    timing_scope=('CudaTree GPU DFS Gini search' if backend == 'cudatree' else
                                  'CudaTree DFS split with GPU-resident node IDs and GPU Gini' if device_input else
                                  'CudaTree DFS bridge including transfers and split search')))
            assert all(size == root_sizes[0] for size in root_sizes)
    if ranger_gpu_prep:
        gpu_prep = read(ranger_gpu_prep/'manifest.json')
        assert gpu_prep['source_manifest_sha256'] == manifest['source_manifest_sha256']
        assert gpu_prep['device'] == manifest['device'] and gpu_prep['thresholds'] == THRESHOLDS
        if not partial:
            assert read(ranger_gpu_prep/'completion.json')['runs'] == len(THRESHOLDS) * len(PREPARED_RANGER_METHODS)
        for check in checks:
            threshold = check['threshold']
            for method in PREPARED_RANGER_METHODS:
                path = ranger_gpu_prep/f'{method}_{threshold:06d}/{method}.json'
                record = read_measurement(path, partial)
                if partial and (not record or record['status'] != 'passed'):
                    continue
                for field in ('model_sha256', 'confusion_sha256'):
                    assert record[field] == check[field]
                metrics = record['metrics']
                assert metrics['cuda_split_calls'] == check['cuda_split_calls']
                assert metrics['ranger_split_calls'] == check['ranger_split_calls']
                assert metrics['sample_id_uploads'] == gpu_prep['trees']
                gpu_prep_checks.append(dict(method=method, threshold=threshold,
                    model_sha256=record['model_sha256'], confusion_sha256=record['confusion_sha256'],
                    sample_id_uploads=metrics['sample_id_uploads'],
                    sample_id_upload_bytes=metrics['sample_id_upload_bytes'],
                    gpu_rank_prepare_ms=metrics['rank_prepare_ms'],
                    gpu_child_partition_ms=metrics['four_opt_partition_ms']))
                rows.append(dict(method=method, threshold=threshold, seconds=metrics['grow_ms']/1000,
                    timing_scope='Forest::grow', cuda_split_calls=metrics['cuda_split_calls'],
                    ranger_split_calls=metrics['ranger_split_calls'], gpu_trees='', cpu_trees=''))
                split_rows.append(dict(method=method, threshold=threshold,
                    split_wall_seconds=metrics['split_wall_ms']/1000, split_calls=metrics['cuda_split_calls'],
                    timing_scope='CUDA split search including node input, excluding GPU child partition'))
    with (destination/'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    verification = dict(status='passed', ranger_grow_seconds=baseline,
         original_runs=len(checks), matched_four_routing=True, matched_ranger_forest=True,
         cudatree_gpu_trees_per_run=100, cudatree_cpu_trees_per_run=0, cudatree_bootstrap_mode=bootstrap_mode,
         settings=checks)
    if ranger_gpu_prep or cudatree_gpu_prep:
        verification.update(gpu_prep_partial=partial, gpu_prep_settings=gpu_prep_checks)
    SAVE(destination/'final_verification.json', verification)

    os.environ.setdefault('MPLCONFIGDIR', str(destination/'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, (ax, calls) = plt.subplots(2, 1, figsize=(17, 8.5), sharex=True,
                                  gridspec_kw={'height_ratios': [2.5, 1]})
    x = range(len(THRESHOLDS))
    series = (
        ('original_data_level', 'Original data-level + ranger · grow', '#168a84', 'o'),
        ('four_optimizations', 'Four optimizations + ranger · grow', '#d57819', 's'),
        ('cudatree_gpu', 'CudaTree GPU-only · fit (with replacement)' if bootstrap_profile
         else 'CudaTree GPU-only · fit', '#7554a3', '^'),
        ('cudatree_unique_control', 'CudaTree original DFS (unique bootstrap)', '#2876b4', 'D'),
        ('cudatree_data_level', 'CudaTree with data-level DFS (unique bootstrap)', '#bc3862', 'v'),
        ('cudatree_data_level_device', 'CudaTree with GPU-direct data-level DFS', '#518523', 'P'),
    ) + GPU_PREP_SERIES
    best = {}
    highlight_gpu_prep = any(row['method'] in GPU_PREP_METHODS for row in rows)
    for method, label, color, marker in series:
        points = [row for row in rows if row['method'] == method]
        if not points:
            continue
        values = [row['seconds'] for row in points]
        slots = [THRESHOLDS.index(row['threshold']) for row in points]
        ax.plot(slots, values, color=color, marker=marker, label=label,
                **curve_style(method, highlight_gpu_prep))
        best[method] = min(points, key=lambda row: row['seconds'])
    ax.axhline(baseline, color='#576375', ls=':', lw=1.5, label=f'Native ranger CPU · grow · {baseline:.2f} s')
    calls.plot(x, [check['cuda_split_calls'] for check in checks], color='#168a84', marker='o', lw=2, ms=4,
               label='Ranger data-level paths · identical split counts')
    ax.set_title('Covertype threshold sweep · Same CPU and GPU for all methods\n'
                 'RTX 2080 Ti and Intel Core i9-10900X · 100 trees · mtry = 7 · one run per setting', pad=12)
    ax.set_ylabel('Measured time (seconds)')
    calls.set_ylabel('GPU split calls')
    calls.set_xticks(x, [f'{threshold//1000}k' for threshold in THRESHOLDS])
    calls.set_xlabel('Threshold (node samples, categorical spacing)')
    ax.legend(loc='lower left', ncol=2, frameon=False, handlelength=5.5)
    calls.legend(loc='upper right', frameon=False)
    for axis in (ax, calls):
        axis.set_ylim(bottom=0)
        axis.set_axisbelow(True)
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
    note = 'Ranger and data-level: forest grow. CudaTree: fit including initialization and upload.'
    if bootstrap_profile:
        note += '\nCudaTree uses bootstrap sampling with replacement and records DFS split timings during fit.'
    if replacement_profile:
        note = ('Ranger and data-level: forest grow. CudaTree: fit including initialization and upload.\n'
                'The original DFS and data-level DFS curves share the same deduplicated bootstrap draws.')
    if partial:
        note += '\nDashed curves show available GPU preparation measurements.'
    elif highlight_gpu_prep:
        note += '\nDashed curves with open markers mark the GPU preparation variants.'
    fig.text(.5, .025, note, ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .075 if bootstrap_profile else .055, 1, 1))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(destination/f'threshold_comparison.{extension}', dpi=180)
    plt.close(fig)
    render_split_times(destination, split_rows, plt, bootstrap_mode, partial)
    render_cudatree_5k(destination, rows, split_rows, plt)
    if bootstrap_profile:
        combined_manifest = dict(manifest, cudatree_bootstrap_mode=bootstrap_mode,
             cudatree_profile=str(bootstrap_profile.resolve()), ranger_split_profile=str(split_profile.resolve()),
             cudatree_profile_sha256=gpu.sha(bootstrap_profile/'cudatree_manifest.json'),
             ranger_split_profile_sha256=gpu.sha(split_profile/'ranger.json'))
        if replacement_profile:
            combined_manifest.update(dfs_replacement_profile=str(replacement_profile.resolve()),
                                     dfs_replacement_profile_sha256=gpu.sha(replacement_profile/'manifest.json'),
                                     shared_unique_bootstrap_draws_sha256=shared_draws)
        if device_replacement_profile:
            combined_manifest.update(device_replacement_profile=str(device_replacement_profile.resolve()),
                device_replacement_profile_sha256=gpu.sha(device_replacement_profile/'manifest.json'))
        for name, profile in (('ranger_gpu_prep', ranger_gpu_prep), ('cudatree_gpu_prep', cudatree_gpu_prep)):
            if profile:
                combined_manifest[name] = str(profile.resolve())
                combined_manifest[name + '_sha256'] = gpu.sha(profile/'manifest.json')
        if ranger_gpu_prep or cudatree_gpu_prep:
            combined_manifest['gpu_prep_partial'] = partial
        SAVE(destination/('sweep_manifest.json' if replacement_profile else 'manifest.json'), combined_manifest)
    SAVE(destination/('sweep_completion.json' if replacement_profile else 'completion.json'),
         dict(completion, threshold_runs=len(rows)-1, ranger_grow_seconds=baseline,
              best=best, cudatree_bootstrap_mode=bootstrap_mode))


def read_split_profiles(ranger_folder, cudatree_folder, config, checks, bootstrap_mode):
    ranger = read(ranger_folder/'ranger.json')
    assert ranger['status'] == 'passed' and ranger['data_sha256'] == config['data_sha256']
    assert len(ranger['timings']) == len(THRESHOLDS)
    rows = []
    for threshold, native, check in zip(THRESHOLDS, ranger['timings'], checks):
        assert threshold == native['threshold'] == check['threshold']
        assert ranger['model_sha256'] == check['model_sha256']
        assert native['split_calls'] == check['cuda_split_calls']
        rows.append(dict(method='ranger', **native, timing_scope='TreeClassification::findBestSplit'))
        cudatree = read(cudatree_folder/f'cudatree_{threshold:06d}/cudatree.json')
        validate_gpu(cudatree, threshold)
        details = cudatree['details']
        assert details.get('bootstrap_mode', 'unique') == bootstrap_mode
        if details['dfs_split_calls']:
            assert details['dfs_min_node_samples'] > threshold
        rows.append(dict(method='cudatree_gpu', threshold=threshold,
                         split_wall_seconds=details['dfs_split_wall_seconds'],
                         split_calls=details['dfs_split_calls'], timing_scope='CudaTree GPU DFS Gini search'))
    return rows


def render_split_times(output, rows, plt, bootstrap_mode, partial=False):
    with (output/'gpu_split_times.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(15, 6.5))
    x = range(len(THRESHOLDS))
    highlight_gpu_prep = any(row['method'] in GPU_PREP_METHODS for row in rows)
    series = (
        ('original_data_level', 'Original data-level', '#168a84', 'o'),
        ('four_optimizations', 'Data-level with four optimizations', '#d57819', 's'),
        ('ranger', 'Native ranger (CPU)', '#576375', 'D'),
        ('cudatree_gpu', 'CudaTree GPU-only (DFS Gini, with replacement)' if bootstrap_mode == 'with-replacement'
         else 'CudaTree GPU-only (DFS Gini)', '#7554a3', '^'),
        ('cudatree_unique_control', 'CudaTree original DFS (unique bootstrap)', '#2876b4', 'D'),
        ('cudatree_data_level', 'CudaTree with data-level DFS (unique bootstrap)', '#bc3862', 'v'),
        ('cudatree_data_level_device', 'CudaTree with GPU-direct data-level DFS', '#518523', 'P'),
    ) + GPU_PREP_SERIES
    for method, label, color, marker in series:
        points = [row for row in rows if row['method'] == method]
        if points:
            slots = [THRESHOLDS.index(row['threshold']) for row in points]
            ax.plot(slots, [row['split_wall_seconds'] for row in points], color=color, marker=marker,
                    label=label, clip_on=False, **curve_style(method, highlight_gpu_prep))
    ax.set_title('Covertype · Split-search time above the threshold\n'
                 'Intel Core i9-10900X and RTX 2080 Ti · 100 trees per setting', pad=12)
    ax.set_ylabel('Cumulative split wall time (seconds)')
    ax.set_xticks(x, [f'{threshold//1000}k' for threshold in THRESHOLDS])
    ax.set_xlabel('Threshold (node samples, categorical spacing)')
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, ncol=2, handlelength=5.5)
    note = 'Each point sums split-search wall time for nodes with sample count > threshold.'
    if any(row['method'] == 'cudatree_gpu' for row in rows):
        if any(row['method'] == 'cudatree_data_level' for row in rows):
            if any(row['method'] == 'cudatree_data_level_device' for row in rows):
                note += '\nGPU-direct keeps node IDs on the GPU and computes both child impurities there.'
            else:
                note += '\nThe data-level DFS curve includes transfers and impurity calculation in the bridge.'
        elif bootstrap_mode == 'with-replacement':
            note += '\nCudaTree retains repeated bootstrap IDs and draws its own bootstrap samples.'
        else:
            note += '\nCudaTree deduplicates bootstrap sample IDs, which can change the qualifying node count.'
    if partial:
        note += '\nDashed curves show available GPU preparation measurements.'
    elif highlight_gpu_prep:
        note += '\nDashed curves with open markers mark the GPU preparation variants.'
    fig.text(.5, .025, note, ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, 1))
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(output/f'gpu_split_times.{extension}', dpi=180)
    plt.close(fig)


def render_cudatree_5k(output, rows, split_rows, plt):
    methods = ('cudatree_unique_control', 'cudatree_data_level_gpu_prep')
    fits = {row['method']: row for row in rows if row['threshold'] in (5000, '5000')}
    searches = {row['method']: row for row in split_rows if row['threshold'] in (5000, '5000')}
    if any(method not in fits or method not in searches for method in methods):
        return

    render_cudatree_pair(output/'cudatree_5k_comparison.png', 5000,
        [float(fits[method]['seconds']) for method in methods],
        [float(searches[method]['split_wall_seconds']) for method in methods],
        [int(searches[method]['split_calls']) for method in methods],
        'RTX 2080 Ti · 100 trees · shared deduplicated bootstrap draws · one run per method', plt)


def render_cudatree_pair(path, threshold, fit_seconds, split_seconds, split_calls, note, plt, setup=None):
    labels = ('Original CudaTree', 'CudaTree + four optimizations\nGPU ranks and direct DFS')
    colors = ('#75839a', '#503184')
    threshold_label = f'{threshold // 1000}k' if threshold % 1000 == 0 else f'{threshold:,}'
    panels = [('Full fit', fit_seconds), (f'DFS split search above {threshold_label}', split_seconds)]
    if setup:
        init_seconds, extra_seconds = setup
        panels.insert(1, ('Initialization within fit', init_seconds))
    fig, axes = plt.subplots(1, len(panels), figsize=(15 if setup else 11, 3.6), sharey=True)
    for ax, (title, values) in zip(axes, panels):
        bars = ax.barh(labels, values, color=colors, height=.46)
        ax.bar_label(bars, labels=[f'{value:.2f} s' for value in values], padding=5)
        if setup and ax is axes[1]:
            ax.barh(labels, extra_seconds,
                    left=[total - extra for total, extra in zip(init_seconds, extra_seconds)],
                    color='#eea34a', height=.46)
        ax.set_title(title)
        ax.set_xlim(0, max(values) * 1.24)
        ax.set_xlabel('Seconds')
        ax.grid(axis='x', alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].invert_yaxis()
    fig.suptitle(f'Covertype · CudaTree at threshold {threshold:,}', fontsize=14)
    if setup:
        fig.text(.5, .135, f'Gold: additional data-level setup {extra_seconds[1]:.2f} s',
                 ha='center', fontsize=9)
    fig.text(.5, .085, note, ha='center', fontsize=9)
    fig.text(.5, .035, f'DFS searches: {split_calls[0]:,} original and {split_calls[1]:,} four optimizations',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .18 if setup else .15, 1, .92))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Completed GPU-only sweep directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-binary', type=Path, default=ROOT/'build/data-level-original/pp_ranger_cli')
    parser.add_argument('--split-profile', type=Path, help='Include the separately recorded ranger and CudaTree split times')
    parser.add_argument('--bootstrap-profile', type=Path,
                        help='Use the CudaTree with-replacement profile for fit and split times')
    parser.add_argument('--replacement-profile', type=Path,
                        help='Add the original and replaced DFS runs with shared deduplicated bootstrap draws')
    parser.add_argument('--device-replacement-profile', type=Path,
                        help='Add the GPU-direct replacement with the same deduplicated bootstrap draws')
    parser.add_argument('--ranger-gpu-prep', type=Path, help='Add ranger GPU preparation measurements')
    parser.add_argument('--cudatree-gpu-prep', type=Path, help='Add CudaTree GPU rank preparation measurements')
    parser.add_argument('--figures-output', type=Path, help='Write plots and combined CSVs here')
    parser.add_argument('--allow-partial-gpu-prep', action='store_true')
    parser.add_argument('--max-new-runs', type=gpu.positive,
                        help='Pause after this many new thresholds and resume with the same command')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--measure-only', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    if args.bootstrap_profile and (not args.split_profile or not args.render_only):
        parser.error('--bootstrap-profile requires --split-profile and --render-only')
    if args.replacement_profile and not args.bootstrap_profile:
        parser.error('--replacement-profile requires --bootstrap-profile')
    if args.device_replacement_profile and not args.replacement_profile:
        parser.error('--device-replacement-profile requires --replacement-profile')
    if args.cudatree_gpu_prep and not args.device_replacement_profile:
        parser.error('--cudatree-gpu-prep requires --device-replacement-profile')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.render_only:
            if not measure(args.source.resolve(), output, args.original_binary.resolve(), args.max_new_runs):
                return
        if not args.measure_only:
            render(args.source.resolve(), output, args.split_profile, args.bootstrap_profile, args.replacement_profile,
                   args.device_replacement_profile, args.ranger_gpu_prep, args.cudatree_gpu_prep,
                   args.figures_output, args.allow_partial_gpu_prep)


if __name__ == '__main__':
    main()
