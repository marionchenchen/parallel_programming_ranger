"""Measure 200k, 300k, 400k and 500k once, then compare with the existing sweep."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import fcntl
import json

import compare_sweep_ranger as compare
import sweep_data_level_threshold as sweep

OUTPUT = ROOT/'results/data_level/data_level_extra_200k_500k_worker1'
THRESHOLDS = [200000, 300000, 400000, 500000]


def main():
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads((compare.OUTPUT/'manifest.json').read_text())
        config['thresholds'] = THRESHOLDS
        assert sweep.gpu.sha(Path(config['binary'])) == config['binary_sha256']
        assert sweep.gpu.sha(Path(config['dataset'])) == config['data_sha256']
        manifest = OUTPUT/'manifest.json'
        if manifest.exists():
            assert json.loads(manifest.read_text()) == config
        sweep.save_json(manifest, config)
        reference = json.loads((compare.OUTPUT/'completion.json').read_text())
        assert reference['status'] == 'passed'
        completed = 0
        for threshold in THRESHOLDS:
            folder = OUTPUT/f'threshold_{threshold:06d}'
            record_path = folder/'cuda.json'
            if record_path.exists():
                record = json.loads(record_path.read_text())
                assert record['status'] == 'passed', 'Inspect incomplete measurement before retry'
            else:
                sweep.save_json(OUTPUT/'progress.json', dict(status='running', threshold=threshold,
                                completed=completed, total=len(THRESHOLDS)))
                args = sweep.gpu.parser(__doc__).parse_args([
                    '--dataset', 'covertype', '--trees', '100', '--mtry', '7',
                    '--node-threshold', str(threshold), '--output', str(folder)])
                data, prepared = sweep.gpu.prepare(args, 'extra_thresholds')
                record = sweep.gpu.train(args, data, prepared, 'cuda')
            sweep.validate(record, threshold, config)
            assert record['model_sha256'] == reference['model_sha256']
            assert record['confusion_sha256'] == reference['confusion_sha256']
            assert (record['metrics']['cuda_split_calls'] + record['metrics']['ranger_split_calls']
                    == reference['split_searches'])
            (folder/'cuda.forest').unlink(missing_ok=True)
            sweep.save_json(folder/'model_retention.json', dict(model_retained=False,
                            model_sha256=record['model_sha256']))
            completed += 1
            sweep.save_json(OUTPUT/'progress.json', dict(status='running', completed=completed,
                            total=len(THRESHOLDS)))
            print('DONE', threshold, record['metrics']['grow_ms']/1000, flush=True)
        compare.main(OUTPUT)
        sweep.save_json(OUTPUT/'completion.json', dict(status='passed', measured_runs=completed,
                        warmup_runs=0, thresholds=THRESHOLDS,
                        model_sha256=reference['model_sha256'],
                        confusion_sha256=reference['confusion_sha256']))
        sweep.save_json(OUTPUT/'progress.json', dict(status='passed', completed=completed,
                        total=len(THRESHOLDS)))


if __name__ == '__main__':
    main()
