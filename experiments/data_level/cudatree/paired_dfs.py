"""Measure and plot splitters on shared real or fixed-size Covertype nodes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns


VARIANTS = ('original', 'workspace', 'blockscan', 'rank', 'histogram', 'all')
METHODS = ('ranger', *VARIANTS, 'cudatree')


class RangerSplitter:
    def __init__(self, path, forest):
        import ctypes
        import numpy as np
        from data_level_bridge import Handle, Index, IndexArray, Real, RealArray, Size

        lib = ctypes.CDLL(str(path))
        lib.pp_ranger_node_create.argtypes = [RealArray, IndexArray, Size, Size, Index]
        lib.pp_ranger_node_create.restype = Handle
        lib.pp_ranger_node_error.restype = ctypes.c_char_p
        lib.pp_ranger_node_destroy.argtypes = [Handle]
        lib.pp_ranger_node_destroy.restype = None
        lib.pp_ranger_node_split_ms.argtypes = [Handle, IndexArray, Size, IndexArray, Size]
        lib.pp_ranger_node_split_ms.restype = Real
        self.lib = lib
        self.handle = lib.pp_ranger_node_create(
            np.ascontiguousarray(forest.samples, dtype=np.float64),
            np.ascontiguousarray(forest.target, dtype=np.uint32),
            forest.target.size, forest.samples.shape[0], forest.n_labels)
        if not self.handle:
            raise RuntimeError(lib.pp_ranger_node_error().decode())

    def split_ms(self, ids, features):
        ms = self.lib.pp_ranger_node_split_ms(self.handle, ids, ids.size, features, features.size)
        if ms <= 0:
            raise RuntimeError(self.lib.pp_ranger_node_error().decode())
        return ms

    def close(self):
        self.lib.pp_ranger_node_destroy(self.handle)


class PairedDfs:
    def __init__(self, forest, tree_class, build, seed, rows, fixed=False):
        from contextlib import ExitStack

        import numpy as np
        from pycuda import driver as cuda
        from data_level_bridge import DataLevelSplitter, load_library

        self.forest = forest
        self.tree_class = tree_class
        self.native = tree_class._RandomClassifierTree__gini
        self.resources = ExitStack()
        self.records = []
        self.cuda = cuda
        self.np = np
        self.paths = {name: Path(build)/('libpaired_dfs_' + name + '.so') for name in ('ranger', *VARIANTS)}
        self.draws_sha = hashlib.sha256()
        fit_init = forest.fit_init

        def initialize(samples, target):
            fit_init(samples, target)
            self.ranger = RangerSplitter(self.paths['ranger'], forest)
            self.resources.callback(self.ranger.close)
            self.variants = {}
            for name in VARIANTS:
                splitter = DataLevelSplitter(load_library(str(self.paths[name]), device_input=True),
                                             forest.samples, forest.target, forest.n_labels, device_input=True)
                self.resources.callback(splitter.close)
                self.variants[name] = splitter
            self.tree_ids = {}

        forest.fit_init = initialize

        def compare(tree, samples, offset, indices):
            return self.compare(tree, samples, offset, indices)

        if not fixed:
            rng = np.random.RandomState(seed)
            forest.bootstrap_draws = self.draws(rng, rows, forest.n_estimators, np.uint32)
            tree_class._RandomClassifierTree__gini = compare

    def draws(self, rng, rows, trees, dtype):
        for _ in range(trees):
            draws = rng.randint(0, rows, size=rows, dtype=dtype)
            self.draws_sha.update(draws.tobytes())
            yield draws

    def compare(self, tree, samples, offset, indices, *, round_number=None, warmups=None):
        from functools import partial
        import math

        if round_number is None and not self.tree_ids:
            self.tree_ids = {id(tree): index for index, tree in enumerate(self.forest._trees, 1)}
        # Ranger's actual node input is on the CPU. Stage the same IDs and
        # candidate features before timing its native search.
        ids = self.np.empty(samples, dtype=tree.dtype_indices)
        self.cuda.memcpy_dtoh(ids, int(indices.ptr) + int(offset))
        ids = self.np.ascontiguousarray(ids, dtype=self.np.uint32)
        features = self.np.ascontiguousarray(tree.features_array[:tree.max_features], dtype=self.np.uint32)
        calls = {name: partial(splitter.split, tree, samples, offset, indices)
                 for name, splitter in self.variants.items()}
        calls['cudatree'] = partial(self.native, tree, samples, offset, indices)
        if warmups is None:
            warmups = int(not self.records)
        for _ in range(warmups):
            self.ranger.split_ms(ids, features)
            for call in calls.values():
                call()

        # GPU split calls return synchronously. Rotate every method through
        # each order position across consecutive nodes.
        self.cuda.Context.synchronize()
        first = len(self.records) % len(METHODS)
        order = METHODS[first:] + METHODS[:first]
        timings, results = {}, {}
        for name in order:
            if name == 'ranger':
                timings[name] = self.ranger.split_ms(ids, features)
            else:
                timings[name], results[name] = timed(calls[name])
        baseline = results['original']
        for name in VARIANTS[1:]:
            result = results[name]
            if result[2:] != baseline[2:] or any(
                not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12) for a, b in zip(result[:2], baseline[:2])
            ):
                raise RuntimeError('Data-level split mismatch at n={}: {} {} vs {}'.format(
                    samples, name, result, baseline))
        native = results['cudatree']
        source = {'tree': self.tree_ids[id(tree)]} if round_number is None else {'round': round_number}
        self.records.append(dict(**source, samples=int(samples), first_method=order[0],
                                 **{name + '_ms': timings[name] for name in METHODS},
                                 native_feature=int(native[2]), data_level_feature=int(baseline[2]),
                                 native_position=int(native[3]), data_level_position=int(baseline[3]),
                                 native_impurity=float(native[0]+native[1]),
                                 data_level_impurity=float(baseline[0]+baseline[1])))
        return native

    def close(self):
        self.tree_class._RandomClassifierTree__gini = self.native
        self.resources.close()

    def results(self, output, threshold=1, trees=None):
        import math

        if trees is not None and {r['tree'] for r in self.records} != set(range(1, trees + 1)):
            raise RuntimeError('Expected paired DFS measurements from every tree')
        for row in self.records:
            timings = (row[name + '_ms'] for name in METHODS)
            if row['samples'] <= threshold or any(not math.isfinite(v) or v <= 0 for v in timings):
                raise RuntimeError('Invalid paired DFS observation: {}'.format(row))
        path = Path(output).with_name('nodes.csv')
        write_csv(path, self.records)
        meta = dict(paired_nodes=len(self.records), paired_csv_sha256=sha256(path), methods=METHODS,
                    library_sha256={name: sha256(path) for name, path in self.paths.items()},
                    gpu_pci=self.cuda.Context.get_device().pci_bus_id(),
                    paired_timing='native ranger search on CPU IDs; CUDA split wall time through result readback')
        if trees is not None:
            meta['bootstrap_draws_sha256'] = self.draws_sha.hexdigest()
        return meta

    def measure_fixed(self, x, y, sizes, exporter, output, seed):
        import subprocess

        np = self.np
        forest = self.forest
        directory = Path(output).parent
        samples_file, features_file = directory/'samples.bin', directory/'features.bin'
        subprocess.run([exporter, str(len(y)), str(x.shape[1]), str(forest.max_features), str(seed),
                        str(samples_file), str(features_file)], check=True)
        ids = np.fromfile(samples_file, dtype=np.uint32)
        if ids.size != len(y) or np.unique(ids).size != len(y) or ids.max() >= len(y):
            raise ValueError('Invalid fixed-node sample selection')
        forest.fit_init(x, y)
        tree = self.tree_class(forest)
        tree._RandomClassifierTree__allocate_gpuarrays()
        for kernel in ('scan_total_2d', 'scan_reduce', 'comput_total_2d', 'reduce_2d', 'find_min_kernel'):
            setattr(tree, kernel, getattr(forest, kernel))
        tree.min_imp_info = forest.min_imp_info
        tree.features_array = forest.features_array.copy()
        indices_gpu = forest.sorted_indices_gpu
        membership = np.zeros(len(y), dtype=bool)
        # Each round draws one candidate set, shared by every size in that round,
        # as each real DFS node draws its own. CudaTree's search cost depends on
        # how many distinct values the candidates have, so a single set for the
        # whole run would bias it. Sharing within a round keeps sizes comparable.
        feature_rng = np.random.RandomState(seed)
        rounds, warmups = 30, 5
        for round_number in range(1, rounds + 1):
            features = feature_rng.choice(x.shape[1], forest.max_features, replace=False).astype(np.uint32)
            tree.features_array[:tree.max_features] = features
            self.cuda.memcpy_htod(tree.features_array_gpu.ptr, tree.features_array)
            for samples in sizes:
                membership.fill(False)
                membership[ids[:samples]] = True
                # Every feature row represents the same IDs, in that feature's order.
                # The GPU-direct splitter and the ranger bridge read IDs from row zero.
                for feature in sorted({0, *features.tolist()}):
                    ordered = forest.sorted_indices[feature]
                    self.cuda.memcpy_htod(int(indices_gpu.ptr) + feature * indices_gpu.strides[0],
                                          ordered[membership[ordered]])
                self.compare(tree, samples, 0, indices_gpu, round_number=round_number, warmups=warmups)
                self.records[-1]['candidate_features'] = ' '.join(map(str, features))
                print('Fixed round {}/{} · {:,} samples · features {}'.format(
                    round_number, rounds, samples, features.tolist()), flush=True)
        if len(self.records) != rounds * len(sizes):
            raise RuntimeError('Incomplete fixed-size ablation')
        meta = self.results(output)
        meta.update(node_source='fixed', fixed_sizes=sizes, rounds=rounds, warmups=warmups,
                    feature_selection='redrawn per round, shared across sizes', feature_seed=seed,
                    samples_sha256=sha256(samples_file))
        return meta


def timed(call):
    start = perf_counter_ns()
    result = call()
    return (perf_counter_ns() - start) / 1e6, result


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(csv_path, output):
    import numpy as np

    output.mkdir(parents=True, exist_ok=True)
    raw = np.loadtxt(csv_path, delimiter=',', skiprows=1, dtype=np.float32)
    if raw.shape != (581012, 55):
        raise ValueError('Expected the full Covertype CSV with 54 features and a label')
    np.save(output/'x.npy', np.ascontiguousarray(raw[:, :-1]))
    np.save(output/'y.npy', np.unique(raw[:, -1], return_inverse=True)[1].astype(np.int32))


def plot(output):
    import sys
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ablation'))
    from benchmark_node_ablation import plot as plot_ablation

    record = json.loads((output/'record.json').read_text())
    details = record['details']
    path = output/'nodes.csv'
    with path.open(newline='') as handle:
        nodes = list(csv.DictReader(handle))
    if (record['status'] != 'ok' or details['paired_csv_sha256'] != sha256(path) or
            details['paired_nodes'] != len(nodes) or tuple(details['methods']) != METHODS):
        raise ValueError('Incomplete paired DFS data')
    sizes = np.array([int(r['samples']) for r in nodes])
    times = {name: np.array([float(r[name + '_ms']) for r in nodes]) for name in METHODS}
    fixed = details.get('node_source') == 'fixed'
    if fixed:
        ranges = [(n, n, sizes == n) for n in details['fixed_sizes']]
    else:
        minimum = details['bfs_threshold']
        edges = sorted({minimum, *range(10000, 100001, 5000), 150000, 200000, 300000, 400000, 500000})
        ranges = [(lo, hi, (sizes > lo) & (sizes <= hi)) for lo, hi in zip(edges, edges[1:])]
    bins = []
    for lo, hi, shared in ranges:
        if not shared.any():
            continue
        ranger = times['ranger'][shared]
        bounds = {} if fixed else dict(min_samples_exclusive=lo, max_samples_inclusive=hi)
        count = {'observations' if fixed else 'nodes': int(shared.sum())}
        row = dict(**bounds, **count, samples=np.median(sizes[shared]),
                   ranger_shared_ms=ranger.mean(), ranger_median_ms=np.median(ranger))
        for name in METHODS[1:]:
            gpu = times[name][shared]
            row.update({name+'_cuda_ms': gpu.mean(), name+'_median_ms': np.median(gpu),
                        name+'_speedup_vs_ranger': ranger.mean()/gpu.mean(),
                        name+'_paired_median_speedup': np.median(ranger/gpu)})
        bins.append(row)
    count_key = 'observations' if fixed else 'nodes'
    if sum(row[count_key] for row in bins) != len(nodes):
        raise ValueError('Node bins do not cover the observations')
    write_csv(output/'comparison.csv', bins)
    if fixed:
        subtitle = (f"{details['rounds']} rounds · {details['warmups']} warmups per size and round · "
                    f"mtry={record['mtry']} · seed={record['seed']} · initialization excluded")
        note = ("Exact node sizes sampled without replacement · candidate features redrawn per round, shared across sizes"
                " · dotted line: native ranger (1×)")
        titles = ("Fixed sizes up to 100k", "Full range (fixed-size samples)")
    else:
        subtitle = (f"{len(nodes):,} real DFS nodes from {record['trees']} trees · mtry={record['mtry']}"
                    f" · seed={record['seed']} · initialization excluded")
        note = (f"Points use median observed node size per bin · largest node {int(sizes.max()):,} · "
                "empty bins omitted · dotted line: native ranger (1×)")
        titles = ("5k–100k (5k bins)", "Full range (observed DFS nodes)")
    plot_ablation(bins, output, variants=METHODS[1:], subtitle=subtitle, note=note,
                  panel_titles=titles, fixed_x_range=True, full_limit=max(500000, int(sizes.max())))
    manifest = dict(status='passed', record=record, comparison_sha256=sha256(output/'comparison.csv'),
                    figure_sha256={name: sha256(output/name) for name in ('speedup.png', 'latency.png')})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if fixed:
        print(f'Plotted {len(nodes):,} paired split observations across {len(bins)} sizes', flush=True)
    else:
        print(f'Plotted {len(nodes):,} paired DFS nodes in {len(bins)} bins', flush=True)


def combine(real, fixed, output):
    import os
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ablation'))
    from benchmark_node_ablation import plot as plot_ablation

    def read_source(directory, source):
        manifest = json.loads((directory/'manifest.json').read_text())
        path = directory/'comparison.csv'
        if manifest['status'] != 'passed' or manifest['comparison_sha256'] != sha256(path):
            raise ValueError(f'Incomplete ablation data in {directory}')
        with path.open(newline='') as handle:
            rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
        for row in rows:
            row['source'] = source
            if source == 'real':
                row['observations'] = row.pop('nodes')
            else:
                row.update(min_samples_exclusive='', max_samples_inclusive='')
        return manifest['record'], rows

    real_record, real_rows = read_source(real, 'real')
    fixed_record, fixed_rows = read_source(fixed, 'fixed')
    actual, sampled = real_record['details'], fixed_record['details']
    if (sampled.get('fixed_sizes') != [400000, 500000] or
            [int(row['samples']) for row in fixed_rows] != sampled['fixed_sizes'] or
            sampled.get('node_source') != 'fixed' or actual.get('node_source') == 'fixed' or
            any(real_record[key] != fixed_record[key] for key in ('samples', 'mtry', 'seed')) or
            any(actual[key] != sampled[key] for key in ('gpu', 'gpu_pci', 'methods', 'paired_timing'))):
        raise ValueError('Mixed ablation requires matched real nodes and fixed 400k/500k nodes')

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'comparison.csv', real_rows + fixed_rows)
    plot_ablation(real_rows, output, variants=METHODS[1:],
                  subtitle=f"{actual['paired_nodes']:,} real DFS nodes from {real_record['trees']} trees "
                           f"· mtry={real_record['mtry']} · seed={real_record['seed']}",
                  note=f"Lines: observed DFS nodes · Open diamonds: sampled 400k and 500k "
                       f"({sampled['rounds']} rounds each) · Reference: native ranger",
                  panel_titles=("5k–100k (real DFS nodes)", "Full range with 400k and 500k samples"),
                  fixed_x_range=True, fixed_points=fixed_rows)
    manifest = dict(status='passed', real_nodes=actual['paired_nodes'],
                    fixed_sizes=sampled['fixed_sizes'], fixed_rounds=sampled['rounds'],
                    sources={str(os.path.relpath(path, output)): sha256(path)
                             for path in (real/'manifest.json', fixed/'manifest.json')},
                    comparison_sha256=sha256(output/'comparison.csv'),
                    figure_sha256={name: sha256(output/name) for name in ('speedup.png', 'latency.png')})
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f"Plotted {manifest['real_nodes']:,} real DFS nodes and fixed 400k/500k measurements", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--prepare-csv', type=Path)
    action.add_argument('--combine', type=Path, nargs=2, metavar=('REAL_DIR', 'FIXED_DIR'))
    args = parser.parse_args()
    if args.prepare_csv:
        prepare(args.prepare_csv, args.output)
    elif args.combine:
        combine(*args.combine, args.output)
    else:
        plot(args.output)
