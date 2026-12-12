"""Instrument the generated CudaTree without changing its split decisions."""

import hashlib
import time
from collections import Counter
from types import SimpleNamespace


class FitPhaseProfile:
    def __init__(self, forest, tree_class, cuda, numpy, bfs_stages=False):
        self.forest = forest
        self.cuda = cuda
        self.np = numpy
        self.seconds = Counter()
        self.work = Counter()
        self.partition_events = []
        self.pending_partition = None
        self.bfs_stages = bfs_stages
        self.bfs_events = {}
        if bfs_stages:
            bfs_globals = tree_class._RandomClassifierTree__bfs.__globals__
            bfs_loop = bfs_globals['bfs_loop']

            def timed_bfs_loop(*args):
                return self.time_call('bfs_cpu_loop_seconds', bfs_loop, args, sync=False)

            bfs_globals['bfs_loop'] = timed_bfs_loop
        self.wrap(forest, '_get_sorted_indices', 'bootstrap_wall_seconds', sync=True)
        self.wrap(forest, 'fit_release', 'forest_release_wall_seconds', sync=True)
        self.wrap(tree_class, 'fit', 'tree_fit_wall_seconds')
        self.wrap(tree_class, '_RandomClassifierTree__bfs_construct', 'bfs_wall_seconds',
                  sync=True, before=self.record_bfs_roots)
        self.wrap(tree_class, '_RandomClassifierTree__bfs', 'bfs_batch_wall_seconds',
                  before=self.record_bfs_batch)
        self.wrap(tree_class, '_RandomClassifierTree__gpu_decorate_nodes', 'tree_decoration_wall_seconds')
        original_dfs = tree_class._RandomClassifierTree__dfs_construct

        def timed_dfs(tree, depth, *args):
            if depth != 1:
                return original_dfs(tree, depth, *args)
            return self.time_call('dfs_wall_seconds', original_dfs, (tree, depth) + args, sync=True)

        tree_class._RandomClassifierTree__dfs_construct = timed_dfs

    def time_call(self, key, fn, args, sync):
        if sync:
            self.cuda.Context.synchronize()
        start = time.perf_counter()
        result = fn(*args)
        if sync:
            self.cuda.Context.synchronize()
        self.seconds[key] += time.perf_counter() - start
        return result

    def wrap(self, target, method, key, sync=False, before=None):
        original = getattr(target, method)

        def measured(*args):
            if before is not None:
                before(*args)
            return self.time_call(key, original, args, sync)

        setattr(target, method, measured)

    def record_bfs_roots(self, tree):
        self.work['bfs_root_nodes'] += tree.queue_size

    def record_bfs_batch(self, tree):
        bounds = tree.idx_array[:tree.queue_size * 2]
        self.work['bfs_batches'] += 1
        self.work['bfs_nodes'] += tree.queue_size
        self.work['bfs_sample_visits'] += int((bounds[1::2] - bounds[::2]).sum(dtype=self.np.uint64))

    def install_partition_timers(self):
        # The two DFS partition kernels execute consecutively on the default
        # stream. CUDA events avoid synchronizing at each node.
        fill = self.forest.fill_kernel.prepared_call
        reshuffle = self.forest.scan_reshuffle_tex.prepared_call

        def start_partition(grid, block, indices, samples, position, marks):
            start = self.cuda.Event()
            start.record()
            self.pending_partition = start
            self.work['dfs_partition_calls'] += 1
            self.work['dfs_partition_sample_visits'] += int(samples)
            return fill(grid, block, indices, samples, position, marks)

        def end_partition(*args):
            result = reshuffle(*args)
            end = self.cuda.Event()
            end.record()
            self.partition_events.append((self.pending_partition, end))
            self.pending_partition = None
            return result

        self.forest.fill_kernel = SimpleNamespace(prepared_call=start_partition)
        self.forest.scan_reshuffle_tex = SimpleNamespace(prepared_call=end_partition)
        if self.bfs_stages:
            self.wrap_bfs_kernel('comput_bfs_2d', 'bfs_search_gpu_seconds')
            self.wrap_bfs_kernel('reshuffle_bfs', 'bfs_reshuffle_gpu_seconds')

    def wrap_bfs_kernel(self, name, key):
        launch = getattr(self.forest, name).prepared_call
        events = []
        self.bfs_events[key] = events

        def timed_launch(*args):
            start, end = self.cuda.Event(), self.cuda.Event()
            start.record()
            result = launch(*args)
            end.record()
            events.append((start, end))
            return result

        setattr(self.forest, name, SimpleNamespace(prepared_call=timed_launch))

    def results(self):
        assert self.pending_partition is None
        assert len(self.partition_events) == self.work['dfs_partition_calls']
        partition = sum(start.time_till(end) for start, end in self.partition_events) / 1000
        for key, events in self.bfs_events.items():
            assert len(events) == self.work['bfs_batches']
            self.seconds[key] = sum(start.time_till(end) for start, end in events) / 1000
        digest = hashlib.sha256()
        for tree in self.forest._trees:
            self.work['forest_nodes'] += tree.n_nodes
            for array in (tree.left_children, tree.right_children, tree.feature_idx_array,
                          tree.feature_threshold_array, tree.values_array):
                digest.update(len(array).to_bytes(8, 'little'))
                digest.update(array.tobytes())
        return dict(self.seconds, **self.work, dfs_partition_gpu_seconds=partition,
                    forest_sha256=digest.hexdigest())
