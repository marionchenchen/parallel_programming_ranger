"""Expose the compiled serial data-level splitter to CudaTree's DFS path."""

import ctypes
from time import perf_counter

import numpy as np
from pycuda import driver as cuda


Index = ctypes.c_uint32
Real = ctypes.c_double
Size = ctypes.c_size_t
Handle = ctypes.c_void_p
IndexArray = np.ctypeslib.ndpointer(dtype=np.uint32, flags='C_CONTIGUOUS')
RealArray = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')


class DataLevelSplitter:
    def __init__(self, library, samples, labels, classes, device_input):
        self.library = library
        self.device_input = device_input
        if not device_input:
            self.ids = np.empty(labels.size, dtype=np.uint32)
        self.handle = library.pp_cudatree_create(np.ascontiguousarray(samples, dtype=np.float64),
            np.ascontiguousarray(labels, dtype=np.uint32), labels.size, samples.shape[0], classes)
        if not self.handle:
            raise RuntimeError(library.pp_cudatree_error().decode())

    def close(self):
        self.library.pp_cudatree_destroy(self.handle)
        self.handle = None

    def split(self, tree, samples, offset, indices):
        device_samples = indices.ptr + int(offset)
        features = np.ascontiguousarray(tree.features_array[:tree.max_features], dtype=np.uint32)
        feature, left_size = Index(), Index()
        left, right = Real(), Real()
        wide_ids = tree.dtype_indices == np.dtype(np.uint32)
        if self.device_input:
            result = self.library.pp_cudatree_split_device(self.handle, device_samples, wide_ids, samples,
                tree.features_array_gpu.ptr, features, len(features), ctypes.byref(feature),
                ctypes.byref(left_size), ctypes.byref(left), ctypes.byref(right))
        else:
            ids = self.ids[:samples]
            if wide_ids:
                cuda.memcpy_dtoh(ids, device_samples)
            else:
                narrow_ids = np.empty(samples, dtype=tree.dtype_indices)
                cuda.memcpy_dtoh(narrow_ids, device_samples)
                ids[:] = narrow_ids
            threshold = Real()
            result = self.library.pp_cudatree_split(self.handle, ids, samples, features, len(features),
                ctypes.byref(feature), ctypes.byref(left_size), ctypes.byref(left), ctypes.byref(right),
                ctypes.byref(threshold))
        if result < 0:
            raise RuntimeError(self.library.pp_cudatree_error().decode())
        if not result:
            return 2.0, 2.0, 0, 0
        return left.value, right.value, feature.value, left_size.value - 1


def load_library(library_path, device_input):
    library = ctypes.CDLL(library_path)
    library.pp_cudatree_create.argtypes = [RealArray, IndexArray, Size, Size, Index]
    library.pp_cudatree_create.restype = Handle
    library.pp_cudatree_destroy.argtypes = [Handle]
    library.pp_cudatree_destroy.restype = None
    library.pp_cudatree_split.argtypes = [Handle, IndexArray, Size, IndexArray, Size,
        ctypes.POINTER(Index), ctypes.POINTER(Index), ctypes.POINTER(Real), ctypes.POINTER(Real), ctypes.POINTER(Real)]
    library.pp_cudatree_split.restype = ctypes.c_int
    if device_input:
        library.pp_cudatree_split_device.argtypes = [Handle, Handle, ctypes.c_bool, Index, Handle, IndexArray, Size,
            ctypes.POINTER(Index), ctypes.POINTER(Index), ctypes.POINTER(Real), ctypes.POINTER(Real)]
        library.pp_cudatree_split_device.restype = ctypes.c_int
    library.pp_cudatree_error.restype = ctypes.c_char_p
    return library


def forest_with_data_level(base, library_path, device_input=False, setup_timings=None):
    library = load_library(library_path, device_input)
    class DataLevelForest(base):
        def fit_init(self, samples, target):
            super().fit_init(samples, target)
            if self.use_data_level:
                if setup_timings is not None:
                    cuda.Context.synchronize()
                    started = perf_counter()
                self.data_level_splitter = DataLevelSplitter(library, self.samples, self.target, self.n_labels,
                                                            device_input)
                if setup_timings is not None:
                    cuda.Context.synchronize()
                    setup_timings['data_level_init_seconds'] = perf_counter() - started

        def fit(self, samples, target, bfs_threshold=None):
            self.data_level_splitter = None
            max_root = getattr(self, 'bootstrap_root_max_samples', len(target))
            self.use_data_level = bfs_threshold is None or max_root > bfs_threshold
            try:
                return super().fit(samples, target, bfs_threshold=bfs_threshold)
            finally:
                if self.data_level_splitter is not None:
                    self.data_level_splitter.close()
                    self.data_level_splitter = None

    return DataLevelForest
