"""Call the reference CudaTree DFS __gini on matched, resident presorted nodes."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import argparse
import csv
import json
import os
import time

from compare_node_backends import sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--selection-exporter", type=Path, required=True)
    a = p.parse_args()
    import subprocess
    import numpy as np
    from cudatree_node_utils import prepare_node, validate_result
    ref = json.loads((a.reference / "manifest.json").read_text())
    if ref["status"] != "passed":
        raise ValueError("incomplete reference experiment")
    a.output.mkdir(parents=True, exist_ok=False)
    meta = dict(status="running", dataset=ref["dataset"], data_sha256=ref["data_sha256"], sizes=ref["sizes"],
                rounds=3, repeats=1, warmup=5, seed=ref["seed"], mtry=ref["mtry"],
                scope="native RandomClassifierTree.__gini DFS data-level split; no BFS or forest training",
                timing="host wall time: candidate feature upload, five native DFS kernels, result/threshold-ID copies and sync",
                excluded="CSV, compilation, upload, per-node presort/index preparation and CPU oracle",
                compatibility="Python3/CUDA12 compatibility copy; original Gini kernels retained",
                validation="CPU weighted-Gini oracle with native DIFF_THRESHOLD=1e-5; absolute tolerance 2e-6; not exact ranger equivalence")
    def save():
        (a.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    save()
    try:
        probe = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                               capture_output=True, text=True)
        if probe.returncode:
            raise RuntimeError("GPU unavailable: " + (probe.stderr + probe.stdout).strip())
        if sha(Path(ref["dataset"])) != ref["data_sha256"]:
            raise ValueError("dataset differs")
        sys.path.insert(0, str(ROOT / "experiments/data_level/cudatree"))
        from run_cudatree import prepare_reference
        prefix = Path(sys.prefix)
        os.environ["PATH"] = str(prefix / "bin") + os.pathsep + os.environ["PATH"]
        host_cxx = prefix / "bin/x86_64-conda-linux-gnu-g++"
        if not host_cxx.exists():
            raise RuntimeError("Conda host compiler is missing")
        os.environ["NVCC_PREPEND_FLAGS"] = os.environ.get("NVCC_PREPEND_FLAGS", "") + " -ccbin=" + str(host_cxx)
        os.environ["PYCUDA_CACHE_DIR"] = str(a.output / "pycuda-cache")
        Path(os.environ["PYCUDA_CACHE_DIR"]).mkdir()
        compat = prepare_reference(a.output / "compat")
        import pycuda.driver as cuda
        from pycuda import gpuarray
        from cudatree import RandomClassifierTree, RandomForestClassifier
        from cudatree.util import compile_module
        raw = np.loadtxt(ref["dataset"], delimiter=",", skiprows=1, dtype=np.float64)
        x = np.ascontiguousarray(raw[:, :-1].T, dtype=np.float32)
        if not np.array_equal(x.astype(np.float64), raw[:, :-1].T):
            raise ValueError("float32 conversion changes Covertype values")
        _, y = np.unique(raw[:, -1], return_inverse=True)
        y = y.astype(np.uint8)
        cols, rows = x.shape
        subprocess.run([str(a.selection_exporter.resolve()), str(rows), str(cols), str(ref["mtry"]), str(ref["seed"]),
                        str(a.output / "samples.bin"), str(a.output / "features.bin")], check=True)
        ids = np.fromfile(a.output / "samples.bin", dtype=np.uint32)
        features = np.fromfile(a.output / "features.bin", dtype=np.uint32)
        expected = [int(s) for s in ref["candidate_features"].split("candidate feature IDs=")[1].split()]
        if features.tolist() != expected or len(ids) != rows or len(np.unique(ids)) != rows:
            raise ValueError("selection differs from C++ benchmark")
        meta.update(candidate_features=features.tolist(), samples_sha256=sha(a.output / "samples.bin"),
                    exporter_sha256=sha(a.selection_exporter), gpu=cuda.Context.get_device().name(),
                    python=sys.version, conda_prefix=sys.prefix)
        tp = RandomForestClassifier.COMPUTE_THREADS_PER_BLOCK
        blocks = RandomForestClassifier.MAX_BLOCK_PER_FEATURE
        mod = compile_module("dfs_module.cu", (tp, 256, len(np.unique(y)), "float", "uint8_t", "uint32_t", "uint32_t", blocks, 0))
        cuda.memcpy_htod(mod.get_global("stride")[0], np.asarray(rows, dtype=np.uint32))
        tree = RandomClassifierTree()
        tree.COMPUTE_THREADS_PER_BLOCK, tree.MAX_BLOCK_PER_FEATURE = tp, blocks
        tree.max_features = len(features)
        tree.features_array = np.arange(cols, dtype=np.uint16)
        tree.features_array[:len(features)] = features
        tree.features_array_gpu = gpuarray.empty(cols, np.uint16)
        tree.labels_gpu = gpuarray.to_gpu(y)
        tree.samples_gpu = gpuarray.to_gpu(x)
        tree.impurity_left = gpuarray.empty(max(4, len(features)), np.float32)
        tree.impurity_right = gpuarray.empty(len(features), np.float32)
        tree.min_split = gpuarray.empty(len(features), np.uint32)
        tree.label_total_2d = gpuarray.zeros(len(features) * (blocks + 1) * len(np.unique(y)), np.uint32)
        tree.impurity_2d = gpuarray.empty(len(features) * blocks * 2, np.float32)
        tree.min_split_2d = gpuarray.empty(len(features) * blocks, np.uint32)
        tree.min_imp_info = cuda.pagelocked_zeros(4, np.float32)
        signatures = {"scan_total_2d": ("scan_gini_large", "PPPPii"), "scan_reduce": ("scan_reduce", "Pi"),
                      "comput_total_2d": ("compute_2d", "PPPPPPPii"), "reduce_2d": ("reduce_2d", "PPPPPi"),
                      "find_min_kernel": ("find_min_imp", "PPPi")}
        for attr, (name, sig) in signatures.items():
            kernel = mod.get_function(name); kernel.prepare(sig); setattr(tree, attr, kernel)
        sorted_gpu = gpuarray.empty((cols, rows), np.uint32)
        endpoints = np.empty(2, np.uint32)
        def split(n):
            cuda.memcpy_htod(tree.features_array_gpu.ptr, tree.features_array)
            left, right, f, pos = tree._RandomClassifierTree__gini(n, 0, sorted_gpu)
            f, pos = int(f), int(pos)
            if not 0 <= pos < n - 1 or f not in features:
                raise ValueError("invalid CudaTree split index")
            cuda.memcpy_dtoh(endpoints, int(sorted_gpu.ptr) + (f * rows + pos) * 4)
            threshold = (float(x[f, endpoints[0]]) + float(x[f, endpoints[1]])) / 2
            cuda.Context.synchronize()
            return f, threshold, pos, float(left) + float(right)
        records, validations, preparation = [], [], []
        for rnd in range(1, 4):
            for n in ref["sizes"]:
                start = time.perf_counter()
                node_ids = ids[:n]
                ordered, optimum = prepare_node(x, y, node_ids, features)
                for f, indices in ordered.items():
                    cuda.memcpy_htod(int(sorted_gpu.ptr) + f * rows * 4, indices)
                preparation.append(dict(round=rnd, samples=n, node_prepare_and_oracle_ms=(time.perf_counter()-start)*1000))
                for repeat in range(6):
                    cuda.Context.synchronize()
                    start = time.perf_counter()
                    result = split(n)
                    elapsed = (time.perf_counter()-start)*1000
                    imp, nl = validate_result(x, y, node_ids, result, optimum)
                    if repeat == 5:
                        records.append(dict(variant="cudatree", round=rnd, samples=n, cuda_ms=elapsed))
                        validations.append(dict(round=rnd, samples=n, status="passed", checked_pairs=6,
                                                feature=result[0], threshold=result[1], left_size=nl,
                                                impurity=imp, optimal_impurity=optimum, gap=imp-optimum))
                print(f"CudaTree round {rnd}/3 n={n}: {elapsed:.4f} ms; validation PASS", flush=True)
                for filename, values in [("runs.csv", records), ("splits.csv", validations), ("preparation.csv", preparation)]:
                    with (a.output / filename).open("w", newline="") as file:
                        writer=csv.DictWriter(file,list(values[0])); writer.writeheader(); writer.writerows(values)
        meta.update(status="passed", measured_observations=len(records), validated_calls=len(records)*6,
                    original_sources={name:sha(ROOT/"third_party/CudaTree/cudatree"/name) for name in ["random_tree.py","cuda_kernels/dfs_module.cu","cuda_kernels/common_func.cu"]},
                    compatibility_sources={name:sha(compat/name) for name in ["random_tree.py","cuda_kernels/dfs_module.cu","cuda_kernels/common_func.cu"]})
    except Exception as error:
        meta.update(status="failed", error=str(error)); raise
    finally:
        save()


if __name__ == "__main__":
    main()
