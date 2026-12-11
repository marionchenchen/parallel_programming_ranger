"""CPU validation of CudaTree's weighted Gini and DIFF_THRESHOLD policy."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "cpp_version/data_level/scripts"))
from project_paths import ROOT

import numpy as np


def prepare_node(x, labels, ids, features):
    ordered = {}
    best = float("inf")
    classes = int(labels.max()) + 1
    sizes = np.arange(1, len(ids), dtype=np.float64)
    for f in features:
        f = int(f)
        si = ids[np.argsort(x[f, ids], kind="stable")]
        ordered[f] = np.ascontiguousarray(si, dtype=np.uint32)
        values = x[f, si].astype(np.float64)
        counts = np.cumsum(labels[si, None] == np.arange(classes), axis=0, dtype=np.int64)
        left = counts[:-1]
        right = counts[-1] - left
        score = np.sum(left * left, axis=1) / sizes + np.sum(right * right, axis=1) / (len(ids) - sizes)
        legal = values[:-1] + 1e-5 < values[1:]
        if legal.any():
            best = min(best, float(np.min(1 - score[legal] / len(ids))))
    return ordered, best


def validate_result(x, labels, ids, result, best):
    f, threshold, position, reported = result
    mask = x[f, ids] <= threshold
    nl = int(mask.sum())
    if not 0 < nl < len(ids) or nl != position + 1:
        raise ValueError("CudaTree produced an invalid partition")
    left = np.bincount(labels[ids[mask]], minlength=int(labels.max()) + 1).astype(np.float64)
    right = np.bincount(labels[ids[~mask]], minlength=len(left)).astype(np.float64)
    impurity = 1 - (np.dot(left, left) / nl + np.dot(right, right) / (len(ids) - nl)) / len(ids)
    # CudaTree stores each weighted child impurity in float32 and uses their
    # float32 sum during reduction, unlike the exact double PP splitter.
    if abs(impurity - reported) > 2e-6 or impurity - best > 2e-6:
        raise ValueError(f"CudaTree Gini validation failed: actual={impurity}, reported={reported}, optimum={best}")
    return float(impurity), nl
