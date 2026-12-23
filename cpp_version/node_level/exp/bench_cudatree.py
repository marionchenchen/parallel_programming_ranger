"""CudaTree (ported to Python 3 / CUDA 12 / sm_86) on the same CSVs as the Ranger benchmarks.
usage: bench_cudatree.py ROWS NTREES [--check-sklearn]
Fit time is wall time of forest.fit (bootstrap + all trees), after the CUDA context and kernels are warmed up."""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import pycuda.autoinit  # noqa: F401
import pycuda.driver as drv

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "third_party" / "cudatree_py3"))
from cudatree import RandomForestClassifier

rows, ntrees = int(sys.argv[1]), int(sys.argv[2])
data = f"{ROOT}/data_prepare/data/prepared/"
train = pd.read_csv(f"{data}train_{rows}.csv")
test = pd.read_csv(f"{data}test_5000.csv")
x = np.ascontiguousarray(train.drop(columns="label").values.astype(np.float32))
classes = np.sort(train.label.unique())
y = np.searchsorted(classes, train.label.values).astype(np.int32)
xt = np.ascontiguousarray(test.drop(columns="label").values.astype(np.float32))
yt = np.searchsorted(classes, test.label.values).astype(np.int32)

def fit(n):
    forest = RandomForestClassifier(n_estimators=n, max_features=8, bootstrap=True, min_samples_split=1)
    drv.Context.synchronize()
    start = time.time()
    forest.fit(x, y)
    drv.Context.synchronize()
    return forest, time.time() - start

if "--warm" in sys.argv:
    fit(2)  # compile kernels and warm the context outside the timed run
forest, seconds = fit(ntrees)
pred = forest.predict(xt)
acc = float(np.mean(pred == yt))
print(f"cudatree rows={rows} trees={ntrees} fit_s={seconds:.3f} test_acc={acc:.4f}")
if "--check-sklearn" in sys.argv:
    from sklearn.ensemble import RandomForestClassifier as SK
    sk = SK(n_estimators=ntrees, max_features=8, n_jobs=1, random_state=0).fit(x, y)
    print(f"sklearn  rows={rows} trees={ntrees} test_acc={float(np.mean(sk.predict(xt) == yt)):.4f}")
