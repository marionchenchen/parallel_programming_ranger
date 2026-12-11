# Covertype Random Forest training times

| Dataset | wiseRF | scikit-learn | ranger | CudaTree GPU DFS → BFS | CPU + GPU sklearn + CudaTree |
|---|---|---|---|---|---|
| covertype | 135.83s | 54.24s | 99.45s | 65.56s | 50.10s |

581,012 rows; 54 predictors; 100 trees; mtry=7 (floor(sqrt(n_features))); seed=42; bootstrap enabled. Table shows the arithmetic mean of 3 round(s).

Arithmetic mean of 3 formal fits per method, each after warmup; exclude CSV parsing, compilation, prediction, OOB evaluation and model serialization. Include per-fit preprocessing.

Upstream hybridforest with sklearn CPU backend, 8 CPU workers plus one GPU host worker. All share the same 8 logical CPUs.

Per-round training seconds and sample standard deviation:

| Method | Round 1 | Round 2 | Round 3 | Mean | Sample SD |
|---|---|---|---|---|---|
| wiserf | 148.020573 | 136.619020 | 122.844011 | 135.827868 | 12.606913 |
| sklearn | 52.117432 | 60.039658 | 50.572299 | 54.243130 | 5.079042 |
| ranger | 105.295990 | 110.911101 | 82.146072 | 99.451054 | 15.247268 |
| gpu | 67.592095 | 67.994003 | 61.102482 | 65.562860 | 3.868024 |
| hybrid | 55.744309 | 52.035253 | 42.527430 | 50.102330 | 6.817156 |

CPU+GPU round 1: CPU 72 trees / GPU 28 trees, CPU workers=8.

CPU+GPU round 2: CPU 72 trees / GPU 28 trees, CPU workers=8.

CPU+GPU round 3: CPU 72 trees / GPU 28 trees, CPU workers=8.

Rotate method order by one position each round; same seed in every round.

Limitations:

- wiseRF 1.1 instead of paper 1.5.11.
- CudaTree bootstrap discards repeated draw indices, unlike weighted bootstrap in sklearn/ranger.
- CudaTree CPU helpers run as Python instead of original Parakeet JIT.
- Same seed and mtry do not produce identical forests across implementations.

CPU: Intel Core i5-11300H (4 physical cores, 8 logical CPUs). GPU: RTX 3060 Laptop GPU (6 GB).

Software versions:

- wiserf: 1.1 (official Anaconda archive; paper used 1.5.11)
- sklearn: 1.9.1
- ranger: ranger 0.18.0 native C++ core
- gpu: CudaTree 0.6 with Python 3 / CUDA 12 compatibility patches
- hybrid: CudaTree 0.6 with Python 3 / CUDA 12 compatibility patches

Per-method JSON and logs retain versions, validation probes and timing details. Training probe accuracy is not held-out test accuracy. GPU+CPU tree allocation depends on measured worker progress.
