# Covertype Random Forest training times

| Dataset | wiseRF | scikit-learn | ranger | CudaTree GPU DFS → BFS | CPU + GPU sklearn + CudaTree |
|---|---|---|---|---|---|
| covertype | 0.20s | 0.13s | 0.14s | 1.10s | 0.49s |

10,000 rows; 54 predictors; 16 trees; mtry=7 (floor(sqrt(n_features))); seed=42; bootstrap enabled. Table shows the arithmetic mean of 3 round(s).

Arithmetic mean of 3 formal fits per method, each after warmup; exclude CSV parsing, compilation, prediction, OOB evaluation and model serialization. Include per-fit preprocessing.

Upstream hybridforest with sklearn CPU backend, 8 CPU workers plus one GPU host worker. All share the same 8 logical CPUs.

Per-round training seconds and sample standard deviation:

| Method | Round 1 | Round 2 | Round 3 | Mean | Sample SD |
|---|---|---|---|---|---|
| wiserf | 0.212131 | 0.190613 | 0.196507 | 0.199750 | 0.011120 |
| sklearn | 0.133456 | 0.173691 | 0.092540 | 0.133229 | 0.040576 |
| ranger | 0.082383 | 0.211609 | 0.140656 | 0.144883 | 0.064716 |
| gpu | 0.936857 | 1.303842 | 1.073012 | 1.104570 | 0.185517 |
| hybrid | 0.534591 | 0.450457 | 0.490445 | 0.491831 | 0.042084 |

CPU+GPU round 1: CPU 8 trees / GPU 8 trees, CPU workers=8.

CPU+GPU round 2: CPU 8 trees / GPU 8 trees, CPU workers=8.

CPU+GPU round 3: CPU 8 trees / GPU 8 trees, CPU workers=8.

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
