# Covertype Random Forest training times

| Dataset | wiseRF | scikit-learn | ranger | CudaTree GPU DFS → BFS | CPU + GPU sklearn + CudaTree |
|---|---|---|---|---|---|
| covertype | 178.31s | 70.52s | 127.81s | 69.90s | 61.46s |

581,012 rows; 54 predictors; 100 trees; mtry=8; seed=42; bootstrap enabled.

One formal fit per method after warmup; exclude CSV parsing, compilation, prediction, OOB evaluation and model serialization. Include per-fit preprocessing.

Upstream hybridforest with sklearn CPU backend, 7 CPU workers + one GPU host worker.

Measured allocation: CPU 63 trees; GPU 37 trees.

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
