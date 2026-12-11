# Covertype Random Forest training times

| Dataset | wiseRF | scikit-learn | ranger | CudaTree GPU DFS → BFS | CPU + GPU sklearn + CudaTree |
|---|---|---|---|---|---|
| covertype | 0.16s | 0.10s | 0.09s | 0.65s | 0.45s |

10,000 rows; 54 predictors; 14 trees; mtry=8; seed=42; bootstrap enabled.

One formal fit per method after warmup; exclude CSV parsing, compilation, prediction, OOB evaluation and model serialization. Include per-fit preprocessing.

Upstream hybridforest with sklearn CPU backend, 7 CPU workers + one GPU host worker.

Limitations:

- wiseRF 1.1 instead of paper 1.5.11.
- CudaTree bootstrap discards repeated draw indices, unlike weighted bootstrap in sklearn/ranger.
- CudaTree CPU helpers run as Python instead of original Parakeet JIT.
- Same seed and mtry do not produce identical forests across implementations.

CPU: Intel Core i5-11300H (4 physical cores, 8 logical CPUs). GPU: RTX 3060 Laptop GPU (6 GB).

Per-method JSON and logs retain versions, validation probes and timing details. Training probe accuracy is not held-out test accuracy. GPU+CPU tree allocation depends on measured worker progress.
