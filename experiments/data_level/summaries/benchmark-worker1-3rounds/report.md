# Covertype Random Forest training times

| Dataset | wiseRF | scikit-learn | ranger | CudaTree GPU DFS → BFS | CPU + GPU sklearn + CudaTree |
|---|---|---|---|---|---|
| covertype | 629.07s | 165.35s | 290.53s | 64.87s | 55.00s |

581,012 rows; 54 predictors; 100 trees; mtry=7 (floor(sqrt(n_features))); seed=42; bootstrap enabled. Table shows the arithmetic mean of 3 round(s).

Arithmetic mean of 3 formal fits per method, each after warmup; exclude CSV parsing, compilation, prediction, OOB evaluation and model serialization. Include per-fit preprocessing.

Upstream hybridforest with sklearn CPU backend, 1 CPU workers plus one GPU host worker. All share the same 8 logical CPUs.

Per-round training seconds and sample standard deviation:

| Method | Round 1 | Round 2 | Round 3 | Mean | Sample SD |
|---|---|---|---|---|---|
| wiserf | 756.713988 | 571.094099 | 559.409487 | 629.072525 | 110.695031 |
| sklearn | 179.269854 | 162.292162 | 154.475611 | 165.345876 | 12.676060 |
| ranger | 336.588967 | 272.534492 | 262.469240 | 290.530899 | 40.203687 |
| gpu | 67.225221 | 64.598778 | 62.786341 | 64.870114 | 2.231845 |
| hybrid | 55.631842 | 56.084637 | 53.298335 | 55.004938 | 1.495201 |

CPU+GPU round 1: CPU 30 trees / GPU 70 trees, CPU workers=1.

CPU+GPU round 2: CPU 29 trees / GPU 71 trees, CPU workers=1.

CPU+GPU round 3: CPU 29 trees / GPU 71 trees, CPU workers=1.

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

Excluded 2 incomplete formal attempt(s), retained under failed_attempts/. Diagnostic runs in that directory are also excluded. Only successful complete fits are included in the per-round statistics and mean.
