# Covertype threshold sweep: 5k to 100k, step 5k

Status: complete, 20/20 settings. Each setting has exactly one measured training run and no separate warmup.

Full Covertype: 581,012 rows / 54 predictors; ntree=100, mtry=7. Other public training defaults: CPU worker=1, bootstrap on, seed=42, DFS, unlimited depth, minbucket=1, minimum node size=1, sample fraction=1, OOB enabled.

GPU computes the best split only when the number of sample IDs in the node is strictly greater than the threshold. Equal or smaller nodes use original ranger SmallQ/LargeQ. Bootstrap repetitions count toward node size.

Lowest observed forest growth time: threshold 85,000, 150.404997 seconds. This is a single-run observation; no standard deviation or uncertainty intervals are estimated.

| Threshold | Growth (s) | Total (s) | GPU searches | Ranger searches | OOB error |
|---|---|---|---|---|---|
| 5,000 | 286.979192 | 304.131319 | 22764 | 1243448 | 0.15887800 |
| 10,000 | 217.350129 | 233.776234 | 12345 | 1253867 | 0.15887800 |
| 15,000 | 193.966249 | 210.669567 | 8581 | 1257631 | 0.15887800 |
| 20,000 | 185.750231 | 202.964543 | 6632 | 1259580 | 0.15887800 |
| 25,000 | 178.574136 | 195.516957 | 5523 | 1260689 | 0.15887800 |
| 30,000 | 172.278331 | 189.202726 | 4632 | 1261580 | 0.15887800 |
| 35,000 | 170.859775 | 187.720661 | 4015 | 1262197 | 0.15887800 |
| 40,000 | 169.230328 | 185.902938 | 3543 | 1262669 | 0.15887800 |
| 45,000 | 212.582350 | 229.501459 | 3217 | 1262995 | 0.15887800 |
| 50,000 | 172.717711 | 189.513051 | 2943 | 1263269 | 0.15887800 |
| 55,000 | 174.022725 | 192.098027 | 2718 | 1263494 | 0.15887800 |
| 60,000 | 168.995144 | 185.621138 | 2546 | 1263666 | 0.15887800 |
| 65,000 | 169.162497 | 186.372441 | 2373 | 1263839 | 0.15887800 |
| 70,000 | 160.798916 | 177.540274 | 2257 | 1263955 | 0.15887800 |
| 75,000 | 150.506742 | 167.430772 | 2139 | 1264073 | 0.15887800 |
| 80,000 | 151.879052 | 168.712004 | 2025 | 1264187 | 0.15887800 |
| 85,000 | 150.404997 | 166.867618 | 1937 | 1264275 | 0.15887800 |
| 90,000 | 151.665928 | 167.818356 | 1851 | 1264361 | 0.15887800 |
| 95,000 | 152.748698 | 169.081645 | 1750 | 1264462 | 0.15887800 |
| 100,000 | 155.811516 | 171.660167 | 1673 | 1264539 | 0.15887800 |

Growth time is `PP_METRICS.grow_ms`: tree construction, partitioning, GPU queueing, per-node transfers and split searches. It excludes CSV loading, global preprocessing, initial GPU upload, OOB evaluation and model output. Total CLI time includes those costs.

Per-threshold commands, metrics, OOB matrices and raw logs are saved under `threshold_XXXXX/`. Identical serialized forest and OOB hashes are required across thresholds. Models are removed after hash verification to avoid retaining identical copies.

Hardware: 11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz; NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 546.80.

Recovery: 1 incomplete attempt(s) were terminated and excluded. Their logs are retained in `interrupted_attempts/`; each threshold still has exactly one completed measurement.
