# Per-node CUDA data-level threshold experiment

Covertype 581,012 rows, 54 features, 100 trees, mtry=7, seed=42, bootstrap enabled, DFS, one CPU worker. 3 rounds per setting, same seed in every round.

| Setting | Mean ± sample SD (s) | Speedup vs ranger | GPU searches | Native ranger searches |
|---|---|---|---|---|
| Ranger CPU | 244.731983 ± 3.187548 | 1.000× | 0 | 1266212 |
| CUDA if node > 10k | 207.366172 ± 4.665746 | 1.180× | 12345 | 1253867 |
| CUDA if node > 20k | 172.008739 ± 0.707591 | 1.423× | 6632 | 1259580 |
| CUDA if node > 30k | 165.612273 ± 4.182839 | 1.478× | 4632 | 1261580 |

Timing uses `PP_METRICS.grow_ms`: tree construction, partitioning, node transfers and split search. Excludes CSV parsing, global ranger preprocessing, initial GPU upload, OOB, and model I/O. `total_seconds` in CSV includes initialization and model output. This differs from the earlier sklearn/CudaTree fit-time comparison.

Routing uses the number of sample IDs in each node, including bootstrap repetitions: GPU iff n > threshold, otherwise the original ranger SmallQ/LargeQ search. Pure/terminal nodes are handled by ranger before split search.

All settings use the same current project CUDA data-level splitter; no CudaTree or GPU BFS batching is used. Native ranger and threshold runs must produce identical serialized forest SHA256 values. GPU errors fail the experiment, with no automatic CPU retry.

Hardware: 11th Gen Intel(R) Core(TM) i5-11300H @ 3.10GHz; NVIDIA GeForce RTX 3060 Laptop GPU, 6144 MiB, 546.80. CPU worker=1.

Each run saves routing counters and actual minimum GPU / maximum native node sizes. Model binaries are hashed then deleted. Per-round raw measurements are in `rounds.csv`; logs and full metrics are under `round_01/` etc. Error bars show sample SD, not confidence intervals.
