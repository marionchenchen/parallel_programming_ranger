# Native ranger versus the one-run CUDA threshold sweep

All 25 settings use full Covertype, 100 trees, mtry=7, one CPU worker, seed=42, bootstrap, DFS, unlimited depth, minbucket=1, sample fraction=1, OOB enabled. Each setting has one measured run and no warmup. Threshold measurements reuse the completed 5k–100k sweep and any requested additional thresholds; native ranger is measured separately with the same binary, dataset and CLI arguments. This does not use the earlier three-round average.

Time is PP_METRICS.grow_ms / 1000. CSV loading, global preprocessing, initial GPU upload, OOB and model output are excluded. Dashed line repeats the single CPU reference value, not additional CPU measurements. Adjacent categories are connected for display; Ranger CPU has no numerical threshold.

The lower panel shows actual CUDA best-split calls (not kernel launches), summed over all 100 trees. Native ranger has zero GPU calls.

| Setting | Growth (s) | Speedup vs ranger | GPU best split calls |
|---|---:|---:|---:|
| Ranger CPU | 259.822589 | 1.000× | 0 |
| CUDA if node > 5k | 286.979192 | 0.905× | 22764 |
| CUDA if node > 10k | 217.350129 | 1.195× | 12345 |
| CUDA if node > 15k | 193.966249 | 1.340× | 8581 |
| CUDA if node > 20k | 185.750231 | 1.399× | 6632 |
| CUDA if node > 25k | 178.574136 | 1.455× | 5523 |
| CUDA if node > 30k | 172.278331 | 1.508× | 4632 |
| CUDA if node > 35k | 170.859775 | 1.521× | 4015 |
| CUDA if node > 40k | 169.230328 | 1.535× | 3543 |
| CUDA if node > 45k | 212.582350 | 1.222× | 3217 |
| CUDA if node > 50k | 172.717711 | 1.504× | 2943 |
| CUDA if node > 55k | 174.022725 | 1.493× | 2718 |
| CUDA if node > 60k | 168.995144 | 1.537× | 2546 |
| CUDA if node > 65k | 169.162497 | 1.536× | 2373 |
| CUDA if node > 70k | 160.798916 | 1.616× | 2257 |
| CUDA if node > 75k | 150.506742 | 1.726× | 2139 |
| CUDA if node > 80k | 151.879052 | 1.711× | 2025 |
| CUDA if node > 85k | 150.404997 | 1.727× | 1937 |
| CUDA if node > 90k | 151.665928 | 1.713× | 1851 |
| CUDA if node > 95k | 152.748698 | 1.701× | 1750 |
| CUDA if node > 100k | 155.811516 | 1.668× | 1673 |
| CUDA if node > 200k | 183.739478 | 1.414× | 881 |
| CUDA if node > 300k | 189.415772 | 1.372× | 510 |
| CUDA if node > 400k | 197.084190 | 1.318× | 362 |
| CUDA if node > 500k | 217.227699 | 1.196× | 266 |

All serialized forests and OOB outputs have identical SHA256 hashes. Single-run differences do not establish a statistically optimal threshold.

An incomplete CPU attempt inside the execution sandbox was stopped to match the unrestricted execution context of the CUDA sweep. Its record is retained in ranger_baseline_interrupted_attempts and excluded from this figure.
