# Native ranger versus the one-run CUDA threshold sweep

All 21 settings use full Covertype, 100 trees, mtry=7, one CPU worker, seed=42, bootstrap, DFS, unlimited depth, minbucket=1, sample fraction=1, OOB enabled. Each setting has one measured run and no warmup. Threshold measurements reuse the completed 5k–100k sweep; native ranger is measured separately with the same binary, dataset and CLI arguments. This does not use the earlier three-round average.

Time is PP_METRICS.grow_ms / 1000. CSV loading, global preprocessing, initial GPU upload, OOB and model output are excluded. Dashed line repeats the single CPU reference value, not additional CPU measurements. Adjacent categories are connected for display; Ranger CPU has no numerical threshold.

| Setting | Growth (s) | Speedup vs ranger |
|---|---:|---:|
| Ranger CPU | 259.822589 | 1.000× |
| CUDA if node > 5k | 286.979192 | 0.905× |
| CUDA if node > 10k | 217.350129 | 1.195× |
| CUDA if node > 15k | 193.966249 | 1.340× |
| CUDA if node > 20k | 185.750231 | 1.399× |
| CUDA if node > 25k | 178.574136 | 1.455× |
| CUDA if node > 30k | 172.278331 | 1.508× |
| CUDA if node > 35k | 170.859775 | 1.521× |
| CUDA if node > 40k | 169.230328 | 1.535× |
| CUDA if node > 45k | 212.582350 | 1.222× |
| CUDA if node > 50k | 172.717711 | 1.504× |
| CUDA if node > 55k | 174.022725 | 1.493× |
| CUDA if node > 60k | 168.995144 | 1.537× |
| CUDA if node > 65k | 169.162497 | 1.536× |
| CUDA if node > 70k | 160.798916 | 1.616× |
| CUDA if node > 75k | 150.506742 | 1.726× |
| CUDA if node > 80k | 151.879052 | 1.711× |
| CUDA if node > 85k | 150.404997 | 1.727× |
| CUDA if node > 90k | 151.665928 | 1.713× |
| CUDA if node > 95k | 152.748698 | 1.701× |
| CUDA if node > 100k | 155.811516 | 1.668× |

All serialized forests and OOB outputs have identical SHA256 hashes. Single-run differences do not establish a statistically optimal threshold.

An incomplete CPU attempt inside the execution sandbox was stopped to match the unrestricted execution context of the CUDA sweep. Its record is retained in ranger_baseline_interrupted_attempts and excluded from this figure.
