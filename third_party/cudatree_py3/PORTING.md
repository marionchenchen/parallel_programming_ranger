# CudaTree（移植版）

來源：<https://github.com/EasonLiao/CudaTree>（BSD-3，見 `LICENSE`）。只收 `cudatree/` 套件，作為實驗的比較基準。

原版是 Python 2.7 + 舊版 CUDA，為了在 CUDA 12 上執行做了以下最小修改，演算法不變：

- Python 2 → 3（`2to3`）
- 移除 parakeet JIT，函式直接執行
- texture reference API 已移除，`tex_mark` 改為裝置端指標
- `__shfl_up` → `__shfl_up_sync`
- 原本靠 parakeet 不做邊界檢查而讀到舊索引的地方，加上邊界保護
