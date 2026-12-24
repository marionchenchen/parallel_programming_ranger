# CudaTree 對照工具

> 在 `main` 上所有實驗共用一個環境：`conda env create -f environment.yml`，再執行 `./run_all_exps.sh data`（見 [experiment.md](../../../experiment.md)）。以下的 `PPfinal` 與獨立的 CudaTree 環境是在 `data-level` branch 開發時的設定，保留作為紀錄。

原始碼位於 `third_party/CudaTree/`，來源與固定版本見 [第三方清單](../../../third_party/README.md)。Python 3／CUDA 12 相容性調整只寫入本目錄的 `compat/`，不修改第三方原始碼。

```bash
# 從 repository 根目錄建立獨立環境（需要網路）
conda env create -p ./experiments/data_level/cudatree/env -f experiments/data_level/cudatree/environment.yml
conda activate ./experiments/data_level/cudatree/env
python experiments/data_level/cudatree/benchmark_cudatree_node.py --help
python experiments/data_level/cudatree/run_cudatree.py --help
```

`benchmark_cudatree_node.py` 需要 data-level 單節點實驗的 manifest 與 selection exporter；使用 `--reference`、`--output`、`--selection-exporter` 指定。Exporter 可在 PPfinal 環境執行 `cmake --build build/data-level --target export_node_selection -j4` 建置，產物為 `build/data-level/export_node_selection`。

`benchmark.py`、`benchmark_worker.py`、`prepare_ranger.py`、`render_table.py` 保留原有完整森林對照流程。`benchmark.py` 會建立 NumPy 資料、依序啟動各方法；原生 ranger 需先在此獨立環境執行 `prepare_ranger.py`。wiseRF 為歷史 Python 2 工具，另需 `environment-wiserf.yml` 指定的環境與可取得的舊套件；本次未搬入舊環境或二進位套件。

CudaTree 的 CPU Parakeet helpers 改用一般 Python；其 bootstrap 與 ranger 不同，因此這些數字不能宣稱完整重現原論文。環境、build、data、compat、快取與實驗輸出都不進 Git。

## 純 GPU bootstrap 保留重複樣本

`benchmark_worker.py --method gpu --bootstrap-mode with-replacement` 每棵樹有放回地抽 `n` 次。GPU 按每筆樣本的抽中次數展開預排序索引，DFS 和 BFS 都以展開後的樣本數計算 Gini。此模式沿用 CudaTree 的亂數產生器。歷史結果使用預設的 `unique` 模式，每個入袋 ID 只保留一次。

```bash
mkdir -p results/data_level
python experiments/data_level/cudatree/benchmark_worker.py \
  --method gpu --bootstrap-mode with-replacement \
  --rows 581012 --trees 100 --mtry 7 --threads 1 --seed 42 \
  --bfs-threshold 37390 \
  --output "$PWD/results/data_level/cudatree-bootstrap-with-replacement.json"
```

輸出中的 `details.bootstrap_mode` 記錄抽樣方式。新模式使用獨立的相容副本，並將大節點 BFS 的平方計數改以 64 位元累加。

## 在原版 CudaTree 替換 DFS splitter

`benchmark_worker.py --method gpu --bootstrap-mode unique --data-level-library <libcudatree_data_level.so>` 透過同一個 CUDA context 呼叫四項優化版。CudaTree 繼續負責 bootstrap、候選特徵、樹節點 partition 和 GPU BFS。DFS 計時涵蓋傳回節點 IDs、執行四項優化 splitter，以及將切分結果轉成 CudaTree 使用的左右 impurity。

`compare_dfs_replacement.py` 會產生共用抽樣清單，交替量測原版與替換版，並核對兩組都讀取同一份清單。建置與重跑指令見 [Data-level 實驗 README](../README.md#cudatree-gpu-only-sweep)。

加上 `--data-level-device-input` 可使用 GPU 直連的 DFS splitter。它直接讀取 CudaTree 的 GPU 節點索引和候選特徵，並從贏得切分的類別平方和算出左右 impurity。`compare_dfs_replacement.py --device-input --draws-from <draws 目錄>` 量測這個版本，並在輸出記錄抽樣清單 SHA256。

原始版也可用 `-DPP_CUDA_SERIAL_NO_OPT=ON -DPP_BUILD_CUDATREE_BRIDGE=ON` 建置直連 splitter，量測時搭配 `--data-level-device-input --data-level-variant original`。原始 splitter 保留自己的排序與 reduction，節點 IDs 和候選特徵留在 GPU，CPU 從 reduction 回傳的少量結果算出兩側 impurity。含兩種 bridge 的六組實驗指令見 [實驗交接](../../../experiment.md)。
