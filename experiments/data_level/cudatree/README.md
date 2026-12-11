# CudaTree 對照工具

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
