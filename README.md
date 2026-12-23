# Parallel Programming Ranger

以 ranger 為基礎的 Random Forest 平行化專案。本分支為 `data-level`，從 `master` 建立；node-level 實作目前位於 `node-level` 分支。原版說明見 [README.ranger.md](README.ranger.md)。

## Covertype 實驗

- [跑正式實驗或 smoke 測試](experiment.md)。從環境安裝、選 GPU、執行腳本到回傳結果，都在這份交接文件。
- [查看已發布的圖表和數據](experiments/data_level/README.md#gallery-1)。重跑的完整輸出留在本機 `results/data_level/`，發布的圖表和 CSV 整理到 `experiments/data_level/`。

## 目錄

```text
cpp_version/data_level/       CUDA data-level 實作、建置、環境與測試
experiment.md                組員跑實驗的步驟、輸出位置與回傳清單
experiments/data_level/       實驗程式、已發布的圖集與數據摘要
data_prepare/                共用資料下載與轉換工具
third_party/CudaTree/        固定版本的外部參考實作（含授權）
docs/                       Proposal、論文與研究筆記
src/                        ranger 原始核心
R/, man/, tests/             原版 R 套件與測試
build/, data/, results/      本機產物，由 Git 忽略
```

## 快速開始

以下是單次訓練與單節點測試的指令，從 repository 根目錄執行，使用 Linux／WSL、Conda 與 NVIDIA GPU。

```bash
conda env create -f cpp_version/data_level/environment.yml
conda activate PPfinal
(cd cpp_version/data_level && cmake --workflow --preset pp)
python cpp_version/data_level/scripts/train.py --dataset covertype
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --sizes 3000 --repeats 31 --warmup 5
```

GPU 架構預設 `86`；其他硬體請調整 `cpp_version/data_level/CMakePresets.json`。缺少資料時訓練入口會下載指定資料集。資料放在 `data/table1/`，訓練與實驗輸出放在 `results/data_level/`。

- [Data-level 操作與實作說明](cpp_version/data_level/README.md)
- [在自己的 hybrid 中呼叫四項優化的單節點 split](cpp_version/data_level/README.md#hybrid-split-api)
- [資料準備](data_prepare/README.md)
- [搬移紀錄與對照](docs/data-level-migration.md)
- [研究筆記](docs/data-level-notes.md)

## 驗證

只有 CPU 的環境也可以建置與驗證；CUDA 測試會略過。

```bash
cmake -S cpp_version/data_level -B build/data-level-cpu -DPP_ENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/data-level-cpu -j4
ctest --test-dir build/data-level-cpu --output-on-failure
python -m unittest discover -s cpp_version/data_level/tests -p 'test_*.py'
```

Data-level 目前獨立建置，在 build 目錄產生 ranger overlay，直接讀取本 repo 的 ranger 核心。核心與共用 CLI 原始檔保留原樣；未來與 node-level 合併時，需另行整合兩種 backend 的介面。
