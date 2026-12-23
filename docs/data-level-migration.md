# PPlocal → data-level 分支

從共用 repo 的 master 建立 data-level，來源為 PPlocal 當下工作目錄，包含尚未 commit 的新實作與測試。PPlocal 保留原樣，未複製它的 Git 歷史。

| 原位置 | 新位置 |
|---|---|
| src/、include/、tests/、CMake 與環境設定 | cpp_version/data_level/ |
| scripts/train.py、gpu_common.py、prepare_ranger*.py | cpp_version/data_level/scripts/ |
| scripts/prepare_benchmark_datasets.py | data_prepare/ |
| 單節點 benchmark、ablation、前處理及畫圖 | experiments/data_level/ 下依目的分類 |
| reference/cudatree_implement/*.py 與環境設定 | experiments/data_level/cudatree/ 或 threshold/ |
| reference/CudaTree | third_party/CudaTree/，保留授權與版本 |
| reference/ranger | 使用共用 repo 自帶核心，不重複收錄 |
| README.md | cpp_version/data_level/README.md，更新指令與路徑 |
| note.md、引用圖片、proposal | docs/ |
| data/、build*/、results/、plot/、已安裝環境與快取 | 留在 PPlocal，不搬入 repo |

兩份 ranger 編譯所需核心檔及 CLI 檔案已比對，文字內容相同，差異為換行格式。Data-level 延續原先產生 overlay 的方式，核心原始碼無修改。未來 node-level 合併若更動 hook 所在內容，prepare_ranger.py 會明確報錯，屆時再整合介面。

本次搬移的 source snapshots 改用 repository 相對路徑；既有實驗 manifest 仍保留在 PPlocal。延伸舊實驗時需處理路徑與來源 checksum，不能直接將舊資料標記為新版執行結果。

## 搬移後驗證（2026-12-11）

- Python unittest：38 項通過。
- 16 個 CLI 入口以不同工作目錄（/tmp）執行 --help 通過。
- CPU 與 CUDA 正式版本均建置成功；額外驗證 gpu_prepare_benchmark、split_benchmark_transfer_pinned、split_benchmark_ablation_original 皆編譯成功。
- 兩個 build 的 CTest：ranger_node、split_cpu、forest_equivalence 均通過；CUDA 執行測試因作業系統未開放 GPU 存取而略過，未宣稱已驗證 GPU 運算。
- 搬入的 C++／CUDA 演算法原始碼逐檔比對，與 PPlocal 相同。
- 文件連結、實驗來源路徑與 Git 忽略規則已檢查；共用 ranger 核心及 CLI 原始檔無修改。

變更仍在本機工作目錄，尚未 commit 或 push。
