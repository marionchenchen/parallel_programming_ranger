# Node-level：逐層批次建樹（CPU / GPU）

> 本 repo 是 [imbs-hl/ranger](https://github.com/imbs-hl/ranger) 的 fork（基於 commit `dafa5db`）。原版 Ranger 的說明保留在 [README.ranger.md](README.ranger.md)。

這個分支在 Ranger 的 C++ 版（`cpp_version`）上加了 **node-level 平行**：同一棵樹、同一個深度（一「層」）所有還要搜尋切分點的節點，收成一個 **batch**，一次交給後端搜尋；GPU 後端是 **一個 CUDA block 處理一個節點**。

- 一次只訓練一棵樹，主機端只用一條執行緒（`--nthreads 1`）。這個分支**不做**跨樹平行。
- 預設仍是原版 Ranger（`--split-backend native`），不加參數時行為與原版相同。
- 所有後端建出的森林與原版逐位元組相同（同樣的資料、`--seed`、`--mtry`），可以直接用 `cmp` 比對。
- 實驗結果與圖表報告：<https://hackmd.io/@moony93331/Skv3nXEx7x>（實驗數據不放在 repo 裡）。

## 1. 快速開始

```bash
# 在 repo 根目錄（parallel_programming_ranger/）執行

# (a) 只有 CPU：不需要 CUDA
cmake -S cpp_version -B build-cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j8
(cd build-cpu && ctest --output-on-failure)

# (b) 含 GPU 後端：需要 CUDA toolkit 與 CMake >= 3.16（3.18 以下只能指定一個架構），架構要換成你的 GPU
#     （RTX 3090 / 3090 Ti = 86，RTX 4090 = 89，RTX 5090 = 120；用 nvidia-smi --query-gpu=compute_cap --format=csv 查）
cmake -S cpp_version -B build-gpu -DCMAKE_BUILD_TYPE=Release \
      -DRANGER_NODE_LEVEL_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-gpu -j8
```

建置完成後，執行檔是 `build-*/ranger`（CMake target 名為 `ranger-cli`，輸出檔名 `ranger`）。

### 準備資料

實驗用 UCI Covertype（7 類、54 個數值特徵）。`data_prepare/prepare.py` 會做分層抽樣，產生 1k／5k／10k／50k／100k／500k 筆的訓練集與一份 5,000 筆的測試集，產生方式與資料來源見 [`data_prepare/README.md`](data_prepare/README.md)。

訓練檔格式：CSV、第一列是欄名、有一欄 `label`、其他欄全是數值。以下假設資料在 `data=data_prepare/data/prepared`。

### 跑一次（以 50k 筆、100 棵為例）

```bash
data=data_prepare/data/prepared
common=(--file $data/train_50000.csv --depvarname label --ntree 100 --mtry 8 --minbucket 1 --nthreads 1 --seed 42 --write)
mkdir -p out

# 原版 Ranger（基準）
build-gpu/ranger "${common[@]}" --outprefix out/native

# CPU 版 batch 後端（逐層收集節點，CPU 搜尋）
build-gpu/ranger "${common[@]}" --split-backend batch-cpu --split-prepare fused --outprefix out/batch-cpu

# GPU：純 node-level（目前最佳設定）。gpu.sh 讓程式只看得到一張 GPU
cpp_version/node_level/gpu.sh build-gpu/ranger "${common[@]}" \
    --split-backend node-v2 --split-prepare gpusort --split-partition device \
    --split-profile out/node-v2 --outprefix out/node-v2

# 三者的森林必須完全相同
cmp out/native.forest out/batch-cpu.forest && cmp out/native.forest out/node-v2.forest && echo "forest identical"
```

（多張 GPU 時用 `RANGER_GPU_INDEX=1 cpp_version/node_level/gpu.sh ...` 選卡，預設 0。）

`--split-profile PREFIX` 會另外寫出計時 CSV（見第 5 節），訓練時間在 `PREFIX.summary.csv` 的 `grow_ms` 欄。

## 一鍵重跑實驗

```bash
# 第一次：安裝 Python 套件（建議用 venv；script 會自動使用 repo 根目錄的 .venv）
python3 -m venv .venv && .venv/bin/pip install -r requirements-exps.txt
# 下載資料：https://archive.ics.uci.edu/static/public/31/covertype.zip → data_prepare/data/raw/covertype.zip

./run_node_level_exps.sh
```

不需要任何參數。它會依序檢查環境、產生缺少的資料、編譯（`build-exps/`）、跑 Ranger 各版本、輸出 CSV 表格（不畫圖）。在 RTX 3090 Ti 上完整跑一次約 20 分鐘（建議開 tmux）。使用的 GPU 固定寫在 script 開頭的 `GPU_INDEX=3`，換機器時改這一行。

需要：CUDA toolkit（`nvcc` 在 `PATH`）、CMake >= 3.16、`requirements-exps.txt` 的套件。缺什麼會在開頭報錯。

| 輸出（`experiments/`，不進版控） | 內容 |
|---|---|
| `exp0_total_time/` | `total_time.csv`、`speedup_vs_native.csv`：native 與純 node-level 的總建樹時間（1k–500k）；`forest_check.txt` 是 forest 與 native 逐位元組比對結果 |
| `exp5_stage_profiling/` | `stage_breakdown.csv`：各最佳化階段的 host prep／transfer／kernel／total（50k–500k） |
| `exp2_exp4_width_nodesize/` | `level_records.csv`（每棵樹每層的層寬、節點大小、GPU 與 CPU 耗時）、`exp4_width_x_node_size.csv`、`exp2_by_node_size.csv` |
| `exp3_level_breakdown/` | `exp3_level_breakdown_<筆數>.csv`：每個 depth 的各階段時間、占比、平均層寬、節點大小中位數 |
| `env.txt`、`run.log`、`build.log`、`raw/` | 環境（GPU、driver、CUDA、commit）、log、原始 CSV 與 forest |

「層寬」是同一層需要搜尋切分點的 node 數，由樹的形狀決定，不是參數。加速倍數以 `batch-cpu:fused` 為 CPU 基準（它和 GPU 版長出相同的層，才能逐層配對）。

`EXP_SIZES="1000 5000" ./run_node_level_exps.sh` 可做約 1 分鐘的 smoke test。再次執行時，舊的 `experiments/` 會改名保留。

CudaTree 的比較**目前在 script 裡註解掉**。要啟用：取消 `run_node_level_exps.sh` 中標 `CudaTree` 的行與區塊、`requirements-exps.txt` 中的兩個套件。移植版在 `third_party/cudatree/`（修改內容見 `PORTING.md`）；它的 bootstrap 做法與模型品質和 Ranger 不同，比較時要一起說明。

## 2. 命令列選項

| 選項 | 值 | 意思 |
|---|---|---|
| `--split-backend` | `native`（預設） | 原版 Ranger，逐節點建樹 |
| | `batch-cpu` | 逐層收集節點，在 CPU 上搜尋同一批資料 |
| | `node-v2` | 逐層收集節點，GPU 搜尋，一個 block 一個節點 |
| | `verify` | GPU 建樹，同時用 CPU 重搜同一批候選，逐節點比對分數與切分點，不一致就停止（除錯用，很慢） |
| `--split-prepare` | `sort`（預設） | 每層對每個候選特徵的樣本排序 |
| | `indexed` / `compressed` | 先前的實驗版本：低基數特徵改用計數（`compressed` 只傳出現過的值與各類別計數） |
| | `fused` | 一次遍歷同時算出所有低基數特徵的計數（`batch-cpu` 也可用） |
| | `ranked` | 在 `fused` 之上，其餘特徵改排序整數 rank |
| | `resident` | 特徵 rank 表與標籤一次上傳並常駐 GPU，每層只傳樣本 ID（僅 GPU） |
| | `gpusort` | 在 `resident` 之上，高基數特徵在 GPU 上排序（CUB segmented sort）。**目前純 node-level 的最佳版本** |
| | `gpusort-chunked` | `gpusort` 加上「單一節點切給多個 block」（data-level 元件，**不是純 node-level**，只用於 hybrid 研究） |
| `--split-partition` | `host`（預設） | 每層把切分結果套回主機端的樣本陣列 |
| | `device` | 樣本一直留在 GPU，在 GPU 上分割（僅 `gpusort` / `gpusort-chunked`） |
| `--split-profile PREFIX` | 路徑前綴 | 輸出計時 CSV |
| `--split-profile-cardinality` | | 另外記錄 fallback 排序的時間，依基數與節點大小分箱（需搭配 `--split-profile`） |

### 可用的組合

| 後端 | `--split-prepare` | `--split-partition` |
|---|---|---|
| `native` | （不使用） | host |
| `batch-cpu` | sort / indexed / compressed / fused / ranked | host |
| `node-v2`、`verify` | 全部 | host；`device` 限 gpusort 系列 |

不合法的組合會在訓練前直接報錯。

### 限制

- batch 後端需要 `--nthreads 1`，只支援分類樹（Gini）、數值特徵、double 儲存、無缺值、不限深度、非加權抽樣；不支援 importance、正則化、`--savemem`。其他設定會在訓練前被拒絕。
- `--split-partition device` 另外要求：類別數 ≤ 32、特徵全為有序數值、每個特徵的相異值 ≤ 2²⁴（約 1,600 萬）。
- GPU 後端要求恰好一張可見 GPU，所以請用 `gpu.sh`（它會設定 `CUDA_VISIBLE_DEVICES`）。
- 沒有開 `-DRANGER_NODE_LEVEL_CUDA=ON` 時選 `node-v2` / `verify` 會報錯。

## 3. 程式出入口與檔案結構

```
cpp_version/
├── CMakeLists.txt          # 新增 RANGER_NODE_LEVEL_CUDA 選項、測試與 workload 目標
├── src/main.cpp            # 入口：解析 --split-* 並建立 node_level::Run
├── src/utility/ArgumentHandler.{h,cpp}   # 新增 --split-* 選項
└── node_level/             # ← 這個分支的主要程式
    ├── Run.{h,cpp}         # 一次執行的設定與計時（Run），寫出 *.summary/trees/levels/nodes.csv
    ├── SplitBackend.h      # 核心資料結構（Node、Feature、Batch、Split、Timing…）與 Backend 介面
    ├── PrepareBatch.cpp    # 準備一層的 batch：抽候選特徵、組出每個節點要搜尋的資料
    ├── RangerBatch.cpp     # 逐層建樹的主迴圈：growBatchedNodes / growDeviceNodes
    ├── CpuSplit.cpp        # batch-cpu 後端（CPU 搜尋）
    ├── CudaWorkspace.cu    # GPU 後端：配置與重用 device buffer、上傳、排序、啟動 kernel、下載結果
    ├── SplitKernel.cu/.cuh # CUDA kernel：搜尋切分點、GPU 排序的 key 組裝、分割等
    ├── SplitTest.cpp       # 切分搜尋的單元測試（CPU；加 --gpu 也測 GPU）
    ├── Workload.cpp        # 受控工作量掃描工具（節點大小 × batch size，僅 CUDA 建置）
    ├── gpu.sh / gpu3.sh    # 只開放一張 GPU 給程式的啟動腳本
    ├── verify.sh           # 小資料 smoke test：native / batch-cpu / verify / node-v2 的森林與混淆矩陣互相比對
    └── benchmark.sh        # 1k／10k、5 個 seed 的 100 棵計時
```

### 呼叫路徑

```
main.cpp                      解析參數 → 建立 node_level::Run → forest->setSplitRun(run)
└─ Forest（src/Forest.cpp）    batch 模式在這裡做輸入檢查、建立後端、GPU 暖機、量測各階段時間
   └─ Tree::grow（src/Tree.cpp）  若 run->batched() 走 growBatchedNodes，否則走原本的 growNativeNodes
      └─ TreeClassification::growBatchedNodes（node_level/RangerBatch.cpp）
         │   每個深度一輪：
         │   1. 對這層每個節點抽候選特徵、判斷是否停止        （沿用 Ranger 的規則與亂數順序）
         │   2. PrepareBatch.cpp 組 Batch                     （prepare）
         │   3. Backend::search(batch)                        （search：CpuSplit.cpp 或 CudaWorkspace.cu → SplitKernel.cu）
         │   4. 套用切分、建立子節點                           （apply；device 模式為 Backend::partition）
         └─ --split-partition device 時改走 growDeviceNodes：樣本留在 GPU，只傳回左子節點的類別計數
```

要改 GPU 搜尋，從 `SplitKernel.cu` 的 `splitKernel` 看起；要改一層的準備，看 `PrepareBatch.cpp` 的 `appendNode` / `appendNodeDevice`。原版檔案中的修改處都以 `//node-level function` 標註，可以用 `grep -rn "node-level function" src cpp_version/src` 找到。

### 原版檔案中被修改的地方

| 檔案 | 內容 |
|---|---|
| `src/Forest.{h,cpp}`、`src/ForestClassification.cpp` | 建樹流程選擇、batch 模式的計時與輸入檢查、略過 batch 不使用的原生索引 |
| `src/Tree.{h,cpp}`、`src/TreeClassification.{h,cpp}` | `grow` 分流成 native / batched；用類別計數判斷停止與估計預測（`stopBeforeSearchCounts`、`estimateCounts`）；`applySplitCounted` 在樣本留在 GPU 時建立子節點 |
| `src/Data.{h,cpp}` | batch 模式的嚴格數值載入與檢查 |
| `cpp_version/src/main.cpp`、`ArgumentHandler.*` | `--split-*` 選項 |
| `cpp_version/CMakeLists.txt` | 編入 `node_level/`、CUDA 選項、測試目標 |

## 4. 測試與驗證

```bash
# 單元測試：切分搜尋與原版公式一致（含平手、重複值、bootstrap 重複）
build-cpu/ranger-split-test                       # CPU
cpp_version/node_level/gpu.sh build-gpu/ranger-split-test --gpu   # GPU

# 端對端：5 棵樹，比對森林檔與 OOB 混淆矩陣，GPU 版另跑 verify 模式
cpp_version/node_level/verify.sh build-gpu/ranger \
    $data/train_1000.csv $data/test_5000.csv out/verify gpu

# Compute Sanitizer
for tool in memcheck racecheck synccheck; do
  cpp_version/node_level/gpu.sh compute-sanitizer --tool $tool --error-exitcode 1 \
      build-gpu/ranger-split-test --gpu
done
```

`--split-partition device` 不能用 `verify` 模式（主機端樣本不再更新），驗證方式是：森林檔與 native 逐位元組相同，加上程式內建檢查（GPU 分割出的左子節點大小必須等於搜尋結果的 `position+1`，否則丟出錯誤）。

## 5. 計時輸出（`--split-profile PREFIX`）

| 檔案 | 內容 |
|---|---|
| `PREFIX.summary.csv` | 一列：讀檔、初始化、GPU 暖機、`grow_ms`（建樹總時間）、OOB 等 |
| `PREFIX.trees.csv` | 每棵樹的建樹時間與節點數 |
| `PREFIX.levels.csv` | 每棵樹每一層：節點數、prepare／search／apply／傳輸／kernel／GPU 排序／GPU 分割等各階段時間 |
| `PREFIX.nodes.csv` | 每個被搜尋的節點：樣本數與當層 batch size |

`grow_ms` 的範圍與 native 一致（含 bootstrap、候選抽取、搜尋、分割、更新樹）。GPU event 時間包含在 kernel 的 wall time 內，兩者不可相加。

## 6. 參考結果

Covertype、100 棵、`mtry=8`、`seed=42`、單執行緒、RTX 3090 Ti、同時段量測（秒）：

| 版本 | 50k | 500k |
|---|---|---|
| Ranger native | 12.58 | 215.73 |
| `node-v2` + `gpusort` + `device`（純 node-level） | 3.09 | 26.05 |

不同 GPU、資料或 `mtry` 的結果會不同。詳細實驗（各版本比較、節點大小 × batch size、逐層分解、與 CudaTree 的比較）見上面的 HackMD 報告。
