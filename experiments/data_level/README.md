# Data-level 實驗與成果

> 在 `main` 上所有實驗共用一個環境：`conda env create -f environment.yml`，再執行 `./run_all_exps.sh data`（見 [experiment.md](../../experiment.md)）。以下的 `PPfinal` 與獨立的 CudaTree 環境是在 `data-level` branch 開發時的設定，保留作為紀錄。

本目錄集中收錄 data-level 實驗程式、實驗設置、成果圖及數據摘要。以下指令皆從 repository 根目錄執行。

| 閱讀入口 | 內容 |
|---|---|
| [組員實驗交接](../../experiment.md) | 執行腳本、輸出位置、回傳與發布成果 |
| [實驗環境與設定](#experiment-setup) | 硬體、工具鏈、資料集、各實驗的量測次數與計時範圍 |
| [成果圖集](#gallery-1) | 最新 threshold 比較、完整森林對照及單節點優化消融 |
| [操作與重現](#reproduction) | 建置、資料準備、單節點與 threshold 實驗指令 |
| [圖片來源清單](summaries/image-inventory.md) | 圖片原始來源、收錄位置與 SHA256 |
| [CudaTree 環境](cudatree/README.md) | 獨立 Python／PyCUDA 環境及比較限制 |

```text
experiments/data_level/
├── README.md           實驗設置、成果圖集與重現入口
├── figures/            成果圖與歷史截圖
├── summaries/          CSV、報告、manifest 與驗證摘要
├── node_split/         ranger／CUDA 單節點比較
├── ablation/           四項優化消融及 feature parallel
├── preparation/        GPU preparation、resident IDs 與 H2D 傳輸
├── threshold/          CPU／GPU 切換門檻與 hybrid 比較
├── cudatree/           CudaTree 對照工具與獨立環境設定
└── forest/             完整森林與 OOB 正確性驗證
```

<a id="experiment-setup"></a>

## 實驗環境與設定

### 硬體與軟體

| 項目 | 設定與依據 |
|---|---|
| CPU | Intel Core i5-11300H，4 physical cores／8 logical CPUs |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU，6 GB VRAM |
| 歷史 driver | threshold 報告記錄為 546.80；不代表所有批次皆重新核對此版本 |
| 執行環境 | Linux／WSL、Conda；CUDA architecture 預設 `86`，Release build |
| Data-level 工具鏈 | `PPfinal`：GCC 12.4.0、CMake 4.5.1、CUDA nvcc 12.6.85、CUDA runtime／CCCL 12.6.77、Python 3.12、Matplotlib 3.11.2 |
| CudaTree 工具鏈 | 獨立環境：Python 3.12、NumPy 2.5.5、PyCUDA 2025.1.2、CUDA nvcc 12.9、GCC 12；完整設定見 [environment.yml](cudatree/environment.yml) |
| 歷史森林比較版本 | ranger 0.18.0、scikit-learn 1.9.1、CudaTree 0.6（Python 3／CUDA 12 相容調整）、wiseRF 1.1 |

硬體及歷史比較版本依據：[單一 CPU worker 報告](summaries/benchmark-worker1-3rounds/report.md)、[threshold 報告](summaries/threshold-three-rounds/report.md)。Data-level 工具鏈依據 [environment.yml](../../cpp_version/data_level/environment.yml) 與 [CMake preset](../../cpp_version/data_level/CMakePresets.json)；需固定套件 build string 時使用 [Linux lockfile](../../cpp_version/data_level/environment-linux-64.lock.yml)。環境設定檔描述目前重建環境，歷史實驗的實際設定仍以各批 manifest／report 為準。

### 資料與模型

主要資料集為完整 Covertype：**581,012 rows、54 features、7 classes**；binary indicators 當作 ordered 0/1 features。使用 numeric CSV、label 欄位及 LF 行尾，資料下載與轉換見 [資料準備](../../data_prepare/README.md)。

完整森林主實驗使用 classification、unweighted Gini、100 trees、`mtry=7`、`seed=42`、bootstrap。Threshold 實驗固定 DFS、1 個 CPU tree worker，嚴格以 `node_samples > threshold` 路由到 CUDA，其餘走 ranger 原生 splitter。多 worker 森林比較的設定見圖集 3。

單節點比較固定相同 samples、候選 features 與 seed；ablation 使用 `mtry=7`、`seed=42`、不放回的 nested samples。四項優化編號為 **1 workspace 重用、2 block scan＋score、3 exact integer ranks、4 block histogram**；`all` 為四項全開且 features 逐一處理，`all_feature_parallel` 另外平行處理同一 node 的候選 features。GPU preparation 與 transfer 實驗以逐 feature 的四項版本為基礎。

### 量測設計

| 實驗 | 資料／規模 | 輪數、暖機與正式量測 | 主要計時 |
|---|---|---|---|
| 完整森林對照 | 完整 Covertype、100 trees、mtry=7；worker=1 或多 worker | 各 3 輪 | 各方法的訓練時間，實際邊界見 report |
| Threshold 三輪 | 10k／20k／30k、100 trees、mtry=7、worker=1 | 各 3 輪，平均與 sample SD | Forest grow（s） |
| Threshold 掃描與延伸 | 5k～100k 每 5k；另加 200k／300k／400k／500k | 各 1 次正式森林 | grow／total（s）、GPU split calls |
| 原始／四項優化 data-level 與 CudaTree GPU threshold sweep | 15 個 threshold、100 trees、mtry=7 | 各 1 次；CudaTree 每門檻先暖機 1 棵樹；兩種 data-level 版無森林暖機 | data-level grow；CudaTree fit 含初始化／upload（s） |
| ranger 四項優化的 GPU 節點快取 | 5k／37,390、100 trees、mtry=7、worker=1 | 各 2 對，交替執行順序，無森林暖機 | Forest grow、四項優化 split 路徑（s）、節點 ID 上傳量 |
| 單節點優化前後 | Covertype／continuous；各自 sizes 見 manifest | 3 輪；每個大小暖機 5 次、正式 31 次 | Splitter host wall latency（ms） |
| Ablation／feature parallel | 24 個大小：5k～100k 每 5k，加 200k／300k／400k／500k | 3 輪；每個大小每輪暖機 5 次、正式 1 次；另保留早期單輪版 | 初始化、rank preparation、初次 upload 之外的 split latency（ms） |
| GPU preparation／H2D | 同一組 24 個大小，mtry=7 | 3 輪；每個大小每輪暖機 5 次、正式 1 次 | split、初始化及 lifecycle 分開呈現（ms） |

各批 manifest 包含 sizes、資料／binary SHA256、候選 features 與驗證資訊，可由圖下的「摘要與數據」追溯。Python 單節點入口預設暖機 2 次、正式 11 次，`mtry=floor(sqrt(features))`，Covertype 的 54 features 對應 **7**；下方重現指令仍明寫 `--mtry 7` 以固定條件。直接執行底層 C++ `split_benchmark` 則保留固定 `mtry=8` 的預設，需自行傳入 `--mtry 7`。

### 統計、計時與正確性

三輪實驗主要呈現 arithmetic mean；誤差棒為 sample SD（`ddof=1`）。單節點基礎圖另有 median，依圖示及 CSV 欄位解讀。消融加速比使用共同 ranger 平均耗時除以各版 CUDA 平均耗時；延伸圖保留舊曲線，共同 baseline 與同 session 控制組的比較分別解讀。

`grow_ms` 包含建樹與 CPU partition；`split_wall_ms` 是 splitter 的 host wall time，包含呼叫內的 host、傳輸與 GPU 成本。初始 ranks／dictionary 準備與資料 upload 另列；`total_ms` 另外包含初始化、讀檔、OOB 與輸出。Resident IDs、lifecycle 及 profiling 圖有各自邊界，不能直接換算為整棵森林加速比。

單節點驗證 split 的 valid、feature、threshold、左右大小與 score；完整森林固定 traversal 比對 model／OOB hash 及路由次數。CudaTree 保留 float32 與自己的 bootstrap／split 規則，單節點以 weighted-Gini oracle 和容差驗證；不能要求 exact ranger forest 相同。圖集 1 的 15 門檻比較使用同機量測，原始版在另外一批補跑。

<!-- BEGIN EXPERIMENT GALLERY -->

## 成果總覽（2026-12-11）

README 展示主要實驗結果。完整圖檔與歷史截圖存放在 `figures/`，CSV、報告與 manifest 快照存放在 `summaries/`。

| 實驗主題 | 已完成的成果 |
|---|---|
| 完整森林 | CudaTree／hybrid／ranger 等方法；完整資料、worker=1 與多 worker |
| Threshold | 10k／20k／30k 三輪；5k～500k 單輪；最新 15 個門檻的原始版、四項優化與 CudaTree 純 GPU 同機比較 |
| 單節點 | ranger 原生 splitter、CUDA，以及優化前後的平均／中位耗時 |
| 消融 | 四項各別優化、兩項／三項組合、四項全開、CudaTree data-level、feature parallel |

最新完整森林實驗使用 581,012 rows、54 features、100 trees、mtry=7、seed=42、bootstrap。逐門檻數值見[同機比較](#covertype-same-machine)。

單節點耗時以 **ms** 計算，加速比以原生 ranger 為 **1×** 基準。完整森林圖以 **s** 計算 grow 或 fit。CudaTree 純 GPU 的 `fit` 包含初始化和上傳，每個門檻量一次。

原始 logs、逐次量測與模型驗證紀錄仍保留在本機來源目錄；這裡保存成果圖片與小型摘要。舊 manifest 內的絕對路徑代表當時來源，不能當作搬移後的重現指令。

| 圖集分類 | 內容 |
|---|---|
| [圖集 1：最新成果](#gallery-1) | 公式門檻五方法長條圖、15 門檻同機比較 |
| [圖集 2：背景與方法](#gallery-2) | 論文資料集與本專案資料規模、四項優化的設計 |
| [圖集 3：完整森林與 CudaTree 對照](#gallery-3) | 完整 Covertype、mtry=7、三輪平均，包含多 worker 與單一 CPU worker 的結果 |
| [圖集 6：優化消融與 feature parallel](#gallery-6) | 三張 Speedup 圖：完整比較、四種方法、四種方法加上四項個別優化 |

<a id="gallery-1"></a>

## 圖集 1：最新成果

### Covertype 公式門檻：五種方法各跑一輪

以 `c=7`（類別數）、`n=581012`（訓練筆數）、`f=7`（每個 split 的候選特徵數，也就是 `mtry`）代入 `3702 + 1.58c + 0.0577n + 21.84f`。結果為 **37,390.3324**，整數門檻為 **37,390**。

![Covertype 五種方法在樣本數大於 37,390 的節點上的 split 累計耗時](figures/experiments/covertype-formula-threshold/split-time-above-threshold.png)

長條圖只計入樣本數 **> 37,390** 的節點，縱軸是最佳 split 搜尋的累計秒數。原生 ranger 與 CudaTree 沿用相同資料及訓練設定各補量一輪，兩個 Data-level 版本使用原輪次紀錄。原生 ranger 與兩個 Data-level 版本各量到 **3,763** 次 split，原生 ranger 的森林 SHA256 與原輪次相同。CudaTree 依自己的分裂規則量到 **2,560** 次 DFS split，各長條是各自森林的累計耗時。計時排除節點分區與整體初始化。補量時原生 ranger 的完整 grow 為 119.27 秒，原輪次為 121.24 秒。 [門檻以上的拆分計時 CSV](summaries/covertype-formula-threshold/split-time-above-threshold.csv)

CudaTree GPU 準備版用 GPU 建立全資料的精確特徵 ranks，再用既有 GPU 節點索引與候選特徵緩衝區直接呼叫四項優化 DFS splitter。補量一輪共 **2,560** 次 DFS split，累計 **1.67 秒**，原版 CudaTree 的相同次數累計 **2.43 秒**。

![Covertype 公式門檻下五種方法的完整訓練耗時長條圖](figures/experiments/covertype-formula-threshold/formula_threshold_comparison.png)

| 方法 | 實測秒數 | 計時範圍 |
|---|---:|---|
| CudaTree 純 GPU | 51.92 | `fit`，含初始化與資料上傳 |
| 原生 ranger | 121.24 | `Forest::grow` |
| Data-level 四項優化＋ranger | 77.44 | `Forest::grow` |
| 原始 Data-level（未優化）＋ranger | 82.84 | `Forest::grow` |
| CudaTree＋四項優化，GPU 準備 | 52.68 | `fit`，含初始化、GPU rank 準備與資料上傳 |

五種方法使用完整 Covertype、100 棵樹、`mtry=7`、bootstrap、`seed=42`。CPU 為 Intel Core i9-10900X，GPU 為一張 RTX 2080 Ti（PCI `18:00.0`）。兩個 CudaTree 版本均使用去重 bootstrap，先暖機一棵 GPU 樹，正式量測為 GPU 100 棵、CPU 0 棵，門檻控制 GPU DFS／BFS。原生 ranger 與兩個 data-level 版本均使用單一 CPU tree worker，並略過 OOB 計算。

兩個 data-level 版本均對節點筆數 **> 37,390** 使用 data-level GPU split，其餘使用 ranger 原生 split。實測 GPU split 共 **3,763** 次，原生 split 共 **1,262,449** 次。送往 GPU 的最小節點有 **37,393** 筆，送往 ranger 的最大節點有 **37,385** 筆。原始 data-level 版使用原始逐特徵 splitter，四項優化全部關閉。此組在前三組完成後補跑，沿用同一張 GPU 與訓練設定。兩個 data-level 版本的 split 呼叫次數與節點路由邊界一致，森林 SHA256 也與原生 ranger 相同。

[實測 CSV](summaries/covertype-formula-threshold/comparison.csv) · [實驗設定](summaries/covertype-formula-threshold/manifest.json) · [驗證摘要](summaries/covertype-formula-threshold/completion.json)

先依下方的[建置指令](#cudatree-gpu-only-sweep)準備四項優化版與 CudaTree 環境，再建置原始版並量測。RTX 2080 Ti 的 CUDA architecture 為 `75`。

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-original -DPP_CUDA_SERIAL_NO_OPT=ON -DCMAKE_CUDA_ARCHITECTURES=75)
cmake --build build/data-level-original --target pp_ranger_cli -j4
python experiments/data_level/threshold/compare_formula_threshold.py \
  --cudatree-python experiments/data_level/cudatree/env/bin/python \
  --output results/data_level/covertype-formula-threshold-reproduction
```

補量 CudaTree GPU 準備版時，先建置 [GPU rank 準備的 bridge](#補量-gpu-準備版本)，並選取原始量測的 CUDA 裝置。以下將補量和重繪結果輸出到獨立目錄。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
python experiments/data_level/threshold/compare_formula_threshold.py \
  --cudatree-python experiments/data_level/cudatree/env/bin/python \
  --gpu-prepared-library build/data-level-four-gpu-prep-bridge/libcudatree_data_level.so \
  --output results/data_level/covertype-formula-threshold-gpu-preparation
```

<a id="cudatree-threshold-bar-comparison"></a>

### CudaTree 長條比較：5k 與 37,390

兩張圖從左到右呈現完整 `fit`、`fit_init()` 初始化，以及樣本數大於門檻的 DFS split 搜尋累計時間。中間欄已包含在左欄，金色部分是替換版額外建立 data-level splitter 的時間，包含資料格式轉換、上傳、GPU 特徵 rank 準備及同步。

![Covertype 5k 門檻下兩個 CudaTree 版本的完整 fit、初始化和 DFS 搜尋時間](figures/experiments/covertype-gpu-only/cudatree_5k_comparison.png)

![Covertype 37,390 門檻下兩個 CudaTree 版本的完整 fit、初始化和 DFS 搜尋時間](figures/experiments/covertype-formula-threshold/cudatree_37390_comparison.png)

每根長條的完整 `fit`、初始化與 DFS 搜尋取自同一次執行，均使用同一張 RTX 2080 Ti。5k 的兩版共用同一份去重 bootstrap 抽樣清單，37,390 顯示最新一對複驗，沿用公式門檻實驗的去重模式和 seed。完整 `fit` 含初始化與建樹，讀檔、暖機和訓練後預測在計時範圍之外。原本的單輪量測仍可在同機 sweep 和公式門檻的 CSV 查看。

首次初始化補量時，額外的 data-level 建置在兩個門檻都約 **0.25 秒**。37,390 的完整 `fit` 當時多 **0.47 秒**，其中初始化多 **0.26 秒**、DFS 搜尋少 **0.68 秒**，兩個計時區段之外合計多 **0.89 秒**。其餘時間包含 GPU BFS、節點分區及其他工作。5k 的 DFS 搜尋省下 **2.74 秒**，完整 `fit` 快 **2.61 秒**。

[初始化補量 CSV](summaries/covertype-cudatree-init-profile/initialization_profile.csv) · [量測設定](summaries/covertype-cudatree-init-profile/manifest.json)

重跑可在 CudaTree worker 加 `--time-fit-init --time-dfs-splits`。將兩個門檻的原版與替換版 JSON 命名為 `5000_original.json`、`5000_optimized.json`、`37390_original.json`、`37390_optimized.json`，再用 `python experiments/data_level/threshold/render_cudatree_init_profile.py --source <量測目錄> --output <圖表輸出目錄>` 重繪。若 37,390 使用另一對複驗，另加 `--formula-rerun <複驗目錄>`，該目錄內使用 `original.json` 和 `optimized.json`。

#### 37,390 的完整 fit 差異複驗

在同一張 GPU 另跑四對，交替執行順序。兩對量完整階段，一對只量初始化與 DFS，另一對再拆 BFS 的 CPU 工作與 GPU kernels。四項優化版四對的完整 `fit` 分別少 **1.14、0.81、0.70、0.83 秒**。每對額外建立 data-level splitter 花 **0.24–0.25 秒**，DFS 搜尋省 **0.65–0.69 秒**。先前單輪中完整 `fit` 增加 **0.47 秒**的結果沒有重現。

最新一對在同一張卡依原版、四項優化版的順序各跑一次，完整 `fit` 為 **53.86 → 51.67 秒**，初始化為 **2.19 → 2.62 秒**，其中額外建立 data-level splitter 花 **0.37 秒**。兩版各做 **2,560** 次 DFS 搜尋，累計時間為 **2.34 → 1.68 秒**。完整 `fit` 少 **2.20 秒**，其中直接量到的 DFS 搜尋少 **0.66 秒**。這一對的初始化比前幾對久，整體差距也受其他階段的時間影響。 [最新複驗 CSV](summaries/covertype-cudatree-init-profile/formula_confirmation.csv) · [量測設定](summaries/covertype-cudatree-init-profile/formula_confirmation_manifest.json)

三對有階段剖析的量測產生相同的森林雜湊，BFS 批次、節點數及樣本處理量也相同。BFS 細分量測的兩個主要 GPU kernels 合計約 **9.86 → 9.84 秒**，CPU BFS 佇列處理則為 **21.86 → 21.50 秒**。這次可確認初始化成本與 DFS 收益的量級。原本較慢的那一輪只有初始化和 DFS 的計時，無法回推當時的 BFS 或其他階段各花多久。

在 CudaTree worker 加 `--profile-fit-phases` 可量測各階段，`--profile-bfs-stages` 會另記錄 BFS 的 CPU 佇列時間及搜尋、重排 kernel 的 GPU 時間。 [階段剖析 CSV](summaries/covertype-cudatree-init-profile/phase_comparison.csv) · [較輕計時對照](summaries/covertype-cudatree-init-profile/phase_light_control.csv) · [量測設定](summaries/covertype-cudatree-init-profile/phase_manifest.json)

<a id="covertype-same-machine"></a>

### Covertype threshold sweep：同機比較

量測使用 Intel Core i9-10900X、RTX 2080 Ti（PCI `18:00.0`）、完整 Covertype、100 棵樹、`mtry=7` 和 `seed=42`。原版 CudaTree、CPU 介接的 data level 替代版和 GPU 直連的 data level 替代版，三組皆使用同一份每棵樹的抽樣清單，並沿用原版的去重 bootstrap。GPU 直連版在同機補量 15 個門檻。

原版 CudaTree（去重）最低單次 `fit` 為 **5k／46.56 秒**。data level 替代的 CudaTree 最低為 **5k／50.71 秒**。GPU 直連替代版最低為 **5k／43.98 秒**。同機原生 ranger 基準為 **122.03 秒**。

![Covertype threshold sweep：同機比較，含 data level 替代的 CudaTree](figures/experiments/covertype-gpu-only/threshold_comparison.png)

替代版由 CudaTree 處理抽樣、候選特徵、節點分割與 GPU BFS，只在門檻以上用四項優化 splitter 取代 GPU DFS 的 Gini 搜尋。新舊 DFS 可能選到不同 split，後續節點與搜尋次數也可能不同。完整 `fit` 包含初始化、必要的資料傳輸與計時開銷。圖中另有前一輪保留重複樣本的 CudaTree 和原有三組 ranger 量測。

GPU 準備版本沿用相同門檻與硬體。ranger 使用放回 bootstrap 並保留重複樣本，CudaTree 替換版沿用同一份去重抽樣清單。兩張圖以粗虛線和空心標記標示三種 GPU 準備路徑。

- **CudaTree + 四項優化，GPU 準備**。用 GPU 建立全資料的精確特徵 ranks，並以既有 GPU 節點與候選特徵緩衝區直接呼叫四項優化 DFS splitter。
- **ranger + 原始 data-level，GPU 準備**。保留原始 double 特徵值的 split 演算法，GPU 分配仍可能走 GPU 的子節點，後續搜尋重用留在 GPU 的樣本 ID。
- **ranger + 四項優化，GPU 準備**。在 GPU 準備的子節點索引之外，也將四項優化所用的全資料精確特徵 ranks 移到 GPU 建立。

兩條 ranger 曲線使用 `Forest::grow`，包含建樹中的 GPU 節點準備。資料載入、初始上傳及全資料 rank 準備在建樹計時之前。CudaTree 的 `fit` 則含這些初始化階段。

在 ranger 四項優化的 15 個門檻中，全資料 rank 準備的中位數由 CPU **661.00 毫秒**降到 GPU **22.87 毫秒**。這兩筆數值皆從各次量測的 `rank_prepare_ms` 取得，初始上傳另計。

| 門檻 | 原始 data-level grow（秒） | 四項優化 grow（秒） | CudaTree fit（保留重複） | 原版 CudaTree fit（去重） | data level 替代 fit（CPU 介接） | data level 替代 fit（GPU 直連） |
|---:|---:|---:|---:|---:|---:|---:|
| 5k | 93.55 | 68.35 | 42.32 | 46.56 | 50.71 | 43.98 |
| 10k | 85.00 | 68.52 | 45.18 | 48.10 | 51.79 | 46.44 |
| 20k | 81.81 | 73.48 | 48.00 | 48.77 | 55.35 | 48.92 |
| 30k | 82.28 | 75.77 | 50.32 | 50.96 | 55.63 | 50.42 |
| 40k | 83.03 | 77.82 | 52.59 | 50.66 | 55.18 | 51.13 |
| 50k | 84.30 | 79.89 | 53.39 | 51.74 | 55.76 | 52.19 |
| 60k | 84.95 | 81.10 | 53.90 | 53.68 | 56.56 | 53.09 |
| 70k | 85.06 | 82.62 | 54.09 | 54.40 | 57.87 | 54.98 |
| 80k | 86.68 | 83.48 | 55.14 | 53.89 | 57.05 | 54.68 |
| 90k | 87.53 | 83.68 | 55.74 | 55.58 | 58.68 | 54.88 |
| 100k | 89.30 | 85.37 | 58.83 | 58.39 | 59.14 | 54.94 |
| 200k | 95.36 | 91.87 | 64.35 | 60.78 | 62.33 | 61.04 |
| 300k | 101.48 | 98.58 | 73.79 | 63.77 | 66.16 | 64.72 |
| 400k | 105.76 | 102.33 | 78.50 | 77.96 | 76.81 | 77.44 |
| 500k | 110.10 | 106.49 | 84.43 | 76.74 | 78.72 | 77.79 |

[實測 CSV](summaries/covertype-same-machine/comparison.csv) · [替換實驗設定](summaries/covertype-same-machine/dfs_replacement_manifest.json) · [GPU 直連量測設定](summaries/covertype-same-machine/dfs_device_manifest.json) · [驗證摘要](summaries/covertype-same-machine/final_verification.json) · [重跑指令](#cudatree-gpu-only-sweep)

<!-- GPU PREPARATION RESULTS -->

GPU 準備的三個版本各完成 15 組量測，共 **45 組**。

| GPU 準備版本（5k） | 完整訓練／建樹（秒） | 門檻以上 split（秒） |
|---|---:|---:|
| CudaTree + 四項優化 | 44.77 | 5.89 |
| ranger + 原始 data-level | 87.20 | 36.19 |
| ranger + 四項優化 | 62.94 | 11.69 |

[GPU 準備量測設定（ranger）](summaries/covertype-same-machine/ranger_gpu_prep_manifest.json) · [GPU 準備量測設定（CudaTree）](summaries/covertype-same-machine/cudatree_gpu_prep_manifest.json)

<!-- END GPU PREPARATION RESULTS -->

[5k 與 37,390 的 CudaTree 長條比較](#cudatree-threshold-bar-comparison)

#### 只計算門檻以上的 split 搜尋

![Covertype 門檻以上的 split 搜尋耗時，含 data level 替代的 CudaTree](figures/experiments/covertype-gpu-only/gpu_split_times.png)

每個點累計 100 棵樹中 `node_samples > threshold` 的 split 搜尋 wall time。替代版的計時包含從 CudaTree 取出樣本 ID、四項優化 split 搜尋，以及將結果轉成 CudaTree 需要的左右子節點 impurity。GPU 直連版直接讀取節點 ID 與候選特徵的 GPU 緩衝區，在 GPU 算出兩側 impurity，再回傳切分摘要。各 CudaTree 版本的 GPU BFS 搜尋與節點 partition 排除在這張圖外。

新增兩條 ranger GPU 準備曲線採 `split_wall_ms`。計入當次 split 需要的節點輸入處理與搜尋，排除選定 split 後為子節點做的 GPU partition、CPU 節點分配，以及全資料 rank 初始化。CudaTree 新曲線延續既有 GPU 直連 DFS 對應的計時範圍。

5k 門檻下，原版 CudaTree（去重）`fit` 為 **46.56 秒**，有 **14,420 次** DFS 搜尋，累計 **8.67 秒**。替代版 `fit` 為 **50.71 秒**，有 **14,421 次** DFS 搜尋，累計 **11.76 秒**。GPU 直連版 `fit` 為 **43.98 秒**，同樣有 **14,421 次** DFS 搜尋，累計 **5.86 秒**。

[逐門檻的 split 計時與呼叫次數 CSV](summaries/covertype-same-machine/gpu_split_times.csv)

### Covertype：ranger 四項優化的 GPU 節點快取

同一個四項優化執行檔在 Intel Core i9-10900X、RTX 2080 Ti（PCI `18:00.0`）交替開關 `PP_RF_FOUR_OPT_NODE_CACHE`。完整 Covertype 使用 100 棵樹、`mtry=7`、`seed=42`、單一 CPU worker、DFS 和放回 bootstrap。5k 和公式門檻 37,390 各跑兩對，第二對反轉執行順序。

| 門檻 | 完整建樹，逐節點上傳 → GPU 快取 | 四項優化 split 路徑，逐節點上傳 → GPU 快取 | 節點 IDs 上傳次數／輪 |
|---:|---:|---:|---:|
| 5,000 | 66.86 → 66.07 秒（少 1.18%） | 13.02 → 12.18 秒（少 6.39%） | 22,764 → 100 |
| 37,390 | 75.18 → 74.43 秒（少 0.99%） | 4.42 → 3.66 秒（少 17.27%） | 3,763 → 100 |

時間為各兩輪的平均。四項優化路徑包含 adapter、節點 IDs 上傳、GPU split 搜尋與快取版新增的 GPU partition。5k 的節點 IDs 上傳量由 3.19 GB 降到 0.23 GB，GPU partition 平均花 0.37 秒。ranger 仍會在 CPU 分配樣本，門檻以下仍走原生 split。八次量測的模型檔與 OOB confusion matrix 雜湊均一致，成對比較的 GPU／CPU split 次數也一致。

[逐輪 CSV](summaries/covertype-four-opt-node-cache/comparison.csv) · [量測設定](summaries/covertype-four-opt-node-cache/manifest.json) · [驗證摘要](summaries/covertype-four-opt-node-cache/completion.json) · [重跑指令](../../cpp_version/data_level/README.md)

<a id="gallery-2"></a>

## 圖集 2：背景與方法

### 論文資料集與本專案資料規模

來自 `PPlocal/note.md` 引用的論文 Table 1，屬於背景資料。Covertype 實測使用官方 54 features；不把論文表格視為本機實驗結果。

**歷史截圖 image.png**

![論文資料集與本專案資料規模：歷史截圖 image.png](figures/paper-datasets.png)

### 四項優化的設計

1：workspace 重用；2：block scan＋score；3：integer ranks；4：block histogram。後續消融圖沿用這組編號。

**歷史截圖 image-6.png**

![四項優化的設計：歷史截圖 image-6.png](figures/optimization-methods.png)


<a id="gallery-3"></a>

## 圖集 3：完整森林與 CudaTree 對照

### 完整 Covertype、mtry=7、三輪平均

581,012 rows、100 trees、mtry=7；三輪平均。hybrid 使用 8 個 CPU workers 加 1 個 GPU host worker，共用 8 logical CPUs。

原始來源：`PPlocal/reference/cudatree_implement/results/benchmark_floor_sqrt_3rounds/`。

摘要與數據：[manifest.json](summaries/benchmark-floor-sqrt-3rounds/manifest.json) · [report.md](summaries/benchmark-floor-sqrt-3rounds/report.md) · [summary.csv](summaries/benchmark-floor-sqrt-3rounds/summary.csv)

**各方法完整森林訓練時間**

![完整 Covertype、mtry=7、三輪平均：各方法完整森林訓練時間](figures/cudatree-training-three-rounds.png)

### 完整 Covertype、單一 CPU worker、三輪平均

581,012 rows、100 trees、mtry=7；三輪平均。hybrid 使用 1 個 sklearn CPU worker，加 1 個 GPU host worker。

原始來源：`PPlocal/reference/cudatree_implement/results/benchmark_worker1_3rounds/`。

摘要與數據：[completion.json](summaries/benchmark-worker1-3rounds/completion.json) · [manifest.json](summaries/benchmark-worker1-3rounds/manifest.json) · [report.md](summaries/benchmark-worker1-3rounds/report.md) · [summary.csv](summaries/benchmark-worker1-3rounds/summary.csv)

**各方法完整森林訓練時間**

![完整 Covertype、單一 CPU worker、三輪平均：各方法完整森林訓練時間](figures/cudatree-training-worker1.png)

<a id="gallery-6"></a>

## 圖集 6：優化消融與 feature parallel

三張圖的縱軸都是 **Speedup（相對原生 ranger 的加速倍數）**。每個節點大小以原生 ranger 的平均 split latency 除以該方法的平均 split latency，虛線 **1×** 為 ranger 基準。每個大小量測三輪，每輪暖機 5 次、正式量測一次，固定 `mtry=7`、`seed=42`，排除初始化。左側放大 5k～100k，右側呈現完整的 5k～500k 範圍。

### 完整比較

涵蓋各項優化及其組合、四項全開、feature parallel 和 CudaTree。

![完整比較的 Speedup（相對原生 ranger）](figures/experiments/ablation-feature-parallel-cudatree/speedup.png)

### 四種方法

比較原生 ranger、Original data-level、All four optimizations 和 CudaTree。

![四種方法的 Speedup（相對原生 ranger）](figures/experiments/ablation-feature-parallel-cudatree/speedup-four-methods.png)

### 四種方法加上四項個別優化

在上一張圖的四條線上，加入 workspace 重用、block scan＋score、integer ranks、block histogram 各自單獨開啟時的曲線。

![四種方法加上四項個別優化的 Speedup（相對原生 ranger）](figures/experiments/ablation-feature-parallel-cudatree/speedup-individual-optimizations.png)

[單節點比較 CSV](summaries/ablation-feature-parallel-cudatree/comparison.csv) · [Feature parallel 數據](summaries/ablation-feature-parallel-cudatree/feature_parallel_comparison.csv) · [實驗設定](summaries/ablation-feature-parallel-cudatree/manifest.json)

## 驗證實驗與未產圖項目

Split oracle、threshold routing、完整森林／OOB 等價性、thread／edge cases 與 compute-sanitizer 屬於正確性檢查，不另外製造效能圖。驗證快照：[最新完整森林](summaries/covertype-same-machine/final_verification.json)、[舊優化的 forest manifest](summaries/forest-validation/manifest.json)、[CudaTree 單節點成功紀錄](summaries/cudatree-node-passed/manifest.json)。

CudaTree 單節點的前兩次嘗試標示 failed；後續 `cudatree_node_20261211_retry2` 標示 passed，成功結果已整合在 CudaTree／feature-parallel 圖中。失敗紀錄不當作成功的效能觀測。

完整圖片來源、SHA256 與收錄位置：[圖片清單](summaries/image-inventory.md)。

<!-- END EXPERIMENT GALLERY -->

<a id="reproduction"></a>

## 操作與重現

所有指令從 repository 根目錄執行。完整實作與整合限制見 [實作說明](../../cpp_version/data_level/README.md)。

### 建立環境、編譯與準備資料

```bash
conda env create -f cpp_version/data_level/environment-linux-64.lock.yml
conda activate PPfinal
(cd cpp_version/data_level && cmake --workflow --preset pp)
python data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
```

首次資料下載需要網路；其他 GPU 請先調整 preset 的 `CMAKE_CUDA_ARCHITECTURES`。

### 各實驗入口

| 目錄 | 目的與主要入口 |
|---|---|
| `node_split/` | `benchmark_node.py` 比對 ranger 原生單節點與 CUDA；`plot_node_benchmark.py` 畫圖；`compare_node_backends.py` 比較版本 |
| `ablation/` | `benchmark_node_ablation.py` 拆解各項最佳化；`extend_node_ablation.py` 擴充組合 |
| `preparation/` | `benchmark_gpu_preparation.py`、`benchmark_transfer_preparation.py` 量測前處理與傳輸 |
| `threshold/` | `benchmark_data_level_threshold.py` 比較 CPU/GPU 切換門檻；`sweep_data_level_threshold.py` 掃描門檻 |
| `cudatree/` | `benchmark_cudatree_node.py`、`merge_cudatree_node.py` 對照 CudaTree；另保留完整森林的歷史比較工具 |
| `forest/` | `run.py` 驗證完整森林與 OOB 等價性，亦供 CTest 使用 |

```bash
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --dense \
  --mtry 7 --seed 42 --repeats 31 --warmup 5 --output results/data_level/node_reproduction
python experiments/data_level/node_split/plot_node_benchmark.py results/data_level/node_reproduction
python experiments/data_level/threshold/benchmark_data_level_threshold.py \
  --thresholds 10000 20000 30000 --trees 100 --threads 1 --rounds 3 --seed 42 \
  --output results/data_level/threshold_reproduction
```

輸出目錄請選未使用的新名稱。Threshold 指令會用目前 build 的 splitter 重新量測，不能用它重建舊版二進位的歷史數值。

### Ablation 建置與執行

在已啟用的 `PPfinal` 環境使用同一份工具鏈：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-ablation -DPP_BUILD_ABLATION=ON)
cmake --build build/data-level-ablation --target node_ablation_build -j4
python experiments/data_level/ablation/benchmark_node_ablation.py --rounds 3 \
  --output results/data_level/node_ablation_20261210_3rounds_mean
```

上例保留三輪基礎實驗的目錄名，因為前處理腳本仍會讀取此固定 reference；若該目錄已存在，請保留既有資料，另選目錄跑獨立 ablation。擴充組合使用 `extend_node_ablation.py --base <完整基礎結果> --add <版本> --output <新目錄>`；可用版本與續跑選項見 `--help`。

### 前處理、H2D 與 CudaTree

前處理與傳輸需先建置額外 targets，並準備完整的基礎 ablation 結果與延伸結果。完整 target 清單見 [ablation.cmake](ablation/ablation.cmake)，建置範例與各版計時邊界見 [實作說明](../../cpp_version/data_level/README.md)。

```bash
python experiments/data_level/preparation/benchmark_gpu_preparation.py \
  --base results/data_level/node_ablation_20261211_feature_parallel_with_cudatree \
  --output results/data_level/gpu_preparation_reproduction
python experiments/data_level/preparation/benchmark_transfer_preparation.py \
  --base results/data_level/gpu_preparation_reproduction \
  --output results/data_level/transfer_preparation_reproduction
```

這兩個腳本另依賴固定路徑 `results/data_level/node_ablation_20261210_3rounds_mean/` 中的完整 manifest、sources 與量測資料，`--base` 不會替代該 reference。`summaries/` 僅為分享快照，不包含執行檔、sources 或全部逐次紀錄，無法直接作為上述腳本的 base。

CudaTree 單節點比較需 [獨立環境與 selection exporter](cudatree/README.md)，再用 `merge_cudatree_node.py` 合併已通過驗證的結果。GPU preparation 的預設 base 是合併後的 feature-parallel／CudaTree 結果，應先完成這些延伸實驗再執行。

### 四項優化與 CudaTree hybrid 的 threshold 比較

`threshold/compare_hybrid_four.py` 從舊圖選取 5k、10k～100k 每 10k、200k～500k 每 100k 共 15 個門檻，新增兩條各量一次的曲線。
四項優化固定為 workspace、block scan、integer ranks、block histogram，使用 serial features；
需要另建目錄，避免與正式版的 feature parallel 混淆：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-four -DPP_CUDA_SERIAL_FOUR_OPT=ON)
cmake --build build/data-level-four --target pp_ranger_cli split_tests -j4
build/data-level-four/split_tests --cuda
python experiments/data_level/threshold/compare_hybrid_four.py --help
```

入口需明確指定舊結果目錄、Covertype CSV、CudaTree NumPy 資料及其 Python 環境。
每個 threshold 的兩方法交替先後順序，GPU 工作不重疊；通過的紀錄會驗證後續跑，未完成紀錄需先檢查。
四項優化的完整森林、OOB hash、GPU／ranger 搜尋次數皆須與舊資料一致，且驗證嚴格 `node > threshold`。
另量一次同機原生 ranger baseline。

CudaTree hybrid 的 threshold 控制 GPU 的 DFS／BFS 切換，並非 ranger CPU／GPU 切換。
它使用一個 sklearn CPU tree worker，另外使用一個 GPU host worker；CPU／GPU 分配到的樹數會隨排程改變。
CudaTree 每個門檻有一棵暖機樹，正式計時是一次 100-tree `fit`，含 fit_init／upload；
data-level 計時是 `Forest::grow`，不含全域前處理、初次 upload、OOB、模型輸出。
因此圖表明列不同計時範圍，不把兩條曲線的比值解釋為相同演算法的加速比。
全部結果皆為單次觀測，沒有誤差棒，不宣稱找出統計上最優門檻。

<a id="cudatree-gpu-only-sweep"></a>

### CudaTree 純 GPU threshold sweep 重跑

先在可執行 `nvidia-smi` 的環境完成上方的四項優化版建置，以及 [CudaTree Python 環境](cudatree/README.md) 的設定。RTX 2080 Ti 建置時在 CMake preset 指令加上 `-DCMAKE_CUDA_ARCHITECTURES=75`。從 repository 根目錄執行：

```bash
python data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
PYTHONPATH=experiments/data_level/cudatree python -c 'from benchmark import prepare_data; prepare_data()'
python experiments/data_level/threshold/compare_hybrid_four.py \
  --cudatree-gpu-only \
  --cudatree-python experiments/data_level/cudatree/env/bin/python \
  --output results/data_level/covertype-gpu-only
```

多 GPU 主機可用 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 和 `CUDA_VISIBLE_DEVICES` 指定單張 GPU，並在續跑時使用相同設定。
重跑使用已收錄的歷史曲線，並以輸入雜湊、森林與 OOB 雜湊、split 呼叫次數及節點路由驗證四項優化版。驗證後的實測 CSV、摘要及 PNG／SVG／PDF 會產生於輸出目錄。`--render-only` 可用已完成的量測重新繪圖。

完成上述量測後，建置未優化版並補跑原始 data-level。沿用第一批的 GPU 選擇。RTX 2080 Ti 的 CUDA architecture 為 `75`。

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-original -DPP_CUDA_SERIAL_NO_OPT=ON -DCMAKE_CUDA_ARCHITECTURES=75)
cmake --build build/data-level-original --target pp_ranger_cli -j4
python experiments/data_level/threshold/extend_same_machine_sweep.py \
  --source results/data_level/covertype-gpu-only \
  --output results/data_level/covertype-same-machine
```

這個入口會將同機原始版、四項優化、CudaTree 純 GPU 與原生 ranger 整合為一張圖。已通過驗證的原始版門檻可續跑，`--render-only` 用於重繪已完成的結果。

若要重現門檻以上的 split 搜尋圖，先建置原生 ranger 計時執行檔，在同一台主機量測兩種方法，最後繪圖。CudaTree 量測使用與前一批相同的 `CUDA_DEVICE_ORDER`、`CUDA_VISIBLE_DEVICES` 設定。

```bash
cmake -S cpp_version/data_level -B build/data-level-ranger-profile -DCMAKE_BUILD_TYPE=Release -DPP_ENABLE_CUDA=OFF
cmake --build build/data-level-ranger-profile --target pp_ranger_cli -j4
python experiments/data_level/threshold/profile_threshold_splits.py --method ranger \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-split-profile
python experiments/data_level/threshold/profile_threshold_splits.py --method cudatree \
  --bootstrap-mode with-replacement \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-bootstrap-sweep
python experiments/data_level/threshold/extend_same_machine_sweep.py --render-only \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-same-machine \
  --split-profile results/data_level/covertype-split-profile \
  --bootstrap-profile results/data_level/covertype-bootstrap-sweep
```


要補量原版與 data level 替代的 CudaTree，先建置四項優化的共享函式庫。沿用前一批的 GPU 選擇。

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/cudatree-data-level-bridge -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_BUILD_CUDATREE_BRIDGE=ON -DCMAKE_CUDA_ARCHITECTURES=75)
cmake --build build/cudatree-data-level-bridge --target cudatree_data_level -j4
python experiments/data_level/cudatree/compare_dfs_replacement.py \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-cudatree-data-level
python experiments/data_level/threshold/extend_same_machine_sweep.py --render-only \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-same-machine \
  --split-profile results/data_level/covertype-split-profile \
  --bootstrap-profile results/data_level/covertype-bootstrap-sweep \
  --replacement-profile results/data_level/covertype-cudatree-data-level
```

`--max-new-runs 8` 可將替換實驗拆成多批，續跑時會驗證已完成的設定、函式庫與抽樣清單雜湊。

GPU 直連版沿用替換實驗的抽樣清單。將四項優化 bridge 另編到 `build/cudatree-data-level-device`，並在同一張 GPU 執行：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/cudatree-data-level-device -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_BUILD_CUDATREE_BRIDGE=ON -DCMAKE_CUDA_ARCHITECTURES=75)
cmake --build build/cudatree-data-level-device --target cudatree_data_level -j4
python experiments/data_level/cudatree/compare_dfs_replacement.py --device-input \
  --library build/cudatree-data-level-device/libcudatree_data_level.so \
  --draws-from results/data_level/covertype-cudatree-data-level/draws \
  --source results/data_level/covertype-gpu-only --output results/data_level/covertype-cudatree-data-level-device
```

重繪時保留前述 `--replacement-profile`，再加上 `--device-replacement-profile results/data_level/covertype-cudatree-data-level-device`。

### 補量 GPU 準備版本

沿用同一台主機、同一張 GPU 和原本的 15 個門檻。先選取原始批次的 CUDA 裝置，再建置原始和四項優化的 ranger，以及 CudaTree bridge。以下架構 `75` 對應實驗使用的 RTX 2080 Ti。

```bash
cmake -S cpp_version/data_level -B build/data-level-original-gpu-prep -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DPP_CUDA_SERIAL_NO_OPT=ON
cmake --build build/data-level-original-gpu-prep --target pp_ranger_cli
cmake -S cpp_version/data_level -B build/data-level-four-gpu-prep-ranger -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_CUDA_SERIAL_GPU_RANKS=ON
cmake --build build/data-level-four-gpu-prep-ranger --target pp_ranger_cli
cmake -S cpp_version/data_level -B build/data-level-four-gpu-prep-bridge -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DPP_CUDA_SERIAL_FOUR_OPT=ON -DPP_CUDA_SERIAL_GPU_RANKS=ON \
  -DPP_BUILD_CUDATREE_BRIDGE=ON
cmake --build build/data-level-four-gpu-prep-bridge --target cudatree_data_level

r=results/data_level
python experiments/data_level/threshold/measure_gpu_prepared_ranger.py \
  --source "$r/covertype-gpu-only" --output "$r/covertype-ranger-gpu-preparation" \
  --original build/data-level-original-gpu-prep/pp_ranger_cli \
  --four build/data-level-four-gpu-prep-ranger/pp_ranger_cli
python experiments/data_level/cudatree/compare_dfs_replacement.py --device-input \
  --source "$r/covertype-gpu-only" --output "$r/covertype-cudatree-gpu-preparation" \
  --library build/data-level-four-gpu-prep-bridge/libcudatree_data_level.so \
  --draws-from "$r/covertype-cudatree-data-level/draws"
python experiments/data_level/threshold/extend_same_machine_sweep.py --render-only \
  --source "$r/covertype-gpu-only" --output "$r/covertype-same-machine" \
  --split-profile "$r/covertype-split-profile" --bootstrap-profile "$r/covertype-bootstrap-sweep" \
  --replacement-profile "$r/covertype-cudatree-data-level" \
  --device-replacement-profile "$r/covertype-cudatree-data-level-device" \
  --ranger-gpu-prep "$r/covertype-ranger-gpu-preparation" \
  --cudatree-gpu-prep "$r/covertype-cudatree-gpu-preparation" \
  --figures-output "$r/covertype-gpu-preparation-plots"
```

## 實驗資料

本機原始輸出預設位於 `results/data_level/`，由 Git 忽略。圖集所用的已發布圖片位於本目錄的 `figures/`，CSV、報告及 manifest 快照位於 `summaries/`。更新圖集時，依 [回傳與發布結果](../../experiment.md#publish-results) 一起核對圖檔和對應的數據。比較時固定資料、bootstrap、mtry、seed、traversal、worker 數及計時邊界。

延伸 ablation、GPU preparation 與 threshold 結果分析工具需要先前的實驗產物；既有預設目錄名保留日期，使用前先跑基礎實驗或透過 `--base`／`--reference` 指定對應結果。舊 manifest 的來源路徑與本次整理後的路徑不同，不能直接當成新版來源快照，建議在新結構重跑。

## CudaTree 額外環境

CudaTree 比較使用獨立的 Python/PyCUDA 環境；不屬於一般 `PPfinal` 訓練必要依賴。設定與限制見 [CudaTree 說明](cudatree/README.md)。
