# Data-level 實驗與成果

本目錄集中收錄 data-level 實驗程式、實驗設置、53 張成果圖及數據摘要。以下指令皆從 repository 根目錄執行。

| 閱讀入口 | 內容 |
|---|---|
| [實驗環境與設定](#experiment-setup) | 硬體、工具鏈、資料集、各實驗的量測次數與計時範圍 |
| [成果圖集](#gallery-1) | 最新 threshold 比較，以及完整森林、單節點、消融、前處理與傳輸結果 |
| [操作與重現](#reproduction) | 建置、資料準備、單節點與 threshold 實驗指令 |
| [圖片來源清單](summaries/image-inventory.md) | 圖片原始來源、收錄位置與 SHA256 |
| [CudaTree 環境](cudatree/README.md) | 獨立 Python／PyCUDA 環境及比較限制 |

```text
experiments/data_level/
├── README.md           實驗設置、成果圖集與重現入口
├── figures/            53 張成果圖與歷史截圖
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

完整森林主實驗使用 classification、unweighted Gini、100 trees、`mtry=7`、`seed=42`、bootstrap。Threshold 實驗固定 DFS、1 個 CPU tree worker，嚴格以 `node_samples > threshold` 路由到 CUDA，其餘走 ranger 原生 splitter。早期 smoke test、`mtry=8` 與多 worker 比較各自保留設定，見各圖說明。

單節點比較固定相同 samples、候選 features 與 seed；ablation 使用 `mtry=7`、`seed=42`、不放回的 nested samples。四項優化編號為 **1 workspace 重用、2 block scan＋score、3 exact integer ranks、4 block histogram**；`all` 為四項全開且 features 逐一處理，`all_feature_parallel` 另外平行處理同一 node 的候選 features。GPU preparation 與 transfer 實驗以逐 feature 的四項版本為基礎。

### 量測設計

| 實驗 | 資料／規模 | 輪數、暖機與正式量測 | 主要計時 |
|---|---|---|---|
| 完整森林對照 | 完整 Covertype、100 trees、mtry=7；worker=1 或多 worker | 各 3 輪；早期 smoke／mtry=8 設定見圖集 3 | 各方法的訓練時間，實際邊界見 report |
| Threshold 三輪 | 10k／20k／30k、100 trees、mtry=7、worker=1 | 各 3 輪，平均與 sample SD | Forest grow（s） |
| Threshold 掃描與延伸 | 5k～100k 每 5k；另加 200k／300k／400k／500k | 各 1 次正式森林 | grow／total（s）、GPU split calls |
| 最新四項優化＋hybrid | 15 個 threshold、100 trees、mtry=7 | 各 1 次；hybrid 每門檻先暖機 1 棵樹；四項版無森林暖機 | 四項版 grow；hybrid fit 含初始化／upload（s） |
| 單節點優化前後 | Covertype／continuous；各自 sizes 見 manifest | 3 輪；每個大小暖機 5 次、正式 31 次 | Splitter host wall latency（ms） |
| Ablation／feature parallel | 24 個大小：5k～100k 每 5k，加 200k／300k／400k／500k | 3 輪；每個大小每輪暖機 5 次、正式 1 次；另保留早期單輪版 | 初始化、rank preparation、初次 upload 之外的 split latency（ms） |
| GPU preparation／H2D | 同一組 24 個大小，mtry=7 | 3 輪；每個大小每輪暖機 5 次、正式 1 次 | split、初始化及 lifecycle 分開呈現（ms） |

各批 manifest 包含 sizes、資料／binary SHA256、候選 features 與驗證資訊，可由圖下的「摘要與數據」追溯。Python 單節點入口預設暖機 2 次、正式 11 次，`mtry=floor(sqrt(features))`，Covertype 的 54 features 對應 **7**；下方重現指令仍明寫 `--mtry 7` 以固定條件。直接執行底層 C++ `split_benchmark` 則保留固定 `mtry=8` 的預設，需自行傳入 `--mtry 7`。

### 統計、計時與正確性

三輪實驗主要呈現 arithmetic mean；誤差棒為 sample SD（`ddof=1`）。單節點基礎圖另有 median，依圖示及 CSV 欄位解讀。消融加速比使用共同 ranger 平均耗時除以各版 CUDA 平均耗時；延伸圖保留舊曲線，共同 baseline 與同 session 控制組的比較分別解讀。

`grow_ms` 包含建樹與 CPU partition；`split_wall_ms` 是 splitter 的 host wall time，包含呼叫內的 host、傳輸與 GPU 成本。初始 ranks／dictionary 準備與資料 upload 另列；`total_ms` 另外包含初始化、讀檔、OOB 與輸出。Resident IDs、lifecycle 及 profiling 圖有各自邊界，不能直接換算為整棵森林加速比。

單節點驗證 split 的 valid、feature、threshold、左右大小與 score；完整森林固定 traversal 比對 model／OOB hash 及路由次數。CudaTree 保留 float32 與自己的 bootstrap／split 規則，單節點以 weighted-Gini oracle 和容差驗證；不能要求 exact ranger forest 相同。最新單輪疊圖包含不同時間取得的歷史曲線，解讀限制見圖集 1。

<!-- BEGIN EXPERIMENT GALLERY -->

## 成果總覽（2026-12-11）

已彙整 **53 張圖片**，涵蓋 `PPlocal/note.md` 的全部引用、根目錄歷史截圖、各實驗輸出及最新 threshold 比較。圖片存放在本 repository 的 `experiments/data_level/figures/`，可直接在 README 顯示；CSV、報告及 manifest 摘要快照存放在 `experiments/data_level/summaries/`。

| 實驗主題 | 已完成的成果 |
|---|---|
| 完整森林 | CudaTree／hybrid／ranger 等方法；完整資料、worker=1 與多 worker、早期 smoke test |
| Threshold | 10k／20k／30k 三輪；5k～500k 單輪；最新 15 個門檻的四項優化＋hybrid 比較 |
| 單節點 | ranger 原生 splitter、CUDA，以及優化前後的平均／中位耗時 |
| 消融 | 四項各別優化、兩項／三項組合、四項全開、CudaTree data-level、feature parallel |
| GPU preparation | Host/resident IDs、partition 與 child searches、初始化成本 |
| H2D 傳輸 | Pinned staging、GPU validation、plan cache 與誤差圖 |

最新完整森林實驗使用 581,012 rows、54 features、100 trees、mtry=7、seed=42、bootstrap。四項優化最低觀測為 **5k／134.52 秒**，hybrid 為 **5k／55.46 秒**，新 ranger 基準為 **288.31 秒**。四項優化全數通過森林／OOB hash 與路由檢查。

單節點圖以 **ms** 計算 splitter latency；完整森林圖以 **s** 計算 grow 或 fit。hybrid 包含 fit_init/upload，並使用一個額外的 GPU host worker；其 threshold 控制 GPU DFS/BFS，並非 CPU/GPU 路由。跨輪數、mtry、worker 或計時邊界的數字請依各圖說明比較；最新單輪包含環境波動，最低觀測值不代表穩定的最優門檻。

原始 logs、逐次量測與模型驗證紀錄仍保留在本機來源目錄；這裡保存成果圖片與小型摘要。舊 manifest 內的絕對路徑代表當時來源，不能當作搬移後的重現指令。

| 圖集分類 | 內容 |
|---|---|
| [圖集 1：最新成果](#gallery-1) | 四項優化＋ranger 與 CudaTree hybrid：15 個 threshold |
| [圖集 2：背景與方法](#gallery-2) | 論文資料集與本專案資料規模、四項優化的設計 |
| [圖集 3：完整森林與 CudaTree 對照](#gallery-3) | 完整 Covertype、mtry=7、三輪平均、完整 Covertype、單一 CPU worker、三輪平均、早期完整 Covertype、mtry=8、早期 smoke test：10k rows、mtry=8、早期 smoke test：10k rows、mtry=7 |
| [圖集 4：依節點大小切換 CPU/GPU](#gallery-4) | 10k／20k／30k threshold：三輪比較、5k～100k、每 5k：單輪掃描、延伸 200k～500k，整合 ranger 基準 |
| [圖集 5：單節點與優化前後比較](#gallery-5) | 原生 ranger 與 CUDA：單節點 split、Covertype：優化前後版本比較、Continuous 資料：優化前後版本比較 |
| [圖集 6：優化消融與 feature parallel](#gallery-6) | 四項優化消融：單輪、四項優化消融：三輪平均、加入 1＋2：workspace＋block scan、加入 1＋2＋3、1＋2＋4、1＋3＋4、加入 1＋3、1＋4、加入 CudaTree data-level 單節點比較、四項優化＋同一 node 的 features 平行、Feature parallel 與 CudaTree 的完整比較 |
| [圖集 7：GPU 前處理與節點生命週期](#gallery-7) | GPU preparation、resident IDs 與初始化 |
| [圖集 8：CPU 準備與 H2D 傳輸](#gallery-8) | Pinned buffer、GPU validation 與 plan cache、傳輸優化：聚焦新版本與標準差 |

<a id="gallery-1"></a>

## 圖集 1：最新成果

### 四項優化＋ranger 與 CudaTree hybrid：15 個 threshold

2026-12-11 完成。門檻為 **5、10、20、30、40、50、60、70、80、90、100、200、300、400、500k**；每種方法各量一次 100-tree forest，合計 30 次，再量一次 ranger 基準。保留舊 data-level 曲線。四項優化的模型、OOB hash 與 GPU/ranger split 次數均驗證通過。

**計時拆解與目前不能下的結論**

原版曲線為歷史量測，四項優化為新 build 的另一次量測，不是同期配對的消融比較。模型與 split 次數一致只能證明工作結果／搜尋數相同，不能保證其他區段的 wall time 相同。15 個選定門檻的 GPU splitter 累積計時皆下降，但部分總 grow time 增加，差異主要落在 `grow − split_wall` 的餘額。

以 100k 為例（秒）：

| 項目 | 歷史原版 | 四項優化 |
|---|---:|---:|
| 建樹前 rank preparation（排除於 grow） | 0.00 | 1.15 |
| GPU splitter host wall time（包含 split 內的 host／transfer／GPU 成本） | 41.23 | 30.22 |
| grow 減去 splitter 計時的餘額 | 114.58 | 237.71 |
| Forest grow | 155.81 | 267.93 |

餘額包含原生 CPU split、partition、adapter 準備、等待與其他未獨立計時成本，**不是直接量到的 CPU split 時間**。新增 rank preparation 在 grow 外，也不足以解釋餘額增加約 123 秒。記憶體／快取、系統負載、版本或計時差異皆待排查，不能僅憑低 GPU 時脈快照判定原因；目前不能用這張疊圖證明優化使整體變慢。要確認端到端收益，需以同一版 ranger core 建置兩個 splitter、同期交替量測並獨立記錄 CPU split／partition／adapter 時間。

逐門檻拆解：[timing_diagnosis.csv](summaries/hybrid-four-threshold/timing_diagnosis.csv)。

原始來源：`parallel_programming_ranger/results/data_level/hybrid_four_threshold_20261211/`。

摘要與數據：[comparison.csv](summaries/hybrid-four-threshold/comparison.csv) · [comparison_all_methods.csv](summaries/hybrid-four-threshold/comparison_all_methods.csv) · [completion.json](summaries/hybrid-four-threshold/completion.json) · [final_verification.json](summaries/hybrid-four-threshold/final_verification.json) · [input_validation.json](summaries/hybrid-four-threshold/input_validation.json) · [manifest.json](summaries/hybrid-four-threshold/manifest.json) · [report.md](summaries/hybrid-four-threshold/report.md) · [summary.json](summaries/hybrid-four-threshold/summary.json)

**原圖、四項優化與 CudaTree hybrid 的最終比較**

![四項優化＋ranger 與 CudaTree hybrid：15 個 threshold：原圖、四項優化與 CudaTree hybrid 的最終比較](figures/experiments/hybrid-four-threshold/threshold_comparison.png)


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

### 早期完整 Covertype、mtry=8

581,012 rows、100 trees、mtry=8；單次正式量測。hybrid 使用 7 個 CPU workers 加 1 個 GPU host worker，與 mtry=7 的後續設定不同。

原始來源：`PPlocal/reference/cudatree_implement/results/benchmark_full/`。

摘要與數據：[manifest.json](summaries/benchmark-full/manifest.json) · [report.md](summaries/benchmark-full/report.md) · [summary.csv](summaries/benchmark-full/summary.csv)

**各方法完整森林訓練時間**

![早期完整 Covertype、mtry=8：各方法完整森林訓練時間](figures/experiments/benchmark-full/training_times.png)

### 早期 smoke test：10k rows、mtry=8

10,000 rows、14 trees、mtry=8；暖機後每方法一次正式 fit，用於小規模流程確認。

原始來源：`PPlocal/reference/cudatree_implement/results/benchmark_smoke/`。

摘要與數據：[manifest.json](summaries/benchmark-smoke/manifest.json) · [report.md](summaries/benchmark-smoke/report.md) · [summary.csv](summaries/benchmark-smoke/summary.csv)

**各方法完整森林訓練時間**

![早期 smoke test：10k rows、mtry=8：各方法完整森林訓練時間](figures/experiments/benchmark-smoke/training_times.png)

### 早期 smoke test：10k rows、mtry=7

10,000 rows、16 trees、mtry=7；三輪平均，用於調整 mtry 後的小規模流程確認。

原始來源：`PPlocal/reference/cudatree_implement/results/benchmark_floor_smoke/`。

摘要與數據：[manifest.json](summaries/benchmark-floor-smoke/manifest.json) · [report.md](summaries/benchmark-floor-smoke/report.md) · [summary.csv](summaries/benchmark-floor-smoke/summary.csv)

**各方法完整森林訓練時間**

![早期 smoke test：10k rows、mtry=7：各方法完整森林訓練時間](figures/experiments/benchmark-floor-smoke/training_times.png)


<a id="gallery-4"></a>

## 圖集 4：依節點大小切換 CPU/GPU

### 10k／20k／30k threshold：三輪比較

完整 Covertype、100 trees、mtry=7、CPU worker=1、bootstrap、DFS；每設定三輪，以 grow time 平均與 sample SD 比較。node > threshold 用 CUDA，其餘用 ranger 原生 splitter。

原始來源：`PPlocal/reference/cudatree_implement/results/data_level_threshold_worker1/`。

摘要與數據：[completion.json](summaries/threshold-three-rounds/completion.json) · [manifest.json](summaries/threshold-three-rounds/manifest.json) · [report.md](summaries/threshold-three-rounds/report.md) · [summary.csv](summaries/threshold-three-rounds/summary.csv) · [summary.json](summaries/threshold-three-rounds/summary.json)

**Threshold 統計表**

![10k／20k／30k threshold：三輪比較：Threshold 統計表](figures/experiments/threshold-three-rounds/threshold_table.png)

**Threshold 建樹時間**

![10k／20k／30k threshold：三輪比較：Threshold 建樹時間](figures/experiments/threshold-three-rounds/threshold_times.png)

### 5k～100k、每 5k：單輪掃描

20 個門檻，每個門檻一次正式訓練；圖中分別呈現 grow、total CLI time、GPU split calls，以及同條件原生 ranger 基準。舊圖的最低 grow 觀測為 85k、150.40 秒，不能視為統計上最優門檻。

原始來源：`PPlocal/reference/cudatree_implement/results/data_level_sweep_5k_100k_worker1/`。

摘要與數據：[completion.json](summaries/threshold-5k-100k/completion.json) · [manifest.json](summaries/threshold-5k-100k/manifest.json) · [ranger_comparison.md](summaries/threshold-5k-100k/ranger_comparison.md) · [report.md](summaries/threshold-5k-100k/report.md) · [summary.csv](summaries/threshold-5k-100k/summary.csv) · [summary.json](summaries/threshold-5k-100k/summary.json)

**原生 ranger 與 threshold 曲線**

![5k～100k、每 5k：單輪掃描：原生 ranger 與 threshold 曲線](figures/experiments/threshold-5k-100k/ranger_comparison_line.png)

**Threshold grow／total 時間與 GPU calls**

![5k～100k、每 5k：單輪掃描：Threshold grow／total 時間與 GPU calls](figures/experiments/threshold-5k-100k/threshold_sweep.png)

**歷史截圖 image-1.png**

![5k～100k、每 5k：單輪掃描：歷史截圖 image-1.png](figures/experiments/threshold-5k-100k/image-1.png)

### 延伸 200k～500k，整合 ranger 基準

沿用 5k～100k 舊結果，再加入 200k、300k、400k、500k。單輪、100 trees、mtry=7；同時保留 `note.md` 的完整門檻曲線截圖。

原始來源：`PPlocal/reference/cudatree_implement/results/data_level_extra_200k_500k_worker1/`。

摘要與數據：[completion.json](summaries/threshold-extended/completion.json) · [manifest.json](summaries/threshold-extended/manifest.json) · [ranger_comparison.md](summaries/threshold-extended/ranger_comparison.md)

**原生 ranger 與 threshold 曲線**

![延伸 200k～500k，整合 ranger 基準：原生 ranger 與 threshold 曲線](figures/experiments/threshold-extended/ranger_comparison_line.png)

**歷史截圖 image-2.png**

![延伸 200k～500k，整合 ranger 基準：歷史截圖 image-2.png](figures/threshold-training.png)


<a id="gallery-5"></a>

## 圖集 5：單節點與優化前後比較

### 原生 ranger 與 CUDA：單節點 split

`note.md` 的比較截圖，以及既有 `plot/node_benchmark.png`。這裡量測單一節點尋找最佳 split 的 latency，單位為 ms；圖中的平均數／中位數與排除成本依各張圖標示，不能與完整森林秒數直接混用。

**歷史截圖 image-3.png**

![原生 ranger 與 CUDA：單節點 split：歷史截圖 image-3.png](figures/node-split-comparison.png)

**歷史截圖 node_benchmark.png**

![原生 ranger 與 CUDA：單節點 split：歷史截圖 node_benchmark.png](figures/experiments/node-native-comparison/node_benchmark.png)

### Covertype：優化前後版本比較

三輪、每個大小暖機 5 次、正式量測 31 次；各版均與 ranger 比對 split。比較圖區分兩版的耗時與共用 ranger 基準加速比，詳細樣本大小與 mtry 見 manifest。

原始來源：`PPlocal/results/node_optimization_comparison_20261210/covertype/`。

摘要與數據：[comparison.csv](summaries/node-optimization-covertype/comparison.csv) · [manifest.json](summaries/node-optimization-covertype/manifest.json)

**優化前後比較**

![Covertype：優化前後版本比較：優化前後比較](figures/experiments/node-optimization-covertype/comparison.png)

### Continuous 資料：優化前後版本比較

三輪、每個大小暖機 5 次、正式量測 31 次；各版均與 ranger 比對 split。比較圖區分兩版的耗時與共用 ranger 基準加速比，詳細樣本大小與 mtry 見 manifest。

原始來源：`PPlocal/results/node_optimization_comparison_20261210/continuous/`。

摘要與數據：[comparison.csv](summaries/node-optimization-continuous/comparison.csv) · [manifest.json](summaries/node-optimization-continuous/manifest.json)

**優化前後比較**

![Continuous 資料：優化前後版本比較：優化前後比較](figures/experiments/node-optimization-continuous/comparison.png)


<a id="gallery-6"></a>

## 圖集 6：優化消融與 feature parallel

### 四項優化消融：單輪

原版、各項單獨開啟及四項全開；24 種 node sizes，每點暖機 5 次、正式量測 1 次。

原始來源：`PPlocal/results/node_ablation_20261210_single/`。

摘要與數據：[comparison.csv](summaries/ablation-single/comparison.csv) · [manifest.json](summaries/ablation-single/manifest.json)

**Split latency**

![四項優化消融：單輪：Split latency](figures/experiments/ablation-single/latency.png)

**相對 ranger 的加速比**

![四項優化消融：單輪：相對 ranger 的加速比](figures/experiments/ablation-single/speedup.png)

**歷史截圖 image-4.png**

![四項優化消融：單輪：歷史截圖 image-4.png](figures/ablation-comparison.png)

### 四項優化消融：三輪平均

六個版本、24 種 node sizes；三輪，每輪暖機 5 次、正式量測 1 次，圖中呈現 arithmetic mean。

原始來源：`PPlocal/results/node_ablation_20261210_3rounds_mean/`。

摘要與數據：[comparison.csv](summaries/ablation-three-rounds/comparison.csv) · [manifest.json](summaries/ablation-three-rounds/manifest.json)

**Split latency**

![四項優化消融：三輪平均：Split latency](figures/experiments/ablation-three-rounds/latency.png)

**相對 ranger 的加速比**

![四項優化消融：三輪平均：相對 ranger 的加速比](figures/experiments/ablation-three-rounds/speedup.png)

**歷史截圖 image-5.png**

![四項優化消融：三輪平均：歷史截圖 image-5.png](figures/ablation-three-rounds.png)

### 加入 1＋2：workspace＋block scan

在既有三輪結果上新增 1＋2，保留先前曲線與共用 ranger 基準。

原始來源：`PPlocal/results/node_ablation_20261211_3rounds_plus12/`。

摘要與數據：[comparison.csv](summaries/ablation-plus12/comparison.csv) · [manifest.json](summaries/ablation-plus12/manifest.json)

**Split latency**

![加入 1＋2：workspace＋block scan：Split latency](figures/experiments/ablation-plus12/latency.png)

**相對 ranger 的加速比**

![加入 1＋2：workspace＋block scan：相對 ranger 的加速比](figures/experiments/ablation-plus12/speedup.png)

**歷史截圖 image-7.png**

![加入 1＋2：workspace＋block scan：歷史截圖 image-7.png](figures/ablation-workspace-blockscan.png)

### 加入 1＋2＋3、1＋2＋4、1＋3＋4

比較三項優化組合，沿用三輪設定與既有基準。

原始來源：`PPlocal/results/node_ablation_20261211_3rounds_triples/`。

摘要與數據：[comparison.csv](summaries/ablation-triples/comparison.csv) · [manifest.json](summaries/ablation-triples/manifest.json)

**Split latency**

![加入 1＋2＋3、1＋2＋4、1＋3＋4：Split latency](figures/experiments/ablation-triples/latency.png)

**相對 ranger 的加速比**

![加入 1＋2＋3、1＋2＋4、1＋3＋4：相對 ranger 的加速比](figures/experiments/ablation-triples/speedup.png)

**歷史截圖 image-8.png**

![加入 1＋2＋3、1＋2＋4、1＋3＋4：歷史截圖 image-8.png](figures/ablation-three-optimizations.png)

### 加入 1＋3、1＋4

補齊 workspace＋rank 與 workspace＋histogram；完成狀態為 passed。

原始來源：`PPlocal/results/node_ablation_20261211_3rounds_pairs13_14/`。

摘要與數據：[comparison.csv](summaries/ablation-pairs13-14/comparison.csv) · [manifest.json](summaries/ablation-pairs13-14/manifest.json)

**Split latency**

![加入 1＋3、1＋4：Split latency](figures/experiments/ablation-pairs13-14/latency.png)

**相對 ranger 的加速比**

![加入 1＋3、1＋4：相對 ranger 的加速比](figures/experiments/ablation-pairs13-14/speedup.png)

### 加入 CudaTree data-level 單節點比較

CudaTree 的獨立量測合併到既有消融曲線；保留 speedup、latency，以及舊截圖的 log／linear 呈現。這裡的 CudaTree 為單節點 splitter，並非上方的 hybrid 完整森林。

原始來源：`PPlocal/results/node_ablation_20261211_with_cudatree/`。

摘要與數據：[comparison.csv](summaries/ablation-with-cudatree/comparison.csv) · [manifest.json](summaries/ablation-with-cudatree/manifest.json)

**Split latency**

![加入 CudaTree data-level 單節點比較：Split latency](figures/experiments/ablation-with-cudatree/latency.png)

**相對 ranger 的加速比**

![加入 CudaTree data-level 單節點比較：相對 ranger 的加速比](figures/experiments/ablation-with-cudatree/speedup.png)

**歷史截圖 image-9.png**

![加入 CudaTree data-level 單節點比較：歷史截圖 image-9.png](figures/experiments/ablation-with-cudatree/image-9.png)

**歷史截圖 image-10.png**

![加入 CudaTree data-level 單節點比較：歷史截圖 image-10.png](figures/ablation-cudatree.png)

### 四項優化＋同一 node 的 features 平行

新增 all_feature_parallel，對照逐 feature 的 all-four 版本；node 間沒有 batching。

原始來源：`PPlocal/results/node_ablation_20261211_feature_parallel/`。

摘要與數據：[comparison.csv](summaries/ablation-feature-parallel/comparison.csv) · [manifest.json](summaries/ablation-feature-parallel/manifest.json)

**Split latency**

![四項優化＋同一 node 的 features 平行：Split latency](figures/experiments/ablation-feature-parallel/latency.png)

**相對 ranger 的加速比**

![四項優化＋同一 node 的 features 平行：相對 ranger 的加速比](figures/experiments/ablation-feature-parallel/speedup.png)

### Feature parallel 與 CudaTree 的完整比較

合併 feature-parallel、先前各項／組合優化與 CudaTree 單節點結果。使用三輪平均、24 種 sizes；保留 `note.md` 的 feature-parallel 圖。

原始來源：`PPlocal/results/node_ablation_20261211_feature_parallel_with_cudatree/`。

摘要與數據：[comparison.csv](summaries/ablation-feature-parallel-cudatree/comparison.csv) · [feature_parallel_comparison.csv](summaries/ablation-feature-parallel-cudatree/feature_parallel_comparison.csv) · [manifest.json](summaries/ablation-feature-parallel-cudatree/manifest.json)

**Split latency**

![Feature parallel 與 CudaTree 的完整比較：Split latency](figures/experiments/ablation-feature-parallel-cudatree/latency.png)

**相對 ranger 的加速比**

![Feature parallel 與 CudaTree 的完整比較：相對 ranger 的加速比](figures/experiments/ablation-feature-parallel-cudatree/speedup.png)

**歷史截圖 image-11.png**

![Feature parallel 與 CudaTree 的完整比較：歷史截圖 image-11.png](figures/ablation-feature-parallel.png)


<a id="gallery-7"></a>

## 圖集 7：GPU 前處理與節點生命週期

### GPU preparation、resident IDs 與初始化

三輪、24 種 sizes、每輪暖機 5 次及一次正式量測。圖中區分每次仍傳 host IDs、已常駐 device IDs、parent partition＋兩個 child searches 的完整生命週期，以及一次性初始化。500k 的 lifecycle 平均由 30.84 ms 降至 12.25 ms；resident-only split 排除一次性準備成本，不可直接當作端到端加速。

原始來源：`PPlocal/results/node_gpu_prepare_20261211/`。

摘要與數據：[comparison.csv](summaries/gpu-preparation/comparison.csv) · [manifest.json](summaries/gpu-preparation/manifest.json) · [preparation_comparison.csv](summaries/gpu-preparation/preparation_comparison.csv)

**初始化與 rank／upload 成本**

![GPU preparation、resident IDs 與初始化：初始化與 rank／upload 成本](figures/experiments/gpu-preparation/initialization.png)

**Split latency**

![GPU preparation、resident IDs 與初始化：Split latency](figures/experiments/gpu-preparation/latency.png)

**Parent partition 與 child searches 的生命週期**

![GPU preparation、resident IDs 與初始化：Parent partition 與 child searches 的生命週期](figures/experiments/gpu-preparation/lifecycle.png)

**Host IDs 與 resident IDs 的單次 split**

![GPU preparation、resident IDs 與初始化：Host IDs 與 resident IDs 的單次 split](figures/experiments/gpu-preparation/single_split.png)

**相對 ranger 的加速比**

![GPU preparation、resident IDs 與初始化：相對 ranger 的加速比](figures/experiments/gpu-preparation/speedup.png)

**歷史截圖 image-12.png**

![GPU preparation、resident IDs 與初始化：歷史截圖 image-12.png](figures/experiments/gpu-preparation/image-12.png)


<a id="gallery-8"></a>

## 圖集 8：CPU 準備與 H2D 傳輸

### Pinned buffer、GPU validation 與 plan cache

在逐 feature 的四項優化版本上，獨立比較三種 CPU 準備／H2D 改動。三輪、24 種 sizes；外層圖保留既有曲線。plan cache 對 all-four 的跨 sizes 中位加速比為 1.022×；pinned 與 GPU validation 的中位值約 1×，沒有全面改善。

原始來源：`PPlocal/results/node_transfer_preparation_20261211/`。

摘要與數據：[comparison.csv](summaries/transfer-preparation/comparison.csv) · [fresh_comparison.csv](summaries/transfer-preparation/fresh_comparison.csv) · [manifest.json](summaries/transfer-preparation/manifest.json) · [method_summary.csv](summaries/transfer-preparation/method_summary.csv)

**Split latency**

![Pinned buffer、GPU validation 與 plan cache：Split latency](figures/experiments/transfer-preparation/latency.png)

**相對 ranger 的加速比**

![Pinned buffer、GPU validation 與 plan cache：相對 ranger 的加速比](figures/experiments/transfer-preparation/speedup.png)

### 傳輸優化：聚焦新版本與標準差

同一份傳輸實驗的 focused 圖，只比較新版本與 all-four；另附含 sample SD 的 latency 圖。此處不是另一輪獨立實驗。

原始來源：`PPlocal/results/node_transfer_preparation_20261211/focused/`。

**Split latency**

![傳輸優化：聚焦新版本與標準差：Split latency](figures/experiments/transfer-focused/latency.png)

**Latency 與 sample SD**

![傳輸優化：聚焦新版本與標準差：Latency 與 sample SD](figures/experiments/transfer-focused/latency_with_std.png)

**相對 ranger 的加速比**

![傳輸優化：聚焦新版本與標準差：相對 ranger 的加速比](figures/experiments/transfer-focused/speedup.png)

## 驗證實驗與未產圖項目

Split oracle、threshold routing、完整森林／OOB 等價性、thread／edge cases 與 compute-sanitizer 屬於正確性檢查，不另外製造效能圖。驗證快照：[最新完整森林](summaries/hybrid-four-threshold/final_verification.json)、[舊優化的 forest manifest](summaries/forest-validation/manifest.json)、[CudaTree 單節點成功紀錄](summaries/cudatree-node-passed/manifest.json)。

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
另量一次新的 ranger baseline；原圖的 259.82 秒基準仍以歷史資料標示。

CudaTree hybrid 的 threshold 控制 GPU 的 DFS／BFS 切換，並非 ranger CPU／GPU 切換。
它使用一個 sklearn CPU tree worker，另外使用一個 GPU host worker；CPU／GPU 分配到的樹數會隨排程改變。
CudaTree 每個門檻有一棵暖機樹，正式計時是一次 100-tree `fit`，含 fit_init／upload；
data-level 計時是 `Forest::grow`，不含全域前處理、初次 upload、OOB、模型輸出。
因此圖表明列不同計時範圍，不把兩條曲線的比值解釋為相同演算法的加速比。
全部結果皆為單次觀測，沒有誤差棒，不宣稱找出統計上最優門檻。

## 實驗資料

輸出預設位於 `results/data_level/`，不提交模型、完整 log、資料集或二進位檔。需要分享的圖片放入本目錄的 `figures/`，CSV、報告及 manifest 快照放入 `summaries/`，並更新本 README 與 [圖片清單](summaries/image-inventory.md)／[JSON 清單](summaries/image-inventory.json)。比較時固定資料、bootstrap、mtry、seed、traversal、worker 數及計時邊界。

延伸 ablation、GPU preparation 與 threshold 結果分析工具需要先前的實驗產物；既有預設目錄名保留日期，使用前先跑基礎實驗或透過 `--base`／`--reference` 指定對應結果。舊 manifest 的來源路徑與本次整理後的路徑不同，不能直接當成新版來源快照，建議在新結構重跑。

## CudaTree 額外環境

CudaTree 比較使用獨立的 Python/PyCUDA 環境；不屬於一般 `PPfinal` 訓練必要依賴。設定與限制見 [CudaTree 說明](cudatree/README.md)。
