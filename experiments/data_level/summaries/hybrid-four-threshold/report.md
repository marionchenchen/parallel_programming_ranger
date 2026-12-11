# Covertype threshold 實驗

保留附圖的既有 data-level 曲線，新增四項優化與 CudaTree hybrid；每個 threshold 各正式量一次。

固定 581,012 rows、54 features、100 trees、mtry=7、seed=42、bootstrap。
四項優化為 workspace、block scan、integer ranks、block histogram；features 逐一處理，未啟用額外 feature parallel 或 GPU preparation。

## 比較方式

- 原版與四項優化：節點 sample IDs 數量嚴格大於 threshold 才用 data-level，否則用 ranger 原生 SmallQ/LargeQ；bootstrap 重複 ID 也計入大小。
- data-level 使用一個 CPU tree worker；建樹時間為 `grow_ms / 1000`，排除 CSV 讀取、全域前處理、初次 upload、OOB、模型輸出。
- CudaTree hybrid 的 threshold 控制 GPU DFS/BFS；小節點不是轉交 ranger。它另外以一個 sklearn CPU worker 建立完整樹，與一個 GPU host worker 同時運作。
- hybrid 計時為 `fit` wall time，包含 fit_init/upload 及排程，排除讀取 NumPy、暖機與 predict。每個門檻先以一棵完整 CudaTree GPU 樹暖機，不納入正式時間。
- CudaTree 使用 float32 與其自己的 bootstrap／split 實作；CPU helpers 使用一般 Python 代替舊 Parakeet JIT，沒有宣稱重現原論文效能。
- hybrid 的 CPU/GPU 樹數受執行排程影響，seed 並不保證樹數分配完全重現；training probe 僅做訓練資料 sanity check，不是測試準確率。
- 兩個新方法依門檻交替先後量測，沒有同時執行 GPU 工作。原圖數字保留為歷史資料，另補一次新的 ranger baseline。
- 單輪無誤差棒；最低觀測值不等於統計上最優門檻。不同計時邊界與 CPU 資源使 hybrid／data-level 比值不能當作同條件演算法加速比。

## 實測秒數

| Threshold | 原圖 data-level grow (s) | 四項優化 grow (s) | CudaTree hybrid fit (s) | hybrid GPU / CPU trees |
|---:|---:|---:|---:|---:|
| 5,000 | 286.979192 | 134.522362 | 55.458563 | 71 / 29 |
| 10,000 | 217.350129 | 142.947047 | 57.491036 | 71 / 29 |
| 20,000 | 185.750231 | 145.907877 | 57.279088 | 71 / 29 |
| 30,000 | 172.278331 | 215.660152 | 56.996503 | 71 / 29 |
| 40,000 | 169.230328 | 212.061052 | 74.645741 | 71 / 29 |
| 50,000 | 172.717711 | 221.929262 | 75.867031 | 71 / 29 |
| 60,000 | 168.995144 | 177.984659 | 65.962823 | 71 / 29 |
| 70,000 | 160.798916 | 184.648787 | 61.918796 | 70 / 30 |
| 80,000 | 151.879052 | 175.834384 | 61.002038 | 71 / 29 |
| 90,000 | 151.665928 | 203.091884 | 61.973010 | 70 / 30 |
| 100,000 | 155.811516 | 267.927319 | 72.850709 | 71 / 29 |
| 200,000 | 183.739478 | 261.958236 | 78.688492 | 70 / 30 |
| 300,000 | 189.415772 | 302.614891 | 65.407755 | 69 / 31 |
| 400,000 | 197.084190 | 266.997427 | 72.004835 | 65 / 35 |
| 500,000 | 217.227699 | 241.550466 | 73.228412 | 66 / 34 |

歷史 ranger grow：259.822589 秒。
新 ranger grow：288.311561 秒。
four 最低觀測值（已完成 15/15）：threshold=5,000，134.522362 秒。
hybrid 最低觀測值（已完成 15/15）：threshold=5,000，55.458563 秒。

## 驗證與產物

四項優化每次驗證模型 SHA256、OOB SHA256 與歷史 ranger 完全一致；GPU/ranger split 次數也須一致，且核對實際節點大小符合嚴格 threshold 邊界。
CSV 與 NumPy features、列順序相同，標籤 1..7 對應到 0..6；見 `input_validation.json`。
原始指令、stdout、metrics 保留在各方法／門檻目錄；森林完成 hash 檢查後移除以節省空間。
設定、binary／data SHA256 見 `manifest.json`；完整完成狀態見 `completion.json`，逐項資料見 `comparison.csv`。
歷史曲線來源：`/home/willi/Codes/PP/PPlocal/reference/cudatree_implement/results/data_level_extra_200k_500k_worker1/ranger_comparison.csv`，SHA256 `5beb1a4c5c613343c806bab9f41b2752c72db2442f6ebfaa348e64c4c9594cbe`。

使用者於實驗途中指定只畫 5、10、20、30、40、50、60、70、80、90、100、200、300、400、500k。
先前已量完、但不在新清單內的門檻仍保留原始紀錄，不納入這張圖與最低值比較；詳見 `scope_change.json`。

本輪各門檻間出現明顯耗時波動；曾觀測 GPU 時脈為 210 MHz 與 345 MHz。
間歇性時脈快照不能證明變慢原因，未做時間校正；詳見 `gpu_observations.csv`。各點為當時環境的單次觀測，不能把差異全部歸因於 threshold。
