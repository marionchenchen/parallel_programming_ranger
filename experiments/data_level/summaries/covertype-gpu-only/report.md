# Covertype threshold 實驗

保留附圖的既有 data-level 曲線。四項優化與 CudaTree GPU-only 各規劃 15 次量測，目前完成 30/30。

固定 581,012 rows、54 features、100 trees、mtry=7、seed=42、bootstrap。
四項優化為 workspace、block scan、integer ranks、block histogram；features 逐一處理，未啟用額外 feature parallel 或 GPU preparation。

## 比較方式

- 原版與四項優化：節點 sample IDs 數量嚴格大於 threshold 才用 data-level，否則用 ranger 原生 SmallQ/LargeQ；bootstrap 重複 ID 也計入大小。
- data-level 使用一個 CPU tree worker；建樹時間為 `grow_ms / 1000`，排除 CSV 讀取、全域前處理、初次 upload、OOB、模型輸出。
- CudaTree 使用單一 GPU 建立全部 100 棵樹。門檻控制 GPU DFS/BFS，CPU tree workers 為 0。
- CudaTree 計時為 `fit` wall time，包含 fit_init/upload，排除讀取 NumPy、暖機與 predict。每個門檻先以一棵完整 GPU 樹暖機。
- CudaTree 使用 float32 與自己的 bootstrap／split 實作，並由 Python 在主機端處理輔助工作。Training probe 檢查訓練樣本的預測。
- 兩個新方法依門檻交替先後量測，沒有同時執行 GPU 工作。原圖數字保留為歷史資料，另補一次新的 ranger baseline。
- 每個設定量一次。比較耗時時需考慮計時邊界與 CPU 資源。

## 實測秒數

| Threshold | 原圖 data-level grow (s) | 四項優化 grow (s) | CudaTree GPU-only fit (s) | CudaTree GPU / CPU trees |
|---:|---:|---:|---:|---:|
| 5,000 | 286.979192 | 68.346907 | 47.932543 | 100 / 0 |
| 10,000 | 217.350129 | 68.519975 | 51.283090 | 100 / 0 |
| 20,000 | 185.750231 | 73.481395 | 54.126546 | 100 / 0 |
| 30,000 | 172.278331 | 75.772526 | 53.275887 | 100 / 0 |
| 40,000 | 169.230328 | 77.819425 | 53.336609 | 100 / 0 |
| 50,000 | 172.717711 | 79.890464 | 53.707237 | 100 / 0 |
| 60,000 | 168.995144 | 81.104705 | 54.464098 | 100 / 0 |
| 70,000 | 160.798916 | 82.622954 | 54.416991 | 100 / 0 |
| 80,000 | 151.879052 | 83.478954 | 57.113559 | 100 / 0 |
| 90,000 | 151.665928 | 83.677775 | 55.496586 | 100 / 0 |
| 100,000 | 155.811516 | 85.365898 | 55.922022 | 100 / 0 |
| 200,000 | 183.739478 | 91.867563 | 60.831306 | 100 / 0 |
| 300,000 | 189.415772 | 98.575898 | 66.056586 | 100 / 0 |
| 400,000 | 197.084190 | 102.330595 | 77.852624 | 100 / 0 |
| 500,000 | 217.227699 | 106.485139 | 78.503708 | 100 / 0 |

歷史 ranger grow：259.822589 秒。
新 ranger grow：122.031919 秒。
four 最低觀測值（已完成 15/15）：threshold=5,000，68.346907 秒。
gpu 最低觀測值（已完成 15/15）：threshold=5,000，47.932543 秒。

## 驗證與產物

四項優化每次驗證模型 SHA256、OOB SHA256 與歷史 ranger 完全一致；GPU/ranger split 次數也須一致，且核對實際節點大小符合嚴格 threshold 邊界。
Covertype CSV 與 NumPy 輸入核對歷史 SHA256；CSV 標籤 1..7 對應到 NumPy 0..6。
原始指令、stdout、metrics 保留在各方法／門檻目錄；森林完成 hash 檢查後移除以節省空間。
設定、binary／data SHA256 見 `manifest.json`；完整完成狀態見 `completion.json`，逐項資料見 `comparison.csv`。
歷史曲線來源：`/media/amazon/F/willi/PP/parallel_programming_ranger/experiments/data_level/summaries/hybrid-four-threshold/manifest.json`，SHA256 `39cec4002d1eef72b3e8866ff66fc9d29ce03305e49fac1a7990b9d9f8f6481e`。
