# 資料準備

兩個工具的用途不同，互相比較的實驗必須使用同一個工具產生的 CSV。所有輸出都不進版控。

| 工具 | 用途 | 輸出 |
|---|---|---|
| `prepare.py` | Covertype 分層抽樣：1k／5k／10k／50k／100k／500k 訓練集與 5,000 筆測試集。node-level 與 hybrid 實驗使用 | `data_prepare/data/prepared/` |
| `prepare_benchmark_datasets.py` | 下載並轉換 Covertype、Poker、PAMAP2、KDD Cup 99、CIFAR-100，可指定筆數或使用完整資料。data-level 實驗與 hybrid 的多資料集實驗使用 | `data/table1/` |

從 repository 根目錄執行：

```bash
# Covertype 分層抽樣（先把 covertype.zip 放到 data_prepare/data/raw/）
# https://archive.ics.uci.edu/static/public/31/covertype.zip（Blackard 1998，CC BY 4.0）
python data_prepare/prepare.py

# 完整 Covertype（581,012 筆），缺檔時自動下載
python data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
python data_prepare/prepare_benchmark_datasets.py --help
```

- `prepare.py` 的訓練檔第一列是欄名 `x1,…,x54,label`，`label` 為 1–7；另外輸出 `*.row_ids.txt`（原始資料列號）與 `manifest.json`。固定 seed，訓練集與測試集不重疊。
- `prepare_benchmark_datasets.py` 的 `--sizes 0` 使用完整資料；較小的尺寸採保留各類別的抽樣，不代表原始分布。已存在的檔案會核對 SHA256。
