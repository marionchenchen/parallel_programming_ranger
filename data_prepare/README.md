# 資料準備（Covertype）

`prepare.py` 從 UCI Covertype 做可重現的分層抽樣（固定 seed），產生互不重疊的訓練集與測試集：

| 檔案 | 筆數 |
|---|---|
| `train_1000.csv`、`train_5000.csv`、`train_10000.csv`、`train_50000.csv`、`train_100000.csv`、`train_500000.csv` | 各自的筆數 |
| `test_5000.csv` | 5,000 |

每個檔案第一列是欄名 `x1,…,x54,label`，`label` 為 1–7。同時會輸出 `*.row_ids.txt`（對應原始資料的列號）與 `manifest.json`（各檔的類別計數與來源）。

## 使用

1. 下載原始資料，放到 `data_prepare/data/raw/covertype.zip`：
   <https://archive.ics.uci.edu/static/public/31/covertype.zip>（Blackard 1998，UCI Covertype，CC BY 4.0）
2. 在 repo 根目錄執行：

   ```bash
   python3 data_prepare/prepare.py     # 需要 numpy
   ```

輸出在 `data_prepare/data/prepared/`。`data/` 已列在 `.gitignore`，不會進版控。
