# 資料準備

從 repository 根目錄執行：

```bash
python data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
python data_prepare/prepare_benchmark_datasets.py --help
```

預設輸出 `data/table1/`，由 Git 忽略。`--sizes 0` 使用完整資料，較小尺寸採保留類別的抽樣；不代表原始分布。支援的資料集與來源定義位於腳本內，已存在的資料會核對 SHA256。`train.py` 也會在缺少資料時呼叫相同工具。

node-level 分支原有的 Covertype train/test 分層抽樣流程與此工具的完整資料流程不同；未來合併時需保留各自用途，效能比較必須使用相同的 CSV。
