# Node-level 隨機森林實驗

> 在 `main` 上只需建立 `pp-all` 環境，再執行 `./run_all_exps.sh node`，環境、資料和 GPU 都會自動處理，也會畫圖（見 [README](../../README.md)）。以下是在 `node-level` branch 單獨執行的步驟，結果的說明兩者通用。

`./run_node_level_exps.sh` 會自動檢查環境、產生資料、編譯、跑實驗，並把結果整理成 CSV（不畫圖）。不需要任何參數，但**實驗前要先固定使用哪一張 GPU**（步驟 4）。

## 要準備什麼

| 項目 | 需求 |
|---|---|
| 系統 | Linux、NVIDIA GPU 與驅動 |
| CUDA toolkit | `nvcc` 要在 `PATH`（測試過 12.1） |
| 編譯工具 | CMake 3.16 以上、`g++`、`make` |
| Python | Python 3（測試過 3.9），套件列在 `requirements-exps.txt` |
| 資料 | Covertype 的訓練／測試 CSV（repo 裡沒有，放法見步驟 2） |
| 硬碟 | 約 2 GB（`.venv` 0.5 GB、完整跑一次的結果 0.9 GB） |

## 步驟

```bash
git clone -b node-level https://github.com/marionchenchen/parallel_programming_ranger.git
cd parallel_programming_ranger

# 1. Python 套件（script 會自動使用根目錄的 .venv）
python3 -m venv .venv
.venv/bin/pip install -r requirements-exps.txt

# 2. 資料：見下面「資料放哪」

# 3. nvcc 不在 PATH 的話（路徑換成你的 CUDA 版本）
export PATH=/usr/local/cuda/bin:$PATH
```

**4. 固定 GPU（必做）**：用 `nvidia-smi -L` 查編號，執行前設定好；只有一張卡就是 `0`。沒有設定的話 script 會直接停下來。

```bash
export RANGER_GPU_INDEX=0
```

同一批要互相比較的實驗請都用同一張卡，不要中途更換；開新的 terminal 或 tmux 後要重新設定。用到的卡會記錄在 `results/node_level-local/env.txt`。

## 資料放哪
沒有現成資料的話：下載 [covertype.zip](https://archive.ics.uci.edu/static/public/31/covertype.zip) 放到 `data_prepare/data/raw/`，script 會自動產生上面的檔案。
有自己的資料的話：

全部放在 `data_prepare/data/prepared/`，需要這 7 個檔案（檔名要一樣，數字是筆數）：

```
train_1000.csv    train_5000.csv     train_10000.csv
train_50000.csv   train_100000.csv   train_500000.csv
test_5000.csv
```

格式：CSV、第一列是欄名、有一欄 `label`（類別），其他欄全是數值，沒有缺值。

**7 個檔案要齊全。** 缺任何一個、而 `data_prepare/data/raw/covertype.zip` 又存在時，script 會重新產生資料，**覆蓋掉資料夾裡的同名檔案**。



## 執行

```bash
# 先做 smoke test（只跑 1k、5k，約 1 分鐘）
EXP_SIZES="1000 5000" ./run_node_level_exps.sh

# 完整實驗（1k 到 500k，RTX 3090 Ti 上約 18 分鐘，建議開 tmux）
./run_node_level_exps.sh
```

**量時間時請確保機器閒置**（CPU 和 GPU 都是）。其他程式在跑會讓 CPU 版本的時間多出 10%–40%，加速倍數會跟著失真。

## 結果在哪

都在 `results/node_level-local/`（不進版控，`results/node_level/` 是報告使用的數據）。再跑一次時，舊的資料夾會改名成 `results/node_level-local.prev-<時間>/`，不會被刪掉。

| 資料夾 | 內容 |
|---|---|
| `exp0_total_time/` | `total_time.csv`、`speedup_vs_native.csv`：native 與 node-level 的總建樹時間（1k–500k）；`forest_check.txt`：森林與 native 逐位元組比對結果 |
| `exp5_stage_profiling/` | `stage_breakdown.csv`：各最佳化階段的 host prep／transfer／kernel／total（50k–500k） |
| `exp2_exp4_width_nodesize/` | `level_records.csv`（每棵樹每層的層寬、節點大小、耗時）、`exp4_width_x_node_size.csv`、`exp2_by_node_size.csv` |
| `exp3_level_breakdown/` | `exp3_level_breakdown_<筆數>.csv`：每個 depth 的各階段時間與占比 |
| `env.txt`、`run.log`、`build.log`、`raw/` | 環境資訊（GPU、driver、CUDA、commit）、log、原始量測 |

- **層寬**：同一層需要搜尋切分點的節點數，由樹的形狀決定，不是參數。
- **加速倍數**：`exp2`、`exp4` 以 `batch-cpu:fused` 為 CPU 基準（它和 GPU 版長出相同的層，才能逐層配對）；`exp0` 以原版 Ranger 為基準。

## 常見錯誤

| 訊息 | 處理 |
|---|---|
| `missing commands: nvcc` | 把 CUDA 的 `bin/` 加進 `PATH`（步驟 3） |
| `Cannot import: ...` | 重做步驟 1 |
| `download .../covertype.zip` | `data_prepare/data/prepared/` 缺檔案，見「資料放哪」 |
| `choose the GPU first` 或 `RANGER_GPU_INDEX=... is not one of` | 設定 `RANGER_GPU_INDEX`（步驟 4） |
| `build failed` | 看 `results/node_level-local/build.log` |
| `MISMATCH: ...` | 森林和 native 不一致，代表程式有問題，結果不能用 |

## CudaTree 比較

目前在 script 裡**註解掉**。要啟用：取消 `run_node_level_exps.sh` 中標 `CudaTree` 的行與區塊，以及 `requirements-exps.txt` 中的兩個套件，再重做步驟 1。移植版在 `third_party/cudatree_py3/`。

## 其他文件

- [cpp_version/node_level/README.md](cpp_version/node_level/README.md)：程式結構、命令列選項、程式出入口
- [README.ranger.md](README.ranger.md)：原版 Ranger 的說明（本 repo 是 [imbs-hl/ranger](https://github.com/imbs-hl/ranger) 的 fork）
- 實驗報告：<https://hackmd.io/@moony93331/Skv3nXEx7x>
