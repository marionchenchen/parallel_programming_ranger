# Covertype data-level 實驗交接

本文件涵蓋 [實驗筆記](https://hackmd.io/IQ9S6XSST9KhIpL3D7IIjg) 的 data-level 部分。所有指令從 repository 根目錄執行。以下流程會在組員的機器上重新建置程式與量測，可從新 checkout 開始。先確認目前 checkout 包含本文件及 `experiments/data_level/run_team_experiments.sh`。

## 環境

使用 Linux x86-64 或 WSL、Conda，以及可執行 CUDA 12 的 NVIDIA GPU。第一次請建立兩個環境。螢幕上看到的環境與 CUDA 裝置會影響結果，整批量測使用同一張卡。

```bash
conda env create -f cpp_version/data_level/environment.yml
conda env create -p ./experiments/data_level/cudatree/env \
  -f experiments/data_level/cudatree/environment.yml
conda activate PPfinal
nvidia-smi -L
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
```

選定一張卡後設定 `CUDA_VISIBLE_DEVICES`，下方的 `0` 是範例。若使用 GPU UUID，可從 `nvidia-smi -L` 複製完整的 `GPU-…`。將命令中的 CUDA 架構換成你選的卡，例如 RTX 2080 Ti 是 `75`，RTX 30 系列通常是 `86`。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
arch=75
```

啟動腳本會建置所需的 Release 版本，並在缺少資料時下載完整 Covertype（581,012 筆、54 個特徵、7 類）。第一次下載和安裝 Conda 環境需要網路。如果 CudaTree 環境已裝在別處，設定 `PP_CUDATREE_PYTHON` 為該環境的 Python 絕對路徑。

## 執行

```bash
# 先驗證所有入口與 GPU 工作路徑
bash experiments/data_level/run_team_experiments.sh smoke "$arch" results/data_level/team-smoke

# 正式跑實驗 1、1-2、2、3
bash experiments/data_level/run_team_experiments.sh all "$arch" results/data_level/team-covertype
```

`smoke` 用完整資料，threshold 每組只訓練一棵樹並檢查 300k、500k 兩個門檻。消融只量 5k、10k 兩個節點大小。正式範圍與檢查結果以正式目錄為準。

交接版已在 RTX 2080 Ti 上直接執行 `run_team_experiments.sh smoke`。使用本機 Conda CUDA 12.8 工具鏈、CMake 3.25 與已準備好的 Covertype 資料，從新的建置目錄編譯，並驗證 threshold 的 12 筆比較資料與 5 張圖，以及消融的 8 種方法與 2 張圖。

若分工，一人將 `all` 換成 `threshold` 跑實驗 1、1-2、2，另一人用 `ablation` 跑實驗 3。同一台機器依序執行各批次。不同 GPU 的工作不必等待對方，但同一張比較圖內的各方法請在同一台機器量測。

## 輸出位置

腳本把結果寫到指令最後指定的目錄。上面的正式範例使用 `results/data_level/team-covertype/`，smoke 使用 `results/data_level/team-smoke/`。相對路徑以執行指令時所在的目錄為準。

| 輸出子目錄 | 內容 |
|---|---|
| `threshold/` | 實驗 1、1-2、2 的圖、比較 CSV、設定及逐組量測 |
| `ablation/` | 實驗 3 合併後的圖、比較 CSV 與設定 |
| `ablation-data-level/`、`ablation-cudatree/` | 實驗 3 兩個來源的原始量測與驗證紀錄 |

`results/` 由 Git 忽略，組員跑出的結果留在自己的機器。GitHub 上 [已發布的圖集](experiments/data_level/README.md#gallery-1) 對應到 `experiments/data_level/figures/` 和 `experiments/data_level/summaries/` 裡的整理版本。

## 實驗 1 與 1-2 · 不同門檻的森林訓練時間

使用完整 Covertype、100 棵樹、`mtry=7`、`seed=42`。門檻是 5k、10k、20k 至 100k 每 10k、200k、300k、400k、500k。

| 基礎建樹器 | 原生 | 原始 data-level，GPU 準備 | 優化 data-level，GPU 準備 |
|---|---|---|---|
| Ranger | 原生 CPU split | 大節點走原始 CUDA splitter，重用 GPU 子節點 IDs | 大節點走四項優化 CUDA splitter，GPU 準備 ranks 並重用子節點 IDs |
| CudaTree | 原生 GPU DFS／BFS | 大節點走原始 CUDA splitter，直接讀取既有 GPU 節點 IDs 和候選特徵 | 大節點走四項優化 CUDA splitter，額外在 GPU 建立精確 ranks，直接讀取既有 GPU 緩衝區 |

大節點定義為樣本數嚴格大於門檻。其餘節點沿用 Ranger 原生 split 或 CudaTree GPU BFS。Ranger 固定一個 CPU worker，使用放回 bootstrap。三個 CudaTree 方法用同一份抽樣清單並保留其原生去重規則，每個設定先暖機一棵樹。腳本會比對 Ranger 方法的森林和 OOB 雜湊，以及 CudaTree 方法的抽樣清單雜湊。

Ranger 計 `Forest::grow`，CudaTree 計含初始化的 `fit`。六組總圖會註明兩者的計時範圍。加速幅度以同一建樹器的分圖解讀。原生 Ranger 的訓練不受門檻影響，因此同一次原生量測會橫跨所有門檻。

在 `threshold/` 找圖和資料。

| 檔案 | 內容 |
|---|---|
| `01_forest_all.png` | 六組訓練時間總圖 |
| `01_forest_ranger.png` | Ranger 三組分圖 |
| `01_forest_cudatree.png` | CudaTree 三組分圖 |
| `comparison.csv` | 每組每個門檻的時間、split 次數與計時範圍 |
| `manifest.json` | GPU、輸入資料、程式和抽樣清單的 SHA256 |

## 實驗 2 · 只看門檻以上的 split 搜尋

和實驗 1 共用同一批訓練。對每個門檻只加總樣本數大於門檻的最佳 split 搜尋，節點分區與資料集初始化分開。原生 Ranger 會在一次訓練中記下符合最小門檻的節點，再依各門檻加總。各測點的搜尋次數可從 CSV 的 `split_calls` 查到。若 CudaTree 沒有符合門檻的 DFS 節點，搜尋時間與次數都為零。

`threshold/02_split_all.png` 是六組總圖。另提供 `threshold/02_split_without_native_ranger.png` 放大其餘五組的差異。

相同設定重跑 `threshold` 會續用已完成的設定。只重繪時直接讀已完成的 CSV。

```bash
python experiments/data_level/threshold/run_covertype_data_level.py --plot-only \
  --output results/data_level/team-covertype/threshold
```

## 實驗 3 · 單節點 data-level 消融

比較原生 Ranger、CudaTree 原生 DFS split、原始 data-level、四項優化各自單獨開啟，以及四項全開。四項優化分別是 workspace 重用、block scan 與 Gini score、integer ranks、block histogram。節點大小是 5k 到 100k 每 5k，再加 200k、300k、400k、500k。

每個節點大小使用固定樣本與候選特徵，暖機五次，每輪量一次單節點 split，共三輪。速度比是同大小的 Ranger 平均延遲除以各方法的平均延遲，Ranger 設為 1×。圖和 CSV 在 `ablation/`。原始量測另存 `ablation-data-level/` 和 `ablation-cudatree/`。

- `ablation/speedup.png` 為相對 Ranger 的速度比。
- `ablation/latency.png` 為單節點延遲。
- `ablation/comparison.csv` 為延遲和速度比。

若消融在某階段中斷，同一目錄已完成的階段會重用。先查看失敗階段的 log，再將該階段未完成的輸出改名保存，便可用相同指令重試。

<a id="publish-results"></a>

## 回傳與發布結果

組員跑完後，回傳 `threshold/` 的五張 PNG、`comparison.csv`、`manifest.json`，以及 `ablation/` 的兩張 PNG、`comparison.csv`、`manifest.json`。保留本機的逐組 JSON 和 logs，供需要時追查。

更新 GitHub 上的圖集時，將選定的 PNG 放到 `experiments/data_level/figures/`，對應的 CSV 和 `manifest.json` 放到 `experiments/data_level/summaries/`。核對圖表和數據來自同一輪，並在同一筆 commit 更新它們、[圖集 README](experiments/data_level/README.md) 和 [圖片索引](experiments/data_level/summaries/image-inventory.md)／[JSON 索引](experiments/data_level/summaries/image-inventory.json)。如果只有重跑本機腳本，GitHub 圖集會繼續顯示上次發布的結果。

正式 threshold 會有 76 次森林訓練。先跑 smoke，再安排不與其他 GPU 工作重疊的時段。

以 RTX 2080 Ti 的既有紀錄估算，`threshold` 約需 1 小時 40–50 分鐘，`ablation` 約 5–15 分鐘，第一次編譯另計約 4–8 分鐘。CudaTree＋原始 data-level 目前有 smoke 實測，正式 15 個門檻的時間仍是估計。第一次安裝環境與下載資料的時間取決於網路。
