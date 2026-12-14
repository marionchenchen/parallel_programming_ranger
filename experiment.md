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

自訂的 CudaTree Python 環境需要能載入 PPfinal 編出的 C++ 函式庫。若看到 `GLIBCXX` 版本錯誤，請更新該環境的 `libstdcxx-ng`，使它支援編譯器要求的版本。

## 執行

```bash
# 先驗證所有入口與 GPU 工作路徑
bash experiments/data_level/run_team_experiments.sh smoke "$arch" results/data_level/team-smoke

# 正式跑實驗 1、1-2、2、3
bash experiments/data_level/run_team_experiments.sh all "$arch" results/data_level/team-covertype
```

`smoke` 用完整資料。實驗 1、1-2、2 每組只訓練一棵樹並檢查 300k、500k 兩個門檻，實驗 3 用一棵樹量測樣本數大於 5k 的 DFS 節點。

實驗 1、1-2、2 的 smoke 已在 RTX 2080 Ti 上驗證 12 筆比較資料和 5 張圖。

若分工，一人將 `all` 換成 `threshold` 跑實驗 1、1-2、2，另一人用 `ablation` 跑實驗 3。同一台機器依序執行各批次。不同 GPU 的工作不必等待對方，但同一張比較圖內的各方法請在同一台機器量測。

## 輸出位置

腳本把結果寫到指令最後指定的目錄。上面的正式範例使用 `results/data_level/team-covertype/`，smoke 使用 `results/data_level/team-smoke/`。相對路徑以執行指令時所在的目錄為準。

| 輸出子目錄 | 內容 |
|---|---|
| `threshold/` | 實驗 1、1-2、2 的圖、比較 CSV、設定及逐組量測 |
| `ablation-real-nodes/` | 實驗 3 的圖、分組摘要、逐節點配對量測與設定 |
| `ablation-fixed-nodes/` | 實驗 3 人工取樣版的圖、固定大小配對量測與設定 |
| `ablation-mixed/` | 實際 DFS 節點與人工取樣 400k、500k 的合併圖和摘要 |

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

## 實驗 3 · 實際節點的 data-level 消融

依 [HackMD 的實驗 3](https://hackmd.io/IQ9S6XSST9KhIpL3D7IIjg) 比較原生 ranger（1×）、原生 CudaTree DFS、原始 data-level、四項優化各自單獨開啟，以及四項全開。四項優化依序為 workspace 重用、block scan＋Gini score、integer ranks、block histogram。

使用完整 Covertype、100 棵樹、`mtry=7`、`seed=42`、5k 門檻，抽樣清單沿用實驗 2 的去重 bootstrap。對原生 CudaTree 建樹過程中每個樣本數大於 5,000 的 DFS 節點，用相同節點樣本和候選特徵量八種方法。原生 CudaTree 的結果決定後續分區。各方法輪流先執行，並核對六種 data-level 的切分特徵、位置及兩側 impurity。原生 CudaTree 先暖機一棵樹，第一個配對節點再讓各方法各暖機一次。

計時涵蓋從各自既有節點狀態到取回最佳 split 的搜尋。CudaTree 使用已排序的 GPU 節點索引，所有 data-level 變體都直接讀取相同 GPU 節點索引和候選特徵緩衝區，計入各自搜尋中的排序及回傳。原生 ranger 用單執行緒在 CPU 上搜尋同一批樣本，把用來配對的 GPU 節點 ID 讀回 CPU 放在計時外。共用的候選特徵準備、全資料初始化、GPU ranks 準備與節點分區均排除。

單獨跑實驗 3：

```bash
bash experiments/data_level/run_team_experiments.sh ablation "$arch" results/data_level/team-ablation
```

保持雙面板折線圖。左圖以 5k 寬度分組顯示 5k～100k，右圖顯示全範圍。每個點的橫軸是該組實際節點大小的中位數，縱軸是同組原生 ranger 的平均延遲除以各方法的平均延遲。沒有實際節點的區間留空。CSV 另保留每組節點數、各方法中位延遲和配對速度比的中位數。

| `ablation-real-nodes/` 內的檔案 | 內容 |
|---|---|
| `speedup.png` | 相對原生 ranger 的加速倍數，七條曲線與 1× 基準 |
| `latency.png` | 八種方法的節點 split 耗時 |
| `comparison.csv` | 各組節點數、延遲及速度比 |
| `nodes.csv` | 每個實際節點的八種方法耗時及切分結果 |
| `manifest.json` | 裝置、門檻、抽樣與輸出雜湊 |

### 人工指定節點大小

用 `ablation-fixed` 從完整 Covertype 不放回取樣，預設大小為 5k～100k（每 5k 一點）、200k、300k、400k、500k。所有方法使用原實驗 3 的 seed 42 取樣順序。較小節點取同一份取樣清單的前綴，所以較大節點等於較小節點再從尚未抽到的樣本續抽。共跑 30 輪。每一輪以 seed 42 從 54 個特徵抽一組 7 個候選特徵，該輪所有大小與八種方法共用這組特徵，下一輪再重抽。每個大小在每一輪先暖機五次，再量一次 split。

候選特徵每輪重抽，因為 CudaTree 原生 split 的耗時會隨候選特徵的不同值數量改變，整批只用一組特徵會讓結果偏向那組特徵。同一輪共用特徵讓不同大小可以直接比較。舊版固定特徵或每次獨立重抽的輸出目錄不能續用，腳本會拒絕，請改用新目錄。

```bash
# 跑參考圖的完整節點大小
bash experiments/data_level/run_team_experiments.sh ablation-fixed "$arch" results/data_level/team-ablation-fixed

# 只跑指定的大小
bash experiments/data_level/run_team_experiments.sh ablation-fixed "$arch" results/data_level/team-ablation-fixed-large 400000 500000
```

固定大小版沿用八種方法和相同的計時界線。每輪先把該節點的候選特徵索引排好並放到 GPU，再量原生 CudaTree DFS 及六種 GPU 直連 data-level。原生 ranger 仍用 CPU 上的同一批樣本。這個模式只量人工取出的節點，沒有完整建樹耗時。

| `ablation-fixed-nodes/` 內的檔案 | 內容 |
|---|---|
| `speedup.png` | 各大小相對原生 ranger 的加速倍數 |
| `latency.png` | 八種方法在各大小的 split 耗時 |
| `comparison.csv` | 各大小的量測次數、延遲及速度比 |
| `nodes.csv` | 每輪每個大小的八種方法耗時，`candidate_features` 欄記錄該次的候選特徵 |
| `manifest.json` | 裝置、大小、輪數、特徵抽法與輸出雜湊 |

### 只人工補量 400k 和 500k

```bash
bash experiments/data_level/run_team_experiments.sh ablation-mixed "$arch" results/data_level/team-ablation-mixed
```

指令先量 100 棵樹的實際 DFS 節點，再只人工量 400k 和 500k，各跑 30 輪，特徵抽法同上。合併圖在 `ablation-mixed/speedup.png` 和 `ablation-mixed/latency.png`。折線表示實際節點，空心菱形表示兩個人工測點。速度比以同一組節點的原生 ranger 為基準。`ablation-mixed/comparison.csv` 的 `source` 欄標示資料來源。

<a id="publish-results"></a>

## 回傳與發布結果

組員跑完後，回傳 `threshold/` 的五張 PNG、`comparison.csv`、`manifest.json`，以及 `ablation-real-nodes/` 的 `speedup.png`、`latency.png`、`comparison.csv`、`nodes.csv`、`manifest.json`。

更新 GitHub 上的圖集時，將選定的 PNG 放到 `experiments/data_level/figures/`，對應的 CSV 和 `manifest.json` 放到 `experiments/data_level/summaries/`。核對圖表和數據來自同一輪，並在同一筆 commit 更新它們、[圖集 README](experiments/data_level/README.md) 和 [圖片索引](experiments/data_level/summaries/image-inventory.md)／[JSON 索引](experiments/data_level/summaries/image-inventory.json)。如果只有重跑本機腳本，GitHub 圖集會繼續顯示上次發布的結果。

正式 threshold 會有 76 次森林訓練。先跑 smoke，再安排不與其他 GPU 工作重疊的時段。

以 RTX 2080 Ti 的既有紀錄估算，`threshold` 約需 1 小時 40–50 分鐘，第一次編譯另計約 4–8 分鐘。CudaTree＋原始 data-level 目前有 smoke 實測，正式 15 個門檻的時間仍是估計。第一次安裝環境與下載資料的時間取決於網路。
