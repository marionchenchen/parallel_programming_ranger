# Parallel Programming Ranger

以 [ranger](https://github.com/imbs-hl/ranger)（commit `dafa5db`）為基礎，用 CUDA 平行化 Random Forest 訓練。`main` 整合三種 GPU 策略：

| 策略 | 平行化方式 | 程式 |
|---|---|---|
| **Data-level** | 一次處理一個節點，多個 CUDA blocks 合作搜尋同一個節點的切分點 | [`cpp_version/data_level/`](cpp_version/data_level/README.md) |
| **Node-level** | 同一層待切分的節點收成一個 batch，一個 CUDA block 處理一個節點 | [`cpp_version/node_level/`](cpp_version/node_level/README.md) |
| **Hybrid** | 樣本數 > T 的節點走 data-level，其餘走 node-level | [`cpp_version/hybrid/`](cpp_version/hybrid/) |

三種策略在相同的資料、seed 和 `mtry` 下，建出的森林與原版 ranger **逐位元組相同**。實驗腳本每次執行都會比對，不一致就停止。

## 快速開始

需要 Linux 或 WSL、Conda、支援 CUDA 12 的 NVIDIA GPU、網路，以及約 15 GB 硬碟空間。從 repository 根目錄執行：

```bash
git clone -b main https://github.com/marionchenchen/parallel_programming_ranger.git
cd parallel_programming_ranger
conda env create -f environment.yml      # 只需一次，所有實驗共用 pp-all

./run_all_exps.sh all smoke              # 先用小設定確認整條流程能跑，RTX 3060 筆電上約 15 分鐘
./run_all_exps.sh                        # 正式實驗，跑出報告所有圖表的數據
```

腳本會啟用環境、先下載並準備好所有資料，再依 GPU 架構編譯，依序跑 hybrid、node-level、data-level，最後列出每組的 OK／FAILED，並把 CSV、圖和設定打包成 `results/exps-full-<時間>.tar.gz`。要交換數據時傳這個檔案即可。

- **時間：** 全部約 4–5 小時。hybrid 在 RTX 5070 Ti 上約 2 小時，node-level 在 RTX 3090 Ti 上約 18 分鐘，data-level 在 RTX 2080 Ti 上約 2 小時。量測時請保持 CPU 和 GPU 閒置。
- **遠端執行：** 連線可能中斷時，用 `nohup ./run_all_exps.sh >/dev/null 2>&1 &`，進度看 `logs/` 裡最新的檔案。
- **中斷或失敗：** 一組失敗不影響其他組。重跑同一個指令，hybrid 和 data-level 會續跑，node-level 會重新開始。
- **多張 GPU：** 用 `RANGER_GPU_INDEX=N` 選卡，預設 0。

| 指令 | 內容 | 輸出 |
|---|---|---|
| `./run_all_exps.sh hybrid` | Covertype 上掃描門檻 T；四個資料集上比較 ranger、CudaTree、hybrid、只用 data-level、只用 node-level | `results/hybrid/full-local/` |
| `./run_all_exps.sh node` | 1k–500k 總時間、逐階段優化、節點大小 × 層寬、逐層分解 | `results/node_level-local/` |
| `./run_all_exps.sh data` | 15 個門檻的森林訓練時間、門檻以上的 split 時間、四項優化的消融 | `results/data_level/team-covertype-local/` |
| `./run_all_exps.sh scaling` | 選用，報告沒有使用：資料量、hybrid 各部分的貢獻、CPU 執行緒數（需先跑 `hybrid`） | `results/hybrid/scaling/` |
| `./run_all_exps.sh collect` | 不跑實驗，只把現有結果重新打包 | `results/exps-full-<時間>.tar.gz` |

每個指令後面加 `smoke` 就用小設定跑，結果放在名稱含 `smoke` 的資料夾，數字不可用於報告。

報告使用的原始數據（RTX 5070 Ti、Threadripper 9960X）已收錄在下列位置，重跑實驗不會動到它們。`report/make_figures.py` 直接從這些檔案畫出報告的圖表。

| 數據 | 位置 |
|---|---|
| Hybrid、CudaTree 與單一策略 | `results/hybrid/full/`，`raw.csv` 是每次執行的時間 |
| 原版 ranger 用 24 個執行緒 | `results/hybrid/ranger_24_threads.csv`，由 `experiments/hybrid/ranger_threads.py` 產生 |
| Node-level | `results/node_level/` |
| Data-level 森林與門檻以上的 split | `results/data_level/team-covertype/threshold/` |
| Data-level 消融（30 輪，每輪重抽候選特徵） | `results/data_level/team-covertype/ablation-fixed-nodes/` |

`team-covertype/` 裡的 `ablation/`、`ablation-data-level/`、`ablation-cudatree/` 是較早的 3 輪版本，整批只用一組候選特徵，報告沒有使用。`results/figures/data_level/03_ablation_*.png` 是這個版本的圖。

各組的細節：[node-level 實驗](cpp_version/node_level/EXPERIMENTS.md)、[data-level 實驗](experiment.md)、[data-level 圖集](experiments/data_level/README.md)。其他 `results/` 不進版控，只收錄上述數據與 `results/figures/`。

## 直接使用 `ranger`

```bash
conda activate pp-all
cmake -S cpp_version -B build-hybrid -DCMAKE_BUILD_TYPE=Release -DRANGER_NODE_LEVEL_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CONDA_PREFIX/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-hybrid -j4

data=data_prepare/data/prepared/train_50000.csv
common=(--file $data --depvarname label --ntree 100 --mtry 8 --minbucket 1 --nthreads 1 --seed 42 --write)
gpu=(--split-backend node-v2 --split-prepare gpusort --split-partition device)
mkdir -p out

build-hybrid/ranger "${common[@]}" --outprefix out/native                                   # 原版 ranger
cpp_version/node_level/gpu.sh build-hybrid/ranger "${common[@]}" "${gpu[@]}" --outprefix out/node
cpp_version/node_level/gpu.sh build-hybrid/ranger "${common[@]}" "${gpu[@]}" \
  --split-hybrid-threshold 32768 --split-partition-threshold 2048 --outprefix out/hybrid

cmp out/native.forest out/node.forest && cmp out/native.forest out/hybrid.forest && echo identical
```

`CMAKE_CUDA_ARCHITECTURES` 換成你的 GPU（`nvidia-smi --query-gpu=compute_cap --format=csv`，去掉小數點）。

| Hybrid 選項 | 意思 |
|---|---|
| `--split-hybrid-threshold T` | 樣本數 > T 的節點用 data-level 搜尋 |
| `--split-hybrid-engine api` | 預設。大節點逐一呼叫 `pp::CudaSplitter`（data-level 的四項優化版） |
| `--split-hybrid-engine chunked` | 大節點用 node-level 內建的多 block 掃描，整層一起處理 |
| `--split-partition-threshold P` | 樣本數 > P 的節點用多個 blocks 做分割 |

Data-level 單獨使用時有自己的建置與入口（`pp_ranger_cli`、`train.py`），見 [data-level 說明](cpp_version/data_level/README.md)。

## 測試

```bash
conda activate pp-all
./run_tests.sh        # 建置並執行 CPU、GPU、data-level、node-level 與 hybrid 的正確性測試
```

## 目錄

```text
cpp_version/node_level/      node-level 後端
cpp_version/data_level/      data-level 後端、單元測試與訓練入口
cpp_version/hybrid/          hybrid 後端，呼叫上面兩者
src/                         ranger 核心，含 node-level／hybrid 的修改（標註 //node-level function、//hybrid function）
experiments/data_level/      data-level 實驗程式與已發布的數據
experiments/hybrid/          hybrid 實驗程式
data_prepare/                資料下載與轉換
third_party/ranger/          未修改的 ranger 核心，data-level 的 hooks 以此為基底
third_party/CudaTree/        對照組 CudaTree 的原始碼
third_party/cudatree_py3/    node-level 分支使用的 CudaTree Python 3 移植版
docs/                        proposal、參考論文與筆記
report/                      期末報告（LaTeX）；`report/build.sh` 產生 main.pdf
```

原版 ranger 的說明見 [README.ranger.md](README.ranger.md)。
