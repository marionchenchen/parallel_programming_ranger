# Parallel Programming Ranger

以 [ranger](https://github.com/imbs-hl/ranger)（commit `dafa5db`）為基礎，用 CUDA 平行化 Random Forest 訓練。`main` 整合三種 GPU 策略：

| 策略 | 平行化方式 | 程式 |
|---|---|---|
| **Data-level** | 一次處理一個節點，多個 CUDA blocks 合作搜尋同一個節點的切分點 | [`cpp_version/data_level/`](cpp_version/data_level/README.md) |
| **Node-level** | 同一層待切分的節點收成一個 batch，一個 CUDA block 處理一個節點 | [`cpp_version/node_level/`](cpp_version/node_level/README.md) |
| **Hybrid** | 樣本數 > T 的節點走 data-level，其餘走 node-level | [`cpp_version/hybrid/`](cpp_version/hybrid/) |

三種策略在相同的資料、seed 和 `mtry` 下，建出的森林與原版 ranger **逐位元組相同**。實驗腳本每次執行都會比對，不一致就停止。

## 快速開始

需要 Linux 或 WSL、Conda，以及支援 CUDA 12 的 NVIDIA GPU。所有指令從 repository 根目錄執行。

```bash
conda env create -f environment.yml

./run_all_exps.sh all smoke      # 先用小設定確認每組實驗都能跑
./run_all_exps.sh all            # 正式實驗
./run_all_exps.sh hybrid         # 只跑一組：hybrid、node、scaling 或 data
```

腳本會自動啟用 `pp-all` 環境、下載並準備資料、依 GPU 架構編譯，最後列出每組的 OK／FAILED。多張 GPU 時用 `RANGER_GPU_INDEX=N` 選卡，預設 0。量測時請保持 CPU 和 GPU 閒置。

| 實驗 | 內容 | 輸出 |
|---|---|---|
| `hybrid` | Covertype 上掃描門檻 T；四個資料集上比較 ranger、CudaTree、hybrid，以及只用 data-level、只用 node-level（只用 data-level 很慢，全部約需數小時） | `results/hybrid/{smoke,full}/`；重跑時寫到 `full-local/` |
| `scaling` | 資料量、hybrid 各部分的貢獻、CPU 執行緒數，以及所有方法跑同一個檔案（需先跑 `hybrid`） | `results/hybrid/scaling/` |
| `node` | 1k–500k 總時間、逐階段優化、節點大小 × 層寬、逐層分解 | `results/node_level/` |
| `data` | 15 個門檻的森林訓練時間、門檻以上的 split 時間、四項優化的消融 | `results/data_level/{team-smoke,team-covertype}/` |

`results/hybrid/full/` 是報告使用的數據（RTX 5070 Ti、Threadripper 9960X）：`raw.csv` 是每次執行的時間，其餘是整理後的表。`results/hybrid/ranger_24_threads.csv` 是原版 ranger 用 24 個執行緒的時間，由 `experiments/hybrid/ranger_threads.py` 產生。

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
