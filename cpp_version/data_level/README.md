# Random Forest：CUDA Data-level parallelism

> 在 `main` 上所有實驗共用一個環境：`conda env create -f environment.yml`，再執行 `./run_all_exps.sh data`（見 [experiment.md](../../experiment.md)）。以下的 `PPfinal` 與獨立的 CudaTree 環境是在 `data-level` branch 開發時的設定，保留作為紀錄。

本專案實作 proposal 的 data-level backend，並接入 本 repository 的 ranger 的 C++ classification core。
CPU 管理決策樹、bootstrap、候選 features、節點分割與 OOB 預測；GPU 計算單一節點的最佳 Gini split。

## 日常操作：四個入口

以下指令從共用 repository 根目錄執行。支援 Linux x86_64／WSL，GPU driver 由主機提供。
訓練入口固定使用 CUDA data-level backend；單節點實驗同時執行 ranger 原生 CPU 與 CUDA，並驗證 split 一致性。

```bash
# 1. 建立環境（首次執行），之後只需 activate
conda env create -f cpp_version/data_level/environment.yml
conda activate PPfinal

# 2. 一個 CMake 指令完成設定與編譯
(cd cpp_version/data_level && cmake --workflow --preset pp)

# 3. 訓練指定資料集
python cpp_version/data_level/scripts/train.py --dataset covertype

# 4. 驗證單一 node 的 ranger／CUDA split 是否一致（3,000 筆）
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --sizes 3000 --repeats 31 --warmup 5
```

同一個 Conda 環境包含編譯工具、CUDA 與 `matplotlib-base`（使用無視窗 Agg backend 輸出 PNG）。

`--dataset` 可選 `covertype`、`cifar100`、`poker`、`pamap2`、`intrusion`。
首次使用若缺少指定大小的 CSV，會自動下載並準備該資料集，需要網路；既有 CSV 會核對 SHA256。

訓練預設使用完整資料（`--rows 0`）、100 trees、不限制深度（`--depth 0`），不設執行逾時（`--timeout 0`）。
Covertype 為 **581,012 筆、54 features、7 類，mtry 7**，準備 CSV 時保留全部原始資料與順序；訓練時再依 bootstrap 設定抽樣。
bootstrap 預設開啟，每棵樹從 N 筆資料中有放回抽樣 N 次，可能重複抽到同一筆，並計算 OOB error。
若要每棵樹使用全部樣本各一次並略過 OOB，加 `--no-bootstrap`。
訓練預設使用 seed 42、DFS、1 個 CPU worker、minbucket 1、最小節點大小 1、`mtry=floor(sqrt(features))`。
用 `--threads N` 設定 CPU tree workers；`--node-threshold T` 讓大於 T 的節點用 CUDA，其他節點用 ranger。
驗證改用下方的單節點實驗：固定 sample IDs 與候選 features，比對 ranger 原生 CPU 與 CUDA 的最佳 split，
不建立森林。每次暖機及正式量測都檢查分割結果，並輸出 `splits.csv`。
GPU 不可用、執行失敗或 split 不一致時回傳非零退出碼，不會視為 skip 或改用 CPU。

```bash
python cpp_version/data_level/scripts/train.py --dataset covertype --rows 512 --trees 10 --depth 5 --seed 17 --bootstrap
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --sizes 2048 --repeats 31 --warmup 5
python cpp_version/data_level/scripts/train.py --data /path/to/custom.csv --mtry 7
python cpp_version/data_level/scripts/train.py --dataset covertype --threads 8 --node-threshold 30000
```

`--data` 使用整份自訂 CSV，忽略 `--rows`；必須有唯一的 `label` 欄、有限數值 features、LF header。
以 `--rows N` 指定較小資料量時，使用保留各類別的抽樣，不代表原始分布。
訓練輸出預設放在 `results/data_level/train/<dataset>_<timestamp>/`，
包含模型、stdout 和 JSON 執行紀錄。bootstrap 開啟時才驗證 OOB；關閉時 JSON 記為 `null`，
底層 ranger 即使寫出 `.confusion` 也只是未計算 OOB 的佔位輸出，不能用來報告 accuracy。
可用 `--output` 指定尚不存在的目錄，避免覆寫既有結果。
完整參數見 `python cpp_version/data_level/scripts/train.py --help`、`python experiments/data_level/node_split/benchmark_node.py --help`。

訓練會即時顯示資料載入、開始／完成第幾棵樹、已完成樹數百分比、經過時間及估計剩餘時間。
同一棵樹內約每 2 秒在進入下一個 split search 時，更新目前樹的分割搜尋次數及當前節點樣本數。
單一 GPU split 尚未返回時不會更新；節點總數事先未知，因此百分比只按完成的樹數計算，ETA 也只是估計。
終端輸出同步保存到 `.stdout`，不用等訓練結束才查看。更新程式後需先跑一次
`(cd cpp_version/data_level && cmake --workflow --preset pp)`，再用原本的訓練指令；已經開始的訓練不會套用新顯示。

`cpp_version/data_level/CMakePresets.json` 的 `pp` workflow 建置訓練與單節點 benchmark 程式，使用目前啟用的 Conda 工具鏈、Release、4 個編譯工作，
產物位於 `build/data-level/`。目前 CUDA architecture 設為 `86`（RTX 3060 Laptop）；其他 GPU 請調整 preset 的
`CMAKE_CUDA_ARCHITECTURES`。既有 CPU／oracle 實驗程式保留供研究使用，不屬於上述日常操作流程。

訓練參數依據 [論文 §4.1](https://citeseerx.ist.psu.edu/document?doi=32956f2c552756488c9aabd3375c2cc3b82ec469&repid=rep1&type=pdf)：100 棵完整生長的樹、每節點約 √features 個候選特徵。
本專案的 Python 訓練與單節點入口使用 `floor(sqrt(features))`，Covertype 的 54 features 對應 `mtry=7`。
第三方 CudaTree 原始碼使用 `ceil(sqrt(n_features))`；本專案比較入口會明確指定 mtry，以固定比較條件。
本專案目前預設開啟 bootstrap；作者 `third_party/CudaTree/benchmark/benchmark_all.py` 使用 `bootstrap=False`，
若要對齊該抽樣設定，請加 `--no-bootstrap`。論文 §4.1 未明列此開關。
seed 42 是本專案的可重現性設定，未宣稱與作者相同。
論文表中的 Covertype 為 57 features，但官方資料只有 54，本專案不補造欄位。
這是對齊可確認的資料規模與訓練參數；本專案仍使用 ranger＋純 data-level CUDA，論文 Table 2 使用 hybrid GPU 方法，
硬體、精度與前處理也可能不同，因此不宣稱完整重現論文或應得到相同時間。

## 執行 ranger baseline

完成上述環境與編譯後，直接使用同一個 `pp_ranger_cli`，指定 `PP_RF_BACKEND=ranger`，
即可使用 ranger 原本的 CPU split search。此指令不需要 GPU，也不使用自訂 CPU reference splitter。

若尚未準備 Covertype CSV，先執行一次（已跑過預設 GPU 訓練者可略過）：

```bash
python data_prepare/prepare_benchmark_datasets.py --datasets covertype --sizes 0
```

以下 baseline 對應 `python cpp_version/data_level/scripts/train.py --dataset covertype` 的預設設定：
同一份 581,012 筆 CSV、100 trees、mtry 7、seed 42、不限制深度、minbucket 1、最小節點大小 1、
DFS、單一 CPU worker、開啟 bootstrap，每棵樹有放回抽樣 N 次並計算 OOB。

```bash
baseline_dir="results/data_level/baseline/covertype_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$baseline_dir"
PP_RF_BACKEND=ranger PP_RF_TRAVERSAL=dfs PP_RF_PROFILE=0 \
  build/data-level/pp_ranger_cli \
  --file data/table1/covertype/rows_581012.csv --depvarname label \
  --ntree 100 --mtry 7 --nthreads 1 --seed 42 \
  --minbucket 1 --targetpartitionsize 1 --maxdepth 0 \
  --fraction 1 --write --outprefix "$baseline_dir/ranger"
```

模型為輸出目錄內的 `ranger.forest`；`ranger.confusion` 包含 OOB error 與 confusion matrix。
若對照 GPU 的 `--no-bootstrap` 設定，baseline 也需加 `--noreplace --skipoob`，保留 `--fraction 1`；此時不解讀 OOB 輸出。
終端的 `PP_METRICS` 提供 `grow_ms` 與 `total_ms`。
切換資料集時，修改 `--file` 並將 `--mtry` 設為 `floor(sqrt(features))`，或與 GPU 指令的 `--mtry` 保持一致。
比較效能時，兩邊必須固定資料、訓練參數、traversal 及 `--write`，分別使用
`ranger grow_ms / CUDA grow_ms` 或 `ranger total_ms / CUDA total_ms` 計算 speedup。

## 依節點樣本數切換 CPU／GPU

設定 `PP_RF_BACKEND=cuda` 並搭配 `PP_RF_CUDA_THRESHOLD=T`，當目前節點的
sample ID 數量 **大於 T** 時使用本專案的 CUDA data-level splitter；否則直接
保留 ranger 原生 SmallQ／LargeQ split search。樣本數包含 bootstrap 重複項目。
預設 `T=0` 保持原先全部 eligible split 使用 CUDA 的行為。CLI 可用
`--nthreads N`，Python 入口可用 `--threads N` 設定 CPU workers。
各 worker 建立不同的樹，原生 ranger 小節點可以並行處理；大節點的 GPU split
以 mutex 保護共用工作緩衝區，一次處理一個 node，唯讀資料只上傳並保留一份。
因此這版支援多 CPU workers 呼叫 data-level；GPU 端尚未以多 streams 同時計算多個 node。
`CudaSplitter::split()`、`class_counts()` 及計時快照都可供並行呼叫。
`gpu_queue_wait_ms` 是所有 worker 等待 GPU 鎖的時間總和，不等於 GPU 執行時間。

實驗入口與結果位於
`experiments/data_level/threshold/benchmark_data_level_threshold.py` 及
`experiments/data_level/cudatree/results/data_level/data_level_threshold_worker1/`。
固定完整 Covertype、100 trees、mtry=floor√54=7、seed 42、bootstrap、DFS、
CPU worker=1，比較純 ranger 與 10k／20k／30k 門檻，各跑 3 輪取平均。
主要時間使用 `grow_ms`，不含 CSV 讀取、全域前處理、初次 GPU upload、OOB 或模型輸出。
每組結果還會記錄兩條路徑的搜尋次數及實際節點大小邊界，並核對完整森林 hash 一致。

Covertype 的 15 個門檻、四項優化與 CudaTree 純 GPU 重跑，見[實驗圖表與數據](../../experiments/data_level/README.md#gallery-1)。

<a id="hybrid-split-api"></a>

## 在自己的 hybrid 中呼叫四項優化的單節點 split

自訂 C++ hybrid 可直接連結 `pp_split`，呼叫 [`pp::CudaSplitter::split()`](include/pp/split.hpp)。用完整資料建立一次 splitter，讓後續節點重用 GPU 上的資料。由呼叫端決定哪些節點走 CUDA，例如樣本數大於門檻才呼叫 `split()`，其餘走自己的 CPU splitter。Bootstrap、候選特徵抽樣、建立子節點和 OOB 都由呼叫端管理。

### 建置與連結

在自己的專案中放入以下 `CMakeLists.txt`。建置時開啟 `PP_CUDA_SERIAL_FOUR_OPT`，選用 Covertype 門檻實驗使用的逐特徵四項優化版。

```cmake
cmake_minimum_required(VERSION 3.25)
project(hybrid_split_example LANGUAGES CXX)

add_subdirectory("${RANGER_REPO}/cpp_version/data_level" data-level EXCLUDE_FROM_ALL)
add_executable(hybrid_split main.cpp)
target_compile_features(hybrid_split PRIVATE cxx_std_17)
target_link_libraries(hybrid_split PRIVATE pp_split)
```

在同一個目錄存放下方的 `main.cpp`，再執行以下指令。把 `RANGER_REPO` 換成 checkout 根目錄的絕對路徑，並依 GPU 調整架構，例如 RTX 2080 Ti 用 `75`、RTX 3060 Laptop 用 `86`。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DRANGER_REPO=/path/to/parallel_programming_ranger \
  -DPP_ENABLE_CUDA=ON -DPP_CUDA_SERIAL_FOUR_OPT=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build --target hybrid_split
./build/hybrid_split
```

### 呼叫與使用結果

```cpp
#include <pp/split.hpp>
#include <iostream>
#include <vector>

int main() {
  const pp::Dataset dataset{4, 1, 2, {0.0, 1.0, 10.0, 11.0}, {0, 0, 1, 1}};
  pp::CudaSplitter splitter(dataset);

  // 此處代表 hybrid 已決定讓當前節點走 CUDA。
  const pp::Node node{{0, 0, 2, 3}, {0}, 1};
  const pp::Split best = splitter.split(node);
  if (!best.valid) {
    std::cout << "No valid split\n";
    return 1;
  }

  std::vector<pp::Index> left, right;
  for (pp::Index id : node.samples) {
    const double value = dataset.x[best.feature * dataset.rows + id];
    (value <= best.threshold ? left : right).push_back(id);
  }
  std::cout << "feature=" << best.feature << ", threshold=" << best.threshold
            << ", left_size=" << left.size() << ", right_size=" << right.size() << '\n';
}
```

範例輸出 `feature=0, threshold=5, left_size=2, right_size=2`。左子節點保留兩次出現的樣本 ID `0`。

- `Dataset` 接受有限的有序數值特徵。以 column-major 儲存 `double`，即 `x[feature * rows + sample]`。每列有一個類別 ID，從 `0` 編到 `classes - 1`。
- `Node` 接受 0-based 樣本 ID 和候選特徵 ID。保留放回抽樣造成的重複樣本。候選特徵順序用於同分判定。`min_leaf` 是每個子節點至少要有的樣本數，最小為 `1`。
- `Split.valid` 為真時，`feature` 是原始資料的特徵 ID，`threshold` 是特徵值的切分點，`left_size` 是左側樣本數，包含重複項。左側條件為 `value <= threshold`。`score` 是用於最大化的 ranger Gini 分數 `sum(L_c²)/n_left + sum(R_c²)/n_right`。沒有符合限制的切分時，呼叫端依自己的停止規則處理。

`split()` 每次接收 CPU 上的節點樣本 ID。若已有 GPU 緩衝區，可參考 [CudaTree GPU 直連版](../../experiments/data_level/cudatree/README.md) 與 [bridge 呼叫範例](../../experiments/data_level/cudatree/data_level_bridge.py)。
該版本需另開 `PP_BUILD_CUDATREE_BRIDGE=ON`。呼叫 `split_device()` 時，傳入同一 CUDA context 上的節點 ID 指標和節點大小。`wide_ids` 為真時 ID 是 `uint32_t`，為假時是 `uint16_t`。GPU 候選特徵使用 `uint16_t`，並傳入順序一致的 CPU 候選特徵清單。
回傳的 `DeviceSplit` 包含 `Split` 與左右子節點各自加權後的 Gini impurity。目前此路徑使用 `min_leaf=1`，節點樣本數須小於等於資料總列數。

## 單節點：ranger 原生 CPU 與 CUDA data-level

只量測同一個節點尋找最佳 Gini split 的時間，不建立整棵樹或森林。
以下只執行一輪實驗：每個大小暖機 5 次，再正式量測 31 次，同時繪製平均數與中位數的比較。

```bash
(cd cpp_version/data_level && cmake --workflow --preset pp)

# 一輪實驗，測量 40 個節點大小
benchmark_dir="results/data_level/node_benchmark/covertype_$(date +%Y%m%d_%H%M%S)"
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --dense \
  --repeats 31 --warmup 5 --output "$benchmark_dir"

# 直接用這一輪的資料畫圖，輸出到專案根目錄 results/data_level/figures/
python experiments/data_level/node_split/plot_node_benchmark.py "$benchmark_dir"
```

**CPU 基準現在是單執行緒 ranger 原生 `TreeClassification::findBestSplit()`，不是 `split_cpu.cpp`。**
原生函式會依節點樣本數與資料的 unique values 選擇正常的 SmallQ／LargeQ 路徑。
`experiments/data_level/node_split/ranger_node.cpp` 只建立資料、樹的內部狀態與測量接口，不重寫 split search。
建置時 `cpp_version/data_level/scripts/prepare_ranger_benchmark.py` 將原始 Data／Tree／TreeClassification／utility 核心和標頭
複製到 `build/data-level/ranger_node_native/`，僅在複製的標頭加入 friend 宣告供測試接口存取。
此獨立核心沒有訓練用的 CUDA adapter hooks，原始 本 repository 的 ranger 保持原狀。

兩邊使用同一份完整 Covertype、相同節點 sample IDs 與相同候選 features；Python 入口預設 `mtry=7`。
若直接呼叫底層 C++ `split_benchmark`，其固定預設仍是 8，應傳入 `--mtry 7` 以對齊 Python 入口。
各大小使用固定 seed 的巢狀隨機樣本，不放回抽樣；這是人工組成的節點，並非實際樹上某個深度的節點。
候選 feature IDs 保存在 log，`--seed` 可以換一組抽樣與 features。
上述指令對每個大小暖機 5 次、正式量測 31 次，CPU／GPU 的先後順序交替。
31 次都使用同一個節點，不是建立 31 個節點或 31 棵樹；暖機不納入統計。
每次都核對 ranger／CUDA 的最佳 feature、threshold、score 與左子節點大小，不一致或 GPU 不可用即失敗。

計時邊界：

- `ranger_ms`：原生 `findBestSplit()` 的 host wall time，包含原本的 class counts 和 SmallQ／LargeQ 搜尋。
- `cuda_ms`：完整 CUDA `split()` 的 host wall time，包含 sample-ID 上傳、排序、scan、kernels、同步及結果回傳。
- `ranger_prepare_ms`：整份 CPU 資料建立、原生 `Data::sort()` value-index 預處理與 counters 配置，獨立列出。
- `upload_ms`：整份 features／labels 的 GPU 常駐資料初始化與上傳，獨立列出。

ranger 的 sample IDs、候選 features 與節點範圍在計時前設定；搜尋後額外計算 partition size 的驗證也不計時。
兩邊的資料皆常駐且已暖機，初次預處理／upload 不算在 split 平均數與中位數內。
這與 ranger 訓練時重用全域 value-index 的做法一致；不是含初始化成本的完整森林效能比較。

上述 `--dense` 測量 128～581,012 筆共 40 個大小，3K 附近每 500 筆、10K～30K 每 2K 一點，
一輪合計 1,240 組 ranger／CUDA 正式量測。可用 `--sizes` 取代 `--dense` 自訂大小。
實驗輸出到 `$benchmark_dir`（`results/data_level/node_benchmark/covertype_<timestamp>/`）：

- `summary.csv`：`ranger_median_ms`、`cuda_median_ms`、各大小最小／最大時間與 `speedup = ranger median / CUDA median`。
- `runs.csv`：每次的 `ranger_ms` 與 `cuda_ms`，單位皆為 ms。
- `splits.csv`：每個大小的 ranger／CUDA 分割結果、驗證狀態與比對次數。
- `benchmark.log`、`manifest.json`：候選 features、參數、資料／執行檔／原生 ranger sources 的 SHA256 與完成狀態。

`speedup > 1` 表示 CUDA 較快。交會點依 CPU、GPU、候選 features、節點內容和負載而異，不預設固定在 3K。
量測期間應避免同時執行其他 GPU 訓練。自訂 CSV 可用 `--data`，並讓 `--sizes` 不超過總筆數。

繪圖程式在 `experiments/data_level/node_split/plot_node_benchmark.py`，使用 PPfinal Conda 環境內的 Matplotlib。
只輸出一張圖到專案根目錄 `results/data_level/figures/node_benchmark.png`，原始實驗資料留在 `results/data_level/`，不複製到 `results/data_level/figures/`。
可用 `--output results/data_level/figures/other_experiment` 指定其他目錄；同名輸出會更新。
`node_benchmark.png` 上排顯示中位數，下排顯示算術平均數；每排都包含全範圍耗時、
40K 以下的放大圖與相對 ranger 的加速比。
兩排的耗時陰影都表示原始時間的第 25～75 百分位，不是平均數的信賴區間。
中位數加速比為 `ranger median / CUDA median`，平均數加速比為 `ranger mean / CUDA mean`，
不會把每次的加速比取平均。單輪實驗沒有跨輪的加速比波動範圍。
平均數與中位數直接從實驗目錄的 `runs.csv` 計算；實驗 `summary.csv` 原有的 `speedup` 欄位代表中位數加速比。
繪圖程式只接受 manifest 標示為 `cpu_backend=ranger` 的實驗結果，並拒絕其他 CPU 基準。

本節的實驗、CSV 與圖表僅保留 ranger CPU 對 CUDA data-level 的比較。
cache／記憶體狀態與環境負載可能造成明顯時間波動，不能把圖中的單一交會點視為可靠的通用切換門檻。

比較優化前後的 CUDA data-level，可用 `experiments/data_level/node_split/compare_node_backends.py`，透過 `--original`、`--optimized`
指定兩份各自編譯的 `split_benchmark`，並指定相同的 `--data`、`--sizes`、`--mtry` 與新 `--output` 目錄。
預設 3 輪，每個大小暖機 5 次、量測 31 次；逐輪交替兩版順序，每版內交替 ranger／CUDA，且核對每次 split 與兩版最終結果。
輸出保留原始時間、版本與資料 SHA256、獨立初始化成本、`comparison.csv` 及 `comparison.png`。
主加速比使用兩版共同的 ranger 中位耗時除以各版 CUDA 中位耗時，CSV 另保留各版配對 ranger 的加速比。
圖中陰影是各輪使用共同 ranger 基準的中位加速比最小／最大值，並非信賴區間。

六版獨立消融實驗使用 `experiments/data_level/ablation/split_cuda_ablation.cu`：原始版、只開 workspace、只開 block scan、
只開 integer rank、只開 block histogram，以及四項全開。這些是獨立的實驗 targets，不替換正式訓練 backend。
在已啟用的 PPfinal 環境中執行：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-ablation -DPP_BUILD_ABLATION=ON)
cmake --build build/data-level-ablation --target node_ablation_build -j2
python experiments/data_level/ablation/benchmark_node_ablation.py
```

入口先驗證六版各自的完整 CUDA oracle，再使用完整 Covertype、mtry 7、seed 42，量測 5k～100k 每 5k 一點，
另加 200k／300k／400k／500k，共 24 個大小。每版每個大小暖機 5 次、正式量測 **1 次**，只跑一輪，不提供誤差範圍。
單項 rank 版保留原始 Thrust 排序與暫存配置方式，只換成 32-bit keys；縮小 radix bit 範圍需要同時啟用 workspace 與 rank。
結果預設保存到新的 `results/data_level/node_ablation_<timestamp>/`，包含獨立 flags／link 記錄、執行檔及原始碼快照、
oracle logs、逐點 split 驗證、初始化耗時、原始耗時、`comparison.csv`、`speedup.png` 與 `latency.png`。
加 `--rounds 3` 可重新跑三輪，每輪會重新安排六版執行順序；每個版本與大小的 CUDA 耗時取三輪算術平均，CSV 另列 sample SD。
六條加速比曲線共用同一大小的所有 ranger 量測之算術平均，再除以各版平均 CUDA 耗時；不將逐次加速比取平均。
CSV 也保留各版本配對的 ranger 平均耗時與加速比。初次 upload／rank 前處理仍獨立列出。

若已有六版三輪結果，可只補測「1＋2：workspace＋block scan」，並合併成七條曲線：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-ablation -DPP_BUILD_ABLATION=ON)
cmake --build build/data-level-ablation --target split_benchmark_ablation_workspace_blockscan split_tests_ablation_workspace_blockscan -j2
python experiments/data_level/ablation/extend_node_ablation.py --base results/data_level/原三輪結果 --output results/data_level/新增1加2結果
```

此入口只執行新增版本的 oracle 與三輪量測，核對相同資料、候選 features 與 split；原六版的耗時、標準差及 ranger 共同基準皆保留。
七版圖片會標示新舊量測來自不同 session；新增版本配對的 ranger 耗時亦另存於 CSV。

也可在七版結果上繼續補測三項組合，入口會自動追溯最初的 ranger 基準並保留既有曲線：

```bash
(cd cpp_version/data_level && cmake --preset pp -B ../../build/data-level-ablation -DPP_BUILD_ABLATION=ON)
cmake --build build/data-level-ablation --target node_ablation_build -j2
python experiments/data_level/ablation/extend_node_ablation.py --base results/data_level/七版結果 \
  --add workspace_blockscan_rank workspace_blockscan_histogram workspace_rank_histogram \
  --output results/data_level/十版結果
```

三個新增 target 的 flags 分別為 `1110`、`1101`、`1011`（依序為優化 1～4）。每輪輪替新增版本的執行順序，
仍採三輪、各大小每輪量測一次與五次暖機；CSV 保留平均值、sample SD 與個別配對的 ranger 耗時。

`extend_node_ablation.py` 另支援 `workspace_rank`（1＋3）、`workspace_histogram`（1＋4）。
中途中斷可使用相同參數加 `--resume`，只重跑不完整的版本／輪次；完整且通過驗證的量測會重用。
執行檔 SHA256、資料與設定必須一致；不完整嘗試會移到輸出目錄的 `interrupted_attempts/`。

`experiments/data_level/cudatree/benchmark_cudatree_node.py` 使用既有 CudaTree 環境，呼叫相容副本的原生 DFS `__gini`。
`experiments/data_level/node_split/export_node_selection.cpp` 重現 C++ benchmark 的 shuffle；相同 samples 與 features 經驗證後才量測。
CudaTree 保留 float32 與 `DIFF_THRESHOLD=1e-5`，用 CPU weighted-Gini oracle 驗證，容差為 `2e-6`；不宣稱 exact ranger split 一致。
量測包含 feature IDs 上傳、五個原生 DFS kernels、結果與 threshold IDs 回傳，預排序索引已常駐 GPU；node 索引準備與 CPU oracle 時間另列，均不計入 split latency。
兩組實驗皆完成並通過後，`experiments/data_level/cudatree/merge_cudatree_node.py --base <PP結果> --cudatree <CudaTree結果> --output <新目錄>`
才會加入 CudaTree 曲線；原 PP 數據與 ranger 基準保持不變，圖例僅標示 `CudaTree`。

正式 CUDA backend 現在在原四項優化上，加入同一 node 的候選 features 平行處理。
每個候選 feature 使用獨立 nonblocking CUDA stream、CUB 暫存區與排序／block scan buffers，
在 node counts 完成後啟動，全部完成後才做最終 reduction；同分仍依原 feature 順序決定。
node 呼叫仍由 mutex 序列化，沒有同時執行多個 nodes。暫存區保留各 feature 的最大使用量，
因此額外記憶體隨候選 features 數增加。profiling 模式會同步各階段，用於分解耗時；主實驗關閉 profiling。
原 `all` 實驗 target 保留先前逐 feature 的實作，新 target `all_feature_parallel` 使用正式 `cpp_version/data_level/src/split_cuda.cu`：

```bash
cmake --build build/data-level-ablation --target split_benchmark_ablation_all_feature_parallel split_tests_ablation_all_feature_parallel -j2
python experiments/data_level/ablation/extend_node_ablation.py --base results/data_level/node_ablation_20261211_3rounds_pairs13_14 \
  --add all_feature_parallel --output results/data_level/node_ablation_20261211_feature_parallel
python experiments/data_level/cudatree/merge_cudatree_node.py --base results/data_level/node_ablation_20261211_feature_parallel \
  --cudatree results/data_level/cudatree_node_20261211_retry2 --output results/data_level/node_ablation_20261211_feature_parallel_with_cudatree
```

新曲線採相同 24 個大小、三輪平均、每輪五次暖機及一次正式量測，沿用原 ranger 共同基準與舊曲線。
加速比圖使用線性 Y 軸，左圖每格 5×、右圖每格 10×。

GPU 準備版本 `GpuPreparedSplitter` 以原本四項全開、逐 feature 的算法為基礎，獨立於 features 平行版本：
GPU radix sort、相鄰值標記、prefix scan 與 scatter 建立 exact integer ranks／double dictionary；
樣本 IDs 在第一次 upload 時由 GPU 驗證，之後使用不可修改的 device node handle；
GPU stable partition 直接產生左右子 node，保留 bootstrap multiplicity 與順序。
GPU 準備版保留原本的 Gini 計算、double thresholds、feature／position 同分順序與四項優化。
目前 dictionary 為每個 feature 配置 rows 個 double slots，VRAM 使用量高於原本壓縮 dictionary；
資料 rows 及單一 node 樣本數目前限制為 `INT_MAX` 以配合 scan 長度。

```bash
cmake --build build/data-level-ablation --target split_tests_gpu_prepare gpu_prepared_node_tests gpu_prepare_benchmark pp_ranger_cli -j2
python experiments/data_level/preparation/benchmark_gpu_preparation.py --output results/data_level/新的GPU準備實驗目錄
```

實驗採原本 24 種 node 大小、每輪五次暖機及一次量測，跑三輪平均，同時重新量測原四項版本。
`speedup.png` 把「每次仍傳入 host IDs」的版本加入先前所有曲線，沿用原 ranger 基準與線性刻度；
`single_split.png` 分開顯示 host IDs 與 resident IDs，後者不含一次性的 upload／validation，該成本另存於 runs.csv。
`lifecycle.png` 比較父 node 準備、首次 H2D、parent search、partition、兩個 child searches 及 node buffer 配置／釋放；
此圖的兩版皆包含準備成本，且一次只處理一個 node。誤差棒為三輪 sample SD。
`initialization.png` 包含完整資料的 constructor validation、rank construction 與 upload；CSV 讀取、ranger 初始化與首次 CUDA context 建立不計入此圖。
`preparation_comparison.csv` 提供同 session 的平均耗時、標準差及相對原四項的加速比。

正式 ranger 可用 `PP_RF_BACKEND=cuda PP_RF_GPU_PREPARE=1` 啟用 GPU 準備版本。
每棵樹的第一個 GPU node 上傳 IDs，後續 node 以區間查找 GPU children，避免 CPU node IDs 複製與重複 H2D；
`PP_METRICS` 的 `gpu_node_uploads` 與 `gpu_node_cache_hits` 可確認常駐路徑。
為維持 ranger 的停止條件、OOB 與模型介面，CPU 仍保有並 partition 自己的樣本清單；
因此 lifecycle 圖代表 GPU node API 的流程成本，不代表整棵 ranger 的訓練加速比。
可用 `python cpp_version/data_level/tests/test_gpu_prepared_forest.py --binary build/data-level-ablation/pp_ranger_cli --output results/data_level/forest_gpu_prepare_check`
驗證 DFS／BFS、單／多 workers 及混合 CPU／GPU 路由的 exact forest 與 OOB。

原本逐 feature 的四項優化版可用 `PP_RF_BACKEND=cuda PP_RF_FOUR_OPT_NODE_CACHE=1` 啟用 GPU 節點快取。
此模式使用同一個四項優化 splitter 與原有的 rank 準備。每個 worker 重用兩個 GPU 樣本緩衝區，讓 GPU partition 把仍會走 GPU 的子節點留在對應區間。
CPU 仍執行 ranger 的原生節點分配。快取以單棵樹為有效範圍，保留 bootstrap 的重複樣本。
`PP_METRICS` 記錄實際上傳次數與 bytes、快取命中、GPU partition 時間，以及含 CPU adapter、IDs 上傳和 GPU partition 的完整四項優化路徑時間。

`PP_RF_SERIAL_NODE_CACHE=1` 可在 `PP_CUDA_SERIAL_NO_OPT` 和 `PP_CUDA_SERIAL_FOUR_OPT` 兩個建置中啟用同樣的節點快取。
四項優化或其 CudaTree bridge 可另用 `-DPP_CUDA_SERIAL_GPU_RANKS=ON` 將全資料的 exact rank 準備移到 GPU。
原始版直接對原始特徵值搜尋，GPU 準備的是節點樣本 ID。實驗設定見 [同機 GPU 準備量測](../../experiments/data_level/README.md#covertype-same-machine)。

```bash
cmake -S cpp_version/data_level -B build/data-level-four-node-cache -DCMAKE_BUILD_TYPE=Release \
  -DPP_CUDA_SERIAL_FOUR_OPT=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build/data-level-four-node-cache --target pp_ranger_cli
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 00000000:18:00.0 --query-gpu=uuid --format=csv,noheader)"
python cpp_version/data_level/tests/test_gpu_prepared_forest.py --four-opt-cache \
  --binary build/data-level-four-node-cache/pp_ranger_cli --output results/data_level/four-opt-node-cache-check
python experiments/data_level/threshold/compare_four_opt_node_cache.py \
  --binary build/data-level-four-node-cache/pp_ranger_cli --output results/data_level/four-opt-node-cache-rerun
```

另有三個針對 CPU 準備／H2D 的獨立實驗 backend，皆以原本四項全開、逐 feature 的算法為基礎，
放在 `experiments/data_level/preparation/split_cuda_transfer.cu`，不包含 GPU rank preparation、resident IDs 或 features 平行：

- `pinned`：重用 pinned host buffer，計入 CPU staging copy，使用 async H2D；同一 node 的計算仍等待 IDs，沒有宣稱與其他 node 重疊。
- `gpu_validation`：sample ID bounds checking 融入 GPU class histogram，gather 對錯誤 IDs 使用安全預設值；錯誤旗標與最佳 split 一起回傳，不增加驗證往返。
- `plan_cache`：相同 node 大小與 features 重用 CUB workspace query 結果；不同形狀仍重新查詢，輸入驗證、IDs 上傳與所有 GPU 計算照常執行。

```bash
cmake --build build/data-level-ablation --target split_benchmark_transfer_pinned split_tests_transfer_pinned split_thread_tests_transfer_pinned transfer_edge_tests_pinned \
  split_benchmark_transfer_gpu_validation split_tests_transfer_gpu_validation split_thread_tests_transfer_gpu_validation transfer_edge_tests_gpu_validation \
  split_benchmark_transfer_plan_cache split_tests_transfer_plan_cache split_thread_tests_transfer_plan_cache transfer_edge_tests_plan_cache split_benchmark_ablation_all -j2
python experiments/data_level/preparation/benchmark_transfer_preparation.py --output results/data_level/新的CPU準備H2D實驗目錄
```

入口先做三版各自的 exhaustive oracle、error recovery、terminal／empty-feature bounds checking、profile 與多執行緒測試，
再逐輪輪換原四項控制組與三個新版本的量測順序。使用原本 24 種大小、3 輪平均、每輪 5 次暖機與 1 次正式量測。
`fresh_comparison.csv` 使用同 session 原四項耗時計算額外加速比；`focused/` 提供四版圖表及 sample SD 誤差棒。
最外層 `speedup.png`／`comparison.csv` 則保留先前所有曲線，加入三個新版本，ranger 共用基準與線性刻度不變。
這個實驗每次仍從 CPU 傳入 IDs；初始資料 upload／rank construction 排除且另列，不把常駐 IDs 的不同計時範圍混入。
CUB plan cache 的穩態量測會命中相同形狀；首次查詢成本留在暖機中，不能把此收益直接套用至每次都是新形狀的建樹流程。

### 單一 node 的 split 驗證

上述 benchmark 已包含 split 驗證，不需要另外執行完整森林測試。
若只想驗證一個 3,000 筆的 node，將上方 `--dense` 改為 `--sizes 3000`：

```bash
verify_dir="results/data_level/node_validation/covertype_$(date +%Y%m%d_%H%M%S)"
python experiments/data_level/node_split/benchmark_node.py --dataset covertype --sizes 3000 \
  --repeats 31 --warmup 5 --output "$verify_dir"
```

兩邊使用相同的樣本、候選 features、Gini 規則及 min_leaf 1；比對項目如下：

| 項目 | 通過條件 |
|---|---|
| `valid` | 是否找到合法 split 必須一致 |
| `feature` | 選到的 feature ID 完全相同（從 0 起算） |
| `threshold` | 門檻完全相同 |
| `left_size`／`right_size` | 左右兩側的樣本數完全相同 |
| `score` | 兩邊皆為有限值，差異不超過 `1e-10 × max(1, abs(ranger_score))` |

每個 node 暖機 5 次、正式量測 31 次，共比對 36 組 split。驗證在計時區間外進行。
終端會顯示 `[Verify] n=3000 PASS ranger/CUDA split match`，完整數值在 `$verify_dir/splits.csv`，
整體驗證狀態與欄位定義也會記錄在 `manifest.json` 的 `split_validation`。
任一次結果不一致就停止並回傳非零退出碼，錯誤訊息會列出兩邊的 split。
如果兩邊都沒有合法切點，`valid=0` 也算一致，此時不解讀其餘 split 欄位。
這項驗證只涵蓋本次抽樣的節點與候選 features，不代表所有輸入或完整森林都已驗證。

## Git 收錄範圍

Git 保留原始碼、建置與環境設定、測試、proposal／參考資料，以及單節點繪圖入口 `experiments/data_level/node_split/plot_node_benchmark.py`。
`.gitignore` 忽略整個 `results/data_level/`、`results/data_level/figures/`，以及下載的 `data/`、`build/`、快取與個人設定。
原始實驗資料、模型、完整 logs 與自動產生的圖表保留在本機。
已整理的成果圖片、報告與小型摘要快照另收錄於 `experiments/data_level/figures/`、`experiments/data_level/summaries/`，
見[完整實驗圖集](../../experiments/data_level/README.md)。重跑或更新數據時，仍需先執行 benchmark，再畫圖。

繪圖程式讀取指定 `results/data_level/` 實驗目錄內的 `manifest.json` 與 `runs.csv`，計算平均數與中位數，再輸出圖表至 `results/data_level/figures/`。
不需要重新訓練；例如用既有結果重新畫圖：

```bash
python experiments/data_level/node_split/plot_node_benchmark.py "results/data_level/node_benchmark/你的實驗目錄名稱"
```

## 環境與編譯

支援 Linux／WSL，使用 Conda 隔離 C++ 與 CUDA 工具鏈。GPU driver 必須由主機提供；Conda 不會建立 GPU 或安裝主機 driver。

```bash
conda env create -f cpp_version/data_level/environment-linux-64.lock.yml
conda activate PPfinal
(cd cpp_version/data_level && cmake --workflow --preset pp)
```

- `cpp_version/data_level/environment.yml`：主要依賴與版本設定，日常建立環境使用此檔。
- `cpp_version/data_level/environment-linux-64.lock.yml`：固定所有套件的版本與 build string，供 Linux x86_64 重建相同環境。
- `cpp_version/data_level/CMakePresets.json`：唯一編譯入口；使用已啟用的 Conda 工具鏈、Release、4 個編譯工作，CUDA architecture 預設為 `86`。

其他 GPU 請調整 preset 的 `CMAKE_CUDA_ARCHITECTURES`；GPU driver 由主機提供。

## 程式結構

- `cpp_version/data_level/src/split_cuda.cu`：真正的 CUDA backend，沒有 CPU fallback。
- `cpp_version/data_level/src/split_cpu.cpp`：內部 reference splitter，供 adapter 相容性與回歸測試使用，不作為單節點效能基準。
- `cpp_version/data_level/tests/split_tests.cpp`：獨立暴力枚舉 oracle，每個候選 threshold 都從原始樣本重新計算左右類別數。
- `cpp_version/data_level/src/ranger_adapter.cpp`：將 ranger 的 sample IDs、候選 features 接到 splitter；features／labels 只在初始化上傳一次。
- `cpp_version/data_level/scripts/prepare_ranger.py`：只在 build directory 產生 ranger hooks，不修改參考原始碼；若 hook 位置改變會停止建置。
- `cpp_version/data_level/scripts/train.py`、`gpu_common.py`：訓練入口、參數、資料準備與即時 log。
- `data_prepare/prepare_benchmark_datasets.py`：下載資料與建立 CSV，供訓練及單節點實驗共用。
- `experiments/data_level/node_split/benchmark_node.py`、`experiments/data_level/node_split/split_benchmark.cpp`、`experiments/data_level/node_split/ranger_node.cpp`：單節點 ranger／CUDA 比較與驗證。
- `cpp_version/data_level/scripts/prepare_ranger_benchmark.py`：建立不含 CUDA adapter hooks 的 ranger benchmark 核心。
- `experiments/data_level/node_split/plot_node_benchmark.py`：讀取實驗資料，只輸出 `results/data_level/figures/node_benchmark.png`。
- `cpp_version/data_level/tests/`：split oracle、ranger 介面、資料準備、訓練入口與繪圖統計的回歸測試。
- `experiments/data_level/forest/run.py`：CMake 的完整森林回歸測試依賴，不屬於日常單節點實驗。
- 本 repo 的 `src/` 與 `cpp_version/`：實際參與編譯的 upstream 原始碼；`third_party/CudaTree/`、論文與 proposal 保留供核對設計及參數。

GPU 每次處理一個節點：

1. 上傳此節點 sample IDs，CUDA kernel 計算 class counts；bootstrap 重複 IDs 保留。
2. 逐一處理候選 feature；多個 blocks gather 同一節點的 32-bit feature ranks 與 labels。
3. 使用 CUB `DeviceRadixSort::SortPairs` 穩定排序，只處理該 feature 所需的 rank bits，統計每個 block 的 class counts，再對 class-major block counts 做 exclusive scan。
4. 每個 block 在 shared memory 做局部 class-count scan，結合 block 起始累積量，直接計算各合法位置的 Gini score；不再寫出完整 sample-level prefix matrix。
5. 自訂 shared-memory block reduction 選出各 block 的最佳值，再用 GPU reduction 選出整個節點的最佳值。
6. 只有最終結果回傳 CPU，由 ranger 建立子節點。

這是 data-level：多個 blocks 合作處理同一個 node，沒有 node batching。
初始化時在 CPU 為每個 feature 建立 exact、保序的 unique-value dictionary 與 32-bit ranks；相等值共用 rank，沒有近似分箱。
GPU 常駐資料為 ranks、原始 double dictionary 及 labels；threshold 使用目前 node 中實際相鄰的兩個 ranks 還原原始值，再套用原本的 midpoint／overflow 規則。
rank 前處理為每個 feature 做一次排序，成本為 `O(features × rows log rows)`，不在各 node 重複執行；高 cardinality 時 dictionary 仍可能接近原始 double 資料大小。
class counting 在 block 內先用 shared memory 累積，再對各非零 bin 合併至 global counters。最多 512 classes 時直接索引；更多 classes 使用 512 slots 的 shared hash table，每個 block 最多接收 256 筆 samples，保證表不會填滿。
Features 逐一處理，以重用 `O(ceil(node_samples / 256) × classes)` 的 block-count／offset scratch memory。
排序使用額外的 keys／labels buffers；排序、block-count scan 與最終 reduction 共用顯式配置的 CUB 暫存區。
工作 buffers 只在遇到更大需求時擴充，較小節點使用實際邏輯長度，不縮小或重新初始化既有 buffers。
block-count scan 使用 64-bit 中間累積量，並在每個 class 內扣除基準值；超過 CUB scan 的單次長度限制時，按完整 classes 分組。
block 內逐 class 處理，因此 shared-memory 需求不隨 class 數增長；class 數增加仍會增加計算量。
相同分數時依候選 feature 順序、再依 threshold 由小到大選擇，對齊 ranger。
CPU、GPU 均停用浮點 contraction，不使用 fast-math。

## 訓練

```bash
python cpp_version/data_level/scripts/train.py --dataset covertype
```

新入口會自動建立輸出目錄並固定 CUDA。若直接使用底層 `pp_ranger_cli`，`PP_RF_BACKEND` 可為：

| Backend | 說明 |
|---|---|
| `ranger`（預設） | ranger 原本的 split search，作為比較基準 |
| `cpu` | 新的 CPU reference splitter，只用來驗證規則與接入流程 |
| `cuda` | 真正的 CUDA splitter；GPU 不可用時直接失敗 |

`PP_RF_TRAVERSAL=dfs` 對應 proposal 的 depth-first data-level 策略；預設 `bfs` 保留 ranger 原有走訪順序。
DFS 比較基準也使用相同 DFS scheduler，避免走訪順序改變 random feature draws。
不能期待相同 seed 的 BFS 和 DFS 產生相同森林；正確性比較必須固定 traversal。

目前整合範圍：classification、有限的 ordered numeric features、unweighted Gini、多 CPU tree workers、預設 `minbucket=1`。
Covertype 的 binary indicators 當作 ordered 0/1 features；不是 unordered factor splitting。
不支援 missing values、regression、probability forests、ExtraTrees、Hellinger、regularization 或 corrected importance。
底層 splitter 支援任意正整數 `min_leaf`，但 ranger 整合目前限制 `minbucket=1`：此 checkout 的原版 SmallQ／LargeQ 路徑會在較小 bucket 不合法時跳過 class-count 累積，導致非預設 minbucket 的答案與完整計數 oracle 不一致。
本實作未複製該行為，也未修改 upstream baseline。
Dataset／node IDs 和 counts 使用 32-bit unsigned integers，過大輸入會拒絕。

CSV 必須使用 LF 行尾；此 ranger checkout 的 CSV header parser 不會移除 CRLF 的 `\r`。
提供的資料產生與下載腳本會輸出 LF。

## 效能量測的解讀

CLI 輸出 `PP_METRICS` JSON；訓練入口將 metrics、dataset／binary SHA256、模型 hash 與執行狀態保存到 `cuda.json`。單節點實驗另輸出前述 CSV 與 manifest。

- `grow_ms`：ranger `Forest::grow()`，包含節點建立、CPU partition、CUDA sorting、scans、kernel launches、每次 sample-ID 傳輸與同步。
- `total_ms`：包含初始化、資料載入、rank 前處理、GPU 初次 upload、ranger preprocessing、grow、OOB evaluation 與模型／confusion 輸出；開始於 CLI 參數解析之後。
- `rank_prepare_ms`：CPU 建立 exact ranks／dictionary 的時間；不包含在 `upload_ms` 或 `grow_ms`，森林 metrics 與單節點 `summary.csv` 皆另列此欄位。
- `upload_ms`：GPU resident arrays 與 count buffer 初始化，包含配置與 upload。
- `split_wall_ms`：splitter 的 host wall time；不是只測 kernel。

GPU context 的第一次初始化由 preflight 完成，包含在 `total_ms`，不包含在 `upload_ms`／`grow_ms`。
比較 total speedup 必須固定 `--write` 等輸出選項。
`total_ms` 與 `grow_ms` 必須各自用相同指標計算 `baseline / cuda`，不能混用。

若需要 stage breakdown，加 `--profile`（或 CLI 的 `PP_RF_PROFILE=1`），會記錄 sample-ID transfer、count、gather+sort、scan、score、reduction+result transfer 的 CUDA event 時間。
分塊版本的 `scan_ms` 包含 block histogram 與 block-count exclusive scan，`score_ms` 包含局部 scan、Gini 評估與 block reduction；與舊版各 stage 的工作範圍不同。
這個模式會在 stage 邊界額外同步，請與正常效能實驗分開跑；各 stage 不包含所有 host allocation／queue overhead，不能取代 wall time。
`split_benchmark --cuda` 比較不同 node sizes，預設每組暖機 2 次、量測 11 次取中位數，
CPU 基準為單執行緒 ranger 原生 splitter；CPU 預處理與 GPU 初次 upload 分開列出。
目前程式優先建立可驗證的 exact splitter；沒有聲稱它一定比 ranger 快，尤其小節點可能因 launch／scan overhead 變慢。
