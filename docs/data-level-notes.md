完整實驗圖片與最新成果見 [Data-level 實驗 README](../experiments/data_level/README.md)。

分工:
1.	CPU pthread + hybrid實驗 總結: 陳燁
2.	CUDA Node level: 陳奕
3.	CUDA Data level: me

dataset: https://archive.ics.uci.edu/dataset/31/covertype
假如要測試多種 feature 會有什麼效果 要用不同 dataset
from Learning Random Forests on the GPU table 1
![alt text](../experiments/data_level/figures/paper-datasets.png)


cudatree 實驗
![alt text](../experiments/data_level/figures/cudatree-training-three-rounds.png)

![CudaTree single CPU worker, mean of 3 rounds](../experiments/data_level/figures/cudatree-training-worker1.png)



node data > threshold 則用 data level 去看 tree 的建立速度
![alt text](../experiments/data_level/figures/threshold-training.png)


single node 與 ranger 比較
![alt text](../experiments/data_level/figures/node-split-comparison.png)


四種加速方法:
![alt text](../experiments/data_level/figures/optimization-methods.png)

四種加速方法比較
![alt text](../experiments/data_level/figures/ablation-comparison.png)
3 輪實驗平均
![alt text](../experiments/data_level/figures/ablation-three-rounds.png)
加上 1+2 優化
![alt text](../experiments/data_level/figures/ablation-workspace-blockscan.png)
加上 1+2+3, 1+2+4, 1+3+4 優化
![alt text](../experiments/data_level/figures/ablation-three-optimizations.png)
加入 cudatree data level, 1+3, 1+4
![alt text](../experiments/data_level/figures/ablation-cudatree.png)
加入 同一 node 的 features 平行
![alt text](../experiments/data_level/figures/ablation-feature-parallel.png)