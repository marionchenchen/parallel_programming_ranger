# 第三方原始碼

| 目錄 | 來源 | 版本 | 授權 |
|---|---|---|---|
| `CudaTree/` | https://github.com/EasonLiao/CudaTree | `fcd9c7f4dbac00c105bbfbff9f55db1d29747fc7` | 原始 BSD 授權，見 `CudaTree/LICENSE` |

從 PPlocal 的 reference/CudaTree 搬入原始碼，不含 .git、已安裝環境或執行產物。相容性 patch 由 experiments/data_level/cudatree/run_cudatree.py 在產生的副本套用。

ranger 使用本 repository 自帶的核心與 `cpp_version/COPYING` 授權，不再另複製 reference/ranger。
