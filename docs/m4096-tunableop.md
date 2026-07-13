# gfx936 M=4096 TunableOp GEMM 精确选型

## 1. 目标与基线

Qwen3.5-27B 的 locked 服务配置把单次 chunked-prefill token 上限固定为 4096。
exact-e11 current trace 表明，完整 4096-token chunk 会稳定触发五类 BF16 TN GEMM，
并覆盖 attention、GDN 和 MLP 的主要权重计算。

候选 `aba69cf2a9bb8b698deb0e51098f358ddeff2f1a` 以
`afcebfb9170e01fae41dfafe3cde56b95d1e9ca7` 为唯一父提交。父提交 tree
`a98b6e52267b873b8387ed4795a4edf3b5d057d2` 与 exact-e11 profile 源 tree 一致，
因此 current trace 可以用于回答“覆盖了多少现有热点”，但不能替代候选的正式 A/B。

## 2. 实现方式

候选在 `vllm/platforms/rocm.py` 的 `_GFX936_TUNABLEOP_PRESET` 与
`_GFX936_TUNABLEOP_ROWS` 中同时加入以下五行：

| 语义路径 | TunableOp shape | solution | 记录 timing |
| --- | --- | ---: | ---: |
| Full-attention QKV projection | `tn_14336_4096_5120_ld_5120_5120_14336` | `Gemm_Rocblas_20981` | 1.728960 ms |
| GDN mixed projection | `tn_16480_4096_5120_ld_5120_5120_16480` | `Gemm_Rocblas_20845` | 2.058720 ms |
| Attention/GDN output projection | `tn_5120_4096_6144_ld_6144_6144_5120` | `Gemm_Rocblas_20981` | 0.700960 ms |
| MLP down projection | `tn_5120_4096_17408_ld_17408_17408_5120` | `Gemm_Rocblas_20845` | 2.332575 ms |
| MLP gate+up projection | `tn_34816_4096_5120_ld_5120_5120_34816` | `Gemm_Rocblas_20981` | 4.089747 ms |

它没有增加 shape heuristic，也没有修改模型数学：

- 只在 `_GCN_ARCH` 含 `gfx936` 时启用；
- 只匹配五个完整的 operator/shape/solution key；
- 保留原来的六个 M=1/M=96 preset，总数由 6 增至 11；
- `tuning_enable(False)`，推理时不在线搜索；
- `record_untuned_enable(False)`，不增长 tuning cache；
- 加载后检查行数、key、solution 与 timing；
- 任意读取或校验失败就关闭 preset，回退默认 GEMM selection；
- 外部 `PYTORCH_TUNABLEOP_*` 配置或已启用的 TunableOp 优先，内置 preset 会跳过。

最后一列 timing 是结果文件的身份字段之一；运行时真正决定算法的是精确
shape 对应的 solution ID。不得通过篡改 timing 数值声称性能变化。

## 3. Current-profile 覆盖率

以下数据来自 exact-e11 instrumented torch trace，属于热点归因，不是候选吞吐 A/B：

| 桶 | 完整 4096 chunk 数 | 五个 shape 调用数 | 当前 GPU 时间 | Request wall share | GPU-kernel share |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K–8K | 1 | 256 | 618.320 ms | 35.986% | 37.569% |
| 8K–16K | 3 | 768 | 1854.090 ms | 56.382% | 58.547% |
| 16K–32K | 5 | 1280 | 3087.516 ms | 60.460% | 62.884% |

调用数与模型结构吻合：每个完整 chunk 有 16 次 full-attention QKV、48 次 GDN mixed，
以及各 64 次 o_proj、MLP down 和 MLP gate+up，总计 256 次。

这解释了正向趋势为什么在结构上可信：优化命中了 8K–16K 和 16K–32K 的主要权重 GEMM，
而不是 share 小于 3% 的外围链。但 profiler 与 TunableOp 搜索 timing 不是同一测量口径，
不能据此计算正式加速或分数。

## 4. 身份与兼容边界

内置 CSV 冻结了以下 validator：

- PyTorch `2.10.0`；
- HIP `603`；
- hipBLASLt `1000-a6254b89-dirty`；
- GCN `gfx936:sramecc+:xnack-`；
- rocBLAS `4.3.0.ef408db7-dirty`。

不同 DTK、rocBLAS library、GCN flags 或矩阵 layout 下，solution ID 不得直接迁移。
尾块 `M=3480/1676/96` 不命中本候选，继续走现有 selection；decode `M=1` 也不受这五行影响。

## 5. 与 20854 提交的关系

新候选与旧提交 `06176a5a02e5d6f97f41d8d686aca4335f1fc178` 都以 `afcebfb9` 为父提交，
两者是 sibling，不是祖先关系。旧提交只添加 decode shape 的 `Gemm_Rocblas_20854`，
其官方结果为 `87.6288`，低于稳定锚点 `87.829`。

因此：

- 不要把两个 sibling 直接 merge 后送评，否则会重新带入 20854；
- 优先直接验证 `aba69cf...`；
- 若必须沿旧 submission 分支 fast-forward，应先显式 revert 20854，再 cherry-pick 新候选；
- 每次官方回报必须使用完整 commit SHA，而不是“最新提交”。

## 6. 已完成与待完成

已完成：

- GitCode 远端 commit/parent/tree 读取；
- diff 仅包含 `vllm/platforms/rocm.py` 的 32 增 2 改；
- 11 行 CSV 与 11 项 Python 字典逐项一致；
- 行唯一性、AST parse 与 `git diff --check` 通过；
- candidate `rocm.py` SHA256 为
  `5e659b8e4955d06266b796192ae224349a6fdb9fca21f26e7d04e81b1cae012b`；
- exact-e11 trace 中五 shape 的调用数与 wall share 已闭合。

仍需候选运行证据：

1. `read_file()` 后实际 selected solution 等于 20981/20845；
2. 五 shape 的 fresh-process 默认值与候选值 paired timing；
3. BF16 输出 hash、误差、finite 与 deterministic repeat；
4. locked `runai_streamer` same-container 三桶 A/B；
5. smoke accuracy、SLA 与官方评测。

## 7. 本地静态复核

补丁应用到 exact base 后运行：

```bash
python3 scripts/verify_m4096_preset.py /path/to/vllm/vllm/platforms/rocm.py
```

校验器不 import vLLM、torch 或 ROCm，可在普通开发机上检查 preset 结构；它不替代 DCU 性能门。
