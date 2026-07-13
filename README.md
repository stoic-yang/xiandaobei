# 先导杯 Qwen3.5-27B / gfx936 优化记录

本仓库整理先导杯 2026 赛题一中可复现、可审阅的 vLLM on DCU 优化补丁与证据说明。
当前首个候选是针对 4096-token prefill chunk 的 gfx936 TunableOp GEMM 精确选型。

## 当前候选

| 字段 | 值 |
| --- | --- |
| GitCode 分支 | `codex-tunableop-stage10-m4096-20260713` |
| 源提交 | `aba69cf2a9bb8b698deb0e51098f358ddeff2f1a` |
| 基线提交 | `afcebfb9170e01fae41dfafe3cde56b95d1e9ca7` |
| 基线 tree | `a98b6e52267b873b8387ed4795a4edf3b5d057d2` |
| 候选 tree | `2e1effbdd1b9764bb5ef321f8183d06d542832e0` |
| 代码范围 | 仅 `vllm/platforms/rocm.py`，新增 5 个精确 BF16 M=4096 GEMM preset |
| 当前证据状态 | 静态结构通过；队友观察到正向趋势；正式 same-container A/B 与官方结果尚未在本仓归档 |

该提交直接基于稳定的 exact-e11 tree，不包含已知官方回退提交
`06176a5a02e5d6f97f41d8d686aca4335f1fc178` 中的 `Gemm_Rocblas_20854`。

## 仓库内容

- [`patches/0001-perf-rocm-preload-validated-m4096-gemm-solutions.patch`](patches/0001-perf-rocm-preload-validated-m4096-gemm-solutions.patch)：GitCode 源提交的 exact patch。
- [`docs/m4096-tunableop.md`](docs/m4096-tunableop.md)：实现原理、五个 shape、profile 覆盖率、证据边界和集成注意事项。
- [`metadata/source-manifest.json`](metadata/source-manifest.json)：commit/tree/file/trace 身份与校验状态。
- [`scripts/verify_m4096_preset.py`](scripts/verify_m4096_preset.py)：不依赖 torch/ROCm 的 AST 静态校验器。

## 使用

补丁要求目标 vLLM 源码与上表基线 tree 一致：

```bash
git -C /path/to/vllm apply --check \
  /path/to/xiandaobei/patches/0001-perf-rocm-preload-validated-m4096-gemm-solutions.patch
git -C /path/to/vllm apply \
  /path/to/xiandaobei/patches/0001-perf-rocm-preload-validated-m4096-gemm-solutions.patch
python3 /path/to/xiandaobei/scripts/verify_m4096_preset.py \
  /path/to/vllm/vllm/platforms/rocm.py
```

静态通过不等于性能或精度通过。进入发布候选前仍需完成：

1. exact DTK 26.04 / PyTorch 2.10 / HIP 6.3 / gfx936 身份检查；
2. 五个 shape 的 fresh-process 数值与 selected-solution 检查；
3. 相同容器、相同输入、相同启动参数的 paired A/B；
4. smoke accuracy、SLA 与正式官方评测。

## 证据口径

本仓明确区分以下四层：

1. 官方结果；
2. same-container 服务 A/B；
3. 组件或 profiler 诊断；
4. 尚待验证的推断。

当前稳定官方锚点仍是 `87.829 / 20.11 / 18.24 / 15.47`，零精度与 SLA 扣分。
不得把补丁内的 TunableOp timing、torch profiler wall time或正向趋势直接写成新的官方分数。

## 许可

补丁修改的 vLLM 文件保留原 SPDX 标识；本仓按 [Apache License 2.0](LICENSE) 分发。
