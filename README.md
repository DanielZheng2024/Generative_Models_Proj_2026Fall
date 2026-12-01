# Generative Models Project · 2026 Fall

在官方 Infinity-2B 上复现 LazyVAR 论文配置，并比较自适应合组、文本 KV 投影复用、图像 KV 预分配和 CUDA Graph 的推理速度与生成质量。

[项目状态与协作记录](project%20state.md) · [复现说明](docs/REPRODUCE.md) · [分阶段版本](docs/STAGES.md) · [来源与许可](THIRD_PARTY.md)

这是课程项目中的独立复现。保留原版 Infinity 的完整源码、原始许可及单独的实验副本，便于区分上游方法、论文配置与项目修改。

## 当前全量结果

RTX 4090，1024×1024，batch size 1；GenEval 的 553 条原始提示词 × 4 个种子，每组 2,212 张，六组共 13,272 次生成。CFG=4，temperature=1，VAE eager，主线不使用 `torch.compile`。统计预热后的文本编码至图像回传 CPU 的耗时，模型加载、Graph 捕获和 PNG 保存另计。

| 配置 | 平均耗时 | 中位耗时 | 平均耗时相对 LazyVAR | GenEval 宏平均 |
|---|---:|---:|---:|---:|
| LazyVAR 固定合组基线 | 843.75 ms | 839.28 ms | — | 67.147% |
| + 自适应合组 | 839.65 ms | 835.32 ms | 降低 0.49% | 67.045% |
| + 文本 KV 投影复用 | 825.39 ms | 821.73 ms | 降低 2.18% | 67.147% |
| + 图像 KV 预分配 | 848.90 ms | 844.80 ms | 增加 0.61% | 67.147% |
| + 图像 KV 预分配 + CUDA Graph | 528.01 ms | 527.91 ms | 降低 37.42% | 67.147% |
| 四项合并 | 522.70 ms | 522.48 ms | 降低 38.05% | 67.045% |

各行是独立消融配置；前几行的模块不按表格顺序累加。四项合并相对 LazyVAR 为 **1.61×** 加速，GenEval 下降 **0.102 个百分点**。这是该硬件与协议下的测量结果，不能直接代替论文的硬件结果。

- 自适应合组阈值 0.0656，855/2,212 张提前合组，占 38.65%。
- 文本 KV、图像 KV、图像 KV + Graph 的 2,212 张输出分别与 LazyVAR 逐像素一致。
- 四项合并的 2,212 张输出与自适应组逐像素一致。官方评分实际覆盖两个不同的图像集合，其余组依据逐图哈希一致性复用评分。
- CUDA Graph 在仅预分配图像 KV 的基础上进一步降低平均耗时 37.80%。图像 KV 预分配单独使用时未获得加速。

[完整指标与逐图记录](Infinity-2B-source/outputs/lazyvar-combined-full-4090-20261201-093730/)包含原始计时、图像哈希、官方 GenEval 评分、实验配置和实现校验值。模型权重、Python 环境和完整成图库由运行者单独准备。

## 代码入口

| 路径（相对 `Infinity-2B-source/`） | 内容 |
|---|---|
| `src/infinity-9f9fcd1/` | 官方 Infinity 完整快照，91 个文件与上游 Git blob 一致 |
| `runs/scale10-pairs-v1/official-with-probe/` | 实验使用的 Infinity 副本；修改见同级 `infinity.patch` |
| `runs/lazyvar-paper-baseline-v1/paper_group.py` | LazyVAR 固定配置及自适应提前合组 |
| `runs/lazyvar-paper-baseline-v1/text_kv_cache.py` | 每张图内的文本 KV 投影复用 |
| `runs/lazyvar-paper-baseline-v1/visual_kv.py` | 图像 KV 预分配及逐尺度 CUDA Graph |
| `runs/lazyvar-paper-baseline-v1/benchmark.py` | 24 条提示词 × 2 种子的小样本消融 |
| `runs/lazyvar-combined-full-v1/combined.py` | 组合 Graph、每请求刷新文本 KV、自适应双路径 |
| `runs/lazyvar-combined-full-v1/launch.sh` | 全量六组生成、计时及官方评分入口 |

辅助实验目录保留实测代码所需的导入路径。历史辅助文件中包含早期 Graph 和 VAE 编译探索；当前主线以以上入口及冻结协议为准。完整源码校验表记录 99 个 Python/协议文件，最新四项模块和全量运行代码与服务器实测版本一致。

## 版本与引用

- Infinity：[`9f9fcd1de7ead377ddf1106db1249a35f3a59143`](https://github.com/FoundationVision/Infinity/tree/9f9fcd1de7ead377ddf1106db1249a35f3a59143)。原版使用和引用方式见其 [README](Infinity-2B-source/src/infinity-9f9fcd1/README.md)。
- GenEval：[`af4902f24d3ca90ebbb446dd9891a59e0f82725f`](https://github.com/djghosh13/geneval/tree/af4902f24d3ca90ebbb446dd9891a59e0f82725f)。评分与数据来源见其 [README](Infinity-2B-source/src/geneval-af4902f/README.md)。
- LazyVAR baseline：尺度 10–13 合组，后四尺度保留率 20%、10%、5%、1%，对应 205、160、115、41 个 token。此仓库提供我们使用的复现实现。
