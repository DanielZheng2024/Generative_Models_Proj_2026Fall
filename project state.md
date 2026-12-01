# Project state

更新于 2026-12-01。

当前主线是在 Infinity-2B 上复现 LazyVAR，再加入自适应合组、文本 KV 投影复用、图像 KV 预分配和 CUDA Graph。六组全量 GenEval 生图、计时与评分已经完成，退出码为 0。实验代码和逐图结果已保存到本地，并整理为公开 GitHub 仓库。

[GitHub 仓库](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall) · [分阶段版本](docs/STAGES.md) · [复现说明](docs/REPRODUCE.md)

**当前结果**

同一张 RTX 4090，1024×1024，batch size 1。使用 553 条官方原始提示词和种子 42、137、233、509，每组 2,212 张，共 13,272 次生图。CFG 为 4，温度为 1，VAE 使用 eager 模式。平均和中位耗时覆盖文本编码到图像回传 CPU 的完整过程，统计预热后的请求，加载、Graph 捕获和图片保存另计。

| 配置与修改 | 平均耗时 | 中位耗时 | 平均耗时相对 LazyVAR 的变化 | GenEval 六类宏平均 |
|---|---:|---:|---:|---:|
| LazyVAR 基线，尺度 10–13 合组 | 843.75 ms | 839.28 ms | — | 67.147% |
| 自适应合组，根据已有潜特征变化决定是否从尺度 9 提前合组 | 839.65 ms | 835.32 ms | 降低 0.49% | 67.045% |
| 文本 KV 投影复用，每张图每层投影一次文本 K、V | 825.39 ms | 821.73 ms | 降低 2.18% | 67.147% |
| 图像 KV 预分配，每层追加新 KV，复用已分配的存储 | 848.90 ms | 844.80 ms | 增加 0.61% | 67.147% |
| 图像 KV 预分配 + CUDA Graph，重放各尺度主干计算 | 528.01 ms | 527.91 ms | 降低 37.42% | 67.147% |
| 四项合并 | 522.70 ms | 522.48 ms | 降低 38.05% | 67.045% |

CUDA Graph 在仅预分配图像 KV 的基础上进一步降低平均耗时 37.80%。四项合并相对 LazyVAR 提速 1.61×，GenEval 下降 0.102 个百分点。文本 KV 复用的平均收益为 18.35 ms，图像 KV 预分配单独使用时平均多耗时 5.15 ms。

自适应阈值沿用 4090 D 小样本实验的 0.0656。855/2,212 张选择提前合组，占 38.65%。文本 KV、图像 KV、图像 KV + Graph 三组与 LazyVAR 的 2,212 张输出全部逐像素一致。四项合并与自适应组的 2,212 张输出也全部一致，因此官方 GenEval 实际评分 LazyVAR 和自适应两组，其余组按完全相同的图片复用评分。

速度、画质和冻结配置分别保存在以下文件，逐提示词计时与图片哈希位于同目录的 `prompts/`，官方评分位于 `scores/`。[速度汇总](Infinity-2B-source/outputs/lazyvar-combined-full-4090-20261201-093730/latency.json) · [质量分项](Infinity-2B-source/outputs/lazyvar-combined-full-4090-20261201-093730/quality.json) · [实验配置](Infinity-2B-source/outputs/lazyvar-combined-full-4090-20261201-093730/protocol.json)

**代码入口**

以下路径以 `Infinity-2B-source/` 为根目录。

| 文件 | 负责的修改 |
|---|---|
| `runs/lazyvar-paper-baseline-v1/paper_group.py` | LazyVAR 分组及 token 选择，自适应从尺度 9 或 10 开始合组。后四尺度保留率为 20%、10%、5%、1%。 |
| `runs/lazyvar-paper-baseline-v1/text_kv_cache.py` | 单张图内复用每个交叉注意力层的文本 KV 投影。 |
| `runs/lazyvar-paper-baseline-v1/visual_kv.py` | 图像 KV 缓冲区、按实际文本长度捕获和重放 CUDA Graph。 |
| `runs/lazyvar-paper-baseline-v1/benchmark.py` | 原 24 条提示词 × 2 个种子的小规模消融入口。 |
| `runs/lazyvar-combined-full-v1/combined.py` | 每张图显式刷新 Graph 使用的静态文本 KV，分别处理自适应的两条路径。 |
| `runs/lazyvar-combined-full-v1/run_full.py` | 六组全量交错计时、逐提示词断点恢复、图片保存、平均与中位耗时汇总。 |
| `runs/lazyvar-combined-full-v1/score_full.py` | 调用固定版本的官方 GenEval，校验 2,212 张记录及六类分项，复用完全相同图片的评分。 |
| `runs/lazyvar-combined-full-v1/launch.sh` | 依次执行全量生成和评分，记录 PID、日志与退出码。 |
| `runs/lazyvar-combined-full-v1/environment/` | 本轮推理与评分环境的包版本快照、评分环境及权重准备脚本、99 个源码依赖文件的 SHA-256 清单。 |

Infinity 固定版本为 `9f9fcd1de7ead377ddf1106db1249a35f3a59143`，GenEval 为 `af4902f24d3ca90ebbb446dd9891a59e0f82725f`。主线仍会导入 `scale10-pairs-v1`、`heldout-cuda-graph-v1`、`lazyvar-late-group-v1` 等实验目录中的函数，整体源码目录可直接沿用这些依赖。

**环境与运行**

服务器项目根目录为 `/workspace/lazyvar`，源码位于其下的 `Infinity-2B-source`。推理使用 Conda 环境 `lazyvar`，主要版本为 Python 3.12.11、PyTorch 2.7.0+cu128、FlashAttention 2.8.3、Transformers 4.46.3。评分使用 `lazyvar-geneval`，主要版本为 Python 3.10、PyTorch 2.0.1+cu118、MMCV 1.7.2、MMDetection 2.28.2、OpenCLIP 2.20.0。

源码目录的 `weights` 链接到项目根目录下的 `weights`，其中包含 Infinity-2B、VAE 和 FLAN-T5-XL 权重。项目根目录的 `.venv` 链接到推理 Conda 环境。完整成图保存在服务器。此仓库包含源码、全部逐图指标和官方评分；此前的小样本图仍保存在本地归档。

在已配置好的服务器上，从源码目录启动新的全量实验。

```bash
conda activate lazyvar
cd /workspace/lazyvar/Infinity-2B-source
out="/workspace/lazyvar/full-tests/combined-$(date -u +%Y%m%d-%H%M%SZ)"
mkdir -p "$out"
nohup bash runs/lazyvar-combined-full-v1/launch.sh "$out" > "$out/run.log" 2>&1 < /dev/null &
```

本轮服务器结果目录为 `/workspace/lazyvar/full-tests/combined-20261201-093730Z`。其中 `progress.json` 为 complete、`exit-status` 为 0；`latency.md` 汇总各模块速度，`quality.json` 汇总 GenEval。

本地环境准备脚本已补上缺失 `libGL.so.1` 时安装系统依赖的步骤，并自动写入 launcher 使用的完成状态。环境脚本的路径约定与当前服务器一致，Conda 安装位置为 `/usr/local/miniconda3`；新机器的路径可在脚本中调整。本次对整理后的准备脚本做了语法检查，当前服务器已通过模型加载及完整 GenEval 运行。

**协作记录**

| 日期 | 修改或状态 | 已有证据 |
|---|---|---|
| 2026-11-29 | 4090 D 上完成 LazyVAR 基线、小样本自适应合组、文本 KV 复用、图像 KV 预分配及 Graph 实验。 | 本地早期归档，每组 48 张；当前仓库主报告使用 4090 全量结果。 |
| 2026-12-01 | 迁移到 RTX 4090，组合四项改动并完成六组全量实验。 | 本文的 2,212 张/组结果；核心脚本与服务器实测版本校验一致。 |
| 2026-12-01 | 补齐本地环境记录和准备脚本，建立本状态文档与 README 入口。 | `environment/` 及本文。 |
| 待队友提供实现 | 历史 attention 剪枝。队友报告 attention 计算量减少约 70%，整图约快 2%，主观画质接近。 | 目前为队友提供的结果摘要，实现和全量质量评分待接入。 |

2026-11-25 的 A100 实验、VAE 编译和局部结构探索记录保存在原本地项目归档中。当前仓库主要保留此次主线及其依赖。

| 日期 | 发布修改 | 验证范围 |
|---|---|---|
| 2026-12-01 | 按原版、论文配置 baseline、四项模块、组合全量结果拆分 7 个提交与 tag，建立公开协作仓库。 | 官方原版 91 个文件与上游 blob 一致；最终 99 个依赖校验一致；逐阶段语法及 CLI 检查。未重新运行全量 GPU 测试。 |

后续协作可在此表追加修改文件、对照配置、样本数、平均/中位耗时及质量变化，并附结果目录。新的实测结果确认后同步更新顶部表格。
