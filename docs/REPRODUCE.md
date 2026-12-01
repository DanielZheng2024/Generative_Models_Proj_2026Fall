# 复现当前主线

以下命令面向 Linux + NVIDIA CUDA GPU。源码使用固定的 Infinity 和 GenEval 快照，不需要追踪上游最新版本。

## 环境与权重

推理实测环境：Python 3.12.11、PyTorch 2.7.0+cu128、FlashAttention 2.8.3、Transformers 4.46.3。评分独立使用 Python 3.10、PyTorch 2.0.1+cu118、MMCV 1.7.2、MMDetection 2.28.2、OpenCLIP 2.20.0。

完整包版本见 [`environment/`](../Infinity-2B-source/runs/lazyvar-combined-full-v1/environment/)。这些文件记录服务器实测环境；新的 GPU、驱动或 Conda 路径需要相应适配。模型安装与权重来源见 [官方 Infinity README](../Infinity-2B-source/src/infinity-9f9fcd1/README.md)。当前代码期望下列布局：

```text
Generative_Models_Proj_2026Fall/
  .venv/                      # 指向推理 Conda 环境
  weights/
    infinity_2b_reg.pth
    infinity_vae_d32reg.pth
    flan-t5-xl/
  geneval-assets/             # 评分模型和准备状态
  Infinity-2B-source/
    weights -> ../weights
    runs/
    src/
```

在已安装好推理环境 `lazyvar` 并准备好 `weights/` 后，从仓库根目录建立运行路径：

```bash
conda activate lazyvar
ln -s "$CONDA_PREFIX" .venv
ln -s ../weights Infinity-2B-source/weights
```

已有上述链接时直接使用。权重目录可以是本机已有权重位置的符号链接。

## 小样本消融

默认使用同一批 24 条提示词和种子 42、137，每组 48 张。各命令指定的输出目录需为空。

```bash
cd Infinity-2B-source

# 原版 dense 与固定 LazyVAR 的对照
python runs/lazyvar-paper-baseline-v1/benchmark.py --output-dir outputs/paper-baseline

# 固定四尺度、固定五尺度与自适应三组对照
python runs/lazyvar-paper-baseline-v1/benchmark.py --adaptive-grouping \
  --adaptive-update-threshold 0.0656 --output-dir outputs/adaptive

# LazyVAR 与文本 KV 复用
python runs/lazyvar-paper-baseline-v1/benchmark.py --compare-text-kv-cache \
  --output-dir outputs/text-kv

# LazyVAR、图像 KV 预分配、图像 KV + CUDA Graph
python runs/lazyvar-paper-baseline-v1/benchmark.py --compare-visual-kv \
  --output-dir outputs/image-kv-graph
```

小样本脚本保留历史报告字段。当前全量汇报采用下述脚本输出的平均耗时和中位耗时。自适应阈值需要显式传入 `0.0656`：旧小样本脚本的默认值为 `0.02`，全量脚本中冻结为 `0.0656`。

## 全量六组测试

冻结协议包含 553 条原始 GenEval 提示词、4 个种子（42、137、233、509）、CFG=4、temperature=1、1024×1024、batch size 1。辅助协议文件中保留旧实验的 `late_budget` 字段；当前 LazyVAR 实际预算由 `paper_group.py` 的 20%、10%、5%、1% 计算，不能把旧字段当作本轮预算。

先从仓库根目录准备官方评分环境及权重。这三个脚本沿用服务器的 `/usr/local/miniconda3` 位置；如果 Conda 不在该位置，先修改 `setup-evaluator.sh` 与 `launch.sh` 的对应路径。系统缺少 `libGL.so.1` 时，准备脚本使用 `apt-get` 安装 `libgl1`，需要相应权限。

```bash
mkdir -p geneval-assets
scripts=Infinity-2B-source/runs/lazyvar-combined-full-v1/environment
bash "$scripts/setup-evaluator.sh" > geneval-assets/setup-evaluator.log 2>&1
bash "$scripts/detector-weight.sh" > geneval-assets/detector-weight.log 2>&1
bash "$scripts/clip-weight.sh" > geneval-assets/clip-weight.log 2>&1
```

三个 `.status` 文件均为 `0` 后，启动生成与评分：

```bash
out="$PWD/full-tests/combined-$(date -u +%Y%m%d-%H%M%SZ)"
mkdir -p "$out"
nohup bash Infinity-2B-source/runs/lazyvar-combined-full-v1/launch.sh "$out" \
  > "$out/run.log" 2>&1 < /dev/null &
```

只运行生成与计时可在激活推理环境后执行：

```bash
python Infinity-2B-source/runs/lazyvar-combined-full-v1/run_full.py --output "$out"
```

`progress.json` 为 `complete` 且 `exit-status` 为 `0` 表示完整 launcher 成功；`latency.json` 和 `quality.json` 分别记录速度与质量。Graph 按文本长度预热并检查两条自适应路径，捕获不计入稳定态延迟。每条提示词保存完整记录，重新启动相同输出目录可以按已有完整提示词继续。

## 校验实现与结果

从源码目录校验服务器实测代码依赖：

```bash
cd Infinity-2B-source
sha256sum -c runs/lazyvar-combined-full-v1/environment/source-checksums.sha256
```

本仓库保留 553 份逐提示词计时文件，以及两个不同图像集合的官方评分。文本 KV、图像 KV、图像 KV + Graph 与基线的逐图哈希相同，组合与自适应的逐图哈希相同，因此四组复用对应集合的质量评分。完整生成图像不包含在 Git 仓库中。

发布整理核对了核心源码校验值、逐阶段 Python 语法与 CLI 选项；环境准备脚本做了 shell 语法检查。全量 GPU 结果来自已经完成的服务器实验，发布整理没有重新运行一遍全量测试。
