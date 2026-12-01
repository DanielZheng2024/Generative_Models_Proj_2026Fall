# Project state

更新于 2026-12-01。当前发布阶段：`04-text-kv-reuse`。

加入文本 KV 投影复用：每次生图中，每个交叉注意力层只投影一次文本 K、V，并在请求结束时清理缓存。全量均值下降约 2.18%；2,212 张输出与 LazyVAR 基线逐像素一致。

从 `Infinity-2B-source/` 运行，需先按上游说明配置 CUDA 环境和模型权重：

```bash
python runs/lazyvar-paper-baseline-v1/benchmark.py --compare-text-kv-cache --output-dir outputs/text-kv --prompts 24
```
