# Project state

更新于 2026-12-01。当前发布阶段：`03-adaptive-grouping`。

加入自适应提前合组：仅使用已经生成的尺度 7、8 潜特征计算更新指数，在阈值内将尺度 9 一并合组。全量测试沿用阈值 0.0656；855/2,212 张提前合组，平均耗时下降约 0.49%，GenEval 下降约 0.102 个百分点。

从 `Infinity-2B-source/` 运行，需先按上游说明配置 CUDA 环境和模型权重：

```bash
python runs/lazyvar-paper-baseline-v1/benchmark.py --adaptive-grouping --adaptive-update-threshold 0.0656 --output-dir outputs/adaptive --prompts 24
```
