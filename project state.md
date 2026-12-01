# Project state

更新于 2026-12-01。当前发布阶段：`05-image-kv-buffer`。

加入图像 KV 预分配：每层用固定存储追加当前尺度的 KV，避免反复拼接历史缓存。独立全量测试平均耗时增加 0.61%，输出逐像素一致；其固定地址为后续 CUDA Graph 提供基础。此阶段 visual 对照仅包含 baseline 与预分配两组。

从 `Infinity-2B-source/` 运行，需先按上游说明配置 CUDA 环境和模型权重：

```bash
python runs/lazyvar-paper-baseline-v1/benchmark.py --compare-visual-kv --output-dir outputs/image-kv --prompts 24
```
