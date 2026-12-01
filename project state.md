# Project state

更新于 2026-12-01。当前发布阶段：`06-cuda-graph`。

加入按实际文本长度捕获的 CUDA Graph，重放各尺度 Transformer 与输出头计算，VAE 保持 eager。图像 KV + Graph 相对 LazyVAR 平均耗时下降约 37.42%，相对只预分配 KV 下降约 37.80%；2,212 张输出逐像素一致。

从 `Infinity-2B-source/` 运行，需先按上游说明配置 CUDA 环境和模型权重：

```bash
python runs/lazyvar-paper-baseline-v1/benchmark.py --compare-visual-kv --output-dir outputs/image-kv-graph --prompts 24
```
