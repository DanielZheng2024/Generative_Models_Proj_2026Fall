# Project state

更新于 2026-12-01。当前发布阶段：`02-lazyvar-baseline`。

复现 LazyVAR 固定配置：尺度 10–13 合组，保留率 20%、10%、5%、1%，实际保留 token 为 205、160、115、41。CFG=4、temperature=1，VAE eager。原有辅助代码用于构造主干 forward，当前入口只启用固定分组。

从 `Infinity-2B-source/` 运行，需先按上游说明配置 CUDA 环境和模型权重：

```bash
python runs/lazyvar-paper-baseline-v1/benchmark.py --output-dir outputs/baseline --prompts 24
```
