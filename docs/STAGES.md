# 分阶段提交

按下列顺序逐次推送 `main`，每个阶段同时保留对应 tag。可以用 `git show <tag>` 查看提交，或 `git switch --detach <tag>` 检出某个阶段。

| 顺序 | Tag | 修改 |
|---:|---|---|
| 1 | [`01-infinity-2b`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/01-infinity-2b) | 原版 Infinity 完整源码，固定上游版本 `9f9fcd1`，保留 91 个文件及原许可 |
| 2 | [`02-lazyvar-baseline`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/02-lazyvar-baseline) | 论文配置的固定分组、token 选择和必要辅助代码，附 24 条提示词的 benchmark |
| 3 | [`03-adaptive-grouping`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/03-adaptive-grouping) | 使用已有尺度更新指数，自适应决定是否从尺度 9 提前合组 |
| 4 | [`04-text-kv-reuse`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/04-text-kv-reuse) | 每层、每张图一次文本 KV 投影 |
| 5 | [`05-image-kv-buffer`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/05-image-kv-buffer) | 图像自注意力 KV 预分配，此阶段 visual benchmark 仅比较两组 |
| 6 | [`06-cuda-graph`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/06-cuda-graph) | 在固定 KV 存储上捕获及重放 Transformer 各尺度，此阶段 visual benchmark 比较三组 |
| 7 | [`07-full-evaluation`](https://github.com/DanielZheng2024/Generative_Models_Proj_2026Fall/tree/07-full-evaluation) | 组合四项改动、双路径 Graph、六组全量测试、GenEval、结果与协作文档 |

这是从本地已完成实验整理出的发布历史，各阶段标题表示功能分层。阶段 2 中保留 benchmark 的条件适配入口，各项实现与 CLI 开关在后续对应阶段加入。历史辅助文件包含早期探索代码；当前模块由各阶段的 benchmark 选项控制。

版本间对照示例：

```bash
git diff 02-lazyvar-baseline..03-adaptive-grouping
git diff 03-adaptive-grouping..04-text-kv-reuse
git diff 04-text-kv-reuse..05-image-kv-buffer
git diff 05-image-kv-buffer..06-cuda-graph
```

最终版本的已测核心文件与原服务器版本逐字节一致。逐阶段整理出的旧版本经过语法与 CLI 检查，最终完整全量结果记录在 [project state.md](../project%20state.md)。
