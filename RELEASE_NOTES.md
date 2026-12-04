# Find2Act-Bench v0.2-rc1

首版 GitHub Release 请标记为 **Pre-release**。

Find2Act-Bench（F2A-Bench）基于 BEHAVIOR-1K / OmniGibson，提供移动机器人搜索与操作任务：**20 个单楼层场景 × 10 类目标 × 3 个布局种子 = 600 个 Episode**。两条赛道共用固定布局及任务 ID，分别评分。

| 赛道 | 成功条件 | 总时间上限 |
| --- | --- | --- |
| V1 — Search & Grasp | 找到指令目标，真实抓取，抬升至少 10 cm，并连续保持抓取和抬升 2 个仿真秒。 | 600 秒真实墙钟 |
| V2 — Search & Dispose | 将指令目标完整放入指定垃圾桶，同时满足原生 `Inside` 和完整几何包含。 | 1000 秒真实墙钟 |

两轨均在满足条件后立即结束，无阶段时间上限。计时包含策略初始化、模型加载与切换、推理和动作执行，不包含场景加载及结束后的文件收尾。

本次提供 benchmark 代码、固定布局 recipes、策略接口、评分工具、复现说明和许可证。官方场景资产、机器人资产及模型权重由参与者自行安装，并遵守相应上游许可；仓库不分发这些资产或权重。

当前为发布候选版本：**V1 的固定 100 项初始基线进行中，V2 基线暂停**，尚无完整的双轨初始成功率，也尚未完成 600 项端到端任务验证。参与者可以接入自己的策略运行和评分。

GitHub About：

> Find2Act-Bench: 600 indoor mobile-manipulation episodes for object search, grasping, and disposal in BEHAVIOR-1K.

GitHub Topics：`embodied-ai`、`mobile-manipulation`、`object-navigation`、`robotics-benchmark`、`omnigibson`、`behavior-1k`。
