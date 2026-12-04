# 可选的已知目标 Demo

此目录准备了 `restaurant_urban__cola_bottle__303` 的复现入口。
本包当前未附带该例运行结果，不能据此宣称已成功完成。

流程是：从原始任务起点出发，以已知地图和预先给定目标导航位姿移动到物品附近，
冻结 π0.5 真实抓取并抬起，Lula IK 收拢手臂，真实底盘运输到指定垃圾桶，
Lula IK 与原生夹爪控制投放。只有初始化恢复任务状态；随后通过原生动作执行。
导航使用 OmniGibson 的规划与跟踪接口，复用已有 `table_cola_demo.Navigator`。

**这是已知目标位置的集成演示，不是未知环境搜索基线，也不能作为榜单提交。**
它读取场景可通行地图、预设导航目标、原生抓取状态和投放时的垃圾桶真值位置。
这些信息不会作为 π0.5 的图像/本体输入，但会用于导航与阶段切换。

## 准备环境与模型

先完成主 README 的官方资产安装及仿真环境配置。以下变量使用自己的实际路径：

```bash
export B1K_PYTHON=/path/to/behavior-env/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data

export B1K_PI05_SOURCE=/path/to/behavior-pi05-serving-source
export B1K_PI05_PYTHON=/path/to/pi05-env/bin/python
export B1K_PI05_SERVE_ENV=/path/to/serving/serve.env
export B1K_PI05_GRIPPER_TABLE=/path/to/serving/gripper_table.json
export B1K_PI05_CHECKPOINT=/path/to/pi05-behavior-2026-dexterity/checkpoint
export OPENPI_DATA_HOME=/path/to/openpi-cache
```

冻结模型使用
[VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity)，
对应本地方案 revision `2b977b566a0da8febeb5629b8ea17ee7ea23eebd`。
按模型作者的许可和部署说明准备权重及依赖；服务源码参考
[behavior-2026-dexterity](https://github.com/VivekChandra1324/behavior-2026-dexterity)，
须包含 `scripts/b1k/serve_b1k.py`。**直接使用作者仓库的新 clone 不等价于当前
本地服务**：请先按本包的作者镜像源码补丁准备推理运行时，提供 `b1k/auto`
请求任务切换、20 步 chunk 接口、R1Pro 相机/状态键映射、checkpoint 模型结构
和 state/action 分别归一化支持。
环境配置、夹爪表和归一化资产须与该 checkpoint 匹配。
服务以离线模式启动，因此需先准备完整缓存。

此可选包未附全套 UKGNav + π0.5 完整基线。其作者运行时源码与准备步骤
见 [服务适配说明](policy_service_adapter/README.md)；未在干净外部安装上验证
完整模型启动。

参数冻结，但作者镜像默认执行 26→20 动作压缩及夹爪保护后处理；不能将全部
执行动作称为未经后处理的模型原始预测。核心 benchmark 不依赖此可选运行时。

端口 8000 需空闲，由 Demo 启停自己的 π0.5 服务。脚本只复用
`fetch_dispose_ukgnav_pi05.Policy.start_vla`，不调用 `reset`，所以本例不启动
UKGNav 或 Ollama，也不需要它们的模型。相关模块仍随代码导入。
仿真与 VLA 共享 GPU；脚本的显存预算是可调整的工程设置，不是官方硬件规格。

## 重建并运行单个任务

在发布包根目录执行。重建产物只保存在自己的 `local` 目录；发布包不带场景
snapshot、官方资产或模型。`navigation_recipe.json` 仅包含原始任务 ID 和两个
`(x,y,yaw)` 导航目标，不改变机器人起点、目标物品或垃圾桶的原始布局。

```bash
EPISODE=restaurant_urban__cola_bottle__303
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene restaurant_urban --episodes "$EPISODE" \
  --output local/known-goal-task --validation-output local/known-goal-load

bash scripts/behavior6_python.sh scripts/fetch_dispose_known_goal_demo.py \
  --episode "local/known-goal-task/restaurant_urban/$EPISODE" \
  --navigation-recipe optional/known_goal_demo/navigation_recipe.json \
  --output results/known-goal-cola303 \
  --grasp-instruction sorting_bottles_cans_and_paper \
  --compact-carry --dispose-controller lula --max-wall-seconds 600 \
  --navigation-speed-scale 1.5 --navigation-turn-scale 2.0
```

输出目录须尚不存在。若已重建相同任务，可跳过准备命令并将 `--episode` 指向
已有任务目录。600 秒是从初始观测验证后开始的整任务真实墙钟预算，包含导航、
模型加载、推理与执行，无独立阶段上限。

上述速度系数只作用于导航控制器的底盘指令，并按原生控制器输入范围限幅；
冻结 VLA 的预测动作不变。初始化先等待场景纹理与材质加载完成并同步渲染状态，
不推进物理；这部分场景加载发生在整任务墙钟计时之前。

本例保存 `episode.mp4`、`steps.jsonl`、`rgb/`、`vla_inputs/`、
`frozen_policy/` 服务和推理日志以及 `result.json`，失败时也保留记录。
以实际 `result.json` 判断完成情况：成功需要命名目标满足原生 `Inside`，且完整
几何位于指定垃圾桶内。演示使用 `mode=known_goal_demonstration`，公开评分入口
会拒绝把它作为 `mode=policy` 的搜索任务成绩。
