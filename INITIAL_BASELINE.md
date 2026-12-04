# Find2Act-Bench (F2A-Bench) V1/V2 初始 100 项基线

两条赛道共用 600 个固定布局，分别评分：

- **V1 — Search & Grasp**：找到指令目标，通过真实夹爪抓住，抬升到比初始高度至少高 10 cm，并连续保持抓取和抬升 **2 个仿真秒**，立即成功。
- **V2 — Search & Dispose**：找到指令目标，抓取、运输并放入指定垃圾桶；同时满足原生 `Inside` 和完整几何包含，立即成功。

V1 的总预算为 **600 秒真实墙钟**，V2 为 **1000 秒真实墙钟**。
计时从场景加载、初始传感器检查完成后，策略初始化之前开始；模型加载、切换、
推理、动作和任务内记录均计时。没有阶段或仿真总时间上限。

新版本使用无 IK 辅助的冻结 π0.5 操作策略，当前只运行 **V1 固定 100 项**，
V2 暂停运行。V1 的 100 项尚未全部完成，目前没有完整的初始 100 项成功率。
环境加载通过不计为导航、抓取或投放成功。历史 600 秒投放记录保留原定义；
其中使用 IK 辅助搬运、投放的记录及回溯抓取统计，不计入新 V1 或 V2 的成绩。

`configs/fetch_dispose_initial100_selection.json` 固定了原始任务的 100 个 ID，
覆盖 20 个场景，每场景 5 项；10 类物品，每类 10 项。原始位置种子不变，
101/202/303 分别贡献 34/34/32 项。选择只依赖协议中的场景、类别及种子顺序，
不使用策略结果。此子集的成功率不能当作完整 600 项榜单成绩。

## 在相同选集上运行自己的策略

先按 README 取得官方资产、设置三个环境变量并重建 `local/tasks`。
从公开 recipes 提取相同 100 项，供子集评分使用：

```bash
python - <<'PY'
import json
from pathlib import Path
selection = json.loads(Path('configs/fetch_dispose_initial100_selection.json').read_text())
recipes = json.loads(Path('episodes.json').read_text())
ids = selection['baseline_episode_ids']
indexed = {row['episode_id']: row for row in recipes['episodes']}
assert len(ids) == len(set(ids)) == 100 and set(ids) <= set(indexed)
recipes['episodes'] = [indexed[key] for key in ids]
Path('local').mkdir(exist_ok=True)
Path('local/initial100-recipes.json').write_text(json.dumps(recipes, indent=2) + '\n')
Path('local/initial100-ids.txt').write_text('\n'.join(ids) + '\n')
PY

POLICY=/absolute/path/to/agent.py:Policy
TRACK=V1
while IFS= read -r EPISODE; do
  bash scripts/fetch_dispose.sh run --track "$TRACK" \
    --root local/tasks --episode "$EPISODE" --policy "$POLICY" \
    --output "results/initial100-$TRACK/$EPISODE"
done < local/initial100-ids.txt

bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track "$TRACK" --recipes local/initial100-recipes.json \
  --results "results/initial100-$TRACK" \
  --output "results/initial100-$TRACK-score.json"
```

策略构造函数需要参数时，给运行命令增加 `--policy-config /path/to/config.json`。
`HoldPolicy` 可用来测试策略接口，但不会完成任务，不能称为本节的完整基线。
两条赛道分别使用各自的墙钟预算，缺失项和错误项保留在各自 100 项分母中。
当前只启动 V1；需要另行开展 V2 时，显式设置 `TRACK=V2`，使用其独立输出目录。
完成样本的临时成功率只用于进度，100 项全终态后报告子集成功率；
用完整 `episodes.json` 评分时，分母仍是 600。

核心 benchmark 的重建、策略接口和评分不依赖维护者的 UKGNav 代码；
使用自己的搜索、导航和操作策略即可复现环境并提交结果。

## 维护者初始基线的依赖

新方案为 UKGNav 搜索与导航、冻结的 BEHAVIOR 适配 π0.5 抓取和投放，
允许 π0.5 局部调整底盘。配置关闭 `compact_carry` 和
`restore_navigation_posture`，并设置 `dispose_controller="pi05"`。
V1 在 VLA 抓取后使用原生关节控制器保持姿态，成功由独立评测端判断；
不启动垃圾桶搜索，不使用 IK 搬运或投放。
可乐瓶使用 `sorting_bottles_cans_and_paper` 条件，其余九类使用
`picking_up_trash`。任务条件映射不表示十类物品都已验证成功。

推理沿用模型作者 135199 镜像的动作解码与后处理：26→20 动作块压缩、
夹爪失败保护。权重保持冻结，执行动作包含这些后处理。作者服务源码适配
及开关见 `optional/known_goal_demo/policy_service_adapter/`。

π0.5 来源是
[VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity)，
本地权重 revision 为 `2b977b566a0da8febeb5629b8ea17ee7ea23eebd`；
服务源码参考
[behavior-2026-dexterity](https://github.com/VivekChandra1324/behavior-2026-dexterity)。
还需要匹配的归一化资产、夹爪映射及服务配置，不能替换为通用 π0.5 Base。

导航使用定制的 `UKGNav_V7_star`、DCLP 源码与权重，以及 Ollama 的
`qwen3-vl:8b-instruct`。仅克隆上游
[UniGoal](https://github.com/bagh2178/UniGoal) 不足以复现此方案。
UKGNav 定制源码和 DCLP 权重由用户自行提供；私有定制源码未包含在发布包中，
目前没有已核实的公共获取地址。可选适配代码只提供调用入口，不代表这些依赖已打包。

取得匹配的 UKGNav 源码、运行环境、DCLP 权重、Ollama 模型和 π0.5 服务后，
设置导航进程的路径；模型服务按照可选适配器文档配置：

```bash
export B1K_UKGNAV_SOURCE=/path/to/UKGNav_V7_star
export B1K_UKGNAV_PYTHON=/path/to/ukgnav/environment/bin/python
```

在本地重建的固定任务上准备配置，然后仅启动 V1，无需复制维护者机器上的实验目录：

```bash
python scripts/prepare_fetch_dispose_two_tracks.py \
  --root local/tasks --output local/two-tracks

python scripts/run_fetch_dispose_two_tracks.py \
  --v1-output local/two-tracks/easy \
  --v2-output local/two-tracks/hard --tracks V1
```

准备命令读取公开的固定 100 个 ID，创建两轨的 `manifest.json`、`protocol.json`、
无 IK 配置及日志目录，只新建缺失文件，不覆盖已有配置或结果。
调度默认只运行 V1；V2 当前不启动。将来需要 V2 时显式指定 `--tracks V2`，
需要两条赛道时指定 `--tracks V1 V2`。可加 `--episodes ID ...` 先运行指定选集内任务。
使用 `--dry-run` 查看命令，已有尝试保留且不重跑。

运行后可分别查看 `local/two-tracks/easy/summary.json` 和
`local/two-tracks/hard/summary.json`。正式的子集评分使用上方生成的 recipes：

```bash
bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track V1 --recipes local/initial100-recipes.json \
  --results local/two-tracks/easy/results --output results/initial100-V1-score.json
```

V2 日后独立运行后，使用对应评分命令；当前不把未运行项或旧协议失败转作 V2 成绩：

```bash
bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track V2 --recipes local/initial100-recipes.json \
  --results local/two-tracks/hard/results --output results/initial100-V2-score.json
```
