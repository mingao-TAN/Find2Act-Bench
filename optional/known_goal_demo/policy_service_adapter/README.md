# 作者 π0.5 Docker 运行时适配

本目录提供作者公开镜像
`ghcr.io/vivekchandra1324/b1k-pi05-policy:135199` 中的完整源码适配，
以 `author-runtime.patch` 形式分发。它基于
[`wensi-ai/openpi`](https://github.com/wensi-ai/openpi) 的
`0cc8e355f7bac0976db1cc3139b1ff0379feea60`，包含镜像提取目录的全部
19 个源码文件差异，而不是仅有服务接口的摘录。
**核心 benchmark 环境、自定义策略接口和评分入口不依赖此可选运行时。**

补丁包含模型的辅助 stage head、state/action 分别归一化、R1Pro 三相机与
本体键映射、100 个训练任务 prompt、按请求 task ID 切换、chunk 接口和
keepalive 设置。作者源码中的训练配置与相关定义一并保留，用来保持所发布
checkpoint 的模型树和数值行为；当前 Demo 不执行训练。
这些文件来自作者镜像，不来自维护者后来修改的本地训练工作树。

## 准备源码与推理环境

在 benchmark 发布包根目录执行；需要 Git、uv 和支持作者 JAX/CUDA 依赖的环境。
指定 base 版本提供其余源码、`pyproject.toml`、`uv.lock` 和 `openpi-client`。

```bash
export BENCHMARK_ROOT="$PWD"
export B1K_PI05_SOURCE="$BENCHMARK_ROOT/upstream/pi05-author-runtime"
git clone https://github.com/wensi-ai/openpi.git "$B1K_PI05_SOURCE"
git -C "$B1K_PI05_SOURCE" checkout 0cc8e355f7bac0976db1cc3139b1ff0379feea60
git -C "$B1K_PI05_SOURCE" apply \
  "$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/author-runtime.patch"

cd "$B1K_PI05_SOURCE"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
cd "$BENCHMARK_ROOT"

export B1K_PI05_PYTHON="$B1K_PI05_SOURCE/.venv/bin/python"
export B1K_PI05_SERVE_ENV="$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/serve.env"
export B1K_PI05_GRIPPER_TABLE="$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/gripper_table.json"
export B1K_PI05_CHECKPOINT=/path/to/pi05-behavior-2026-dexterity/checkpoint
export OPENPI_DATA_HOME=/path/to/prepared-openpi-cache
```

随后按上级 README 的已知目标 Demo 命令执行。模型权重从
[作者 Hugging Face 仓库](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity)
合法取得，本地方案使用 revision
`2b977b566a0da8febeb5629b8ea17ee7ea23eebd`。
权重、checkpoint 的归一化资产及 tokenizer 缓存不在本包中；先按作者说明
准备完整，服务运行时不会临时联网补齐。不能替换成通用 π0.5 Base。
这里已打包完整作者源码差异，但尚未在新的外部环境重新安装并启动模型验证。

`serve.env` 和 `gripper_table.json` 直接来自公开镜像的 serving 目录，前者
只有模型设置开关，不含私人路径或凭据。必须在模型创建前加载该环境：
辅助 stage head 开启；state 使用 quantile、actions 使用 z-score 归一化；
correlated noise 关闭。不要只应用服务接口而漏掉模型及归一化定义。

## 作者默认动作后处理

参数保持冻结，但执行动作不等于全部未经处理的原始模型预测：

- 作者默认将预测的 26 步动作压缩为 20 步，插值重采样，并相应缩放底盘速度。
- 作者默认启用夹爪保护表。符合规则时，可以把整段预测替换为保持姿态和打开
  夹爪的命令；是否触发应查看实际服务日志。

这些是作者镜像的默认推理设置，不是本 benchmark 新增的抓取策略。
上级 Demo 的导航速度系数只调整导航控制器指令，不会额外缩放 VLA 动作。
完整 UKGNav 搜索策略的私有依赖不包含在此可选服务源码包中。已测的 V1 部分进度另见 [基线报告](../../../docs/BASELINE.md)，不代表完整 100/600 项成绩。

版权来源和改动归属见 `NOTICE`，源码许可见 `LICENSE`；模型相关 Gemma 条款
另附 `LICENSE_GEMMA.txt`，适用时仍须遵守模型作者及各组件条款。
