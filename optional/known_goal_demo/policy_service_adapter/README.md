# Prepare the author-matched π0.5 inference runtime

Use this runtime for the released frozen-VLA demonstrations. It combines the pinned [wensi-ai/openpi](https://github.com/wensi-ai/openpi) source with the 19-file patch from the author's public image `ghcr.io/vivekchandra1324/b1k-pi05-policy:135199`.

The runtime provides the checkpoint's model structure, R1Pro three-camera/proprioception mapping, per-task prompts, state/action normalization and 20-action serving chunks.

## 1. Create the runtime environment

Start from the Find2Act-Bench repository root after completing the simulator installation. The policy runs in its own Python environment:

```bash
export BENCHMARK_ROOT="$PWD"
"$B1K_PYTHON" -m pip install uv
export B1K_PI05_SOURCE="$BENCHMARK_ROOT/upstream/pi05-author-runtime"
git clone https://github.com/wensi-ai/openpi.git "$B1K_PI05_SOURCE"
git -C "$B1K_PI05_SOURCE" checkout 0cc8e355f7bac0976db1cc3139b1ff0379feea60
git -C "$B1K_PI05_SOURCE" apply \
  "$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/author-runtime.patch"

cd "$B1K_PI05_SOURCE"
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen
GIT_LFS_SKIP_SMUDGE=1 uv pip install --python "$B1K_PI05_SOURCE/.venv/bin/python" --no-deps -e .
cd "$BENCHMARK_ROOT"
```

## 2. Prepare the checkpoint and caches

Download the [BEHAVIOR-adapted checkpoint](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity) at the recorded revision. The complete snapshot contains the Orbax parameters, action/state normalization statistics, and serving configuration. Obtain it under the model's usage terms:

```bash
export B1K_PI05_PYTHON="$B1K_PI05_SOURCE/.venv/bin/python"
export F2A_PI05_MODEL_DIR="$BENCHMARK_ROOT/models/pi05-behavior-2026-dexterity"
export OPENPI_DATA_HOME="$BENCHMARK_ROOT/models/openpi-cache"

"$B1K_PI05_PYTHON" - <<'PYMODEL'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="VivekChandra/pi05-behavior-2026-dexterity",
    revision="2b977b566a0da8febeb5629b8ea17ee7ea23eebd",
    local_dir=os.environ["F2A_PI05_MODEL_DIR"],
)
PYMODEL

mkdir -p "$OPENPI_DATA_HOME/big_vision"
curl --fail --location --retry 5 \
  https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  --output "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"

export B1K_PI05_CHECKPOINT="$F2A_PI05_MODEL_DIR/checkpoint"
export B1K_PI05_SERVE_ENV="$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/serve.env"
export B1K_PI05_GRIPPER_TABLE="$BENCHMARK_ROOT/optional/known_goal_demo/policy_service_adapter/gripper_table.json"
```

Keep these variables in your device's local shell configuration. `B1K_PI05_CHECKPOINT` points to the `checkpoint/` subdirectory, which includes `assets/behavior-1k/2026-challenge-rgb224/norm_stats.json`. The tokenizer cache path above matches the serving runtime's `gs://big_vision/paligemma_tokenizer.model` lookup.

The included `serve.env` loads the checkpoint's settings before model creation: auxiliary stage head enabled, quantile state normalization, z-score action normalization and isotropic flow-matching noise. `scripts/serve_policy.sh` sources these settings and starts the service with the selected checkpoint and gripper table. It uses the prepared local model/cache files in offline mode.

## 3. Run the demonstrations

Continue with the [V1/V2 commands](../../../docs/DEMOS.md). The runner starts its own inference process on port 8000 and records startup/inference events under `frozen_policy/`.

The author-default serving stack resamples 26 predicted actions into 20, scales base velocity accordingly and applies the gripper safeguard table. Those settings are used by the reference demos. The demo's navigation speed options apply to the upstream navigation controller, while VLA predictions use the serving stack's action mapping.

## Source and licenses

The patch includes the author's model/stage-head definitions, normalization, task mapping and serving changes. Source attribution is recorded in `NOTICE`; source terms are in `LICENSE`, and model-related Gemma terms are in `LICENSE_GEMMA.txt`. Obtain the checkpoint and model caches under their respective terms.
