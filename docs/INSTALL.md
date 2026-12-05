# Reproduce on a new machine

Use the same software versions and fixed episode recipes to run Find2Act-Bench on your own Linux workstation or server. Paths are configured through environment variables, so the simulator, assets and policy environment can live in your preferred local directory.

## 1. Choose a workspace and install system tools

Use Linux x86_64, Conda, and an NVIDIA GPU/driver compatible with Isaac Sim 6.0 and the CUDA 13.0 PyTorch build below. The reference runs use one 48 GB GPU. Install the system tools on Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y git curl ffmpeg libgl1 libglib2.0-0

export F2A_HOME="$HOME/find2act"
mkdir -p "$F2A_HOME"
git clone --branch v1.0.2 --depth 1 \
  https://github.com/mingao-TAN/Find2Act-Bench.git \
  "$F2A_HOME/Find2Act-Bench"
cd "$F2A_HOME/Find2Act-Bench"
export F2A_ROOT="$PWD"
mkdir -p "$F2A_ROOT/upstream" "$F2A_ROOT/data"
```

## 2. Install the reference simulator environment

| Component | Version |
| --- | --- |
| Python | 3.12 |
| BEHAVIOR-1K / OmniGibson | 3.9.3, revision `e24fdcd238517d9747537deed6b06caa787e0cef` |
| NVIDIA Isaac Sim | 6.0.1.0 |
| PyTorch / torchvision / torchaudio | 2.11.0 / 0.26.0 / 2.11.0, CUDA 13.0 builds |
| BEHAVIOR assets | 3.9.0 |
| OmniGibson robot assets | 3.8.2 |

Clone the simulator, select the recorded revision, and run its installer. The installer asks you to read and accept its terms.

```bash
git clone https://github.com/StanfordVL/BEHAVIOR-1K.git \
  "$F2A_ROOT/upstream/BEHAVIOR-1K"
export B1K_SOURCE="$F2A_ROOT/upstream/BEHAVIOR-1K"
git -C "$B1K_SOURCE" checkout e24fdcd238517d9747537deed6b06caa787e0cef

export B1K_DATA_PATH="$F2A_ROOT/data"
export OMNIGIBSON_DATA_PATH="$B1K_DATA_PATH"
unset EXP_PATH CARB_APP_PATH ISAAC_PATH
cd "$B1K_SOURCE"
bash setup.sh --new-env find2act --omnigibson --bddl \
  --joylo --eval --cuda-version 12.8

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate find2act
```

The upstream installer bootstraps PyTorch 2.7 with CUDA 12.8. Align the environment with the benchmark's recorded PyTorch 2.11/CUDA 13.0 runtime:

```bash
python -m pip install --upgrade \
  torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip uninstall -y torch-cluster

cd "$F2A_ROOT"
export B1K_PYTHON="$CONDA_PREFIX/bin/python"
"$B1K_PYTHON" -m pip install -r requirements-benchmark.txt
```

The RGB-D configuration uses the standard observation path; removing the installer's optional point-cloud sampler keeps its compiled extensions aligned with the chosen PyTorch environment. JoyLo/evaluation dependencies support the optional frozen-VLA demonstration imports.

## 3. Download scene and robot assets

Download the scene/robot assets and evaluation metadata through the official OmniGibson functions. Read and accept the BEHAVIOR asset terms when prompted. These packages use the data directory selected above.

```bash
"$B1K_PYTHON" - <<'PYASSETS'
from omnigibson.utils.asset_utils import (
    download_behavior_1k_assets,
    download_omnigibson_robot_assets,
    download_2026_challenge_task_instances,
)
download_behavior_1k_assets()
download_omnigibson_robot_assets()
download_2026_challenge_task_instances()
PYASSETS
```

The evaluation package supplies `metadata/B100_task_misc.csv`, used by the official R1Pro/VLA task mapping. The resulting local structure is:

```text
data/
  behavior-1k-assets/
  omnigibson-robot-assets/
  2026-challenge-task-instances/
```

Save these settings in a local shell file and source it whenever starting a new terminal:

```bash
export F2A_ROOT=/absolute/path/to/Find2Act-Bench
export B1K_SOURCE="$F2A_ROOT/upstream/BEHAVIOR-1K"
export B1K_DATA_PATH="$F2A_ROOT/data"
export B1K_PYTHON=/absolute/path/to/conda/envs/find2act/bin/python
export B1K_CPU_THREADS=4
export B1K_DERIVED_CACHE_MB=4096
cd "$F2A_ROOT"
```

Use `B1K_DERIVED_CACHE_MB=16384` for the recorded demo cache configuration. Generated runtime files are written to `local/runtime/`.

## 4. Reconstruct and run one episode

Start with one fixed task. Reconstruction reads the accepted layout from `episodes.json` and creates native scene files on your machine.

```bash
EPISODE=hotel_suite_large__cola_bottle__101
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene hotel_suite_large --episodes "$EPISODE" \
  --output local/one-task --validation-output local/one-task-load

bash scripts/fetch_dispose.sh list --root local/one-task
bash scripts/fetch_dispose.sh run --track V1 --root local/one-task \
  --episode "$EPISODE" \
  --policy scripts/fetch_dispose_example_policy.py:HoldPolicy \
  --output results/interface-example

"$B1K_PYTHON" scripts/score_fetch_dispose.py \
  --track V1 --recipes episodes.json --results results/interface-example \
  --output submission-interface-example.json
```

`HoldPolicy` exercises the observation/action interface by holding the robot still and requesting STOP. Inspect `result.json`, `steps.jsonl` and `episode.mp4` in the output directory. To execute grasping and disposal, continue with the [frozen-VLA demonstrations](DEMOS.md), or [connect your own policy](EVALUATION.md).

## 5. Reconstruct all 600 layouts

```bash
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --output local/tasks \
  --validation-output local/load-tests --continue-on-failure
bash scripts/fetch_dispose.sh list --root local/tasks
```

Use a fresh output directory for each preparation or evaluation run. Resume preparation of complete scenes with `--resume`. Run [V1 and V2 evaluation and scoring](EVALUATION.md) after the task set is prepared.

## Configure another device

- **Different installation directories:** set `B1K_SOURCE`, `B1K_DATA_PATH` and `B1K_PYTHON` to that device's paths.
- **CPU allocation:** set `B1K_CPU_THREADS`; the runner applies it to OpenMP, MKL and OpenBLAS.
- **Disk cache:** set `B1K_DERIVED_CACHE_MB`; assets stay in the selected data directory.
- **GPU scheduling:** use one simulation process per device and size the workload using `nvidia-smi`. The batch entrypoint exposes `--startup-free-mib` and `--minimum-free-mib`; the frozen-VLA demo exposes `--vla-startup-free-mib`.
- **Policy choice:** the public environment accepts your policy through `Policy.reset()` and `Policy.act()`. Model dependencies are installed in the policy's environment; see [evaluation](EVALUATION.md).

Simulator/asset installation uses the [official BEHAVIOR setup](https://github.com/StanfordVL/BEHAVIOR-1K/blob/e24fdcd238517d9747537deed6b06caa787e0cef/setup.sh). Benchmark source and custom placement recipes use the repository [license](../LICENSE); simulator, asset and model terms are supplied by their respective upstream projects.
