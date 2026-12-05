# Installation and layout reconstruction

## Tested environment

| Component | Tested version |
| --- | --- |
| BEHAVIOR-1K / OmniGibson | 3.9.3, source revision `e24fdcd238517d9747537deed6b06caa787e0cef` |
| NVIDIA Isaac Sim | 6.0.1.0 |
| PyTorch | 2.11.0 |
| BEHAVIOR scene/object asset bundle | 3.9.0 |
| OmniGibson robot assets | 3.8.2 |

Use the [official BEHAVIOR installation procedure](https://github.com/StanfordVL/BEHAVIOR-1K/blob/e24fdcd238517d9747537deed6b06caa787e0cef/setup.sh) and accept the simulator and asset licenses. Obtain the assets directly from their authorized source. This repository contains placement recipes, not the licensed assets or native scene snapshots.

The development setup used Linux and a 48 GB GPU. That is a tested configuration, not a minimum specification. Simulator and inference processes share GPU memory even when run separately; measure the requirements of your scene and policy.

From the repository root:

```bash
export B1K_PYTHON=/path/to/behavior-env/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data
# data contains behavior-1k-assets/ and omnigibson-robot-assets/.
"$B1K_PYTHON" -m pip install -r requirements-benchmark.txt
```

The launcher uses `local/runtime/` for simulator caches/logs. `B1K_DERIVED_CACHE_MB` controls the derived cache budget; the recorded demos used 16384 MiB. This is a cache setting, not an evaluation rule.

## Start with one episode

Reconstruct the accepted recipe without resampling test placements:

```bash
EPISODE=hotel_suite_large__cola_bottle__101
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene hotel_suite_large --episodes "$EPISODE" \
  --output local/one-task --validation-output local/one-task-load
bash scripts/fetch_dispose.sh list --root local/one-task

bash scripts/fetch_dispose.sh run --track V1 --root local/one-task \
  --episode "$EPISODE" --policy scripts/fetch_dispose_example_policy.py:HoldPolicy \
  --output results/hold-example
```

`HoldPolicy` exercises the interface and stops without solving the task. It is not a task-solving policy. A load test runs two simulation seconds of native controller hold and checks restoration, sensors, action schema, upright initialization, visibility and drift; it does not establish navigation or grasp/disposal success.

## Reconstruct all 600 layouts

```bash
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --output local/tasks \
  --validation-output local/load-tests --continue-on-failure
bash scripts/fetch_dispose.sh list --root local/tasks
```

Use new output directories. Reconstruction supports resuming complete scenes; retain failed load checks rather than selecting replacements. The accepted task IDs/layouts remain fixed.

A custom benchmark policy needs only the public simulator interface. The optional [known-goal demonstrations](DEMOS.md) additionally need the BEHAVIOR-adapted π0.5 checkpoint and matching service assets; those weights and caches must be installed separately.
