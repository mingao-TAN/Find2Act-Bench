# Find2Act-Bench (F2A-Bench)

*Find2Act: A Benchmark for Object Search, Grasping, and Disposal*

Find the instructed object in an indoor scene and complete one of two tracks:
**V1 — Search & Grasp**, or **V2 — Search & Dispose**.
This is an independent research benchmark built on BEHAVIOR-1K and OmniGibson.

This package is a **release candidate**. Native reconstruction and two-second
stationary-hold load checks passed for all 600 episodes: 595 retained checks and
five diagnostic reruns. The current frozen-VLA baseline runs **V1 only** on the
fixed 100-episode subset; V2 is paused. No complete initial-100 score is available.
Read `release_status.json` for the available results.

## Task and score

- **20 single-floor scenes × 10 object categories × 3 placement seeds = 600 episodes.**
- V1 and V2 share these exact 600 layouts and IDs; each track is scored separately.
- Each scene has 30 episodes; seeds are 101, 202 and 303.
- Targets: cola bottle, coffee cup, apple, banana, cracker box, tennis ball,
  toothbrush, alarm clock, paper bag and computer mouse.
- Robot: Galaxea R1Pro, physical grasping, 23 native controller actions at 30 Hz.
- The initial grid-path distance to a coarse grasp pose is 5–10 m; the path from
  that pose to a coarse bin pose is 3–8 m. These are initialization distances,
  not an optimal manipulation-path or SPL reference.
- At the start, the target and bin have zero instance-mask pixels in all three
  robot cameras. Target/bin coordinates, segmentation and the scene map are
  available to initialization/evaluation only, not to the policy.

| Track | Success condition | Real wall-clock limit |
| --- | --- | --- |
| V1 — Search & Grasp | Physically grasp the named target, lift it at least **10 cm above its initial height**, and continuously maintain the grasp and lift for **2 simulation seconds**. | **600 seconds** |
| V2 — Search & Dispose | Put the named target fully inside the designated bin, satisfying both native OmniGibson `Inside` and full geometry containment. | **1000 seconds** |

Success ends the episode immediately. V2 has no extra lift, release or dwell
requirement. Neither track needs a separate STOP action after success or imposes
a grasp-attempt cap. STOP before success is a failure. Robot and object movement must use real actions;
post-initialization teleportation or artificial grasp constraints are excluded.

The timer starts after scene loading and initial sensor validation, before
policy initialization. Model loading, switching, inference, execution and
in-episode recording share the track's whole-episode budget. There are no phase or
simulation-time limits. Final video flushing and cleanup are outside the budget.

Each track's main score is **successful episodes / 600**. Missing episodes and execution
errors count as failures. Report scene/category results and mean wall-clock time
for successful episodes, together with hardware and model details. Keep V1 and
V2 results in separate directories. The current fixed-100 V1 run provides an initial
subset result, not the complete 600-episode score. Historical 600-second disposal
runs retain their old protocol and are not new V1 or V2 results.

The legacy `easy`/`hard` names remain compatible aliases for V1/V2.

The scene suite has been used during development; this version does not claim
strict unseen-scene generalization or certify foundation-model pretraining
exposure. Use disjoint development data, including `house_double_floor_lower`,
for method development rather than tuning on the 600 evaluation episodes.

## Install the simulator and assets

Follow the [official BEHAVIOR-1K installation procedure](https://github.com/StanfordVL/BEHAVIOR-1K/blob/e24fdcd238517d9747537deed6b06caa787e0cef/setup.sh)
and accept its asset and simulator terms. Use the tested versions:

- BEHAVIOR-1K / OmniGibson **3.9.3**, revision
  `e24fdcd238517d9747537deed6b06caa787e0cef`.
- NVIDIA Isaac Sim **6.0.1.0** and PyTorch **2.11.0**.
- BEHAVIOR asset bundle **3.9.0** and OmniGibson robot assets **3.8.2**.

Participants install the licensed assets themselves. This package contains code
and custom placement parameters, not meshes, textures, keys, asset maps or full
scene snapshots. The benchmark MIT license does not replace third-party terms.
The tested setup uses Linux and a 48 GB GPU; the complete suite has not been
validated on a 24 GB GPU.

From the package root, set these three paths to your installation:

```bash
export B1K_PYTHON=/path/to/behavior/environment/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data
# data/ contains behavior-1k-assets/ and omnigibson-robot-assets/.
"$B1K_PYTHON" -m pip install -r requirements-benchmark.txt
```

Generated simulator caches and logs use `local/runtime/`. The default derived
cache budgets are 1024 MiB for large chunks and 128 MiB for small chunks. For
faster loading when disk space permits, set `B1K_DERIVED_CACHE_MB=4096`.

## Start with one episode

Use the accepted placements in `episodes.json`; do not resample test layouts.
The preparation command restores A/B/C positions, the robot root/joints and
recorded furniture-placement deltas using your installed assets.

This first run reconstructs only one episode, performs its two-second load test,
runs the supplied hold-only policy, and exercises the submission scorer:

```bash
EPISODE=hotel_suite_large__cola_bottle__101
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene hotel_suite_large --episodes "$EPISODE" \
  --output local/one-task --validation-output local/one-task-load

bash scripts/fetch_dispose.sh list --root local/one-task

bash scripts/fetch_dispose.sh run --track V1 --root local/one-task \
  --episode "$EPISODE" \
  --policy scripts/fetch_dispose_example_policy.py:HoldPolicy \
  --output results/hold-example

bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track V1 --recipes episodes.json --results results/hold-example \
  --output submission-hold-example.json
```

The hold policy stops without solving the task. Its example submission has one
submitted episode, 599 missing episodes and a success rate of zero; it verifies
the interface, not grasping performance. `list` shows reconstructed local tasks.
All 600 public task IDs are also present in `episodes.json`.

Each smoke task executes two simulation seconds of real controller hold actions.
`load_test_passed` covers saved-pose restoration, three RGB cameras/depth,
61-dimensional proprioception, the 23-dimensional action interface, an upright
start, initially hidden target/bin, at most 5 cm hold drift and bin-floor
placement. Recomputed target `OnTop` is saved in `hold_layout_check` and marked
`support_predicate_is_diagnostic=true`; it is diagnostic rather than a load-pass
condition. The generation-time support screen remains in place. Loading does
not establish navigation, grasping or disposal success.

Use a new output directory for each run. `--resume` reuses complete scenes;
with `--continue-on-failure`, completed failures are retained as failures. Move
partial scene task/test folders aside before retrying interrupted preparation.
Preparation is serial by default and checks GPU memory; separate processes do
not isolate GPU memory.

For the complete task set, use separate new directories:

```bash
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --output local/tasks \
  --validation-output local/load-tests --continue-on-failure
bash scripts/fetch_dispose.sh list --root local/tasks
```

## Run a policy

Implement `Policy(config)`, `reset(observation, action_spec)` and
`act(observation)`. Reset all episode-specific maps, memory and action buffers
between episodes. `act` returns:

```python
{"action": action_23, "stop": False, "phase": "SEARCH TARGET"}
```

Observations contain head RGB-D, left/right wrist RGB (256×256), 61-dimensional
proprioception, relative odometry, head-camera calibration, instruction and
simulation time. Read controller indices and the hold action from `action_spec`.
For chunked policies, return one buffered native action per simulation step.
Local base adjustments are allowed.

```bash
bash scripts/fetch_dispose.sh run --track V1 --root local/tasks \
  --episode hotel_suite_large__cola_bottle__101 \
  --policy /path/to/agent.py:Policy --policy-config policy.json \
  --output results/hotel_suite_large__cola_bottle__101
```

`fetch_dispose_example_policy.py:HoldPolicy` demonstrates the interface only.
The core benchmark accepts your own policy through this interface. The optional
organizer baseline uses custom UKGNav + frozen π0.5 and needs separately supplied
UKGNav source/runtime, services and weights. The private custom UKGNav source is
not bundled; this dependency does not apply to your own policy. See
[INITIAL_BASELINE.md](INITIAL_BASELINE.md) for the fixed-100 subset and setup.

## Evaluate and submit

Run the same policy once on every fixed episode. Preserve successes, failures,
action logs and videos rather than choosing the best of repeated attempts.

```bash
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track V1 --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output results/V1

bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track V1 --recipes episodes.json --results results/V1 \
  --output submission-V1.json
```

V2 is a separate evaluation. The maintainer's current initial run leaves it paused;
participants can explicitly select it with these commands:

```bash
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track V2 --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output results/V2

bash scripts/behavior6_python.sh scripts/score_fetch_dispose.py \
  --track V2 --recipes episodes.json --results results/V2 \
  --output submission-V2.json
```

The batch evaluator accepts `--startup-free-mib` and `--minimum-free-mib`
(defaults: 28000 and 6000). These are adjustable engineering budgets for scene
startup and stopping the runner's own worker, not official hardware requirements.
Choose them from your measured scene/policy memory use. They do not change the
600/1000-second track budget. Direct `--scene` execution does not impose these
batch-scheduling gates.

Runs save `result.json`, `steps.jsonl`, `episode.mp4`, `action_spec.json` and
RGB/depth observations. The scorer rejects load-only results, duplicate IDs,
protocol mismatches and inconsistent success claims. Missing tasks remain in
the denominator.

After public release, submit the track-specific submission JSON using the repository's
**F2A-Bench result** issue template. Include policy code/version, configuration,
checkpoint location and usage terms, training data, compute details and links to
per-episode results. Do not upload licensed assets or `scene.json` snapshots.
Self-reported results remain separate from organizer reruns.
