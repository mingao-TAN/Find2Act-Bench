# Find2Act-Bench (F2A-Bench)

**600 indoor layouts for mobile object search, grasping and disposal.**

Find2Act-Bench defines mobile-manipulation tasks across **20 single-floor BEHAVIOR-1K scenes × 10 object categories × 3 placement seeds**. Both tracks share the same 600 layouts and task IDs. Release **v1.0.2** provides the Galaxea R1Pro reference implementation with benchmark protocol **1.0.0**.

![Find2Act-Bench schematic overview: search, navigate to a graspable pose, grasp and lift, then finish V1 with a stable hold or continue V2 through bin search, transport and disposal.](docs/images/find2act-overview.png)

## Why we built Find2Act-Bench

> “Find the cola bottle on the table and put it in the bin.”

Imagine the bottle on a table across the room, chairs along the route, and a bin somewhere else in the scene. To carry out that short instruction, a robot has to choose where to look, recognize the object, move through the room, approach the table, close its gripper around the bottle, find the bin, and carry and release the object inside. Each decision shapes the next one.

**The last meter is where navigation and manipulation meet.** The robot’s stopping position and heading determine what its cameras can see, what its arms can reach, and how much room the gripper has to act. A useful approach brings the robot to a pose that supports the next physical action. Local base corrections, grasp recovery, and coordination between the base and arms all belong to this problem.

We created Find2Act-Bench to bring this chain of decisions into one shared evaluation. **V1** follows the robot through search, approach, grasp, and a stable lift. **V2** continues through bin search, transport, and disposal. Modular navigation–manipulation systems and whole-body policies can both take on the challenge.

The 600 fixed layouts and whole-episode time budgets let researchers compare how their systems complete the same physical tasks. Shared recipes and executable workflows make those improvements reproducible on another researcher’s machine.

## Two tracks

| Track | Goal | Whole-episode wall time |
| --- | --- | --- |
| **V1 — Search & Grasp** | Find the instructed target, physically grasp it, lift it at least **10 cm**, and continuously hold grasp and lift for **2 simulation seconds**. | **600 s** |
| **V2 — Search & Dispose** | Put the instructed target fully inside the designated bin, satisfying native **Inside** and **full geometry containment**. | **1000 s** |

Each track stops immediately on success. The timer includes policy initialization, model loading/switching, inference and actions after scene loading. [Task rules](docs/RULES.md).

## Robot embodiments

The task layer defines the scene, target, bin and physical outcome. Each robot supplies its own initialization, sensors, native controllers and policy. The R1Pro implementation is the reference embodiment for the current release.

The [multi-embodiment development branch](https://github.com/mingao-TAN/Find2Act-Bench/tree/codex/embodiment-adapters) introduces robot profiles, variable observation/action schemas and scoring grouped by embodiment, with R1Pro and Fetch configurations. [Embodiment integration guide](https://github.com/mingao-TAN/Find2Act-Bench/blob/codex/embodiment-adapters/docs/EMBODIMENTS.md).

## Quickstart on a new machine

### 1. Install the runtime and assets

Clone the repository, then follow [the installation guide](docs/INSTALL.md) to prepare the tested BEHAVIOR-1K / OmniGibson environment and obtain the official assets.

```bash
git clone --branch v1.0.2 --depth 1 https://github.com/mingao-TAN/Find2Act-Bench.git
cd Find2Act-Bench

export B1K_PYTHON=/path/to/behavior-env/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data
"$B1K_PYTHON" -m pip install -r requirements-benchmark.txt
```

### 2. Reconstruct and run one episode

This creates the selected layout from the public recipe and runs the supplied controller-hold example to exercise images, observations and actions.

```bash
EPISODE=hotel_suite_large__cola_bottle__101
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene hotel_suite_large --episodes "$EPISODE" \
  --output local/one-task --validation-output local/one-task-load

bash scripts/fetch_dispose.sh run --track V1 --root local/one-task \
  --episode "$EPISODE" --policy scripts/fetch_dispose_example_policy.py:HoldPolicy \
  --output results/hold-example
```

Open `results/hold-example/episode.mp4` and `result.json` to inspect the rollout. Continue with [your own policy](docs/EVALUATION.md) or [the frozen π0.5 demos](docs/DEMOS.md).

## Evaluate your policy

Implement `Policy(config)`, `reset(observation, action_spec)` and `act(observation)`. The policy receives head RGB-D, both wrist RGB images, proprioception, relative odometry, camera calibration and the instruction, and returns a native 23-dimensional action at each step.

Reconstruct all layouts and select a track:

```bash
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --output local/tasks \
  --validation-output local/load-tests --continue-on-failure

TRACK=V1  # Set V2 for Search & Dispose.
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track "$TRACK" --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output "results/$TRACK"

"$B1K_PYTHON" scripts/score_fetch_dispose.py \
  --track "$TRACK" --recipes episodes.json --results "results/$TRACK" \
  --output "submission-$TRACK.json"
```

Each full-track score is **successful episodes / 600**. Submit the generated JSON and your policy command through the repository's **F2A-Bench result** issue template. [Policy interface and submission guide](docs/EVALUATION.md).

## Frozen π0.5 demonstrations

The released videos show the shared `office_bike__tennis_ball__202` task in **known-goal navigation mode**. Both runs execute physical base and manipulation actions in one continuous simulation episode.

| Demo | Actual wall time | 5× video | Original-speed video |
| --- | --- | --- | --- |
| V1: navigate → grasp → lift → hold | **243.72 s** | [13.94 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V1_success_5x_complete.mp4) | [69.7 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V1_success.mp4) |
| V2: navigate → grasp → carry → release into bin | **677.47 s** | [42.5 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V2_success_5x_complete.mp4) | [197.5 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V2_success.mp4) |

[![V1 successful grasp](docs/images/v1_success.png)](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V1_success_5x_complete.mp4)
[![V2 successful disposal](docs/images/v2_success.png)](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V2_success_5x_complete.mp4)

V2 uses trained Task 1 for grasping and Task 54 for disposal, with named base parking during disposal. The 5× exports retain every original source frame; V2 includes a 3-second final still to show the completed entry. [Reproduce these runs on your machine](docs/DEMOS.md).

## Dataset and files

The targets are cola bottle, coffee cup, apple, banana, cracker box, tennis ball, toothbrush, alarm clock, paper bag and computer mouse. Each scene has 30 episodes with seeds 101/202/303. Initial grid paths span 5–10 m to a coarse grasp goal and 3–8 m from pick to bin.

- `episodes.json`, `scenes.json`: fixed recipes and the single-floor scene suite.
- `scripts/`, `configs/`: reconstruction, policy interface, evaluation and scoring.
- `docs/`: installation, task rules and reproducible commands.
- `optional/known_goal_demo/`: frozen π0.5 runtime setup and notices.

Native reconstruction and stationary-hold results for all 600 layouts are provided in [load_validation.json](load_validation.json). The released demonstrations document execution on the tennis-ball layout. The public scene suite includes scenes used during development.

Code and custom recipes use [LICENSE](LICENSE). Install the official simulator/assets and optional model dependencies under their respective upstream terms.
