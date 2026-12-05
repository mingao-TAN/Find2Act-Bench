# Find2Act-Bench (F2A-Bench)

**Shared search-to-grasp and search-to-dispose tasks for mobile manipulators.**

Find2Act-Bench separates **shared physical tasks**, a **RobotProfile** for each embodiment, and a **policy matched to that robot**. Its **20 single-floor BEHAVIOR-1K scenes × 10 object categories × 3 placement seeds** provide 600 shared task layouts per track.

Release **v1.0.2** provides a [reference implementation](docs/INSTALL.md) under benchmark protocol **1.0.0**. The [RobotProfile adapter interface](https://github.com/mingao-TAN/Find2Act-Bench/blob/codex/embodiment-adapters/docs/EMBODIMENTS.md) connects the shared tasks to each embodiment's native sensing and control.

![Find2Act-Bench overview: multiple embodiments connect native observations and actions through RobotProfile adapters to complete shared search, grasp and disposal tasks.](docs/images/find2act-overview-v3.png)

## Why we built Find2Act-Bench

> “Find the cola bottle on the table and put it in the bin.”

Imagine the bottle on a table across the room, chairs along the route, and a bin somewhere else in the scene. To carry out that short instruction, a robot has to choose where to look, recognize the object, move through the room, approach the table, close its gripper around the bottle, find the bin, and carry and release the object inside. Each decision shapes the next one.

**The last meter is where navigation and manipulation meet.** The robot’s stopping position and heading determine what its cameras can see, what its arms can reach, and how much room the gripper has to act. A useful approach brings the robot to a pose that supports the next physical action. Local base corrections, grasp recovery, and coordination between the base and arms all belong to this problem.

We created Find2Act-Bench to bring this chain of decisions into one shared evaluation. **V1** follows the robot through search, approach, grasp, and a stable lift. **V2** continues through bin search, transport, and disposal. Modular navigation–manipulation systems and whole-body policies can both take on the challenge.

The 600 fixed layouts and whole-episode time budgets let researchers compare how their systems complete the same physical tasks. Shared recipes and executable workflows make those improvements reproducible on another researcher’s machine.

## Two tracks

| Track | Goal | Whole-episode wall time |
| --- | --- | --- |
| **V1 — Search & Grasp** | Find the instructed target, physically grasp it, lift it at least **10 cm above its initial height**, and continuously hold grasp and lift for **2 simulation seconds**. | **600 s** |
| **V2 — Search & Dispose** | Put the instructed target fully inside the designated bin, satisfying native **Inside** and **full geometry containment**. | **1000 s** |

Each track stops immediately on success. The timer includes policy initialization, model loading/switching, inference and actions after scene loading. [Task rules](docs/RULES.md).

## Robot embodiments

The same household task can be carried out by platforms with different ways of moving, seeing and grasping. Find2Act-Bench connects those platforms through a common task layer and a profile for each embodiment:

| Layer | Role |
| --- | --- |
| **Shared task** | Scene, instructed target, designated bin, physical success conditions and the V1/V2 wall-clock budgets. |
| **RobotProfile** | Initialization and grasp feedback, **native observations** from the available sensors, and **native actions** through the platform's controller groups. |
| **Body-appropriate policy** | Maps native observations to native actions, using modular navigation/manipulation or a whole-body policy. |

**Embodiment A, Embodiment B and a custom platform** each provide their own profile. Cameras, calibration, proprioception and action dimensions belong to that profile; the task goal stays shared. Local base adjustments remain part of manipulation.

Start with the [reference implementation](docs/INSTALL.md), then use the [RobotProfile integration guide](https://github.com/mingao-TAN/Find2Act-Bench/blob/codex/embodiment-adapters/docs/EMBODIMENTS.md) to connect another platform. The [adapter development branch](https://github.com/mingao-TAN/Find2Act-Bench/tree/codex/embodiment-adapters) contains the profile configurations, variable observation/action interfaces and profile-grouped scoring.

Report results **by RobotProfile** so that policy comparisons share the same embodiment, sensing and controller configuration. Cross-embodiment tables describe the complete robot–policy system, including its footprint, reach and sensors. The shared V1/V2 task rules and 600/1000-second budgets remain the same.

## Reference quickstart: R1Pro on a new machine

### 1. Install the runtime and assets

Clone the repository, then follow [the installation guide](docs/INSTALL.md) to prepare the R1Pro reference runtime and official BEHAVIOR-1K / OmniGibson assets.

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

Implement `Policy(config)`, `reset(observation, action_spec)` and `act(observation)`. In the **R1Pro reference profile**, observations include head RGB-D, both wrist RGB images, **61-dimensional proprioception**, relative odometry, calibration and the instruction; each step uses a **23-dimensional native action**.

Additional embodiments use the sensors, proprioception and native action specification supplied by their RobotProfile. Pair each profile with a policy that understands that body's observation and control interfaces.

For the R1Pro reference run, reconstruct all layouts and select a track:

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

Each full-track score is **successful episodes / 600**. Compare and submit results within the chosen RobotProfile; the embodiment-adapters scorer includes the profile identity for multi-embodiment runs. Submit the generated JSON and your policy command through the repository's **F2A-Bench result** issue template. [Policy interface and submission guide](docs/EVALUATION.md).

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

The targets are cola bottle, coffee cup, apple, banana, cracker box, tennis ball, toothbrush, alarm clock, paper bag and computer mouse. Each scene has 30 episodes with seeds 101/202/303. The reference recipes use initial grid paths of 5–10 m to a coarse grasp goal and 3–8 m from pick to bin. Additional profiles retain the shared object/bin layouts and report their own path measurements.

- `episodes.json`, `scenes.json`: fixed recipes and the single-floor scene suite.
- `scripts/`, `configs/`: reconstruction, policy interface, evaluation and scoring.
- `docs/`: installation, task rules and reproducible commands.
- `optional/known_goal_demo/`: frozen π0.5 runtime setup and notices.

Native reconstruction and stationary-hold results for all 600 layouts are provided in [load_validation.json](load_validation.json). The released demonstrations document execution on the tennis-ball layout. The public scene suite includes scenes used during development.

Code and custom recipes use [LICENSE](LICENSE). Install the official simulator/assets and optional model dependencies under their respective upstream terms.
