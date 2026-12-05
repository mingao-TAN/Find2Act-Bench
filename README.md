# Find2Act-Bench (F2A-Bench)

**Object search, grasping, and disposal with a mobile manipulator.**

Find2Act-Bench v1.0.0 provides **20 single-floor scenes × 10 target categories × 3 placement seeds = 600 fixed episodes per track**, built on BEHAVIOR-1K / OmniGibson with the Galaxea R1Pro. V1 and V2 share the same layouts and task IDs.

| Track | Success | Whole-episode wall-clock limit |
| --- | --- | --- |
| **V1 — Search & Grasp** | Find the instructed object, physically grasp it, lift it at least **10 cm above its initial height**, and continuously maintain grasp and lift for **2 simulation seconds**. | **600 s** |
| **V2 — Search & Dispose** | Put the instructed object fully inside the designated bin: native **Inside** and **full geometry containment** must both hold. | **1000 s** |

Success ends the episode immediately. There are no phase time limits. Scene loading is outside the timer; policy initialization, model loading/switching, inference and actions are inside it. See [rules](docs/RULES.md).

The ten categories are cola bottle, coffee cup, apple, banana, cracker box, tennis ball, toothbrush, alarm clock, paper bag and computer mouse. Each scene contributes 30 layouts. The initial grid path to a coarse grasp pose is 5–10 m; the coarse pick-to-bin path is 3–8 m.

## Successful demonstrations

These are **known-goal demonstrations**, using oracle navigation goals. They demonstrate physical execution on a shared benchmark task, not unknown-target search scores.

| Demo | Actual wall time | Watch / download | Original-speed video |
| --- | --- | --- | --- |
| V1: navigate → grasp → lift → hold | **243.72 s** | [5×, 13.94 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V1_success_5x_complete.mp4) | [1×, 69.7 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V1_success.mp4) |
| V2: navigate → grasp → carry → release into bin | **677.47 s** | [5× + final hold, 42.5 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V2_success_5x_complete.mp4) | [1×, 197.5 s](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V2_success.mp4) |

[![V1 successful grasp](docs/images/v1_success.png)](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V1_success_5x_complete.mp4)
[![V2 successful disposal](docs/images/v2_success.png)](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.0/V2_success_5x_complete.mp4)

The corrected 5× exports retain every original video frame. V2 adds a clearly described **3-second still of the true final frame** so that the completed disposal remains visible. No separate trial or debug footage is inserted. Frozen π0.5 controls the grasp and disposal; V2 uses trained Task 1 → Task 54 conditions for this case-specific transfer. [Control details, results and reproduction](docs/DEMOS.md).

## Current baseline results

The initial unknown-target-search baseline is **paused**, with the following V1 progress on the fixed 100-episode subset:

| Completed episodes | Successes | Completed-episode success rate | Failure endpoint |
| --- | --- | --- | --- |
| **37** | **0** | **0/37 = 0%** | 36 target-search timeouts; 1 VLA-grasp timeout |

One additional episode was manually interrupted and is excluded from this progress denominator; 62 have not been attempted. This is **neither a completed 100-episode result nor a 600-episode leaderboard score**. V2 has no full unknown-target-search baseline score. The known-goal successes above are separate. [Public episode records and baseline setup](docs/BASELINE.md).

All 600 layouts passed native reconstruction and a two-second stationary hold test. This establishes loadability, not completion of all 600 navigation/manipulation tasks. See [load checks](load_validation.json). The scene suite includes development-exposed scenes; this release makes no strict unseen-scene claim.

## Run the benchmark

Participants install the licensed simulator/assets themselves. No BEHAVIOR asset files, scene snapshots, credentials or model weights are redistributed. The core benchmark accepts your own policy; it does not require the maintainer's private custom UKGNav source.

1. [Install the tested runtime and assets](docs/INSTALL.md).
2. Reconstruct the fixed layouts from `episodes.json`.
3. [Implement a policy, evaluate and score each track](docs/EVALUATION.md).

```bash
export B1K_PYTHON=/path/to/behavior-env/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data
"$B1K_PYTHON" -m pip install -r requirements-benchmark.txt

bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --output local/tasks \
  --validation-output local/load-tests --continue-on-failure

# Select V1 or V2; use a fresh results directory for each track/run.
TRACK=V1
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track "$TRACK" --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output "results/$TRACK"
python scripts/score_fetch_dispose.py \
  --track "$TRACK" --recipes episodes.json --results "results/$TRACK" \
  --output "submission-$TRACK.json"
```

The full-track score uses **600 fixed episodes** as its denominator, including missing/unsuccessful episodes. Keep successes and failures, reset policy memory between episodes, and do not select the best of repeated attempts. Submit the scorer's JSON and method details with the repository's **F2A-Bench result** issue template. [Submission requirements](docs/EVALUATION.md#submission).

## Contents and license

- `episodes.json`, `scenes.json`: fixed placement recipes and the single-floor scene suite.
- `scripts/`, `configs/`: reconstruction, policy interface, evaluation and scoring.
- `docs/`: rules, installation, partial baseline records and demo reproduction.
- `optional/known_goal_demo/`: optional frozen π0.5 service adapter and notices.

Benchmark code and custom recipes are distributed under [LICENSE](LICENSE). Third-party simulator/assets, optional runtime code and model terms remain applicable; see their upstream licenses and the optional adapter's notices.
