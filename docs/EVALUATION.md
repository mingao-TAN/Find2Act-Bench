# Connect a policy, evaluate and submit

After [installing the runtime](INSTALL.md) and preparing `local/tasks`, use the same entrypoints on your device for V1 and V2. Select the track, run your policy, and produce a submission JSON with the scorer.

## 1. Implement the policy interface

Start from [`fetch_dispose_example_policy.py`](../scripts/fetch_dispose_example_policy.py). Implement:

```python
class Policy:
    def __init__(self, config):
        ...

    def reset(self, observation, action_spec):
        # Initialize this episode's memory, maps and action chunks.
        ...

    def act(self, observation):
        return {"action": action_23, "stop": False, "phase": "SEARCH TARGET"}
```

`observation` provides head RGB-D, left/right wrist RGB, 61-dimensional proprioception, relative odometry, head-camera calibration and the instruction. `action_spec` supplies the named controller groups, action dimensions and native hold action. Return one 23-dimensional native action at each simulation step. For a chunked VLA, buffer the predicted chunk and emit one action per step.

The evaluator uses simulator state to detect task completion. `stop=True` requests episode termination; `phase` labels the video and logs. V1 and V2 share a continuous whole-episode wall-clock budget covering policy initialization, model loads/switches, inference and execution.

## 2. Run a single task

Set your paths in the device's shell configuration from the installation guide. In this example, `agent.py` defines `Policy`, and `policy.json` contains its configuration.

```bash
bash scripts/fetch_dispose.sh run --track V1 --root local/tasks \
  --episode hotel_suite_large__cola_bottle__101 \
  --policy /absolute/path/to/agent.py:Policy \
  --policy-config /absolute/path/to/policy.json \
  --output results/one-task-V1
```

Use `--track V2` for disposal. The public track names are V1 and V2; `easy` and `hard` remain compatibility aliases. Each run writes `result.json`, `steps.jsonl`, `episode.mp4`, the action schema and observation recordings. Use these outputs to inspect the policy's navigation, grasping and disposal behavior.

For the included frozen π0.5 workflow, follow [the V1/V2 demo commands](DEMOS.md).

## 3. Evaluate and score a complete track

Choose V1 or V2 and a fresh results directory:

```bash
TRACK=V1
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track "$TRACK" --root local/tasks \
  --policy /absolute/path/to/agent.py:Policy \
  --policy-config /absolute/path/to/policy.json \
  --output "results/$TRACK"

"$B1K_PYTHON" scripts/score_fetch_dispose.py \
  --track "$TRACK" --recipes episodes.json --results "results/$TRACK" \
  --output "submission-$TRACK.json"
```

Repeat with `TRACK=V2` to obtain its separate submission. The evaluator reuses each loaded scene for its fixed tasks. `--startup-free-mib` and `--minimum-free-mib` configure batch scheduling for your GPU/policy memory use.

The scorer reports results against the 600 fixed episode IDs. Keep all outcomes in the results directory; missing/interrupted episodes contribute no successes to that denominator. The scorer checks task IDs, track/timing consistency and the successful completion predicates. Known-goal demonstrations are displayed separately from unknown-target-search submissions.

## 4. Share the result

Open an **F2A-Bench result** issue and attach one scorer-produced JSON per track. Provide the files another researcher needs to run your method on their device:

- policy repository/version, configuration and complete command;
- model/checkpoint source and usage terms;
- training data and scene exposure;
- hardware, runtime versions and inference arrangement;
- per-episode results plus representative videos and logs.

Share benchmark outputs and obtain the simulator/assets through their upstream installation process. The repository's issue template includes the result fields and reproduction details. Results are listed as self-reported until reproduced by the organizers.
