# Policy interface, evaluation and submission

## Policy interface

Implement `Policy(config)`, `reset(observation, action_spec)` and `act(observation)`. Reset episode-specific maps, memory and action chunks in `reset`. Return one native action per simulation step:

```python
{"action": action_23, "stop": False, "phase": "SEARCH TARGET"}
```

The optional `phase` is a diagnostic label, not a stage budget. The evaluator determines success from simulator state. Calling STOP before success ends in failure. Buffered VLA/action-chunk policies should emit one action from the chunk at a time.

Test one task with a fresh directory:

```bash
bash scripts/fetch_dispose.sh run --track V1 --root local/tasks \
  --episode hotel_suite_large__cola_bottle__101 \
  --policy /path/to/agent.py:Policy --policy-config policy.json \
  --output results/one-task-V1
```

Use `--track V2` for disposal. `easy`/`hard` remain compatible aliases; public names are V1/V2.

## Full V1 evaluation

```bash
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track V1 --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output results/V1
python scripts/score_fetch_dispose.py \
  --track V1 --recipes episodes.json --results results/V1 \
  --output submission-V1.json
```

## Full V2 evaluation

```bash
bash scripts/behavior6_python.sh scripts/evaluate_fetch_dispose.py \
  --track V2 --root local/tasks --policy /path/to/agent.py:Policy \
  --policy-config policy.json --output results/V2
python scripts/score_fetch_dispose.py \
  --track V2 --recipes episodes.json --results results/V2 \
  --output submission-V2.json
```

The batch evaluator reuses a scene between its fixed episodes. `--startup-free-mib` and `--minimum-free-mib` are adjustable scheduling settings, not benchmark hardware requirements or changes to the 600/1000-second rule. Choose them for the measured memory use of your runtime/policy.

The scorer uses the fixed recipe list as its denominator. Missing/interrupted episodes remain missing/non-successful in a full 600-task submission. Load-only or known-goal results are not policy submissions. Duplicate IDs, mismatched protocols/timing and inconsistent success predicates are rejected.

Outputs include `result.json`, `steps.jsonl`, `episode.mp4`, the action schema and observation recordings. Keep failures and errors. The [initial fixed-100 subset](BASELINE.md) is useful for an initial report but must be labeled as a subset.

## Submission

Open an **F2A-Bench result** issue with one scorer-produced submission JSON per track. Include:

- policy source/version, configuration and executable command;
- checkpoint location and usage terms;
- training/fine-tuning data and known scene exposure;
- compute/runtime details and inference arrangement;
- links to per-episode results, successful/failed videos and logs.

Do not upload licensed meshes, textures, keys or full `scene.json` snapshots. Results are self-reported until an organizer rerun confirms them. The current maintainer [0/37 partial V1 result](BASELINE.md) and known-goal demo successes are reported separately.
