# Optional frozen-VLA known-goal demonstrations

The released successful demonstrations use the formal `office_bike__tennis_ball__202` layout. V1 completes a real grasp/lift/hold; V2 completes real grasp, native transport and frozen-model release into the bin, without IK or object-pose edits.

See [full demo details, video downloads and executable commands](../../docs/DEMOS.md). V2 uses live trained Task 1 → Task 54 conditions with named base parking; this is a case-specific transfer, not a guaranteed generic Place Skill. Oracle navigation makes these demonstrations ineligible as unknown-target-search scores.

Prepare the [author's matching π0.5 inference runtime](policy_service_adapter/README.md) after installing the simulator/assets. Set your own environment paths:

```bash
export B1K_PYTHON=/path/to/behavior-env/bin/python
export B1K_SOURCE=/path/to/BEHAVIOR-1K
export B1K_DATA_PATH=/path/to/data
export B1K_PI05_SOURCE=/path/to/pi05-author-runtime
export B1K_PI05_PYTHON=/path/to/pi05-env/bin/python
export B1K_PI05_SERVE_ENV="$PWD/optional/known_goal_demo/policy_service_adapter/serve.env"
export B1K_PI05_GRIPPER_TABLE="$PWD/optional/known_goal_demo/policy_service_adapter/gripper_table.json"
export B1K_PI05_CHECKPOINT=/path/to/pi05-behavior-2026-dexterity/checkpoint
export OPENPI_DATA_HOME=/path/to/prepared-openpi-cache
```
 Checkpoint weights and tokenizer/normalization assets are separate dependencies. The demo calls the frozen inference service directly and does not run private UKGNav or Ollama.

`navigation_recipe.json` is a navigation-goal example for the tennis-ball task. The exact V1 and V2 recipes are also provided under `configs/`; they change navigation goals, not the initialized task layout. Use the commands in the demo guide rather than historical IK-assisted examples.
