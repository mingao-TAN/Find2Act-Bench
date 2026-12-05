# Frozen π0.5 demo setup

Follow these two guides from the repository root:

1. [Prepare the author-matched π0.5 runtime and checkpoint](policy_service_adapter/README.md).
2. [Reconstruct and run V1/V2 on the tennis-ball task](../../docs/DEMOS.md).

Set the simulator and inference environment paths to your installation:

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

The runner uses the installed BEHAVIOR assets, upstream map navigation and the frozen inference service. The two navigation recipes in `configs/` define the V1 pick goal and V2 bin-side goal for `office_bike__tennis_ball__202`; the task's fixed initial layout is reconstructed from `episodes.json`. The demo guide contains the complete commands and the Task 1 → Task 54 control profile.
