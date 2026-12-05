# Run the frozen π0.5 demonstrations

Reproduce the tennis-ball task `office_bike__tennis_ball__202` using upstream OmniGibson navigation and live frozen π0.5 inference. V1 ends after grasp/lift/hold; V2 carries the ball to the bin and releases it. The release videos use **known-goal navigation mode**, recorded separately from search-track submissions.

## 1. Prepare the simulator and model

Complete [installation](INSTALL.md), then follow the [π0.5 service setup](../optional/known_goal_demo/policy_service_adapter/README.md). This prepares the checkpoint, matching normalization/tokenizer assets and inference environment. The demo runner starts and closes its own model service on port 8000.

Use these settings for the recorded runtime profile:

```bash
export B1K_DERIVED_CACHE_MB=16384
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
```

## 2. Reconstruct the task

From the repository root:

```bash
EPISODE=office_bike__tennis_ball__202
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene office_bike --episodes "$EPISODE" \
  --output local/demo-task --validation-output local/demo-load
```

## 3. Run V1

```bash
bash scripts/behavior6_python.sh scripts/fetch_dispose_known_goal_demo.py \
  --episode "local/demo-task/office_bike/$EPISODE" \
  --navigation-recipe configs/find2act_known_office_bike_tennis202.json \
  --track V1 --grasp-instruction picking_up_trash \
  --dispose-controller pi05 --grasp-confirmation-seconds 2 --max-wall-seconds 600 \
  --navigation-speed-scale 1.5 --navigation-turn-scale 2 \
  --vla-startup-free-mib 11000 --output results/demo-V1
```

The output contains `episode.mp4`, `result.json`, `steps.jsonl`, observation recordings and inference events. V1 also records the native target-navigation actions used in the next command.

## 4. Run V2

```bash
bash scripts/behavior6_python.sh scripts/fetch_dispose_known_goal_demo.py \
  --episode "local/demo-task/office_bike/$EPISODE" \
  --navigation-recipe configs/find2act_known_office_bike_tennis202_opposite_bin.json \
  --replay-target-navigation results/demo-V1/steps.jsonl \
  --track V2 --grasp-instruction picking_up_trash \
  --dispose-instruction putting_away_toys --restart-vla-for-dispose \
  --dispose-controller pi05 --dispose-base-controller native_hold \
  --carry-base-control native --align-carry-yaw --grasp-confirmation-seconds 2 \
  --max-wall-seconds 1000 --navigation-speed-scale 1.5 --navigation-turn-scale 2 \
  --vla-startup-free-mib 11000 --output results/demo-V2
```

V2 physically executes the navigation portion of your V1 log. Grasping and disposal use new live model predictions. Give every rollout a new output directory, and inspect its completion predicates in `result.json`.

## Control profile

| Component | Recorded configuration |
| --- | --- |
| Checkpoint | [VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity), revision `2b977b566a0da8febeb5629b8ea17ee7ea23eebd`, frozen parameters. |
| Grasp | Trained `picking_up_trash` — Task 1. |
| V2 disposal | Trained `putting_away_toys` — Task 54, selected for this tennis-ball transfer case. |
| Service transition | Restart the same frozen checkpoint at the bin with Task 54; the physical episode continues. |
| Navigation | Oracle map/goals, native base actions, bin-side yaw aligned to the carried-object offset. |
| Transport | Native base follower and joint hold. |
| Disposal ownership | Named `native_hold` base parking; torso, both arms and both grippers execute VLA predictions. |
| Inference | Author-default 26→20 action-chunk resampling and gripper safeguard; trained task prompts. |

The published V2 rollout records the release sequence: step 5917 holds the ball; step 5918 commands the gripper open and records release; step 5924 satisfies native Inside and full geometry containment and ends the episode.

## Reference videos

| Track | Result | Wall time | Videos |
| --- | --- | ---: | --- |
| V1 | Lift 18.36 cm and continuously hold grasp/lift for 2 simulation seconds. | 243.72 s | [1×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V1_success.mp4) · [5×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V1_success_5x_complete.mp4) |
| V2 | Release the ball, then satisfy Inside and full geometry containment. | 677.47 s | [1×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V2_success.mp4) · [5× + final still](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.2/V2_success_5x_complete.mp4) |

Video time follows simulation time; wall time also includes inference waits. V1 contains 697 source frames at 10 fps (69.7 s), and V2 contains 1975 (197.5 s). The 5× exports present all source frames at 50 fps: V1 lasts 13.94 s; V2 lasts 39.5 s plus a 3-second still of its final frame, totaling 42.5 s. [Machine-readable metadata](demos.json).
