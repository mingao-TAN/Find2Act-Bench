# Known-goal demonstrations

Both complete demonstrations use the formal episode `office_bike__tennis_ball__202`, restored once from its fixed initial recipe. Each is a single continuous physical simulation run. They use oracle map/navigation goals and therefore are **not unknown-target-search benchmark scores**.

| Track | Physical result | Wall time | Videos |
| --- | --- | ---: | --- |
| V1 | Frozen π0.5 grasp/lift, final lift 18.36 cm, continuous grasp/lift hold 2 simulation seconds. | 243.72 s | [1×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.1/V1_success.mp4) · [corrected 5×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.1/V1_success_5x_complete.mp4) |
| V2 | Frozen π0.5 open/release, followed by native Inside + full geometry containment. | 677.47 s | [1×](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.1/V2_success.mp4) · [corrected 5× + final still](https://github.com/mingao-TAN/Find2Act-Bench/releases/download/v1.0.1/V2_success_5x_complete.mp4) |

## What the model controls

The frozen checkpoint is [VivekChandra/pi05-behavior-2026-dexterity](https://huggingface.co/VivekChandra/pi05-behavior-2026-dexterity), revision `2b977b566a0da8febeb5629b8ea17ee7ea23eebd`. It uses the author's default inference stack, including 26→20 action-chunk resampling and the gripper safeguard. These postprocessing steps do not train or update weights.

V1 uses trained `picking_up_trash` (Task 1), then native joint hold for the successful dwell. V2 uses Task 1 for live grasping and **`putting_away_toys` (Task 54)** for live disposal. At the bin, only the inference service is restarted with the same checkpoint; the robot, object and environment continue without reset. **No custom natural-language prompt is used in either released success.** This is a case-specific transfer using a complete multitask policy, not an officially guaranteed generic Pick/Place Skill.

Navigation uses the upstream OmniGibson map planner/follower and real base actions. The V2 run physically replays only the V1 target-navigation actions, then performs new live model inference for grasp and disposal. Transport uses native base navigation and joint hold. The bin-side goal yaw is aligned using the carried-object offset. During disposal, a named `native_hold` controller parks the base; torso, both arms and both grippers retain VLA predictions unchanged. No IK action, post-initialization object-pose edit, fake grasp constraint or debug-handoff restore is used.

The V2 release sequence is recorded after action execution:

| Simulation step | Observation |
| --- | --- |
| 5917 | Right native grasp true; gripper command −1.00287; ball height 0.5665 m. |
| 5918 | First positive/open command +1.00072; native grasp false, released true. |
| 5924 | Native Inside and full geometry containment true; episode ends. |

The release happens before containment. This is an actual complete run; separate placement probes and failed trials are not inserted into its video.

## Video timing

The original-speed videos follow simulation time, while wall-clock budgets include model/inference waits. V1 is 697 source frames at 10 fps (69.7 s); V2 is 1975 at 10 fps (197.5 s). The corrected 5× versions sequentially retain all source frames at 50 fps. V1 lasts 13.94 s. V2's action sequence lasts 39.5 s and is followed by a **3-second still of the actual final frame**, totaling 42.5 s. This makes the brief physical release/entry visible at the ending; no additional simulated action is claimed. Metadata: [demos.json](demos.json).

## Reproduce with fresh live inference

Complete [installation](INSTALL.md), then prepare the optional [author service adapter](../optional/known_goal_demo/policy_service_adapter/README.md). The BEHAVIOR-adapted weights, normalization/tokenizer assets and dependency environment must be installed separately. These known-goal examples do not need private UKGNav or Ollama.

From the repository root:

```bash
export B1K_DERIVED_CACHE_MB=16384
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
EPISODE=office_bike__tennis_ball__202
bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --scene office_bike --episodes "$EPISODE" \
  --output local/demo-task --validation-output local/demo-load

bash scripts/behavior6_python.sh scripts/fetch_dispose_known_goal_demo.py \
  --episode "local/demo-task/office_bike/$EPISODE" \
  --navigation-recipe configs/find2act_known_office_bike_tennis202.json \
  --track V1 --grasp-instruction picking_up_trash \
  --dispose-controller pi05 --grasp-confirmation-seconds 2 --max-wall-seconds 600 \
  --navigation-speed-scale 1.5 --navigation-turn-scale 2 \
  --vla-startup-free-mib 11000 --output results/demo-V1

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

Use fresh output directories. The second command uses the navigation portion of your new V1 log; it does not replay manipulation. The released V2 used the navigation record from its released V1 companion. Frozen live inference can produce different trajectories on a rerun, so report the newly observed result rather than treating these videos as a guarantee.
