# Robot embodiments

Find2Act-Bench defines physical search-to-grasp and search-to-dispose tasks for mobile manipulators. The task layer describes the world, instruction and completed outcome. A robot profile binds those tasks to an installed embodiment's initialization, sensors and native controllers.

## Shared tasks, native robot interfaces

| Shared task layer | Per-embodiment profile |
| --- | --- |
| Scene, target, bin, furniture and episode ID | Simulator robot model and physical dimensions |
| Start XY and heading | Model-native joint state, root frame and floor placement |
| V1/V2 completion rules and wall-clock budgets | Real camera names/calibration and native proprioception fields |
| Target height and designated bin | Native action dimension, controller groups and gripper semantics |
| Physical grasp and object containment outcome | The robot's physical grasp feedback and low-level control |

Each embodiment uses its own policy and action mapping. The optional BEHAVIOR π0.5 checkpoint is the R1Pro reference policy. Other embodiments connect policies trained or adapted for their own sensor/action space.

## Profiles in this development branch

| Profile | Configuration | Initialization | Execution evidence |
| --- | --- | --- | --- |
| `r1pro` | Two arms, holonomic base, three cameras, 23 actions / 61 proprioception values | Original recorded R1Pro state | Reference simulation runs and success demos |
| `fetch` | One arm, differential-drive base, its native head/wrist cameras and controller dimensions | Native reset/tuck state at shared start XY/heading | Profile, interface and initialization CPU tests; physical rollout is the next integration step |

This branch implements the profile interface and Fetch configuration. The stable `v1.0.2` quickstart uses the R1Pro reference implementation.

## Run a profile-specific task

Use this branch with the simulator/assets from the [installation guide](INSTALL.md). Keep separate local task and results roots for each embodiment:

```bash
PROFILE=fetch
EPISODE=office_bike__tennis_ball__202

bash scripts/behavior6_python.sh scripts/prepare_fetch_dispose.py \
  --recipes episodes.json --robot-profile "$PROFILE" \
  --scene office_bike --episodes "$EPISODE" \
  --output "local/tasks-$PROFILE" --validation-output "local/load-$PROFILE"

bash scripts/fetch_dispose.sh run --track V1 --root "local/tasks-$PROFILE" \
  --episode "$EPISODE" --policy scripts/fetch_dispose_example_policy.py:HoldPolicy \
  --output "results/$PROFILE-interface"

"$B1K_PYTHON" scripts/score_fetch_dispose.py \
  --track V1 --robot-profile "$PROFILE" --recipes episodes.json \
  --results "results/$PROFILE-interface" --output "submission-$PROFILE-interface.json"
```

`HoldPolicy` operates on the instantiated robot's actual hold action and observations. Connect your controller through the same policy interface for task execution. Preparation records the profile in the scene protocol and episode; the evaluator then loads its native schema automatically.

## Add another embodiment

Start from [`configs/robots/fetch.json`](../configs/robots/fetch.json) or [`r1pro.json`](../configs/robots/r1pro.json), then supply your JSON path to `--robot-profile`.

1. **Install the simulation model.** Use an OmniGibson model with physical locomotion and manipulation. The native model definition supplies links, joints, collision geometry and controller capabilities.
2. **Assign a profile ID and controller configuration.** Keep sensor/control changes under distinct profile IDs. The current native grasp adapter uses a scalar `MultiFingerGripperController` command for each arm. Additional hand/controller types extend the grasp adapter with physical feedback.
3. **Bind real cameras.** `camera_tokens` selects actual sensor names, with one primary RGB-D camera and the available additional views. Wrist cameras follow the embodiment's hardware layout.
4. **Declare proprioception groups.** `proprio_groups` determines the vector order. The runtime reports the actual names, slices and dimension; the policy receives that native vector.
5. **Choose initialization.** New models use `model_default`: native joints first, then the shared start XY/heading and floor-relative base placement. `stored_recipe` is reserved for recipes belonging to that robot model.
6. **Describe gripper command direction.** Closing/opening thresholds count command attempts. Actual success uses the native physical grasp predicate after simulation steps.

The environment publishes an `embodiment` observation descriptor and a native `action_spec`, including controller indices and input limits. Images, joint states and action vectors retain their original dimensions and values.

## World layouts and robot capability

The target, bin and furniture placements remain fixed. Each robot receives its own saved joint/root state and floor-relative start height. Initial observations and stationary load behavior are checked using that robot's cameras and geometry.

The original recipe distances were calculated for R1Pro. Other embodiments preserve them as `reference_geodesics`; robot-specific distance fields are populated when measured with that embodiment's footprint. Navigation policies choose manipulation-ready approach poses for their own reach and workspace.

A platform participating in both tracks needs physical mobility, object grasping, lifting and transport. Its size, reach, gripper and sensors determine how it interacts with the shared layouts. Fixed-base arms can participate through a mobile-platform integration that provides those capabilities.

## Compare algorithms and robot systems

Use one `embodiment_id` per submission. The scorer separates profiles and rejects mixed-embodiment results. Compare navigation/manipulation algorithms within a fixed profile; compare complete robot systems across profiles while reporting body size, reach, gripper, sensors and control settings.

The fixed 600-task denominator is retained. Report initialization/reachability coverage alongside task outcomes, preserving failed or unavailable tasks in the full-suite result. This keeps changes in body capability visible in system comparisons.
