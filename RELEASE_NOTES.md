# Find2Act-Bench v1.0.1

**20 single-floor scenes × 10 target categories × 3 placement seeds = 600 fixed mobile-manipulation episodes per track.** Run the benchmark on your own Linux/NVIDIA workstation, connect a policy, and score V1 and V2 through the public entrypoints.

## Reproduce on a new device

```bash
git clone --branch v1.0.1 --depth 1 https://github.com/mingao-TAN/Find2Act-Bench.git
cd Find2Act-Bench
```

Follow the [new-device installation guide](https://github.com/mingao-TAN/Find2Act-Bench/blob/v1.0.1/docs/INSTALL.md):

1. Install the pinned BEHAVIOR-1K / Isaac Sim environment and reference PyTorch 2.11.0 + CUDA 13.0 build.
2. Set the device's simulator, Python and local asset paths through `B1K_SOURCE`, `B1K_PYTHON` and `B1K_DATA_PATH`.
3. Reconstruct one episode and run the provided observation/action interface example.
4. Connect your policy, prepare the full task set, and generate submission JSON for each track.

For the frozen π0.5 demonstrations, the [policy-service guide](https://github.com/mingao-TAN/Find2Act-Bench/blob/v1.0.1/optional/known_goal_demo/policy_service_adapter/README.md) includes the source/runtime setup, fixed checkpoint download and exact tokenizer cache location. The [demo guide](https://github.com/mingao-TAN/Find2Act-Bench/blob/v1.0.1/docs/DEMOS.md) gives the complete V1 and V2 commands.

## Two tracks

| Track | Success | Whole-episode wall-clock limit |
| --- | --- | --- |
| V1 — Search & Grasp | Find the instructed object, physically grasp it, lift it at least 10 cm, and hold grasp/lift continuously for 2 simulation seconds. | 600 s |
| V2 — Search & Dispose | Put the instructed object fully inside the designated bin, satisfying native Inside and full geometry containment. | 1000 s |

V1 and V2 share the 600 layouts and task IDs. Policy initialization, model loading/switching, inference and actions are included in the task clock. Success ends the episode immediately.

## Success demonstrations

Both released videos use `office_bike__tennis_ball__202` with known navigation goals, native base control and live frozen π0.5 manipulation. V1 completes grasp/lift/hold in 243.72 wall-clock seconds. V2 transports the ball and releases it into the designated bin in 677.47 seconds, using Task 1 for grasping and Task 54 for disposal.

Release assets provide both original-speed videos and the complete five-times-speed versions. The V2 accelerated video includes a three-second still of the final successful frame.

## Package contents

- 600 fixed episode recipes, single-floor scene metadata and track configurations.
- Native reconstruction, a sensor/action policy interface, evaluation and scoring entrypoints.
- New-device installation, model preparation, policy integration, demo and submission instructions.
- Reference load checks covering all 600 recipes and two seconds of stationary controller hold.

This documentation update keeps benchmark protocol 1.0.0, layouts and scoring unchanged. The reference software stack is Python 3.12, OmniGibson 3.9.3 at revision `e24fdcd238517d9747537deed6b06caa787e0cef`, Isaac Sim 6.0.1.0 and PyTorch 2.11.0 + CUDA 13.0. Obtain the simulator, scene/robot assets and model weights through the linked upstream installation procedures and their terms.
