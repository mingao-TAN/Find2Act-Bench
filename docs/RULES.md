# Task and evaluation rules

## Fixed task set

Both tracks use the same **600 layouts**: 20 single-floor scenes × 10 categories × 3 seeds (101/202/303). Each scene has 30 tasks. `episodes.json` is the accepted placement set; do not resample test layouts or replace failed episodes.

The robot is Galaxea R1Pro, using native 23-dimensional actions at 30 Hz. The task suite uses one navigation floor per scene. Initial grid-path distances to coarse pick goals are 5–10 m, and coarse pick-to-bin distances are 3–8 m. These are initialization distances, not optimal manipulation-aware SPL references.

## V1 — Search & Grasp

Within **600 real wall-clock seconds**, physically grasp the instructed target, lift its position at least **0.10 m above its initialized height**, and continuously retain both native grasp and the lift threshold for **2 simulation seconds**. A grasp/lift interruption resets that continuous interval. Stop immediately when the condition is reached.

## V2 — Search & Dispose

Within **1000 real wall-clock seconds**, put the instructed target fully inside the designated bin. Both native OmniGibson `Inside` and full geometry containment must hold. Success is immediate: no extra release, dwell or STOP gate is imposed. Record whether the target remains grasped or has been released; the published V2 demo did release it before success.

## Timing and actions

The monotonic wall-clock timer starts after scene loading and initial sensor validation, before policy initialization. Model loading, service startup/switching, inference, actions and in-episode recording count. Scene loading and final video flushing/process cleanup do not. There are no stage time limits or total simulation-time limits, and no grasp-attempt cap within the wall-clock budget.

Move the base, torso, arms and grippers through real controller actions. Local base adjustment is allowed. Do not teleport the robot/object after initialization or add artificial grasp constraints. Controller ownership changes or action masks must use the actual named controller groups and be disclosed.

## Policy information

The public observation contains head RGB-D, left/right wrist RGB, 61-dimensional proprioception, relative odometry, head-camera calibration, instruction and simulation time. RGB images are 256×256. Read action indices/hold targets from `action_spec` rather than assuming an arbitrary action-vector mapping.

At initialization, target and bin have zero instance-mask pixels in all three robot cameras. Ground-truth object/bin coordinates, segmentation and scene maps are for initialization/evaluation, not the submitted search policy. A policy may remember a bin it discovered during exploration. Reset maps, memory and action buffers between episodes.

Known-goal demonstrations are a separate mode: oracle navigation may use maps/goals, and evaluator state may determine completion. These runs are not valid unknown-target-search submissions.

## Reporting

Report each track separately: **successes / 600**. Missing episodes and errors are unsuccessful. Preserve one evaluated attempt per episode for a declared policy configuration; do not report the best of repeated attempts. A stopped partial run is progress only, with its completed denominator and interruptions explicitly stated.

The current scene suite includes development-exposed scenes. It does not support a strict unseen-scene claim; report your own training data and known exposure. Use separate development data for method selection.
