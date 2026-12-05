# Find2Act-Bench v1.0.0

First stable public release of **Find2Act-Bench (F2A-Bench)**: 20 single-floor
BEHAVIOR-1K scenes × 10 target categories × 3 layout seeds = **600 fixed episode
layouts**, shared by two separately scored tracks.

| Track | Success | Whole-episode wall-clock limit |
| --- | --- | --- |
| V1 — Search & Grasp | Physically grasp the instructed target, lift it at least 10 cm above its initial height, and continuously hold both grasp and lift for 2 simulation seconds. | 600 s |
| V2 — Search & Dispose | Put the instructed target fully inside the designated bin; native `Inside` and full geometry containment must both be true. | 1000 s |

Both tracks terminate immediately on success and have no phase time limits.
The timer includes policy initialization, model loading/switching, inference,
actions and in-episode logging, after scene/sensor preparation.

## Included

- Fixed layout recipes for all 600 episodes, scene/category metadata and
  the 100-episode initial baseline selection.
- Native environment reconstruction, sensor/action policy interface, rollout
  entrypoints and submission scoring.
- Installation, track rules, policy/submission instructions and CPU tests.
- Optional known-goal navigation + frozen π0.5 example, with its exact task
  conditions and author-runtime adapter instructions.
- Original and corrected five-times-speed V1/V2 success videos as release assets.
  The V2 accelerated video adds a three-second hold of the actual final frame.

## Results at release

- Native reconstruction and two-second stationary hold checks: **600/600 passed**.
  These checks establish loadability, not 600 end-to-end task solutions.
- V1 initial unknown-target baseline: **0/37 completed episodes (0%)**;
  36 search-stage timeouts and one grasp-stage timeout. One operator-interrupted
  episode is excluded from completed statistics; 62 of the selected 100 remain
  unattempted. The batch is paused.
- V2 unknown-target baseline: no completed initial-suite score is reported.
- Separate known-goal demonstrations on `office_bike__tennis_ball__202`:
  V1 succeeds in **243.72 s**; V2 releases the ball into the designated bin in
  **677.47 s**. These oracle-navigation examples do not enter the baseline score.
  V2 uses the same frozen checkpoint with Task 1 for grasping and Task 54 for
  disposal, with native base parking during disposal. This is a demonstrated
  case-specific task-condition transfer, not a general placement-skill claim.

The public layouts are a development-exposed scene suite, not a strict unseen-scene
split. The full private UKGNav implementation used for the partial baseline is
not distributed; the benchmark policy interface supports participants' own
methods, and the optional known-goal example uses upstream navigation instead.

## Runtime and licensing

Tested with OmniGibson 3.9.3 at BEHAVIOR-1K revision
`e24fdcd238517d9747537deed6b06caa787e0cef`, Isaac Sim 6.0.1.0, PyTorch 2.11.0 and
Galaxea R1Pro. Participants obtain and accept the upstream simulator, asset,
robot and model licenses separately. This release contains benchmark code and
placement recipes; it does not redistribute licensed meshes, textures, native
scene snapshots, model weights or credentials.

Report results using the supplied scorer and GitHub benchmark-result issue template.
