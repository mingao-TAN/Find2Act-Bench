# Initial fixed-100 baseline

## Current measured progress

The V1 unknown-target-search baseline is paused. On the fixed 100-episode selection:

| Item | Count |
| --- | ---: |
| Completed, excluding manual interruption | **37** |
| Successful | **0** |
| Completed-episode success rate | **0/37 = 0%** |
| Target-search timeout endpoint | **36** |
| VLA-grasp timeout endpoint | **1** |
| Runtime errors among completed episodes | **0** |
| Manually interrupted, excluded from this progress denominator | **1** |
| Not attempted | **62** |

All 37 completed attempts reached the 600-second wall-clock deadline. The grasp-stage timeout was `office_bike__tennis_ball__202`. The interrupted record was `Merom_0_int__paper_bag__101`, manually stopped at about 222.17 seconds. The stage is the endpoint at termination, not proof of the underlying cause.

Public per-episode values are in [baseline_v1_partial.json](baseline_v1_partial.json). This is not a completed initial-100 result or a 600-episode leaderboard score. V2 has no full unknown-target-search baseline result. Known-goal successes do not enter these counts; older 600-second disposal runs and IK-assisted trials are separate historical experiments.

## Fixed selection

`configs/fetch_dispose_initial100_selection.json` fixes the original 100 IDs: 20 scenes × 5 tasks, with 10 categories × 10 tasks. Seeds 101/202/303 contribute 34/34/32 tasks. Selection uses scene/category/seed order, not success labels.

The maintainer baseline combines custom UKGNav search/navigation with the frozen BEHAVIOR-adapted π0.5 checkpoint. Cola-bottle grasping uses `sorting_bottles_cans_and_paper`; the other nine categories use `picking_up_trash`. Its no-IK configuration disables compact carry/navigation-posture restoration and selects π0.5 disposal. V1 stops after the grasp/lift hold. These task-condition mappings are not claims of a verified grasp skill for every category.

The private custom UKGNav source and DCLP weights are not redistributed here. Reproducing that specific search baseline requires your own matching source/environment and model dependencies. The core benchmark can instead evaluate your own policy through the public interface.

## Run your policy on the same 100 IDs

After reconstructing `local/tasks`, make a subset recipe file:

```bash
python - <<'PYTHON'
import json
from pathlib import Path
selection = json.loads(Path('configs/fetch_dispose_initial100_selection.json').read_text())
recipes = json.loads(Path('episodes.json').read_text())
ids = selection['baseline_episode_ids']
indexed = {row['episode_id']: row for row in recipes['episodes']}
recipes['episodes'] = [indexed[key] for key in ids]
Path('local').mkdir(exist_ok=True)
Path('local/initial100-recipes.json').write_text(json.dumps(recipes, indent=2) + '\n')
Path('local/initial100-ids.txt').write_text('\n'.join(ids) + '\n')
PYTHON

TRACK=V1
POLICY=/path/to/agent.py:Policy
while IFS= read -r EPISODE; do
  bash scripts/fetch_dispose.sh run --track "$TRACK" --root local/tasks \
    --episode "$EPISODE" --policy "$POLICY" \
    --output "results/initial100-$TRACK/$EPISODE"
done < local/initial100-ids.txt
python scripts/score_fetch_dispose.py --track "$TRACK" \
  --recipes local/initial100-recipes.json --results "results/initial100-$TRACK" \
  --output "results/initial100-$TRACK-score.json"
```

Add `--policy-config` when your policy requires it. Use a new output directory. To evaluate V2, explicitly set `TRACK=V2` and keep its outputs separate. A subset score uses 100 as its fixed denominator, while completion-only progress must explicitly state its smaller denominator.

## Optional maintainer-run setup

Once the custom UKGNav source/environment, navigation models and π0.5 service are installed:

```bash
export B1K_UKGNAV_SOURCE=/path/to/custom-UKGNav
export B1K_UKGNAV_PYTHON=/path/to/ukgnav-env/bin/python
python scripts/prepare_fetch_dispose_two_tracks.py \
  --root local/tasks --output local/two-tracks
python scripts/run_fetch_dispose_two_tracks.py \
  --v1-output local/two-tracks/easy --v2-output local/two-tracks/hard --tracks V1
```

Preparation creates both track manifests/configs without running simulation and preserves existing files. The runner defaults to V1; V2 requires explicit `--tracks V2`. This optional search baseline is separate from the [public known-goal demo](DEMOS.md), which uses upstream OmniGibson navigation and does not run UKGNav/Ollama.
