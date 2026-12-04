---
name: F2A-Bench result
about: Submit a Find2Act-Bench V1 or V2 result on the fixed 600-episode task set
title: "[F2A-Bench Result] Method name"
labels: ""
assignees: ""
---

## Method and reproducible entry

Method name:

Policy code URL and version:

Policy configuration and evaluation command:

Model/checkpoint location and usage terms:

## Data and compute

Training/fine-tuning data and any known test-scene pretraining exposure:

GPU, inference arrangement, and installed simulator/model versions:

## Result

Track (V1 — Search & Grasp: 600 wall-clock seconds / V2 — Search & Dispose: 1000 wall-clock seconds):

Successful episodes / 600:

Mean wall-clock time for successful episodes:

Mean simulation time for successful episodes (diagnostic):

Attach a separate `submission.json` per track from `scripts/score_fetch_dispose.py --track V1` or `--track V2`. Include missing
episodes and execution errors; do not select the best of repeated runs.

Provide a link to per-episode results and representative successful/failed run
logs. Do not upload licensed BEHAVIOR assets, keys, or full `scene.json` snapshots.

Results remain self-reported until the organizers rerun the submitted policy.
