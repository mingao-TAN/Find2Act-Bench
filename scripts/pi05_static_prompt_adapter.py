"""Override one task's static text in this serving process, then run its entrypoint.

This demo adapter changes no upstream files, observations, parameters, model
configuration, normalization, action decoding, or per-task gripper rule key.
It introduces a new instruction condition, not a validated placement skill.
"""
import json
import os
from pathlib import Path
import runpy
import sys


TASK_KEY = "picking_up_trash"


def main():
    prompt = os.environ.get("F2A_PI05_STATIC_PROMPT", "")
    if not prompt.strip():
        raise SystemExit("F2A_PI05_STATIC_PROMPT must contain a nonempty static task instruction.")
    if len(sys.argv) < 2:
        raise SystemExit("Expected the original serve_b1k.py entrypoint followed by its arguments.")
    entrypoint = sys.argv[1]
    if not Path(entrypoint).is_file():
        raise SystemExit(f"Original serving entrypoint does not exist: {entrypoint}")

    # Import only after validating the demo instruction. This same registry
    # object is used by the original server and its auto-task routing wrapper.
    from openpi.configs.tasks import TASK_REGISTRY

    if "b1k" not in TASK_REGISTRY or TASK_KEY not in TASK_REGISTRY["b1k"]:
        raise SystemExit("The serving runtime is missing the original b1k/picking_up_trash task.")
    TASK_REGISTRY["b1k"][TASK_KEY] = prompt
    print(json.dumps({"actual_prompt": prompt, "custom_override": True,
                      "task_key": TASK_KEY}, ensure_ascii=False), flush=True)

    previous_argv = sys.argv
    sys.argv = previous_argv[1:]
    try:
        runpy.run_path(entrypoint, run_name="__main__")
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
