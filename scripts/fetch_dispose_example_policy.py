"""An interface example that holds still for one second, then requests STOP.

This is not a navigation or grasping baseline. Replace act() with your policy.
"""
import numpy as np


class HoldPolicy:
    def __init__(self, config):
        self.stop_after = float(config.get("stop_after_seconds", 1.))

    def reset(self, observation, action_spec):
        if set(observation["rgb"]) != {"head", "left_wrist", "right_wrist"}:
            raise ValueError("Three robot RGB cameras are required")
        if np.asarray(observation["proprio"]).shape != (61,):
            raise ValueError("Expected the R1Pro 61-dimensional proprioception schema")
        if action_spec["dimension"] != 23:
            raise ValueError("Expected 23 R1Pro actions")
        self.hold = np.asarray(action_spec["hold_action"], dtype=np.float32)

    def act(self, observation):
        return dict(action=self.hold.copy(), stop=observation["time_s"] >= self.stop_after,
                    phase="INTERFACE TEST / HOLD")
