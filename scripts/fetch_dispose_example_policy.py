"""An interface example that holds still for one second, then requests STOP.

This is not a navigation or grasping baseline. Replace act() with your policy.
"""
import numpy as np


class HoldPolicy:
    def __init__(self, config):
        self.stop_after = float(config.get("stop_after_seconds", 1.))

    def reset(self, observation, action_spec):
        if not observation.get("rgb"):
            raise ValueError("At least one real robot camera is required")
        dimension=action_spec["dimension"]
        self.hold=np.asarray(action_spec["hold_action"],dtype=np.float32).copy()
        if self.hold.shape!=(dimension,) or not np.isfinite(self.hold).all():
            raise ValueError("Invalid native hold action")
        proprio=np.asarray(observation["proprio"])
        if proprio.ndim!=1 or not np.isfinite(proprio).all():
            raise ValueError("Expected finite native proprioception")

    def act(self, observation):
        return dict(action=self.hold.copy(), stop=observation["time_s"] >= self.stop_after,
                    phase="INTERFACE TEST / HOLD")
