"""Policy-independent temporal scoring. Inputs come ONLY from the evaluator.

Native Inside and grasp flags alone are insufficient: callers must supply
validated geometry/contact checks. No policy action or pose mutation here.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Frame:
    time_s: float
    target_lift_m: float
    physical_grasp: bool
    inside: bool
    geometry_inside: bool
    released: bool
    linear_speed_m_s: float
    angular_speed_rad_s: float
    base_xy: tuple[float, float]
    stop: bool = False
    state_mutated: bool = False
    grasp_attempt_count: int = 0
    wall_time_s: float | None = None


class Evaluator:
    def __init__(self, lift_m=.10, stable_seconds=None, max_sim_seconds=600., max_frame_gap_s=.1, grasp_attempt_limit=1,
                 completion_mode="pick_carry_release_stop", max_wall_seconds=None):
        if completion_mode not in ("pick_carry_release_stop", "target_inside", "grasp_lift_hold"):
            raise ValueError(f"Unknown completion mode: {completion_mode}")
        self.completion_mode = completion_mode
        self.lift_m = lift_m
        self.stable_seconds = (2. if completion_mode == "grasp_lift_hold" else 1.) if stable_seconds is None else stable_seconds
        self.max_sim_seconds = max_sim_seconds
        self.max_wall_seconds = max_wall_seconds
        self.last_wall_time = None
        self.max_frame_gap_s = max_frame_gap_s
        self.grasp_attempt_limit = grasp_attempt_limit
        self.last_attempt_count = 0
        self.last_time = None
        self.grasp_since = None
        self.place_since = None
        self.pick_confirmed = False
        self.pick_base = None
        self.carried_base_displacement_m = 0.
        self.success = False
        self.done = False
        self.reason = None

    def update(self, frame: Frame):
        if self.done:
            raise RuntimeError("Cannot update a terminated episode")
        numbers = [frame.time_s, frame.target_lift_m, frame.linear_speed_m_s,
                   frame.angular_speed_rad_s, *frame.base_xy]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("Non-finite evaluator state")
        if self.max_wall_seconds is not None:
            if frame.wall_time_s is None or not math.isfinite(frame.wall_time_s) or frame.wall_time_s < 0:
                raise ValueError('Missing or invalid wall-clock timestamp')
            if self.last_wall_time is not None and frame.wall_time_s < self.last_wall_time:
                raise ValueError('Decreasing wall-clock timestamp')
        self.last_wall_time = frame.wall_time_s
        elapsed = frame.time_s if self.max_wall_seconds is None else frame.wall_time_s
        limit = self.max_sim_seconds if self.max_wall_seconds is None else self.max_wall_seconds
        timeout_reason = 'timeout' if self.max_wall_seconds is None else 'wall_clock_timeout'
        if type(frame.grasp_attempt_count) is not int or frame.grasp_attempt_count < self.last_attempt_count:
            raise ValueError("Invalid or decreasing grasp attempt count")
        self.last_attempt_count = frame.grasp_attempt_count
        if self.last_time is not None and frame.time_s <= self.last_time:
            raise ValueError("Non-increasing simulation timestamps")
        if self.last_time is not None and frame.time_s-self.last_time > self.max_frame_gap_s+1e-7:
            self.grasp_since = None
            self.place_since = None
        self.last_time = frame.time_s
        if self.grasp_attempt_limit is not None and frame.grasp_attempt_count > self.grasp_attempt_limit:
            self.done, self.reason = True, "grasp_attempt_limit_exceeded"
            return self.report()
        if frame.state_mutated:
            self.done, self.reason = True, "forbidden_state_mutation"
            return self.report()
        if frame.physical_grasp and frame.target_lift_m >= self.lift_m:
            if self.grasp_since is None:
                self.grasp_since = frame.time_s
            if frame.time_s-self.grasp_since+1e-7 >= self.stable_seconds:
                if not self.pick_confirmed:
                    self.pick_base = frame.base_xy
                self.pick_confirmed = True
        else:
            self.grasp_since = None
        if self.pick_confirmed and frame.physical_grasp:
            distance = math.dist(frame.base_xy, self.pick_base)
            self.carried_base_displacement_m = max(self.carried_base_displacement_m, distance)
        if self.completion_mode == "grasp_lift_hold":
            # A historical confirmed pick cannot establish the current hold:
            # loss of grasp, insufficient lift, or a frame gap resets grasp_since.
            held = (self.grasp_since is not None and
                    frame.time_s-self.grasp_since+1e-7 >= self.stable_seconds)
            if elapsed <= limit+1e-7 and held:
                self.success, self.done, self.reason = True, True, "success"
            elif elapsed >= limit:
                self.done, self.reason = True, timeout_reason
            elif frame.stop:
                self.done, self.reason = True, "premature_stop"
            return self.report()
        if self.completion_mode == "target_inside":
            # This predicate is supplied for the designated target/bin pair only.
            # Lift, transport, release and explicit STOP are diagnostic, not gates.
            if elapsed <= limit+1e-7 and frame.inside and frame.geometry_inside:
                self.success, self.done, self.reason = True, True, "success"
            elif elapsed >= limit:
                self.done, self.reason = True, timeout_reason
            elif frame.stop:
                self.done, self.reason = True, "premature_stop"
            return self.report()
        place = (self.pick_confirmed and self.carried_base_displacement_m >= .5 and
                 frame.inside and frame.geometry_inside and frame.released and
                 not frame.physical_grasp and frame.linear_speed_m_s < .03 and
                 frame.angular_speed_rad_s < .2)
        if place:
            if self.place_since is None:
                self.place_since = frame.time_s
        else:
            self.place_since = None
        stable = self.place_since is not None and frame.time_s-self.place_since+1e-7 >= self.stable_seconds
        if elapsed > limit:
            self.done, self.reason = True, timeout_reason
        elif frame.stop:
            self.done = True
            self.success = bool(stable)
            self.reason = "success" if self.success else "premature_stop"
        elif elapsed >= limit:
            self.done, self.reason = True, timeout_reason
        return self.report()

    def report(self):
        return dict(success=self.success, done=self.done, reason=self.reason, completion_mode=self.completion_mode,
                    pick_confirmed=self.pick_confirmed,
                    grasp_hold_seconds=0. if self.grasp_since is None else max(0., self.last_time-self.grasp_since),
                    carried_base_displacement_m=self.carried_base_displacement_m,
                    sim_time_s=self.last_time, wall_time_s=self.last_wall_time)
