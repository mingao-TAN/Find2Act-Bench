"""Independent physical table-cola trial using the frozen production policy.

Object/base pose writes are confined to explicit episode initialization.
After recording begins, navigation and manipulation use real robot actions only.
"""
import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import time

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
import torch
import omnigibson as og
from omnigibson.macros import gm
from omnigibson.controllers import IsGraspingState
from omnigibson.eval.evaluator import BatchedEvaluator, resolve_instance_ids, TASK_NAMES_TO_INDICES
from omnigibson.eval.utils.eval_utils import seed_everything
from omnigibson.objects import DatasetObject
import omnigibson.utils.transform_utils as T
from omnigibson.utils.usd_utils import RigidContactAPI

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = [f"robot_r1::robot_r1:{link}:Camera:0::rgb" for link in
           ("zed_link", "left_realsense_link", "right_realsense_link")]


def array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def json_save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def room_type(scene, xy):
    # Upstream get_room_type_by_point indexes a dict with a scalar tensor in
    # this revision. The instance API converts the scalar to an integer.
    name = scene.seg_map.get_room_instance_by_point(xy)
    return name.rsplit("_", 1)[0] if name else None


class GoalSelector:
    def __init__(self, scene, robot, reference=None):
        self.scene, self.robot = scene, robot
        self.reference = reference

    def free(self, xy):
        trav = self.scene.trav_map
        ij = trav.world_to_map(xy).long()
        grid = trav._erode_trav_map(trav.floor_map[0].clone(), robot=self.robot)
        return bool(((ij >= 0) & (ij < torch.tensor(grid.shape))).all() and grid[ij[0], ij[1]] == 255)

    def select(self, target, observation):
        # Coarse reach/clearance test only; actual reachability is validated by the VLA trial.
        pos = target.get_position_orientation()[0]
        if self.reference is not None:
            if not self.reference.get("physical_success"):
                raise ValueError("Reference trial did not pass physical grasp acceptance")
            if float(torch.linalg.norm(pos - torch.tensor(self.reference["initial_target_position"]))) > 0.01:
                raise ValueError("Reference grasp pose belongs to a different target placement")
            goal = tuple(self.reference["goal_pose"])
            if not self.free(torch.tensor(goal[:2])):
                raise RuntimeError("Previously validated near pose is not traversable in this scene")
            return goal
        proposals = []
        base = self.robot.get_position_orientation()[0]
        for angle in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            forward = torch.tensor([math.cos(angle), math.sin(angle)], dtype=torch.float32)
            left = torch.tensor([-forward[1], forward[0]])
            xy = pos[:2] - 0.75 * forward + 0.22 * left
            if self.free(xy):
                path, distance = self.scene.get_shortest_path(0, base[:2], xy, entire_path=True, robot=self.robot)
                if path is not None:
                    proposals.append((float(distance), (float(xy[0]), float(xy[1]), float(angle))))
        if not proposals:
            raise RuntimeError("No traversable manipulation pose around this table target")
        return min(proposals)[1]


class Navigator:
    def __init__(self, evaluator, recorder):
        from omnigibson.action_primitives.starter_semantic_action_primitives import StarterSemanticActionPrimitives
        self.ev, self.recorder = evaluator, recorder
        self.robot = evaluator.instance_eval_states[0].env_accessor.robot
        self.scene = self.robot.scene
        class DirectBaseFollower(StarterSemanticActionPrimitives):
            def __init__(self, env, robot):
                # Navigation-only adapter. Reuse the upstream waypoint/rotation/
                # controller no-op methods without initializing semantic skills,
                # CuRobo, or the obsolete manipulation_robot grasp-window macro.
                self.env, self.robot = env, robot
                self._enable_head_tracking = False
                self._arm_targets = {}
                from omnigibson.controllers import ControllerView
                self._hold = torch.zeros(robot.action_dim)
                for name, (group, index) in robot.controllers.items():
                    self._hold[robot.controller_action_idx[name]] = ControllerView.compute_no_op_action(group, index)

            def _empty_action(self, follow_arm_targets=True):
                # Capture the absolute posture once. Chasing the measured position
                # every step lets gravity error accumulate over long navigation.
                return self._hold.clone()
        self.follower = DirectBaseFollower(evaluator.env, self.robot)

    def navigate_to(self, goal_pose):
        start = self.robot.get_position_orientation()[0]
        path, distance = self.scene.get_shortest_path(0, start[:2], torch.tensor(goal_pose[:2]),
                                                     entire_path=True, robot=self.robot)
        if path is None:
            raise RuntimeError("No upstream traversability-map route to goal")
        path = torch.cat((path, torch.tensor([goal_pose[:2]])))
        if any(room_type(self.scene, point) not in self.recorder.result["allowed_path_rooms"] for point in path):
            raise RuntimeError("Planned path leaves the permitted loaded room region")
        self.recorder.result["navigation"].update(planned_path=path.tolist(), geodesic_m=float(distance))
        if not 5.0 <= float(distance) <= 10.0:
            raise RuntimeError(f"Route is {float(distance):.3f} m; expected 5–10 m")
        for i, point in enumerate(path[1:]):
            final = i == len(path[1:]) - 1
            if not final and float(torch.linalg.norm(point - self.robot.get_position_orientation()[0][:2])) < 0.15:
                continue
            delta = point - self.robot.get_position_orientation()[0][:2]
            yaw = goal_pose[2] if final else math.atan2(float(delta[1]), float(delta[0]))
            for action in self.follower._navigate_to_pose_direct((float(point[0]), float(point[1]), yaw),
                                                                low_precision=not final):
                self.recorder.step(action.unsqueeze(0), "Final Approach" if final else "Long-range Navigation", "upstream_waypoint_follower")
        pose_3d = self.follower._get_robot_pose_from_2d_pose(goal_pose)
        for action in self.follower._rotate_in_place(pose_3d, angle_threshold=0.01):
            self.recorder.step(action.unsqueeze(0), "Final Approach", "upstream_waypoint_follower")
        for _ in range(15):
            self.recorder.step(self.follower._empty_action().unsqueeze(0), "Final Approach", "upstream_waypoint_follower")
        end, quat = self.robot.get_position_orientation()
        error = float(torch.linalg.norm(end[:2] - torch.tensor(goal_pose[:2])))
        yaw_error = abs(math.atan2(math.sin(float(T.quat2euler(quat)[2]) - goal_pose[2]),
                                   math.cos(float(T.quat2euler(quat)[2]) - goal_pose[2])))
        self.recorder.result["navigation"].update(completed=error < 0.10 and yaw_error < 0.10,
            final_position=end.tolist(), position_error_m=error, yaw_error_rad=yaw_error)
        if not self.recorder.result["navigation"]["completed"]:
            raise RuntimeError("Navigation did not reach the manipulation pose")


class Recorder:
    def __init__(self, ev, target, out, result, video_stride=1, physical_diagnostics=False):
        self.ev, self.target, self.out, self.result = ev, target, out, result
        self.state = ev.instance_eval_states[0]
        self.robot = self.state.env_accessor.robot
        self.initial_z = float(target.get_position_orientation()[0][2])
        self.dt = og.sim.get_sim_step_dt()
        self.windows = {arm: deque(maxlen=int(math.ceil(1 / self.dt)) + 1) for arm in self.robot.arm_names}
        self.log = (out / "trajectory.jsonl").open("w", buffering=1)
        self.video_stride = video_stride
        self.video = imageio.get_writer(out / "demo.mp4", fps=round(1 / self.dt / video_stride), codec="libx264")
        self.index = 0
        self.stop_requested = False
        self.physical_diagnostics = physical_diagnostics
        # Keep the initialized viewer render product; resize only the recorded RGB.
        og.sim.viewer_camera.focal_length = 12.0

    def step(self, action, phase, source, latency_ms=0.0):
        if self.stop_requested:
            raise InterruptedError("Operator requested stop")
        if tuple(action.shape) != (1, 23) or not torch.isfinite(action).all():
            raise ValueError("Nonfinite or incorrectly shaped action")
        if not self.robot._articulation_view.is_physics_handle_valid():
            og.sim.update_handles()
            self.result["physics_handle_refreshes"] = self.result.get("physics_handle_refreshes", 0) + 1
        if getattr(self, "aligned_rollout_stream", None) is not None:
            self.aligned_rollout_stream.append(self.pending_policy_input, action)
        terminated, truncated, _ = self.ev._apply_actions(action, [0])
        self.index += 1
        pos = self.target.get_position_orientation()[0]
        lift = float(pos[2]) - self.initial_z
        arms = {}
        for arm, window in self.windows.items():
            grasp_state = self.robot.is_grasping(arm, candidate_obj=self.target)
            grasp = grasp_state == IsGraspingState.TRUE
            if grasp and lift >= 0.10:
                window.append((self.index * self.dt, float(torch.linalg.norm(pos - self.robot.get_eef_position(arm)))))
            else:
                window.clear()
            held = window[-1][0] - window[0][0] if window else 0.0
            spread = max(x[1] for x in window) - min(x[1] for x in window) if window else 0.0
            arms[arm] = {"grasp": grasp, "held_s": held, "eef_distance_spread_m": spread}
            if getattr(self, "physical_diagnostics", False):
                fingers = set(self.robot.finger_links[arm])
                scene_idx = self.state.env_accessor.scene.idx
                pairs = RigidContactAPI.get_contact_pairs(scene_idx, fingers, None, current_only=False)
                target_pairs = [(a, b) for a, b in pairs if b.startswith(self.target.prim_path + "/")]
                if grasp and not target_pairs:
                    raise RuntimeError("Physical contact diagnostics disagree with native target grasp; preserve trial and inspect contact paths")
                other_pairs = [(a, b) for a, b in pairs if not b.startswith(self.robot.prim_path + "/")
                               and not b.startswith(self.target.prim_path + "/")]
                current = RigidContactAPI.get_contact_pairs(scene_idx, fingers, [self.target], current_only=True)
                indices = self.robot.gripper_control_idx[arm]
                eef = self.robot.get_eef_position(arm)
                arms[arm].update(native_grasp_state=int(grasp_state), native_grasp_name=grasp_state.name,
                    eef_position=eef.tolist(), eef_to_target_m=float(torch.linalg.norm(pos-eef)),
                    target_contact_window=bool(target_pairs), target_contact_current=bool(current),
                    target_contact_fingers=len({a for a, b in target_pairs}),
                    other_contact_paths=sorted({b for a, b in other_pairs}),
                    gripper_qpos=self.robot.get_joint_positions()[indices].tolist(),
                    gripper_qvel=self.robot.get_joint_velocities()[indices].tolist(),
                    gripper_lower_limits=self.robot.joint_lower_limits[indices].tolist())
            if source == "frozen_vla":
                if grasp:
                    phase = "Lift" if lift >= 0.10 else "Grasp"
                if held >= 1 - 1e-6 and spread <= 0.03:
                    self.result.update(success=True, physical_success=True, lift_m=lift, stable_seconds=held, arm=arm)
                    phase = "Stop"
        base, quat = self.robot.get_position_orientation()
        row = {"step": self.index, "sim_time": self.index * self.dt, "phase": phase, "action_source": source,
               "action": array(action[0]).tolist(), "policy_client_ms": latency_ms,
               "base_position": base.tolist(), "base_orientation": quat.tolist(),
               "target_position": pos.tolist(), "lift_m": lift, "arms": arms}
        self.last_row = row
        self.log.write(json.dumps(row) + "\n")
        if self.index == 1 or self.index % self.video_stride == 0 or self.result["success"]:
            self._record_frame(base, phase, lift)
        if self.index % 20 == 0:
            np.savez_compressed(self.out / "rgb_observations" / f"obs_{self.index:06d}.npz",
                                **{k: array(self.state.obs[k]) for k in CAMERAS + ["robot_r1::proprio"]})
        self.result.update(phase=phase, steps=self.index, simulation_seconds=self.index * self.dt,
                           maximum_lift_m=max(self.result.get("maximum_lift_m", 0), lift))
        json_save(self.out / "result.json", self.result)
        if self.index % 60 == 0:
            print(json.dumps({"step": self.index, "phase": phase, "lift_m": lift}), flush=True)
        if not self.result["success"] and (bool(terminated[0]) or bool(truncated[0])):
            raise RuntimeError("Environment terminated before successful lift")

    def _record_frame(self, base, phase, lift):
        # Camera pose changes affect only the observer, never the robot or the object.
        look = base + torch.tensor([0.0, 0.0, 0.9])
        # Keep the observer below the ceiling and in free space in the same room.
        scene = self.state.env_accessor.scene
        trav = scene.trav_map
        eye = base + torch.tensor([-1.4, 1.4, 1.9])
        from omnigibson.utils.sampling_utils import raytest
        found_eye = False
        for radius in (1.8, 1.2, 0.9):
            for angle in (2.35, 1.57, 3.14, 0.79, -2.35, -1.57, 0.0, -0.79):
                offset = torch.tensor([radius * math.cos(angle), radius * math.sin(angle), 1.7])
                trial = base + offset
                points = [base[:2] + offset[:2] * t for t in np.linspace(0.1, 1.0, 12)]
                cells = [trav.world_to_map(point).long() for point in points]
                grid = trav.floor_map[0]
                if not all(bool(((ij >= 0) & (ij < torch.tensor(grid.shape))).all() and grid[ij[0], ij[1]] == 255) for ij in cells):
                    continue
                hit = raytest(trial, look)
                if hit["hit"] and not hit.get("rigidBody", "").startswith(self.robot.prim_path):
                    continue
                eye, found_eye = trial, True
                break
            if found_eye:
                break
        z = eye - look
        z /= torch.linalg.norm(z)
        x = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), z)
        x /= torch.linalg.norm(x)
        y = torch.linalg.cross(z, x)
        og.sim.viewer_camera.set_position_orientation(eye, T.mat2quat(torch.stack((x, y, z), dim=1)))
        og.sim.render()
        viewer, _ = og.sim.viewer_camera.get_obs()
        if not self.robot._articulation_view.is_physics_handle_valid():
            og.sim.update_handles()
            self.result["physics_handle_refreshes"] = self.result.get("physics_handle_refreshes", 0) + 1
        images = [Image.fromarray(array(self.state.obs[k])[..., :3]) for k in CAMERAS]
        canvas = Image.new("RGB", (1280, 720))
        canvas.paste(Image.fromarray(array(viewer["rgb"])[..., :3]).resize((960, 640)), (0, 70))
        canvas.paste(images[0].resize((320, 320)), (960, 70))
        canvas.paste(images[1].resize((160, 160)), (960, 390))
        canvas.paste(images[2].resize((160, 160)), (1120, 390))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 15), f"Table cola | {phase} | {self.index * self.dt:.2f}s | physical | frozen pi0.5", fill="white")
        draw.text((975, 575), f"Lift: {lift:.3f} m", fill="white")
        self.video.append_data(np.asarray(canvas))
        if self.index == 1 or self.index % 60 == 0:
            canvas.save(self.out / "latest_frame.jpg")

    def close(self):
        self.video.close()
        self.log.close()


class FrozenManipulator:
    def __init__(self, ev, recorder, max_steps, base_displacement_limit_m=1.5, attempt_monitor=None):
        self.ev, self.recorder, self.max_steps = ev, recorder, max_steps
        self.base_displacement_limit_m = base_displacement_limit_m
        self.attempt_monitor = attempt_monitor

    def execute_frozen_vla(self, observation, instruction):
        self.ev.policy.reset()  # Drop cached actions; no simulator reset.
        task_id = TASK_NAMES_TO_INDICES[instruction]
        start = self.recorder.robot.get_position_orientation()[0].clone()
        for _ in range(self.max_steps):
            batch = self.ev._batch_obs()
            inputs = {k: batch[k] for k in CAMERAS + ["robot_r1::proprio"]}
            inputs["task_id"] = torch.tensor([[task_id]], dtype=torch.int64)
            if _ % 20 == 0:
                np.savez_compressed(self.recorder.out / "rgb_observations" / f"policy_input_{_:06d}.npz",
                                    **{key: array(value) for key, value in inputs.items()})
            tick = time.monotonic()
            action = self.ev.policy.forward(inputs)
            if self.attempt_monitor is not None:
                reason = self.attempt_monitor.before_action(array(action[0]).tolist(), self.recorder.index + 1)
                if reason:
                    self.recorder.result.update(stop_reason=reason, single_grasp_attempt=self.attempt_monitor.summary())
                    return
            self.recorder.pending_policy_input = inputs
            self.recorder.step(action, "VLA Inference", "frozen_vla", 1000 * (time.monotonic() - tick))
            self.recorder.result["manipulation_base_net_displacement_m"] = float(torch.linalg.norm(
                self.recorder.robot.get_position_orientation()[0][:2] - start[:2]))
            if self.attempt_monitor is not None:
                reason = self.attempt_monitor.after_step(self.recorder.last_row, self.recorder.result["success"])
                self.recorder.result["single_grasp_attempt"] = self.attempt_monitor.summary()
                if reason:
                    self.recorder.result["stop_reason"] = reason
                    return
            if self.recorder.result["success"]:
                return
            if (self.base_displacement_limit_m is not None
                    and self.recorder.result["manipulation_base_net_displacement_m"] > self.base_displacement_limit_m):
                self.recorder.result["stop_reason"] = "local_base_adjustment_exceeded_1_5_m"
                return
        self.recorder.result["stop_reason"] = "maximum_manipulation_steps_reached"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("near", "full"), default="near")
    parser.add_argument("--table", required=True)
    parser.add_argument("--instruction", default="sorting_bottles_cans_and_paper")
    parser.add_argument("--max-manipulation-steps", type=int, default=2400)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reference-probe", help="Previously successful near-trial result.json for this exact table placement")
    parser.add_argument("--full-scene", action="store_true", help="Load all rooms and allow corridor starts")
    parser.add_argument("--start-xy", type=float, nargs=2, help="Explicit initial base point, checked with the upstream planner")
    args = parser.parse_args()
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "rgb_observations").mkdir()
    versions = json.loads((ROOT / "reports/versions-and-status.json").read_text())
    reference = json.loads(Path(args.reference_probe).read_text()) if args.reference_probe else None
    result = {"success": False, "physical_success": False, "mode": args.mode, "phase": "Environment Init",
              "navigation": {"executed": False, "completed": False}, "instruction": args.instruction,
              "custom_episode": True, "initialization_pose_writes_only": True,
              "policy_device": "cuda", "policy_input_ground_truth": False,
              "allowed_path_rooms": [None, "kitchen", "living_room"] + (["corridor"] if args.full_scene else []),
              "target": {"category": "cola_bottle", "model": "oyqdtz"},
              "reference_probe": args.reference_probe,
              "policy": {key: versions[key] for key in ("model_revision", "production_image_digest", "active_runtime")}}
    json_save(out / "result.json", result)
    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = True
    seed_everything(0)
    source = Path(os.environ["BEHAVIOR_SOURCE"])
    robot_cfg = OmegaConf.load(source / "OmniGibson/omnigibson/eval/r1pro.yaml")
    robot_cfg.grasping_mode = "physical"
    cfg = OmegaConf.create({"env_wrapper": {"_target_": "omnigibson.eval.wrappers.RGBDFullResWrapper"},
        "policy_name": "websocket", "model": {"_target_": "omnigibson.eval.policies.WebsocketPolicy", "host": "127.0.0.1",
        "port": 8000, "action_chunk_size": 20}, "headless": True, "partial_scene_load": not args.full_scene,
        "max_steps": args.max_manipulation_steps + 6000, "write_video": False, "mode": "public_test", "seed": 0,
        "num_envs": 1, "task": {"name": "picking_up_trash"}, "robot": robot_cfg})
    recorder = None
    with BatchedEvaluator(cfg) as ev:
        try:
            ev.load_batch({0: resolve_instance_ids("picking_up_trash", [0], mode="public_test")[0]})
            state = ev.instance_eval_states[0]
            scene, robot = state.env_accessor.scene, state.env_accessor.robot
            table = scene.object_registry("name", args.table)
            if table is None:
                raise ValueError(f"No table named {args.table}")
            lo, hi = table.aabb
            if not 0.4 <= float(hi[2]) <= 1.3:
                raise ValueError("Table support height outside coarse R1Pro reach range")
            selector = GoalSelector(scene, robot, reference)
            base, _ = robot.get_position_orientation()
            placements = []
            for axis in (0, 1):
                for sign in (-1, 1):
                    xyz = (lo + hi) / 2
                    xyz[axis] = (lo[axis] + 0.12) if sign < 0 else (hi[axis] - 0.12)
                    xyz[2] = hi[2] + 0.3
                    direction = torch.zeros(2); direction[axis] = sign
                    xy = xyz[:2] + direction * 0.8
                    if selector.free(xy):
                        placements.append((float(torch.linalg.norm(xy - base[:2])), xyz.clone()))
            if not placements:
                raise RuntimeError("No free table-edge initialization candidate")
            target = DatasetObject(name="demo_cola_bottle", category="cola_bottle", model="oyqdtz")
            # Import during episode setup with physics stopped. Live import in this
            # Isaac 6 revision can invalidate the robot's individual articulation view.
            og.sim.stop()
            scene.add_object(target)
            og.sim.play()
            og.sim.step()
            xyz = min(placements, key=lambda item: item[0])[1]
            target.set_position_orientation(xyz, torch.tensor([0.0, 0.0, 0.0, 1.0]))
            og.sim.step()
            target_lo, _ = target.aabb
            xyz[2] += float(hi[2] - target_lo[2]) + 0.005
            target.set_position_orientation(xyz, torch.tensor([0.0, 0.0, 0.0, 1.0]))
            target.keep_still()
            for _ in range(90): og.sim.step()
            og.sim.update_handles()
            assert torch.isfinite(robot.get_joint_positions()).all()
            settled = target.get_position_orientation()[0].clone()
            target_lo, _ = target.aabb
            if abs(float(target_lo[2] - hi[2])) > 0.03:
                raise RuntimeError("Bottle did not settle on the table")
            goal = selector.select(target, state.obs)
            start = robot.get_position_orientation()[0].clone()
            if args.mode == "near":
                start[:2] = torch.tensor(goal[:2])
            else:
                choices = []
                # Sample starts from the loaded living room rather than the entire
                # connected floor, which is dominated by outdoor garden pixels.
                grid = scene.trav_map._erode_trav_map(scene.trav_map.floor_map[0].clone(), robot=robot)
                room_mask = scene.seg_map.room_sem_map == scene.seg_map.room_sem_name_to_sem_id["living_room"]
                if args.full_scene:
                    room_mask |= scene.seg_map.room_sem_map == scene.seg_map.room_sem_name_to_sem_id["corridor"]
                mask = room_mask & (grid == 255)
                cells = torch.stack(torch.where(mask), dim=1)
                points = scene.trav_map.map_to_world(cells)
                order = torch.argsort(torch.linalg.norm(points - torch.tensor(goal[:2]), dim=1), descending=True)
                stride = max(1, len(order) // 150)
                inspected = []
                start_points = ([torch.tensor(args.start_xy)] if args.start_xy else [points[index] for index in order[::stride]])
                for start_xy in start_points:
                    point = torch.tensor([*start_xy.tolist(), 0.0])
                    if not selector.free(point[:2]) or room_type(scene, point[:2]) not in result["allowed_path_rooms"]:
                        continue
                    path, dist = scene.get_shortest_path(0, point[:2], torch.tensor(goal[:2]), entire_path=True, robot=robot)
                    inspected.append({"point": point.tolist(), "geodesic_m": float(dist) if dist is not None else None})
                    if path is not None and 5 <= float(dist) <= 10 and all(
                        room_type(scene, p) in result["allowed_path_rooms"] for p in path):
                        choices.append((abs(float(dist) - 7.0), point.clone(), float(dist)))
                        if len(choices) >= 1: break
                json_save(out / "start_candidates.json", inspected)
                if not choices: raise RuntimeError("No 5–10 m traversable start found")
                _, point, distance = min(choices, key=lambda item: item[0])
                start[:2] = point[:2]
                result["navigation"]["initial_geodesic_m"] = distance
            robot.set_position_orientation(start, T.euler2quat(torch.tensor([0.0, 0.0, goal[2]])))
            robot.keep_still()
            for _ in range(5): og.sim.step()
            og.sim.update_handles()
            assert torch.isfinite(robot.get_joint_positions()).all()
            if float(torch.linalg.norm(target.get_position_orientation()[0] - settled)) > 0.005:
                raise RuntimeError("Base initialization disturbed the bottle")
            obs, _ = ev.env.get_obs()
            state.obs = ev._preprocess_obs(obs[0], state)
            result.update(initial_target_position=settled.tolist(), initial_base_position=start.tolist(),
                          goal_pose=list(goal), table=args.table, table_aabb=[lo.tolist(), hi.tolist()])
            Image.fromarray(array(state.obs[CAMERAS[0]])[..., :3]).save(out / "initial_head.png")
            recorder = Recorder(ev, target, out, result)
            signal.signal(signal.SIGINT, lambda *_: setattr(recorder, "stop_requested", True))
            if args.mode == "full":
                result["navigation"]["executed"] = True
                Navigator(ev, recorder).navigate_to(goal)
                if float(torch.linalg.norm(target.get_position_orientation()[0] - settled)) > 0.03:
                    raise RuntimeError("Navigation disturbed the table bottle; do not reset the object to hide it")
            FrozenManipulator(ev, recorder, args.max_manipulation_steps).execute_frozen_vla(state.obs, args.instruction)
        except Exception as exc:
            result["error"] = repr(exc)
            result["stop_reason"] = "exception"
            print(repr(exc), flush=True)
            raise
        finally:
            if recorder is not None:
                recorder.close()
            json_save(out / "result.json", result)
            print(json.dumps({k: v for k, v in result.items() if k != "policy"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
