"""Single-episode BEHAVIOR environment for a sensor/action policy interface."""
import math
import time
from copy import deepcopy
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import omnigibson as og
from omnigibson.macros import gm
from omnigibson.controllers import ControllerView, IsGraspingState
from omnigibson.object_states import Inside, OnTop
from omnigibson.utils.sampling_utils import raytest
from omnigibson.utils.usd_utils import RigidContactAPI
import omnigibson.utils.transform_utils as T
from fetch_dispose_catalog import ROOT, ASSETS, read, episode_protocol
from export_fetch_dispose_recipes import restore_background_values
from fetch_dispose_floors import runtime_check
from fetch_dispose_probe import arr, camera
from fetch_dispose_evaluator import Evaluator, Frame
from fetch_dispose_robot_profiles import (load_robot_profile, bind_cameras, validate_native_action,
    native_action_spec, proprioception_spec, gripper_group_for_arm, gripper_is_closed)


class FetchDisposeEnv:
    """Reuse one scene per process; policies receive observe(), not simulator objects."""
    def __init__(self, episode_directory, max_seconds=600., environment=None, max_wall_seconds=None,
                 protocol_override=None):
        self.directory = Path(episode_directory).resolve()
        self.episode = read(self.directory/"episode.json")
        self.protocol = deepcopy(protocol_override) if protocol_override is not None else episode_protocol(self.directory)
        if environment is None:
            gm.HEADLESS=True; gm.RENDER_VIEWER_CAMERA=True; gm.USE_GPU_DYNAMICS=False
            gm.ENABLE_TRANSITION_RULES=False
        self.env = environment if environment is not None else og.Environment(configs=dict(
            env=dict(action_frequency=30, rendering_frequency=30, physics_frequency=120),
            scene=dict(type="InteractiveTraversableScene", scene_model=self.episode["scene"],
                       scene_file=str(self.directory/"scene.json"), include_robots=True)))
        self.scene, self.robot = self.env.scene, self.env.robots[0][0]
        self.scene_model = self.episode["scene"]
        self.reference_objects = (read(ASSETS/"scenes"/self.scene_model/"json"/f"{self.scene_model}_best.json")
                                  ["state"]["registry"]["object_registry"])
        self.floor_check = runtime_check(self.scene) if self.protocol.get("single_floor_required") else None
        self.reset(episode_directory, max_seconds, max_wall_seconds, protocol_override=protocol_override)

    def reset(self, episode_directory, max_seconds=600., max_wall_seconds=None, protocol_override=None):
        """Restore another saved episode in this scene through OG's native loader."""
        self.directory = Path(episode_directory).resolve()
        self.episode = read(self.directory/"episode.json")
        self.protocol = deepcopy(protocol_override) if protocol_override is not None else episode_protocol(self.directory)
        profile=load_robot_profile(self.episode.get("robot_profile",self.protocol.get("robot_profile","r1pro")))
        if hasattr(self,"profile") and self.profile.profile_id!=profile.profile_id:
            raise ValueError("Start a new simulator process when changing robot profiles")
        self.profile=profile
        self.instruction = self.episode["instruction"]
        if self.protocol.get("completion_mode") == "grasp_lift_hold":
            label = self.protocol["categories"][self.episode["category"]]
            limits = self.protocol["constraints"]
            self.instruction = (f"Find the {label}, grasp it, lift it at least {limits['lift_m']*100:g} cm, "
                                f"and hold it for {limits['stable_seconds']:g} seconds.")
        if self.episode["scene"] != self.scene_model:
            raise ValueError("Start a new process when changing scene models")
        self.scene.restore(str(self.directory/"scene.json"))
        self.refresh_handles()
        if self.robot.grasping_mode != "physical":
            raise ValueError("This benchmark requires physical grasping")
        self.target = self.scene.object_registry("name", self.episode["target_name"])
        self.bin = self.scene.object_registry("name", self.episode["bin_name"])
        self.initial_z = float(self.target.get_position_orientation()[0][2])
        self.origin, q = [v.clone() for v in self.robot.get_position_orientation()]
        self.origin_yaw = float(T.quat2euler(q)[2])
        self.origin_rotation = T.quat2mat(T.euler2quat(torch.tensor([0., 0., self.origin_yaw])))
        self.dt, self.steps = og.sim.get_sim_step_dt(), 0
        self.wall_clock_started = None
        limits = self.protocol["constraints"]
        # Stationary load checks still use their explicit two simulation seconds;
        # policy rollouts inherit a wall-clock protocol through the runner.
        protocol_sim_limit=limits.get('max_sim_seconds')
        if protocol_sim_limit is None:protocol_sim_limit=math.inf
        self.evaluator = Evaluator(lift_m=limits["lift_m"], stable_seconds=limits["stable_seconds"],
            max_sim_seconds=min(max_seconds,protocol_sim_limit) if max_wall_seconds is None else math.inf,
            max_wall_seconds=max_wall_seconds,
            grasp_attempt_limit=limits["grasp_attempt_limit"],
            completion_mode=self.protocol.get("completion_mode", "pick_carry_release_stop"))
        self.attempts = 0
        self.closed = {arm: False for arm in self.robot.arm_names}
        self.held = False
        self.hold = torch.zeros(self.robot.action_dim)
        for name, (group, index) in self.robot.controllers.items():
            self.hold[self.robot.controller_action_idx[name]] = ControllerView.compute_no_op_action(group,index)
        self.hold[self.robot.controller_action_idx["base"]] = 0.
        self.cameras = bind_cameras(self.robot.sensors,self.profile)
        self.primary_camera = self.profile.primary_camera
        self.proprio_schema = proprioception_spec(self.profile,self.robot)
        # Keep native camera names, dimensions and joint values. Missing wrists
        # are not fabricated for single-arm or body-camera embodiments.
        self.volumes = [link for link in self.bin.links.values()
                        if link.is_meta_link and link.meta_link_type in ("fillable", "openfillable")]
        if not self.volumes: raise ValueError("Bin has no fillable volume")
        # Native scene.restore updates PhysX state. With unchanged topology,
        # Isaac 6 can still render the preceding episode's articulated link
        # transforms until Fabric is synchronized. Flush that state explicitly;
        # rendering alone does not advance the task or settle any object.
        og.sim.sync_physx_to_fabric()
        # Textures/materials may still load asynchronously in a large scene.
        # Finish their render-only initialization before the first step can
        # capture OG's Warp object-state graph. This wait precedes the policy
        # wall-clock timer and never advances physics or changes saved poses.
        from isaacsim.core.simulation_manager import SimulationManager
        import omni.usd
        if not SimulationManager.is_default_callback_enabled('stage_open'):
            raise RuntimeError('Isaac asset-loading callbacks are disabled; texture readiness is unavailable')
        loading_deadline=time.monotonic()+180.
        ready_frames=0
        while ready_frames<6:
            og.sim.render()
            loading=(SimulationManager.assets_loading() or
                     omni.usd.get_context().get_stage_loading_status()[2]>0)
            ready_frames=0 if loading else ready_frames+1
            if time.monotonic()>loading_deadline:
                raise TimeoutError('Scene textures/materials did not finish loading within 180 initialization seconds')
        torch.cuda.synchronize()
        self.refresh_handles()

    def refresh_handles(self):
        # Rendering after a topology-changing restore can invalidate Isaac's
        # articulation tensor view. Use OG's normal handle reconstruction.
        if not self.robot._articulation_view.is_physics_handle_valid():
            og.sim.update_handles()

    def loaded_pose_errors(self):
        self.refresh_handles()
        errors = {}
        for name, obj in [("robot", self.robot), ("target", self.target), ("bin", self.bin)]:
            actual = [arr(v) for v in obj.get_position_orientation()]
            expected = [np.asarray(v) for v in self.episode[name+"_pose"]]
            errors[name+"_position_m"] = float(np.max(np.abs(actual[0]-expected[0])))
            errors[name+"_quaternion"] = float(min(np.max(np.abs(actual[1]-expected[1])),
                                                       np.max(np.abs(actual[1]+expected[1]))))
        errors["joint_position"] = float(np.max(np.abs(arr(self.robot.get_joint_positions())-
                                                          np.asarray(self.episode["robot_qpos"]))))
        if self.episode.get("background_adjustments"):
            errors.update(background_position_m=0.,background_quaternion=0.,background_joint_position=0.)
            for adjustment in self.episode["background_adjustments"]:
                name=adjustment["name"];obj=self.scene.object_registry("name",name)
                expected=restore_background_values(self.reference_objects[name],adjustment)
                position,orientation=[arr(v) for v in obj.get_position_orientation()]
                q=np.asarray(expected["orientation"])
                errors["background_position_m"]=max(errors["background_position_m"],float(np.max(np.abs(position-expected["position"]))))
                errors["background_quaternion"]=max(errors["background_quaternion"],float(min(np.max(np.abs(orientation-q)),np.max(np.abs(orientation+q)))))
                if "joint_positions" in expected:
                    errors["background_joint_position"]=max(errors["background_joint_position"],
                        float(np.max(np.abs(arr(obj.get_joint_positions())-expected["joint_positions"]))))
        return errors

    def action_spec(self):
        return native_action_spec(self.profile,self.robot,self.hold.numpy().copy())

    def initial_visibility(self):
        """Initialization validation only; segmentation never enters policy observations."""
        counts={}
        for key,sensor in self.cameras.items():
            obs,info=sensor.get_obs()
            if "seg_instance" not in obs:raise ValueError("Visibility validation requires instance segmentation")
            seg=obs["seg_instance"]
            counts[key]={name:sum(int((seg==int(i)).sum()) for i,value in info["seg_instance"].items() if value==name)
                         for name in [self.target.name,self.bin.name]}
        return counts

    def hold_layout_check(self):
        support=self.scene.object_registry("name",self.episode["support"])
        return dict(target_on_support=bool(self.target.states[OnTop].get_value(support)),
                    bin_on_floor=abs(float(self.bin.aabb[0][2]))<=.04)

    def observe(self):
        """Native public sensors and robot schema; target/bin truth stays in evaluation."""
        images = {};calibrations = {};depth = None
        self.refresh_handles()
        position, quaternion = self.robot.get_position_orientation()
        local = self.origin_rotation.T @ (position-self.origin)
        dyaw = float(T.quat2euler(quaternion)[2])-self.origin_yaw
        for key,sensor in self.cameras.items():
            data,_=sensor.get_obs()
            images[key]=arr(data["rgb"])[...,:3].copy()
            if key==self.primary_camera:
                depth=arr(data["depth_linear"]).copy()
            cp,cq=sensor.get_position_orientation()
            calibrations[key]=dict(K=arr(sensor.intrinsic_matrix).copy(),
                position=arr(self.origin_rotation.T @ (cp-self.origin)).copy(),
                rotation=arr(self.origin_rotation.T @ T.quat2mat(cq)).copy())
        proprio=arr(self.robot.get_proprioception()[0]).copy()
        schema=dict(embodiment_id=self.profile.profile_id,robot_model=self.profile.model,
            primary_camera=self.primary_camera,cameras={k:list(v.shape) for k,v in images.items()},
            proprio=self.proprio_schema,action_dimension=self.robot.action_dim)
        return dict(rgb=images,head_depth=depth,proprio=proprio,
            relative_odometry=np.array([float(local[0]),float(local[1]),math.atan2(math.sin(dyaw),math.cos(dyaw))],dtype=np.float32),
            head_camera=calibrations[self.primary_camera],camera_calibration=calibrations,
            embodiment=schema,instruction=self.instruction,time_s=self.steps*self.dt)

    def geometry_inside(self):
        points = [link.visual_boundary_points_world for link in self.target.links.values() if not link.is_meta_link]
        points = [p for p in points if p is not None and len(p)]
        if not points: return False
        points = torch.cat(points)
        inside = torch.zeros(len(points), dtype=torch.bool)
        for volume in self.volumes:
            inside |= volume.check_points_in_volume(points)
        return bool(inside.all())

    def step(self, action, stop=False):
        action = torch.as_tensor(validate_native_action(action,self.robot.action_dim),dtype=torch.float32)
        if self.evaluator.done: raise RuntimeError("Episode already ended")
        newly_closed = []
        for arm in self.robot.arm_names:
            group=gripper_group_for_arm(self.profile,arm,self.robot.controller_action_idx)
            index=int(self.robot.controller_action_idx[group][0])
            closed=gripper_is_closed(self.profile,group,float(action[index]))
            if closed is True:
                if not self.closed[arm]:newly_closed.append(arm)
                self.closed[arm]=True
            elif closed is False:
                self.closed[arm]=False
        if newly_closed and not self.held:
            self.attempts += 1
        if not self.robot._articulation_view.is_physics_handle_valid(): og.sim.update_handles()
        self.env.step(action.unsqueeze(0))
        self.steps += 1
        grasp = {arm: self.robot.is_grasping(arm,candidate_obj=self.target)==IsGraspingState.TRUE for arm in self.robot.arm_names}
        self.held = any(grasp.values())
        contact = RigidContactAPI.is_in_contact(scene_idx=self.scene.idx, query_set=[self.robot],
                    with_set=[self.target], ignore_set=None, current_only=True)
        inside = bool(self.target.states[Inside].get_value(self.bin))
        base, quat = self.robot.get_position_orientation()
        position = self.target.get_position_orientation()[0]
        frame = Frame(time_s=self.steps*self.dt, target_lift_m=float(position[2])-self.initial_z,
            physical_grasp=self.held, inside=inside, geometry_inside=inside and self.geometry_inside(),
            released=not self.held and not contact,
            linear_speed_m_s=float(torch.linalg.norm(self.target.get_linear_velocity())),
            angular_speed_rad_s=float(torch.linalg.norm(self.target.get_angular_velocity())),
            base_xy=tuple(base[:2].tolist()), stop=bool(stop), grasp_attempt_count=self.attempts,
            wall_time_s=time.monotonic()-self.wall_clock_started if self.wall_clock_started is not None else None)
        result = self.evaluator.update(frame)
        info = dict(result, base_position=base.tolist(), base_orientation=quat.tolist(),
                    target_position=position.tolist(), bin_position=self.bin.get_position_orientation()[0].tolist(),
                    grasp=grasp, lift_m=frame.target_lift_m, inside=inside,
                    geometry_inside=frame.geometry_inside, released=frame.released, grasp_attempt_count=self.attempts)
        return self.observe(), result["done"], info

    def render(self, observation, label):
        base = self.robot.get_position_orientation()[0]
        look = base+torch.tensor([0.,0.,.8]); eye=base+torch.tensor([1.,1.,1.7])
        found=False
        # This scene-map lookup affects only the spectator camera, never the
        # public observation or the submitted policy's navigation decisions.
        grid=self.scene.trav_map.floor_map[0]
        for radius in [1.3,.9,.6]:
            for angle in [2.35,1.57,3.14,.79,-2.35,-1.57,0.,-.79]:
                offset=torch.tensor([radius*math.cos(angle),radius*math.sin(angle),1.7])
                trial=base+offset
                cells=[self.scene.trav_map.world_to_map((base+offset*t)[:2]).long() for t in np.linspace(.1,1,8)]
                if not all(bool(((ij>=0)&(ij<torch.tensor(grid.shape))).all() and grid[ij[0],ij[1]]==255) for ij in cells):continue
                hit=raytest(trial,look)
                if not hit["hit"] or hit.get("rigidBody","").startswith(self.robot.prim_path):
                    eye=trial;found=True;break
            if found:break
        if any(token in label for token in ('DISPOSE','MOVE ABOVE BIN','RELEASE','SUCCESS')):
            receptacle=self.bin.get_position_orientation()[0]
            if float(torch.linalg.norm(receptacle[:2]-base[:2]))<2.0:
                focus=receptacle+torch.tensor([0.,0.,.18])
                candidate_look=(focus+base+torch.tensor([0.,0.,.9]))/2
                found=False
                for height in [2.4,2.2,1.9]:
                    for radius in [.7,.25,1.2]:
                        for angle in [2.35,.79,-2.35,-.79,0.,1.57,3.14,-1.57]:
                            trial=receptacle+torch.tensor([radius*math.cos(angle),radius*math.sin(angle),height])
                            bin_hit=raytest(trial,focus);robot_hit=raytest(trial,base+torch.tensor([0.,0.,.9]))
                            bin_visible=(not bin_hit['hit'] or any(bin_hit.get('rigidBody','').startswith(obj.prim_path)
                                         for obj in (self.bin,self.target)))
                            robot_visible=not robot_hit['hit'] or robot_hit.get('rigidBody','').startswith(self.robot.prim_path)
                            if bin_visible and robot_visible:
                                eye=trial;look=candidate_look;found=True;break
                        if found:break
                    if found:break
        camera(eye.tolist(),look.tolist())
        # Wider spectator framing keeps the full robot and nearby receptacle
        # visible. Robot observation cameras and policy inputs are unchanged.
        og.sim.viewer_camera.focal_length=11.
        og.sim.render()
        canvas=Image.new("RGB",(1280,720))
        rgb=arr(og.sim.viewer_camera.get_obs()[0]["rgb"])[...,:3]
        canvas.paste(Image.fromarray(rgb).resize((960,640)),(0,64))
        panel_height=min(208,640//len(self.cameras))
        for i,key in enumerate(self.cameras):
            canvas.paste(Image.fromarray(observation["rgb"][key]).resize((208,panel_height)),(992,64+i*panel_height))
        draw=ImageDraw.Draw(canvas)
        draw.text((12,10),f"FETCH AND DISPOSE | {label} | {self.steps*self.dt:.2f}s",fill="white")
        draw.text((12,32),self.episode["instruction"],fill="white")
        return np.asarray(canvas)

    def close(self):
        try: og.shutdown()
        except SystemExit: pass
