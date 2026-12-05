"""Known-goal integration demo on an unchanged, saved FD600 episode.

This is an oracle navigation demonstration, not an unknown-environment score.
Only environment initialization restores poses. Every subsequent movement uses
the native 23-dimensional robot action interface; grasp actions come from pi0.5.
"""
import argparse
from contextlib import nullcontext
from importlib.metadata import version
from itertools import count
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch

from fetch_dispose_catalog import ROOT, read, save
from fetch_dispose_env import FetchDisposeEnv
from fetch_dispose_ukgnav_pi05 import Policy as FrozenPolicy
from run_fetch_dispose import validate_observation, close_simulator
from fetch_dispose_timing import WallClockBudget, WallClockExpired
from fetch_dispose_tracks import protocol_for_track, normalize_track, track_name
from table_cola_demo import Navigator
import omnigibson.utils.transform_utils as T


class EpisodeFinished(Exception):
    pass


def allocate_named_controller_commands(prediction, spec, native_commands):
    """Compose the declared controller groups, rather than editing unnamed DOFs."""
    prediction=np.asarray(prediction,np.float32)
    if prediction.shape!=(spec['dimension'],):raise ValueError('Invalid VLA action dimension')
    allocated=np.empty_like(prediction);covered=[]
    for name,indices in spec['indices'].items():
        indices=np.asarray(indices,int)
        command=np.asarray(native_commands[name] if name in native_commands else prediction[indices],np.float32)
        if command.shape!=indices.shape:raise ValueError('Controller command shape mismatch: '+name)
        allocated[indices]=command;covered.extend(indices.tolist())
    if sorted(covered)!=list(range(spec['dimension'])):raise ValueError('Controller groups must partition the action')
    return allocated


class Demo:
    def __init__(self, args):
        self.args=args;self.out=Path(args.output).resolve()
        self.out.mkdir(parents=True,exist_ok=False)
        self.env=self.video=self.log=self.vla=self.budget=None
        self.interrupted=False;self.phase='ENVIRONMENT INIT';self.info={}
        self.result=dict(status='loading',success=False,episode_id=Path(args.episode).name,
            benchmark_name='Find2Act-Bench',track_name=track_name(args.track),
            mode='known_goal_demonstration',eligible_unknown_environment_score=False,
            privileged_inputs=['scene traversability map','target/bin navigation goals',
                               'native grasp/lift state for phase transition'],
            policy_input_ground_truth=False,parameters_frozen=True,
            post_initialization_pose_writes=False,navigation={},
            runtime={x:version(x) for x in ['omnigibson','isaacsim','torch']},
            model='VivekChandra/pi05-behavior-2026-dexterity',
            task_conditions=dict(grasp=args.grasp_instruction,dispose=args.dispose_instruction),
            custom_prompt_override=False,
            model_revision='2b977b566a0da8febeb5629b8ea17ee7ea23eebd')
        self.result.update(timing_mode='wall_clock' if args.max_wall_seconds is not None else 'simulation',
            wall_time_limit_s=args.max_wall_seconds,stage_time_limits_enabled=args.max_wall_seconds is None,
            disposal_base_controller=args.dispose_base_controller)
        save(self.out/'result.json',self.result)

    def step(self, action, phase, source):
        if self.interrupted or (self.out/'STOP').exists():raise KeyboardInterrupt('Operator stopped demo')
        if self.budget:self.budget.check()
        self.phase=phase
        action=np.asarray(action,np.float32).copy()
        action_details={}
        if source=='frozen_pi05':
            action_details['vla_prediction']=action.tolist()
            owners={name:'frozen_pi05' for name in self.spec['indices']}
            if phase=='VLA DISPOSE' and self.args.dispose_base_controller=='native_hold':
                base_indices=self.spec['indices']['base']
                command=self.spec['hold_action'][base_indices]
                if not np.all((command>=self.base_command_limits[0])&(command<=self.base_command_limits[1])):
                    raise ValueError('Native parked-base command outside controller limits')
                action=allocate_named_controller_commands(action,self.spec,{'base':command})
                owners['base']='native_velocity_hold'
                source='frozen_pi05_manipulation_with_native_base_hold'
            action_details['controller_ownership']=owners
        if source.startswith('upstream_OG_'):
            # Tune only the navigation controller's velocities through its
            # declared base command indices and native input limits.
            indices=self.spec['indices']['base']
            precision=source.endswith('_precision')
            linear=min(1.,self.args.navigation_speed_scale) if precision else self.args.navigation_speed_scale
            angular=min(1.,self.args.navigation_turn_scale) if precision else self.args.navigation_turn_scale
            action[indices]*=[linear,linear,angular]
            action[indices]=np.clip(action[indices],*self.base_command_limits)
        if phase=='CARRY TO BIN' and self.args.carry_base_control=='slew_limited':
            # Apply velocity slew limits to the navigation controller, never to
            # VLA predictions. Reduce acceleration of the held object.
            indices=self.spec['indices']['base'];old=self.last_action[indices]
            action[indices]=old+np.clip(action[indices]-old,[-.02,-.02,-.012],[.02,.02,.012])
            source+=' with_velocity_slew_limit'
        with self.budget.finish_native_step() if self.budget else nullcontext():
            self.obs,done,self.info=self.env.step(action)
        if done and self.budget:self.budget.cancel()
        elif self.budget:self.budget.check()
        self.last_action=action.copy()
        self.log.write(json.dumps(dict(step=self.env.steps,phase=phase,action_source=source,
            action=np.asarray(action).tolist(),**action_details,**self.info))+'\n')
        if self.env.steps%3==0 or done:
            rendered=self.env.render(self.obs,'KNOWN GOALS | '+phase)
            with self.budget.finish_artifact_write() if self.budget and not done else nullcontext():
                self.video.append_data(rendered)
        if self.env.steps==1 or self.env.steps%30==0 or done:
            np.savez_compressed(self.out/'rgb'/f'{self.env.steps:06d}.npz',**self.obs['rgb'],
                head_depth=self.obs['head_depth'],proprio=self.obs['proprio'],
                relative_odometry=self.obs['relative_odometry'])
            self.result.update(self.info,steps=self.env.steps,phase=phase)
            save(self.out/'result.json',self.result)
        if done:
            self.result.update(self.info,status='finished',steps=self.env.steps,phase=phase)
            Image.fromarray(self.env.render(self.obs,'SUCCESS' if self.info['success'] else 'STOP')).save(self.out/'final.png')
            raise EpisodeFinished()

    def navigation_path(self,start,goal):
        # Use the same bin obstacle that task generation includes in its map.
        # This changes planner input only; the physical bin stays untouched.
        trav=self.env.scene.trav_map
        original=trav.floor_map[0].clone()
        lo,hi=self.env.bin.aabb
        corners=trav.world_to_map(torch.stack([lo[:2],hi[:2]])).long()
        low=corners.min(0).values;high=corners.max(0).values
        try:
            trav.floor_map[0][max(0,int(low[0])):int(high[0])+1,
                              max(0,int(low[1])):int(high[1])+1]=0
            return self.env.scene.get_shortest_path(0,start[:2],torch.tensor(goal[:2]),
                                                    entire_path=True,robot=self.env.robot)
        finally:
            trav.floor_map[0]=original

    def replay_target_navigation(self):
        """Replay native navigation commands; grasp predictions remain live."""
        path=Path(self.args.replay_target_navigation)
        reference=read(path.parent/'result.json')
        if reference['episode_id']!=self.env.episode['episode_id']:
            raise ValueError('Navigation recording belongs to another episode')
        report=dict(reference['navigation']['NAVIGATE TO TARGET'])
        report['reference_handoff_position']=report.pop('final_position',None)
        report.pop('position_error_m',None);report.pop('yaw_error_rad',None)
        report['controller']='recorded native navigation actions, physical execution'
        report['replayed_manipulation_actions']=False
        self.result['navigation']['NAVIGATE TO TARGET']=report
        count=0
        with path.open() as stream:
            for line in stream:
                row=json.loads(line)
                if row.get('phase')!='NAVIGATE TO TARGET':continue
                self.step(row['action'],'NAVIGATE TO TARGET','recorded_native_navigation')
                count+=1
        if not count:raise ValueError('No target-navigation actions in the recording')
        pos,quat=self.env.robot.get_position_orientation()
        goal=report['goal'];yaw=float(T.quat2euler(quat)[2])
        error=float(torch.linalg.norm(pos[:2]-torch.tensor(goal[:2])))
        heading_error=math.atan2(math.sin(yaw-goal[2]),math.cos(yaw-goal[2]))
        report.update(replayed_navigation_steps=count,final_position=pos.tolist(),
                      position_error_m=error,yaw_error_rad=heading_error)
        if error>.1 or abs(heading_error)>.1:
            raise RuntimeError('Recorded navigation did not reach the original goal')

    def navigate(self, goal, phase, carrying_arm=None):
        robot=self.env.robot;scene=self.env.scene
        ev=SimpleNamespace(env=self.env.env,instance_eval_states=[
            SimpleNamespace(env_accessor=SimpleNamespace(robot=robot))])
        follower=Navigator(ev,None).follower
        if carrying_arm is not None:
            follower._hold[robot.controller_action_idx['gripper_'+carrying_arm]]=-1.
        start=robot.get_position_orientation()[0]
        path,distance=self.navigation_path(start,goal)
        if path is None:
            # VLA base adjustments can end just outside the eroded static grid.
            # Re-enter a nearby valid cell with real base actions, then invoke
            # the same upstream A* planner. Never move or snap the robot pose.
            import cv2
            trav=scene.trav_map;raw=trav.floor_map[0].numpy()
            free=trav._erode_trav_map(trav.floor_map[0].clone(),robot=robot).numpy()
            _,labels=cv2.connectedComponents((free==255).astype(np.uint8),connectivity=4)
            g=trav.world_to_map(torch.tensor(goal[:2])).long();label=labels[g[0],g[1]]
            if label==0:raise RuntimeError('Navigation goal is outside the traversable component')
            candidates=np.argwhere((labels==label)&(cv2.erode(free,np.ones((3,3),np.uint8))==255))
            points=trav.map_to_world(torch.tensor(candidates)).float()
            distances=torch.linalg.norm(points-start[:2],dim=1)
            recovered=False
            for index in torch.argsort(distances)[:100]:
                point=points[index]
                if float(distances[index])>.75:break
                cells=[trav.world_to_map(start[:2]*(1-t)+point*t).long() for t in np.linspace(0,1,20)]
                if not all(raw[c[0],c[1]]==255 or
                           float(torch.linalg.norm(trav.map_to_world(c)-start[:2]))<=.35 for c in cells):continue
                yaw=float(T.quat2euler(robot.get_position_orientation()[1])[2])
                for action in follower._navigate_to_pose_direct((float(point[0]),float(point[1]),yaw),low_precision=False):
                    self.step(action.numpy(),phase,'upstream_OG_local_reentry_known_map')
                start=robot.get_position_orientation()[0]
                path,distance=self.navigation_path(start,goal)
                if path is not None:
                    self.result.setdefault('map_reentry',[]).append(dict(phase=phase,point=point.tolist()))
                    recovered=True;break
            if not recovered:raise RuntimeError('No safe local re-entry to the upstream navigation map')
        path=torch.cat((path,torch.tensor([goal[:2]])))
        report=dict(goal=list(goal),start=start.tolist(),planned_path=path.tolist(),geodesic_m=float(distance),
                    bin_obstacle_source='current simulator AABB, known-goal demonstration only')
        self.result['navigation'][phase]=report
        for i,point in enumerate(path[1:]):
            final=i==len(path[1:])-1
            delta=point-robot.get_position_orientation()[0][:2]
            if not final and float(torch.linalg.norm(delta))<.15:continue
            yaw=goal[2] if final else math.atan2(float(delta[1]),float(delta[0]))
            for action in follower._navigate_to_pose_direct((float(point[0]),float(point[1]),yaw),low_precision=not final):
                if final:
                    position,orientation=robot.get_position_orientation()
                    distance_error=float(torch.linalg.norm(position[:2]-torch.tensor(goal[:2])))
                    heading=float(T.quat2euler(orientation)[2])
                    heading_error=math.atan2(math.sin(heading-goal[2]),math.cos(heading-goal[2]))
                    if distance_error<=.005 and abs(heading_error)<=.015:break
                source='upstream_OG_waypoint_follower_known_goal'+('_precision' if final else '')
                self.step(action.numpy(),phase,source)
        for action in follower._rotate_in_place(follower._get_robot_pose_from_2d_pose(goal),angle_threshold=.015):
            self.step(action.numpy(),phase,'upstream_OG_waypoint_follower_known_goal_precision')
        for _ in range(15):self.step(follower._hold.numpy(),phase,'native_joint_hold')
        pos,quat=robot.get_position_orientation()
        error=float(torch.linalg.norm(pos[:2]-torch.tensor(goal[:2])))
        yaw_error=math.atan2(math.sin(float(T.quat2euler(quat)[2])-goal[2]),math.cos(float(T.quat2euler(quat)[2])-goal[2]))
        report.update(final_position=pos.tolist(),position_error_m=error,yaw_error_rad=yaw_error)
        if error>.1 or abs(yaw_error)>.1:raise RuntimeError('Navigation did not reach its goal pose')

    def compact_carry(self,arm):
        from r1pro_carry_kinematics import R1ProKinematics
        kin=R1ProKinematics(arm,self.obs['proprio'],include_trunk=True)
        q=kin.joints(self.obs['proprio']);pose=kin.pose(q)
        xyz=np.asarray(pose.translation).ravel();rotation=pose.rotation.matrix()
        measured=self.obs['proprio'][17:20] if arm=='left' else self.obs['proprio'][42:45]
        error=float(np.linalg.norm(xyz-measured))
        if error>.005:raise RuntimeError(f'URDF/public end-effector mismatch: {error}')
        high=max(float(xyz[2])+.08,1.2)
        goals=[np.array([xyz[0],xyz[1],high]),np.array([.50,.20 if arm=='left' else -.20,high])]
        commands=[];previous=xyz.copy()
        for goal in goals:
            count=max(2,int(np.ceil(np.linalg.norm(goal-previous)/.015)))
            for position in np.linspace(previous,goal,count+1)[1:]:
                solution=kin.solve(position,rotation,q)
                if solution is None:raise RuntimeError('No continuous Lula IK solution for carrying posture')
                count_q=max(1,int(np.ceil(np.max(np.abs(solution-q))/.01)))
                commands.extend(np.linspace(q,solution,count_q+1)[1:]);q=solution
            previous=goal
        hold=self.last_action.copy();missing=0
        self.result['carry_posture']=dict(controller='NVIDIA Lula IK',grasp_source='frozen_pi05',
            initial_eef=xyz.tolist(),goal_eef=goals[-1].tolist(),fk_error_m=error,
            actions=len(commands),object_pose_writes=False)
        for q in [*commands,*([q]*60)]:
            self.step(kin.action(hold,self.spec['indices'],q),'RETRACT FOR TRANSPORT','Lula_IK_joint_position_targets')
            missing=0 if self.info['grasp'][arm] else missing+1
            if missing>20:raise RuntimeError('Grasp lost while retracting the carrying arm')

    def vla_action(self, counter):
        if self.budget:self.budget.check()
        batch=self.vla.policy_input(self.obs)
        if counter%20==0:
            np.savez_compressed(self.out/'vla_inputs'/f'{self.phase}_{counter:05d}.npz',
                **{k:v.numpy() for k,v in batch.items()})
        tick=time.monotonic();action=self.vla.client.forward(batch).numpy()[0]
        if self.budget:self.budget.check()
        if counter%20==0:
            self.vla.event('vla_chunk',phase=self.phase,task=self.vla.instruction,
                           latency_ms=1000*(time.monotonic()-tick))
        self.vla.step+=1
        return action

    def aligned_carry_goal(self, goal):
        """Known-goal navigation yaw only; arm/gripper actions still come from VLA."""
        base,quat=self.env.robot.get_position_orientation()
        carried=self.env.target.get_position_orientation()[0]
        local=T.quat2mat(quat).T@(carried-base)
        bin_position=self.env.bin.get_position_orientation()[0]
        bearing=math.atan2(float(bin_position[1])-goal[1],float(bin_position[0])-goal[0])
        yaw=bearing-math.atan2(float(local[1]),float(local[0]))
        result=[goal[0],goal[1],math.atan2(math.sin(yaw),math.cos(yaw))]
        self.result['place_navigation_alignment']=dict(original_goal=list(goal),goal=result,
            carried_target_local=local.tolist(),controller='base navigation yaw only',
            position_source='known target/bin state, oracle demonstration only',
            changes_vla_actions=False)
        return result

    def start_static_disposal_prompt(self):
        """Restart inference with a static goal sentence; keep the real episode untouched."""
        prompt=self.args.dispose_natural_prompt
        self.vla.stop_vla()
        values=dict(B1K_PI05_PYTHON=str(ROOT/'scripts/pi05_prompt_python.sh'),
                    F2A_PI05_REAL_PYTHON=os.environ.get('F2A_PI05_REAL_PYTHON',
                        str(ROOT/'upstream/openpi-b1k/.venv/bin/python')),
                    F2A_PI05_STATIC_PROMPT=prompt)
        previous={name:os.environ.get(name) for name in values}
        try:
            os.environ.update(values)
            self.vla.start_vla(self.obs,'picking_up_trash')
        finally:
            for name,value in previous.items():
                if value is None:os.environ.pop(name,None)
                else:os.environ[name]=value
        self.result.update(custom_prompt_override=True,actual_disposal_prompt=prompt,
            custom_prompt_started_step=self.env.steps)
        self.vla.event('static_disposal_goal_prompt',actual_prompt=prompt,
            simulator_step=self.env.steps,parameters_frozen=True,continuous_episode=True)
        save(self.out/'result.json',self.result)

    def dispose_with_ik(self,arm):
        from r1pro_carry_kinematics import plan_above_receptacle
        base,quat=self.env.robot.get_position_orientation()
        local=T.quat2mat(quat).T@(self.env.bin.get_position_orientation()[0]-base)
        commands,details=plan_above_receptacle(arm,self.obs['proprio'],self.last_action,
                                             self.spec['indices'],local[:2].numpy(),.65-float(base[2]))
        details['bin_position_source']='simulator truth, oracle demonstration only'
        self.result['placement_controller']=details
        for action in commands:self.step(action,'MOVE ABOVE BIN','Lula_IK_joint_position_targets')
        release=self.last_action.copy();release[self.spec['indices']['gripper_'+arm]]=1.
        for _ in range(180):self.step(release,'RELEASE INTO BIN','native_gripper_open_command')
        raise RuntimeError('Released object did not satisfy the native Inside and geometry predicates')

    def run(self):
        try:
            from fetch_dispose_catalog import episode_protocol
            protocol=protocol_for_track(episode_protocol(self.args.episode),self.args.track)
            self.env=FetchDisposeEnv(self.args.episode,max_seconds=600.,max_wall_seconds=self.args.max_wall_seconds,
                                     protocol_override=protocol)
            save(self.out/'protocol.json',protocol)
            self.obs=self.env.observe();validate_observation(self.obs)
            self.result['loaded_pose_errors']=self.env.loaded_pose_errors()
            if max(self.result['loaded_pose_errors'].values())>1e-4:raise ValueError('Episode restore mismatch')
            self.result['initial_visibility_pixels']=self.env.initial_visibility()
            for sig in (signal.SIGINT,signal.SIGTERM):
                signal.signal(sig,lambda *_:setattr(self,'interrupted',True))
            spec=self.env.action_spec();self.spec=spec;self.last_action=spec['hold_action'].copy()
            from omnigibson.controllers import ControllerView
            base_group,_=self.env.robot.controllers['base']
            self.base_command_limits=[x.detach().cpu().numpy() for x in ControllerView.get_command_input_limits(base_group)]
            self.result['navigation_velocity_scales']=dict(linear=self.args.navigation_speed_scale,
                angular=self.args.navigation_turn_scale,command_limits=[x.tolist() for x in self.base_command_limits],
                vla_actions_scaled=False,goal_position_tolerance_m=.005,goal_heading_tolerance_rad=.015,
                final_approach_uses_native_velocity_gains=True)
            self.result['compact_carry']=self.args.compact_carry
            self.result['carry_base_control']=self.args.carry_base_control
            self.result['dispose_controller']=self.args.dispose_controller
            save(self.out/'action_spec.json',
                {k:v.tolist() if hasattr(v,'tolist') else v for k,v in spec.items()})
            for name in ('rgb','vla_inputs'):(self.out/name).mkdir()
            self.log=(self.out/'steps.jsonl').open('w',buffering=1)
            self.video=imageio.get_writer(self.out/'episode.mp4',fps=10,codec='libx264',
                output_params=['-preset','veryfast','-crf','20','-threads','2',
                               '-movflags','frag_keyframe+empty_moov+default_base_moof'])
            Image.fromarray(self.env.render(self.obs,'KNOWN-GOAL DEMONSTRATION')).save(self.out/'initial.png')
            self.result['status']='running'
            recipe=read(self.args.navigation_recipe)
            if recipe['episode_id']!=self.env.episode['episode_id']:raise ValueError('Wrong navigation recipe')
            self.result['navigation_recipe']=str(Path(self.args.navigation_recipe).resolve())
            if self.args.max_wall_seconds is not None:
                self.budget=WallClockBudget(self.args.max_wall_seconds)
                self.env.wall_clock_started=self.budget.start()
                self.result.update(wall_clock_started_monotonic=self.budget.started,
                    wall_clock_started_unix=time.time(),wall_deadline_monotonic=self.budget.started+self.args.max_wall_seconds)
            save(self.out/'result.json',self.result)
            if self.args.replay_target_navigation:self.replay_target_navigation()
            else:self.navigate(recipe['coarse_pick_pose'],'NAVIGATE TO TARGET')
            self.vla=FrozenPolicy({'output':str(self.out/'frozen_policy'),
                                  'vla_startup_free_mib':self.args.vla_startup_free_mib})
            self.vla.start_vla(self.obs,self.args.grasp_instruction)
            self.phase='VLA GRASP';grasp_start=self.env.steps
            for i in self.phase_indices(self.args.grasp_seconds):
                self.step(self.vla_action(i),self.phase,'frozen_pi05')
                if ((self.args.track=='easy' or self.args.grasp_confirmation_seconds>1.)
                        and any(self.info['grasp'].values())
                        and self.info['lift_m']>=.12 and self.info.get('grasp_hold_seconds',0)>=1.):
                    arm=next(k for k,v in self.info['grasp'].items() if v)
                    q=self.obs['proprio'];hold=self.last_action.copy()
                    hold[spec['indices']['base']]=0.
                    hold[spec['indices']['trunk']]=q[53:57]
                    hold[spec['indices']['arm_left']]=q[3:10]
                    hold[spec['indices']['arm_right']]=q[28:35]
                    hold[spec['indices']['gripper_'+arm]]=-1.
                    while (self.info['grasp'][arm] and self.info['lift_m']>=.10
                           and self.info.get('grasp_hold_seconds',0)<self.args.grasp_confirmation_seconds-1e-7):
                        self.step(hold,'HOLD 2 SECONDS','native_joint_hold_after_frozen_vla_grasp')
                    self.vla.client.reset()
                    self.phase='VLA GRASP'
                if (self.info['pick_confirmed'] and any(self.info['grasp'].values())
                        and self.info.get('grasp_hold_seconds',0)+1e-7>=self.args.grasp_confirmation_seconds):break
            else:raise RuntimeError('Frozen VLA did not achieve a stable physical grasp within its budget')
            arm=next(k for k,v in self.info['grasp'].items() if v)
            self.result['grasp_summary']=dict(arm=arm,step=self.env.steps,lift_m=self.info['lift_m'],
                                      duration_s=(self.env.steps-grasp_start)*self.env.dt)
            if self.budget and self.args.dispose_controller=='lula':self.vla.stop_vla()
            if self.args.compact_carry:self.compact_carry(arm)
            goal=recipe['coarse_place_pose']
            if self.args.align_carry_yaw:goal=self.aligned_carry_goal(goal)
            self.navigate(goal,'CARRY TO BIN',carrying_arm=arm)
            if not any(self.info['grasp'].values()):raise RuntimeError('Object lost during physical transport')
            if self.args.save_bin_handoff:
                # Save only; the live demonstration never restores this state.
                # Any later restore is a separate placement debugging probe.
                self.env.scene.save(json_path=str(self.out/'bin_handoff_scene.json'))
                save(self.out/'bin_handoff_metadata.json',dict(
                    debug_only=True,eligible_continuous_demo=False,
                    episode_id=self.env.episode['episode_id'],step=self.env.steps,
                    initial_target_z=self.env.initial_z,info=self.info,
                    last_action=self.last_action.tolist(),
                    origin=self.env.origin.tolist(),origin_yaw=self.env.origin_yaw))
            if self.args.dispose_controller=='lula':self.dispose_with_ik(arm)
            if self.args.restart_vla_for_dispose:
                self.vla.stop_vla()
                self.vla.start_vla(self.obs,self.args.dispose_instruction)
                self.result['disposal_server_restarted']=True
                self.vla.event('fresh_disposal_inference_server',
                    task=self.args.dispose_instruction,continuous_episode=True,parameters_frozen=True)
            else:
                self.vla.instruction=self.args.dispose_instruction;self.vla.client.reset()
            self.phase='VLA DISPOSE'
            for i in self.phase_indices(self.args.dispose_seconds):
                if (self.args.dispose_natural_prompt and not self.result['custom_prompt_override']
                        and i*self.env.dt>=self.args.dispose_prompt_after_sim_seconds):
                    self.start_static_disposal_prompt()
                self.step(self.vla_action(i),self.phase,'frozen_pi05')
            raise RuntimeError('Frozen VLA did not put the target fully inside the designated bin')
        except EpisodeFinished:pass
        except WallClockExpired:
            self.budget.cancel()
            self.result.update(status='finished',success=False,done=True,reason='wall_clock_timeout',
                wall_time_s=self.budget.elapsed(),sim_time_s=self.env.steps*self.env.dt,
                steps=self.env.steps,phase=self.phase)
            if self.video is not None:
                try:
                    frame=self.env.render(self.obs,'KNOWN GOALS | WALL CLOCK TIMEOUT')
                    Image.fromarray(frame).save(self.out/'final.png');self.video.append_data(frame)
                except Exception:self.result['artifact_error']=traceback.format_exc()
        except KeyboardInterrupt as exc:self.result.update(status='interrupted',success=False,reason=str(exc))
        except Exception:
            self.result.update(status='error',success=False,error=traceback.format_exc());traceback.print_exc()
        finally:
            if self.budget:
                self.budget.cancel()
                if self.result.get('wall_time_s') is None or self.result.get('status') in ('error','interrupted'):
                    self.result['wall_time_s']=self.budget.elapsed()
            if self.video:self.video.close()
            if self.log:self.log.close()
            if self.env is not None and self.info:
                self.result.update({k:v for k,v in self.info.items() if k not in ('success','done','reason','wall_time_s')},
                                   steps=self.env.steps,phase=self.phase)
            save(self.out/'result.json',self.result)
            if self.vla:self.vla.close()
            close_simulator(self.env)

    def phase_indices(self,legacy_seconds):
        """Wall-clock witnesses have no phase or simulation-time action cap."""
        return count() if self.budget else range(int(legacy_seconds/self.env.dt))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode',required=True)
    parser.add_argument('--navigation-recipe',required=True)
    parser.add_argument('--replay-target-navigation',help='Optional prior steps.jsonl; replay navigation only, then use live frozen VLA grasp inference')
    parser.add_argument('--output',required=True)
    parser.add_argument('--track',type=normalize_track,choices=['easy','hard'],default='easy',metavar='{V1,V2}')
    parser.add_argument('--vla-startup-free-mib',type=int,default=11000)
    parser.add_argument('--align-carry-yaw',action='store_true',help='Known-goal base yaw aligns the carried target with the bin; keeps the original goal XY and VLA actions')
    parser.add_argument('--grasp-instruction',default='sorting_bottles_cans_and_paper')
    parser.add_argument('--dispose-instruction',default='picking_up_trash')
    parser.add_argument('--restart-vla-for-dispose',action='store_true',
                        help='Restart only the frozen inference process for disposal; preserve the continuous physical episode')
    parser.add_argument('--dispose-natural-prompt',help='Optional static natural-language goal, without ground-truth state/coordinates; same frozen checkpoint and normalization')
    parser.add_argument('--save-bin-handoff',action='store_true',
                        help='Save a native state for separate placement debugging; never restore within this demonstration')
    parser.add_argument('--dispose-prompt-after-sim-seconds',type=float,default=20.,
                        help='When to switch to the optional goal sentence during disposal; this does not terminate the stage')
    parser.add_argument('--grasp-seconds',type=float,default=100.)
    parser.add_argument('--grasp-confirmation-seconds',type=float,default=None,
                        help='Minimum physical grasp/lift dwell before native transport; no time cap on VLA grasp')
    parser.add_argument('--dispose-seconds',type=float,default=120.)
    parser.add_argument('--max-wall-seconds',type=float,
                        help='Optional single whole-episode wall budget, including navigation, VLA loading and inference; disables legacy phase/simulation limits')
    parser.add_argument('--compact-carry',action='store_true',help='Retract the VLA-grasped object with Lula IK before driving')
    parser.add_argument('--navigation-speed-scale',type=float,default=1.,help='Scale native navigation linear commands within controller limits')
    parser.add_argument('--navigation-turn-scale',type=float,default=1.,help='Scale native navigation angular commands within controller limits')
    parser.add_argument('--carry-base-control',choices=['slew_limited','native'],default='slew_limited',
                        help='Use the original native base follower commands or the demo velocity slew filter during transport')
    parser.add_argument('--dispose-controller',choices=['pi05','lula'],default='pi05')
    parser.add_argument('--dispose-base-controller',choices=['frozen_pi05','native_hold'],default='frozen_pi05',
                        help='Named controller ownership during disposal; native_hold parks base, while trunk/arms/grippers use VLA predictions unchanged')
    args=parser.parse_args()
    if args.grasp_confirmation_seconds is None:args.grasp_confirmation_seconds=2. if args.track=='easy' else 1.
    if args.max_wall_seconds is None:
        args.max_wall_seconds=600. if args.track=='easy' else 1000.
    if any(not math.isfinite(v) or v<=0 for v in (args.navigation_speed_scale,args.navigation_turn_scale)):
        parser.error('Navigation velocity scales must be finite and positive')
    if args.max_wall_seconds is not None and (not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds<=0):
        parser.error('--max-wall-seconds must be finite and positive')
    Demo(args).run()


if __name__=='__main__':main()
