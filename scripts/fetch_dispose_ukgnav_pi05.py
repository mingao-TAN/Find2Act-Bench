"""Sensor-only UKGNav + frozen pi0.5 plug-in for a saved fetch/dispose episode.

This policy receives only the benchmark's public observations and action spec.
It never loads an episode recipe or accesses simulator objects or object states.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
from collections import deque

import numpy as np
import torch
from demo_vlm_service import DemoVLMService
from fetch_dispose_policy_targets import category_from_instruction

ROOT=Path(__file__).resolve().parents[1]


def navigation_runtime(config):
    """Explicit source/runtime overrides keep the tested local defaults intact."""
    python=Path(config.get('ukgnav_python') or os.environ.get('B1K_UKGNAV_PYTHON',
        str(ROOT/'upstream/UKGNav_V7_star/.venv/bin/python'))).expanduser()
    source=Path(config.get('ukgnav_source') or os.environ.get('B1K_UKGNAV_SOURCE',
        str(ROOT/'upstream/UKGNav_V7_star'))).expanduser()
    library=config.get('ukgnav_library_path') or os.environ.get('B1K_UKGNAV_LIBRARY_PATH',
        str(python.parent.parent/'lib'))
    return python,source,library


class Policy:
    def __init__(self, config):
        self.config=config
        self.out=Path(config['output']).resolve();self.out.mkdir(parents=True,exist_ok=False)
        (self.out/'inputs').mkdir();(self.out/'vla_inputs').mkdir()
        self.events=(self.out/'events.jsonl').open('w',buffering=1)
        self.worker=self.worker_log=self.vlm=self.server=self.server_log=self.client=None
        self.query=0;self.step=0;self.nav_count=0;self.vlm_count=0;self.server_count=0

    def event(self,name,**values):
        self.events.write(json.dumps(dict(step=self.step,event=name,**values))+'\n')

    def reset(self, observation, action_spec):
        if action_spec['dimension']!=23 or observation['proprio'].shape!=(61,):
            raise ValueError('Expected the official R1Pro 23-action / 61-proprio schema')
        self.category=category_from_instruction(observation['instruction'])
        self.grasp_instruction=self.config.get('grasp_instructions',{}).get(
            self.category,self.config.get('grasp_instruction','sorting_bottles_cans_and_paper'))
        self.indices=action_spec['indices'];self.hold=np.asarray(action_spec['hold_action'],np.float32).copy()
        self.stage='SEARCH TARGET';self.stage_time=observation['time_s'];self.pending=0
        self.last_action=self.hold.copy();self.grasp_since={};self.arm=None;self.target_estimate=None
        self.navigation_trunk=observation['proprio'][53:57].copy()
        self.nav_anchor=observation['relative_odometry'][:2].copy();self.nav_progress_time=observation['time_s']
        # Validate task names and the complete model input before spending an
        # episode on exploration. This does not start or step the VLA.
        for instruction in (self.grasp_instruction,
                            self.config.get('dispose_instruction','picking_up_trash')):
            self.instruction=instruction
            batch=self.policy_input(observation)
            if batch['robot_r1::proprio'].shape!=(1,61):raise ValueError('Invalid VLA proprio batch')
        self.start_vlm()
        navigation_python,navigation_source,navigation_library=navigation_runtime(self.config)
        env=os.environ.copy()
        for key in ['PYTHONPATH','LD_LIBRARY_PATH','ROS_PACKAGE_PATH','CMAKE_PREFIX_PATH']:env.pop(key,None)
        env.update(CUDA_VISIBLE_DEVICES='',LD_LIBRARY_PATH=navigation_library,
            OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
        self.worker_log=(self.out/'worker.log').open('w',buffering=1)
        self.worker=subprocess.Popen([str(navigation_python),
            str(ROOT/'scripts/ukgnav_worker.py'),'--output',str(self.out/'navigation'),'--depth-only',
            '--source',str(navigation_source),
            '--model',self.config.get('navigation_model','qwen3-vl:8b-instruct'),
            '--goal-category',self.category],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,bufsize=1)
        self.read_until('UKG_READY')
        self.event('reset',public_observation_keys=list(observation),range_source='public RGB-D only',
                   category=self.category,grasp_instruction=self.grasp_instruction)

    def read_until(self,prefix):
        while True:
            line=self.worker.stdout.readline()
            if not line:raise RuntimeError(f'UKGNav worker exited: {self.worker.poll()}')
            self.worker_log.write(line)
            if line.startswith('UKG_ERROR'):raise RuntimeError(line.strip())
            if line.startswith(prefix):return line[len(prefix):].strip()

    def start_vlm(self):
        self.vlm_count+=1;directory=self.out/f'vlm_{self.vlm_count:02d}';directory.mkdir()
        self.vlm=DemoVLMService(directory,model=self.config.get('navigation_model','qwen3-vl:8b-instruct'));self.vlm.start()

    def stop_vlm(self):
        if self.vlm is not None:self.vlm.close();self.vlm=None

    def stop_vla(self):
        if self.client is not None:self.client.policy.close();self.client=None
        if self.server is not None and self.server.poll() is None:
            self.server.terminate()
            try:self.server.wait(timeout=20)
            except subprocess.TimeoutExpired:self.server.kill();self.server.wait(timeout=5)
        self.server=None
        if self.server_log is not None:self.server_log.close();self.server_log=None

    def policy_input(self, observation):
        # Import the task table directly. Importing the evaluator after scene
        # startup tries to rewrite locked global simulation macros.
        from omnigibson.eval.utils.eval_utils import TASK_NAMES_TO_INDICES
        links={'head':'zed_link','left_wrist':'left_realsense_link','right_wrist':'right_realsense_link'}
        batch={f'robot_r1::robot_r1:{link}:Camera:0::rgb':torch.from_numpy(observation['rgb'][name].copy()).unsqueeze(0)
               for name,link in links.items()}
        batch['robot_r1::proprio']=torch.from_numpy(observation['proprio'].copy()).unsqueeze(0)
        batch['task_id']=torch.tensor([[TASK_NAMES_TO_INDICES[self.instruction]]],dtype=torch.int64)
        return batch

    def start_vla(self, observation, instruction):
        self.stop_vlm()
        with socket.socket() as sock:
            sock.settimeout(1)
            if sock.connect_ex(('127.0.0.1',8000))==0:
                raise RuntimeError('Port 8000 occupied; existing service left untouched')
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).splitlines()[0])
        minimum=int(self.config.get('vla_startup_free_mib',14000))
        if free<minimum:raise RuntimeError(f'Insufficient free GPU memory for VLA startup: {free} MiB; configured minimum {minimum} MiB')
        self.instruction=instruction;self.server_count+=1
        env=os.environ.copy()
        for key in ['CUDA_VISIBLE_DEVICES','JAX_PLATFORMS','LD_LIBRARY_PATH','PYTHONPATH']:env.pop(key,None)
        env.update(B1K_TASK='auto',PORT='8000',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',
            MKL_NUM_THREADS='8',XLA_PYTHON_CLIENT_MEM_FRACTION='.22')
        self.server_log=(self.out/f'pi05_{self.server_count:02d}.log').open('w')
        self.server=subprocess.Popen(['bash',str(ROOT/'scripts/serve_policy.sh')],cwd=ROOT,env=env,
            stdout=self.server_log,stderr=subprocess.STDOUT)
        for _ in range(180):
            if self.server.poll() is not None:raise RuntimeError('Frozen policy server exited')
            try:
                with urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=1) as response:
                    if response.status==200:break
            except OSError:pass
            time.sleep(1)
        else:raise TimeoutError('Frozen policy startup timeout')
        from omnigibson.eval.policies import WebsocketPolicy
        self.client=WebsocketPolicy(host='127.0.0.1',port=8000,action_chunk_size=20)
        for _ in range(3):
            self.client.reset();self.client.forward(self.policy_input(observation))
        self.client.reset();self.vla_steps=0
        self.event('frozen_vla_started',task=instruction,model='VivekChandra/pi05-behavior-2026-dexterity',
                   parameters_frozen=True,discarded_live_queries=3)

    def navigation_action(self, observation):
        if self.pending:
            self.pending-=1
            return self.smooth_navigation(self.nav_target_action),False
        packet=dict(rgb=observation['rgb']['head'],depth=observation['head_depth'],
            K=observation['head_camera']['K'],camera_R=observation['head_camera']['rotation'],
            camera_t=observation['head_camera']['position'],base_pose=observation['relative_odometry'])
        if self.arm is not None:
            if self.config.get('navigation_self_filter',False):
                # Forward kinematics of the observed robot removes its own
                # arm/torso returns; the VLA's RGB and proprio are untouched.
                from r1pro_self_filter import mask_robot_depth
                original=packet['depth']
                packet['depth']=mask_robot_depth(original,packet['K'],packet['camera_R'],
                    packet['camera_t'],packet['base_pose'],observation['proprio'])
                if self.nav_count%30==0:
                    removed=int(np.count_nonzero(np.isfinite(original)&~np.isfinite(packet['depth'])))
                    self.event('navigation_robot_self_filter',removed_depth_pixels=removed,
                               source='public proprioception and installed URDF collision spheres',padding_m=.02)
            # Remove the known carrying hand's depth returns using only public
            # end-effector feedback. Otherwise its carried object becomes a
            # moving obstacle in the navigation map.
            depth=packet['depth'].copy();v,u=np.indices(depth.shape);K=packet['K']
            points=np.stack(((u-K[0,2])*depth/K[0,0],-(v-K[1,2])*depth/K[1,1],-depth),axis=-1)
            points=points@packet['camera_R'].T+packet['camera_t']
            pose=packet['base_pose'];a=pose[2];c,s=np.cos(a),np.sin(a)
            rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            eef=observation['proprio'][17:20] if self.arm=='left' else observation['proprio'][42:45]
            center=rotation@eef+np.array([pose[0],pose[1],0.])
            depth[np.linalg.norm(points-center,axis=-1)<.30]=np.nan
            packet['depth']=depth
        self.nav_count+=1;path=self.out/'inputs'/f'{self.nav_count:05d}.npz'
        np.savez_compressed(path,**packet)
        self.worker.stdin.write(json.dumps({'observation':str(path)})+'\n');self.worker.stdin.flush()
        decision=json.loads(self.read_until('UKG_RESULT '))
        self.last_nav=decision
        action=self.hold.copy();action[self.indices['base']]=[decision['v_m_s']/.75,0.,decision['w_rad_s']]
        self.nav_target_action=action.copy();action=self.smooth_navigation(action);self.pending=14
        if decision['stop']:
            self.pending=0
            self.event('visual_navigation_stop',stage=self.stage,decision=decision)
            if self.stage=='SEARCH TARGET':self.target_estimate=decision['estimated_target']
        return action,decision['stop']

    def smooth_navigation(self, desired):
        action=desired.copy()
        if self.arm is not None:
            idx=self.indices['base'];old=self.last_action[idx]
            action[idx]=old+np.clip(action[idx]-old,[-.02,-.02,-.012],[.02,.02,.012])
        self.last_action=action.copy()
        return action

    def start_bin_search(self,observation):
        self.carrying_hold(observation);self.stop_vla();self.start_vlm()
        self.worker.stdin.write('{"goal_category":"trash_can"}\n');self.worker.stdin.flush()
        self.read_until('UKG_GOAL_READY');self.stage='SEARCH BIN';self.stage_time=observation['time_s'];self.pending=0
        self.nav_anchor=observation['relative_odometry'][:2].copy();self.nav_progress_time=observation['time_s']

    def start_visual_ik_dispose(self,observation):
        from r1pro_carry_kinematics import plan_above_receptacle
        self.stop_vlm();self.carrying_hold(observation)
        pose=observation['relative_odometry'];a=float(pose[2]);c,s=np.cos(a),np.sin(a)
        local=np.array([[c,s],[-s,c]])@(np.asarray(self.last_nav['estimated_target'][:2])-pose[:2])
        commands,details=plan_above_receptacle(self.arm,observation['proprio'],self.hold,self.indices,local,.65)
        release=commands[-1].copy();release[self.indices['gripper_'+self.arm]]=1.
        self.motion=deque(commands+[release.copy() for _ in range(180)])
        self.stage='IK DISPOSE';self.stage_time=observation['time_s']
        self.event('visual_ik_dispose_plan',bin_position_source='public RGB-D estimate',**details)

    def inferred_grasp(self, observation):
        # Public joint/EEF feedback only. Native grasp, target height and Inside
        # remain entirely in the evaluator and never enter this policy.
        q=observation['proprio'];now=observation['time_s']
        target_z=float(self.target_estimate[2])
        for arm,eef,grip in [('left',slice(17,20),slice(24,26)),('right',slice(42,45),slice(49,51))]:
            width=float(q[grip].sum());closed=float(self.last_action[self.indices['gripper_'+arm][0]])<-.5
            candidate=closed and .012<width<.085 and float(q[eef][2])>target_z+.12
            if candidate:
                self.grasp_since.setdefault(arm,now)
                if now-self.grasp_since[arm]>=1.:
                    self.event('public_grasp_candidate',arm=arm,finger_joint_sum=width,eef_z=float(q[eef][2]))
                    return arm
            else:self.grasp_since.pop(arm,None)
        return None

    def carrying_hold(self, observation):
        q=observation['proprio'];action=self.last_action.copy()
        action[self.indices['base']]=0.
        action[self.indices['trunk']]=q[53:57]
        action[self.indices['arm_left']]=q[3:10]
        action[self.indices['arm_right']]=q[28:35]
        action[self.indices['gripper_'+self.arm]]=-1.
        self.hold=action;self.last_action=action.copy()

    def act(self, observation):
        self.step+=1;now=observation['time_s']
        if self.stage=='HOLD GRASP':
            # Easy ends in a real controller hold; success is decided only by
            # the independent native grasp/lift evaluator after two seconds.
            grip=slice(24,26) if self.arm=='left' else slice(49,51)
            width=float(observation['proprio'][grip].sum())
            if .012<width<.085:
                return dict(action=self.hold.copy(),phase=self.stage,action_source='native_joint_hold_after_frozen_vla_grasp')
            self.stage='VLA GRASP';self.grasp_since={};self.client.reset()
        if self.stage in ('RETRACT FOR TRANSPORT','RESTORE NAVIGATION POSTURE','IK DISPOSE'):
            if self.motion:
                action=self.motion.popleft();self.last_action=action.copy()
                return dict(action=action,phase=self.stage,action_source='Lula_IK_and_native_gripper')
            if self.stage=='IK DISPOSE':
                self.event('ik_dispose_finished_without_evaluator_success')
                return dict(action=self.last_action,stop=True,phase='DISPOSE STOP')
            if self.stage=='RETRACT FOR TRANSPORT' and self.config.get('restore_navigation_posture',False):
                from r1pro_carry_kinematics import plan_navigation_posture
                self.carrying_hold(observation)
                commands,details=plan_navigation_posture(self.arm,observation['proprio'],self.hold,
                                                       self.indices,self.navigation_trunk)
                self.motion=deque(commands);self.stage='RESTORE NAVIGATION POSTURE'
                self.event('navigation_camera_posture_plan',**details)
                return dict(action=self.hold.copy(),phase=self.stage,action_source='joint_hold_for_transport')
            self.start_bin_search(observation)
            return dict(action=self.hold.copy(),phase=self.stage,action_source='joint_hold_for_transport')
        if self.stage.startswith('SEARCH'):
            if np.linalg.norm(observation['relative_odometry'][:2]-self.nav_anchor)>.4:
                self.nav_anchor=observation['relative_odometry'][:2].copy();self.nav_progress_time=now
            budget=self.config.get('search_target_seconds' if self.stage=='SEARCH TARGET' else 'search_bin_seconds',600.)
            if self.config.get('stage_time_limits_enabled',True) and (now-self.stage_time>=budget or
                    now-self.nav_progress_time>=self.config.get('search_stall_seconds',600.)):
                self.event('search_budget_or_stall_stop',stage=self.stage)
                action=self.hold.copy();action[self.indices['base']]=0.
                return dict(action=action,stop=True,phase=self.stage+' TIMEOUT',action_source='policy_stop')
            action,stop=self.navigation_action(observation)
            if not stop:return dict(action=action,phase=self.stage,action_source='UKGNav_RGBD')
            if self.stage=='SEARCH TARGET':
                self.stage='VLA GRASP';self.stage_time=now
                self.start_vla(observation,self.grasp_instruction)
            else:
                if self.config.get('dispose_controller','pi05')=='lula':
                    self.start_visual_ik_dispose(observation)
                    action=self.motion.popleft();self.last_action=action.copy()
                    return dict(action=action,phase=self.stage,action_source='Lula_IK_and_native_gripper')
                self.stage='VLA DISPOSE';self.stage_time=now
                self.start_vla(observation,self.config.get('dispose_instruction','picking_up_trash'))
        if self.stage=='VLA GRASP':
            self.arm=self.inferred_grasp(observation)
            if self.arm is not None:
                self.carrying_hold(observation)
                if self.config.get('task_track')=='easy':
                    self.stage='HOLD GRASP'
                    self.event('easy_hold_started',arm=self.arm,controller='native joint hold; no IK')
                    return dict(action=self.hold.copy(),phase=self.stage,action_source='native_joint_hold_after_frozen_vla_grasp')
                if self.config.get('compact_carry',False):
                    from r1pro_carry_kinematics import plan_compact_carry
                    commands,details=plan_compact_carry(self.arm,observation['proprio'],self.hold,self.indices)
                    self.motion=deque(commands);self.stage='RETRACT FOR TRANSPORT';self.stage_time=now
                    self.stop_vla();self.event('compact_carry_plan',**details)
                    return dict(action=self.hold.copy(),phase=self.stage,action_source='joint_hold_for_transport')
                self.start_bin_search(observation)
                return dict(action=self.hold.copy(),phase=self.stage,action_source='joint_hold_for_transport')
            if self.config.get('stage_time_limits_enabled',True) and now-self.stage_time>self.config.get('grasp_seconds',100.):
                self.event('grasp_time_budget_exhausted');return dict(action=self.last_action,stop=True,phase='GRASP TIMEOUT')
        if (self.config.get('stage_time_limits_enabled',True) and self.stage=='VLA DISPOSE' and
                now-self.stage_time>self.config.get('dispose_seconds',120.)):
            self.event('dispose_time_budget_exhausted');return dict(action=self.last_action,stop=True,phase='DISPOSE TIMEOUT')
        batch=self.policy_input(observation)
        if self.vla_steps%20==0:
            np.savez_compressed(self.out/'vla_inputs'/f'{self.server_count:02d}_{self.vla_steps:05d}.npz',
                **{k:v.numpy() for k,v in batch.items()})
        started=time.monotonic();action=self.client.forward(batch).numpy()[0]
        if action.shape!=(23,) or not np.isfinite(action).all():raise ValueError('Invalid frozen VLA action')
        if self.vla_steps%20==0:self.event('vla_chunk',task=self.instruction,latency_ms=1000*(time.monotonic()-started))
        self.vla_steps+=1;self.last_action=action.copy()
        return dict(action=action,phase=self.stage,action_source='frozen_pi05')

    def close(self):
        self.stop_vla();self.stop_vlm()
        if self.worker is not None and self.worker.poll() is None:
            self.worker.terminate()
            try:self.worker.wait(timeout=15)
            except subprocess.TimeoutExpired:self.worker.kill();self.worker.wait(timeout=5)
        if self.worker_log is not None:self.worker_log.close()
        self.events.close()
