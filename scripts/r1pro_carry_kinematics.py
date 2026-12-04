"""Lula kinematics for R1Pro, using only the published URDF and proprioception.

Used after a VLA grasp to retract the carrying arm. This does not attach an
object, modify its pose, change contacts, or perform a grasp.
"""
from pathlib import Path
import os
import sys
import sysconfig
import xml.etree.ElementTree as ET

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]


def load_lula():
    try:import lula
    except ImportError:
        isaac=Path(sysconfig.get_path('purelib'))/'isaacsim'
        directories=[p for folder in ['exts','extsDeprecated']
            for p in (isaac/folder).glob('isaacsim.robot_motion.lula*/pip_prebundle') if p.is_dir()]
        if not directories:raise
        sys.path.insert(0,str(directories[0]))
        import lula
    return lula


def r1pro_urdf_path():
    data=Path(os.environ.get('B1K_DATA_PATH',os.environ.get('OMNIGIBSON_DATA_PATH',ROOT/'data'))).expanduser()
    path=data/'omnigibson-robot-assets/models/r1pro/urdf/r1pro.urdf'
    if not path.is_file():
        raise FileNotFoundError(f'R1Pro URDF is missing: {path}. Set B1K_DATA_PATH to the installed data directory containing both asset bundles.')
    return path


class R1ProKinematics:
    def __init__(self,arm,proprio,include_trunk=True):
        if arm not in ('left','right'):raise ValueError(arm)
        self.arm=arm;self.include_trunk=include_trunk;self.lula=load_lula()
        root=ET.parse(r1pro_urdf_path()).getroot()
        # Same fixed end-effector transform as the asset's source_cfg.yaml.
        self.eef=arm+'_eef_link'
        ET.SubElement(root,'link',name=self.eef)
        joint=ET.SubElement(root,'joint',name=arm+'_eef_fixed_joint',type='fixed')
        ET.SubElement(joint,'parent',link=arm+'_gripper_link')
        ET.SubElement(joint,'child',link=self.eef)
        ET.SubElement(joint,'origin',xyz='0 0 -0.06',rpy='0 3.141592653589793 0')
        trunk=[f'torso_joint{i}' for i in range(1,5)]
        self.names=(trunk if include_trunk else [])+[f'{arm}_arm_joint{i}' for i in range(1,8)]
        fixed={name:float(value) for name,value in zip(trunk,proprio[53:57])}
        rules=[dict(name=j.attrib['name'],rule='fixed',value=fixed.get(j.attrib['name'],0.))
               for j in root.findall('joint') if j.attrib['type']!='fixed' and j.attrib['name'] not in self.names]
        descriptor=dict(api_version=1.0,cspace=self.names,root_link='base_link',
            default_q=self.joints(proprio).tolist(),cspace_to_urdf_rules=rules,collision_spheres=[])
        self.model=self.lula.load_robot_from_memory(yaml.safe_dump(descriptor),ET.tostring(root,encoding='unicode'))
        self.kin=self.model.kinematics()

    def joints(self,proprio):
        q=np.asarray(proprio[3:10] if self.arm=='left' else proprio[28:35],np.float64)
        return np.concatenate((np.asarray(proprio[53:57],np.float64),q)) if self.include_trunk else q.copy()

    def pose(self,q):
        return self.kin.pose(np.asarray(q,np.float64),self.eef)

    def solve(self,position,rotation,seed):
        target=self.lula.Pose3(self.lula.Rotation3(np.asarray(rotation,np.float64)),np.asarray(position,np.float64))
        cfg=self.lula.CyclicCoordDescentIkConfig()
        cfg.cspace_seeds=[np.asarray(seed,np.float64)]
        cfg.position_tolerance=.003;cfg.orientation_tolerance=.02
        cfg.max_num_descents=50;cfg.ccd_position_weight=1.;cfg.ccd_orientation_weight=.1;cfg.bfgs_orientation_weight=100.
        result=self.lula.compute_ik_ccd(self.kin,target,self.eef,cfg)
        return np.asarray(result.cspace_position,np.float64) if result.success else None

    def action(self,hold,indices,q):
        action=np.asarray(hold,np.float32).copy()
        action[indices['base']]=0.
        if self.include_trunk:action[indices['trunk']]=q[:4];q=q[4:]
        action[indices['arm_'+self.arm]]=q
        action[indices['gripper_'+self.arm]]=-1.
        return action


def plan_compact_carry(arm,proprio,hold,indices):
    """Plan slow joint commands from public feedback; return commands and details."""
    kin=R1ProKinematics(arm,proprio,include_trunk=True)
    q=kin.joints(proprio);pose=kin.pose(q)
    xyz=np.asarray(pose.translation).ravel();rotation=pose.rotation.matrix()
    measured=proprio[17:20] if arm=='left' else proprio[42:45]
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
            commands.extend(kin.action(hold,indices,item) for item in np.linspace(q,solution,count_q+1)[1:])
            q=solution
        previous=goal
    final=kin.action(hold,indices,q);commands.extend(final.copy() for _ in range(60))
    details=dict(controller='NVIDIA Lula IK',initial_eef=xyz.tolist(),goal_eef=goals[-1].tolist(),
                 fk_error_m=error,actions=len(commands),object_pose_writes=False)
    return commands,details


def plan_above_receptacle(arm,proprio,hold,indices,center_xy,release_height=.65):
    """Move an already grasped object over a receptacle; do not open fingers."""
    kin=R1ProKinematics(arm,proprio,include_trunk=True)
    q=kin.joints(proprio);pose=kin.pose(q)
    xyz=np.asarray(pose.translation).ravel();rotation=pose.rotation.matrix()
    goals=[np.array([*center_xy,max(float(xyz[2]),.9)]),np.array([*center_xy,release_height])]
    commands=[];previous=xyz.copy()
    for goal in goals:
        count=max(2,int(np.ceil(np.linalg.norm(goal-previous)/.015)))
        for position in np.linspace(previous,goal,count+1)[1:]:
            solution=kin.solve(position,rotation,q)
            if solution is None:raise RuntimeError('No continuous Lula IK solution over the receptacle')
            count_q=max(1,int(np.ceil(np.max(np.abs(solution-q))/.008)))
            commands.extend(kin.action(hold,indices,item) for item in np.linspace(q,solution,count_q+1)[1:])
            q=solution
        previous=goal
    final=kin.action(hold,indices,q);commands.extend(final.copy() for _ in range(60))
    return commands,dict(controller='NVIDIA Lula IK',initial_eef=xyz.tolist(),goal_eef=goals[-1].tolist(),
                         actions=len(commands),object_pose_writes=False)


def plan_navigation_posture(arm,proprio,hold,indices,navigation_trunk):
    """Restore the initial camera/trunk posture while keeping the grasped hand oriented."""
    kin=R1ProKinematics(arm,proprio)
    start=kin.joints(proprio);pose=kin.pose(start);xyz=np.asarray(pose.translation).ravel()
    rotation=pose.rotation.matrix();target=np.array([.45,.20 if arm=='left' else -.20,.9])
    state=np.asarray(proprio).copy();q=start.copy();commands=[]
    for fraction in np.linspace(0,1,81)[1:]:
        trunk=start[:4]*(1-fraction)+np.asarray(navigation_trunk)*fraction
        state[53:57]=trunk;solver=R1ProKinematics(arm,state,include_trunk=False)
        solution=solver.solve(xyz*(1-fraction)+target*fraction,rotation,q[4:])
        if solution is None:raise RuntimeError('No continuous IK solution for restoring the navigation camera posture')
        desired=np.concatenate((trunk,solution));count=max(1,int(np.ceil(np.max(np.abs(desired-q))/.008)))
        commands.extend(kin.action(hold,indices,item) for item in np.linspace(q,desired,count+1)[1:]);q=desired
    final=kin.action(hold,indices,q);commands.extend(final.copy() for _ in range(60))
    return commands,dict(controller='NVIDIA Lula IK',goal_eef=target.tolist(),
                         navigation_trunk=np.asarray(navigation_trunk).tolist(),actions=len(commands))
