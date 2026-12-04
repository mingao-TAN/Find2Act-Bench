"""Evaluator-only necessary-condition checks; never a task-success claim.

Uses saved recipes, the native scene and robot kinematics. No robot or object
pose is changed after episode initialization. IK and ray corridors are screens,
not a collision-free grasp plan or a proof that a failed case is impossible.
"""
import math
import numpy as np
import torch
import cv2
from fetch_dispose_catalog import read


def check_episode(env, recipe, check_restore=True):
    from omnigibson.utils.motion_planning_utils import astar
    from omnigibson.utils.sampling_utils import raytest
    from fetch_dispose_routing import bounded_upstream_path
    from r1pro_carry_kinematics import R1ProKinematics
    from omnigibson.object_states import Open

    scene,robot=env.scene,env.robot
    row=dict(episode_id=env.episode['episode_id'],scene=env.episode['scene'],
             category=env.episode['category'],scope='necessary-condition screening',
             task_success_proven=False,post_initialization_pose_writes=False)
    row['restore_checked']=bool(check_restore)
    row['restore_max_error']=max(env.loaded_pose_errors().values()) if check_restore else None
    # Scene.restore does not advance PhysX contact reports. Refresh them with
    # actual no-op controller actions, as in the existing two-second load test.
    import omnigibson as og
    before={name:obj.get_position_orientation()[0].clone() for name,obj in
            [('robot',robot),('target',env.target),('bin',env.bin)]}
    with og.sim.render_on_step(False):
        for _ in range(60):
            robot.apply_action(env.hold);og.sim.step()
    og.sim.render()
    row['hold_seconds']=60*og.sim.get_sim_step_dt()
    row['hold_displacement_m']={name:float(torch.linalg.norm(obj.get_position_orientation()[0]-before[name]))
        for name,obj in [('robot',robot),('target',env.target),('bin',env.bin)]}
    row['layout']=env.hold_layout_check()
    row['target_aabb']=[x.tolist() for x in env.target.aabb]
    row['bin_aabb']=[x.tolist() for x in env.bin.aabb]
    row['initial_visibility_pixels']=env.initial_visibility()
    row['initial_target_and_bin_hidden']=not any(v for d in row['initial_visibility_pixels'].values() for v in d.values())

    # Fit the real target boundary points virtually into the fillable volume.
    # This is a geometry query only; the target remains on its original support.
    points=[x.visual_boundary_points_world for x in env.target.links.values() if not x.is_meta_link]
    points=[x for x in points if x is not None and len(x)]
    fit=False
    if points:
        points=torch.cat(points);center=(points.min(0).values+points.max(0).values)/2
        for volume in env.volumes:
            lo,hi=volume.aabb
            candidate=points-center+(lo+hi)/2
            if bool(volume.check_points_in_volume(candidate).all()):fit=True;break
    row['virtual_geometry_fits_bin']=fit

    trav=scene.trav_map;grid=trav.floor_map[0].clone()
    corners=trav.world_to_map(torch.stack([p[:2] for p in env.bin.aabb])).long()
    lo,hi=corners.min(0).values,corners.max(0).values
    grid[max(0,int(lo[0])):int(hi[0])+1,max(0,int(lo[1])):int(hi[1])+1]=0
    grid=trav._erode_trav_map(grid,robot=robot).numpy()
    _,labels=cv2.connectedComponents((grid==255).astype(np.uint8),connectivity=8)
    start=robot.get_position_orientation()[0][:2].numpy()
    pick,place=recipe['coarse_pick_pose'],recipe['coarse_place_pose']
    ignored=[x.prim_path for x in robot.links.values()]
    row['routes']={}
    for name,a,b,limit in [('start_to_pick',start,pick[:2],12.),('pick_to_bin',pick[:2],place[:2],10.)]:
        a,b=np.asarray(a),np.asarray(b)
        sa=trav.world_to_map(torch.as_tensor(a,dtype=torch.float32)).numpy().astype(int)
        sb=trav.world_to_map(torch.as_tensor(b,dtype=torch.float32)).numpy().astype(int)
        path=bounded_upstream_path(grid,labels,sa,sb,trav.map_resolution,limit,astar)
        result={'grid_path_found':path is not None,'ray_blockers':[]}
        if path is not None:
            world=trav.map_to_world(torch.tensor(path)).numpy()
            result['distance_m']=float(np.linalg.norm(np.diff(world,axis=0),axis=1).sum())
            world=np.vstack([a,world[::max(1,round(.3/trav.map_resolution))],b])
            result['path_xy']=world.tolist();seen=set()
            for first,second in zip(world[:-1],world[1:]):
                delta=second-first;length=float(np.linalg.norm(delta))
                if length<.01:continue
                normal=np.array([-delta[1],delta[0]])/length
                for height in [.2,.65,1.2]:
                    for offset in [-.22,0.,.22]:
                        hit=raytest([*(first+normal*offset),height],[*(second+normal*offset),height],ignore_bodies=ignored)
                        if not hit['hit']:continue
                        body=hit.get('rigidBody','');obj=next((o for o in scene.objects if body.startswith(o.prim_path+'/')),None)
                        key=obj.name if obj else body
                        if key in seen:continue
                        seen.add(key);entry={'object':key,'category':obj.category if obj else None,'height_m':height,'position':hit['position'].tolist()}
                        if obj is not None and Open in obj.states:
                            entry['open']=bool(obj.states[Open].get_value())
                        result['ray_blockers'].append(entry)
                if len(result['ray_blockers'])>=12:break
        row['routes'][name]=result

    q=env.observe()['proprio'];row['position_ik']={}
    base_z=float(robot.get_position_orientation()[0][2])
    for name,goal,xyz in [('pick',pick,env.target.get_position_orientation()[0].numpy()),
                          ('place',place,np.array([*env.bin.get_position_orientation()[0][:2].tolist(),.65]))]:
        yaw=goal[2];c,s=math.cos(yaw),math.sin(yaw)
        local=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])@(xyz-np.array([goal[0],goal[1],base_z]))
        results={}
        for arm in ['left','right']:
            kin=R1ProKinematics(arm,q);seed=kin.joints(q)
            cfg=kin.lula.CyclicCoordDescentIkConfig();cfg.cspace_seeds=[seed]
            cfg.position_tolerance=.01;cfg.orientation_tolerance=3.2;cfg.max_num_descents=20
            cfg.ccd_orientation_weight=0.;cfg.bfgs_orientation_weight=0.
            target=kin.lula.Pose3(kin.lula.Rotation3(np.eye(3)),local)
            solution=kin.lula.compute_ik_ccd(kin.kin,target,kin.eef,cfg)
            results[arm]=bool(solution.success)
        row['position_ik'][name]=dict(local_target=local.tolist(),arms=results,reachable=any(results.values()),collision_checked=False)

    issues=[]
    if check_restore and row['restore_max_error']>1e-4:issues.append('restore_mismatch')
    if not all(row['layout'].values()):issues.append('unstable_or_invalid_support')
    if max(row['hold_displacement_m'].values())>.05:issues.append('hold_drift_above_5cm')
    if not row['initial_target_and_bin_hidden']:issues.append('initial_visibility')
    if not fit:issues.append('virtual_fit_needs_review')
    for name,result in row['routes'].items():
        if not result['grid_path_found']:issues.append(name+'_no_grid_path')
        if result['ray_blockers']:issues.append(name+'_collision_candidates')
    for name,result in row['position_ik'].items():
        if not result['reachable']:issues.append(name+'_position_ik_not_found')
    row['issues']=issues;row['status']='needs_review' if issues else 'screening_passed'
    row['limitations']='Ray sampling is not full-body collision checking. Position IK does not prove a grasp. A failed screen is not proof of impossibility.'
    return row
