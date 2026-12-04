"""Generate physically settled candidate episodes with real OG routes and visibility.

Generated layouts still need a robot pick/carry/place run.
Uses upstream scene loading, state serialization, A*, and object-state queries.
"""
import argparse
import copy
import json
import math
import traceback
import cv2
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw
import torch
import omnigibson as og
from omnigibson.macros import gm
from omnigibson.controllers import ControllerView
from omnigibson.object_states import OnTop
import omnigibson.utils.transform_utils as T
from omnigibson.utils.config_utils import TorchEncoder
from omnigibson.utils.motion_planning_utils import astar
from fetch_dispose_catalog import ROOT, ASSETS, read, save, stable_seed
from fetch_dispose_probe import robot_config, arr, camera
from fetch_dispose_routing import bounded_upstream_path
from fetch_dispose_floors import metadata_check, runtime_check

MODELS = {"cola_bottle":"oyqdtz", "can_of_soda":"itolcg", "water_bottle":"ackxiy",
          "coffee_cup":"ckkwmj", "paper_cup":"guobeq"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--config", default=str(ROOT/"configs/fetch_dispose_v0.json"))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--categories", nargs="+")
    p.add_argument('--episodes',nargs='+',help='Generate only these scene/category/seed slots')
    p.add_argument('--exclude-supports',nargs='*',default=[],
                   help='Skip support objects rejected during pre-release native reload validation')
    p.add_argument("--attempts", type=int, default=40)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=args.resume)
    protocol = read(args.config)
    models=protocol['initial_model_pool']
    args.seeds = args.seeds or protocol["layout_seeds"]
    args.categories = args.categories or list(protocol["categories"])
    if not set(args.categories)<=set(models):raise ValueError('Unknown target category')
    if protocol.get("single_floor_required"):
        floor_report = metadata_check(args.scene)
        if not floor_report["metadata_passed"]:raise ValueError(floor_report)
        save(out/"floor_check.json", floor_report)
    save(out/"protocol.json", protocol)
    source = ASSETS/"scenes"/args.scene/"json"/f"{args.scene}_best.json"
    scene_config = read(source)
    # Define a unique target and bin: remove ambiguous original movable instances
    # in this derived initialization only. The upstream asset JSON is untouched.
    removed = []
    for name, info in list(scene_config["objects_info"]["init_info"].items()):
        if info["args"].get("category") in list(models)+protocol["bin_categories"]:
            removed.append(name)
            del scene_config["objects_info"]["init_info"][name]
            scene_config["state"]["registry"]["object_registry"].pop(name, None)
    result = dict(scene=args.scene, status="loading",
                  removed_ambiguous_instances=removed, candidates=[], failed_slots=[], robot_tested=0)
    if args.resume and (out/"summary.json").exists():
        previous = read(out/"summary.json")
        result["candidates"] = previous["candidates"]
    completed = {r["episode_id"] for r in result["candidates"]}
    requested = {f"{args.scene}__{category}__{seed}" for category in args.categories for seed in args.seeds}
    if args.episodes:
        if not set(args.episodes)<=requested:raise ValueError('Requested episode is outside the selected scene/category/seeds')
        requested=set(args.episodes)
    result['excluded_supports']=args.exclude_supports
    save(out/"summary.json", result)
    gm.HEADLESS=True; gm.RENDER_VIEWER_CAMERA=True; gm.USE_GPU_DYNAMICS=False
    gm.ENABLE_TRANSITION_RULES=False
    rcfg=robot_config(); rcfg["obs_modalities"]=["proprio","rgb","depth_linear","seg_instance"]
    bin_model=protocol['initial_bin_model']['model']
    objects=[dict(type="DatasetObject",name="benchmark_bin",category="trash_can",model=bin_model,position=[100.,100.,1.])]
    objects += [dict(type="DatasetObject",name=f"benchmark_{c}",category=c,model=m,
                     position=[105.+i,100.,1.]) for i,(c,m) in enumerate(models.items())]
    reject_log=(out/"rejections.jsonl").open("a" if args.resume else "w",buffering=1)
    try:
        env=og.Environment(configs=dict(env=dict(action_frequency=30,rendering_frequency=30,physics_frequency=120),
            scene=dict(type="InteractiveTraversableScene",scene_model=args.scene,scene_file=scene_config,include_robots=False),
            robots=[rcfg],objects=objects))
        scene,robot=env.scene,env.robots[0][0]
        if protocol.get("single_floor_required"):
            floor_report.update(runtime_check(scene)); save(out/"floor_check.json", floor_report)
        trav=scene.trav_map; original_grid=trav.floor_map[0].clone()
        grid=trav._erode_trav_map(original_grid.clone(),robot=robot)
        cells=torch.stack(torch.where(grid==255),dim=1)
        if len(cells)==0: raise RuntimeError("No R1Pro traversable cells")
        points=trav.map_to_world(cells)
        # Keep candidate points inside annotated rooms, excluding gardens.
        keep=[i for i in range(0,len(points),5) if (lambda room:room is not None and not room.startswith("garden"))(scene.seg_map.get_room_instance_by_point(points[i]))]
        points=points[keep]
        if len(points)==0: raise RuntimeError("No indoor navigable points")
        robot.set_position_orientation(torch.tensor([*points[0].tolist(),.01]),torch.tensor([0.,0.,0.,1.])); robot.keep_still()
        hold=torch.zeros(robot.action_dim)
        for name,(group,index) in robot.controllers.items():hold[robot.controller_action_idx[name]]=ControllerView.compute_no_op_action(group,index)
        hold[robot.controller_action_idx["base"]]=0.
        def settle(steps):
            # Initialization settling needs physics and controllers, not RGB
            # readback every frame. Use OG's existing render context.
            with og.sim.render_on_step(False):
                for _ in range(steps):
                    robot.apply_action(hold)
                    og.sim.step()
        settle(15)
        # Park unused candidate models away; they are removed from saved scenes.
        for i,name in enumerate(["benchmark_bin"]+[f"benchmark_{c}" for c in models]):
            obj=scene.object_registry("name",name)
            obj.set_position_orientation(torch.tensor([100.+i,100.,-10.]),torch.tensor([0.,0.,0.,1.]));obj.keep_still()
        base_state=copy.deepcopy(og.sim.dump_state())
        supports=[o for o in scene.objects if o.category in protocol["support_categories"]
                  and o.name not in args.exclude_supports
                  and .55<=float(o.aabb[1][2])<=.95 and float(o.aabb_extent[:2].min())>.25]
        save(out/"supports.json",[dict(name=o.name,category=o.category,aabb=[x.tolist() for x in o.aabb]) for o in supports])
        if not supports:raise RuntimeError("No support in configured height/size bounds")
        preferred_supports=[o for o in supports if o.category in {
            "breakfast_table","coffee_table","console_table","desk","conference_table","dining_table","table"}]
        bin_obj=scene.object_registry("name","benchmark_bin")
        def visibility_counts(target):
            result={}
            for name,sensor in robot.sensors.items():
                if 'seg_instance' not in sensor.modalities:continue
                obs,info=sensor.get_obs();seg=obs['seg_instance']
                result[name]={key:sum(int((seg==int(k)).sum()) for k,v in info['seg_instance'].items() if v==key)
                              for key in [target.name,bin_obj.name]}
            return result

        def free(xy):
            ij=trav.world_to_map(xy).long()
            return bool(((ij>=0)&(ij<torch.tensor(grid.shape))).all() and grid[ij[0],ij[1]]==255)

        def goals(obj):
            center=obj.get_position_orientation()[0][:2]; proposals=[]
            for a in np.linspace(-math.pi,math.pi,24,endpoint=False):
                xy=center+.80*torch.tensor([math.cos(a),math.sin(a)])
                if free(xy):proposals.append([float(xy[0]),float(xy[1]),float(a+math.pi)])
            return proposals

        def route_between(source_xy,target_xy,max_length):
            # Reuse upstream A* on a bounded crop. Any path <= max_length must
            # remain inside this source-centered square; acceptance bounds are
            # unchanged. Avoid upstream allocation over the entire house grid
            # and skip disconnected components before searching.
            a=trav.world_to_map(source_xy).long().cpu().numpy()
            b=trav.world_to_map(target_xy).long().cpu().numpy()
            path=bounded_upstream_path(arr(grid),labels,a,b,trav.map_resolution,max_length,astar)
            if path is None:return None,None
            world=trav.map_to_world(torch.tensor(path))
            return world,float(torch.linalg.norm(world[1:]-world[:-1],dim=1).sum())

        for category in args.categories:
            target=scene.object_registry("name",f"benchmark_{category}")
            for seed in args.seeds:
                episode_id=f"{args.scene}__{category}__{seed}"
                if episode_id in completed or episode_id not in requested: continue
                rng=np.random.default_rng(stable_seed(args.scene,category,seed))
                accepted=False
                for attempt in range(args.attempts):
                    result.update(status="sampling",active_episode=episode_id,active_attempt=attempt)
                    save(out/"summary.json",result)
                    og.sim.load_state(copy.deepcopy(base_state)); trav.floor_map[0]=original_grid.clone()
                    grid=trav._erode_trav_map(original_grid.clone(),robot=robot)
                    reason="unclassified"
                    try:
                        # Prefer table/desk tops over the many cabinet instances in
                        # dense offices. Keep all eligible surfaces as a fallback;
                        # every sampled placement still passes the same physics checks.
                        pool=preferred_supports if preferred_supports and rng.random()<.85 else supports
                        table=pool[int(rng.integers(len(pool)))];lo,hi=table.aabb
                        xyz=(lo+hi)/2
                        axis=int(rng.integers(2));sign=int(rng.choice([-1,1]))
                        xyz[axis]=lo[axis]+.12 if sign<0 else hi[axis]-.12
                        other=1-axis; xyz[other]=float(rng.uniform(float(lo[other]+.12),float(hi[other]-.12)))
                        xyz[2]=hi[2]+.3
                        target.set_position_orientation(xyz,T.euler2quat(torch.tensor([0.,0.,float(rng.uniform(-math.pi,math.pi))])))
                        og.sim.step(); xyz[2]+=hi[2]-target.aabb[0][2]+.005
                        target.set_position_orientation(xyz);target.keep_still()
                        # Reject a table-edge proposal with no coarse approach
                        # before spending time on physics settling. The settled
                        # pose and bin-obstructed map are checked again below.
                        if not goals(target):raise ValueError("no_initial_coarse_target_pose")
                        distances=torch.linalg.norm(points-xyz[:2],dim=1)
                        bin_choices=points[(distances>=3.)&(distances<=6.)]
                        if len(bin_choices)==0:raise ValueError("no_distance_bounded_bin_candidates")
                        bin_xy=bin_choices[int(rng.integers(len(bin_choices)))]; bxyz=torch.tensor([*bin_xy.tolist(),.6])
                        bin_obj.set_position_orientation(bxyz,T.euler2quat(torch.tensor([0.,0.,float(rng.uniform(-math.pi,math.pi))])))
                        og.sim.step();bxyz[2]-=bin_obj.aabb[0][2]-.003
                        bin_obj.set_position_orientation(bxyz);bin_obj.keep_still()
                        settle(60)
                        if not bool(target.states[OnTop].get_value(table)):raise ValueError("target_not_on_support")
                        if float(torch.linalg.norm(target.get_linear_velocity()))>.02:raise ValueError("target_unstable")
                        if abs(float(bin_obj.aabb[0][2]))>.04:raise ValueError("bin_not_on_floor")
                        if float(torch.linalg.norm(bin_obj.get_linear_velocity()))>.02:raise ValueError("bin_unstable")
                        if float(T.quat2mat(bin_obj.get_position_orientation()[1])[2,2]) < .98:raise ValueError("bin_tilted")
                        # Add the newly sampled bin to the static map before upstream erosion / A*.
                        blo,bhi=bin_obj.aabb
                        corners=trav.world_to_map(torch.stack([blo[:2],bhi[:2]])).long()
                        low=corners.min(0).values;high=corners.max(0).values
                        trav.floor_map[0][max(0,int(low[0])):int(high[0])+1,max(0,int(low[1])):int(high[1])+1]=0
                        grid=trav._erode_trav_map(trav.floor_map[0].clone(),robot=robot)
                        _,labels=cv2.connectedComponents(arr(grid).astype(np.uint8),connectivity=8)
                        pick_goals,place_goals=goals(target),goals(bin_obj)
                        if not pick_goals or not place_goals:raise ValueError("no_coarse_operation_pose")
                        rng.shuffle(pick_goals);rng.shuffle(place_goals)
                        pair=None
                        route_diagnostics=[]
                        for pg in pick_goals[:8]:
                            for bg in place_goals[:8]:
                                if not 2.5<=math.dist(pg[:2],bg[:2])<=8.:continue
                                route,d=route_between(torch.tensor(pg[:2]),torch.tensor(bg[:2]),8.)
                                route_diagnostics.append(None if d is None else float(d))
                                if route is not None and 3.<=float(d)<=8.:pair=(pg,bg,route,float(d));break
                            if pair:break
                        if pair is None:raise ValueError("no_3_to_8m_transport_route:"+str(route_diagnostics))
                        pg,bg,route2,d2=pair
                        start=None
                        # Filter distances before drawing starts, so a large
                        # scene does not spend its sample budget in far rooms.
                        start_dist=torch.linalg.norm(points-torch.tensor(pg[:2]),dim=1)
                        bin_dist=torch.linalg.norm(points-bin_obj.get_position_orientation()[0][:2],dim=1)
                        start_indices=torch.where((start_dist<=10.) & (bin_dist>=2.5))[0].tolist()
                        for j in rng.permutation(start_indices)[:150]:
                            xy=points[j]
                            if not free(xy):continue
                            if math.dist(xy.tolist(),bin_obj.get_position_orientation()[0][:2].tolist())<2.5:continue
                            route,d=route_between(xy,torch.tensor(pg[:2]),10.)
                            if route is not None and 5.<=float(d)<=10.:start=(xy,route,float(d));break
                        if start is None:raise ValueError("no_5_to_10m_search_route")
                        xy,route1,d1=start; yaw=float(rng.uniform(-math.pi,math.pi))
                        robot.set_position_orientation(torch.tensor([*xy.tolist(),.01]),T.euler2quat(torch.tensor([0.,0.,yaw])));robot.keep_still()
                        settle(90)
                        # Refresh the cameras after the final initialized pose.
                        for _ in range(2):env.step(hold.unsqueeze(0))
                        if float(torch.linalg.norm(robot.get_position_orientation()[0][:2]-xy))>.08:raise ValueError("robot_start_drift")
                        if float(T.quat2mat(robot.get_position_orientation()[1])[2,2])<protocol["constraints"].get("minimum_start_upright_z",.98):raise ValueError("robot_start_tilted")
                        if not bool(target.states[OnTop].get_value(table)):raise ValueError("target_lost_support_during_start_settling")
                        route1,d1_actual=route_between(robot.get_position_orientation()[0][:2],torch.tensor(pg[:2]),10.)
                        if route1 is None or not 5.<=float(d1_actual)<=10.:raise ValueError("actual_start_route_outside_bounds")
                        d1=float(d1_actual)
                        feasibility=None
                        if protocol.get('generation_require_feasibility_screen',False):
                            from check_fetch_dispose_feasibility import check_episode
                            candidate=dict(episode_id=episode_id,scene=args.scene,category=category,
                                           coarse_pick_pose=pg,coarse_place_pose=bg)
                            proxy=SimpleNamespace(episode=candidate,scene=scene,robot=robot,target=target,bin=bin_obj,
                                hold=hold,volumes=[link for link in bin_obj.links.values() if link.is_meta_link and
                                    link.meta_link_type in ('fillable','openfillable')],
                                hold_layout_check=lambda:dict(target_on_support=bool(target.states[OnTop].get_value(table)),
                                    bin_on_floor=abs(float(bin_obj.aabb[0][2]))<=.04),
                                initial_visibility=lambda:visibility_counts(target),
                                observe=lambda:dict(proprio=arr(robot.get_proprioception()[0])))
                            feasibility=check_episode(proxy,candidate,check_restore=False)
                            if feasibility['status']!='screening_passed':
                                raise ValueError('feasibility:'+','.join(feasibility['issues']))
                            route1,d1_actual=route_between(robot.get_position_orientation()[0][:2],torch.tensor(pg[:2]),10.)
                            if route1 is None or not 5.<=float(d1_actual)<=10.:
                                raise ValueError('start_route_changed_during_feasibility_hold')
                            d1=float(d1_actual)
                        visibility={}
                        images={}
                        for sensor_name,sensor in robot.sensors.items():
                            if "seg_instance" not in sensor.modalities:continue
                            obs,info=sensor.get_obs();seg=obs["seg_instance"]
                            counts={name:sum(int((seg==int(k)).sum()) for k,v in info["seg_instance"].items() if v==name) for name in [target.name,bin_obj.name]}
                            visibility[sensor_name]=counts;images[sensor_name]=arr(obs["rgb"])[...,:3]
                        if len(visibility)<3:raise ValueError("missing_visibility_cameras")
                        if any(count for values in visibility.values() for count in values.values()):raise ValueError("target_or_bin_initially_visible")
                        episode_out=out/episode_id;episode_out.mkdir(exist_ok=False)
                        state=scene.save(as_dict=True)
                        # Only one target model exists in the serialized episode.
                        for unused in models:
                            if unused==category:continue
                            name=f"benchmark_{unused}"
                            state["objects_info"]["init_info"].pop(name,None)
                            state["state"]["registry"]["object_registry"].pop(name,None)
                        (episode_out/"scene.json").write_text(json.dumps(state,cls=TorchEncoder))
                        row=dict(episode_id=episode_id,status="initialized",robot_tested=False,
                            split="development" if args.scene in protocol["development_scenes"] else "test_candidate",
                            scene=args.scene,category=category,model=models[category],layout_seed=seed,
                            generation_seed=stable_seed(args.scene,category,seed),attempt=attempt,
                            generation_excluded_supports=args.exclude_supports,
                            instruction=f"Find the {protocol['categories'][category]} and put it into the trash can.",
                            target_name=target.name,bin_name=bin_obj.name,bin_model=bin_model,support=table.name,
                            target_pose=[x.tolist() for x in target.get_position_orientation()],
                            bin_pose=[x.tolist() for x in bin_obj.get_position_orientation()],
                            robot_pose=[x.tolist() for x in robot.get_position_orientation()],
                            robot_qpos=robot.get_joint_positions().tolist(),
                            camera_visibility_pixels=visibility,search_geodesic_m=d1,transport_geodesic_m=d2,
                            coarse_pick_pose=pg,coarse_place_pose=bg,route1=route1.tolist(),route2=route2.tolist(),
                            distance_semantics="Upstream grid geodesics to sampled coarse poses; not optimal manipulation-aware SPL oracle",
                            ground_truth_fields_evaluator_only=True)
                        save(episode_out/"episode.json",row)
                        if feasibility is not None:save(episode_out/'feasibility.json',feasibility)
                        for name,img in images.items():Image.fromarray(img).save(episode_out/(name.replace(":","_")+".png"))
                        plan=Image.fromarray(arr(grid).astype(np.uint8)).convert("RGB");draw=ImageDraw.Draw(plan)
                        def pixel(xy):
                            ij=trav.world_to_map(torch.tensor(xy,dtype=torch.float32)).tolist()
                            return (int(ij[1]),int(ij[0]))
                        for route,color in [(route1,"cyan"),(route2,"orange")]:
                            coords=[pixel(point.tolist()) for point in route]
                            if len(coords)>1:draw.line(coords,fill=color,width=2)
                        for xy,label,color in [(row["robot_pose"][0][:2],"START","blue"),(row["target_pose"][0][:2],"TARGET","green"),(row["bin_pose"][0][:2],"BIN","red")]:
                            px,py=pixel(xy);draw.ellipse((px-3,py-3,px+3,py+3),fill=color);draw.text((px+4,py),label,fill=color)
                        plan.save(episode_out/"layout.png")
                        result["candidates"].append(row);accepted=True
                        print("CANDIDATE",episode_id,round(d1,3),round(d2,3),flush=True)
                        break
                    except ValueError as error:
                        reject_log.write(json.dumps(dict(episode_id=episode_id,attempt=attempt,reason=str(error),
                            support=table.name,
                            target_position=target.get_position_orientation()[0].tolist(),bin_position=bin_obj.get_position_orientation()[0].tolist()))+"\n")
                        print("REJECT",episode_id,attempt,str(error),flush=True)
                if not accepted:
                    result["failed_slots"].append(episode_id)
                    raise RuntimeError(f"No accepted layout after {args.attempts} attempts: {episode_id}")
                result["status"]="generating";save(out/"summary.json",result)
        accepted_ids={r["episode_id"] for r in result["candidates"]}
        result["status"]="candidate_generation_complete" if accepted_ids==completed|requested else "candidate_generation_incomplete"
    except BaseException:
        result.update(status="error",error=traceback.format_exc());traceback.print_exc();raise
    finally:
        reject_log.close();save(out/"summary.json",result)
        try:og.shutdown()
        except SystemExit:pass


if __name__=="__main__":main()
