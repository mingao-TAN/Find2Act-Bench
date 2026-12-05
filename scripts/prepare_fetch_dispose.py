"""Rebuild public task placements using locally licensed assets and load-test them."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time
import traceback
from types import SimpleNamespace
from fetch_dispose_catalog import ROOT, ASSETS, read, save
from run_fetch_dispose_generation import free_mib, stop_child
from export_fetch_dispose_recipes import restore_background_values


def preparation_protocol(protocol, profile):
    """Keep the world recipe fixed while describing its native robot binding."""
    result=copy.deepcopy(protocol)
    result.update(robot=profile.model,embodiment_id=profile.profile_id,
                  robot_profile=profile.to_dict())
    return result


def validate_recipe_robot_binding(protocol, profile):
    """Stored joints and articulation roots are reusable only for their model."""
    if profile.initialization=='stored_recipe' and profile.model!=protocol.get('robot','r1pro'):
        raise ValueError('Stored recipe joints/root belong to a different robot model; use model_default')


def save_preparation_protocol(directory, protocol):
    """A task root belongs to one embodiment, including resumed preparation."""
    directory=Path(directory)
    path=directory/'protocol.json'
    if path.exists():
        from fetch_dispose_robot_profiles import load_robot_profile
        previous=read(path)
        old=load_robot_profile(previous.get('robot_profile',previous.get('robot','r1pro')))
        if old.profile_id!=protocol['embodiment_id']:
            raise ValueError('Use a separate task directory for each robot profile')
    save(path,protocol)
    save(directory/'robot_profile.json',protocol['robot_profile'])


def plain_values(value):
    return value.tolist() if hasattr(value,'tolist') else list(value)


def upright_yaw_quaternion(quaternion):
    """Copy the common start heading without copying reference-body roll/pitch."""
    x,y,z,w=[float(v) for v in quaternion]
    yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return [0.,0.,math.sin(yaw/2),math.cos(yaw/2)]


def floor_height_from_hits(hits, floor_paths):
    """Select an upward-facing floor hit, rather than a chair or robot surface."""
    heights=[]
    for hit in hits:
        if not hit.get('hit') or not any(
                hit.get('rigidBody','').startswith(path+'/') or hit.get('rigidBody','')==path
                for path in floor_paths):continue
        if float(hit['normal'][2])>.5:heights.append(float(hit['position'][2]))
    if not heights:raise ValueError('The shared robot start has no supporting floor')
    return max(heights)


def initialize_robot_for_recipe(robot, row, profile, canonical_qpos, base_ground_offset,
                                ground_z, tensor, place_world_objects=None):
    """Initialize a body once; never assign another body's joints or root frame."""
    if profile.initialization=='stored_recipe':
        # Preserve the reference ordering: its virtual base joints are relative
        # to the recorded articulation root, not a replacement root at A.
        robot.set_position_orientation(*[tensor(x) for x in row['robot_pose']])
        robot.keep_still()
        if place_world_objects is not None:place_world_objects()
        robot.set_joint_positions(tensor(row['robot_qpos']))
        robot.set_joint_velocities(tensor([0.]*len(row['robot_qpos'])))
        return dict(source='stored_recipe')
    if profile.initialization!='model_default':
        raise ValueError('Unsupported robot initialization mode')
    if place_world_objects is not None:place_world_objects()
    robot.set_joint_positions(tensor(canonical_qpos))
    robot.set_joint_velocities(tensor([0.]*len(canonical_qpos)))
    position=[float(row['robot_pose'][0][0]),float(row['robot_pose'][0][1]),
              float(ground_z)+float(base_ground_offset)+.005]
    orientation=upright_yaw_quaternion(row['robot_pose'][1])
    robot.set_position_orientation(tensor(position),tensor(orientation))
    robot.keep_still()
    return dict(source='native_model_reset_and_shared_start_xy_yaw',
                floor_z_m=float(ground_z),base_to_bottom_m=float(base_ground_offset),
                ground_clearance_m=.005,xy_yaw_relocated=False)


def prepared_episode_metadata(row, robot, profile, initialization):
    result=dict(row,status='initialized',robot_tested=False,
                ground_truth_fields_evaluator_only=True,initialization='public_placement_recipe',
                floor_id=0,embodiment_id=profile.profile_id,robot_profile=profile.to_dict(),
                robot_initialization=initialization)
    if profile.initialization=='model_default':
        result['reference_start_pose']=copy.deepcopy(row['robot_pose'])
        result['robot_pose']=[plain_values(v) for v in robot.get_position_orientation()]
        result['robot_qpos']=plain_values(robot.get_joint_positions())
        result['robot_root_pose']=[plain_values(v) for v in robot.root_link.get_position_orientation()]
        result['reference_geodesics']=copy.deepcopy(row.get('reference_geodesics',dict(
            embodiment=row.get('embodiment_id','r1pro'),
            search_m=row.get('search_geodesic_m'),transport_m=row.get('transport_geodesic_m'))))
        result['search_geodesic_m']=None
        result['transport_geodesic_m']=None
    if hasattr(robot,'joints'):result['robot_joint_names']=list(robot.joints)
    return result


def completed_scene_report(tests, scene, rows, allow_failed=False, embodiment_id=None):
    """Reuse finished checks, retaining every failure; never skip a partial scene."""
    folder=Path(tests)/scene;path=folder/'summary.json'
    if not path.exists():return None
    report=read(path)
    if embodiment_id is not None:
        from fetch_dispose_robot_profiles import load_robot_profile
        if report.get('embodiment_id',load_robot_profile('r1pro').profile_id)!=embodiment_id:return None
    accepted={'passed','failed'} if allow_failed else {'passed'}
    if report.get('status') not in accepted:return None
    expected={r['episode_id'] for r in rows if r['scene']==scene}
    checks=report.get('episodes',[])
    if (not expected or report.get('total')!=len(expected) or len(checks)!=len(expected)
        or {r['episode_id'] for r in checks}!=expected):return None
    passed=sum(bool(r.get('passed')) for r in checks)
    if report.get('passed')!=passed or report.get('failed')!=len(expected)-passed:return None
    for check in checks:
        result=folder/check['episode_id']/'result.json'
        if not result.exists():return None
        saved=read(result)
        if (saved.get('episode_id')!=check['episode_id']
            or saved.get('status') not in ('finished','error','interrupted')
            or bool(saved.get('load_test_passed'))!=bool(check.get('passed'))):return None
    return report


def prepare_scene(args,data):
    import torch
    import omnigibson as og
    from omnigibson.macros import gm
    from omnigibson.utils.config_utils import TorchEncoder
    from fetch_dispose_robot_profiles import load_robot_profile
    from fetch_dispose_floors import metadata_check, runtime_check
    from fetch_dispose_env import FetchDisposeEnv
    from run_fetch_dispose import run_episode, close_simulator

    profile=load_robot_profile(getattr(args,'robot_profile','r1pro'))
    validate_recipe_robot_binding(data['protocol'],profile)
    protocol=preparation_protocol(data["protocol"],profile);scene_name=args.scene
    rows=[r for r in data["episodes"] if r["scene"]==scene_name]
    if args.episodes:
        requested=set(args.episodes)
        if not requested<=set(r["episode_id"] for r in rows):raise ValueError("Requested episode is outside this scene")
        rows=[r for r in rows if r["episode_id"] in requested]
    out=Path(args.output).resolve()/scene_name
    tests=Path(args.validation_output).resolve()/scene_name
    out.mkdir(parents=True,exist_ok=False);tests.mkdir(parents=True,exist_ok=False)
    save_preparation_protocol(out,protocol)
    floor=metadata_check(scene_name)
    if not floor["metadata_passed"]:raise ValueError(floor)
    source=read(ASSETS/"scenes"/scene_name/"json"/f"{scene_name}_best.json")
    categories=set(protocol["categories"])|set(protocol["bin_categories"])
    for name,obj in list(source["objects_info"]["init_info"].items()):
        if obj["args"].get("category") in categories:
            del source["objects_info"]["init_info"][name]
            source["state"]["registry"]["object_registry"].pop(name,None)
    reference_objects=copy.deepcopy(source["state"]["registry"]["object_registry"])
    models=protocol["initial_model_pool"]
    objects=[dict(type="DatasetObject",name="benchmark_bin",category="trash_can",
                  model=protocol["initial_bin_model"]["model"],position=[100.,100.,-10.])]
    objects += [dict(type="DatasetObject",name=f"benchmark_{c}",category=c,model=m,
                     position=[105.+i,100.,-10.]) for i,(c,m) in enumerate(models.items())]
    cfg=profile.robot_config();cfg["obs_modalities"]=["proprio","rgb","depth_linear","seg_instance"]
    # R1Pro's first joints encode a mobile base relative to its articulation
    # root. Replacing that root with the desired base pose applies the offset twice.
    if profile.initialization=='stored_recipe' and "robot_root_pose" in rows[0]:
        cfg["position"],cfg["orientation"]=rows[0]["robot_root_pose"]
        if any(r.get("robot_root_pose")!=rows[0]["robot_root_pose"] for r in rows):
            raise ValueError("Recipes in one scene must share the recorded robot root frame")
    elif profile.initialization=='model_default':
        # Stage a new body away from furniture until its native reset posture
        # and shared start pose have been assigned during initialization.
        cfg.update(position=[110.,110.,1.],orientation=[0.,0.,0.,1.])
    gm.HEADLESS=True;gm.RENDER_VIEWER_CAMERA=True;gm.USE_GPU_DYNAMICS=False;gm.ENABLE_TRANSITION_RULES=False
    env=wrapper=None
    summary=dict(scene=scene_name,embodiment_id=profile.profile_id,status="loading",total=len(rows),passed=0,failed=0,episodes=[])
    save(tests/"summary.json",summary)
    try:
        env=og.Environment(configs=dict(env=dict(action_frequency=30,rendering_frequency=30,physics_frequency=120),
            scene=dict(type="InteractiveTraversableScene",scene_model=scene_name,scene_file=source,include_robots=False),
            robots=[cfg],objects=objects))
        scene,robot=env.scene,env.robots[0][0]
        floor.update(runtime_check(scene));save(out/"floor_check.json",floor)
        canonical_qpos=plain_values(robot.reset_joint_pos) if profile.initialization=='model_default' else None
        base_ground_offset=(float(robot.get_position_orientation()[0][2])-float(robot.aabb[0][2])
                            if profile.initialization=='model_default' else None)
        floor_paths=[obj.prim_path for obj in scene.objects if obj.category=='floors']
        tensor=lambda value:torch.tensor(value,dtype=torch.float32)
        initial=copy.deepcopy(og.sim.dump_state())
        for row in rows:
            og.sim.load_state(copy.deepcopy(initial))
            for adjustment in row.get("background_adjustments",[]):
                name=adjustment["name"]
                obj=scene.object_registry("name",name)
                if obj is None:raise ValueError(f"Installed scene is missing adjusted object: {name}")
                values=restore_background_values(reference_objects[name],adjustment)
                obj.set_position_orientation(torch.tensor(values["position"],dtype=torch.float32),
                                             torch.tensor(values["orientation"],dtype=torch.float32))
                obj.keep_still()
                if "joint_positions" in values:
                    obj.set_joint_positions(torch.tensor(values["joint_positions"],dtype=torch.float32))
                    obj.set_joint_velocities(torch.zeros_like(obj.get_joint_positions()))
            def place_world_objects():
                for key,name in [("target",row["target_name"]),("bin",row["bin_name"])]:
                    obj=scene.object_registry("name",name)
                    obj.set_position_orientation(*[tensor(x) for x in row[key+"_pose"]])
                    obj.keep_still()
            ground_z=None
            if profile.initialization=='model_default':
                from omnigibson.utils.sampling_utils import raytest
                x,y=row['robot_pose'][0][:2]
                low,high=floor['floor_top_z_range_m']
                hits=raytest([x,y,high+.5],[x,y,low-.5],only_closest=False)
                ground_z=floor_height_from_hits(hits,floor_paths)
            initialization=initialize_robot_for_recipe(
                robot,row,profile,canonical_qpos,base_ground_offset,ground_z,tensor,place_world_objects)
            # Snapshot creation is initialization. The subsequent test uses only real hold actions.
            state=scene.save(as_dict=True)
            for category in models:
                if category==row["category"]:continue
                name=f"benchmark_{category}"
                state["objects_info"]["init_info"].pop(name,None)
                state["state"]["registry"]["object_registry"].pop(name,None)
            episode=out/row["episode_id"];episode.mkdir()
            (episode/"scene.json").write_text(json.dumps(state,cls=TorchEncoder))
            saved=prepared_episode_metadata(row,robot,profile,initialization)
            save(episode/"episode.json",saved)
        test_args=SimpleNamespace(smoke=True,policy=None,policy_config=None,max_seconds=600.)
        wrapper=FetchDisposeEnv(out/rows[0]["episode_id"],max_seconds=2.,environment=env)
        for row in rows:
            summary.update(status="testing",active_episode=row["episode_id"]);save(tests/"summary.json",summary)
            wrapper,result=run_episode(test_args,out/row["episode_id"],tests/row["episode_id"],env=wrapper)
            passed=bool(result.get("load_test_passed"))
            summary["passed"]+=int(passed);summary["failed"]+=int(not passed)
            summary["episodes"].append(dict(episode_id=row["episode_id"],passed=passed))
            save(tests/"summary.json",summary)
            print("RECIPE_LOAD_TEST",row["episode_id"],"PASS" if passed else "FAIL",flush=True)
        summary["status"]="passed" if summary["passed"]==summary["total"] else "failed"
    except BaseException:
        summary.update(status="error",error=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        save(tests/"summary.json",summary)
        close_simulator(wrapper)
    if summary["passed"]!=summary["total"]:raise SystemExit(1)


def prepare_all(args,data):
    if args.workers > 1:
        return prepare_parallel(args,data)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=args.resume)
    tests=Path(args.validation_output).resolve();tests.mkdir(parents=True,exist_ok=args.resume)
    from fetch_dispose_robot_profiles import load_robot_profile
    profile=load_robot_profile(getattr(args,'robot_profile','r1pro'))
    validate_recipe_robot_binding(data['protocol'],profile)
    protocol=preparation_protocol(data['protocol'],profile);save_preparation_protocol(out,protocol)
    summary=dict(status="running",embodiment_id=profile.profile_id,total=len(data["episodes"]),passed=0,failed=0,not_tested=len(data["episodes"]),scenes=[])
    save(tests/"process.json",dict(pid=os.getpid()))
    child=None
    def interrupted(signum,frame):raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for scene in protocol["test_scene_candidates"]:
            result=tests/scene/"summary.json"
            row=dict(scene=scene,status="running")
            summary["scenes"].append(row)
            previous=completed_scene_report(tests,scene,data['episodes'],args.continue_on_failure,
                                            profile.profile_id) if args.resume else None
            if previous is not None:
                report=previous;row.update(status=report['status'],passed=report['passed'],failed=report['failed'])
            else:
                if (out/scene).exists() or (tests/scene).exists():
                    raise ValueError(f"Partial scene exists: {scene}; preserve it elsewhere before retrying")
                if free_mib()<args.startup_free_mib:
                    summary["status"]="insufficient_free_gpu_memory";break
                if __import__('shutil').disk_usage(out).free<5*1024**3:
                    summary["status"]="insufficient_free_disk_space";break
                cmd=["bash",str(ROOT/"scripts/behavior6_python.sh"),str(Path(__file__).resolve()),
                     "--recipes",str(Path(args.recipes).resolve()),"--output",str(out),
                     "--validation-output",str(tests),"--scene",scene,
                     "--robot-profile",str(out/'robot_profile.json')]
                child_env=os.environ.copy();child_env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
                with (tests/(scene+".log")).open("w") as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    row["pid"]=child.pid;save(tests/"summary.json",summary)
                    completed_at=None
                    while child.poll() is None:
                        if free_mib()<args.minimum_free_mib:
                            row["status"]="own_simulator_stopped_by_memory_guard";stop_child(child);break
                        if result.exists():
                            report=read(result);row.update(passed=report["passed"],failed=report["failed"],active_episode=report.get("active_episode"))
                            # Kit can hang in shutdown after every result and video
                            # has been closed. This guard applies only to cleanup,
                            # never to a running episode or a model inference.
                            if report.get('status') in ('passed','failed'):
                                if completed_at is None:completed_at=time.monotonic()
                                if time.monotonic()-completed_at>=60:
                                    complete=completed_scene_report(tests,scene,data['episodes'],True,profile.profile_id)
                                    if complete is not None:
                                        row['cleanup_issue']='Simulator did not exit within 60 seconds after all checks finished; terminated own worker.'
                                        stop_child(child);break
                        summary["passed"]=sum(r.get("passed",0) for r in summary["scenes"])
                        summary["failed"]=sum(r.get("failed",0) for r in summary["scenes"])
                        summary["not_tested"]=summary["total"]-summary["passed"]-summary["failed"]
                        save(tests/"summary.json",summary);time.sleep(3)
                    row["returncode"]=child.wait()
                if result.exists():
                    report=read(result);row.update(passed=report["passed"],failed=report["failed"])
                complete=completed_scene_report(tests,scene,data['episodes'],True,profile.profile_id) if row.get('cleanup_issue') else None
                if complete is not None:
                    row['status']=complete['status']
                else:
                    row["status"]="passed" if (row["returncode"]==0 and result.exists()
                        and report.get("status")=="passed" and report["passed"]==report["total"]) else "failed"
            summary["passed"]=sum(r.get("passed",0) for r in summary["scenes"])
            summary["failed"]=sum(r.get("failed",0) for r in summary["scenes"])
            summary["not_tested"]=summary["total"]-summary["passed"]-summary["failed"]
            save(tests/"summary.json",summary)
            if row["status"]!="passed" and not args.continue_on_failure:
                summary["status"]="incomplete";break
        if summary["status"]=="running":summary["status"]="passed" if summary["passed"]==summary["total"] else "incomplete"
    except KeyboardInterrupt:
        summary["status"]="interrupted";raise
    finally:
        if child is not None:stop_child(child)
        save(tests/"summary.json",summary)
    if summary["status"]!="passed":raise SystemExit(1)


def prepare_parallel(args,data):
    """Run at most two independent scenes when their shared GPU budget fits."""
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=args.resume)
    tests=Path(args.validation_output).resolve();tests.mkdir(parents=True,exist_ok=args.resume)
    from fetch_dispose_robot_profiles import load_robot_profile
    profile=load_robot_profile(getattr(args,'robot_profile','r1pro'))
    validate_recipe_robot_binding(data['protocol'],profile)
    protocol=preparation_protocol(data['protocol'],profile);save_preparation_protocol(out,protocol)
    summary=dict(status="running",embodiment_id=profile.profile_id,total=len(data["episodes"]),passed=0,failed=0,
                 not_tested=len(data["episodes"]),scenes=[])
    save(tests/"process.json",dict(pid=os.getpid()))
    pending=[];active=[]
    for scene in protocol["test_scene_candidates"]:
        result=tests/scene/"summary.json"
        previous=completed_scene_report(tests,scene,data['episodes'],args.continue_on_failure,
                                        profile.profile_id) if args.resume else None
        if previous is not None:
            report=previous
            summary["scenes"].append(dict(scene=scene,status=report['status'],passed=report['passed'],failed=report['failed']))
            continue
        if (out/scene).exists() or (tests/scene).exists():
            raise ValueError(f"Partial scene exists: {scene}; preserve it elsewhere before retrying")
        count=len(read(ASSETS/"scenes"/scene/"json"/f"{scene}_best.json")["objects_info"]["init_info"])
        reserve=20000 if count>400 else 15000 if count>205 else 12000
        pending.append(dict(scene=scene,reserved_peak_mib=reserve,status="queued"))

    def refresh():
        for task in active:
            path=tests/task["row"]["scene"]/"summary.json"
            if path.exists():
                report=read(path);task["row"].update(passed=report["passed"],failed=report["failed"],
                    active_episode=report.get("active_episode"))
        summary["passed"]=sum(r.get("passed",0) for r in summary["scenes"])
        summary["failed"]=sum(r.get("failed",0) for r in summary["scenes"])
        summary["not_tested"]=summary["total"]-summary["passed"]-summary["failed"]
        save(tests/"summary.json",summary)

    def interrupted(signum,frame):raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        while pending or active:
            refresh()
            if shutil.disk_usage(out).free<5*1024**3:
                summary["status"]="insufficient_free_disk_space";break
            if free_mib()<args.minimum_free_mib:
                summary["status"]="insufficient_free_gpu_memory";break
            for task in list(active):
                child,row=task["child"],task["row"]
                if child.poll() is not None:
                    task["log"].close();row["returncode"]=child.wait()
                    path=tests/row["scene"]/"summary.json";report=read(path) if path.exists() else {}
                    row.update(passed=report.get("passed",0),failed=report.get("failed",0))
                    row["status"]="passed" if (row["returncode"]==0 and report.get("status")=="passed"
                        and report["passed"]==report["total"]) else "failed"
                    active.remove(task)
            if pending and not active and free_mib()<args.startup_free_mib:
                summary["status"]="insufficient_free_gpu_memory";break
            if len(active)<args.workers and pending:
                memory=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True)
                allocated={}
                for line in memory.stdout.splitlines():
                    try:pid,mib=line.split(",");allocated[int(pid)]=int(mib)
                    except ValueError:pass
                available=free_mib()-sum(max(0,t["row"]["reserved_peak_mib"]-allocated.get(t["child"].pid,0)) for t in active)
                index=next((i for i,r in enumerate(pending) if available>=r["reserved_peak_mib"]+args.minimum_free_mib),None)
                if index is not None:
                    row=pending.pop(index);scene=row["scene"]
                    cmd=["bash",str(ROOT/"scripts/behavior6_python.sh"),str(Path(__file__).resolve()),
                         "--recipes",str(Path(args.recipes).resolve()),"--output",str(out),
                         "--validation-output",str(tests),"--scene",scene,
                         "--robot-profile",str(out/'robot_profile.json')]
                    child_env=os.environ.copy();child_env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
                    log=(tests/(scene+".log")).open("w")
                    child=subprocess.Popen(cmd,cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    row.update(status="running",pid=child.pid);summary["scenes"].append(row)
                    active.append(dict(child=child,row=row,log=log))
                elif not active:
                    summary["status"]="insufficient_free_gpu_memory";break
            refresh();time.sleep(3)
        if summary["status"]=="running":
            refresh();summary["status"]="passed" if summary["passed"]==summary["total"] else "incomplete"
    except KeyboardInterrupt:
        summary["status"]="interrupted";raise
    finally:
        for task in active:stop_child(task["child"]);task["log"].close()
        refresh()
    if summary["status"]!="passed":raise SystemExit(1)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipes",required=True);p.add_argument("--output",required=True)
    p.add_argument("--validation-output",required=True);p.add_argument("--scene")
    p.add_argument('--robot-profile',default='r1pro',
                   help='Built-in robot profile ID or custom profile JSON; use separate output roots per embodiment')
    p.add_argument("--episodes",nargs="+",help="Rebuild and check selected episode IDs in one --scene")
    p.add_argument("--resume",action="store_true")
    p.add_argument('--continue-on-failure',action='store_true',
                   help='Check remaining scenes after a failed scene; preserve failures and still exit nonzero if any check fails')
    p.add_argument("--startup-free-mib",type=int,default=28000)
    p.add_argument("--minimum-free-mib",type=int,default=6000)
    p.add_argument("--workers",type=int,choices=[1,2],default=1,
                   help="Concurrent scene processes; shared-GPU memory guards still apply")
    args=p.parse_args();data=read(args.recipes);protocol=data["protocol"]
    if args.episodes and not args.scene:p.error("--episodes requires --scene")
    expected={f"{s}__{c}__{k}" for s in protocol["test_scene_candidates"] for c in protocol["categories"] for k in protocol["layout_seeds"]}
    ids=[r["episode_id"] for r in data["episodes"]]
    if len(ids)!=len(expected) or set(ids)!=expected:raise ValueError("Recipe set does not match the protocol")
    if args.scene:
        if args.scene not in protocol["test_scene_candidates"]:raise ValueError("Unknown scene")
        prepare_scene(args,data)
    else:prepare_all(args,data)


if __name__=="__main__":main()
