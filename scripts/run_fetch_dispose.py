"""List saved tasks or test a sensor/action policy in a saved BEHAVIOR scene."""
import argparse
import importlib
import importlib.util
from importlib.metadata import version
import json
import signal
import traceback
from pathlib import Path
import time
import sys
from contextlib import nullcontext
from fetch_dispose_catalog import ROOT, read, save, episode_protocol
from fetch_dispose_timing import WallClockBudget, WallClockExpired, wall_clock_protocol
from fetch_dispose_tracks import protocol_for_track, infer_track, normalize_track, track_name
from fetch_dispose_robot_profiles import load_robot_profile


def find_episodes(root):
    episodes={}
    for path in sorted(Path(root).rglob("episode.json")):
        try:
            row=read(path)
            if (path.parent/"scene.json").is_file():episodes[row["episode_id"]]=path.parent
        except (FileNotFoundError,json.JSONDecodeError):
            continue  # The generator may be in the middle of saving this task.
    return episodes


def validate_observation(observation, action_spec=None):
    """Validate the native embodiment schema; historical observations retain R1Pro rules."""
    import numpy as np
    schema=observation.get("embodiment")
    images=observation["rgb"]
    if schema is None:
        if set(images)!={"head","left_wrist","right_wrist"}:
            raise ValueError("Missing R1Pro robot camera")
        primary="head";proprio_dimension=61
        expected_shapes={name:(256,256,3) for name in images}
    else:
        if not isinstance(schema.get("embodiment_id"),str) or not schema['embodiment_id']:
            raise ValueError("Missing embodiment ID")
        primary=schema["primary_camera"]
        expected_shapes={name:tuple(shape) for name,shape in schema["cameras"].items()}
        proprio_dimension=schema["proprio"]["dimension"]
        if not images or set(images)!=set(expected_shapes) or primary not in images:
            raise ValueError("Camera observations differ from the embodiment schema")
        if action_spec is not None:
            if (action_spec.get("embodiment_id")!=schema['embodiment_id'] or
                    action_spec['dimension']!=schema['action_dimension']):
                raise ValueError("Observation and action embodiments differ")
    for name,image in images.items():
        if (image.shape!=expected_shapes[name] or image.ndim!=3 or image.shape[-1]!=3
                or min(image.shape[:2])<1 or image.dtype!=np.uint8):
            raise ValueError(f"Invalid RGB observation: {name}")
    if observation["head_depth"].shape!=images[primary].shape[:2] or not np.any(
            np.isfinite(observation["head_depth"]) & (observation["head_depth"]>0)):
        raise ValueError("Invalid primary-camera depth observation")
    for key,shape in [("proprio",(proprio_dimension,)),("relative_odometry",(3,))]:
        if observation[key].shape!=shape or not np.isfinite(observation[key]).all():
            raise ValueError(f"Invalid observation: {key}")
    calibrations=observation.get("camera_calibration",{primary:observation["head_camera"]})
    if schema is not None and set(calibrations)!=set(images):
        raise ValueError("Missing native camera calibration")
    for name,calibration in calibrations.items():
        for key,shape in [("K",(3,3)),("rotation",(3,3)),("position",(3,))]:
            value=calibration[key]
            if value.shape!=shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid camera calibration: {name}/{key}")


def close_simulator(env):
    if env is not None:env.close()
    elif "omnigibson" in sys.modules:
        try:sys.modules["omnigibson"].shutdown()
        except SystemExit:pass


def run_episode(args,episode,out,env=None):
    """Shared single-run and batch test path. Batch reuse only changes reset cost."""
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    episode_data=read(episode/"episode.json")
    report=dict(episode_id=episode_data["episode_id"],status="loading",success=False,
                mode="smoke" if args.smoke else "policy",policy=args.policy,runtime={})
    protocol=protocol_for_track(episode_protocol(episode),getattr(args,'track',None))
    robot_profile=load_robot_profile(episode_data.get('robot_profile',protocol.get('robot_profile','r1pro')))
    report.update(embodiment_id=robot_profile.profile_id,robot_model=robot_profile.model)
    wall_seconds=getattr(args,'max_wall_seconds',None)
    if not args.smoke and wall_seconds is None and protocol.get('timing_mode')=='wall_clock':
        wall_seconds=protocol['constraints']['max_wall_seconds']
    if args.smoke and wall_seconds is not None:raise ValueError('Load checks do not use the policy wall-clock track')
    if wall_seconds is not None and (protocol.get('timing_mode')!='wall_clock' or
            protocol['constraints'].get('max_wall_seconds')!=wall_seconds):
        protocol=wall_clock_protocol(protocol,wall_seconds)
    report.update(benchmark=protocol["benchmark"],protocol_version=protocol["protocol_version"])
    report['track']=infer_track(protocol)
    report['track_name']=track_name(report['track'])
    report['benchmark_name']=protocol.get('display_name','Find2Act-Bench')
    report.update(timing_mode='wall_clock' if wall_seconds is not None else 'simulation',
                  wall_time_limit_s=wall_seconds)
    save(out/'protocol.json',protocol)
    save(out/"result.json",report)
    policy=video=log=observation=budget=None
    info={}
    old_signal_handlers={}
    try:
        report["expected_runtime"]=protocol["runtime"]
        report["runtime"]={name:version(name) for name in protocol["runtime"]}
        if any(report["runtime"][name].split("+",1)[0]!=expected.split("+",1)[0]
               for name,expected in protocol["runtime"].items()):
            raise ValueError(f"Installed runtime differs from the tested protocol: {report['runtime']}")
        import imageio.v2 as imageio
        import numpy as np
        from PIL import Image
        from fetch_dispose_env import FetchDisposeEnv
        if env is None:env=FetchDisposeEnv(episode,max_seconds=2. if args.smoke else args.max_seconds,
                                          max_wall_seconds=wall_seconds,protocol_override=protocol)
        else:env.reset(episode,max_seconds=2. if args.smoke else args.max_seconds,
                       max_wall_seconds=wall_seconds,protocol_override=protocol)
        observation=env.observe();spec=env.action_spec()
        if env.floor_check is not None:report["single_floor_check"]=env.floor_check
        validate_observation(observation,spec)
        report.update(embodiment_id=spec['embodiment_id'],robot_model=spec['robot_model'],
                      observation_schema=observation['embodiment'])
        report["loaded_pose_errors"]=env.loaded_pose_errors()
        if max(report["loaded_pose_errors"].values())>1e-4:
            raise ValueError("Restored scene state differs from the saved episode")
        if protocol.get("single_floor_required"):
            q=env.robot.get_position_orientation()[1]
            report["initial_robot_upright_z"]=float(1.-2.*(q[0]**2+q[1]**2))
            if report["initial_robot_upright_z"]<protocol["constraints"].get("minimum_start_upright_z",.98):
                raise ValueError("Robot is tilted at the initialized start pose")
        if protocol["rules"].get("initial_target_and_bin_hidden"):
            report["initial_visibility_pixels"]=env.initial_visibility()
            if any(n for camera in report["initial_visibility_pixels"].values() for n in camera.values()):
                raise ValueError("Target or bin is visible at the initialized robot pose")
        if spec["dimension"]!=env.robot.action_dim:raise ValueError("Native action schema differs from the robot")
        interrupt_request=[]
        def interrupted(signum,frame):
            # Kit can swallow exceptions raised inside its Python callbacks.
            # Defer the exception to the outer episode loop so cleanup runs.
            interrupt_request.append(signum)
        for signum in [signal.SIGINT,signal.SIGTERM]:
            old_signal_handlers[signum]=signal.signal(signum,interrupted)
        save(out/"action_spec.json",{k:v.tolist() if hasattr(v,"tolist") else v for k,v in spec.items()})
        # Video is ready before starting policy setup, including a zero-action
        # timeout during model loading. Fragmented MP4 survives a hard watchdog stop.
        video=imageio.get_writer(out/"episode.mp4",fps=10,codec="libx264",
            output_params=['-movflags','frag_keyframe+empty_moov+default_base_moof'])
        log=(out/"steps.jsonl").open("w",buffering=1)
        (out/"rgb").mkdir()
        initial=env.render(observation,"SMOKE / HOLD" if args.smoke else "START")
        Image.fromarray(initial).save(out/"initial.png");video.append_data(initial)
        report.update(status="initializing_policy",action_dimension=spec["dimension"],
                      proprio_dimension=len(observation["proprio"]))
        if wall_seconds is not None:
            budget=WallClockBudget(wall_seconds)
            env.wall_clock_started=budget.start()
            report.update(wall_clock_started_monotonic=budget.started,
                wall_clock_started_unix=time.time(),wall_deadline_monotonic=budget.started+wall_seconds,
                wall_time_s=0.)
        save(out/'result.json',report)
        if args.policy:
            module,name=args.policy.rsplit(":",1)
            config=read(args.policy_config) if args.policy_config else {}
            config.setdefault('output',str(out/'policy'))
            if module.endswith(".py"):
                path=Path(module).resolve();sys.path.insert(0,str(path.parent))
                module_spec=importlib.util.spec_from_file_location("benchmark_user_policy",path)
                imported=importlib.util.module_from_spec(module_spec)
                sys.modules[module_spec.name]=imported
                module_spec.loader.exec_module(imported)
            else:
                sys.path.insert(0,str(Path.cwd()))
                imported=importlib.import_module(module)
            policy=getattr(imported,name)(config)
            policy.reset(observation,spec)
        report.update(status="running",action_dimension=spec["dimension"],proprio_dimension=len(observation["proprio"]))
        drifts={key:0. for key in ["base","target","bin"]}
        save(out/"result.json",report)
        while True:
            if interrupt_request or (out/'STOP').exists():
                raise KeyboardInterrupt('Episode interrupted by operator')
            if budget:budget.check()
            tick=time.monotonic()
            decision={"action":spec["hold_action"],"stop":False} if args.smoke else policy.act(observation)
            latency_ms=1000*(time.monotonic()-tick)
            if budget:budget.check()  # Never apply an inference result received after the deadline.
            with budget.finish_native_step() if budget else nullcontext():
                observation,done,info=env.step(decision["action"],stop=decision.get("stop",False))
            if done and budget:budget.cancel()  # Final artifact flushing is outside task time.
            elif budget:budget.check()
            if args.smoke:
                for key,saved in [("base","robot"),("target","target"),("bin","bin")]:
                    drifts[key]=max(drifts[key],float(np.linalg.norm(np.asarray(info[key+"_position"])-
                                                                  env.episode[saved+"_pose"][0])))
            log.write(json.dumps(dict(step=env.steps,action=np.asarray(decision["action"]).tolist(),
                                     policy_ms=latency_ms,phase=decision.get("phase","POLICY"),
                                     action_source=decision.get("action_source",args.policy or "hold"),**info))+"\n")
            if env.steps%3==0 or done:
                label="SMOKE / HOLD" if args.smoke else decision.get("phase","POLICY")
                if done:label='SUCCESS' if info['success'] else label+' | STOP'
                rendered=env.render(observation,label)
                with budget.finish_artifact_write() if budget and not done else nullcontext():
                    video.append_data(rendered)
                if done:Image.fromarray(rendered).save(out/'final.png')
            if env.steps==1 or env.steps%30==0 or done:
                np.savez_compressed(out/"rgb"/f"{env.steps:06d}.npz",**observation["rgb"],
                                    head_depth=observation["head_depth"],proprio=observation["proprio"],
                                    relative_odometry=observation["relative_odometry"])
                report.update(info,steps=env.steps,phase=decision.get('phase','POLICY'));save(out/"result.json",report)
            if done:
                validate_observation(observation,spec)
                if args.smoke:
                    report["maximum_hold_drift_m"]=drifts
                    if max(drifts.values())>.05:raise ValueError("More than 5 cm drift during the hold test")
                    report["hold_layout_check"]=env.hold_layout_check()
                    # OnTop is a recomputed semantic/contact predicate. Keep it
                    # visible in the log without conflating it with loading,
                    # pose restoration, sensor/action validity or hold drift.
                    report['support_predicate_is_diagnostic']=True
                    if not report["hold_layout_check"]["bin_on_floor"]:raise ValueError("Bin floor placement failed")
                report.update(info,status="finished",steps=env.steps,interface_test_passed=True)
                if args.smoke:report["load_test_passed"]=True
                break
    except WallClockExpired:
        if budget:budget.cancel()
        elapsed=budget.elapsed()
        report.update(status='finished',success=False,done=True,reason='wall_clock_timeout',
            completion_mode=protocol['completion_mode'],wall_time_s=elapsed,
            timeout_observed_wall_s=elapsed,phase=getattr(policy,'stage','POLICY INIT'),
            sim_time_s=env.steps*env.dt,steps=env.steps,interface_test_passed=True)
        if video is not None and observation is not None:
            try:
                rendered=env.render(observation,report['phase']+' | WALL CLOCK TIMEOUT')
                Image.fromarray(rendered).save(out/'final.png');video.append_data(rendered)
            except Exception:
                report['artifact_errors']=[dict(stage='timeout_video_tail',error=traceback.format_exc())]
        if log is not None:
            log.write(json.dumps(dict(event='wall_clock_timeout',phase=report['phase'],
                wall_time_s=elapsed,sim_time_s=report['sim_time_s'],step=env.steps))+'\n')
    except KeyboardInterrupt as exc:
        report.update(status="interrupted",success=False,reason="operator_interrupted",error=str(exc))
    except Exception:
        report.update(status="error",error=traceback.format_exc(),interface_test_passed=False,load_test_passed=False)
        traceback.print_exc()
        if observation is not None and not (out/"initial.png").exists():
            for key,rgb in observation["rgb"].items():
                Image.fromarray(rgb).save(out/f"invalid_initial_{key}.png")
    finally:
        if budget:
            budget.cancel()
            if report.get('wall_time_s') is None or report.get('status') in ('error','interrupted'):
                report['wall_time_s']=budget.elapsed()
        if policy is not None:report['phase']=getattr(policy,'stage','POLICY')
        if env is not None and info:
            report.update({k:v for k,v in info.items() if k not in ('success','done','reason','wall_time_s')},steps=env.steps)
        for name,artifact in [('video',video),('step_log',log)]:
            if artifact is not None:
                try:artifact.close()
                except Exception:
                    report.setdefault('artifact_errors',[]).append(dict(stage=name+'_close',error=traceback.format_exc()))
        save(out/"result.json",report)
        if policy is not None and hasattr(policy,"close"):policy.close()
        for signum,handler in old_signal_handlers.items():signal.signal(signum,handler)
    return env,report


def default_task_root():
    """Locally reconstructed public episodes live outside the source tree."""
    return ROOT/'local/tasks'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=["list","run","smoke-all","smoke-scene"])
    parser.add_argument("--root",default=str(default_task_root()))
    parser.add_argument("--episode",help="Episode ID or episode directory")
    parser.add_argument("--episodes",nargs="+",help="Selected episode IDs for smoke-scene")
    parser.add_argument("--scene",help="Scene to load for smoke-scene")
    parser.add_argument("--output")
    parser.add_argument('--track',type=normalize_track,choices=['easy','hard'],default='easy',metavar='{V1,V2}',
                        help='V1: grasp/lift/hold 2 simulation seconds in 600 wall seconds; V2: dispose in 1000 wall seconds; easy/hard aliases remain accepted')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke",action="store_true",help="Two seconds of controller hold; not a task-solving policy")
    mode.add_argument("--policy",help="Python module:Class or /absolute/path/agent.py:Class")
    parser.add_argument("--policy-config",help="JSON configuration passed to the policy constructor")
    parser.add_argument("--max-seconds",type=float,default=600.)
    parser.add_argument("--max-wall-seconds",type=float,
                        help="Whole policy episode wall-clock limit; replaces the simulation-time limit")
    args=parser.parse_args()
    episodes=find_episodes(args.root)
    if args.episodes:
        if args.command!="smoke-scene":parser.error("--episodes is only used with smoke-scene")
        missing=set(args.episodes)-set(episodes)
        if missing:parser.error("Episode IDs not found: "+", ".join(sorted(missing)))
        episodes={key:episodes[key] for key in args.episodes}
    if args.command=="list":
        for episode_id in episodes:print(episode_id)
        print(f"{len(episodes)} saved tasks")
        return
    if args.command.startswith("smoke-"):
        if not args.output:parser.error("Smoke batch requires --output")
        from fetch_dispose_batch import run_all, run_scene
        return run_all(args,episodes) if args.command=="smoke-all" else run_scene(args,episodes)
    if not args.episode or not args.output or not (args.smoke or args.policy):
        parser.error("run needs --episode, --output and either --smoke or --policy")
    episode=Path(args.episode).resolve()
    if not (episode/"episode.json").is_file():episode=episodes.get(args.episode)
    if episode is None:parser.error("Episode not found; use list to see saved tasks")
    if not 0<args.max_seconds<=600:parser.error("--max-seconds must be in (0,600]")
    if args.max_wall_seconds is not None and (not __import__('math').isfinite(args.max_wall_seconds) or args.max_wall_seconds<=0):
        parser.error('--max-wall-seconds must be finite and positive')
    env=None
    try:env,report=run_episode(args,episode,args.output)
    finally:close_simulator(env)
    if report["status"]=="error":raise SystemExit(1)


if __name__=="__main__":main()
