"""Evaluate one submitted policy, reusing each scene across its fixed episodes."""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import time
from fetch_dispose_catalog import ROOT, read, save, episode_protocol
from run_fetch_dispose import find_episodes, run_episode, close_simulator
from run_fetch_dispose_generation import free_mib, stop_child
from fetch_dispose_tracks import protocol_for_track, normalize_track, track_name


def worker(args,episodes):
    out=Path(args.output)/args.scene;out.mkdir(parents=True,exist_ok=False)
    selected={k:p for k,p in episodes.items() if read(p/"episode.json")["scene"]==args.scene}
    report=dict(scene=args.scene,status="running",total=len(selected),completed=0,errors=0,successes=0)
    env=None;args.smoke=False
    try:
        for key,path in selected.items():
            report["active_episode"]=key;save(out/"summary.json",report)
            env,result=run_episode(args,path,out/key,env=env)
            report["completed"]+=1;report["errors"]+=int(result["status"]=="error")
            report["successes"]+=int(bool(result["success"]))
            save(out/"summary.json",report)
            if env is None:break
        report["status"]="finished" if report["completed"]==report["total"] else "incomplete"
    finally:
        save(out/"summary.json",report);close_simulator(env)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True);p.add_argument("--output",required=True)
    p.add_argument("--policy",required=True);p.add_argument("--policy-config")
    p.add_argument("--scene");p.add_argument("--max-seconds",type=float,default=600.)
    p.add_argument('--track',type=normalize_track,choices=['easy','hard'],default='easy',metavar='{V1,V2}')
    p.add_argument('--startup-free-mib',type=int,default=28000,
                   help='Adjustable free-GPU-memory startup budget in MiB; not an official hardware requirement')
    p.add_argument('--minimum-free-mib',type=int,default=6000,
                   help='Stop only this runner\'s worker below this free-GPU-memory budget in MiB')
    args=p.parse_args();episodes=find_episodes(args.root)
    protocol=protocol_for_track(episode_protocol(args.root),args.track)
    if args.minimum_free_mib<0 or args.startup_free_mib<args.minimum_free_mib:
        p.error('GPU budgets must satisfy startup-free-mib >= minimum-free-mib >= 0')
    if protocol.get('timing_mode')=='wall_clock':
        args.max_wall_seconds=protocol['constraints']['max_wall_seconds']
    elif args.max_seconds!=protocol["constraints"]["max_sim_seconds"]:
        p.error("Official submission runs use the protocol's fixed time limit")
    expected={f"{s}__{c}__{k}" for s in protocol["test_scene_candidates"] for c in protocol["categories"] for k in protocol["layout_seeds"]}
    if set(episodes)!=expected:raise ValueError("Local tasks do not match the complete protocol")
    if args.scene:
        if args.scene not in protocol["test_scene_candidates"]:raise ValueError("Unknown scene")
        return worker(args,episodes)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    summary=dict(status="running",track=args.track,track_name=track_name(args.track),total=len(episodes),scenes=[],
                 engineering_gpu_budget_mib=dict(startup=args.startup_free_mib,minimum=args.minimum_free_mib));child=None
    def interrupted(signum,frame):raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for scene in protocol["test_scene_candidates"]:
            if free_mib()<args.startup_free_mib:
                summary["status"]="insufficient_free_gpu_memory";break
            cmd=["bash",str(ROOT/"scripts/behavior6_python.sh"),str(Path(__file__).resolve()),
                 "--root",str(Path(args.root).resolve()),"--output",str(out),"--scene",scene,
                 "--policy",args.policy,"--max-seconds",str(args.max_seconds),
                 '--track',args.track,
                 '--startup-free-mib',str(args.startup_free_mib),
                 '--minimum-free-mib',str(args.minimum_free_mib)]
            if args.policy_config:cmd.extend(["--policy-config",str(Path(args.policy_config).resolve())])
            row=dict(scene=scene,status="running");summary["scenes"].append(row)
            child_env=os.environ.copy();child_env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
            with (out/(scene+".log")).open("w") as log:
                child=subprocess.Popen(cmd,cwd=Path.cwd(),env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row["pid"]=child.pid;save(out/"summary.json",summary)
                while child.poll() is None:
                    if free_mib()<args.minimum_free_mib:
                        row["status"]="own_simulator_stopped_by_memory_guard";stop_child(child);break
                    time.sleep(3)
                row["returncode"]=child.wait()
            path=out/scene/"summary.json";report=read(path) if path.exists() else {}
            row.update(completed=report.get("completed",0),errors=report.get("errors",0),
                       successes=report.get("successes",0))
            scene_total=sum(read(p/"episode.json")["scene"]==scene for p in episodes.values())
            row["status"]="finished" if (row["returncode"]==0 and report.get("status")=="finished"
                and report.get("total")==scene_total and row["completed"]==scene_total) else "error"
            save(out/"summary.json",summary)
        if summary["status"]=="running":
            summary["status"]="finished" if (len(summary["scenes"])==len(protocol["test_scene_candidates"])
                and all(r["status"]=="finished" for r in summary["scenes"])) else "incomplete"
    except KeyboardInterrupt:
        summary["status"]="interrupted";raise
    finally:
        if child is not None:stop_child(child)
        summary["completed"]=sum(r.get("completed",0) for r in summary["scenes"])
        summary["execution_errors"]=sum(r.get("errors",0) for r in summary["scenes"])
        save(out/"summary.json",summary)
    if summary["status"]!="finished":raise SystemExit(1)


if __name__=="__main__":main()
