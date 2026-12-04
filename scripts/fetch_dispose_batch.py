"""Run the ordinary test entry on every saved episode, grouped by scene."""
import os
from pathlib import Path
import signal
import subprocess
import time
from fetch_dispose_catalog import ROOT, read, save, episode_protocol
from run_fetch_dispose import run_episode, close_simulator
from run_fetch_dispose_generation import free_mib, stop_child


def run_scene(args, episodes):
    if not args.scene:raise ValueError("smoke-scene requires --scene")
    selected={key:path for key,path in episodes.items() if read(path/"episode.json")["scene"]==args.scene}
    if not selected:raise ValueError("No saved episodes in the requested scene")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    args.smoke=True;args.policy=None
    summary=dict(scene=args.scene,status="running",total=len(selected),passed=0,failed=0,episodes=[])
    save(out/"summary.json",summary)
    env=None
    try:
        for episode_id,path in selected.items():
            summary["active_episode"]=episode_id;save(out/"summary.json",summary)
            env,result=run_episode(args,path,out/episode_id,env=env)
            passed=bool(result.get("load_test_passed"))
            summary["episodes"].append(dict(episode_id=episode_id,passed=passed,
                result=str(out/episode_id/"result.json")))
            summary["passed"]+=int(passed);summary["failed"]+=int(not passed)
            save(out/"summary.json",summary)
            print("LOAD_TEST",episode_id,"PASS" if passed else "FAIL",flush=True)
            if env is None:break
        summary["status"]="passed" if summary["passed"]==summary["total"] else "failed"
    finally:
        save(out/"summary.json",summary)
        close_simulator(env)
    if summary["passed"]!=summary["total"]:raise SystemExit(1)


def run_all(args, episodes):
    protocol=episode_protocol(args.root)
    expected={f"{scene}__{category}__{seed}" for scene in protocol["test_scene_candidates"]
              for category in protocol["categories"] for seed in protocol["layout_seeds"]}
    if set(episodes)!=expected:
        raise ValueError(f"Expected exactly {len(expected)} saved episodes; missing={sorted(expected-set(episodes))}, extra={sorted(set(episodes)-expected)}")
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    summary=dict(status="running",total=len(expected),passed=0,failed=0,not_tested=len(expected),scenes=[])
    save(out/"summary.json",summary);save(out/"process.json",{"pid":os.getpid()})
    child=None
    def interrupted(signum,frame):raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM,interrupted)
    try:
        for scene in protocol["test_scene_candidates"]:
            if free_mib()<28000:
                summary["status"]="insufficient_free_gpu_memory";break
            command=["bash",str(ROOT/"scripts/fetch_dispose.sh"),"smoke-scene","--root",str(Path(args.root).resolve()),
                     "--scene",scene,"--output",str(out/scene)]
            row=dict(scene=scene,status="running");summary["scenes"].append(row)
            with (out/(scene+".log")).open("w") as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row["pid"]=child.pid;save(out/"summary.json",summary)
                while child.poll() is None:
                    if free_mib()<6000:
                        row["status"]="own_simulator_stopped_by_memory_guard";stop_child(child);break
                    progress=out/scene/"summary.json"
                    if progress.exists():
                        report=read(progress);row.update(passed=report["passed"],failed=report["failed"],active_episode=report.get("active_episode"))
                        summary["passed"]=sum(s.get("passed",0) for s in summary["scenes"])
                        summary["failed"]=sum(s.get("failed",0) for s in summary["scenes"])
                        summary["not_tested"]=summary["total"]-summary["passed"]-summary["failed"]
                        save(out/"summary.json",summary)
                    time.sleep(3)
                row["returncode"]=child.wait()
            progress=out/scene/"summary.json"
            if progress.exists():
                report=read(progress);row.update(passed=report["passed"],failed=report["failed"])
            if row["status"]=="running":
                row["status"]="passed" if (row["returncode"]==0 and progress.exists()
                    and report.get("passed")==report.get("total") and report.get("failed")==0) else "failed"
            summary["passed"]=sum(s.get("passed",0) for s in summary["scenes"])
            summary["failed"]=sum(s.get("failed",0) for s in summary["scenes"])
            summary["not_tested"]=summary["total"]-summary["passed"]-summary["failed"]
            save(out/"summary.json",summary)
        if summary["status"]=="running":summary["status"]="passed" if summary["passed"]==len(expected) else "incomplete"
    except KeyboardInterrupt:
        summary["status"]="interrupted"
        raise
    finally:
        if child is not None:stop_child(child)
        save(out/"summary.json",summary)
    if summary["passed"]!=len(expected):raise SystemExit(1)
