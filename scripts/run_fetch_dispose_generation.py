"""Serial simulator generation with a guard that stops only this runner's child."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from fetch_dispose_catalog import ROOT, read, save


def free_mib():
    r=subprocess.run(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],check=True,capture_output=True,text=True)
    return int(r.stdout.strip().splitlines()[0])


def stop_child(child):
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:child.wait(timeout=15)
        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True)
    p.add_argument("--config",default=str(ROOT/"configs/fetch_dispose_v0.json"))
    p.add_argument("--scenes",nargs="+")
    p.add_argument("--attempts",type=int,default=40)
    p.add_argument("--resume",action="store_true",help="Continue from already saved episodes")
    p.add_argument("--minimum-free-mib",type=int,default=6000)
    p.add_argument("--startup-free-mib",type=int,default=28000)
    args=p.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=args.resume)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    signal.signal(signal.SIGTERM, interrupted)
    protocol=read(args.config)
    save(out/"protocol.json",protocol)
    scenes=args.scenes or protocol["test_scene_candidates"]
    status={"status":"running","runs":[],"robot_tested":0};child=None
    save(out/"process.json",{"pid":os.getpid(),"scenes":scenes})
    try:
        for scene in scenes:
            previous=out/scene/"summary.json"
            if args.resume and previous.exists():
                report=read(previous)
                if report["status"]=="candidate_generation_complete" and len(report["candidates"])==len(protocol["categories"])*len(protocol["layout_seeds"]):
                    status["runs"].append(dict(scene=scene,status="finished",candidates=len(report["candidates"]),
                                               failed_slots=len(report["failed_slots"])))
                    save(out/"summary.json",status)
                    continue
            if free_mib()<args.startup_free_mib:
                status.update(status="insufficient_free_gpu_memory",free_mib=free_mib());break
            command=["bash",str(ROOT/"scripts/behavior6_python.sh"),str(ROOT/"scripts/generate_fetch_dispose.py"),
                     "--scene",scene,"--output",str(out/scene),"--attempts",str(args.attempts),"--config",str(Path(args.config).resolve())]
            if args.resume and (out/scene).exists():command.append("--resume")
            child_env=os.environ.copy()
            child_env.update(OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
            row={"scene":scene,"command":command,"status":"running"};status["runs"].append(row)
            mode="a" if args.resume else "w"
            with (out/(scene+".log")).open(mode) as log, (out/(scene+".memory.jsonl")).open(mode,buffering=1) as mem:
                child=subprocess.Popen(command,cwd=ROOT,env=child_env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row["pid"]=child.pid;save(out/"summary.json",status)
                while child.poll() is None:
                    free=free_mib();mem.write(json.dumps({"time":time.time(),"free_mib":free})+"\n")
                    if free<args.minimum_free_mib:
                        row["status"]="own_simulator_stopped_by_memory_guard";stop_child(child);break
                    time.sleep(3)
                row.update(returncode=child.wait())
                if row["status"]=="running":row["status"]="finished" if row["returncode"]==0 else "failed"
            path=out/scene/"summary.json"
            if path.exists():
                report=read(path);row.update(candidates=len(report["candidates"]),failed_slots=len(report["failed_slots"]))
                if report["status"]=="error":row["status"]="failed"
            save(out/"summary.json",status)
        if status["status"]=="running":status["status"]="generation_runs_finished"
    except KeyboardInterrupt:
        status["status"]="interrupted"
        raise
    finally:
        if child is not None:stop_child(child)
        save(out/"summary.json",status)


if __name__=="__main__":main()
