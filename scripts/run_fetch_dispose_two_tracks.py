"""Find2Act-Bench (F2A-Bench): run V1 Search & Grasp by default; V2 Search & Dispose is opt-in."""
import argparse
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from fetch_dispose_catalog import ROOT, read, save
from fetch_dispose_tracks import normalize_track, track_name
from run_fetch_dispose_initial_baseline import (expired_episode, finalize_interrupted_results,
    stop_owned_services, summarize)
from run_fetch_dispose_generation import stop_child


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    run=ROOT/'benchmark_runs/fd600-diverse10-20261201'
    parser.add_argument('--v1-output','--easy-output',dest='easy_output',
                        default=str(run/'baseline_easy600_initial100_20261204'))
    parser.add_argument('--v2-output','--hard-output',dest='hard_output',
                        default=str(run/'baseline_hard1000_initial100_20261204'))
    parser.add_argument('--tracks',nargs='+',choices=['V1','V2','easy','hard'],default=['V1'],
                        help='Tracks to run, in this order (default: V1 only; V2 requires explicit selection). easy/hard are legacy aliases.')
    parser.add_argument('--episodes',nargs='+',help='Run only these IDs from the fixed selection, in this order')
    parser.add_argument('--dry-run',action='store_true',help='Print pending commands without starting simulation')
    args=parser.parse_args()
    outputs={'easy':Path(args.easy_output).resolve(),'hard':Path(args.hard_output).resolve()}
    outputs={track:outputs[track] for track in dict.fromkeys(normalize_track(t) for t in args.tracks)}
    manifests={track:read(out/'manifest.json') for track,out in outputs.items()}
    ids=next(iter(manifests.values()))['baseline_episode_ids']
    if any(ids!=manifest['baseline_episode_ids'] for manifest in manifests.values()):
        parser.error('The two manifests must use the same fixed episode selection')
    if args.episodes and set(args.episodes)-set(ids):
        parser.error('--episodes must contain IDs from the fixed selection')
    ids=args.episodes or ids
    child=None;stopping=False;active_out=active_scene=None

    def request_stop(signum,unused):
        nonlocal stopping
        stopping=True
        if child is not None and child.poll() is None:
            try:os.killpg(child.pid,signum)
            except ProcessLookupError:pass

    if not args.dry_run:
        signal.signal(signal.SIGTERM,request_stop)
        signal.signal(signal.SIGINT,request_stop)
    try:
        for key in ids:
            if stopping:break
            scene=key.rsplit('__',2)[0]
            for track,out in outputs.items():
                if stopping or (out/'STOP').exists():
                    stopping=True;break
                directory=out/'results'/scene/key
                if (directory/'result.json').exists():
                    if not args.dry_run:finalize_interrupted_results(out,scene)
                    continue  # Preserve every existing attempt, including interrupted loads.
                manifest=manifests[track]
                command=['bash',str(ROOT/'scripts/behavior6_python.sh'),str(ROOT/'scripts/run_fetch_dispose.py'),
                    'run','--root',manifest['episode_root'],'--episode',key,'--output',str(directory),
                    '--policy',str(ROOT/'scripts/fetch_dispose_ukgnav_pi05.py')+':Policy',
                    '--policy-config',str(out/'baseline_config.json'),'--track',track_name(track),
                    '--max-wall-seconds',str(manifest['max_wall_seconds'])]
                print(shlex.join(command),flush=True)
                if args.dry_run:continue
                environment=os.environ.copy()
                environment.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
                                   B1K_RUN_DIRECTORY=str(out))
                with (out/'workers'/f'{key}.log').open('a') as log:
                    child=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,
                                           stderr=subprocess.STDOUT,start_new_session=True)
                    active_out=out;active_scene=scene
                    save(out/'process.json',dict(pid=os.getpid(),status='running',track=track,track_name=track_name(track),
                        episode_id=key,child_pid=child.pid,started_wall_s=time.time()))
                    completed_at=None
                    while child.poll() is None:
                        if stopping or (out/'STOP').exists():
                            stopping=True
                            stop_child(child);stop_owned_services(out);break
                        expired=expired_episode(out,scene)
                        if expired is not None:
                            path,row=expired
                            stop_child(child);stop_owned_services(out)
                            latest=read(path)
                            terminal_success=latest.get('status')=='finished' and latest.get('success')
                            if not terminal_success and latest.get('reason')!='wall_clock_timeout':
                                latest.update(status='finished',success=False,done=True,reason='wall_clock_timeout',
                                    completion_mode=read(out/'protocol.json')['completion_mode'],
                                    wall_time_s=time.monotonic()-row['wall_clock_started_monotonic'],
                                    watchdog_forced_stop=True)
                                save(path,latest)
                            break
                        result_path=directory/'result.json'
                        if result_path.exists() and read(result_path).get('status') in ('finished','error','interrupted'):
                            if completed_at is None:completed_at=time.monotonic()
                            if time.monotonic()-completed_at>60:
                                # Results are final; this only bounds simulator shutdown.
                                stop_child(child);stop_owned_services(out);break
                        time.sleep(1)
                    code=child.wait()
                finalize_interrupted_results(out,scene,'operator_interrupted' if stopping else 'worker_error')
                child=None
                report=summarize(out,manifest)
                print(f"{track_name(track)}: completed={report['completed']}/100, successes={report['successes']}, exit={code}",flush=True)
    finally:
        if not args.dry_run:
            if child is not None and child.poll() is None:
                stop_child(child);stop_owned_services(active_out)
            if active_out is not None:
                finalize_interrupted_results(active_out,active_scene,
                    'operator_interrupted' if stopping else 'worker_error')
            for track,out in outputs.items():
                report=summarize(out,manifests[track])
                status='finished' if report['completed']==100 else 'stopped' if stopping else 'incomplete'
                save(out/'process.json',dict(pid=os.getpid(),status=status,track=track,track_name=track_name(track),finished_wall_s=time.time()))


if __name__=='__main__':main()
