"""Fixed 100-episode baseline, plus separate evaluator-only checks of 600 layouts."""
import argparse
from collections import Counter
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace
from fetch_dispose_catalog import ROOT,read,save
from fetch_dispose_tracks import track_name


def finalize_interrupted_results(out,scene,reason='worker_interrupted'):
    """Keep attempted records terminal without rerunning or changing successes."""
    changed=0
    for path in (Path(out)/'results'/scene).glob('*/result.json'):
        row=read(path)
        if row.get('status') in ('finished','error','interrupted'):continue
        backup=path.with_name('result.before_interruption.json')
        if not backup.exists():shutil.copy2(path,backup)
        row.update(interruption_stage=row.get('status'),status='interrupted',success=False,
                   done=True,reason=reason,interrupted_wall_unix=time.time())
        save(path,row);changed+=1
    return changed


def summarize(out,manifest):
    from score_fetch_dispose import summarize as score_results
    selected=set(manifest['baseline_episode_ids']);rows={}
    for path in (out/'results').glob('*/*/result.json'):
        row=read(path)
        if row['episode_id'] in selected:rows[row['episode_id']]=row
    terminal={k:v for k,v in rows.items() if v['status'] in ('finished','error')}
    interrupted={k:v for k,v in rows.items() if v['status']=='interrupted'}
    tasks=[dict(episode_id=k,scene=k.rsplit('__',2)[0],category=k.rsplit('__',2)[1]) for k in sorted(selected)]
    protocol=read(out/'protocol.json') if (out/'protocol.json').exists() else read(Path(manifest['episode_root'])/'protocol.json')
    score=score_results(dict(protocol=protocol,episodes=tasks),list(terminal.values())+list(interrupted.values()))
    successes=sum(bool(r.get('success')) for r in terminal.values())
    checks=[read(p) for p in (out/'feasibility').glob('*/*.json')]
    reference=manifest.get('existing_generation_screen')
    generation_checks=[read(p) for p in Path(reference).glob('*/*/feasibility.json')] if reference else []
    report=dict(track=manifest.get('track',protocol.get('track')),
        completion_mode=protocol.get('completion_mode'),
        timing_mode=protocol.get('timing_mode','simulation'),
        max_wall_seconds=protocol['constraints'].get('max_wall_seconds'),
        selected_episodes=len(selected),attempted=len(rows),completed=len(terminal),
        interrupted=len(interrupted),excluded_interrupted_episode_ids=sorted(interrupted),
        successes=successes,failures=sum(not r.get('success',False) for r in terminal.values()),
        runtime_errors=sum(r['status']=='error' for r in terminal.values()),
        remaining=len(selected)-len(terminal),success_rate_completed=successes/len(terminal) if terminal else None,
        success_rate_100=successes/len(selected) if len(terminal)==len(selected) else None,
        run_scope='initial fixed subset; not the full 600-episode leaderboard',
        final_score=score if len(terminal)==len(selected) else None,
        failure_phases=dict(Counter(r.get('phase','unknown') for r in terminal.values() if not r.get('success'))),
        generation_feasibility_reference=dict(directory=reference,checked=len(generation_checks),
            screening_passed=sum(r.get('status')=='screening_passed' for r in generation_checks),
            needs_review=sum(r.get('status')!='screening_passed' for r in generation_checks),
            scope='Existing generation-time necessary-condition screens; not repeated in this baseline run'),
        feasibility=dict(checked=len(checks),screening_passed=sum(r.get('status')=='screening_passed' for r in checks),
                         needs_review=sum(r.get('status')=='needs_review' for r in checks),
                         errors=sum(r.get('status')=='error' for r in checks),
                         issue_counts=dict(Counter(issue for r in checks for issue in r.get('issues',[]))),
                         physical_task_success_proven=sum(bool(r.get('success')) for r in terminal.values())))
    report['track_name']=track_name(report['track']) if report['track'] else None
    for field in ['scene','category']:
        group={}
        for key in selected:
            parts=key.rsplit('__',2);value=parts[0 if field=='scene' else 1]
            g=group.setdefault(value,dict(selected=0,completed=0,successes=0));g['selected']+=1
            if key in terminal:g['completed']+=1;g['successes']+=int(bool(terminal[key].get('success')))
        report['per_'+field]=group
    save(out/'summary.json',report)
    rate='等待 100 项完成' if report['success_rate_100'] is None else f"{100*report['success_rate_100']:.1f}%"
    selection_categories=sorted({key.rsplit('__',2)[1] for key in selected})
    selection_seeds=sorted({key.rsplit('__',1)[1] for key in selected})
    track_label=f" [{report['track_name']}]" if report['track_name'] else ''
    text=(f"Find2Act-Bench{track_label} 初始基线：{len(report['per_scene'])} 场景、{len(selection_categories)} 类物品、{len(selected)} 个固定任务；种子 {', '.join(selection_seeds)}\n"
          +(f"每项统一 {report['max_wall_seconds']:g} 秒真实墙钟时间；无阶段时间限制。\n" if report['timing_mode']=='wall_clock' else '')+
          f"已完成 {report['completed']}/100；成功 {successes}；失败 {report['failures']}；运行报错 {report['runtime_errors']}；中断另列 {len(interrupted)}。\n"
          f"100 项最终成功率：{rate}。\n"
          f"本轮额外必要条件筛查：{len(checks)} 项；通过 {report['feasibility']['screening_passed']}；"
          f"需检查 {report['feasibility']['needs_review']}；报错 {report['feasibility']['errors']}。\n"
          +(f"引用既有生成布局筛查：{len(generation_checks)}/600；通过 {report['generation_feasibility_reference']['screening_passed']}；"
            f"需检查 {report['generation_feasibility_reference']['needs_review']}；目录 {reference}。\n" if reference else '')+
          "筛查通过不是物理完成证明；策略失败也不证明任务不可完成。\n"
          "成功和失败均保留，每项一次，不按结果筛选任务。此为初始 100 项子集结果，不是完整 600 项榜单成绩。\n")
    temporary=out/f'summary.txt.tmp.{os.getpid()}';temporary.write_text(text);temporary.replace(out/'summary.txt')
    return report


def worker(args,manifest):
    from fetch_dispose_env import FetchDisposeEnv
    from check_fetch_dispose_feasibility import check_episode
    from run_fetch_dispose import run_episode,close_simulator
    out=Path(args.output);root=Path(manifest['episode_root']);env=None
    progress=out/'workers'/f'{args.scene}.json'
    try:
        ids=[x for x in manifest['feasibility_episode_ids'] if x.rsplit('__',2)[0]==args.scene]
        for key in ids:
            if (out/'STOP').exists():return
            path=out/'feasibility'/args.scene/(key+'.json')
            if path.exists():continue
            save(progress,dict(status='screening',episode_id=key,started_wall_s=time.time()))
            try:
                episode=root/args.scene/key
                if env is None:env=FetchDisposeEnv(episode)
                else:env.reset(episode)
                recipe=read(Path(manifest['reference_recipe_root'])/args.scene/key/'episode.json')
                result=check_episode(env,recipe)
                save(path,result)
            except Exception:
                result=dict(episode_id=key,status='error',task_success_proven=False,error=traceback.format_exc())
                traceback.print_exc()
                save(path,result)
        for key in manifest['baseline_episode_ids']:
            if key.rsplit('__',2)[0]!=args.scene:continue
            directory=out/'results'/args.scene/key
            if (directory/'result.json').exists():
                # A previous worker may have stopped during scene loading,
                # before run_episode installed its interruption handler.
                finalize_interrupted_results(out,args.scene)
                continue  # Never pick the best of reruns.
            if (out/'STOP').exists():break
            save(progress,dict(status='baseline',episode_id=key,started_wall_s=time.time()))
            run_args=SimpleNamespace(smoke=False,policy=str(ROOT/'scripts/fetch_dispose_ukgnav_pi05.py')+':Policy',
                policy_config=str(out/'baseline_config.json'),max_seconds=600.,
                max_wall_seconds=manifest.get('max_wall_seconds'),track=manifest.get('track'))
            env,result=run_episode(run_args,root/args.scene/key,directory,env)
        save(progress,dict(status='stopped' if (out/'STOP').exists() else 'finished',finished_wall_s=time.time()))
    except BaseException:
        save(progress,dict(status='worker_error',error=traceback.format_exc(),finished_wall_s=time.time()))
        raise
    finally:close_simulator(env)


def stop_owned_services(out):
    """After a killed worker, stop only children carrying this run's unique marker."""
    marker=f'B1K_RUN_DIRECTORY={out}'.encode()
    owned=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name)==os.getpid():continue
        try:
            if marker in (proc/'environ').read_bytes().split(b'\0'):owned.append(int(proc.name))
        except (OSError,PermissionError):pass
    for sig in [signal.SIGTERM,signal.SIGKILL]:
        for pid in owned:
            try:os.kill(pid,sig)
            except ProcessLookupError:pass
        if sig==signal.SIGTERM:time.sleep(1)


def expired_episode(out,scene):
    for path in (out/'results'/scene).glob('*/result.json'):
        row=read(path)
        if row.get('status') in ('finished','error','interrupted'):continue
        deadline=row.get('wall_deadline_monotonic')
        if deadline is not None and time.monotonic()>deadline+10.:
            return path,row
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True)
    selection=p.add_mutually_exclusive_group()
    selection.add_argument('--scene',help='Internal single-scene worker; use --scenes for supervised runs')
    selection.add_argument('--scenes',nargs='+',help='Run only these scenes, in this order; fixed episode IDs are unchanged')
    p.add_argument('--min-free-mib',type=int,default=28000,help='Free GPU memory required before starting a scene (default: 28000 MiB)')
    p.add_argument('--runtime-min-free-mib',type=int,default=6000,help='Interrupt this run below this free GPU memory; 0 disables this engineering guard (default: 6000 MiB)')
    p.add_argument('--summarize',action='store_true')
    args=p.parse_args();out=Path(args.output).resolve();manifest=read(out/'manifest.json')
    if args.summarize:print(summarize(out,manifest));return
    if args.scene:return worker(args,manifest)
    if args.min_free_mib<0 or args.runtime_min_free_mib<0:p.error('GPU memory thresholds must be nonnegative')
    if args.scenes and any(scene not in manifest['scene_order'] for scene in args.scenes):
        p.error('--scenes must contain scenes from the fixed manifest')
    from run_fetch_dispose_generation import free_mib,stop_child
    child=None;stopping=False;scene=None;interruption_reason='worker_interrupted'
    def request_stop(*unused):
        nonlocal stopping,interruption_reason
        stopping=True;interruption_reason='operator_interrupted'
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    save(out/'process.json',dict(pid=os.getpid(),status='running',started_wall_s=time.time()))
    try:
        scenes=list(args.scenes or manifest['scene_order']);index=0
        while index<len(scenes):
            scene=scenes[index]
            if stopping or (out/'STOP').exists():break
            scene_ids=[key for key in manifest['baseline_episode_ids'] if key.rsplit('__',2)[0]==scene]
            if all((out/'results'/scene/key/'result.json').exists() and
                   read(out/'results'/scene/key/'result.json').get('status') in ('finished','error','interrupted')
                   for key in scene_ids):
                index+=1;continue
            while free_mib()<args.min_free_mib:
                save(out/'process.json',dict(pid=os.getpid(),status='waiting_for_free_gpu_memory',scene=scene))
                if stopping or (out/'STOP').exists():break
                time.sleep(10)
            if stopping or (out/'STOP').exists():break
            command=['bash',str(ROOT/'scripts/behavior6_python.sh'),str(Path(__file__).resolve()),
                     '--output',str(out),'--scene',scene]
            env=os.environ.copy();env.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
                                             B1K_RUN_DIRECTORY=str(out))
            forced_timeout=False;last_summary=0.;completed_at=None;cleanup_stopped=False
            with (out/'workers'/f'{scene}.log').open('a') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                save(out/'process.json',dict(pid=os.getpid(),status='running',scene=scene,child_pid=child.pid))
                while child.poll() is None:
                    if time.monotonic()-last_summary>=10:
                        summarize(out,manifest);last_summary=time.monotonic()
                        if args.runtime_min_free_mib and free_mib()<args.runtime_min_free_mib:
                            stopping=True;interruption_reason='resource_interrupted'
                    if stopping or (out/'STOP').exists():
                        if not stopping:interruption_reason='operator_interrupted'
                        stop_child(child);stop_owned_services(out);stopping=True;break
                    expired=expired_episode(out,scene)
                    if expired is not None:
                        path,row=expired
                        # The in-process alarm normally flushes the video itself.
                        # This fallback handles an uninterruptible native call.
                        stop_child(child);stop_owned_services(out)
                        latest=read(path)
                        valid_success=(latest.get('status')=='finished' and latest.get('success') and
                            latest.get('wall_time_s',float('inf'))<=row['wall_time_limit_s'])
                        if not valid_success and latest.get('reason')!='wall_clock_timeout':
                            latest.update(status='finished',success=False,done=True,reason='wall_clock_timeout',
                                completion_mode=read(out/'protocol.json')['completion_mode'],
                                wall_time_s=time.monotonic()-row['wall_clock_started_monotonic'],
                                watchdog_forced_stop=True)
                            save(path,latest)
                        forced_timeout=True;break
                    # The worker saves all episode results before entering Kit
                    # cleanup. Bound that cleanup wait without imposing a stage
                    # limit on any live policy episode or rerunning completed IDs.
                    state_path=out/'workers'/f'{scene}.json'
                    if state_path.exists() and read(state_path).get('status')=='finished':
                        if completed_at is None:completed_at=time.monotonic()
                        if time.monotonic()-completed_at>60:
                            scene_ids=[key for key in manifest['baseline_episode_ids'] if key.rsplit('__',2)[0]==scene]
                            complete=all((out/'results'/scene/key/'result.json').exists() and
                                read(out/'results'/scene/key/'result.json').get('status') in ('finished','error','interrupted') for key in scene_ids)
                            if complete:
                                stop_child(child);stop_owned_services(out);cleanup_stopped=True
                                save(out/'workers'/f'{scene}.cleanup.json',dict(
                                    status='terminated_after_completed_results',reason='Simulator cleanup exceeded 60 seconds',
                                    completed_episode_ids=scene_ids))
                                break
                    time.sleep(1)
                code=child.wait()
            if stopping or (out/'STOP').exists():break
            if forced_timeout:
                # Reopen this scene only to run the remaining unattempted IDs.
                # The timed-out episode is terminal and is never retried.
                summarize(out,manifest);continue
            state_path=out/'workers'/f'{scene}.json'
            state=read(state_path) if state_path.exists() else dict(status='missing_worker_progress')
            scene_ids=[x for x in manifest['baseline_episode_ids'] if x.rsplit('__',2)[0]==scene]
            complete=all((out/'results'/scene/key/'result.json').exists() and
                read(out/'results'/scene/key/'result.json')['status'] in ('finished','error','interrupted') for key in scene_ids)
            if (code!=0 and not cleanup_stopped) or state.get('status')!='finished' or not complete:
                # A simulator-level crash leaves unattempted items visible as
                # missing. Keep attempted records terminal and move to the next
                # scene without retrying this scene or fabricating missing results.
                stop_owned_services(out)
                interrupted=finalize_interrupted_results(out,scene,'worker_error')
                save(out/'workers'/f'{scene}.worker_error.json',dict(
                    status='worker_error',scene=scene,returncode=code,detail=state,
                    finalized_interrupted_results=interrupted,finished_wall_s=time.time(),
                    pending_episode_ids=[key for key in scene_ids if not
                        (out/'results'/scene/key/'result.json').exists()]))
                save(out/'process.json',dict(pid=os.getpid(),status='worker_error',scene=scene,returncode=code,
                                           detail=state))
                summarize(out,manifest)
            index+=1
        report=summarize(out,manifest)
        status='finished' if report['completed']==100 else 'stopped' if stopping or (out/'STOP').exists() else 'incomplete'
        save(out/'process.json',dict(pid=os.getpid(),status=status,finished_wall_s=time.time()))
    finally:
        if child is not None and child.poll() is None:stop_child(child)
        if child is not None and scene is not None:
            if finalize_interrupted_results(out,scene,interruption_reason):summarize(out,manifest)


if __name__=='__main__':main()
