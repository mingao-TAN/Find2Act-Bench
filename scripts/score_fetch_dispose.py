"""Score the entire fixed task set; missing/error episodes stay in the denominator."""
import argparse
import math
from pathlib import Path
from fetch_dispose_catalog import read, save
from fetch_dispose_tracks import protocol_for_track, infer_track, normalize_track, track_name
from fetch_dispose_robot_profiles import load_robot_profile


def summarize(recipes, results):
    protocol=recipes["protocol"]
    profile=load_robot_profile(protocol.get('robot_profile','r1pro'))
    reference=load_robot_profile('r1pro')
    tasks={r["episode_id"]:r for r in recipes["episodes"]}
    if len(tasks)!=len(recipes["episodes"]):raise ValueError("Duplicate task IDs")
    indexed={};seen=set();interrupted=set()
    for result in results:
        key=result.get("episode_id")
        if key not in tasks:raise ValueError(f"Unexpected episode: {key}")
        if key in seen:raise ValueError(f"Duplicate result: {key}; one run per episode")
        seen.add(key)
        actual_embodiment=result.get('embodiment_id',reference.profile_id)
        if actual_embodiment!=profile.profile_id:
            raise ValueError(f"Mixed or mismatched robot embodiment: {key}: {actual_embodiment}")
        if result.get('robot_model',reference.model)!=profile.model:
            raise ValueError(f"Robot model differs from the selected profile: {key}")
        if result.get("mode")!="policy":raise ValueError("Load tests are not policy submissions")
        if result.get("benchmark")!=protocol["benchmark"] or result.get("protocol_version")!=protocol["protocol_version"]:
            raise ValueError(f"Protocol mismatch: {key}")
        wall=protocol.get('timing_mode')=='wall_clock'
        if wall and (result.get('timing_mode')!='wall_clock' or
                     result.get('wall_time_limit_s')!=protocol['constraints']['max_wall_seconds']):
            raise ValueError(f'Timing protocol mismatch: {key}')
        if result.get('status')=='interrupted':
            if result.get('success'):raise ValueError(f'Interrupted success record: {key}')
            interrupted.add(key)
            continue  # Preserved attempt, not a completed policy result; denominator stays fixed.
        if result.get('status') not in ('finished','error'):
            raise ValueError(f'Nonterminal policy result: {key}; finish or mark the interrupted attempt first')
        if result.get("success"):
            valid=(result.get("status")=="finished" and result.get("done")
                   and result.get("completion_mode")==protocol["completion_mode"])
            if protocol['completion_mode']=='grasp_lift_hold':
                valid=(valid and any(result.get('grasp',{}).values())
                       and result.get('lift_m',-math.inf)>=protocol['constraints']['lift_m']
                       and result.get('grasp_hold_seconds',0)+1e-7>=protocol['constraints']['stable_seconds'])
            else:
                valid=valid and result.get('inside') and result.get('geometry_inside')
            elapsed=result.get('wall_time_s' if wall else 'sim_time_s')
            limit=protocol['constraints']['max_wall_seconds' if wall else 'max_sim_seconds']
            if not valid or not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or not 0<=elapsed<=limit+1e-7:
                raise ValueError(f"Inconsistent success record: {key}")
        indexed[key]=result

    def group(ids):
        successes=[indexed[k] for k in ids if indexed.get(k,{}).get("success")]
        return dict(episodes=len(ids),submitted=sum(k in indexed for k in ids),
                    missing=sum(k not in indexed for k in ids),successes=len(successes),
                    excluded_interrupted=sum(k in interrupted for k in ids),
                    success_rate=len(successes)/len(ids) if ids else 0.,
                    errors=sum(indexed.get(k,{}).get("status")=="error" for k in ids),
                    picked_and_lifted=sum(bool(indexed.get(k,{}).get("pick_confirmed")) for k in ids),
                    mean_success_sim_seconds=sum(r["sim_time_s"] for r in successes)/len(successes) if successes else None,
                    mean_success_wall_seconds=(sum(r['wall_time_s'] for r in successes)/len(successes)
                        if successes and protocol.get('timing_mode')=='wall_clock' else None))
    return dict(embodiment_id=profile.profile_id,robot_model=profile.model,robot_profile=profile.to_dict(),
                benchmark=protocol["benchmark"],benchmark_name=protocol.get('display_name','Find2Act-Bench'),protocol_version=protocol["protocol_version"],
                track=infer_track(protocol),track_name=track_name(infer_track(protocol)),
                timing_mode=protocol.get('timing_mode','simulation'),
                completion_mode=protocol["completion_mode"],overall=group(list(tasks)),
                per_scene={s:group([k for k,r in tasks.items() if r["scene"]==s]) for s in protocol["test_scene_candidates"]},
                per_category={c:group([k for k,r in tasks.items() if r["category"]==c]) for c in protocol["categories"]})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--recipes",required=True);p.add_argument("--results",required=True);p.add_argument("--output",required=True)
    p.add_argument('--track',type=normalize_track,choices=['easy','hard'],metavar='{V1,V2}',help='Select V1 or V2 on the shared task recipes; omitted uses the saved recipe protocol')
    p.add_argument('--robot-profile',help='Robot profile name or JSON path used to instantiate the tasks; default R1Pro')
    args=p.parse_args()
    paths=sorted(Path(args.results).rglob("result.json"))
    recipes=read(args.recipes)
    if args.track:recipes['protocol']=protocol_for_track(recipes['protocol'],args.track)
    if args.robot_profile:
        profile=load_robot_profile(args.robot_profile)
        recipes['protocol']['robot_profile']=profile.to_dict()
    report=summarize(recipes,[read(path) for path in paths])
    save(args.output,report);print(report["overall"])


if __name__=="__main__":main()
