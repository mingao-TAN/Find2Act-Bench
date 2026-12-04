"""Find2Act-Bench (F2A-Bench): prepare V1/V2 fixed-100 runs and print a V1-only launch command."""
import argparse
from collections import Counter
from pathlib import Path
import shlex

from fetch_dispose_catalog import ROOT, read, save
from fetch_dispose_tracks import normalize_track, protocol_for_track, track_name


def baseline_config(track, categories):
    track=normalize_track(track)
    return dict(navigation_model='qwen3-vl:8b-instruct',
        grasp_instructions={category:'sorting_bottles_cans_and_paper' if category=='cola_bottle'
                            else 'picking_up_trash' for category in categories},
        dispose_instruction='picking_up_trash',stage_time_limits_enabled=False,
        compact_carry=False,restore_navigation_posture=False,dispose_controller='pi05',
        navigation_self_filter=True,
        vla_startup_free_mib=11000,task_track=track)


def prepare(root, output):
    root=Path(root).expanduser().resolve();output=Path(output).expanduser().resolve()
    selection=read(ROOT/'configs/fetch_dispose_initial100_selection.json')
    protocol=read(root/'protocol.json');ids=selection['baseline_episode_ids']
    for key in ids:
        scene=key.rsplit('__',2)[0]
        for name in ('episode.json','scene.json'):
            path=root/scene/key/name
            if not path.is_file():raise FileNotFoundError(f'Reconstruct the selected task first: {path}')
    rows=[dict(episode_id=key,scene=key.rsplit('__',2)[0],category=key.rsplit('__',2)[1],
               layout_seed=int(key.rsplit('__',1)[1])) for key in ids]
    outputs={}
    for track in ('easy','hard'):
        out=output/track;out.mkdir(parents=True,exist_ok=True);(out/'workers').mkdir(exist_ok=True)
        track_protocol=protocol_for_track(protocol,track)
        manifest=dict(format='fetch_dispose_initial_balanced100_v1',track=track,track_name=track_name(track),
            episode_root=str(root),reference_recipe_root=str(root),
            scene_order=selection['scene_order'],baseline_episode_ids=ids,feasibility_episode_ids=[],
            max_wall_seconds=track_protocol['constraints']['max_wall_seconds'],
            selection=selection['selection'],scope=selection['scope'],
            per_scene=dict(Counter(row['scene'] for row in rows)),
            per_category=dict(Counter(row['category'] for row in rows)),
            per_seed=dict(Counter(row['layout_seed'] for row in rows)),episodes=rows,
            baseline_method='ukgnav_frozen_pi05_no_ik',
            selection_source='configs/fetch_dispose_initial100_selection.json',
            existing_generation_screen=None,
            note='Fixed original 100 IDs. Independent V1/V2 results. Frozen pi05 controls grasp and disposal; no IK carry or navigation-posture restoration.')
        files={'manifest.json':manifest,'protocol.json':track_protocol,
               'baseline_config.json':baseline_config(track,protocol['categories']),
               'process.json':dict(status='prepared_not_started',selected=len(ids),track=track,track_name=track_name(track))}
        for name,value in files.items():
            if not (out/name).exists():save(out/name,value)
        outputs[track]=out
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,help='Locally reconstructed tasks with protocol.json')
    parser.add_argument('--output',required=True,help='Parent directory for V1 (easy/) and V2 (hard/) runs')
    args=parser.parse_args();outputs=prepare(args.root,args.output)
    print('Prepared fixed 100 IDs for V1 and V2; existing files and results are preserved. No simulation started. The command below runs V1 only.')
    print(shlex.join(['python',str(ROOT/'scripts/run_fetch_dispose_two_tracks.py'),
        '--v1-output',str(outputs['easy']),'--v2-output',str(outputs['hard']),'--tracks','V1']))


if __name__=='__main__':main()
