"""Two goals on the same fixed layouts; durations are physics or wall time explicitly."""
import copy

BENCHMARK_NAME='Find2Act-Bench'


def normalize_track(track):
    """Public V1/V2 names with compatibility for the original machine keys."""
    aliases={'v1':'easy','v2':'hard','easy':'easy','hard':'hard'}
    try:return aliases[str(track).lower()]
    except KeyError:raise ValueError(f'Unknown benchmark track: {track}') from None


def track_name(track):
    return {'easy':'V1','hard':'V2'}[normalize_track(track)]


def protocol_for_track(protocol, track=None):
    result=copy.deepcopy(protocol)
    if track is None:
        return result  # Historical runs retain their original definition.
    track=normalize_track(track)
    result['track']=track
    result['track_name']=track_name(track)
    result['display_name']=BENCHMARK_NAME
    result['track_title']='Search & Grasp' if track=='easy' else 'Search & Dispose'
    result['protocol_version']='0.5-two-track-rc'
    result['benchmark']='b1k_fetch_grasp_600_easy' if track=='easy' else 'b1k_fetch_dispose_600_hard'
    result['timing_mode']='wall_clock'
    result['completion_mode']='grasp_lift_hold' if track=='easy' else 'target_inside'
    limits=result['constraints']
    limits.update(max_sim_seconds=None,max_wall_seconds=600. if track=='easy' else 1000.,
                  grasp_attempt_limit=None)
    if track=='easy':
        limits.update(lift_m=.10,stable_seconds=2.)
        completion=('Find the instructed target, physically grasp it, lift it at least 0.10 m '
                    'above its initial height and continuously hold the grasp and lift for 2 simulation seconds. '
                    'Terminate immediately on success, within 600 wall-clock seconds.')
    else:
        limits.update(lift_m=.10,stable_seconds=1.)  # Hard's grasp diagnostics retain the original setting.
        completion=('Find the instructed target and put it fully inside the designated trash bin. '
                    'Native Inside and full geometry containment must both hold. '
                    'Terminate immediately on success, within 1000 wall-clock seconds.')
    result['rules']['completion']=(completion+' No phase or simulation-time limit. '
        'The monotonic timer starts before policy initialization, after scene loading and initial sensor validation. '
        'Model loading, switching, inference, actions and in-episode logging count; final artifact flushing and cleanup do not.')
    result['release_status']='release candidate; track-specific baseline in progress'
    return result


def infer_track(protocol):
    return normalize_track(protocol.get('track','easy' if protocol.get('completion_mode')=='grasp_lift_hold' else 'hard'))
