"""Teacher navigation settings, progress reader and recorded phase subtitles."""
import json
from g1_course_common import read

CASE_OPTIONS = {'11_open_box_continuous_turn_faster_walk': dict(
    review_forward_only=True, review_continuous_turn=True, review_forward_speed=.24,
    review_lateral_drift_compensation=True, review_center_receiver=True, review_max_actions=4000)}

PHASES = dict(approach='Approach', grasp_and_extract='Grasp / lift / extract',
    settle_grasp='Settle grasp', transport='Carry', turn_to_receiver='Turn toward receiver',
    forward_carry='Walk forward', stop_before_release='Stop over receiver',
    align_over_receiver='Align', lower_to_receiver='Lower onto support', withdraw_hands='Withdraw hands')


def tail_rows(path, limit=131072):
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size-limit))
        lines=stream.read().decode(errors='replace').splitlines()
    rows=[]
    for line in lines:
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    return rows


def stamp(seconds):
    ms=round(seconds*1000)
    return f'{ms//3600000:02d}:{ms//60000%60:02d}:{ms//1000%60:02d},{ms%1000:03d}'


def subtitles(folder, label, result):
    end=result['end_frame_exclusive']/20.
    phases=read(folder/'trial_000/review_phases.json')
    starts=[(0., 'Initial scene')]+[(r['video_time_s'], PHASES.get(r['phase'],r['phase'])) for r in phases]
    lines=[]
    for i,(start,phase) in enumerate(starts):
        finish=starts[i+1][0] if i+1<len(starts) else end
        if finish>start:
            lines.append(f'{len(lines)+1}\n{stamp(start)} --> {stamp(finish)}\n{label} | {phase}\n')
    (folder/'control_modes.srt').write_text('\n'.join(lines))
