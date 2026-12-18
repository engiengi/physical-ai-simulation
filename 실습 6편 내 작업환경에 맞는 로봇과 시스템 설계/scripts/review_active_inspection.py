"""Compute inspection evidence metrics from the saved execution, not rendered appearance."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('run', type=Path)
a = p.parse_args()
run = latest_output(a.run)
summary = json.loads((run/'summary.json').read_text())
events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
captures = [e for e in events if e['event'] == 'inspection_capture']
moves = [e for e in events if e['event'] == 'inspection_motion_end']
contacts = [e for e in events if e['event'] == 'inspection_unexpected_contact']
samples = [e for e in events if e['event'] == 'inspection_motion_sample']
cases = []
latencies = []
for result in summary.get('results', []):
    views = []
    for row in result['views']:
        path = run/'inspection_inputs'/Path(row['image']).name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == row['sha256']
        rectified = None
        if 'raw_image' in row:
            raw_path = run/'inspection_inputs'/Path(row['raw_image']).name
            assert hashlib.sha256(raw_path.read_bytes()).hexdigest() == row['raw_sha256']
            rectified = bool(np.array_equal(
                np.rot90(np.asarray(Image.open(raw_path).convert('RGB')), -row['clockwise_quarter_turns']),
                np.asarray(Image.open(path).convert('RGB'))))
            assert rectified
        response = row.get('response')
        if response:
            assert sha == response['image_sha256']
            latencies.append(response['model_latency_s'])
        views.append({'view': row['view'], 'image': str(path.relative_to(run)),
                      'model_decision': response['model']['decision'] if response else None,
                      'observed_facts': response['model']['observed_facts'] if response else None,
                      'hash_verified': True, 'lossless_rectification_verified': rectified})
    cases.append({'variant': result['variant'], 'object_id': result['object_id'],
                  'carton_yaw_deg': result.get('carton_yaw_deg', 0.),
                  'truth': result['truth'], 'actual': result['decision'], 'correct': result['correct'],
                  'wall_s': result['wall_s'], 'views': views,
                  'captured_views':result.get('captured_views',[v['view'] for v in views]),
                  'skipped_views':result.get('skipped_views',[])})

report = {
    'run_status': summary['status'],
    'scope': ('independent fixtured cartons, active inspection and physical forward/reject routing; not full factory'
              if summary.get('inline_reject') else 'independent fixtured cartons; not supply, reject, learned loading or full factory'),
    'cases': cases,
    'correct_cartons': sum(c['correct'] for c in cases),
    'completed_cartons': len(cases),
    'physical_view_captures': len(captures),
    'completed_robot_moves_including_retraction': len(moves),
    'unexpected_external_contacts': len(contacts),
    'max_hand_position_error_m': max((e['hand_position_error_m'] for e in moves), default=None),
    'max_hand_orientation_error_rad': max((e['hand_orientation_error_rad'] for e in moves), default=None),
    'max_carton_drift_m': max((e['carton_drift_m'] for e in captures), default=None),
    'max_mount_fk_error_m': max((e['mount_fk_error_m'] for e in captures), default=None),
    'camera_local_pose_fixed': bool(captures) and all(
        np.allclose(e['camera_local_position'], [.075, 0., .05], atol=1e-6) and
        abs(abs(e['camera_local_quaternion_ros'][0])-1.) < 1e-6 for e in captures),
    'each_good_case_has_five_distinct_robot_views': all(
        len(c['views']) == len({v['view'] for v in c['views']}) == 5 for c in cases if c['actual']=='good'),
    'early_defect_cases': sum(c['actual']=='defect' and bool(c['skipped_views']) for c in cases),
    'all_captured_view_names_distinct':all(len(c['views'])==len({v['view'] for v in c['views']}) for c in cases),
    'camera_spread_by_object_m': {
        name: np.ptp(np.array([e['camera_eye'] for e in captures if e['object_id'] == name]), axis=0).tolist()
        for name in sorted({e['object_id'] for e in captures})},
    'model_calls': len(latencies),
    'model_latency_s': {'min': min(latencies), 'median': float(np.median(latencies)),
                        'max': max(latencies), 'total': sum(latencies)} if latencies else None,
    'simulation_video_s': summary['video_frames']/summary['video_fps'],
    'max_physics_time_gap_between_video_frames_s': float(np.max(np.diff(
        [e['simulation_time_s'] for e in samples]))) if len(samples) > 1 else None,
    'whole_execution_wall_s': summary['wall_s'],
    'video_time_basis': '20fps simulation time; synchronous inference pauses excluded',
    'statistical_limit': 'selected nominal development cases, not an estimated general success rate',
}
if summary.get('inline_reject'):
    commands = [e for e in events if e['event'] == 'conveyor_command']
    starts = [e for e in events if e['event'] == 'reject_actuator_start']
    handoffs = [e for e in events if e['event'] == 'reject_handoff']
    cycles = [e for e in events if e['event'] == 'reject_cycle_complete']
    report['routing'] = {
        'cases': [{'object_id': r['object_id'], 'decision': r['decision'], **r['routing']}
                  for r in summary.get('results', []) if 'routing' in r],
        'negative_conveyor_commands': sum(e['speed_m_s'] < 0 for e in commands),
        'reject_actuations': len(starts),
        'every_actuation_follows_real_defect_result': all(any(
            v['event'] == 'inspection_view_aggregation' and v['object_id'] == e['object_id'] and
            v['decision'] == 'defect' and v['event_sequence'] < e['event_sequence'] for v in events) for e in starts),
        'every_actuation_has_measured_arm_clearance': bool(starts) and all(
            e.get('arm_clearance', {}).get('clear') for e in starts),
        'start_gate_evidence_complete':bool(starts) and all('start_gate' in e for e in starts),
        'every_recorded_start_gate_passed':all(e['start_gate']['passed'] for e in starts)
            if starts and all('start_gate' in e for e in starts) else None,
        'every_completed_reject_returns_arm_clear':bool(cycles) and all(
            e.get('inspection_arm_clear',{}).get('clear') for e in cycles),
        'clearance_interpretation':'An independent pusher requires an overhead-clear inspection arm. A same-arm direct handoff starts from the checked inspection pose, then retracts clear before releasing the conveyor. Historical runs without start_gate retain an unknown start-gate metric.',
        'reject_successes': sum(e['success'] for e in handoffs),
        'full_nominal_envelope_in_bin': bool(handoffs) and all(e['all_nominal_corners_in_bin'] for e in handoffs),
        'reject_cycle_sim_s': [e.get('actuator_cycle_s') for e in cycles],
        'reject_control': [e.get('control') for e in starts],
        'intentional_gripper_contacts': sum(e['event']=='reject_robot_contact' for e in events),
        'object_pose_commanded_by_actuator': any(e['object_pose_command'] for e in starts),
        'backward_transfer_phases': sum(e['phase'].startswith('conveyor_to_reject') for e in samples),
    }
new_output(run/'inspection_review.json',directory=False).write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, ensure_ascii=False, indent=2))
