"""Motion admission criteria for physically executed G1 teacher demonstrations."""
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation

CARRY = ('turn_to_receiver', 'forward_carry', 'stop_before_release', 'transport')
RELEASE = ('align_over_receiver', 'lower_to_receiver', 'withdraw_hands')


def longest_seconds(flags, dt=.1):
    current = best = 0
    for flag in flags:
        current = current + 1 if flag else 0
        best = max(best, current)
    return best * dt


def backward_stop_transitions(phases):
    return sum(a['phase'] == 'stop_before_release' and b['phase'] == 'forward_carry'
               for a, b in zip(phases, phases[1:]))


def review_flags(metrics, reference, successful):
    """Review triggers, not published robotics quality standards or success labels."""
    reasons = []
    if not successful:
        reasons.append('physical_task_failed')
    if metrics['stop_resume_count'] > max(1, reference['stop_resume_count']):
        reasons.append('repeated_stop_and_restart')
    if metrics['carry_contact_loss_longest_s'] > .1:
        reasons.append('sustained_carry_contact_loss')
    if metrics['carry_max_tilt_deg'] > max(15., reference['carry_max_tilt_deg'] + 5.):
        reasons.append('carry_tilt_exceeds_review_reference')
    if metrics['release_max_tilt_deg'] > reference['release_max_tilt_deg'] + 5.:
        reasons.append('release_tilt_exceeds_review_reference')
    if metrics['release_tilt_over20_seconds'] > reference['release_tilt_over20_seconds'] + .2:
        reasons.append('sustained_release_tilt_over20')
    if metrics['lower_seconds'] > reference['lower_seconds'] + 1.:
        reasons.append('prolonged_lowering')
    if metrics['post_support_recontact_count']:
        reasons.append('hands_recontact_after_supported_release')
    if metrics['post_release_xy_drift_cm'] > max(2., reference['post_release_xy_drift_cm'] + 1.):
        reasons.append('object_moves_after_hands_clear')
    if metrics['forward_offaxis_p95_deg'] > max(25., reference['forward_offaxis_p95_deg'] + 10.):
        reasons.append('lateral_carry_motion')
    return reasons


def metrics_for(samples, phases, result):
    if len(samples) < 10 or any(b['step'] - a['step'] != 5 for a, b in zip(samples, samples[1:])):
        raise ValueError('Expected complete 10 Hz review trajectory')
    starts = {}
    durations = Counter()
    for i, row in enumerate(phases):
        starts.setdefault(row['phase'], row['step'])
        end = phases[i + 1]['step'] if i + 1 < len(phases) else result['actions']
        durations[row['phase']] += (end - row['step']) * .02
    tilt = lambda row: float(np.rad2deg(np.arccos(np.clip(row['upright_cosine'], -1, 1))))
    carry = [r for r in samples if r['phase'] in CARRY]
    release = [r for r in samples if r['phase'] in RELEASE]
    if not carry or not release:
        raise ValueError('Missing transport/release evidence')
    peak_carry, peak_release = max(carry, key=tilt), max(release, key=tilt)
    # 0.6 s displacement avoids treating individual footstep oscillations as
    # sustained sidestepping. Only complete forward-phase windows are scored.
    positions = np.array([r['robot_position'][:2] for r in samples])
    offaxis, forward_speeds, lateral_speeds, stalled = [], [], [], []
    for i in range(3, len(samples) - 3):
        if not all(r['phase'] == 'forward_carry' for r in samples[i-3:i+4]):
            continue
        velocity = (positions[i+3] - positions[i-3]) / .6
        q = np.asarray(samples[i]['robot_quaternion_wxyz'])
        rotation = Rotation.from_quat(q[[1, 2, 3, 0]])
        forward = rotation.apply([1, 0, 0])[:2]
        forward /= np.linalg.norm(forward)
        sideways = np.array([-forward[1], forward[0]])
        vx, vy = float(velocity @ forward), float(velocity @ sideways)
        speed = float(np.linalg.norm(velocity))
        forward_speeds.append(vx); lateral_speeds.append(abs(vy)); stalled.append(speed < .03)
        if speed >= .04:
            offaxis.append(float(np.degrees(np.arctan2(abs(vy), vx))))
    # Sustained, physically supported hands-free release, measured on contact
    # records. No future final-position flag is used to infer earlier success.
    hands_free_support = [bool(r['phase'] in RELEASE
        and '/World/SharedInfeed/Floor' in r['contact']['active_environment_colliders']
        and not r['contact']['active_robot_colliders']) for r in samples]
    release_index = next((i for i in range(len(samples)-2)
        if all(hands_free_support[i:i+3])), None)
    recontacts = 0
    drift = None
    if release_index is not None:
        tail = samples[release_index:]
        hand_presence = [bool(r['contact']['active_robot_colliders']) for r in tail]
        recontacts = sum(not a and b for a, b in zip(hand_presence, hand_presence[1:]))
        xy = np.array([r['carton_position'][:2] for r in tail])
        drift = float(np.linalg.norm(xy - xy[0], axis=1).max() * 100.)
    if drift is None:
        raise ValueError('No supported hands-free release evidence')
    metrics = dict(duration_s=result['actions'] * .02,
        turn_seconds=durations['turn_to_receiver'], forward_seconds=durations['forward_carry'],
        stop_seconds=durations['stop_before_release'], stop_resume_count=backward_stop_transitions(phases),
        carry_max_tilt_deg=tilt(peak_carry), carry_tilt_video_s=1 + peak_carry['step'] * .02,
        carry_contact_loss_longest_s=longest_seconds([not r['bilateral'] for r in carry]),
        forward_speed_median_m_s=float(np.median(forward_speeds)),
        lateral_speed_median_m_s=float(np.median(lateral_speeds)),
        forward_offaxis_p95_deg=float(np.percentile(offaxis, 95)) if offaxis else 0.,
        forward_stalled_seconds=sum(stalled) * .1,
        align_seconds=durations['align_over_receiver'], lower_seconds=durations['lower_to_receiver'],
        withdraw_seconds=durations['withdraw_hands'],
        release_max_tilt_deg=tilt(peak_release), release_tilt_video_s=1 + peak_release['step'] * .02,
        release_tilt_over20_seconds=sum(tilt(r) > 20. for r in release) * .1,
        supported_hands_free_video_s=1 + samples[release_index]['step'] * .02,
        post_support_recontact_count=recontacts, post_release_xy_drift_cm=drift,
        final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(result['final_upright_cosine'], -1, 1)))))
    return metrics, starts
