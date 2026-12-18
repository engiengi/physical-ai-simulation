"""Adapt reviewed synchronized observations to the unmodified N1.6 loader.

Each 50-row clip has exactly ONE eligible training origin (length-horizon+1).
Only that origin's real RGB and measured state enter the model. Later video
frames are storage placeholders, never fresh observations or model inputs.
The 50 action targets and all state rows come from the real executed trajectory.
Split by original demonstration BEFORE making clips; never split adjacent clips.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temp.replace(path)


def source_split(episodes):
    """Deterministic 4 heldout source demonstrations per carton type."""
    heldout = set()
    for variant in ('normal', 'open_cut_top'):
        names = sorted(e['episode'] for e in episodes if e['variant'] == variant)
        if len(names) < 8:
            raise ValueError('Insufficient independent demonstrations')
        heldout.update(names[-4:])
    return {e['episode']: 'heldout' if e['episode'] in heldout else 'train' for e in episodes}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arena', type=Path, default=Path('/workspaces/isaaclab_arena'))
    p.add_argument('--limit', type=int, default=0, help='Integration probe only, not production training')
    a = p.parse_args()
    import numpy as np
    import pandas as pd
    import yaml
    from PIL import Image
    from isaaclab_arena_gr00t.utils.joints_conversion import remap_sim_joints_to_policy_joints_from_np
    manifest = json.loads((a.source/'manifest.json').read_text())
    if sha(a.source/'samples.jsonl') != manifest['samples_sha256']:
        raise ValueError('Source sample identity changed')
    if not manifest['all_demonstrations_fresh_physical_execution']:
        raise ValueError('Only reviewed real teacher rollouts accepted')
    root = Path('/factory')
    episodes = {e['episode']: e for e in manifest['episodes']}
    split = source_split(manifest['episodes'])
    cfg = a.arena/'isaaclab_arena_gr00t/embodiments/g1'
    sim = yaml.safe_load((cfg/'43dof_joint_space.yaml').read_text())['joints']
    policy = yaml.safe_load((cfg/'gr00t_43dof_joint_space.yaml').read_text())['joints']
    groups = ['left_arm', 'right_arm', 'left_hand', 'right_hand', 'waist']
    modality = {'state': {}, 'action': {}, 'video': {'ego_view': {'original_key': 'observation.images.ego_view'}},
                'annotation': {'human.task_description': {'original_key': 'task_index'}}}
    offset = 0
    for group in groups:
        n = len(policy[group])
        modality['state'][group] = dict(start=offset, end=offset+n, original_key='observation.state')
        modality['action'][group] = dict(start=offset, end=offset+n, original_key='action')
        offset += n
    assert offset == 31
    modality['action']['base_height_command'] = dict(start=31, end=32, original_key='action')
    modality['action']['navigate_command'] = dict(start=32, end=35, original_key='action')
    task = 'Pick up the brown box from the shelf, and place it into the blue bin on the table located at the right of the shelf.'
    a.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    counts = Counter(); metadata = {'train': [], 'heldout': []}; provenance = []
    rows = [json.loads(line) for line in (a.source/'samples.jsonl').open()]
    if a.limit: rows = rows[:a.limit]
    current = None; arrays = None
    try:
        for i, row in enumerate(rows):
            if row['episode'] != current:
                ep = episodes[row['episode']]
                trajectory = (a.source/ep['trajectory'] if ep.get('trajectory')
                              else root/ep['source_run']/'trial_000/trajectory.npz')
                trajectory.resolve().relative_to(root.resolve())
                if sha(trajectory) != ep['trajectory_sha256']:
                    raise ValueError('Source trajectory changed')
                arrays = dict(np.load(trajectory, allow_pickle=False))
                current = row['episode']
            step = row['step']; actions = np.asarray(arrays['actions'][step:step+50], np.float32)
            states = np.asarray(arrays['states'][step:step+50], np.float32)
            if actions.shape != (50, 50) or states.shape != (50, 43):
                raise ValueError('Incomplete horizon')
            if not np.array_equal(actions, np.asarray(row['actions'], np.float32)):
                raise ValueError('Recorded action pairing changed')
            if not np.array_equal(states[0], np.asarray(row['state'], np.float32)):
                raise ValueError('Recorded state pairing changed')
            if abs(row['image_capture_time_s']-row['simulation_time_s']) > 1e-6:
                raise ValueError('Unsynchronized image')
            image = a.source/row['image']
            if sha(image) != row['image_sha256']: raise ValueError('Source RGB changed')
            sg = remap_sim_joints_to_policy_joints_from_np(states, sim, policy)
            ag = remap_sim_joints_to_policy_joints_from_np(actions[:, :43], sim, policy)
            state = np.concatenate([sg[g] for g in groups], axis=1)
            action = np.concatenate([ag[g] for g in groups]+[actions[:, 46:47], actions[:, 43:46]], axis=1)
            if not np.isfinite(action).all() or not np.isfinite(state).all(): raise ValueError('Nonfinite data')
            s = split[row['episode']]; idx = counts[s]; counts[s] += 1
            folder = a.output/s; chunk = idx//1000
            parquet = folder/f'data/chunk-{chunk:03d}/episode_{idx:06d}.parquet'
            video = folder/f'videos/chunk-{chunk:03d}/observation.images.ego_view/episode_{idx:06d}.mp4'
            parquet.parent.mkdir(parents=True, exist_ok=True); video.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({'observation.state': list(state), 'action': list(action),
                'timestamp': np.arange(50)/50., 'frame_index': np.arange(50), 'episode_index': idx,
                'index': np.arange(idx*50, (idx+1)*50), 'task_index': 0}).to_parquet(parquet, index=False)
            # Lossless static RGB. Later frames only satisfy the stock episode
            # loader's storage contract; effective episode length is exactly 1.
            rgb = np.asarray(Image.open(image).convert('RGB'))
            if rgb.shape != (480, 640, 3): raise ValueError('Unexpected RGB shape')
            subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-threads', '1',
                '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '640x480', '-r', '50', '-i', 'pipe:0',
                '-vf', 'tpad=stop_mode=clone:stop=49', '-frames:v', '50', '-an',
                '-c:v', 'libx264rgb', '-preset', 'ultrafast', '-crf', '0', '-threads', '1', str(video)],
                input=rgb.tobytes(), check=True, timeout=90)
            metadata[s].append(dict(episode_index=idx, tasks=[task], length=50))
            provenance.append(dict(split=s, clip_index=idx, source_episode=row['episode'], source_step=step,
                source_image_sha256=row['image_sha256'], trajectory_sha256=ep['trajectory_sha256'],
                state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                action_sha256=hashlib.sha256(action.tobytes()).hexdigest(), eligible_origin=0,
                video=str(video.relative_to(a.output)), video_sha256=sha(video)))
            write(a.output/'status.json', dict(status='running', phase='exporting', completed_clips=i+1,
                planned_clips=len(rows), started_at=started, updated_at=time.time()))
        for s in ('train', 'heldout'):
            if not counts[s]: continue
            folder = a.output/s; meta = folder/'meta'; meta.mkdir()
            write(meta/'modality.json', modality)
            write(meta/'info.json', dict(codebase_version='v2.1', robot_type='unitree_g1',
                total_episodes=counts[s], total_frames=counts[s]*50, total_tasks=1, total_videos=counts[s],
                total_chunks=(counts[s]+999)//1000, chunks_size=1000, fps=50,
                splits={'train': f'0:{counts[s]}'},
                data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
                video_path='videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4',
                features={'observation.state': {'dtype': 'float32', 'shape': [31]},
                          'action': {'dtype': 'float32', 'shape': [35]},
                          'observation.images.ego_view': {'dtype': 'video', 'shape': [480,640,3]}}))
            (meta/'tasks.jsonl').write_text(json.dumps(dict(task_index=0, task=task))+'\n')
            (meta/'episodes.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in metadata[s]))
        write(a.output/'provenance.json', provenance)
        write(a.output/'manifest.json', dict(source=str(a.source), source_manifest_sha256=sha(a.source/'manifest.json'),
            source_split=split, source_episodes=len(split), clips=dict(counts),
            action_rate_hz=50, camera_recording_rate_hz=10, input_anchor_stride_steps=20,
            horizon=50, episode_length=50, eligible_origins_per_clip=1,
            official_loader_unchanged=True, synthetic_independent_episodes_claimed=False,
            storage_note='Repeated RGB is never sampled at indices 1..49. Each clip is one real synchronized training anchor.',
            probe_only=bool(a.limit)))
        write(a.output/'status.json', dict(status='completed', phase='completed', completed_clips=len(rows),
            planned_clips=len(rows), started_at=started, updated_at=time.time()))
    except BaseException as exc:
        write(a.output/'status.json', dict(status='failed', error=repr(exc), completed_clips=sum(counts.values()),
            started_at=started, updated_at=time.time()))
        raise


if __name__ == '__main__': main()
