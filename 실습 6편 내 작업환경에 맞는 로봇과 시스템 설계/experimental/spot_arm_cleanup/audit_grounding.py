"""Recompute recorded tool targets from API pixels and saved RGB-D calibration."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
from pathlib import Path

import numpy as np


def audit(folder):
    folder = Path(folder)
    rows = []
    last_call = None
    for event in json.loads((folder/'events.json').read_text()):
        if event['event'] == 'tool_call':
            last_call = event
        if event['event'] != 'rgbd_target':
            continue
        if last_call is None:
            raise ValueError('RGB-D target has no preceding tool call')
        args = last_call['arguments']
        oid = args['observation_id']
        view = event['view']
        stem = folder/'observations'/f'{oid}_{view}'
        depth = np.load(stem.with_suffix('.depth.npy'))
        camera = json.loads(stem.with_suffix('.camera.json').read_text())
        if camera['depth_kind'] != 'distance_to_image_plane':
            raise ValueError('Unsupported depth convention')
        point = np.asarray(args['point'], dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1000)):
            raise ValueError('Invalid API pixel')
        y, x = np.rint(point*np.array([depth.shape[0]-1, depth.shape[1]-1])/1000).astype(int)
        z = float(depth[y, x])
        k = np.asarray(camera['intrinsics'])
        ray = np.array([(x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z])
        target = np.asarray(camera['position']) + np.asarray(camera['rotation']) @ ray
        error = float(np.linalg.norm(target-np.asarray(event['target'])))
        response = json.loads((folder/'responses'/f'{oid}.json').read_text())
        matches = any(call['name'] == last_call['name'] and call.get('arguments', {}) == args
                      for call in response.get('calls', []))
        passed = bool(matches and np.isfinite(target).all() and error < 1e-6
                      and [int(y), int(x)] == event['pixel'] and abs(z-event['depth']) < 1e-6)
        age=None
        if 'image_capture_time_s' in camera and 'simulation_time_s' in camera:
            age=float(camera['simulation_time_s'])-float(camera['image_capture_time_s'])
            passed=bool(passed and np.isfinite(age) and -.001<=age<=.025)
        rows.append({'observation_id': oid, 'tool': last_call['name'], 'view': view,
                     'sim_time': event['sim_time'], 'normalized_pixel_yx': point.tolist(),
                     'image_pixel_yx': [int(y), int(x)], 'depth_m': z,
                     'recomputed_target_world_m': target.tolist(), 'projection_error_m': error,
                     'matches_saved_api_call': matches, 'passed': passed,
                     'image_age_s':age,
                     'rgb': str(stem.relative_to(folder))+'.png'})
    return {'passed': bool(rows) and all(row['passed'] for row in rows), 'targets': rows,
            'capture_timing_verified':bool(rows) and all(row['image_age_s'] is not None and -.001<=row['image_age_s']<=.025 for row in rows),
            'max_projection_error_m': max((row['projection_error_m'] for row in rows), default=None),
            'scope': 'Saved API pixel + matching depth and calibration reproduce logged targets. '
                     'Object transforms and layout coordinates are not read. This is not a grasp-success or navigation-safety test.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(latest_output(args.run))
    text = json.dumps(result, ensure_ascii=False, indent=2)+'\n'
    if args.output:
        args.output=new_output(args.output,directory=False)
        args.output.write_text(text)
    print(text)
    raise SystemExit(0 if result['passed'] else 1)
