"""Local PI05 process, isolated from Kit dependencies; actual checkpoint inference."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import base64
import io
import json
import hashlib
import sys,random,torch
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--output', required=True)
p.add_argument('--port', type=int, default=18765)
p.add_argument('--queued-preprocessing', action='store_true',
               help='Skip unused observation preprocessing while consuming the existing action queue')
a = p.parse_args()
a.checkpoint=str(latest_output(a.checkpoint))
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from factory.output_paths import prepare_output_directory
from factory.pi05_queue import queued_action,configure_action_steps
sys.path.insert(0, str(root.parent / '실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기/src'))
from pi05_robustness.policies.pi05_policy import PI05Inference
out = prepare_output_directory(a.output)
policy = PI05Inference(a.checkpoint, n_action_steps=10, compile_model=False)
adaptation=None
parent=Path(a.checkpoint).resolve().parent
if (parent/'training_manifest.json').exists():
    metadata=json.loads((parent/'training_manifest.json').read_text())
    completed=json.loads((parent/'summary.json').read_text())
    if completed.get('status')!='training_completed':raise RuntimeError('Adaptation training is incomplete')
    adaptation={'training_run':str(parent),'optimizer_steps':completed['optimizer_steps'],
        'base_checkpoint':metadata['base_checkpoint'],'demonstrations_sha256':metadata['demonstrations_sha256'],
        'demonstration_source':metadata['source'],'training_episodes':metadata['training_episodes'],
        'validation_episodes':metadata['validation_episodes'],'factory_success_claimed':False}
    with (Path(a.checkpoint)/'model.safetensors').open('rb') as stream:
        adaptation['checkpoint_sha256']=hashlib.file_digest(stream,'sha256').hexdigest()
policy_label='PI05 factory action-expert adaptation' if adaptation else 'PI05 LIBERO checkpoint'
(out/'weights_loaded.json').write_text(json.dumps({'checkpoint': a.checkpoint, 'weights_loaded': True,
    'action_steps': 10, 'training_domain': 'factory offline demonstrations' if adaptation else 'LIBERO; factory transfer requires independent measured evidence',
    'adaptation':adaptation,
    'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'seed_control':'per_episode_torch_numpy_v1','queued_preprocessing':a.queued_preprocessing}))
log = (out/'inference.jsonl').open('w', buffering=1)
image_convention='isaac_top_left_to_libero_opengl_v1'
sequence=0
episode_seed=None

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body=json.dumps({'service':'physical_ai_factory_pi05','ready':True,'checkpoint':a.checkpoint,'adaptation':adaptation,'image_convention':image_convention,'seed_control':'per_episode_torch_numpy_v1','queued_preprocessing':a.queued_preprocessing}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
    def do_POST(self):
        global sequence,episode_seed
        try:
            r = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if r.get('reset'):
                if 'action_steps' in r:configure_action_steps(policy,r['action_steps'])
                episode_seed=r.get('seed')
                if episode_seed is not None:
                    if type(episode_seed) is not int or not 0<=episode_seed<2**32:raise ValueError('Invalid episode seed')
                    random.seed(episode_seed);np.random.seed(episode_seed);torch.manual_seed(episode_seed)
                policy.reset()
            elif 'seed' in r:raise ValueError('Seed is only accepted with episode reset')
            # Match actual robosuite OpenGL bottom-up readback first. Official
            # LiberoProcessorStep subsequently flips H+W. Cancelling BOTH flips
            # here incorrectly mirrored the learned image/action relationship.
            upright={k:np.array(Image.open(io.BytesIO(base64.b64decode(v))).convert('RGB')) for k,v in r['images'].items()}
            images={k:v[::-1].copy() for k,v in upright.items()}
            state = {'eef': {'pos': np.asarray(r['eef_pos'], np.float32),
                             'quat': np.asarray(r['eef_quat_xyzw'], np.float32)},
                     'gripper': {'qpos': np.asarray(r['gripper_qpos'], np.float32)}}
            reused=bool(a.queued_preprocessing and len(policy.policy._action_queue))
            action, ms = queued_action(policy) if reused else policy.select_action({'pixels': images, 'robot_state': state}, r['instruction'])
            result = {'action': action.tolist(), 'latency_ms': ms, 'replanned': policy.last_replanned,
                      'policy': policy_label, 'control_source': 'learned_policy',
                      'image_convention':image_convention,'request_sequence':sequence,
                      'episode_seed':episode_seed,'action_steps':policy.n_action_steps,'predicted_chunk_size':int(policy.policy.config.chunk_size),'unused_observation_preprocessing_skipped':reused,
                      'input_png_sha256':{k:hashlib.sha256(base64.b64decode(v)).hexdigest() for k,v in r['images'].items()}}
            if policy.last_replanned:
                folder=out/'policy_images';folder.mkdir(exist_ok=True)
                for name,rgb in upright.items():Image.fromarray(rgb[:,::-1].copy()).save(folder/f'{sequence:06d}_{name}.png')
            log.write(json.dumps({'step':r['step'], **result})+'\n');sequence+=1
            body = json.dumps(result).encode(); self.send_response(200)
        except Exception as exc:
            body = json.dumps({'error': repr(exc)}).encode(); self.send_response(500)
        self.send_header('Content-Type', 'application/json'); self.end_headers(); self.wfile.write(body)

server = HTTPServer(('127.0.0.1', a.port), Handler)
(out/'ready.json').write_text(json.dumps({'port':a.port,'weights_loaded':True}))
print('PI05 ready on localhost', a.port, flush=True)
server.serve_forever()
