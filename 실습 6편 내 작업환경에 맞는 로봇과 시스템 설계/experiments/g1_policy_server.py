"""Serve the selected factory or public Arena GR00T policy to the G1 camera."""
import argparse,base64,io,json,time,random,hashlib,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from factory.output_paths import prepare_output_directory
from http.server import BaseHTTPRequestHandler,HTTPServer
p=argparse.ArgumentParser();p.add_argument('--output',required=True)
p.add_argument('--port',type=int,default=18769);p.add_argument('--checkpoint')
p.add_argument('--model-profile',choices=['adapted','official'],default='adapted',
               help='Factory checkpoint-1500 by default; official selects the public Arena G1 policy. --checkpoint overrides the profile path.')
a=p.parse_args()
from factory.g1_model_selection import resolve_checkpoint,verify_release_identity
selected_checkpoint=resolve_checkpoint(Path(__file__).resolve().parents[1],a.model_profile,a.checkpoint)
from isaaclab_arena_gr00t.utils.groot_path import ensure_groot_deps_in_path
ensure_groot_deps_in_path()
import numpy as np
import torch
from PIL import Image
from factory.g1_standalone_policy import load_policy_classes
Gr00tClosedloopPolicy,Gr00tClosedloopPolicyArgs=load_policy_classes()
out=prepare_output_directory(a.output)
config_path=Path('isaaclab_arena_gr00t/policy/config/g1_locomanip_gr00t_closedloop_config.yaml')
import yaml
config=yaml.safe_load(config_path.read_text())
config['model_path']=str(selected_checkpoint)
config_path=out/'policy_config.yaml';config_path.write_text(yaml.safe_dump(config))
identity={'checkpoint':config['model_path'],'model_profile':'custom' if a.checkpoint else a.model_profile,'weights_sha256':{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(Path(config['model_path']).glob('*.safetensors'))}}
if a.model_profile=='adapted' and not a.checkpoint:
    verify_release_identity(Path(__file__).resolve().parents[1],identity['weights_sha256'])
    identity['release']='P6_GR00T_factory_checkpoint1500'
(out/'model_identity.json').write_text(json.dumps(identity,indent=2))
policy=Gr00tClosedloopPolicy(Gr00tClosedloopPolicyArgs(
    policy_config_yaml_path=str(config_path),
    policy_device='cuda',num_envs=1))
log=(out/'inference.jsonl').open('w',buffering=1)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body=json.dumps({'service':'physical_ai_factory_groot','ready':True,'seed_control':'torch_numpy_python_per_trial',**identity}).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
    def do_POST(self):
        try:
            request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path=='/reset':
                seed=int(request['seed']);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                result={'seed':seed,'seed_control':'torch_numpy_python_per_trial'}
                log.write(json.dumps(result)+'\n')
                body=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body);return
            rgb=np.array(Image.open(io.BytesIO(base64.b64decode(request['image']))).convert('RGB'))
            obs={'camera_obs':{'robot_head_cam_rgb':torch.from_numpy(rgb[None])},
                 'policy':{'robot_joint_pos':torch.tensor([request['joint_positions']],dtype=torch.float32)}}
            policy.set_task_description(request['instruction'])
            started=time.monotonic();chunk=policy.get_action_chunk(obs).detach().cpu().numpy()[0]
            result={'actions':chunk.tolist(),'latency_s':time.monotonic()-started,
                    'policy':'GR00T N1.6','checkpoint':config['model_path'],'control_source':'learned_policy'}
            log.write(json.dumps(result)+'\n');status=200
        except Exception as exc:result={'error':repr(exc)};status=500;log.write(json.dumps(result)+'\n')
        body=json.dumps(result).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(body)
server=HTTPServer(('127.0.0.1',a.port),Handler)
(out/'READY').write_text('actual GR00T loaded')
print(f'GR00T ready on {a.port}',flush=True);server.serve_forever()
