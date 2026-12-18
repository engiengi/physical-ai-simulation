"""Actual GR00T chunk execution with explicit failure gates in the new factory."""
import base64,io,json,urllib.request,hashlib,time
from pathlib import Path
import yaml
from factory.conveyor_guides import feed_geometry
import numpy as np
from PIL import Image


def try_groot(policy,product,camera,advance,emit,actions=150,attempt=0,observation_dir=None,
              instruction='Pick up the small brown cardboard carton from the shelf, carry it to the conveyor behind you, and place it on the conveyor.',
              success_gate=None,workspace=(-4.6,-1.8,-2.5,.25),failure_gate=None,
              server_url='http://127.0.0.1:18769', seed=None, execution_horizon=50, wait_command="stop"):
    if wait_command not in ("stop", "continue-bounded"):
        raise ValueError("Unknown GR00T inference-wait command mode")
    if not 1 <= execution_horizon <= 50:
        raise ValueError('Execution horizon must be within the official 50-action prediction horizon')
    order=yaml.safe_load(Path('/factory/configs/g1_sim_joint_order.yaml').read_text())['joints']
    if list(policy.robot.dof_names)!=sorted(order,key=order.get):
        raise RuntimeError('Live G1 joint order differs from official GR00T simulation contract')
    if seed is not None:
        request=urllib.request.Request(server_url+'/reset',json.dumps({'seed':int(seed)}).encode(),
                                       {'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=10) as response:
            reset=json.load(response)
        if reset.get('seed')!=int(seed):raise RuntimeError('GR00T trial seed was not acknowledged')
        emit('groot_trial_seed',attempt=attempt,server=server_url,**reset)
    chunk=[]
    for step in range(actions):
        if not chunk:
            encoded_at=time.perf_counter()
            buf=io.BytesIO();Image.fromarray(camera.get_rgba()[...,:3].astype(np.uint8)).save(buf,format='PNG',compress_level=1)
            encode_ms=(time.perf_counter()-encoded_at)*1000
            image_capture_time=float(camera.get_current_frame()['rendering_time'])
            if observation_dir:
                path=Path(observation_dir)/f'attempt_{attempt}_chunk_{step:04d}.png';path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(buf.getvalue())
                emit('groot_observation',attempt=attempt,step=step,image=str(path),sha256=hashlib.sha256(buf.getvalue()).hexdigest(),joint_positions=policy.robot.get_joint_positions().tolist(),image_capture_time_s=image_capture_time)
            request=urllib.request.Request(server_url,json.dumps({
                'image':base64.b64encode(buf.getvalue()).decode(),'joint_positions':policy.robot.get_joint_positions().tolist(),
                'instruction':instruction}).encode(),{'Content-Type':'application/json'})
            requested_at=time.perf_counter()
            def infer():
                with urllib.request.urlopen(request,timeout=180) as response:return json.load(response)
            # Keep Homie balancing and physics advancing while the next chunk is computed.
            # Hold locomotion and the last upper-body target; do not freeze simulation time.
            from concurrent.futures import ThreadPoolExecutor
            previous_command=policy.command.copy()
            if wait_command == "stop":policy.command[:]=0
            wait_steps=0
            continued_steps=0
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(infer)
                while not future.done():
                    # The optional diagnostic retains the previous learned base command
                    # for at most 0.2 simulation seconds, then returns to balanced stop.
                    if wait_command == 'continue-bounded':
                        root=policy.robot.get_world_pose()[0]
                        inside=(workspace[0]<root[0]<workspace[1] and workspace[2]<root[1]<workspace[3])
                        continuing=wait_steps<10 and inside
                        policy.command=previous_command.copy() if continuing else np.zeros(3)
                        continued_steps+=int(continuing)
                    advance(.02,'g1_inference_hold');wait_steps+=1
                result=future.result()
            emit('groot_inference_hold',attempt=attempt,step=step,sim_seconds=wait_steps*.02,
                 locomotion_command=wait_command,previous_command=previous_command.tolist(),
                 continued_sim_seconds=continued_steps*.02,
                 observation_image_time_s=image_capture_time)
            chunk=result['actions'][:execution_horizon]
            emit('groot_chunk',attempt=attempt,step=step,execution_horizon=execution_horizon,
                 predicted_actions=len(result['actions']),discarded_tail_actions=max(0,len(result['actions'])-execution_horizon),
                 client_http_wall_ms=(time.perf_counter()-requested_at)*1000,png_encode_wall_ms=encode_ms,**result)
        action=np.asarray(chunk.pop(0))
        if action.shape!=(50,) or not np.isfinite(action).all():raise ValueError('Invalid GR00T action')
        root=policy.robot.get_world_pose()[0]
        # Cover the complete rack-to-conveyor workspace. The old rack-only
        # guard rejected every legitimate carry path before the feed station.
        if not (workspace[0]<root[0]<workspace[1] and workspace[2]<root[1]<workspace[3]):
            policy.command[:]=0;return False,'factory supply workspace guard'
        policy.target[15:]=action[:43][policy.indices][15:]
        policy.command=action[43:46];policy.height=float(action[46]);policy.rpy=action[47:50]
        emit('groot_action',attempt=attempt,step=step,action=action.tolist(),upper_control='learned_GR00T',lower_control='learned_Homie')
        advance(.02,'g1_learned_GR00T')
        if failure_gate is not None:
            reason=failure_gate()
            if reason:
                policy.command[:]=0
                emit('groot_trial_failure',attempt=attempt,step=step,reason=reason)
                return False,reason
        if success_gate is not None:
            if success_gate():policy.command[:]=0;return True,'measured independent placement/release gate'
            continue
        pos=product.get_world_pose()[0]
        if -2.8<pos[0]<-2.2 and abs(pos[1]+2)<.20 and abs(pos[2]-.771307)<.025 and np.linalg.norm(product.get_linear_velocity())<.03 and feed_geometry(product):
            policy.command[:]=0;return True,'physical conveyor feed gate'
    policy.command[:]=0
    return False,'bounded learned trial exhausted; not a general policy benchmark'
