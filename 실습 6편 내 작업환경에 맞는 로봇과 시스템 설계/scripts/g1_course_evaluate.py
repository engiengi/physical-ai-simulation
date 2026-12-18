"""Independent, monitorable G1 evaluation at explicit poses and action prefixes.

The plan names actual checkpoints. No teacher actions, pose teleports during a
trial, navigation overrides, or success filtering are used. Videos are streamed
to MP4 so recording does not accumulate hundreds of GB of PNG files.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import csv
import json
from pathlib import Path
import signal
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

from g1_course_common import ROOT, cp, read, save, stop_owned, digest
from factory.g1_eval_recovery import retryable_graphics_startup


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=18861)
    a = p.parse_args()
    out = a.output.resolve()
    out.relative_to((ROOT / 'outputs/student').resolve())
    out=new_output(out)
    out.chmod(0o775)
    plan = read(a.plan)
    save(out / 'plan.json', plan)
    recipe = {'purpose': plan['purpose'], 'trials': plan['trials']}
    save(out / 'recipe.json', recipe)
    source_files=[ROOT/'experiments/g1_fresh_audit_rollout.py',ROOT/'experiments/g1_policy_server.py',
                  ROOT/'scenes/factory_v2.usda',*sorted((ROOT/'factory').glob('*.py')),
                  *sorted((ROOT/'configs').glob('*.yaml')),*sorted((ROOT/'configs').glob('*.json'))]
    source_hashes={str(f.relative_to(ROOT)):digest(f) for f in source_files}
    save(out/'runtime_source_sha256.json',source_hashes)
    def check_sources():
        for name,expected in source_hashes.items():
            if digest(ROOT/name)!=expected:raise ValueError('Evaluation source changed: '+name)
    total = len(plan['models']) * len(plan['horizons']) * len(plan['variants']) * len(plan['trials'])
    state = dict(status='running', started_at=time.time(), phase='preflight',
                 completed_trials=0, planned_trials=total, results=[])
    active = server = None
    active_count = 0
    durations = []

    def interrupted(*_):
        raise InterruptedError('Operator interruption')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    def update(phase, folder=None):
        nonlocal active_count
        state.update(phase=phase, updated_at=time.time())
        if folder:
            state['active_output'] = str(folder.relative_to(ROOT))
            if (folder / 'trials.json').exists():
                try:
                    active_count = len(read(folder / 'trials.json'))
                except json.JSONDecodeError:
                    pass
        state['completed_trials'] = len(state['results']) + active_count
        if durations:
            state['remaining_seconds_estimate'] = max(0, total-state['completed_trials']) * sum(durations)/len(durations)
        save(out / 'status.json', state)
        lines = ['# G1 상자 운반 평가', '',
                 f"상태: {state['status']} / 단계: {phase}",
                 f"진행: {state['completed_trials']}/{total}회", '',
                 '|모델|실행 행동 수|상자|seed|전달 성공|직립|종료 이유|',
                 '|---|---:|---|---:|---|---|---|']
        for row in state['results']:
            lines.append(f"|{row['model']}|{row['execution_horizon']}|{row['variant']}|{row['seed']}|{row['success']}|{row['upright_success']}|{row['reason']}|")
        if state.get('error'):
            lines += ['', '실행 오류: '+state['error']]
        (out / '결과요약.md').write_text('\n'.join(lines)+'\n')
        if (out / 'STOP').exists():
            raise InterruptedError('STOP requested')

    def launch(command, folder, container, name, limit):
        nonlocal active
        save(out / (name+'_command.json'), command)
        for attempt in range(3):
            log_path = out / (name+('' if attempt == 0 else f'_startup_retry{attempt}')+'.log')
            with log_path.open('x') as log:
                proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                active = (proc, container, folder)
                started = time.time()
                while proc.poll() is None:
                    update(name, folder)
                    if time.time()-started > limit:
                        raise TimeoutError(name)
                    time.sleep(5)
                active = None
            if proc.returncode == 0:
                return
            if attempt == 2 or not retryable_graphics_startup(folder, log_path.read_text(errors='replace')):
                raise RuntimeError(f'{name}: exit {proc.returncode}; {log_path.name}')
            # No trial has started. Preserve the failed initialization evidence;
            # never retry robot failures or silently replace completed trials.
            archived = out/'startup_failures'/f'{name}_attempt{attempt+1}'
            archived.parent.mkdir(exist_ok=True)
            if folder.exists():shutil.move(str(folder),str(archived))
            state.setdefault('startup_retries',[]).append(dict(name=name,attempt=attempt+1,
                log=log_path.name,reason='graphics initialization crash before any trial'))
            update('recovering_graphics_'+name)
            time.sleep(2)

    try:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', a.port))
        for model in plan['models']:
            check_sources()
            label = model['label']
            if not label.replace('_','').isalnum():
                raise ValueError('Unsafe model label')
            service = out / ('service_'+label)
            command = ['docker','exec','-e','PYTHONHASHSEED=0','-e','PYTHONUNBUFFERED=1','-w','/workspaces/isaaclab_arena',
                       'physical-ai-factory-arena','/isaac-sim/python.sh','/factory/experiments/g1_policy_server.py',
                       '--output',cp(service),'--checkpoint',model['checkpoint'],'--port',str(a.port)]
            save(out / (label+'_server_command.json'), command)
            stream = (out / (label+'_server.log')).open('x')
            proc = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
            server = (proc, stream, service)
            start = time.time()
            while True:
                update('loading_'+label)
                if proc.poll() is not None:
                    raise RuntimeError('Server exited: '+label)
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{a.port}', timeout=2) as response:
                        identity = json.load(response)
                except OSError:
                    if time.time()-start > 600:
                        raise TimeoutError('Model loading')
                    time.sleep(3)
                    continue
                if identity.get('ready') and identity.get('checkpoint') == model['checkpoint']:
                    break
                raise ValueError('Unexpected policy server')
            for horizon in plan['horizons']:
                for variant in plan['variants']:
                    name = f'{label}_h{horizon}_{variant}'
                    folder = out / 'runs' / name
                    command = ['docker','exec','-e','PYTHONHASHSEED=0','-e','PYTHONUNBUFFERED=1','-w','/factory',
                               'physical-ai-factory-dev','/isaac-sim/python.sh','experiments/g1_fresh_audit_rollout.py',
                               '--output',cp(folder),'--recipe',cp(out/'recipe.json'),'--mode','policy',
                               '--variant',variant,'--policy-url',f'http://127.0.0.1:{a.port}',
                               '--max-actions','2500','--execution-horizon',str(horizon),
                               '--production-inspection-environment','--carton-size',*map(str,plan['carton_size_m'])]
                    started = time.time()
                    check_sources()
                    launch(command, folder, 'physical-ai-factory-dev', name, 3600)
                    check_sources()
                    rows = read(folder / 'trials.json')
                    summary = read(folder / 'summary.json')
                    if summary['status'] != 'completed' or [r['recipe'] for r in rows] != recipe['trials']:
                        raise ValueError('Incomplete evaluation')
                    if read(folder/'model_identity.json')['weights_sha256'] != identity['weights_sha256']:
                        raise ValueError('Model identity mismatch')
                    for row in rows:
                        if (row['infrastructure_error'] or row['mode'] != 'policy' or row['source_actions'] is not None
                                or row['correction_start'] is not None or row['terminal_teacher_hold_actions']):
                            raise ValueError('Invalid autonomous-policy trial')
                        state['results'].append(dict(model=label, execution_horizon=horizon, variant=variant,
                            seed=row['recipe']['seed'], success=row['success'],
                            upright_success=bool(row['success'] and row['final_upright_cosine']>=.9),
                            reason=row['reason'], actions=row['actions'], output=str(folder.relative_to(ROOT)),
                            weights_sha256=identity['weights_sha256']))
                    active_count = 0
                    durations.extend([(time.time()-started)/len(rows)]*len(rows))
                    video = folder / 'rollout.mp4'
                    subprocess.run(['ffmpeg','-nostdin','-hide_banner','-loglevel','error','-n',
                        '-i',str(folder/'rollout_raw.mp4'),'-an','-c:v','libx264','-threads','2','-crf','20',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)], check=True, timeout=300)
                    info = json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames',
                        '-select_streams','v:0','-show_entries','stream=nb_read_frames,width,height,r_frame_rate',
                        '-of','json',str(video)]))['streams'][0]
                    if int(info['nb_read_frames']) != summary['recorded_frames']:
                        raise ValueError('Video frame count mismatch')
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(video),'-f','null','-'], check=True, timeout=300)
                    save(folder/'video_verification.json',info)
                    update('verified_'+name)
            stop_owned('physical-ai-factory-arena', service)
            proc.wait(timeout=45)
            stream.close()
            server = None
        state.update(status='completed', finished_at=time.time())
    except BaseException as exc:
        state.update(status='failed', error=repr(exc))
        raise
    finally:
        if active:
            proc, container, folder = active
            if proc.poll() is None:
                stop_owned(container, folder)
                proc.wait(timeout=45)
        if server:
            proc, stream, service = server
            stop_owned('physical-ai-factory-arena', service)
            proc.wait(timeout=45)
            stream.close()
        state['owned_gpu_processes_stopped'] = True
        update(state['status'])
        with (out/'results.csv').open('w',newline='') as f:
            keys=['model','execution_horizon','variant','seed','success','upright_success','reason','actions','output']
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
            writer.writeheader();writer.writerows(state['results'])


if __name__ == '__main__':
    main()
