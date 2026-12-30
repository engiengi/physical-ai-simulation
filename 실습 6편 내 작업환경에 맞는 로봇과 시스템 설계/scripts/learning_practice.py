"""Learner collection/evaluation workflow; model servers stay in their own terminal."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output, latest_runs

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from factory.output_paths import prepare_output_directory


def read(path):
    return json.loads(latest_output(path).read_text())


def write_new(path, value):
    if path.exists():path=new_output(path,directory=False,create=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
    return path


def prepare(study, pi05_only=False, protocol_path=None):
    study=new_output(study)
    prepare_output_directory(study)
    prepare_output_directory(ROOT/'outputs/student/services')
    protocol = read(latest_output(protocol_path) if protocol_path else ROOT/'configs/pi05_adaptation_study_v2.json')
    from factory.learner_settings import number
    if not protocol.get('demonstration_conditions') or not protocol.get('test_conditions'):raise ValueError('Collection and test conditions required')
    for row in protocol['demonstration_conditions']:
        if row['split'] not in ('train','validation'):raise ValueError('Unknown collection split')
        if len(row['offset_m_yaw_rad'])!=3:raise ValueError('Expected x/y/yaw')
        for value in row['offset_m_yaw_rad'][:2]:number(value,-.025,.025,'offset')
        number(row['offset_m_yaw_rad'][2],-.14,.14,'yaw')
        number(row['light_scale'],.5,1.5,'light_scale')
    protocol['source_scene'] = str(study.relative_to(ROOT)/'scene')
    write_new(study/'pi05_protocol.json', protocol)
    if pi05_only:
        write_new(study/'study.json', {'format_version': 1,
            'pi05_action_budget': 650, 'evaluation_teacher_enabled': False,
            'conditions_sha256': {'pi05_protocol.json': hashlib.sha256(
                (study/'pi05_protocol.json').read_bytes()).hexdigest()}})
        return
    source = read(ROOT/'configs/g1_online_failure_open_cut_top_v3.json')['trials'][:6]
    keys = ('seed', 'robot_xy_offset_m', 'robot_yaw_offset_rad', 'source_group',
            'split', 'lower_seconds', 'crouch_height_m')
    rows = [{k: r[k] for k in keys} for r in source]
    write_new(study/'g1_collection.json', {'trials': rows})
    # Development conditions can later supply correction data. Holdout stays untouched.
    for dest, name in [('g1_development', 'g1_adaptation_development_v4'),
                       ('g1_holdout', 'g1_adaptation_evaluation_v4')]:
        write_new(study/(dest+'.json'), {'trials': read(ROOT/'configs'/f'{name}.json')['trials']})
    write_new(study/'study.json', {'format_version': 1, 'g1_action_budget': 2500,
        'pi05_action_budget': 650, 'evaluation_teacher_enabled': False,
        'conditions_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(study.glob('*_*.json'))}})


def check(study):
    identity = read(study/'study.json')
    for name, digest in identity['conditions_sha256'].items():
        if hashlib.sha256((study/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Fixed conditions changed: '+name)


def container_path(path):
    return '/factory/'+str(latest_output(path).resolve().relative_to(ROOT))


def sim(script, args, log):
    log=new_output(log,directory=False)
    with log.open('w') as stream:
        subprocess.run(['docker', 'exec', '-e', 'ISAACSIM_HOST='+os.environ.get('ISAACSIM_HOST',''), '-w', '/factory', 'physical-ai-factory-dev',
                        '/isaac-sim/python.sh', 'experiments/'+script, *map(str, args)],
                       cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def encode(run):
    run=latest_output(run)
    summary = read(run/'summary.json')
    if summary.get('error') or summary.get('status') == 'stopped':
        raise RuntimeError('Incomplete run; inspect '+str(run/'summary.json'))
    if not (run/'frames/000000.png').exists():
        return
    fps = summary.get('video_fps', 20)
    subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n',
                    '-framerate', str(fps), '-i', str(run/'frames/%06d.png'),
                    '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p',
                    '-crf', '20', '-movflags', '+faststart', str(new_output(run/'rollout.mp4',directory=False,create=False))], check=True)


def collect_pi05(study, preview=False):
    scene = study/'scene'
    if not (scene/'summary.json').exists():
        sim('industrial_loading_cell.py', ['--prepare-only', '--g1', '--inspection',
            '--sensor-handoffs', '--supply-contact-evidence', '--production-fixtures',
            '--wide-jaws', '--large-tote', '--arm-height-offset', '.12',
            '--carton-size', '.2', '.2', '.2', '--output', container_path(scene)], study/'scene.log')
    run = new_output(study/('pi05_preview' if preview else 'pi05_data'),create=False)
    protocol = study/'pi05_protocol.json'
    if preview:
        value = read(protocol);value['demonstration_conditions'] = value['demonstration_conditions'][:1]
        protocol = new_output(study/'pi05_preview_protocol.json',directory=False,create=False);write_new(protocol, value)
    sim('collect_cube_demonstrations.py', ['--source', container_path(scene),
        '--output', container_path(run), '--episodes', len(read(protocol)['demonstration_conditions']),
        '--study-protocol', container_path(protocol), *(['--livestream'] if preview else [])], study/(run.name+'.log'))
    encode(run)


def collect_g1(study, server, preview=False):
    recipe = study/'g1_collection.json'
    if preview:
        recipe = study/'g1_preview_recipe.json'
        write_new(recipe, {'trials': read(study/'g1_collection.json')['trials'][:1]})
    for variant in (['normal'] if preview else ['normal', 'open_cut_top']):
        name = ('g1_preview_' if preview else 'g1_collection_')+variant
        new_output(study/name,create=False)
        sim('g1_online_failure_collection.py', ['--recipe', container_path(recipe),
            '--mode', 'policy-correction', '--variant', variant, '--policy-url', server,
            '--production-inspection-environment',
            '--max-actions', 2500, '--output', container_path(study/name)], study/(name+'.log'))
        encode(study/name)
        rows=read(study/name/'trials.json')
        usable=sum(bool(r['success'] and r.get('final_upright_cosine',-1)>=.9) for r in rows)
        print(json.dumps({'run':name,'completed_trials':len(rows),
                          'upright_successful_demonstrations':usable,
                          'autonomous_successes':sum(bool(r.get('autonomous_policy_success')) for r in rows),
                          'next_step':'continue_collection' if usable else 'review_failure_before_collecting_more'},indent=2))


def seal(study, round2=False):
    runs = [study/(('g1_correction_' if round2 else 'g1_collection_')+v)
            for v in ['normal', 'open_cut_top']]
    runs = [latest_output(r) for r in runs if latest_output(r/'trials.json').exists()]
    if not runs:raise ValueError('No completed collection runs')
    if not round2 and len(runs) != 2:
        raise ValueError('Collect both normal and open_cut_top before sealing')
    for run in runs:
        expected = len(read(run/'recipe.json')['trials'])
        summary = read(run/'summary.json')
        if summary.get('error') or summary.get('status') != 'completed' or len(read(run/'trials.json')) != expected:
            raise ValueError('Collection is incomplete: '+str(run))
    python = Path(os.environ.get('PI_PY', ROOT.parent/'실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기/LeRobot_env/bin/python'))
    if not python.is_file():
        raise FileNotFoundError('Prepare the PI05 Python environment from manual section 1.4 first')
    command = [str(python), str(ROOT/'scripts/prepare_g1_adaptation_data.py'),
               '--collection-only', '--output', str(new_output(study/('g1_data_round2' if round2 else 'g1_data'),create=False)),
               '--min-upright-cosine', '.9', '--max-image-age', '.025',
               '--action-bounds', 'configs/g1_original_action_bounds.json',
               '--collection-runs', *map(str, runs)]
    if round2:command += ['--base-data', str(latest_output(study/'g1_data'))]
    subprocess.run(command, cwd=ROOT, check=True)


def evaluate(study, model, label, server, split='development', live=False, case_index=0, action_steps=10):
    if live and model!='pi05':raise ValueError('Use g1_course.py live for G1')
    if model == 'pi05':
        run = new_output(study/'evaluation'/('pi05_'+label),create=False)
        protocol=study/'pi05_protocol.json'
        episodes=12
        if live:
            value=read(protocol)
            if not 0<=case_index<len(value['test_conditions']):raise ValueError('case-index outside test conditions')
            value['test_conditions']=[value['test_conditions'][case_index]]
            protocol=write_new(study/('live_'+label+'_protocol.json'),value);episodes=1
        write_new(run.with_name(run.name+'_condition.json'),dict(test_conditions=read(protocol)['test_conditions'],action_steps=action_steps))
        sim('evaluate_cube_policy.py', ['--source', container_path(study/'scene'),
            '--output', container_path(run), '--episodes', episodes, '--steps', 650,
            '--production-fixtures', '--study-protocol', container_path(protocol),
            '--server', server,'--action-steps',action_steps,'--no-record-video',
            *(['--livestream','--wait-for-start','--hold-gui'] if live else [])], study/f'evaluate_pi05_{label}.log')
        encode(run)
    else:
        for variant in ['normal', 'open_cut_top']:
            run = new_output(study/'evaluation'/f'g1_{split}_{label}_{variant}',create=False)
            sim('g1_adaptation_rollout.py', ['--mode', 'policy', '--variant', variant,
                '--recipe', container_path(study/f'g1_{split}.json'), '--max-actions', 2500,
                '--production-inspection-environment', '--camera-latency', 'zero',
                '--policy-url', server, '--output', container_path(run)], study/(run.name+'.log'))
            encode(run)


def correction_recipes(study):
    paths = []
    for variant in ['normal', 'open_cut_top']:
        run = study/'evaluation'/f'g1_development_after_{variant}'
        rows = []
        for result in read(run/'trials.json'):
            if result['success']:continue
            row = dict(result['recipe'], split='train',
                source_group='development_'+str(result['recipe']['seed']),
                parent_failure={'run': str(run.relative_to(ROOT)), 'trial': result['trial'],
                                'reason': result['reason']}, lower_seconds=5., crouch_height_m=.64)
            rows.append(row)
        if rows:
            path = study/f'g1_correction_recipe_{variant}.json'
            write_new(path, {'trials': rows});paths.append((variant, path))
    return paths


def correct(study, server):
    recipes=correction_recipes(study)
    if not recipes:
        print('All development trials succeeded. Skip retraining and evaluate the held-out conditions.')
        return
    accepted=0
    for variant, recipe in recipes:
        run = new_output(study/('g1_correction_'+variant),create=False)
        sim('g1_online_failure_collection.py', ['--recipe', container_path(recipe),
            '--mode', 'policy-correction', '--variant', variant, '--policy-url', server,
            '--production-inspection-environment',
            '--max-actions', 2500, '--output', container_path(run)], study/(run.name+'.log'))
        encode(run)
        accepted+=sum(r['success'] for r in read(run/'trials.json'))
    if not accepted:
        print('No successful corrective demonstration. Inspect the failures before collecting again.')
        return
    seal(study, round2=True)


def report(study):
    study = latest_output(study)
    selected = latest_runs(study/'evaluation')
    rows, conditions, g1_conditions = [], {}, {}
    for name, run in selected.items():
        if not name.startswith(('pi05_', 'g1_')):
            continue
        # The run is already selected. Never follow a child pointer into another run.
        path = run/'summary.json'
        if not path.is_file():
            raise ValueError('Evaluation is incomplete: '+str(run))
        summary = json.loads(path.read_text())
        trials = summary.get('trials', summary.get('results', []))
        if name.startswith('pi05_'):
            protocol = run/'study_protocol.json'
            sidecar = run.with_name(run.name+'_condition.json')
            if not protocol.is_file() or not sidecar.is_file():
                raise ValueError('Missing evaluation conditions: '+str(run))
            declared = json.loads(sidecar.read_text())
            tests = json.loads(protocol.read_text())['test_conditions']
            if declared.get('test_conditions') != tests or 'action_steps' not in declared:
                raise ValueError('Evaluation conditions differ: '+str(run))
            expected = len(tests)
            for index, trial in enumerate(trials):
                if index >= expected or trial.get('episode') != index or trial.get('seed') != tests[index]['policy_seed'] or trial.get('condition') != tests[index]:
                    raise ValueError('Evaluation trial conditions differ: '+str(run))
            scene = run/'condition.json'
            if not scene.is_file():
                raise ValueError('Missing scene conditions: '+str(run))
            scene = json.loads(scene.read_text())
            if scene.get('action_steps') != declared['action_steps']:
                raise ValueError('Recorded action steps differ: '+str(run))
            fixed_scene = {k: v for k, v in scene.items()
                           if k not in ('server', 'source_scene', 'record_video')}
            conditions[name] = dict(declared, scene=fixed_scene)
        else:
            recipe = run/'recipe.json'
            if not recipe.is_file():
                raise ValueError('Missing evaluation recipe: '+str(run))
            recipe_trials = json.loads(recipe.read_text())['trials']
            expected = len(recipe_trials)
            for index, trial in enumerate(trials):
                if index >= expected or trial.get('trial') != index or trial.get('recipe') != recipe_trials[index]:
                    raise ValueError('Evaluation trial recipe differs: '+str(run))
            _, split, label, variant = name.split('_', 3)
            g1_conditions.setdefault((split, variant), {})[label] = recipe_trials
        if (summary.get('error') or summary.get('status') not in ('completed', 'succeeded', 'failed')
                or len(trials) != expected or expected == 0):
            raise ValueError('Evaluation is incomplete: '+str(run))
        for trial in trials:
            if not isinstance(trial.get('success'), bool) or 'reason' not in trial:
                raise ValueError('Incomplete trial result: '+str(run))
            rows.append({'run':run.name,'trial':trial.get('trial',trial.get('episode')),
                         'seed':trial.get('seed',trial.get('recipe',{}).get('seed')),
                         'success':trial['success'],'reason':trial['reason']})
    if conditions:
        if 'pi05_before' not in conditions or not any(k in conditions for k in ('pi05_after', 'pi05_round2')):
            raise ValueError('PI05 before/after evaluations are required')
        for name, condition in conditions.items():
            if condition != conditions['pi05_before']:
                raise ValueError('PI05 before/after conditions differ; use the same case-index and action-steps')
    for labels in g1_conditions.values():
        if 'before' not in labels or not any(k in labels for k in ('after', 'round2')):
            raise ValueError('G1 before/after evaluations are required')
        if any(value != labels['before'] for value in labels.values()):
            raise ValueError('G1 before/after recipes differ')
    if not rows:
        raise ValueError('No completed evaluations')
    with new_output(study/'comparison.csv',directory=False).open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({run:{'successes':sum(r['success'] for r in rows if r['run']==run),
                           'episodes':sum(r['run']==run for r in rows)} for run in sorted({r['run'] for r in rows})},indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','preview','collect','seal','evaluate','correct','report'])
    p.add_argument('--study',required=True,type=Path);p.add_argument('--model',choices=['pi05','g1'],default='pi05')
    p.add_argument('--server');p.add_argument('--label',choices=['before','after','round2'],default='before')
    p.add_argument('--split',choices=['development','holdout'],default='development')
    p.add_argument('--protocol',type=Path,help='Collection protocol made with learner_experiment.py')
    p.add_argument('--live',action='store_true',help='Run one PI05 condition in the live simulator')
    p.add_argument('--case-index',type=int,default=0)
    p.add_argument('--action-steps',type=int,choices=range(1,51),default=10)
    p.add_argument('--pi05-only',action='store_true',help='Prepare the arm protocol; G1 uses g1_course.py')
    a=p.parse_args();study=a.study.resolve();study.relative_to(ROOT/'outputs')
    if a.command == 'preview' and a.model == 'pi05':
        from factory.live_practice import require_stream_host
        require_stream_host(p)
    if a.command=='prepare':return prepare(study,a.pi05_only,a.protocol)
    study=latest_output(study)
    check(study)
    server=a.server or ('http://127.0.0.1:18765' if a.model=='pi05' else 'http://127.0.0.1:18769')
    if a.command in ['collect','preview']:
        if a.model=='pi05':collect_pi05(study,a.command=='preview')
        else:collect_g1(study,server,a.command=='preview')
    elif a.command=='seal':seal(study)
    elif a.command=='evaluate':evaluate(study,a.model,a.label,server,a.split,a.live,a.case_index,a.action_steps)
    elif a.command=='correct':correct(study,server)
    else:report(study)


if __name__=='__main__':main()
