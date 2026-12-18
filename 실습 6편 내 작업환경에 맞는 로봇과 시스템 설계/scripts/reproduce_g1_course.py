"""Train from the supplied demonstrations and evaluate both fixed course suites.

No adapted weights, cached features or historical evaluation outputs are used.
Servers run in a separate foreground terminal; no cloud instance is managed.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from factory.output_paths import prepare_output_directory
import learning_practice as practice

CONFIG = ROOT / 'configs/g1_course_reproduction.json'
VARIANTS = ('normal', 'open_cut_top')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def verify_files(root, files):
    for name, expected in files.items():
        if digest(root / name) != expected:
            raise ValueError('File hash mismatch: ' + str(root / name))


def verify_data(contract):
    data = ROOT / contract['data']
    verify_files(data, contract['dataset_files'])
    manifest = read(data / 'manifest.json')
    episodes = manifest['episodes']
    if len(episodes) != contract['episodes'] or dict(Counter(e['split'] for e in episodes)) != contract['episode_splits']:
        raise ValueError('Dataset episode split mismatch')
    image_root = data if manifest.get('image_root') == 'dataset' else ROOT
    images = {}
    groups = {}
    count = 0
    with (data / 'samples.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            count += 1
            if groups.setdefault(row['source_trajectory_group'], row['split']) != row['split']:
                raise ValueError('Source trajectory appears in both splits')
            path = image_root / row['image']
            if not path.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError('Image outside the project: ' + row['image'])
            if path not in images:
                images[path] = digest(path)
            if images[path] != row['image_sha256']:
                raise ValueError('Missing or changed image: ' + row['image'])
    if count != contract['samples']:
        raise ValueError('Dataset sample count mismatch')
    return {'episodes': len(episodes), 'samples': count, 'verified_images': len(images),
            'episode_splits': contract['episode_splits'], 'dataset_files': contract['dataset_files']}


def cp(path):
    return '/factory/' + str(Path(path).resolve().relative_to(ROOT.resolve()))


def prepare(study):
    if study.exists():
        raise FileExistsError('Choose a new study folder: ' + str(study))
    contract = read(CONFIG)
    proof = verify_data(contract)
    verify_files(ROOT / contract['base_host_path'], contract['base_files'])
    verify_files(ROOT, contract['controller_files'])
    for item in contract['recipes'].values():
        verify_files(ROOT, {item['path']: item['sha256']})
    prepare_output_directory(study)
    # Record the actual code; a changed source requires a new study directory.
    sources = [ROOT / 'experiments/train_g1_adaptation.py', ROOT / 'experiments/g1_adaptation_rollout.py',
               ROOT / 'experiments/g1_policy_server.py', ROOT / 'scripts/reproduce_g1_course.py']
    sources += sorted((ROOT / 'factory').glob('*.py'))
    sources += sorted((ROOT / 'configs').glob('*.yaml'))
    sources += sorted((ROOT / 'configs').glob('*.json'))
    sources += [ROOT / 'scenes/factory_v2.usda']
    source_hashes = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    for split, item in contract['recipes'].items():
        practice.write_new(study / f'g1_{split}.json', read(ROOT / item['path']))
    practice.write_new(study / 'study.json', {'workflow': 'provided_g1_course_data',
        'contract': contract, 'data_verification': proof, 'source_hashes': source_hashes})
    print(json.dumps(proof, indent=2))


def check(study):
    saved = read(study / 'study.json')
    if saved['workflow'] != 'provided_g1_course_data':
        raise ValueError('Use a provided-data study folder')
    verify_files(ROOT, saved['source_hashes'])
    contract = saved['contract']
    verify_files(ROOT, contract['controller_files'])
    for split, item in contract['recipes'].items():
        if read(study / f'g1_{split}.json') != read(ROOT / item['path']):
            raise ValueError('Evaluation recipe changed: ' + split)
    return contract


def train_command(study, contract):
    return ['docker', 'exec', '-e', 'PYTHONUNBUFFERED=1', '-w', '/workspaces/isaaclab_arena',
        'physical-ai-factory-arena', '/isaac-sim/python.sh', '/factory/experiments/train_g1_adaptation.py',
        '--data', '/factory/' + contract['data'], '--initial-checkpoint', contract['base_container_path'],
        '--output', cp(study / 'training'), *contract['training_args']]


def train(study, contract):
    if (study / 'training').exists():
        raise FileExistsError('Training output already exists; choose a new study')
    verify_data(contract)
    verify_files(ROOT / contract['base_host_path'], contract['base_files'])
    command = train_command(study, contract)
    practice.write_new(study / 'training_command.json', command)
    subprocess.run(command, cwd=ROOT, check=True)


def expected_weights(study, contract, label):
    if label == 'before':
        return {k: v for k, v in contract['base_files'].items() if k.endswith('.safetensors')}
    summary = read(study / 'training/summary.json')
    manifest = read(study / 'training/training_manifest.json')
    if summary['status'] != 'completed' or summary['optimizer_updates'] != 600:
        raise ValueError('Complete the 600-update training first')
    required = {'dataset_sha256': contract['dataset_files']['samples.jsonl'],
                'base_weights_sha256': expected_weights(study, contract, 'before'),
                'steps': 600, 'batch_size': 4, 'learning_rate': .00002, 'seed': 771,
                'trained': 'decoder', 'retention_transport': 2., 'retention_release': .05,
                'reuse_feature_cache': None}
    if any(manifest.get(k) != v for k, v in required.items()):
        raise ValueError('Training contract mismatch')
    weights = summary['weights_sha256']
    if not weights:
        raise ValueError('Training checkpoint has no weights')
    verify_files(study / 'training/checkpoint', weights)
    return weights


def serve(study, contract, label, port):
    expected_weights(study, contract, label)
    checkpoint = contract['base_container_path'] if label == 'before' else cp(study / 'training/checkpoint')
    if label == 'before':
        verify_files(ROOT / contract['base_host_path'], contract['base_files'])
    attempt = 1
    folder = study / 'services' / f'{label}_{attempt:03d}'
    while folder.exists():
        attempt += 1
        folder = study / 'services' / f'{label}_{attempt:03d}'
    prepare_output_directory(folder.parent)
    subprocess.run(['docker', 'exec', '-it', '-w', '/workspaces/isaaclab_arena',
        'physical-ai-factory-arena', '/isaac-sim/python.sh', '/factory/experiments/g1_policy_server.py',
        '--checkpoint', checkpoint, '--port', str(port), '--output', cp(folder)], cwd=ROOT, check=True)


def validate_run(run, recipe, weights):
    summary, rows = read(run / 'summary.json'), read(run / 'trials.json')
    if summary.get('status') != 'completed' or summary.get('error') or len(rows) != len(recipe['trials']):
        raise ValueError('Incomplete evaluation: ' + str(run))
    if read(run / 'recipe.json') != recipe or [r['recipe'] for r in rows] != recipe['trials']:
        raise ValueError('Evaluation conditions do not match')
    if read(run / 'model_identity.json')['weights_sha256'] != weights:
        raise ValueError('Wrong model evaluated')
    for row in rows:
        if (row['mode'] != 'policy' or row.get('correction_start') is not None
                or row.get('source_actions') is not None or row.get('terminal_teacher_hold_actions')
                or row['success'] != row.get('autonomous_policy_success')):
            raise ValueError('Evaluation must use autonomous policy only')
    return rows


def evaluate(study, contract, label, server):
    weights = expected_weights(study, contract, label)
    with urllib.request.urlopen(server + '/health', timeout=10) as response:
        identity = json.load(response)
    if not identity.get('ready') or identity.get('weights_sha256') != weights:
        raise ValueError('Start the matching before/after server first')
    for split in contract['recipes']:
        recipe = read(study / f'g1_{split}.json')
        for variant in VARIANTS:
            run = study / 'evaluation' / f'g1_{split}_{label}_{variant}'
            if run.exists():
                validate_run(run, recipe, weights)
                if not (run / 'rollout.mp4').exists():
                    practice.encode(run)
                print('Verified completed evaluation, keeping: ' + str(run), flush=True)
                continue
            practice.sim('g1_adaptation_rollout.py', ['--mode', 'policy', '--variant', variant,
                '--recipe', cp(study / f'g1_{split}.json'), '--max-actions', contract['max_actions'],
                '--policy-url', server, '--output', cp(run)], study / (run.name + '.log'))
            validate_run(run, recipe, weights)
            practice.encode(run)


def report(study, contract):
    records, counts = [], []
    weights = {label: expected_weights(study, contract, label) for label in ('before', 'after')}
    for split in contract['recipes']:
        recipe = read(study / f'g1_{split}.json')
        for label in ('before', 'after'):
            for variant in VARIANTS:
                run = study / 'evaluation' / f'g1_{split}_{label}_{variant}'
                rows = validate_run(run, recipe, weights[label])
                for row in rows:
                    records.append({'split': split, 'model': label, 'variant': variant,
                        'trial': row['trial'], 'seed': row['recipe']['seed'], 'success': row['success'],
                        'reason': row['reason'], 'run': str(run.relative_to(study))})
                counts.append({'split': split, 'model': label, 'variant': variant,
                    'successes': sum(row['success'] for row in rows), 'trials': len(rows),
                    'course_reference_successes': contract['reference_counts'][split][label][variant]})
    # No partial report or historical result is substituted for a missing evaluation.
    with (study / 'comparison.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    result = {'status': 'completed', 'counts': counts, 'evaluations': len(records),
              'course_counts_are_reference_not_acceptance_threshold': True}
    (study / 'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'train', 'serve', 'evaluate', 'report'])
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--label', choices=['before', 'after'])
    parser.add_argument('--port', type=int, default=18769)
    args = parser.parse_args()
    study = args.study.resolve()
    study.relative_to((ROOT / 'outputs/student').resolve())
    if args.command in ('serve', 'evaluate') and args.label is None:
        parser.error('--label is required for serve/evaluate')
    if args.command == 'prepare':
        return prepare(study)
    contract = check(study)
    if args.command == 'train': train(study, contract)
    elif args.command == 'serve': serve(study, contract, args.label, args.port)
    elif args.command == 'evaluate': evaluate(study, contract, args.label, f'http://127.0.0.1:{args.port}')
    else: report(study, contract)


if __name__ == '__main__':
    main()
