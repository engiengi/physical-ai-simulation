"""Portable entry point for the recorded three-seed official notebook comparison."""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

from cosmos_official_notebook import IMAGE, prepare

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/cosmos_temporal_comparison.json'


def serve_command(model, output, tensor_parallel_size=1):
    checkpoint = ROOT / 'models/cosmos_comparison' / model
    config = json.loads(CONFIG.read_text())
    command = ['docker', 'run', '-d', '--name', f'cosmos-course-{model}',
               '--gpus', 'all', '--ipc', 'host', '-v', f'{ROOT}:{ROOT}',
               '-v', f'{ROOT / ".cache/vllm"}:/root/.cache/vllm',
               '-p', '127.0.0.1:8001:8000', IMAGE, str(checkpoint),
               '--served-model-name', config['models'][model]['model_id'],
               '--tensor-parallel-size', str(tensor_parallel_size),
               '--async-scheduling', '--gpu-memory-utilization', '0.80',
               '--dtype', config['engine']['dtype'],
               '--max-model-len', str(config['engine']['max_model_len']),
               '--max-num-seqs', str(config['engine']['max_num_seqs']),
               '--max-num-batched-tokens', str(config['engine']['max_num_batched_tokens']),
               '--enforce-eager', '--skip-mm-profiling',
               '--allowed-local-media-path', str(output / 'inputs')]
    if model == 'super':
        command += ['--mm-encoder-tp-mode', 'data']
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'serve', 'run', 'report'])
    parser.add_argument('--output', default='outputs/student/cosmos_compare_01')
    parser.add_argument('--model', choices=['super', 'edge'])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--tensor-parallel-size', type=int, default=1, choices=[1, 2, 4])
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.relative_to(ROOT / 'outputs')
    if args.command != 'prepare':output=latest_output(output)
    if args.command in {'serve', 'run'} and not args.model:
        parser.error('--model is required')
    if args.dry_run:
        if args.command != 'serve':
            parser.error('--dry-run is available for serve')
        print(shlex.join(serve_command(args.model, output, args.tensor_parallel_size)))
        return
    if args.command == 'prepare':
        config = json.loads(CONFIG.read_text())
        video = ROOT / 'data/official/cosmos/temporal_localization_1.mp4'
        video.parent.mkdir(parents=True, exist_ok=True)
        if not video.exists():
            with urllib.request.urlopen(config['source_url'], timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != config['source_sha256']:
                raise ValueError('Source checksum mismatch; no video saved')
            video.write_bytes(data)
        prepare(output, CONFIG, video)
        print(f'Prepared {latest_output(output).relative_to(ROOT)}')
    elif args.command == 'serve':
        checkpoint = ROOT / 'models/cosmos_comparison' / args.model
        if not (checkpoint / 'config.json').is_file():
            parser.error('Download the pinned checkpoint first; see 실습4편_실행매뉴얼.pdf §2.5')
        if not (output / 'experiment_config.json').is_file():
            parser.error('Run prepare first')
        command = serve_command(args.model, output, args.tensor_parallel_size)
        runtime = output / 'runtime'
        runtime.mkdir(exist_ok=True)
        (runtime / f'{args.model}_command.txt').write_text(shlex.join(command) + '\n')
        subprocess.run(command, check=True)
    elif args.command == 'run':
        script = ROOT / 'experiments/cosmos_official_notebook.py'
        subprocess.run(['docker', 'exec', f'cosmos-course-{args.model}', 'python3',
                        str(script), 'run', '--output', str(output), '--model', args.model,
                        '--api', 'http://127.0.0.1:8000/v1', '--profile', 'common_sampling',
                        '--repetitions', '3'], check=True)
        subprocess.run(['docker', 'exec', f'cosmos-course-{args.model}', 'python3',
                        str(ROOT / 'experiments/audit_cosmos_official_input.py'),
                        '--output', str(output), '--model', args.model,
                        '--profile', 'common_sampling', '--model-path',
                        str(ROOT / 'models/cosmos_comparison' / args.model)], check=True)
    else:
        rows = []
        for model in ['super', 'edge']:
            for seed in range(3):
                result = json.loads(latest_output(output / model / 'common_sampling' /
                                     f'repeat_{seed}/result.json').read_text())
                rows.append({'model': model, 'seed': result['requested_seed'],
                             'segments': result['answer_segment_count'],
                             'format_valid': result['answer_format']['valid'],
                             'latency_seconds': result['latency_seconds']})
        audits = [json.loads(latest_output(output / m / 'input_audit_common_sampling/audit.json').read_text())
                  for m in ['super', 'edge']]
        if not all(a['matches_all_api_prompt_token_counts'] for a in audits):
            raise ValueError('Input audit does not match API tokens')
        if audits[0]['frame_rgb_sha256'] != audits[1]['frame_rgb_sha256']:
            raise ValueError('Two models received different decoded RGB frames')
        with new_output(output/'results.csv',directory=False).open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps({'matched_input_frames': True, 'runs': rows}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
