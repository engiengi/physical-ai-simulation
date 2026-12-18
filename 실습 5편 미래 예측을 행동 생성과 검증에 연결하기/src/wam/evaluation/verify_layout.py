"""Check packaged evidence hashes and available prepared observations (no GPU inference)."""
import argparse
import json
from pathlib import Path

from wam.cli import ROOT, catalog
from wam.reporting.package import digest


def verify():
    errors, bundles, observations = [], {}, {}
    for path in sorted((ROOT / 'outputs/final').glob('*/manifest.json')):
        manifest = json.loads(path.read_text())
        for row in manifest['files']:
            for field in ('path', 'native_path'):
                evidence = path.parent / row[field]
                if not evidence.is_file() or digest(evidence) != row['sha256']:
                    errors.append(f'Invalid {field}: {evidence}')
        bundles[path.parent.name] = len(manifest['files'])
    from wam.common.observation import load_observation
    for path in sorted((ROOT / 'data/prepared').rglob('observation.json')):
        try:
            obs = load_observation(path)
            observations[str(path.relative_to(ROOT))] = {k: list(v.shape) for k, v in obs.cameras.items()}
            sources = obs.manifest.get('source_videos', [])
            for spec in sources.values() if isinstance(sources, dict) else sources:
                name = spec if isinstance(spec, str) else spec['path']
                if not (path.parent / name).is_file(): errors.append(f'Missing source video: {path.parent / name}')
        except Exception as exc:
            errors.append(f'{path}: {type(exc).__name__}: {exc}')
    absent = {key: spec['observation'] for key, spec in catalog().items()
              if spec.get('observation') and not (ROOT / spec['observation']).is_file()}
    return {'root': str(ROOT), 'final_bundles': bundles, 'decoded_observations': observations,
            'inputs_not_prepared_on_this_machine': absent, 'errors': errors,
            'note': 'No model inference. Missing machine-specific inputs are reported separately from corrupted existing inputs.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['errors']: raise SystemExit(1)


if __name__ == '__main__': main()
