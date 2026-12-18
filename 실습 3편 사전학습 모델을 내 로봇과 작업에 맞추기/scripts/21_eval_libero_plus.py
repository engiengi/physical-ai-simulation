"""Freeze the official subset, inspect observations, then run paired evaluations."""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import json
from pathlib import Path

from pi05_robustness.config import ROOT, load_yaml
from pi05_robustness.plus_manifest import build_manifest, validate_manifest, write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["manifest", "preflight", "run", "report"])
    parser.add_argument("--config", default="configs/libero_plus.yaml")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--action-steps", type=int, nargs="+", help="Run a subset of the predeclared lengths")
    parser.add_argument("--limit", type=int, help="Smoke test only; excluded from final completeness claim")
    parser.add_argument('--resume',action='store_true',help='Continue the current evaluation; completed episodes are reused')
    args = parser.parse_args()
    config = load_yaml(args.config)
    root = ROOT / "external/LIBERO-plus/libero/libero"
    output = args.output or ROOT / "outputs" / config["run_id"]
    if args.phase == "manifest":
        output=new_output(output)
        manifest = build_manifest(config, root)
        write_once(output / "manifest.json", manifest)
        print(json.dumps({k: v for k, v in manifest.items() if k != "cases"}, indent=2))
        return
    output=latest_output(output)
    manifest = json.loads((output / "manifest.json").read_text())
    validate_manifest(manifest)
    from pi05_robustness.plus_evaluation import preflight, report, run
    if args.phase == "preflight":
        preflight(manifest, root, output, args.limit)
    elif args.phase == "run":
        if not args.checkpoint or not (Path(args.checkpoint) / "model.safetensors").is_file():
            parser.error("--checkpoint must be a local snapshot of the declared revision")
        run(manifest, root, output, args.checkpoint, args.limit, args.action_steps, resume=args.resume)
    else:
        print(json.dumps(report(manifest, output), indent=2))


if __name__ == "__main__":
    main()
