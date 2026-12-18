from __future__ import annotations

import argparse

from pi05_robustness.config import ROOT, load_yaml
from pi05_robustness.run_logging import RunLogger


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--config", default=str(ROOT / "configs/experiment.yaml"))
    return result


def configs(args):
    experiment = load_yaml(args.config)
    return experiment, load_yaml(ROOT / "configs/position_sets.yaml")


def run_logger(stage: str, args, **context):
    paths = [
        ROOT / "configs/experiment.yaml",
        ROOT / "configs/position_sets.yaml",
        ROOT / "configs/content.yaml",
    ]
    return RunLogger(stage, config_paths=paths, context={"arguments": vars(args), **context})
