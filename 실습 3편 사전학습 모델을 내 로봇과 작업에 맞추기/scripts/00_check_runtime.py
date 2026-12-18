#!/usr/bin/env python
from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys

import numpy as np

from pi05_robustness.config import ROOT, load_yaml
from pi05_robustness.run_logging import RunLogger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-checkpoint", action="store_true")
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with RunLogger(
        "runtime_check",
        config_paths=[ROOT / "configs/experiment.yaml"],
        context={"arguments": vars(args)},
    ) as log:
        run(args, log)


def run(args, log):
    config = load_yaml(ROOT / "configs/experiment.yaml")
    policy = None
    inference_observation = None
    inference_task = None
    report = {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "imports": {},
    }
    for name in ("torch", "mujoco", "lerobot", "libero", "robosuite"):
        try:
            module = importlib.import_module(name)
            report["imports"][name] = {"ok": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as error:
            report["imports"][name] = {"ok": False, "error": repr(error)}
        log.event("import_checked", package=name, **report["imports"][name])
    try:
        import torch

        report["torch"] = {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception:
        pass
    if args.load_checkpoint:
        try:
            from pi05_robustness.policies import PI05Inference

            policy = PI05Inference(config["checkpoint"], args.device)
            report["checkpoint"] = {"ok": True, "type": type(policy.policy).__name__}
        except Exception as error:
            report["checkpoint"] = {"ok": False, "error": repr(error)}
    if args.check_env:
        try:
            from pi05_robustness.envs import make_env
            from pi05_robustness.observation import policy_observation

            env = make_env(
                config["suite"],
                config["task_query"],
                config.get("task_id"),
                image_size=256,
                settle_steps=config.get("settle_steps", 15),
            )
            try:
                obs, _ = env.reset(seed=config["seed"])
                mapped = policy_observation(obs, env.task_description)
                report["contract"] = {"ok": True} | {
                    key: list(value.shape) if hasattr(value, "shape") else type(value).__name__
                    for key, value in mapped.items()
                }
                report["contract"]["action"] = [7]
                inference_observation = obs
                inference_task = env.task_description
            finally:
                env.close()
        except Exception as error:
            report["contract"] = {"ok": False, "error": repr(error)}
    if policy is not None and inference_observation is not None:
        try:
            action, latency_ms = policy.select_action(inference_observation, inference_task)
            report["inference"] = {
                "ok": bool(action.shape == (7,) and np.isfinite(action).all()),
                "action_shape": list(action.shape),
                "action": action.tolist(),
                "latency_ms": latency_ms,
            }
        except Exception as error:
            report["inference"] = {"ok": False, "error": repr(error)}
    output = ROOT / "outputs/reports/runtime_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.event("runtime_report", report=report)
    log.artifact(output, kind="runtime_report_json")
    print(json.dumps(report, indent=2))
    failures = [
        f"import:{name}" for name, result in report["imports"].items() if not result.get("ok", False)
    ]
    if args.load_checkpoint and not report.get("checkpoint", {}).get("ok", False):
        failures.append("checkpoint")
    if args.check_env and not report.get("contract", {}).get("ok", False):
        failures.append("environment_contract")
    if args.load_checkpoint and args.check_env and not report.get("inference", {}).get("ok", False):
        failures.append("inference")
    if failures:
        raise RuntimeError(f"Runtime check failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
