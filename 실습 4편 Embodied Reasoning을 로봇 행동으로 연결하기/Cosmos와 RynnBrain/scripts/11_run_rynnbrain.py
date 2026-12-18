from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
_bootstrap.PROJECT_ROOT
from embodied_reasoning.rynnbrain.runner import run_rynnbrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one RynnBrain 1.1-2B localization task.")
    parser.add_argument(
        "--task",
        required=True,
        choices=[
            "object_grounding",
            "affordance_image",
            "affordance_video",
            "trajectory_image",
            "trajectory_video",
            "contact_point",
        ],
    )
    parser.add_argument("--vision", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--prompt", help="Use this exact prompt instead of a configured template.")
    parser.add_argument("--prompts-config", default="configs/prompts_extended.yaml")
    args = parser.parse_args()
    result = run_rynnbrain(
        task=args.task,
        vision_path=args.vision,
        instruction=args.instruction,
        output_dir=args.output_dir,
        model_path=args.model_path,
        prompt_override=args.prompt,
        prompts_config=args.prompts_config,
    )
    print(f"parse_status={result.parse_status}")


if __name__ == "__main__":
    main()
