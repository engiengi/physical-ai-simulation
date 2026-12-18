from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
_bootstrap.PROJECT_ROOT
from embodied_reasoning.cosmos.runner import run_cosmos


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Cosmos 3 Edge Reasoner task.")
    parser.add_argument("--task", required=True)
    parser.add_argument("--vision", required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--python-executable")
    parser.add_argument("--checkpoint-path")
    parser.add_argument("--prompt", help="Use this exact prompt instead of a configured template.")
    parser.add_argument("--prompts-config", default="configs/prompts_extended.yaml")
    parser.add_argument(
        "--parse-mode",
        choices=["object", "temporal_segments", "plausibility_choice", "none"],
        default="object",
    )
    parser.add_argument("--video-fps", type=float)
    parser.add_argument("--plain-text", action="store_true", help="Deprecated alias for --parse-mode none.")
    args = parser.parse_args()
    result = run_cosmos(
        task=args.task,
        vision_path=args.vision,
        instruction=args.instruction,
        output_dir=args.output_dir,
        python_executable=args.python_executable,
        checkpoint_path=args.checkpoint_path,
        prompt_override=args.prompt,
        prompts_config=args.prompts_config,
        parse_mode="none" if args.plain_text else args.parse_mode,
        video_fps=args.video_fps,
    )
    print(f"parse_status={result.parse_status}")


if __name__ == "__main__":
    main()
