from __future__ import annotations

import argparse
import json

import _bootstrap  # noqa: F401
_bootstrap.PROJECT_ROOT
from embodied_reasoning.common.config import PROJECT_ROOT
from embodied_reasoning.common.io import write_json
from embodied_reasoning.common.runtime import check_torch_cuda, require_huggingface_auth, runtime_snapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="Record runtime, CUDA, package, FFmpeg, and Git details.")
    parser.add_argument("--output", default="outputs/runtime/runtime.json")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-bf16", action="store_true")
    parser.add_argument("--require-hf-auth", action="store_true")
    parser.add_argument("--hf-model-id", default="nvidia/Cosmos3-Edge")
    args = parser.parse_args()
    snapshot = runtime_snapshot(PROJECT_ROOT)
    if args.require_cuda or args.require_bf16:
        try:
            snapshot["torch_cuda_check"] = check_torch_cuda(require_bf16=args.require_bf16)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
    if args.require_hf_auth:
        try:
            require_huggingface_auth(args.hf_model_id)
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        snapshot["huggingface_authenticated"] = True
    destination = PROJECT_ROOT / args.output
    write_json(destination, snapshot)
    print(json.dumps(snapshot, indent=2, ensure_ascii=False))
    print(f"Saved: {destination}")


if __name__ == "__main__":
    main()
