"""Rebuild the unmodified online parser/processor path after notebook inference.

This audit is a separate CPU preprocessing pass, not an inference-time hook.
It must agree with API prompt-token counts before it is reported as verified.
"""
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import argparse
import hashlib
import json
from pathlib import Path

from cosmos_temporal_comparison import dump_json


def main():
    import numpy as np
    from PIL import Image
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.chat_utils import parse_chat_messages
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.hf import resolve_chat_template_content_format, safe_apply_chat_template
    from vllm.tokenizers.registry import cached_tokenizer_from_config
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs
    from vllm.transformers_utils.processor import get_video_processor_cls_name

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["super", "edge"], required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--profile", default="notebook_defaults")
    args = parser.parse_args()
    root, key = latest_output(args.output), args.model
    profile_root=latest_output(root/key/args.profile)
    request = json.loads((profile_root / 'repeat_0/request.json').read_text())
    engine = EngineArgs(model=str(args.model_path), tensor_parallel_size=4 if key == "super" else 1,
                        mm_encoder_tp_mode="data" if key == "super" else "weights",
                        async_scheduling=True, allowed_local_media_path=str(root / "inputs"))
    model_config = engine.create_model_config()
    tokenizer = cached_tokenizer_from_config(model_config)
    params = ChatCompletionRequest(**request).build_chat_params(None, "auto")
    content_format = resolve_chat_template_content_format(
        chat_template=params.chat_template, tools=None, given_format=params.chat_template_content_format,
        tokenizer=tokenizer, model_config=model_config)
    conversation, mm_data, _ = parse_chat_messages(
        request["messages"], model_config, content_format, media_io_kwargs=request.get("media_io_kwargs"),
        mm_processor_kwargs=request.get("mm_processor_kwargs"))
    prompt = safe_apply_chat_template(model_config, tokenizer, conversation,
                                      **params.get_apply_chat_template_kwargs())
    target = new_output(root / key / f'input_audit_{args.profile}')
    dump_json(target / "conversation.json", conversation)
    (target / "formatted_prompt.txt").write_text(tokenizer.decode(prompt) if isinstance(prompt, list) else prompt)
    if isinstance(prompt, list):
        dump_json(target / "pre_mm_prompt_token_ids.json", prompt)
    frames, metadata = mm_data["video"][0]
    dump_json(target / "video_metadata.json", metadata)
    np.save(target / "decoded_frames.npy", frames)
    images = target / "decoded_frames"
    images.mkdir(exist_ok=True)
    frame_hashes = []
    for i, frame in enumerate(frames):
        Image.fromarray(frame).save(images / f"frame_{i:03d}.png")
        frame_hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    if hasattr(processor.info, "parse_mm_data"):
        items = processor.info.parse_mm_data(mm_data)
    else:
        items = processor.info.get_data_parser().parse_mm_data(mm_data)
    result = processor.apply(ProcessorInputs(prompt=prompt, mm_data_items=items,
                                            hf_processor_mm_kwargs=request.get("mm_processor_kwargs", {})), TimingContext(enabled=False))
    ids = result["prompt_token_ids"]
    tensors = result["mm_kwargs"].get_data()
    grid = tensors["video_grid_thw"]
    grid = grid.tolist() if hasattr(grid, "tolist") else [x.tolist() for x in grid]
    responses = [json.loads(p.read_text()) for p in profile_root.glob("*/response.json")]
    matching = bool(responses) and all(r["usage"]["prompt_tokens"] == len(ids) for r in responses)
    sampling = ChatCompletionRequest(**request).to_sampling_params(
        max_tokens=request["max_tokens"], default_sampling_params=model_config.get_diff_sampling_param())
    dump_json(target / "prompt_token_ids.json", ids)
    dump_json(target / "audit.json", {
        "audit_type": "post_inference_reconstruction_of_online_parser_and_processor",
        "video_processor": get_video_processor_cls_name(model_config),
        "decoded_frame_shape": list(frames.shape), "decoded_rgb_sha256": hashlib.sha256(frames.tobytes()).hexdigest(),
        "frame_rgb_sha256": frame_hashes, "video_grid_thw": grid,
        "tensor_shapes": {k: list(v.shape) for k, v in tensors.items() if hasattr(v, "shape")},
        "prompt_token_count": len(ids), "matches_all_api_prompt_token_counts": matching,
        "generation_defaults": model_config.get_diff_sampling_param(),
        "resolved_sampling_parameters": {k: getattr(sampling, k) for k in (
            "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
            "repetition_penalty", "seed", "max_tokens", "min_tokens", "stop", "stop_token_ids")},
        "caveat": "API token-count agreement plus identical pinned parsing path; no inference-time frame hook was installed.",
    })
    if not matching:
        raise ValueError("Audit token count does not match API; inspect template/processor differences")
    print(json.dumps({"model": key, "frames": len(frames), "grid": grid, "tokens": len(ids), "verified_count": matching}), flush=True)


if __name__ == "__main__":
    main()
