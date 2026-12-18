from __future__ import annotations

import contextlib
import io
import sys
import time

import numpy as np


def load_pi05_policy(checkpoint: str, device: str, *, compile_model: bool | None = None):
    from lerobot.policies.pi05 import PI05Policy

    kwargs = {}
    if compile_model is not None:
        from lerobot.configs.policies import PreTrainedConfig

        config = PreTrainedConfig.from_pretrained(checkpoint)
        config.compile_model = compile_model
        kwargs["config"] = config
    # The pinned upstream loader catches weight-loading exceptions and may
    # return randomly initialized weights. Fail closed instead of evaluating
    # that object as the requested public checkpoint.
    captured = io.StringIO()
    previous_stdout = sys.stdout

    class Tee:
        def write(self, value):
            captured.write(value)
            return previous_stdout.write(value)

        def flush(self):
            previous_stdout.flush()

    with contextlib.redirect_stdout(Tee()):
        policy = PI05Policy.from_pretrained(checkpoint, **kwargs)
    if "All keys loaded successfully!" not in captured.getvalue():
        raise RuntimeError("PI05 did not confirm a complete checkpoint load; refusing evaluation")
    return policy.to(device).eval()


def _as_single_vector_env_observation(value):
    """Match Gym VectorEnv's leading batch dimension for one raw environment."""
    if isinstance(value, dict):
        return {key: _as_single_vector_env_observation(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return np.expand_dims(value, axis=0)
    return value


class PI05Inference:
    def __init__(
        self,
        checkpoint: str,
        device: str = "cuda",
        n_action_steps: int | None = None,
        compile_model: bool | None = None,
    ):
        import torch
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.processor import LiberoProcessorStep, PolicyProcessorPipeline
        from lerobot.utils.constants import ACTION

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.torch = torch
        self.device = device
        self.action_key = ACTION
        self.preprocess_observation = preprocess_observation
        self.env_preprocessor = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
        # LIBERO's v0.6.0 action postprocessor is identity, but keep this stage
        # explicit so the order matches lerobot_eval.
        self.env_postprocessor = PolicyProcessorPipeline(steps=[])
        self.policy = (
            load_pi05_policy(checkpoint, device)
            if compile_model is None
            else load_pi05_policy(checkpoint, device, compile_model=compile_model)
        )
        if n_action_steps is not None:
            chunk_size = int(self.policy.config.chunk_size)
            if not 1 <= int(n_action_steps) <= chunk_size:
                raise ValueError(
                    f"n_action_steps must be in [1, {chunk_size}], got {n_action_steps}"
                )
            self.policy.config.n_action_steps = int(n_action_steps)
        self.n_action_steps = int(self.policy.config.n_action_steps)
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            checkpoint,
            preprocessor_overrides={"device_processor": {"device": device}},
        )
        self.last_replanned = False
        self.replan_calls = 0
        self.policy.reset()

    def reset(self) -> None:
        self.last_replanned = False
        self.replan_calls = 0
        self.policy.reset()

    def select_action(self, observation: dict, task: str) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        # Official lerobot_eval receives observations from Gym VectorEnv. This
        # project uses one raw LiberoEnv, so reproduce only VectorEnv's leading
        # numpy batch dimension before entering the same official processors.
        # This also batches nested robot_state fields. Official PI05 preprocessing
        # normalizes and discretizes state, then tokenizes it with the task.
        # predict_action_chunk() receives that state information in text tokens.
        vector_observation = _as_single_vector_env_observation(observation)
        processed = self.preprocess_observation(vector_observation)
        processed["task"] = [task]
        processed = self.env_preprocessor(processed)
        processed = self.preprocessor(processed)
        action_queue = getattr(self.policy, "_action_queue")
        self.last_replanned = len(action_queue) == 0
        with self.torch.inference_mode():
            action = self.policy.select_action(processed)
        action = self.postprocessor(action)
        action_transition = self.env_postprocessor({self.action_key: action})
        action = action_transition[self.action_key]
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000
        if self.last_replanned:
            self.replan_calls += 1
        if hasattr(action, "detach"):
            action = action.detach().cpu().numpy()
        return np.asarray(action).reshape(-1)[:7].astype(np.float32), latency_ms
