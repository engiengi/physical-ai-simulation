"""Consume an already predicted action using the pinned policy's own queue.

The observation is processed again when that queue empties. The execution
length, learned actions, action postprocessing and physics rate stay unchanged.
"""
import time
import numpy as np


def queued_action(inference):
    if not len(inference.policy._action_queue):
        raise ValueError('Empty queue requires a fresh observation')
    started=time.perf_counter()
    with inference.torch.inference_mode():
        action=inference.policy.select_action({})
    action=inference.postprocessor(action)
    action=inference.env_postprocessor({inference.action_key:action})[inference.action_key]
    if inference.device=='cuda':inference.torch.cuda.synchronize()
    if hasattr(action,'detach'):action=action.detach().cpu().numpy()
    inference.last_replanned=False
    return np.asarray(action).reshape(-1)[:7].astype(np.float32),(time.perf_counter()-started)*1000


def configure_action_steps(policy, value):
    """Change execution horizon between episodes without reloading weights."""
    maximum=int(policy.policy.config.chunk_size)
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f'action_steps must be an integer from 1 to {maximum}')
    policy.policy.config.n_action_steps=value
    policy.n_action_steps=value
