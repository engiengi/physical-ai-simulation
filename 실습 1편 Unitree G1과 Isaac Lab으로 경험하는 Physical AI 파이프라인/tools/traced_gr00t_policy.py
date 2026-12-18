"""Instrument the official policy without replacing prediction/chunk execution.

Loaded by policy_runner after Isaac initialization. One environment only so each
returned action maps unambiguously to one episode/control-step and MP4 timeline.
Logging adds wall-clock overhead; this is not a latency benchmark.
"""
import os
import time

from gr00t_trace_io import TraceWriter, numpy_copy
from isaaclab_arena_gr00t.policy.gr00t_closedloop_policy import (
    Gr00tClosedloopPolicy, Gr00tClosedloopPolicyArgs,
)


class TracedGr00tPolicy(Gr00tClosedloopPolicy):
    name = "gr00t_lecture_trace"

    def __init__(self, config):
        if config.num_envs != 1:
            raise ValueError("Lecture trace requires num_envs=1")
        # Refuse an existing output before loading a large model.
        self.trace = TraceWriter(os.environ["GROOT_TRACE_DIR"])
        self.total_step = 0
        self.episode_step = 0
        self.episode = -1
        self.chunk_id = -1
        self.chunk_offset = 0
        self.context = {}
        super().__init__(config)
        self.trace.snapshot("configuration", {
            "policy_joints": self.policy_joints_config,
            "simulation_action_joints": self.robot_action_joints_config,
            "simulation_state_joints": self.robot_state_joints_config,
            "action_chunk_length": self.action_chunk_length,
            "action_horizon": self.policy_config.action_horizon,
            "action_dim": self.action_dim,
            "task_mode": str(self.task_mode),
            "seed": os.environ.get("GROOT_TRACE_SEED"),
            "note": "Instrumented run; returned actions are unchanged. Timing includes logging overhead.",
        })
        self.original_inference = self.policy.get_action
        self.policy.get_action = self._record_inference

    @staticmethod
    def from_args(args):
        return TracedGr00tPolicy(Gr00tClosedloopPolicyArgs.from_cli_args(args))

    def _record_inference(self, observation, *args, **kwargs):
        self.chunk_id += 1
        self.chunk_offset = 0
        prefix = f"chunk_{self.chunk_id:04d}"
        # Snapshot before inference in case the processor mutates its input.
        self.trace.snapshot(prefix + "_input", observation)
        result = self.original_inference(observation, *args, **kwargs)
        self.trace.snapshot(prefix + "_model_output", result[0])
        self.trace.event({"event": "inference", "chunk_id": self.chunk_id,
                          "instruction": self.task_description, **self.context})
        return result

    def get_action_chunk(self, observation, camera_names="robot_head_cam_rgb"):
        result = super().get_action_chunk(observation, camera_names)
        self.trace.snapshot(f"chunk_{self.chunk_id:04d}_environment_command", result)
        return result

    def get_action(self, env, observation):
        if self.episode < 0:
            self.episode = 0
        dt = float(env.unwrapped.step_dt)
        self.context = {"episode": self.episode, "episode_step": self.episode_step,
                        "total_step": self.total_step, "simulation_time_before_step": self.episode_step * dt,
                        "control_dt": dt, "wall_time_unix": time.time()}
        action = super().get_action(env, observation)
        self.trace.event({"event": "returned_action", **self.context,
                          "chunk_id": self.chunk_id, "chunk_offset": self.chunk_offset,
                          "command": numpy_copy(action).tolist(),
                          "note": "Command returned to runner before env.step; not measured joint state."})
        self.total_step += 1
        self.episode_step += 1
        self.chunk_offset += 1
        return action

    def reset(self, env_ids=None):
        super().reset(env_ids)
        # Runner can report an empty reset set; it must not create a new episode.
        if env_ids is not None and len(numpy_copy(env_ids).reshape(-1)) == 0:
            return
        self.trace.event({"event": "reset", "after_episode": self.episode,
                          "total_step": self.total_step})
        self.episode += 1
        self.episode_step = 0
