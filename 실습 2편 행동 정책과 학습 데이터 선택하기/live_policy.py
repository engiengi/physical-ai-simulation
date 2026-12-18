#!/usr/bin/env python3
"""Single-task policy lesson: native MuJoCo GUI, live cameras and explicit reset."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output

from student_review import checkpoint_identity

import argparse
import os
import json
import hashlib
import time
import datetime
from pathlib import Path
from run_experiment import (DEFAULT_CONFIG, load_config, prepare_libero_config, checkpoint_for,
    load_policy_config_for_diagnostics, add_batch_dim_to_nested_robot_state,
    image_from_observation, maybe_rotate_diagnostic_frame)


def reset_same_episode(env, policy, processors, seed, initial_index):
    """LIBERO increments init_state_id on reset; explicitly retain the student's case."""
    env.init_state_id=initial_index
    policy.reset()
    for processor in processors:processor.reset()
    return env.reset(seed=seed)[0]


def render_viewer_key(env):
    # robosuite's OpenCV renderer polls keys too; forward them to this lesson.
    viewer=env._env.env.viewer
    captured=[]
    previous=getattr(viewer,'keypress_callback',None)
    def capture(key):
        if key>=0:captured.append(key)
        if previous is not None:previous(key)
    supported=callable(getattr(viewer,'add_keypress_callback',None))
    if supported:viewer.add_keypress_callback(capture)
    try:env._env.env.render()
    finally:
        if supported:viewer.add_keypress_callback(previous)
    return captured[-1] if captured else -1


def model_record(checkpoint, config_path, requested_policy):
    resolved = checkpoint.resolve()
    group, label, step = checkpoint_identity(resolved)
    if group in ("A", "B") and (config_path.resolve() != DEFAULT_CONFIG.resolve()
                                 or requested_policy not in (None, label)):
        group = "custom"
    if group == "custom":
        label = f"{requested_policy or 'custom'} / {step if step is not None else '?'} steps"
    return dict(experiment=group, policy=label, checkpoint_step=step,
                checkpoint=str(resolved), requested_policy=requested_policy)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--policy')
    p.add_argument('--stage', default='final', choices=['mid', 'final'])
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--task-id', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--output', type=Path, help='New session directory')
    a = p.parse_args()
    if a.max_steps is not None and a.max_steps < 1: p.error('--max-steps must be positive')
    if not os.environ.get('DISPLAY'): p.error('Open the course desktop and load its env first.')
    config = load_config(a.config)
    prepare_libero_config(config)
    checkpoint = checkpoint_for(a.policy or "act_50k", a.stage, config, a.checkpoint)
    if not checkpoint.is_dir(): p.error(f'Checkpoint missing: {checkpoint}')
    record = model_record(checkpoint, a.config, a.policy)
    label = record["policy"]
    if record["experiment"] == "C":
        label += f' / {record["checkpoint_step"]} steps'
    import cv2
    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs.env_wrapper import ControlEnv
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as EnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.libero import LiberoEnv
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from lerobot.utils.constants import ACTION
    from lerobot.utils.random_utils import set_seed
    suite_name = config['environment']['task_name']
    suite = benchmark.get_benchmark_dict()[suite_name]()
    if not 0 <= a.task_id < len(suite.tasks): p.error('task-id outside suite range')
    cfg = load_policy_config_for_diagnostics(checkpoint, PreTrainedConfig)
    ecfg = EnvConfig(task=suite_name, task_ids=[a.task_id], control_mode='relative')
    set_seed(a.seed)
    policy = make_policy(cfg=cfg, env_cfg=ecfg); policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
        preprocessor_overrides={'device_processor': {'device': str(cfg.device)},
                                'rename_observations_processor': {'rename_map': {}}})
    epre, epost = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=cfg)
    class ViewerLibero(LiberoEnv):
        def _new_control(self, bddl):
            control=ControlEnv(bddl_file_name=str(bddl),camera_heights=self.observation_height,
                camera_widths=self.observation_width,has_renderer=True,
                has_offscreen_renderer=True,render_camera='agentview')
            control.reset()
            return control
        def _make_envs_task(self, task_suite, task_id=0):
            # LeRobot 0.4.4 constructs its renderer eagerly.
            from libero.libero import get_libero_path
            task=task_suite.get_task(task_id)
            self.task=task.name;self.task_description=task.language
            return self._new_control(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file)
        def _ensure_env(self):
            # LeRobot 0.6.0 defers construction until reset.
            if self._env is None:self._env=self._new_control(self._task_bddl_file)
    env = ViewerLibero(task_suite=suite, task_id=a.task_id, task_suite_name=suite_name,
        camera_name='agentview_image,robot0_eye_in_hand_image', obs_type='pixels_agent_pos',
        observation_width=256, observation_height=256, episode_index=0, n_envs=1, control_mode='relative')
    title = 'Policy lesson | Space: start  F: mark  R: reset after end  Esc: close'
    initial_index=env.init_state_id
    max_steps=a.max_steps or env._max_episode_steps
    def reset():
        set_seed(a.seed)
        observation=reset_same_episode(env,policy,[pre,post],a.seed,initial_index)
        set_seed(a.seed)
        return observation
    obs = reset(); step = 0; paused = True; done = False; success = False; action = None
    output = a.output or Path(__file__).resolve().parent / 'results/live' / datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = new_output(output)
    condition = dict(**record,
        checkpoint_config_sha256=hashlib.sha256((checkpoint/'config.json').read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(a.config.read_bytes()).hexdigest(), suite=suite_name,
        task_id=a.task_id, task=env.task_description, seed=a.seed, initial_index=int(initial_index), max_steps=max_steps)
    (output/'condition.json').write_text(json.dumps(condition,ensure_ascii=False,indent=2))
    events=(output/'events.jsonl').open('x'); trial=0; start=time.monotonic()
    motion_start=None; motion_end=None
    def initial_hash():
        state=np.asarray(env._env.env.sim.get_state().flatten(),dtype=np.float64)
        return hashlib.sha256(state.tobytes()).hexdigest()
    initial_state_sha256=initial_hash()
    def event(kind, **fields):
        events.write(json.dumps(dict(event=kind,trial=trial,step=step,elapsed_s=time.monotonic()-start,**fields))+'\n');events.flush()
    def save_trial():
        result=dict(**condition,trial=trial,steps=step,complete=done,success=success if done else None,
                    elapsed_s=time.monotonic()-start,output=str(output),
                    initial_state_sha256=initial_state_sha256, initial_state_trial=trial,
                    wait_before_s=None if motion_start is None else motion_start-start,
                    active_elapsed_s=None if motion_start is None else (motion_end or time.monotonic())-motion_start,
                    wait_after_s=None if motion_end is None else time.monotonic()-motion_end)
        (output/f'trial_{trial}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(f'{label} | {checkpoint}\nTask: {env.task_description}\n{title}\nResults: {output}')
    try:
        while True:
            views = [maybe_rotate_diagnostic_frame(image_from_observation(obs,k), camera, 'both')
                     for k,camera in [('image','agentview'),('image2','wrist')]]
            frame = np.concatenate(views, axis=1).copy()
            frame = cv2.resize(frame, (1024,512))
            status = f'{label} | step={step} success={success} ' + ('DONE: R resets' if done else 'READY: Space starts' if paused else 'RUNNING')
            cv2.putText(frame,status,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,0),2)
            cv2.imshow(title,cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
            viewer_key=render_viewer_key(env);window_key=cv2.waitKey(20)
            key=(viewer_key if viewer_key>=0 else window_key) & 0xff
            if key == 27 or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1: break
            if key == ord('f'): event('student_marker', success=success)
            if key == ord('r') and done:
                save_trial();trial+=1;obs=reset();step=0;paused=True;done=False;success=False;start=time.monotonic();motion_start=None;motion_end=None;initial_state_sha256=initial_hash();continue
            if key == 32 and not done and paused:
                paused=False;motion_start=time.monotonic();event('motion_started',initial_state_sha256=initial_state_sha256)
            if done or paused: continue
            with torch.inference_mode():
                x=add_batch_dim_to_nested_robot_state(preprocess_observation(obs)); x['task']=[env.task_description]
                y=epost({ACTION: post(policy.select_action(pre(epre(x))))})[ACTION]
                action=y.detach().cpu().numpy().reshape(-1)
                # Step the underlying simulator to retain the terminal scene (no auto-reset).
                raw,reward,terminal,info=env._env.step(action.astype(np.float32))
                obs=env._format_raw_obs(raw); success=bool(env._env.check_success()); step+=1
                done=bool(terminal or success or step>=max_steps)
                event('action', action=action.tolist(), success=success)
                if done:
                    motion_end=time.monotonic();event('motion_completed',success=success);save_trial()
                print(f'step={step} action={np.round(action,3)} success={success}',flush=True)
    finally:
        save_trial();events.close()
        env.close(); cv2.destroyAllWindows()

if __name__ == '__main__': main()
