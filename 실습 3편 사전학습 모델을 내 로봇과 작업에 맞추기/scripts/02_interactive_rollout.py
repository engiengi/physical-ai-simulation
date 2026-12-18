#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output


import cv2
import json
import hashlib
import time
from contextlib import nullcontext
from pathlib import Path

from _common import configs, parser, run_logger
from pi05_robustness.config import ROOT
from pi05_robustness.envs import make_env
from pi05_robustness.policies import PI05Inference
from pi05_robustness.positions import parse_position_sets, parse_workspace
from pi05_robustness.video import VideoWriter, tiled_views


def main():
    p = parser("Run π0.5 with MuJoCo Viewer and two camera streams")
    p.add_argument("--checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--condition",
        choices=["standard", "target_shift", "layout_shift"],
        default="standard",
    )
    p.add_argument("--position-id", help="Position ID; defaults to the first position in the condition")
    p.add_argument("--task-id", type=int)
    p.add_argument("--action-steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--manifest", type=Path, help="Official LIBERO-plus manifest")
    p.add_argument("--case-id", help="Exact case ID from --manifest")
    p.add_argument("--record-video", action="store_true")
    args = p.parse_args()
    if args.checkpoint:args.checkpoint=str(latest_output(args.checkpoint))
    if args.manifest:args.manifest=latest_output(args.manifest)
    if bool(args.manifest) != bool(args.case_id):
        p.error("--manifest and --case-id must be provided together")
    config, positions = configs(args)
    with run_logger("interactive_rollout", args, checkpoint=args.checkpoint or config["checkpoint"]) as log:
        run(args, config, positions, log)


def run(args, config, positions_config, log):
    if args.task_id is not None:
        from _content_common import content_inputs, task_experiment
        _, _, _, tasks = content_inputs(args.config)
        if args.task_id not in tasks: raise ValueError("Canonical task-id must be 0..9")
        config=task_experiment(config,tasks[args.task_id])
    workspace = parse_workspace(positions_config)
    position = None
    position_id = "standard"
    if args.condition != "standard":
        _, choices = parse_position_sets(positions_config, args.condition)
        if args.position_id:
            position = next((item for item in choices if item.id == args.position_id), None)
            if position is None:
                raise ValueError(f"Unknown {args.condition} position: {args.position_id}")
        else:
            position = choices[0]
        position_id = position.id
    env = make_env(
        config["suite"],
        config["task_query"],
        config.get("task_id"),
        image_size=config["image_size"],
        episode_length=config["episode_length"],
        control_mode=config["control_mode"],
        workspace=workspace,
        viewer=True,
        settle_steps=config.get("settle_steps", 15),
    )
    seed = config["seed"] if args.seed is None else args.seed
    if args.manifest:
        from pi05_robustness.plus_evaluation import prepare_runtime, reset_case
        manifest = json.loads(args.manifest.read_text())
        case = next((c for c in manifest["cases"] if c["case_id"] == args.case_id), None)
        if case is None: raise ValueError(f"Unknown case: {args.case_id}")
        env.close()
        plus_root=ROOT / "external/LIBERO-plus/libero/libero"
        prepare_runtime(plus_root)
        env, _, _ = reset_case(case, manifest["config"], plus_root, viewer=True)
        seed = case["seed"]
        position = None
        position_id = case["case_id"]
    policy = PI05Inference(args.checkpoint or config["checkpoint"], args.device,
                           n_action_steps=args.action_steps)
    output = ROOT / f"outputs/interactive/rollout_{args.condition}_{position_id}.mp4"
    title = "LIBERO external + wrist | Space: start F: mark R: reset after end Esc: close"
    if args.record_video:output=new_output(output,directory=False,create=False)
    writer = VideoWriter(output, config["fps"]) if args.record_video else nullcontext(None)
    initial_index=case["init_state_index"] if args.manifest else env.env.init_state_id
    def reset():
        from pi05_robustness.plus_evaluation import seed_all
        seed_all(seed)
        policy.reset()
        env.env.init_state_id=initial_index
        result=env.reset(seed=seed, position=position)
        seed_all(seed)
        return result
    try:
        observation, reset_info = reset()
        print(f"Command: {env.task_description}\n{title}")
        step = 0; paused = True; done = False; info = {}; latency = 0.0; trial=0; began=time.monotonic(); latencies=[]
        condition=dict(task=env.task_description,task_id=config.get('task_id'),condition=args.condition,
            case_id=position_id,selected_task_id=args.task_id,seed=seed,initial_index=int(initial_index),action_steps=policy.n_action_steps,
            checkpoint=str(args.checkpoint or config['checkpoint']),position=repr(position),
            initial_sha256=hashlib.sha256(env._control_env().get_sim_state().tobytes()).hexdigest())
        def save_trial():
            result=dict(**condition,trial=trial,steps=step,complete=done,success=bool(info.get('is_success')) if done else None,
                        select_action_calls=len(latencies),model_replan_calls=policy.replan_calls,select_action_total_ms=sum(latencies),elapsed_s=time.monotonic()-began)
            (log.run_dir/f'trial_{trial}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        condition['initial_state_trial']=trial
        log.event('student_condition',trial=trial,**condition)
        with writer as video:
            while True:
                status = [
                    f"condition={args.condition} | location={position_id} | step={step}",
                    f"success={info.get('is_success', False)} | inference={latency:.1f} ms",
                    "DONE: R resets" if done else "READY: Space starts" if paused else "RUNNING",
                ]
                views = observation["pixels"]
                frame = tiled_views(views["image"][::-1, ::-1], views["image2"][::-1, ::-1], status)
                cv2.imshow(title, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                viewer_key = env.render_viewer()
                window_key = cv2.waitKey(20)
                key = (viewer_key if viewer_key >= 0 else window_key) & 0xFF
                if key == 27 or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1: break
                if key == ord('f'): log.event('student_marker',trial=trial,step=step)
                if key == ord('r') and done:
                    save_trial();trial+=1;observation, reset_info = reset()
                    step=0;paused=True;done=False;info={};latencies=[];began=time.monotonic()
                    condition['initial_sha256']=hashlib.sha256(env._control_env().get_sim_state().tobytes()).hexdigest()
                    condition['initial_state_trial']=trial
                    log.event('student_condition',trial=trial,**condition)
                    continue
                if key == 32 and not done: paused = False
                if done or paused: continue
                action, latency = policy.select_action(observation, env.task_description)
                observation, reward, terminated, truncated, info = env.step(action)
                step += 1
                if video: video.add(frame)
                done = bool(terminated or truncated or step >= config["episode_length"])
                latencies.append(float(latency))
                if done: save_trial()
                log.event("rollout_step", trial=trial, step=step, action=action,
                          success=bool(info.get("is_success", False)), latency_ms=float(latency))
                print(f"step={step} action={action} success={info.get('is_success', False)}", flush=True)
        save_trial()
        if args.record_video: log.artifact(output, kind="rollout_video")
        log.event("episode_completed", success=bool(info.get("is_success", False)), steps=step,
                  video=str(output) if args.record_video else None)
    finally:
        if 'save_trial' in locals(): save_trial()
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
