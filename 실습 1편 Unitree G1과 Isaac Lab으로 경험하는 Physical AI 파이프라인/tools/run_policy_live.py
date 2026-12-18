"""Arena policy evaluation with learner-controlled start and continuous execution."""
import sys
import json
import time
from pathlib import Path
sys.path.insert(0, "/workspaces/isaaclab_arena")
from isaaclab_arena.evaluation import policy_runner as runner

def live_rollout(env, policy, num_steps, num_episodes, language_instruction=None):
    import torch
    import omni.ui as ui
    import omni.kit.app
    from isaaclab_arena.metrics.metrics import compute_metrics
    app=omni.kit.app.get_app()
    state=dict(started=False, close=False)
    def change(**kw): state.update(kw)
    window=ui.Window("GR00T live practice", width=390, height=170)
    with window.frame:
        with ui.VStack():
            label=ui.Label("Ready. Inspect the scene, then Start.")
            with ui.HStack():
                ui.Button("Start", clicked_fn=lambda: change(started=True))
            close=ui.Button("Finish / Close", clicked_fn=lambda: change(close=True))
            close.enabled=False
    obs,_=env.reset(); policy.reset()
    policy.set_task_description(language_instruction or env.unwrapped.cfg.isaaclab_arena_env.task.get_task_description())
    count=0; steps=0; began=time.monotonic()
    output=Path(sys.argv[sys.argv.index('--metrics_json')+1]).parent if '--metrics_json' in sys.argv else None
    if output:
        output.mkdir(parents=True,exist_ok=True)
        import yaml
        cfg_path=Path(sys.argv[sys.argv.index('--policy_config_yaml_path')+1])
        condition=dict(argv=sys.argv[1:],policy_config=yaml.safe_load(cfg_path.read_text()),
                       task=env.unwrapped.cfg.isaaclab_arena_env.task.get_task_description())
        (output/'condition.json').write_text(json.dumps(condition,ensure_ascii=False,indent=2))
    with torch.inference_mode():
        while app.is_running():
            while not state['started'] and app.is_running():
                env.unwrapped.sim.render()
            if not app.is_running(): break
            action=policy.get_action(env,obs)
            obs,_,terminated,truncated,_=env.step(action)
            steps+=1
            ids=(terminated|truncated).nonzero().flatten()
            if len(ids): count+=len(ids);policy.reset(env_ids=ids)
            label.text=f"Steps: {steps} | finished episodes: {count}"
            if (num_episodes is not None and count>=num_episodes) or (num_steps is not None and steps>=num_steps): break
    result=compute_metrics(env.unwrapped) if getattr(env.unwrapped.cfg,"metrics",None) is not None else None
    if output:
        (output/'student_result.json').write_text(json.dumps(dict(finished_episodes=count,steps=steps,elapsed_seconds=time.monotonic()-began,
                 complete=bool((num_episodes is not None and count>=num_episodes) or (num_steps is not None and steps>=num_steps)),
                 success_source="Read metrics.json and physical placement; finished episodes alone are not successes"),indent=2))
    label.text=f"Completed {count} episode(s). Close when finished reviewing."
    close.enabled=True
    while app.is_running() and not state['close']: env.unwrapped.sim.render()
    window.visible=False
    return result

runner.rollout_policy=live_rollout
if __name__ == '__main__': runner.main()
