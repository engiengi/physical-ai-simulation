"""Continue the unchanged policy after official success; never inject release actions.

Separate diagnostic recordings, not a replacement for the sealed benchmark.
"""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main(args):
    import numpy as np
    spec = importlib.util.spec_from_file_location('adapt', ROOT/'scripts/30_adapt_plus_views.py')
    adapt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapt)
    adapt.setup()
    from pi05_robustness.plus_evaluation import reset_case, displayed_views, save_images, save_json
    from pi05_robustness.policies.pi05_policy import PI05Inference
    from pi05_robustness.video import VideoWriter, tiled_views
    args.study=latest_output(args.study)
    args.output=new_output(args.output)
    protocol = json.loads((args.study/'protocol.json').read_text())
    config = dict(protocol['config'], episode_length=args.steps)
    model = PI05Inference(str(args.checkpoint), n_action_steps=10, compile_model=False)
    for index in args.indices:
        case = adapt.case_for(protocol, args.condition, index, 'test')
        dest = args.output / case['case_id']
        if dest.exists():
            raise FileExistsError(dest)
        dest.mkdir(parents=True)
        env, obs, initial = reset_case(case, config, adapt.LIBERO_ROOT)
        model.reset()
        actions, rows = [], []
        first_success = None
        control = env._control_env()
        taskenv = control.env
        obj = next(o for o in taskenv.objects if o.name == 'butter_1')
        body = control.sim.model.body_name2id(obj.root_body)
        finger_geoms = set(sum(taskenv.robots[0].gripper.important_geoms.values(), []))
        def snapshot(step):
            contacts = []
            m, d = control.sim.model, control.sim.data
            object_geoms = set(obj.contact_geoms)
            for k in range(d.ncon):
                c = d.contact[k]
                names = [m.geom_id2name(c.geom1), m.geom_id2name(c.geom2)]
                if any(n in object_geoms for n in names):
                    contacts.append(names)
            return dict(step=step, sim_seconds=step/20, official_success=bool(control.check_success()),
                        object_pos=d.body_xpos[body].tolist(), object_quat=d.body_xquat[body].tolist(),
                        gripper_qpos=obs['robot_state']['gripper']['qpos'].tolist(),
                        finger_contact=any(any(n in finger_geoms for n in pair) for pair in contacts),
                        contacts=contacts)
        try:
            save_json(dest/'initial.json', initial)
            save_images(dest/'input_images', obs, 'initial')
            with VideoWriter(dest/'input_video/observations.mp4',20) as raw, VideoWriter(dest/'result_video/rollout.mp4',20) as video:
                for step in range(args.steps + 1):
                    row = snapshot(step); rows.append(row)
                    if row['official_success'] and first_success is None:
                        first_success = step
                    raw.add(tiled_views(*displayed_views(obs)))
                    video.add(tiled_views(*displayed_views(obs), [f'{case["case_id"]} | {args.label} | unchanged policy',
                              f't={step/20:.2f}s | In={row["official_success"]} | finger_contact={row["finger_contact"]}'], status_mode='header'))
                    if step == args.steps: break
                    action,_ = model.select_action(obs,case['instruction'])
                    actions.append(action)
                    obs,_,_,_,_ = env.step(action)
            save_images(dest/'result_images',obs,'final')
            np.savez_compressed(dest/'trajectory.npz',actions=actions)
            save_json(dest/'timeline.json',rows)
            save_json(dest/'result.json',dict(case=case,checkpoint=str(args.checkpoint),label=args.label,
                       first_official_success_step=first_success,steps=args.steps,
                       action_source='Unmodified policy throughout; no scripted release or assistance',
                       official_terminal_ignored=True,final=rows[-1]))
            print(json.dumps(dict(case_id=case['case_id'],first_success=first_success,final=rows[-1])),flush=True)
        finally:
            env.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['study','checkpoint','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--indices',type=int,nargs='+',default=[35])
    p.add_argument('--condition',default='A')
    p.add_argument('--steps',type=int,default=400)
    p.add_argument('--label',default='after')
    main(p.parse_args())
