"""Native SAPIEN viewer with a separate keyboard control window."""
import os, sys
from pathlib import Path
ROOT=next(p for p in Path(__file__).resolve().parents if (p/'pyproject.toml').exists())
sys.path[:0]=[str(ROOT/'external/openwam/benchmarks/robotwin'),str(ROOT/'src')]
import eval_policy_wrapper as wrapper

def main():
    import cv2, numpy as np
    module=wrapper.bootstrap_robotwin_module()
    wrapper._install_test_num_override(module)
    original=module.eval_policy
    def live_eval(task_name, env, args, *pos, **kw):
        import openwam2robotwin_interface as interface
        args['render_freq']=1
        if os.environ.get('WAM_RECORD_VIDEO')!='1': args.pop('eval_video_save_dir',None)
        state=dict(paused=True,started=False)
        title='OpenWAM | Space: start Esc: stop'
        original_step=interface.eval
        def control(frame, finish=False):
            while True:
                canvas=np.ascontiguousarray(frame).copy()
                cv2.putText(canvas,'Finished: Esc to close' if finish else 'Space: start | Esc: stop',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1)
                cv2.imshow(title,cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
                if getattr(env,'viewer',None):env.scene.update_render();env.viewer.render()
                key=cv2.waitKey(20)&255
                if key==27:
                    if finish:return
                    raise KeyboardInterrupt('Student stopped the trial')
                if key==32:state['paused']=False
                if not finish and not state['paused']:return
        def step(task, model, obs):
            state['started']=True
            control(obs['observation']['head_camera']['rgb'])
            return original_step(task,model,obs)
        original_close=env.close_env
        def close(*a,**k):
            if state['started']:
                control(env.get_obs()['observation']['head_camera']['rgb'],True)
                state.update(started=False,paused=True)
            return original_close(*a,**k)
        interface.eval=step;env.close_env=close
        try:return original(task_name,env,args,*pos,**kw)
        finally:interface.eval=original_step;env.close_env=original_close;cv2.destroyAllWindows()
    module.eval_policy=live_eval
    module.main(module.parse_args_and_config())
if __name__=='__main__':main()
