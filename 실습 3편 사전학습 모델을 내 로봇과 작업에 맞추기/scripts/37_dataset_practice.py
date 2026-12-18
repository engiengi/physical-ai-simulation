"""Run collection, training and paired evaluation as separate learner steps."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse, datetime, fcntl, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SCRIPT=ROOT/'scripts/30_adapt_plus_views.py'
PHASES=['prepare','pilot','collect','seal','train-smoke','train','before','after','report']
STAGES={'preview':'pilot','collect':'seal','train':'train','evaluate':'report'}


def identity(checkpoint,screening,student_plan=None):
    paths=[ROOT/'scripts/student_plan.py',SCRIPT,ROOT/'scripts/24_failure_adaptation.py',Path(__file__),screening/'selection.json',
           checkpoint/'config.json']
    if student_plan:paths.append(student_plan)
    return {'checkpoint':str(checkpoint),'selection':str(screening),
            'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def run(stage,output,checkpoint,screening,retry_failed=False,student_plan=None,max_minutes=30,resume=False):
    if not 0 < max_minutes <= 240:raise ValueError("max-minutes: (0,240]")
    import time
    deadline=time.monotonic()+max_minutes*60
    output=(new_output(output) if stage=='preview' and not (resume or retry_failed) else latest_output(output))
    checkpoint=checkpoint.resolve();screening=screening.resolve()
    signature=identity(checkpoint,screening,student_plan)
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.practice.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status_path=output/'practice_status.json'
        state=json.loads(status_path.read_text()) if status_path.exists() else {
            'identity':signature,'completed':[],'status':'ready'}
        if state['identity']!=signature:raise ValueError('Configuration or code changed; use a new study directory')
        if not status_path.exists() and (output/'protocol.json').exists():raise ValueError('Use a new study directory')
        def save():
            state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(status_path)
        end=PHASES.index(STAGES[stage])
        for phase in PHASES[:end+1]:
            if phase in state['completed']:continue
            if state['status'] in ('running','failed'):
                if not retry_failed:raise RuntimeError('Previous step interrupted. Inspect its log, then use --retry-failed')
                previous=state.get('phase')
                if previous!=phase:raise ValueError('Unexpected interrupted phase')
                # Collection/evaluation reuse finished episodes. A partial training or
                # sealing attempt is retained, then restarted with the fixed settings.
                folder={'train':'training','train-smoke':'training_smoke','seal':'dataset'}.get(phase)
                if folder and (output/folder).exists():
                    attempts=output/'attempts';attempts.mkdir(exist_ok=True)
                    shutil.move(str(output/folder),str(attempts/(folder+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))))
            state.update(status='running',phase=phase,pid=os.getpid());save()
            cmd=[sys.executable,'-u',str(SCRIPT),phase,'--output',str(output),'--checkpoint',
                 str(output/'training/best_checkpoint') if phase=='after' else str(checkpoint)]
            if phase=='prepare':
                cmd+=['--screening',str(screening)]
                if student_plan:cmd+=['--student-plan',str(student_plan.resolve())]
            remaining=deadline-time.monotonic()
            if remaining<=0:state.update(status='failed');save();raise TimeoutError('Practice wall budget reached')
            cmd=['timeout','--signal=TERM','--kill-after=60s',str(remaining)+'s',*cmd]
            try:
                with (output/(phase+'.log')).open('a') as log:subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            except BaseException:
                state.update(status='failed');save();raise
            state['completed'].append(phase);state['status']='ready';save()
        state['status']='complete' if stage=='evaluate' else 'ready';save()
        print(json.dumps(state,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=list(STAGES));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--screening',type=Path,default=ROOT/'configs/plus_camera_adaptation')
    p.add_argument('--retry-failed',action='store_true',help='Preserve interrupted artifacts and retry the incomplete step')
    p.add_argument('--resume',action='store_true',help='Continue this study instead of starting a new preview')
    p.add_argument('--student-plan',type=Path);p.add_argument('--max-minutes',type=float,default=30)
    a=p.parse_args();run(a.stage,a.output,a.checkpoint,a.screening,a.retry_failed,a.student_plan,a.max_minutes,a.resume)
