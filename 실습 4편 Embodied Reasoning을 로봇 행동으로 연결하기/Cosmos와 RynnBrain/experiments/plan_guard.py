"""CPU teaching model of an action gate. Does not execute robot motion."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
import math
from pathlib import Path


def evaluate(plan):
    if not plan.get('observation_id') or plan.get('observation_id')!=plan.get('current_observation_id'):
        return {'decision':'reobserve','reason':'Missing or stale observation'}
    for key in ('pick','place'):
        point=plan.get(key)
        if not isinstance(point,list) or len(point)!=2 or any(type(v) not in (float,int) or not math.isfinite(v) or not 0<=v<=1000 for v in point):
            return {'decision':'reject','reason':f'{key}: expected two finite coordinates in [0,1000]'}
    if plan.get('depth_valid') is not True:
        return {'decision':'reobserve','reason':'Depth is missing or invalid'}
    if plan.get('reachable') is not True or plan.get('collision_free') is not True:
        return {'decision':'reject','reason':'Reachability and collision checks must both pass'}
    return {'decision':'ready_for_controller','reason':'Checks supplied to this teaching model passed; no motion or physical success verified'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('plan',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    plan=json.loads(a.plan.read_text());result={'input':plan,**evaluate(plan),'implementation':'teaching gate; checks are student-supplied'}
    a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
