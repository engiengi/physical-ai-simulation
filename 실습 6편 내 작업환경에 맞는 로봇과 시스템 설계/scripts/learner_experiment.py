"""Create bounded collection plans without starting a GPU or overwriting a study."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from factory.learner_settings import pi05_plan,groot_plan,validate_groot_plan

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',choices=['pi05','g1'])
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--offset-m',type=float)
    p.add_argument('--yaw-deg',type=float)
    p.add_argument('--seed',type=int,default=7100)
    p.add_argument('--train-count',type=int,default=12)
    p.add_argument('--validation-count',type=int,default=4)
    p.add_argument('--light-scale',type=float,default=1.)
    a=p.parse_args()
    if a.model=='pi05':
        original=json.loads((ROOT/'configs/pi05_adaptation_study_v2.json').read_text())
        plan=pi05_plan(original,a.train_count,a.validation_count,
            .01 if a.offset_m is None else a.offset_m,4 if a.yaw_deg is None else a.yaw_deg,a.light_scale,a.seed)
    else:
        plan=validate_groot_plan(groot_plan(.005 if a.offset_m is None else a.offset_m,
                                          .5 if a.yaw_deg is None else a.yaw_deg,a.seed))
    a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:json.dump(plan,f,ensure_ascii=False,indent=2)
    print(a.output)
    print('Collection conditions only. Held-out evaluation conditions are unchanged.')

if __name__=='__main__':main()
