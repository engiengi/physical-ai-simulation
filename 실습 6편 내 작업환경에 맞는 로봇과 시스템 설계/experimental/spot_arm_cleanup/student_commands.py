"""Text-command mailbox and bounded relative base goals; no simulator imports."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
import math
import time
import uuid
from pathlib import Path

def scalar(value,low,high):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:
        raise ValueError(f'Expected a finite number in {low}..{high}')
    return float(value)

def relative_goal(position,yaw,dock,direction,distance=.2,angle_deg=15):
    if direction in ('turn_left','turn_right'):
        angle=math.radians(scalar(angle_deg,1,30))*(1 if direction=='turn_left' else -1)
        goal=[float(position[0]),float(position[1]),yaw+angle]
    else:
        vectors={'forward':(1,0),'backward':(-1,0),'left':(0,1),'right':(0,-1)}
        if direction not in vectors:raise ValueError('Unknown direction')
        distance=scalar(distance,.05,.3);x,y=vectors[direction]
        goal=[position[0]+distance*(math.cos(yaw)*x-math.sin(yaw)*y),
              position[1]+distance*(math.sin(yaw)*x+math.cos(yaw)*y),yaw]
    if math.hypot(goal[0]-dock[0],goal[1]-dock[1])>.35:
        raise ValueError('Goal exceeds the 35 cm service-area practice boundary; return toward the dock first')
    return [float(v) for v in goal]

def next_command(directory,seen):
    for path in sorted(directory.glob('*.json')):
        if path.stem not in seen:
            row=json.loads(path.read_text());text=row.get('text')
            if not isinstance(text,str) or not text.strip() or len(text)>2000:raise ValueError('Command text must be 1..2000 characters')
            return path.stem,text
    return None

def main():
    p=argparse.ArgumentParser();p.add_argument('--id',required=True)
    p.add_argument('--text',required=True);a=p.parse_args()
    if not a.id.replace('_','').isalnum():raise ValueError('Invalid run id')
    out=latest_output(Path(__file__).resolve().parent/'outputs'/a.id)
    status=json.loads((out/'status.json').read_text())
    if status.get('stage_detail')!='awaiting_command':raise ValueError('Wait for stage_detail=awaiting_command before sending another instruction')
    if not a.text.strip() or len(a.text)>2000:raise ValueError('Text must be 1..2000 characters')
    identity=f'{time.time_ns()}_{uuid.uuid4().hex[:8]}'
    tmp=out/'commands'/(identity+'.tmp');tmp.write_text(json.dumps({'text':a.text},ensure_ascii=False))
    tmp.replace(tmp.with_suffix('.json'));print('Queued command:',identity)

if __name__=='__main__':main()
