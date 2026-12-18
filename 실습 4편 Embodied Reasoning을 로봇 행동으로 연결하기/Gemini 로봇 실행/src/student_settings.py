"""Validated learner choices, read at the start of each experiment/action."""
import json
import math
from pathlib import Path
DEFAULTS=dict(perturb_tick=60,shift_scale=1.0,frame_interval=1.1,turn_timeout=60.0,max_seconds=240.0,drawer_close_fraction=1.0,patrol_trigger_x=0.8)
BOUNDS=dict(perturb_tick=(15,180),shift_scale=(0.25,1.0),frame_interval=(1.1,5.0),turn_timeout=(10.0,120.0),max_seconds=(30.0,600.0),drawer_close_fraction=(0.5,1.0),patrol_trigger_x=(0.4,1.2))

def validate(values):
    if set(values)-set(DEFAULTS):raise ValueError('Unknown student experiment setting')
    result=dict(DEFAULTS,**values)
    for key,(lo,hi) in BOUNDS.items():
        value=result[key]
        if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:raise ValueError(f'{key}: {lo}..{hi}')
    if type(result['perturb_tick']) is not int:raise ValueError('perturb_tick must be integer')
    return result

def load():
    path=Path(__file__).resolve().parents[1]/'configs/student_experiment.json'
    return validate(json.loads(path.read_text()))
