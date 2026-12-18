"""Read-only progress lookup; never starts a simulator."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse,json,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('run',nargs='?');a=p.parse_args()
root=Path(__file__).resolve().parent/'outputs'
paths=[latest_output(root/a.run/'status.json')] if a.run else sorted(root.glob('*/status.json'),key=lambda p:p.stat().st_mtime)[-5:]
for path in paths:
    if not path.exists():print(path.parent.name+': not started');continue
    x=json.loads(path.read_text());age=time.time()-x['updated_at']
    print(f'{path.parent.name}: {x["stage"]}; phase={x.get("phase",x.get("reason","-"))}; '
          f'simulation={x.get("sim_time",x.get("sim_seconds",0)):.1f}s; wall={x["wall_seconds"]:.0f}s; updated {age:.0f}s ago')
    if 'success' in x:print('  physical_success:',x['success'])
    if 'turn' in x:print('  model_turn:',x['turn'])
    events=path.parent/'events.json'
    if events.exists():
        calls=[e for e in json.loads(events.read_text()) if e.get('event')=='tool_call']
        if calls:print('  last_tool:',calls[-1]['name'],'at',calls[-1]['sim_time'],'simulation seconds')
    if x.get('flags'):print(' ',x['flags'])
    if x.get('error'):print(' ',x['error'])
