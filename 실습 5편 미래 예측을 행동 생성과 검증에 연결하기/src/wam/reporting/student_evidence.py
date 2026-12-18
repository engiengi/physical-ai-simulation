"""Index existing model/simulator evidence; never infer task success from media existence."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import hashlib
import json
from pathlib import Path

def summarize(run):
    run=latest_output(run)
    path=run/'result.json'
    result=json.loads(path.read_text())
    kind='unclassified; inspect source'
    if result.get('status')=='dry_run':kind='input validation only; no model prediction or physical execution'
    elif result.get('status') not in ('completed',):kind='incomplete or failed; inspect evidence before comparison'
    elif result.get('mode')=='same_initial_state_fixed_96_actions':kind='same initial state; fixed predicted actions executed in physics'
    elif result.get('mode')=='open_loop_latent_feedback':kind='autoregressive predicted future; no physical execution'
    elif result.get('model')=='dreamzero_sim':kind='closed-loop physics; include inference hold steps'
    elif 'seed_requested' in result:kind='model prediction; recorded dataset continuation is separate evidence'
    files={}
    for name in ('result.json','chunks.json','input/observation.json','input/state.json','input/source_observation.json','alignment.json'):
        p=run/name
        if p.is_file():files[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(run=str(run),origin=kind,status=result.get('status'),success=result.get('success'),
                seed=result.get('seed',result.get('seed_requested')),server_seed_controlled=result.get('server_seed_controlled'),
                elapsed_seconds=result.get('rollout_wall_seconds',result.get('latency_seconds',result.get('elapsed_seconds'))),
                hold_steps=result.get('hold_steps'),evidence_hashes=files,
                note='Missing success remains unknown. Compare matching observations, actual server seed, actions and timestamps.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result={'runs':[summarize(r) for r in a.runs],'student_decision':{'matched_conditions':'','first_mismatch':'','adopt_revert_or_more_data':''}}
    a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(a.output)
if __name__=='__main__':main()
