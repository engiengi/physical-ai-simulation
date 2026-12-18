"""Collect actual run evidence and a student's decision into a small report."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import hashlib
import json
from pathlib import Path

def evidence(path):
    summary_path=path/'summary.json'
    summary=json.loads(summary_path.read_text())
    events_path=path/'events.jsonl'
    events=[json.loads(line) for line in events_path.open()] if events_path.exists() else []
    names=[row['event'] for row in events]
    fault='student_fault_injected' in names
    block_order=False
    if fault and all(x in names for x in ('inspection_unavailable_detected','loading_blocked','dispatch_blocked')):
        block_order=names.index('student_fault_injected')<names.index('inspection_unavailable_detected')<names.index('loading_blocked')<names.index('dispatch_blocked')
    return dict(path=str(path.resolve()),summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        summary=summary,fault_injected=fault,block_sequence_observed=block_order,
        events=[r for r in events if r['event'] in ('student_fault_injected','inspection_unavailable_detected','loading_blocked','dispatch_blocked','production_job_completed')])

def main():
    p=argparse.ArgumentParser();p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--changed',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--question',required=True);p.add_argument('--changed-setting',required=True)
    p.add_argument('--decision',required=True,help='Student conclusion based on the observed results')
    a=p.parse_args();a.baseline=latest_output(a.baseline);a.changed=latest_output(a.changed)
    if a.baseline.resolve()==a.changed.resolve():raise ValueError('Two distinct runs are required')
    report=dict(question=a.question,changed_setting=a.changed_setting,student_decision=a.decision,
        baseline=evidence(a.baseline),changed=evidence(a.changed),
        scope='Raw summaries and selected events. The student must check matched conditions and decide; no automatic success-rate claim.')
    a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:json.dump(report,f,ensure_ascii=False,indent=2)
    print(a.output)

if __name__=='__main__':main()
