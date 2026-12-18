"""Review existing decisions and physical evaluations without video generation or API calls."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import hashlib
import json
from pathlib import Path

def finish_report(directory):
    timeline=directory/'model_timeline.json'
    report={'status':'unreported','success':None,'source':'model_timeline.json'}
    if not timeline.is_file():return report
    report['sha256']=hashlib.sha256(timeline.read_bytes()).hexdigest()
    for turn in reversed(json.loads(timeline.read_text())):
        for result in reversed(turn.get('results',[])):
            arguments=result.get('arguments',{})
            if (result.get('name')=='finish_task' and result.get('result',{}).get('finished') is True
                    and isinstance(arguments,dict) and type(arguments.get('success')) is bool):
                return {**report,'status':'reported','success':arguments['success'],
                        'turn':turn.get('turn'),'wall_time':result.get('wall_time')}
    return report

def review(paths):
    entries=[]
    for directory in paths:
        evidence={}
        for name in ('protocol.json','experiment.json','student_settings.json','evaluation.json','summary.json','model_report.json'):
            file=directory/name
            if file.is_file():evidence[name]={'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'value':json.loads(file.read_text())}
        if not evidence:raise ValueError(f'No execution records: {directory}')
        reported=finish_report(directory)
        physical={'status':'unverified','missing':['truth.jsonl'],
                  'physical_task_success':None,'completion_claim_matches_truth':None}
        truth=directory/'truth.jsonl'
        if truth.is_file():
            raw=truth.read_bytes();rows=[line for line in raw.splitlines() if line.strip()]
            physical.update(source='truth.jsonl',sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows))
            try:
                final=json.loads(rows[-1]) if rows else {}
                value=final.get('physical_task_success')
                physical.update(final_ground_truth=final,missing=[] if type(value) is bool else ['physical_task_success'])
                if type(value) is bool:
                    claim=reported['success']
                    physical.update(status='recorded',physical_task_success=value,
                        completion_claim_matches_truth=claim==value if type(claim) is bool else None)
            except (ValueError,AttributeError):
                physical['missing']=['valid final truth record']
        entries.append({'run':str(directory),'evidence':evidence,'model_completion_report':reported,'physical_evaluation':physical})
    return {'runs':entries,'scope':'Existing records only. Missing physical evidence is unverified, not success.',
            'student_review':{'changed_setting':'','observed_fact':'','model_claim_vs_physical_result':'','next_test_or_revert_reason':''}}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',nargs='+',type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=review([latest_output(r) for r in a.runs]);a.output=new_output(a.output,directory=False)
    with a.output.open('w') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(a.output)
if __name__=='__main__':main()
