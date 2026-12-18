"""CPU teaching example of scored candidate choice, not the tau-0 model or its TTC algorithm."""
import argparse
import json
import math

def choose(scores):
    if not 1<=len(scores)<=32 or any(not math.isfinite(v) for v in scores):raise ValueError('Use 1..32 finite scores')
    best=max(range(len(scores)),key=scores.__getitem__)
    return {'teaching_example':True,'scores':scores,'candidate_evaluations':len(scores),
            'selected_index':best if scores[best]>=0 else None,'next':'execute_candidate' if scores[best]>=0 else 'generate_again',
            'note':'Scores are student supplied; no learned prediction, physical execution, measured time or cost.'}
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scores',type=float,nargs='+',required=True);a=p.parse_args();print(json.dumps(choose(a.scores),indent=2))
