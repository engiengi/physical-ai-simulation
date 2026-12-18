"""Checked offline-only overlay; course evaluator and success gate are preserved."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def build(source):
    replacements = [
        ('a = p.parse_args()', "p.add_argument('--review-config', required=True)\na = p.parse_args()\nif a.mode != 'replay-teacher':raise ValueError('Review is offline teacher only')"),
        ('recipe = json.loads(Path(a.recipe).read_text())',
         "recipe = json.loads(Path(a.recipe).read_text())\nreview_config=json.loads(Path(a.review_config).read_text())\nif len(recipe['trials'])!=1:raise ValueError('One fresh process per review candidate')"),
        ("        teacher,initial=source_trial(row) if a.mode!='policy' else (None,None)",
         "        teacher=None;initial=None"),
        ('        try:\n            for _ in range(50):advance()',
         "        from experiments.g1_review_teacher import ReviewTeacher\n        reviewer=ReviewTeacher(review_config,folder,stage,robot,product,controller,supply['receiver'],source_rotation,a.variant,contacts,e.event)\n        try:\n            for _ in range(50):advance()"),
        ("                if a.mode=='corrective-teacher' and step>=len(teacher):",
         "                review_action=reviewer.action(step,state)\n                if review_action is not None:action=review_action\n                elif a.mode=='corrective-teacher' and step>=len(teacher):"),
        ("                if stable>=25:success=True;reason='physical release, receiver floor support and 0.5 s stable';break",
         "                if stable>=125:success=True;reason='physical release, receiver floor support and 2.5 s stable';break"),
        ('        results.append(result);', '        result.update(reviewer.result())\n        results.append(result);'),
        ("             actual_policy_execution=a.mode=='policy',offline_teacher_only=a.mode!='policy',",
         "             actual_policy_execution=False,offline_teacher_only=True,whole_episode_review=True,human_review='pending',training_data_eligible=False,"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError('Review overlay must be rechecked: '+old)
        source = source.replace(old, new)
    return source


if __name__ == '__main__':
    path = ROOT/'experiments/g1_adaptation_rollout.py'
    exec(compile(build(path.read_text()), str(path), 'exec'))
