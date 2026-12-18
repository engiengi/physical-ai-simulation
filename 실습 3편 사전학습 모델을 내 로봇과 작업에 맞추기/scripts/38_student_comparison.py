"""Select matched official cases or compare completed/interrupted live trials."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output, latest_output

import argparse
import json
from pathlib import Path

def pair(manifest, case_id):
    changed=next(c for c in manifest['cases'] if c['case_id']==case_id)
    originals=[c for c in manifest['cases'] if c['category']=='Original' and all(c[k]==changed[k] for k in ('object','base_task','seed','init_state_index'))]
    if len(originals)!=1:raise ValueError('No unique Original with matching object, seed and initial-state index; choose another case')
    return dict(original=originals[0],changed=changed)

def table(paths):
    paths=[latest_output(p) for p in paths]
    rows=[json.loads(p.read_text()) for p in paths]
    measured=bool(rows) and all(r.get('initial_state_trial',0)==r.get('trial',0) and bool(r.get('initial_sha256')) for r in rows)
    matched=measured and all(all(r.get(k)==rows[0].get(k) for k in ('task','seed','initial_index','initial_sha256')) for r in rows)
    lines=['# 직접 실행한 조건 비교',f'같은 작업·seed·물리 초기 상태: {matched}',f'각 시행의 초기 상태 독립 기록 확인: {measured}',
           '|기록|조건|모델|행동 길이|완료|성공|재예측|대기 포함 경과초|','|---|---|---|---|---|---|---|---|']
    for p,r in zip(paths,rows):lines.append(f"|{p}|{r['case_id']}|{r['checkpoint']}|{r['action_steps']}|{r['complete']}|{r['success']}|{r['model_replan_calls']}|{r['elapsed_s']:.1f}|")
    lines+=['','경과 시간은 Space 전과 완료 후 종료까지의 관찰 대기를 포함합니다. 모델 추론 속도 비교에 사용하지 않습니다.', '이전 버전의 R 재시행은 초기 상태 해시를 다시 측정하지 않았으므로 같은 초기 상태의 독립 증거로 쓰지 않습니다.', '미완료는 성공·실패 분모에 넣지 않습니다. 지시·물리 배치를 의도적으로 바꿨다면 False가 나온 이유를 적으세요.',
            '직접 적기: 바꾼 한 조건 / 보인 사실 / 원인 가설 / 다음 조건 또는 추가 데이터 / 채택·복원 이유']
    return '\n'.join(lines)+'\n'

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('pair');q.add_argument('manifest',type=Path);q.add_argument('--case-id',required=True)
    q=sub.add_parser('compare');q.add_argument('trials',nargs='+',type=Path);q.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='pair':print(json.dumps(pair(json.loads(a.manifest.read_text()),a.case_id),ensure_ascii=False,indent=2))
    else:
        a.output=new_output(a.output,directory=False)
        with a.output.open('w') as f:f.write(table(a.trials))
        print(a.output)
if __name__=='__main__':main()
