"""Choose demonstration rows, validate student splits, and compare live trial evidence."""

from pathlib import Path as _RunPath
import sys as _run_sys
_run_sys.path.insert(0, str(next(p for p in _RunPath(__file__).resolve().parents if (p / "course_runs.py").is_file())))
from course_runs import new_output

import argparse
import base64
import hashlib
import html
import io
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def validate_split(plan, valid):
    groups=[]
    for key in ('episodes','holdout_episodes'):
        values=plan.get(key,[])
        if not isinstance(values,list) or not values or any(type(v) is not int for v in values):
            raise ValueError(f'{key}: provide a nonempty list of integer episode IDs')
        if len(set(values))!=len(values) or not set(values)<=set(valid):
            raise ValueError(f'{key}: duplicate or unknown episodes')
        groups.append(set(values))
    if groups[0]&groups[1]:raise ValueError('Training and holdout overlap')
    if not str(plan.get('hypothesis','')).strip():raise ValueError('Write a hypothesis first')
    return plan

AB_POLICIES = {
    "act_50k": "A", "diffusion_50k": "A",
    "act_object_50k": "B", "diffusion_object_50k": "B",
}


def checkpoint_identity(checkpoint):
    """Read the stored path without requiring the original GPU server."""
    path = Path(checkpoint)
    if path.name == "pretrained_model":
        path = path.parent
    if path.parent.name != "checkpoints" or not re.fullmatch(r"[0-9]{1,12}", path.name):
        return "custom", "custom", None
    step = int(path.name)
    run = path.parent.parent
    if run.name == "train" and run.parent.parent.name == "training":
        return "C", run.parent.name, step
    # The distributed C reference reuses the independent ACT 100K run.
    if run.parent.name == "results" and re.fullmatch(r"train_act_100k(?:__run[0-9]+)?", run.name):
        return "C", "act_h100_a100_o1_reference", step
    # Repeated training runs use train_<policy>__run002, etc.
    if run.parent.name == "results" and run.name.startswith("train_"):
        key = re.sub(r"__run[0-9]+$", "", run.name[6:])
        if key in AB_POLICIES and step == 50000:
            return AB_POLICIES[key], key, step
    return "custom", "custom", step


def baseline_policy(row):
    """Accept old records only when the checkpoint confirms the policy."""
    if not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str):
        return None
    group, key, step = checkpoint_identity(row["checkpoint"])
    if key not in AB_POLICIES or group != AB_POLICIES[key]:
        return None
    if (row.get("policy") != key or row.get("experiment", group) != group
            or row.get("checkpoint_step", step) != step or row.get("suite") != "libero_object"):
        return None
    return key


def compare(paths):
    # Do not redirect a selected trial to a later run.
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    for path, row in zip(paths, rows):
        if (not isinstance(row, dict) or not {"task_id", "seed", "complete", "success", "steps"} <= row.keys()
                or not isinstance(row.get("elapsed_s"), (int, float))):
            raise SystemExit(f"실행 기록을 확인하세요: {path}")
    policies = [baseline_policy(row) for row in rows]
    keys = ("suite", "task_id", "seed", "initial_index", "max_steps", "initial_state_sha256")
    measured = all(r.get("trial") is not None and r.get("initial_state_trial") == r["trial"]
                   and r.get("initial_state_sha256") and all(r.get(k) is not None for k in keys)
                   for r in rows)
    missing = sorted(set(AB_POLICIES) - set(policies))
    matched = (len(rows) == len(AB_POLICIES) and not missing and measured
               and all(all(r[k] == rows[0][k] for k in keys) for r in rows))
    lines = ["# 같은 조건에서 정책·데이터 비교", f"비교 조건 일치: {matched}",
             "빠진 기본 모델: " + (", ".join(missing) or "없음")]
    if not matched:
        lines.append("실험 A·B의 50K 모델 네 개를 하나씩 선택하고 과제, seed, 초기 상태와 최대 단계 수를 확인하세요.")
    lines += ["미완료 실행은 성공률 계산에서 제외하세요.",
              "|실험|정책|학습 단계|과제|seed|완료|성공|동작 단계|경과초(대기 포함)|실행초|근거|",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p, r, key in zip(paths, rows, policies):
        group, label, step = checkpoint_identity(str(r.get("checkpoint") or ""))
        if not key and group != "C":
            group, label = "비교 제외", "별도 모델 또는 확인 불가"
        lines.append(f"|{group}|{label}|{step or '-'}|{r['task_id']}|{r['seed']}|{r['complete']}|"
                     f"{r['success']}|{r['steps']}|{r['elapsed_s']:.1f}|{r.get('active_elapsed_s','미측정')}|{p}|")
    lines += ["", "직접 적기: 처음 어긋난 단계 / 보인 사실 / 원인 가설 / 다음에 바꿀 조건 한 개 / 채택·복원 이유"]
    return '\n'.join(lines) + '\n'


def pick_trials():
    """Pick one saved first trial per policy, newest runs first."""
    groups = {policy: [] for policy in AB_POLICIES}
    excluded = 0
    for path in sorted((ROOT / "results/live").glob("*/trial_0.json"), reverse=True):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"읽을 수 없는 기록을 건너뜁니다: {path}")
            continue
        policy = baseline_policy(row)
        if (not policy or row.get("trial") != 0
                or not {"task_id", "seed", "complete", "success", "steps", "elapsed_s"} <= row.keys()
                or not isinstance(row["elapsed_s"], (int, float))):
            excluded += 1
            continue
        groups[policy].append((path, row))
    if excluded:
        print(f"기본 비교에서 제외한 기록 {excluded}개 (다른 실험, 추가 학습 또는 정보 부족)")
    missing = [key for key, items in groups.items() if not items]
    if missing:
        raise SystemExit("3-2와 3-3에서 기본 50K 모델로 다음 정책을 실행하세요: " + ", ".join(missing))
    chosen = []
    for policy, items in groups.items():
        print(policy)
        for i, (path, row) in enumerate(items, 1):
            print(i, path.parent.name, "과제", row.get("task_id"), "seed", row.get("seed"),
                  "완료", row.get("complete"), row.get("checkpoint", ""))
        index = 1
        if len(items) > 1:
            while True:
                value = input("비교할 기록 번호: ").strip()
                if value.isdecimal() and 1 <= int(value) <= len(items):
                    index = int(value)
                    break
                print("목록에 있는 번호를 선택하세요.")
        chosen.append(items[index - 1][0])
    return chosen


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    view=sub.add_parser('view');view.add_argument('--repo',default='HuggingFaceVLA/libero');view.add_argument('--episode',type=int,required=True);view.add_argument('--frame',type=int,default=0);view.add_argument('--output',type=Path,required=True)
    select=sub.add_parser('select');select.add_argument('--repo',default='HuggingFaceVLA/libero');select.add_argument('--plan',type=Path,required=True);select.add_argument('--output',type=Path,required=True)
    report=sub.add_parser('compare');report.add_argument('trials',type=Path,nargs='*');report.add_argument('--pick',action='store_true');report.add_argument('--output',type=Path,required=True)
    for reader in (view,select):reader.add_argument('--dataset-root',type=Path,help='Reuse an existing local dataset directory')
    a=p.parse_args()
    if a.command == 'compare':
        if a.pick == bool(a.trials):
            p.error('compare에는 --pick 또는 비교할 파일 목록 중 하나를 지정하세요.')
        rendered = compare(pick_trials() if a.pick else a.trials)
    else:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        dataset_kwargs={} if a.dataset_root is None else {'root':a.dataset_root}
        if a.dataset_root is not None and not (a.dataset_root/'meta/info.json').is_file():
            p.error('dataset-root must contain the existing meta/info.json')
        if a.command=='select':
            ds=LeRobotDataset(a.repo,download_videos=False,**dataset_kwargs)
            valid=[int(row['episode_index']) for row in ds.meta.episodes]
            plan=validate_split(json.loads(a.plan.read_text()),valid)
            plan.update(repo_id=a.repo,source_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest())
            rendered=json.dumps(plan,ensure_ascii=False,indent=2)
        else:
            from PIL import Image
            import numpy as np
            ds=LeRobotDataset(a.repo,episodes=[a.episode],**dataset_kwargs);
            if not 0<=a.frame<len(ds):raise ValueError('Frame outside selected episode')
            row=ds[a.frame]
            if int(row['episode_index'])!=a.episode:raise ValueError('Unexpected episode mapping')
            values={};images=[]
            for key,value in row.items():
                if hasattr(value,'detach'):value=value.detach().cpu().numpy()
                if key.startswith('observation.images.'):
                    pixels=np.asarray(value);pixels=np.moveaxis(pixels,0,-1) if pixels.shape[0] in (1,3) else pixels
                    pixels=np.clip(pixels*255,0,255).astype('uint8') if pixels.dtype!=np.uint8 else pixels
                    buf=io.BytesIO();Image.fromarray(pixels.squeeze()).save(buf,format='PNG')
                    images.append(f'<figure>{html.escape(key)}<br><img width="400" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"></figure>')
                else:values[key]=value.tolist() if hasattr(value,'tolist') else value
            rendered='<!doctype html><meta charset="utf-8"><h1>같은 시점의 카메라·상태·행동</h1>'+''.join(images)+'<pre>'+html.escape(json.dumps(values,ensure_ascii=False,indent=2))+'</pre>'
    a.output=new_output(a.output,directory=False);a.output.write_text(rendered);print(a.output)

if __name__=='__main__':main()
