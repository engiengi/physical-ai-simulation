"""Portable evidence index. Never runs inference or rewrites native model outputs."""
import hashlib
import html
import json
import os
import re
import shutil
from pathlib import Path

MEDIA={'.png','.jpg','.jpeg','.mp4','.webm','.mov'}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def category(rel):
    parts=rel.parts;name=rel.name
    if any(x.lower().endswith('runtime') or x in ('protocol_pilot','failed_attempts','smoke') for x in parts):return None
    if 'manuscript' in parts and rel.suffix in MEDIA|{'.csv','.md'}:return 'manuscript'
    if any(x in parts for x in ('input_video','input_images')):
        return 'input/videos' if rel.suffix in {'.mp4','.mov','.webm'} else 'input/images' if rel.suffix in MEDIA else None
    if 'input' in parts and rel.suffix in MEDIA:return 'input/images'
    if any(x in parts for x in ('rollout_video','recorded_continuation')) and rel.suffix in MEDIA:
        return 'rollout' if 'rollout_video' in parts else 'input/recorded_continuation'
    if any(x in parts for x in ('result_video','predicted_video','final_images')) and rel.suffix in MEDIA:return 'predictions'
    if name in ('actions.npy','actions_native.npy','final_frames.png','progress.png','progress.npy'):return 'predictions'
    if name in ('results.csv','summary.json','robotwin_summary.json','attention_success.csv','verification.json','manual_review.json'):return 'evaluation'
    return None

def package(experiment,source,dest):
    source,dest=Path(source).resolve(),Path(dest).resolve()
    if source==dest:raise ValueError('Native source and presentation directory must differ')
    if not source.is_dir():raise ValueError('Missing native evidence')
    for part in ('input','predictions','rollout','evaluation','manuscript','logs'): (dest/part).mkdir(parents=True,exist_ok=True)
    rows=[];seen=set()
    # Collect paths first so creating presentation files cannot enter this traversal.
    files=sorted(p for p in source.rglob('*') if p.is_file() and not p.is_symlink()
                 and not (dest.is_relative_to(source) and p.is_relative_to(dest)))
    for path in files:
        rel=path.relative_to(source);group=category(rel)
        if not group:continue
        sha=digest(path)
        if (group,sha) in seen:continue
        seen.add((group,sha))
        # Native Markdown retains relative links to adjacent evidence; don't duplicate it.
        parts=list(rel.parts)
        if parts and (re.match(r'^[ODT]\d_',parts[0]) or parts[0]=='baseline'):parts.pop(0)
        parts=[x for x in parts if x not in ('input_video','input_images','input','result_video','predicted_video','final_images','rollout_video','manuscript')]
        target=path if path.suffix=='.md' else dest/group/Path(*parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if digest(target)!=sha:raise ValueError(f'Presentation conflict: {target}; preserve both versions')
        else:
            # Hard links avoid a second disk allocation. rsync/export works as ordinary files.
            try:os.link(path,target)
            except OSError:shutil.copy2(path,target)
        rows.append({'role':group,'path':os.path.relpath(target,dest),
                     'native_path':os.path.relpath(path,dest),'sha256':sha,'bytes':path.stat().st_size})
    manifest={'experiment':experiment,'status':'packaged_evidence','native_root':os.path.relpath(source,dest),
              'note':'Historical evidence preserved byte-for-byte. Generated futures are not actual environment rollouts. No new inference during packaging.',
              'files':rows}
    (dest/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    body=['<!doctype html><meta charset="utf-8"><style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}img,video{max-width:95%;max-height:550px}section{border-top:1px solid #bbb;padding:15px}</style>',
          f'<h1>{html.escape(experiment)}</h1><p>Compare the inputs and model predictions, then inspect actual rollouts and evaluation records where available.</p>']
    text=[f'# {experiment}\n\n', '입력과 모델 예측을 먼저 확인하고, 실제 환경 실행과 평가 기록이 있는 경우 함께 비교하세요.\n\n',
          '- [전체 자료 보기](index.html)\n- [파일 목록·출처·SHA256](manifest.json)\n']
    for role,label in [('input/images','입력 사진'),('input/videos','원본 입력 영상'),('input/recorded_continuation','기록된 후속 영상 — 생성 Action의 실행 결과 아님'),('predictions','모델 예측'),('rollout','실제 환경 실행'),('evaluation','평가 기록'),('manuscript','비교 그림·영상')]:
        selected=[r for r in rows if r['role']==role]
        text.append(f'\n## {label}\n\n')
        body.append(f'<section><h2>{label} ({len(selected)})</h2>')
        if not selected:text.append('이 실험에는 해당 자료가 없습니다.\n')
        for i,r in enumerate(selected):
            link=r['path'];name=Path(link).name
            if i<10:text.append(f'- [{name}]({link})\n')
            body.append(f'<p><a href="{html.escape(link)}">{html.escape(link)}</a></p>')
            if i<4:
                if Path(link).suffix in {'.png','.jpg','.jpeg'}:body.append(f'<img loading="lazy" src="{html.escape(link)}">')
                elif Path(link).suffix in {'.mp4','.webm'}:body.append(f'<video controls preload="none" src="{html.escape(link)}"></video>')
        body.append('</section>')
    text.append(f'\n## 원문 기록\n\n`{os.path.relpath(source,dest)}`에서 모델 원문 응답과 실행 기록을 확인할 수 있습니다. 기록의 절대 경로는 해당 실험 환경의 경로입니다. 직접 실행할 때는 프로젝트의 `실습5편_실행매뉴얼.pdf`에 안내된 경로를 사용하세요.\n')
    (dest/'README.md').write_text(''.join(text))
    (dest/'index.html').write_text('\n'.join(body))
    return manifest
