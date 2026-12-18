"""Validate videos and extract trace-linked screenshots of a completed factory run."""
import argparse,json,subprocess,csv,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('run');a=p.parse_args();folder=Path(__file__).resolve().parent/'outputs'/a.run
result=json.loads((folder/'result.json').read_text());trace=json.loads((folder/'trace.json').read_text());events=json.loads((folder/'events.json').read_text())
conditions=json.loads((folder/'conditions.json').read_text())
stage_seconds={};phase_seconds={}
for i,row in enumerate(trace):
    end=trace[i+1]['sim_time'] if i+1<len(trace) else result['sim_seconds']
    dt=max(0.,end-row['sim_time'])
    stage_seconds[row['stage']]=stage_seconds.get(row['stage'],0.)+dt
for event in events:
    if event['event']=='motor_phase_completed':
        phase_seconds[event['phase']]=phase_seconds.get(event['phase'],0.)+event['elapsed_s']
api_seconds=sum(json.loads(p.read_text()).get('api_wall_seconds',0.) for p in (folder/'responses').glob('*.json'))
(folder/'timing_breakdown.json').write_text(json.dumps(dict(
    motion_profile=conditions.get('motion_profile'),carrier_style=conditions.get('carrier_style','basic'),
    sim_seconds=result['sim_seconds'],wall_seconds=result['wall_seconds'],
    simulation_seconds_by_stage=stage_seconds,completed_motor_seconds_by_phase=phase_seconds,
    api_wall_seconds_sum=api_seconds,physical_success=result['success'],
    note='Stage totals use the recorded simulation timeline. API seconds are wall-clock durations. Failed or incomplete tasks are not speed-up successes.'),indent=2))
frames=folder/'frames';frames.mkdir(exist_ok=True);media={}
for name in ['rollout.mp4','synchronized.mp4']:
    path=folder/name
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_format','-show_streams','-of','json',str(path)]))
    subprocess.run(['ffmpeg','-v','error','-i',str(path),'-f','null','-'],check=True)
    media[name]={'seconds':float(probe['format']['duration']),'decode':'passed'}
items=[]
for phase,label in [('approach_ground','수거 대상과 공장 배치'),('lift','바닥 자재 파지'),('stow','등 위 적재 또는 작업 후 팔 수납'),('navigate','수거함으로 이동'),('lift_cargo','등 위 자재 재파지'),('clear_bin','수거함 하역')]:
    rows=[r for r in trace if r['phase']==phase]
    if not rows:continue
    # Keep the sample inside the phase: the first encoded frame can lag the
    # physics trace by a few render ticks during camera warm-up.
    at=min(max(rows[0]['sim_time'],rows[-1]['sim_time']-.32),media['rollout.mp4']['seconds']-.1)
    dest=frames/(phase+'.png');subprocess.run(['ffmpeg','-y','-v','error','-ss',str(at),'-i',str(folder/'rollout.mp4'),'-frames:v','1',str(dest)],check=True)
    items.append((label,at,dest.relative_to(folder)))
# Keep repeated phases at different docks separate. Grouping by phase name
# would misreport the entire route length as stationary drift.
segments=[]
for row in trace:
    if not segments or segments[-1][0]['phase']!=row['phase']:segments.append([])
    segments[-1].append(row)
metrics=[]
for rows in segments:
    xyz=np.array([r['base'] for r in rows])
    metrics.append({'phase':rows[0]['phase'],'start':rows[0]['sim_time'],'end':rows[-1]['sim_time'],
        'base_xy_range_m':np.ptp(xyz[:,:2],axis=0).tolist(),'body_height_range_m':[float(xyz[:,2].min()),float(xyz[:,2].max())]})
(folder/'media_validation.json').write_text(json.dumps(media,indent=2));(folder/'motion_metrics.json').write_text(json.dumps(metrics,indent=2))
with (folder/'tool_timeline.csv').open('w',newline='') as stream:
    table=csv.writer(stream);table.writerow(['simulation_seconds','event','tool_or_phase','details'])
    for event in events:
        table.writerow([event['sim_time'],event['event'],event.get('name',event.get('phase','')),json.dumps(event,ensure_ascii=False)])
materials='스풀 + 포장 완충재' if conditions.get('items',1)==2 else result['material']
lines=[f'# 공장 자재 수거: {a.run}','',f'- 실제 수거함 판정: {"성공" if result["success"] else "실패"}',
 f'- 판단 방식: {result["reasoner"]} / 조건: {result["condition"]} / 자재: {materials}',
 f'- 수거 시도: {result["collect_attempts"]}회 / 시뮬레이션 {result["sim_seconds"]:.1f}초 / 계산 {result["wall_seconds"]:.1f}초',
 '- 다른 생산 로봇은 대기 상태. 기존 공장 파일은 변경하지 않은 독립 수거 실행.',
 '- 보행: 공식 RL / 팔: IK / 정지: 기준 지지 자세 / 물체 부착·순간 이동 없음.',
 '- 자기 충돌 비활성화. 알려진 관측 구역·수거함과 시뮬레이터의 로봇 위치 추정 사용.',
 ('- 자재 접근·파지는 관측한 픽셀·깊이에서 목표를 계산한다. 실제 로봇 안전성과 반복 성공률은 별도 검증 필요.'
  if result['reasoner']=='er2' else '- SCRIPTED 제어 진단: ER2 호출 없이 시뮬레이터 물체 좌표로 목표를 계산한다. AI 성능 평가에 합산하지 않는다.'),'',
 '[전체 영상](rollout.mp4) · [카메라·API·제어 동기 화면](synchronized.mp4) · [판정](result.json) · [조건](conditions.json)','',
 '## 도구 호출 시각','', '| 시각(시뮬레이션 초) | 도구 |','|---|---|']
for e in events:
    if e['event']=='tool_call':lines.append(f'| {e["sim_time"]:.2f} | `{e["name"]}` |')
if (folder/'review.mp4').exists():
    lines+=['','[로그 동기화 최종 검토 영상](review.mp4) · [최종 화면](final_review.png)',
        '','원본 실행 속도를 유지하고 실제 API 이벤트로 오른쪽 패널을 구성했다. 끝에는 최종 판정 화면 2초를 추가했다.']
if 'normal_demo_automatic_check' in result:
    lines+=['','## 정상 실행 확인','',
        f'- 자동 검사: {result["normal_demo_automatic_check"]}. 실패 주입·도구 호출 거절 없음, 자재별 첫 수거·첫 하역 성공, 최종 수거함 배치를 함께 확인한다.',
        '- 시각 검토는 전체 원본의 접촉·운반·해제 장면과 대조한다. 한 번의 정상 실행으로 반복 성공률을 추정하지 않는다.',
        '', '| 시각(초) | 동작 | 실제 물체 이동 | 성공 |','|---|---|---|---|']
    for row in result.get('physical_tool_audits',[]):
        lines.append(f'| {row["sim_time"]:.2f} | {row["tool"]} | {", ".join(row["newly_transferred"])} | {row["success"]} |')
if (folder/'visual_review.json').exists():
    review=json.loads((folder/'visual_review.json').read_text())
    lines+=['','[영상 검토 기록](visual_review.json)']
    if review.get('model_wording_note_ko'):lines+=['',review['model_wording_note_ko']]
if (folder/'layout.json').exists():
    layout=json.loads((folder/'layout.json').read_text())
    lines+=['','## 자재 배치와 접근','',f'- 배치: `{layout["name"]}` / `{layout.get("placement","fixed")}` / seed `{layout.get("placement_seed","-")}` · 생산 로봇 정차 중 수거.',
            ('- 자재 정답 좌표는 초기 장면 설정과 독립 평가에만 사용한다. ER2에는 카메라 RGB와 도구 상태가 전달된다.'
             if result['reasoner']=='er2' else '- 정답 좌표를 목표로 사용하는 내부 제어 진단이다. 실제 관측 기반 실행과 구분한다.'),
            '', '| 구역 | 도킹 위치 x, y(m) | 접근 방향(rad) |','|---|---|---|']
    for name,dock in layout['docks_xy_yaw'].items():lines.append(f'| {name} | {dock[0]:.2f}, {dock[1]:.2f} | {dock[2]:.2f} |')
    if conditions.get('background')=='industrial':
        lines+=['','iw.hub 본체와 기존 `industrial_cell`의 높은 적재 모듈·파란 트레이를 함께 구성했다. `background_config.json`에 설정을 보관한다.']
if result.get('objects'):
    lines+=['','## 물체별 최종 판정','', '| 물체 | 수거함 안에 안정 배치 | 최종 좌표(m) |','|---|---|---|']
    for name,value in result['objects'].items():
        lines.append(f'| {name} | {value["in_bin"]} | '+', '.join(f'{v:.3f}' for v in value['position'])+' |')
if conditions.get('condition')=='grasp_miss':
    calls=[e for e in events if e['event']=='tool_call' and e['name']=='collect']
    if len(calls)>1:
        oid=calls[1]['arguments'].get('observation_id')
        if oid and (folder/'observations'/f'{oid}_front.png').exists():
            lines+=['','## 실패 후 ER2가 실제로 본 두 사진','',
                f'관측 {oid}를 입력받은 뒤 {calls[1]["sim_time"]:.2f}초에 `collect`를 다시 호출했다.',
                '',f'![바닥에 남은 자재](observations/{oid}_front.png)','',f'![빈 적재함](observations/{oid}_cargo.png)','']
lines+=['','## 실제 실행 화면','']
for label,at,path in items:lines +=[f'### {label} ({at:.1f}초)','',f'![{label}]({path})','']
(folder/'결과요약.md').write_text('\n'.join(lines));print(folder/'결과요약.md')
checksums={}
for path in sorted(folder.rglob('*')):
    if not path.is_file() or path.name=='file_checksums.json':continue
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    checksums[str(path.relative_to(folder))]=digest.hexdigest()
(folder/'file_checksums.json').write_text(json.dumps(checksums,indent=2))
