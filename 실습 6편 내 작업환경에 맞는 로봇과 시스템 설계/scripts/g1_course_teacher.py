"""Collect physical teacher demonstrations and record per-episode quality checks.

Keep the terminal open until collection completes. Failed candidates remain
available for inspection and are excluded from the training dataset.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from g1_course_common import ROOT, cp, read, save, digest, stop_owned
from g1_course_teacher_support import CASE_OPTIONS, subtitles
from g1_course_quality import metrics_for, review_flags
from g1_course_teacher_support import tail_rows
from factory.output_paths import prepare_output_directory
from factory.g1_diverse_demo_contract import checked_size, collection_conditions, collection_target_met
from g1_course_collection_helpers import verified_prior_episodes, choose_next_case, startup_graphics_crash



def make_plan(pilot, variation_seed=73117):
    if pilot:
        conditions = [dict(condition_id='nominal', delta_xy_m=[0,0], delta_yaw_deg=0., carton_size_m=[.2]*3),
            dict(condition_id='near_10mm_yaw_plus2', delta_xy_m=[.01,0], delta_yaw_deg=2., carton_size_m=[.2]*3),
            dict(condition_id='left_10mm_yaw_minus2', delta_xy_m=[0,.01], delta_yaw_deg=-2., carton_size_m=[.2]*3),
            dict(condition_id='smaller_2p5pct', delta_xy_m=[0,0], delta_yaw_deg=0., carton_size_m=[.195]*3),
            dict(condition_id='larger_2p5pct', delta_xy_m=[0,0], delta_yaw_deg=0., carton_size_m=[.205]*3)]
    else:
        conditions = collection_conditions(80, seed=variation_seed)
    # Both nominal variants first; variation attempts follow, each in a fresh process.
    plan=[dict(c, name=f'{i:03d}_{variant}_{c["condition_id"]}', variant=variant)
          for i,c in enumerate(conditions) for variant in ('open_cut_top','normal')]
    if pilot:
        order={'nominal':0,'smaller_2p5pct':1,'larger_2p5pct':2,'near_10mm_yaw_plus2':3,'left_10mm_yaw_minus2':4}
        plan.sort(key=lambda c:order[c['condition_id']])
    return plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--references',type=Path,required=True)
    p.add_argument('--quality-reference',type=Path,required=True)
    p.add_argument('--phase',choices=['pilot','collect'],default='pilot')
    p.add_argument('--pilot-review',type=Path)
    p.add_argument('--only-case',action='append',default=[])
    p.add_argument('--release-feedback-gain',type=float,default=.25)
    p.add_argument('--carry-hold-mode',choices=['absolute','reference'],default='reference')
    p.add_argument('--collection-plan',type=Path)
    p.add_argument('--variation-seed',type=int,default=73117)
    p.add_argument('--carryover',type=Path,help='Completed prior fresh collection; continue the same 40+40 target')
    p.add_argument('--prior-collections',nargs='*',type=Path,default=[],
                   help='Recover only verified complete episodes; original batch states remain unchanged')
    p.add_argument('--livestream',action='store_true')
    p.add_argument('--record-video',action='store_true')
    p.add_argument('--startup-retries',type=int,default=2)
    a=p.parse_args()
    out=a.output.resolve();out.relative_to((ROOT/'outputs/student').resolve())
    if out.exists():raise FileExistsError(out)
    if not 0<=a.startup_retries<=2:raise ValueError('At most two graphics-startup retries')
    if a.carryover and a.prior_collections:raise ValueError('Use one carryover mechanism')
    if a.phase=='collect':
        review=read(a.pilot_review) if a.pilot_review else {}
        if not review.get('approved_for_expanded_collection'):
            raise ValueError('Pilot motion review required before expanded collection')
        if not review.get('teacher_source_sha256') or review.get('carry_hold_mode')!=a.carry_hold_mode:
            raise ValueError('Reviewed teacher code and carry mode must be explicitly recorded')
        for name,sha in review['teacher_source_sha256'].items():
            path=(ROOT/name).resolve();path.relative_to(ROOT)
            if digest(path)!=sha:raise ValueError('Teacher differs from reviewed pilot: '+name)
    plan=make_plan(a.phase=='pilot', a.variation_seed)
    if a.collection_plan:
        from factory.learner_settings import validate_groot_plan
        plan=validate_groot_plan(read(a.collection_plan))
    if a.only_case:
        plan=[c for c in plan if c['name'] in a.only_case]
        if len(plan)!=len(a.only_case):raise ValueError('Unknown/duplicate case selection')
    prepare_output_directory(out)
    files=[*ROOT.glob('factory/*.py'),*ROOT.glob('experiments/g1_*teacher*.py'),
           ROOT/'experiments/g1_adaptation_rollout.py', ROOT/'experiments/g1_feedback_support_release.py',
           ROOT/'experiments/g1_forward_navigation.py',ROOT/'experiments/g1_continuous_navigation.py',
           Path(__file__),ROOT/'scripts/g1_course_collection_helpers.py',ROOT/'scripts/g1_course_common.py',ROOT/'scripts/g1_course_teacher_support.py',
           ROOT/'scripts/g1_course_quality.py',ROOT/'scripts/encode_run.py']
    hashes={str(f.relative_to(ROOT)):digest(f) for f in files}
    for name in hashes:
        dest=out/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
    references={r['variant']:r['metrics'] for r in read(a.quality_reference)['episodes'] if r['origin']=='reviewed_original'}
    save(out/'protocol.json',dict(plan=plan,source_sha256=hashes,phase=a.phase,
        target_good_episodes=80,per_variant_target=40,per_variant_size_minimum=8,source_motion_references=2,
        generated_targets_are_not_training_data=True,mimic_api_used=False,
        teacher_inputs='privileged simulator geometry/contacts',student_inputs='head RGB + measured 43D joints + instruction',
        changes=['latched deceleration','geometry-aware support height','measured release tilt feedback','online grasp IK',
                 'physical extraction settling','body reach correction'],carry_hold_mode=a.carry_hold_mode,
        teacher_control=dict(receiving_handover_x_window_m=.12,lowering_actions=250,
            max_additional_crouch_m=.04,supported_release_speed_limit_m_s=.08,
            physical_success_and_motion_admission_unchanged=True),
        initial_variation=('diagnostic pilot: 10 mm translation, 2 degrees yaw, isotropic size 195/200/205 mm' if a.phase=='pilot'
                           else 'quality collection: translation +-5 mm, yaw +-.5 degrees, isotropic size 198/200/202 mm'),
        whole_motion_quality_gate='Reference-relative gates plus no stop restart, release <=20 degrees, final <=5 degrees',
        no_training_before_diverse_quality_dataset=True,course_weights_unchanged=True,
        candidate_order='Missing size coverage first, then missing type count',
        graphics_startup_retries=a.startup_retries))
    previous=read(a.carryover/'status.json') if a.carryover else None
    if previous and previous['status']!='completed':raise ValueError('Incomplete carryover collection')
    initial_counts=previous['by_variant'] if previous else {'normal':0,'open_cut_top':0}
    size_keys=('195','200','205') if a.phase=='pilot' else ('198','200','202')
    initial_sizes=previous['by_variant_size'] if previous else {v:{k:0 for k in size_keys} for v in initial_counts}
    if a.prior_collections:
        recovered=verified_prior_episodes(a.prior_collections,review['teacher_source_sha256'])
        initial_counts,initial_sizes=recovered['by_variant'],recovered['by_variant_size']
        save(out/'recovered_episodes.json',recovered)
    state=dict(status='running',phase='preparing',started_at=time.time(),updated_at=time.time(),
        attempted=0,planned=len(plan),quality_passed=0,by_variant={'normal':0,'open_cut_top':0},
        results=[],training_started=False,supervisor_pid=os.getpid())
    state.update(by_variant=dict(initial_counts),carryover_good_counts=dict(initial_counts),
                 by_variant_size={v:dict(values) for v,values in initial_sizes.items()})
    active=None
    def interrupt(*_):raise InterruptedError('Operator interruption')
    signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGINT,interrupt)
    def update(phase=None):
        if phase:state['phase']=phase
        state['updated_at']=time.time()
        elapsed=state['updated_at']-state['started_at']
        state['elapsed_s']=elapsed
        state['eta_remaining_s']=(elapsed/state['attempted']*(state['planned']-state['attempted'])) if state['attempted'] else None
        save(out/'status.json',state)
        save(out/'heartbeat.json',dict(updated_at=time.time(),pid=os.getpid(),phase=state['phase']))
        if (out/'STOP').exists():raise InterruptedError('STOP requested')
        if shutil.disk_usage(out).free < 60*1024**3:raise RuntimeError('Storage below reserved 60 GiB')
    def run(name,cmd,folder,container=None,timeout=1800):
        nonlocal active
        update(name);save(out/(name+'_command.json'),cmd)
        with (out/(name+'.log')).open('x') as stream:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
            active=(proc,folder,container);start=time.monotonic()
            while proc.poll() is None:
                state['active_elapsed_s']=time.monotonic()-start
                if (folder/'events.jsonl').exists():
                    samples=[r for r in tail_rows(folder/'events.jsonl',limit=131072) if r['event']=='review_teacher_sample']
                    if samples:
                        state['last_progress']={k:samples[-1][k] for k in ('step','phase','upright_cosine','bilateral')}
                update()
                if time.monotonic()-start>timeout:raise TimeoutError(name)
                time.sleep(3)
            active=None
            if proc.returncode:raise RuntimeError(f'{name} exit {proc.returncode}')
    try:
        pending=list(plan)
        while pending:
            if a.phase=='collect' and collection_target_met(state['by_variant'],state['by_variant_size']):break
            index=choose_next_case(pending,state['by_variant'],state['by_variant_size']) if a.phase=='collect' else 0
            if index is None:break
            case=pending.pop(index)
            for name,value in hashes.items():
                if digest(ROOT/name)!=value:raise RuntimeError('Source changed during collection: '+name)
            variant=case['variant'];name=case['name'];state['active_case']=case;state.pop('last_progress',None)
            size_key=str(round(case['carton_size_m'][0]*1000))
            if a.phase=='collect' and state['by_variant'][variant]>=40 and state['by_variant_size'][variant][size_key]>=8:continue
            source=a.references/variant
            recorded=read(source/'result.json');row=dict(recorded['recipe'])
            row['carton_offset_m']=[v+d for v,d in zip(row.get('carton_offset_m',[0,0,0]),[*case['delta_xy_m'],0])]
            row['carton_yaw_offset_rad']=row.get('carton_yaw_offset_rad',0)+case['delta_yaw_deg']*3.141592653589793/180
            row.update(condition_id=name,split='train',seed=a.variation_seed+state['attempted'])
            size=checked_size(case['carton_size_m']).tolist()
            options=dict(row,clean_mode='fixed_grasp_legacy_release',review_navigation_smoothing_s=0.,
                         **CASE_OPTIONS['11_open_box_continuous_turn_faster_walk'])
            options.update(review_diverse_teacher=True,carton_size_m=size,release_tilt_feedback_gain=a.release_feedback_gain,
                           carton_hold_mode=a.carry_hold_mode,review_receiver_x_window_m=.12)
            cfg=dict(source_trial=cp(source),source_variant=variant,prefix_actions=recorded['recorded_grasp_prefix_actions'],
                     reference_pose_file=cp(source/'mimic_info.npz'),reference_pose_sha256=digest(source/'mimic_info.npz'),
                     options=options)
            cfgfile=out/(name+'_teacher.json');recipefile=out/(name+'_recipe.json')
            save(cfgfile,cfg);save(recipefile,dict(trials=[row]))
            folder=out/'runs'/name
            cmd=['docker','exec','-e','PYTHONUNBUFFERED=1','-w','/factory','physical-ai-factory-dev',
                 '/isaac-sim/python.sh','experiments/g1_diverse_teacher_rollout.py','--output',cp(folder),
                 '--recipe',cp(recipefile),'--review-config',cp(cfgfile),'--mode','replay-teacher',
                 '--variant',variant,'--camera-latency','zero','--production-inspection-environment','--max-actions','2400']
            if a.record_video:cmd+=['--record-video']
            if a.livestream:
                cmd[2:2]=['-e','ISAACSIM_HOST='+os.environ.get('ISAACSIM_HOST','')]
                cmd+=['--livestream']
            for retry in range(a.startup_retries+1):
                run_name=name if retry==0 else name+f'_startup_retry_{retry:02d}'
                folder=out/'runs'/run_name
                cmd[cmd.index('--output')+1]=cp(folder)
                try:
                    run(run_name,cmd,folder,'physical-ai-factory-dev')
                    break
                except RuntimeError:
                    # Keep the crash log/output directory. Restart the same
                    # condition in a separate directory without rewriting it.
                    physical=any((folder/p).exists() for p in
                        ('trials.json','trial_000/trajectory.npz','trial_000/review_samples.json'))
                    if (folder/'events.jsonl').exists():
                        physical=physical or 'review_teacher_sample' in (folder/'events.jsonl').read_text(errors='replace')
                    if retry>=a.startup_retries or not startup_graphics_crash((out/(run_name+'.log')).read_text(errors='replace'),physical):
                        raise
                    state.setdefault('startup_retries',[]).append(dict(case=name,attempt=retry,
                        log=run_name+'.log',reason='graphics initialization segmentation fault',time=time.time()))
                    update('retry_graphics_startup');time.sleep(5)
            if not (folder/'trials.json').exists():raise RuntimeError('Simulator exited without result: '+name)
            result=read(folder/'trials.json')[0]
            if a.record_video:
                subtitles(folder,name,result)
                run(name+'_encode',[sys.executable,'scripts/encode_run.py',str(folder)],folder,timeout=300)
                for video in read(folder/'video_manifest.json'):
                    if digest(folder/video['file'])!=video['sha256']:raise RuntimeError('Encoded video hash mismatch')
                    subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(folder/video['file']),'-f','null','-'],check=True,timeout=120)
            flags=[];metrics={}
            try:
                metrics,_=metrics_for(read(folder/'trial_000/review_samples.json'),read(folder/'trial_000/review_phases.json'),result)
                flags=review_flags(metrics,references[variant],result['success'])
                if metrics['stop_resume_count']:flags.append('stop_restart_not_allowed')
                if metrics['release_max_tilt_deg']>20:flags.append('release_peak_over20')
                if metrics['final_tilt_deg']>5:flags.append('final_not_upright')
            except ValueError as exc:flags=['incomplete_quality_evidence: '+str(exc)]
            passed=bool(result['success'] and not flags)
            report=dict(case=case,physical_success=result['success'],reason=result['reason'],metrics=metrics,quality_flags=flags,
                        quality_screen_passed=passed,training_eligible=False,visual_review='pending',
                        source_run=str(folder.relative_to(ROOT)),trajectory_sha256=digest(folder/'trial_000/trajectory.npz'))
            save(folder/'quality_report.json',report);state['results'].append(report)
            state['attempted']+=1;state['quality_passed']+=int(passed);state['by_variant'][variant]+=int(passed)
            state['by_variant_size'][variant][size_key]+=int(passed)
            update()
        state.update(status='completed',phase='pilot_motion_review' if a.phase=='pilot' else 'dataset_quality_review',
                     target_reached=collection_target_met(state['by_variant'],state['by_variant_size']))
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,(InterruptedError,KeyboardInterrupt)) else 'failed',error=repr(exc))
        raise
    finally:
        if active:
            proc,folder,container=active
            if proc.poll() is None:
                if container:stop_owned(container,folder)
                else:proc.terminate()
                proc.wait(timeout=45)
        state['updated_at']=time.time();save(out/'status.json',state)


if __name__=='__main__':main()
