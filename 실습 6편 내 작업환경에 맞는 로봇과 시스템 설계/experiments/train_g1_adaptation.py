"""Small GR00T N1.6 action-head adaptation using official data/model contracts.

Frozen VLM features are cached from actual RGB, not fabricated observations.
No changes to Homie, joint mapping, normalization or action semantics.
"""
import argparse, hashlib, json, random, shutil, sys, time
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True)
p.add_argument('--steps',type=int,default=300);p.add_argument('--batch-size',type=int,default=2)
p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--seed',type=int,default=718)
p.add_argument('--balanced-phases',action='store_true',help='Equal normal/open, then equal transport/release when available; source episodes uniform')
p.add_argument('--validation-anchors',type=int,default=64)
p.add_argument('--rollout-validation-only',action='store_true',
    help='For one-source Mimic data: do not invent a source-disjoint offline split; evaluate a fixed checkpoint in fresh physical rollouts')
p.add_argument('--initial-checkpoint',help='Continue adaptation from a saved model; optimizer is newly initialized')
p.add_argument('--normal-probability',type=float,default=.5)
p.add_argument('--train-scope',choices=['full-action-head','projectors','decoder-last','decoder','vision-action'],default='full-action-head',
    help='Official trainability flags; projectors freezes diffusion model and feature layer norm')
p.add_argument('--reuse-feature-cache',help='Prior training directory; dataset, base weights and frozen backbone must match')
p.add_argument('--reuse-compatible-feature-cache',help='Content-addressed reuse after exact frozen backbone, processor and normalization checks')
p.add_argument('--priority-episode-prefix',action='append',default=[])
p.add_argument('--priority-probability',type=float,default=0.)
p.add_argument('--retention-transport',type=float,default=0.)
p.add_argument('--retention-release',type=float,default=0.)
p.add_argument('--save-at-step',type=int,action='append',default=[],help='Save an inference checkpoint without changing live optimizer parameters')
p.add_argument('--visual-lr',type=float,default=2e-6)
p.add_argument('--warmup-steps',type=int,default=0)
p.add_argument('--balanced-source-groups',action='store_true',default=None,help='Sample independent source groups before replayed episodes; enabled automatically for vision-action')
a=p.parse_args()
if any(not 0<s<a.steps for s in a.save_at_step):raise ValueError('Intermediate save steps must be inside the training budget')
if not 0<=a.warmup_steps<=a.steps:raise ValueError('Warmup must fit inside the training budget')
if not 0<a.normal_probability<1:raise ValueError('Normal sampling probability must be between zero and one')
if a.reuse_feature_cache and a.reuse_compatible_feature_cache:raise ValueError('Choose one feature cache reuse mode')
if not 0<=a.priority_probability<=1:raise ValueError('Invalid correction replay probability')
if a.priority_probability and not a.priority_episode_prefix:raise ValueError('Correction replay requires explicit episode prefixes')
online_visual=a.train_scope=='vision-action'
if a.balanced_source_groups is None:a.balanced_source_groups=online_visual
if online_visual and (a.reuse_feature_cache or a.reuse_compatible_feature_cache):
    raise ValueError('Trainable vision requires fresh augmented RGB, never cached backbone features')
if a.balanced_source_groups and not a.balanced_phases:
    raise ValueError('Source balance requires variant/phase balance')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.g1_training_sampling import feature_key,compatible_cache,select_episode,select_source_balanced_episode,select_mixed_source_episode,warmup_factor
from isaaclab_arena_gr00t.utils.groot_path import ensure_groot_deps_in_path
ensure_groot_deps_in_path()
import numpy as np, torch
from PIL import Image
from transformers.feature_extraction_utils import BatchFeature
from factory.g1_standalone_policy import load_policy_classes
Gr00tClosedloopPolicy,Gr00tClosedloopPolicyArgs=load_policy_classes()
from isaaclab_arena_gr00t.utils.joints_conversion import remap_sim_joints_to_policy_joints_from_np
from isaaclab_arena_gr00t.policy.gr00t_core import build_gr00t_policy_observations
from gr00t.data.types import VLAStepData,MessageType
root=Path('/factory');out=Path(a.output)
if out.exists():raise RuntimeError('Choose a new training directory')
data=Path(a.data);manifest=json.loads((data/'manifest.json').read_text())
image_root=data if manifest.get('image_root')=='dataset' else root
samples=[json.loads(l) for l in (data/'samples.jsonl').open()]
if a.rollout_validation_only and any(s['split']!='train' for s in samples):
    raise ValueError('Rollout-only validation requires an explicitly training-only dataset')
for split in (['train'] if a.rollout_validation_only else ['train','validation']):
    opened=[ep for ep in manifest['episodes'] if ep['split']==split and ep['variant']=='open_cut_top']
    if len(opened)<(2 if split=='train' else 1):raise RuntimeError('Need successful open-carton demonstrations in both source-disjoint splits')
    normal=[ep for ep in manifest['episodes'] if ep['split']==split and ep['variant']=='normal']
    if not normal:raise RuntimeError('Need successful normal-carton demonstrations in both source-disjoint splits')
from factory.output_paths import prepare_output_directory
prepare_output_directory(out);started=time.monotonic()
random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
config_path=Path('isaaclab_arena_gr00t/policy/config/g1_locomanip_gr00t_closedloop_config.yaml')
if a.initial_checkpoint:
    import yaml
    config=yaml.safe_load(config_path.read_text());config['model_path']=str(Path(a.initial_checkpoint).resolve())
    config_path=out/'initial_policy_config.yaml';config_path.write_text(yaml.safe_dump(config))
policy=Gr00tClosedloopPolicy(Gr00tClosedloopPolicyArgs(policy_config_yaml_path=str(config_path),policy_device='cuda',num_envs=1))
model=policy.policy.model;processor=policy.policy.processor;processor.eval()
model.requires_grad_(False);model.backbone.eval()
full_head=a.train_scope in ('full-action-head','vision-action')
model.action_head.set_trainable_parameters(True,full_head,full_head)
if online_visual:
    model.backbone.set_trainable_parameters(False,True,0)
    from gr00t.model.gr00t_n1d6.image_augmentations import build_image_transformations,build_image_transformations_albumentations
    jitter=dict(brightness=.3,contrast=.4,saturation=.5,hue=.08)
    if processor.use_albumentations:
        processor.train_image_transform,processor.eval_image_transform=build_image_transformations_albumentations(
            processor.image_target_size,processor.image_crop_size,processor.random_rotation_angle,
            jitter,processor.shortest_image_edge,processor.crop_fraction)
    else:
        processor.train_image_transform,processor.eval_image_transform=build_image_transformations(
            processor.image_target_size,processor.image_crop_size,processor.random_rotation_angle,jitter)
    processor.color_jitter_params=jitter
decoder_only=a.train_scope in ['decoder-last','decoder']
if decoder_only:
    model.action_head.requires_grad_(False)
    (model.action_head.action_decoder.layer2 if a.train_scope=='decoder-last' else model.action_head.action_decoder).requires_grad_(True)
if (a.retention_transport or a.retention_release) and not decoder_only:
    raise ValueError('Same-hidden official retention requires only the decoder to change')
for param in model.parameters():
    if param.requires_grad:param.data=param.data.float()
trainable=[param for param in model.parameters() if param.requires_grad]
for key,value in dict(tune_llm=False,tune_visual=online_visual,tune_projector=True,tune_diffusion_model=full_head,tune_vlln=full_head).items():setattr(model.config,key,value)
def parameter_hash(module):
    digest=hashlib.sha256()
    for name,param in module.named_parameters():
        digest.update(name.encode());digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
frozen_modules=({'language_model':model.backbone.model.language_model} if online_visual else {'backbone':model.backbone})
visual_before=parameter_hash(model.backbone.model.vision_model) if online_visual else None
if not full_head:frozen_modules.update(diffusion=model.action_head.model,feature_layer_norm=model.action_head.vlln)
if decoder_only:
    frozen_modules.update(state_encoder=model.action_head.state_encoder,action_encoder=model.action_head.action_encoder,
        position_embedding=model.action_head.position_embedding)
    if a.train_scope=='decoder-last':frozen_modules['decoder_first']=model.action_head.action_decoder.layer1
frozen_before={name:parameter_hash(module) for name,module in frozen_modules.items()}
base=Path(policy.policy_config.model_path)
details={'argv':sys.argv,'dataset':str(data),'dataset_sha256':hashlib.sha256((data/'samples.jsonl').read_bytes()).hexdigest(),
    'base_checkpoint':str(base),'base_weights_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in base.glob('*.safetensors')},
    'trainable_parameters':sum(p.numel() for p in trainable),'total_parameters':sum(p.numel() for p in model.parameters()),
    'frozen':list(frozen_modules),'trained':a.train_scope,
    'trainable_parameter_names':[name for name,param in model.named_parameters() if param.requires_grad],
    'frozen_parameter_hashes_before':frozen_before,
    'precision':'FP32 trainable parameters/AdamW states, BF16 autocast; final BF16 inference checkpoint',
    'input_transform':'official deterministic evaluation image transform, unchanged normalization; no stochastic image augmentation',
    'feature_cache':'actual frozen VLM embeddings computed from each recorded RGB/state/language sample',
    'homie_changed':False,'steps':a.steps,'batch_size':a.batch_size,'learning_rate':a.lr,'seed':a.seed,
    'sampling':'weighted variant then episode then phase' if a.balanced_phases else 'episode then anchor',
    'normal_sampling_probability':a.normal_probability,'optimizer_resumed':False,
    'validation_anchor_budget':a.validation_anchors,
    'validation_protocol':'fresh physical rollouts only; no offline validation split or validation-based checkpoint selection' if a.rollout_validation_only else 'source-disjoint offline validation plus physical evaluation',
    'retention_transport':a.retention_transport,'retention_release':a.retention_release,
    'reuse_feature_cache':a.reuse_feature_cache,
    'reuse_compatible_feature_cache':a.reuse_compatible_feature_cache,
    'priority_episode_prefixes':a.priority_episode_prefix,'priority_probability':a.priority_probability,
    'intermediate_save_steps':sorted(set(a.save_at_step)),
    'torch':torch.__version__,'device':torch.cuda.get_device_name(), 'experiment_scope':'exploratory factory open-carton adaptation'}
if online_visual:
    details.update(input_transform='Official training transform with color jitter; deterministic validation transform',
        color_jitter=jitter,feature_cache='disabled: fresh RGB and differentiable vision forward per draw',
        visual_learning_rate=a.visual_lr,visual_weights_before=visual_before,
        action_semantics_unchanged=True,language_model_frozen=True)
details['source_group_balanced_sampling']=a.balanced_source_groups
(out/'training_manifest.json').write_text(json.dumps(details,indent=2))
shutil.copy2(__file__,out/'training_source.py');shutil.copy2(data/'manifest.json',out/'dataset_manifest.json')
cache=out/'feature_cache';cache.mkdir();log=(out/'training.jsonl').open('w',buffering=1)
sample_log=(out/'training_samples.jsonl').open('w',buffering=1)
sample_usage=Counter();variant_usage=Counter();control_usage=Counter()
def emit(event,**kw):
    row={'event':event,'wall_s':time.monotonic()-started,**kw};log.write(json.dumps(row)+'\n');print(json.dumps(row),flush=True)
instruction='Pick up the brown box from the shelf, and place it into the blue bin on the table located at the right of the shelf.'
cached_source=None;cache_audit=[];compatible_sources={};computed=0
if a.reuse_feature_cache:
    cached_source=Path(a.reuse_feature_cache)
    previous=json.loads((cached_source/'training_manifest.json').read_text())
    for key in ['dataset_sha256','base_weights_sha256','input_transform']:
        if previous[key]!=details[key]:raise RuntimeError('Feature cache contract mismatch: '+key)
    if previous['frozen_parameter_hashes_before']['backbone']!=frozen_before['backbone']:
        raise RuntimeError('Cached backbone mismatch')
if a.reuse_compatible_feature_cache:
    import yaml
    previous_dir=Path(a.reuse_compatible_feature_cache)
    previous=json.loads((previous_dir/'training_manifest.json').read_text())
    previous_base=Path(previous['base_checkpoint'])
    contract_names=['processor_config.json','statistics.json','embodiment_id.json']
    def contracts(folder):
        return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in contract_names}
    compatible_cache(previous,details,yaml.safe_load((previous_dir/'initial_policy_config.yaml').read_text()),
                     yaml.safe_load(config_path.read_text()),contracts(previous_base),contracts(base))
    previous_samples=Path(previous['dataset'])/'samples.jsonl'
    if hashlib.sha256(previous_samples.read_bytes()).hexdigest()!=previous['dataset_sha256']:
        raise ValueError('Previous cache sample manifest changed')
    for index,row in enumerate(map(json.loads,previous_samples.read_text().splitlines())):
        compatible_sources[feature_key(row)]=previous_dir/'feature_cache'/f'{index:05d}.pt'
def process_raw(sample):
    rgb=np.array(Image.open(image_root/sample['image']).convert('RGB'))
    obs=build_gr00t_policy_observations([rgb[None]],np.asarray(sample['state'])[None],instruction,policy.policy_config,
        policy.robot_state_joints_config,policy.policy_joints_config,policy.modality_configs)
    raw=np.asarray(sample['actions'],dtype=np.float32)
    groups=remap_sim_joints_to_policy_joints_from_np(raw[:,:43],policy.robot_action_joints_config,policy.policy_joints_config)
    groups.update(base_height_command=raw[:,46:47],navigate_command=raw[:,43:46])
    action={key:groups[key] for key in policy.modality_configs['action'].modality_keys}
    datum=VLAStepData(images={k:v[0] for k,v in obs['video'].items()},states={k:v[0] for k,v in obs['state'].items()},actions=action,text=instruction,embodiment=policy.policy.embodiment_tag)
    processed=processor([{'type':MessageType.EPISODE_STEP.value,'content':datum}])
    return processor.collator([processed])['inputs']

for index,sample in enumerate(samples):
    if (out/'STOP').exists():raise RuntimeError('Operator stopped feature preparation')
    if hashlib.sha256((image_root/sample['image']).read_bytes()).hexdigest()!=sample['image_sha256']:raise RuntimeError('Image provenance changed')
    if online_visual:
        if index%250==0:emit('input_audit',completed=index+1,total=len(samples))
        continue
    content_source=compatible_sources.get(feature_key(sample))
    if content_source:
        digest=hashlib.sha256(content_source.read_bytes()).hexdigest()
        # Read-only cache artifacts are safe to hard-link; training never writes them.
        import os
        try:os.link(content_source,cache/f'{index:05d}.pt')
        except OSError:shutil.copy2(content_source,cache/f'{index:05d}.pt')
        cache_audit.append({'index':index,'source':str(content_source),'sha256':digest})
        continue
    if cached_source:
        source=cached_source/'feature_cache'/f'{index:05d}.pt'
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        shutil.copy2(source,cache/source.name)
        cache_audit.append({'index':index,'sha256':digest})
        continue
    rgb=np.array(Image.open(image_root/sample['image']).convert('RGB'))
    obs=build_gr00t_policy_observations([rgb[None]],np.asarray(sample['state'])[None],instruction,policy.policy_config,
        policy.robot_state_joints_config,policy.policy_joints_config,policy.modality_configs)
    raw=np.asarray(sample['actions'],dtype=np.float32)
    groups=remap_sim_joints_to_policy_joints_from_np(raw[:,:43],policy.robot_action_joints_config,policy.policy_joints_config)
    groups.update(base_height_command=raw[:,46:47],navigate_command=raw[:,43:46])
    action={key:groups[key] for key in policy.modality_configs['action'].modality_keys}
    datum=VLAStepData(images={k:v[0] for k,v in obs['video'].items()},states={k:v[0] for k,v in obs['state'].items()},actions=action,text=instruction,embodiment=policy.policy.embodiment_tag)
    processed=processor([{'type':MessageType.EPISODE_STEP.value,'content':datum}])
    inputs=processor.collator([processed])['inputs']
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        backbone_input,action_input=model.prepare_input(inputs)
        features=model.backbone(backbone_input)
    stored={'features':{k:v.detach().cpu() for k,v in features.items() if isinstance(v,torch.Tensor)},
        'action_input':{k:v.detach().cpu() for k,v in action_input.items() if isinstance(v,torch.Tensor)}}
    torch.save(stored,cache/f'{index:05d}.pt')
    computed+=1
    if index%25==0:emit('cache',completed=index+1,total=len(samples))
if cached_source or a.reuse_compatible_feature_cache:
    (out/'feature_cache_audit.json').write_text(json.dumps({'source':str(cached_source or a.reuse_compatible_feature_cache),'files':cache_audit,'computed':computed,'contracts_verified':True},indent=2))
    emit('cache_reused',completed=len(cache_audit),computed=computed,total=len(samples))
if computed:del backbone_input,action_input,features,inputs
torch.cuda.empty_cache()
retained={}
if decoder_only:
    if a.train_scope=='decoder-last':
        last=model.action_head.action_decoder.layer2
        reference_W=last.W.detach().clone();reference_b=last.b.detach().clone()
    else:
        import copy
        last=model.action_head.action_decoder
        reference_decoder=copy.deepcopy(last).requires_grad_(False).eval()
    def capture_decoder(module,args,output):
        hidden,ids=args
        with torch.no_grad():
            reference=(torch.bmm(hidden,reference_W[ids])+reference_b[ids].unsqueeze(1)
                if a.train_scope=='decoder-last' else reference_decoder(hidden,ids))
        retained['prediction']=output
        retained['reference']=reference
    last.register_forward_hook(capture_decoder)
episode_indices={}
for i,s in enumerate(samples):
    if s['split']=='train':episode_indices.setdefault(s['episode'],[]).append(i)
validation=[i for i,s in enumerate(samples) if s['split']=='validation']
validation=[validation[i] for i in np.linspace(0,len(validation)-1,min(a.validation_anchors,len(validation)),dtype=int)]
def load_batch(indices):
    if online_visual:
        if len(indices)!=1:raise ValueError('One image microbatch; accumulate gradients')
        raw=process_raw(samples[indices[0]])
        backbone_input,action_input=model.prepare_input(raw)
        return model.backbone(backbone_input),action_input
    rows=[torch.load(cache/f'{i:05d}.pt',weights_only=True,map_location='cpu') for i in indices]
    # Padded Eagle token dimensions can differ by image. Batch one cached
    # feature at a time for accumulation instead of mixing attention masks.
    if len(rows)!=1:raise ValueError('One microbatch; use gradient accumulation')
    return tuple(BatchFeature({k:v.to('cuda') for k,v in rows[0][group].items()}) for group in ['features','action_input'])
def evaluate(step):
    if a.rollout_validation_only:
        emit('offline_validation_not_applicable',step=step,reason='Shared Mimic source family; final fixed checkpoint must be evaluated in fresh physical rollouts')
        return None
    model.eval();processor.eval();losses=[];variant_losses={v:[] for v in ['normal','open_cut_top']}
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        for i in validation:
            torch.manual_seed(10000+i)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                features,inputs=load_batch([i]);loss=model.action_head(features,inputs)['loss']
            losses.append(float(loss))
            variant_losses[samples[i]['variant']].append(float(loss))
    value=float(np.mean(losses));emit('validation',step=step,loss=value,anchors=len(validation),
        per_variant={k:{'loss':float(np.mean(v)),'anchors':len(v)} for k,v in variant_losses.items() if v});return value
before=evaluate(0)
def save_intermediate(step):
    destination=out/f'step_{step:04d}';destination.mkdir()
    current_frozen={name:parameter_hash(module) for name,module in frozen_modules.items()}
    if current_frozen!=frozen_before:raise RuntimeError('Frozen weights changed before intermediate save')
    (destination/'frozen_weight_audit.json').write_text(json.dumps({'before':frozen_before,'after':current_frozen,'unchanged':True},indent=2))
    # Detached CPU copies keep FP32 training parameters, Adam state and RNG intact.
    state={k:v.detach().to(device='cpu',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype).clone()
           for k,v in model.state_dict().items()}
    checkpoint=destination/'checkpoint'
    model.save_pretrained(checkpoint,state_dict=state,safe_serialization=True,max_shard_size='4GB')
    del state
    for name in ['processor_config.json','statistics.json','embodiment_id.json']:
        if (base/name).exists():shutil.copy2(base/name,checkpoint/name)
    shutil.copy2(out/'training_manifest.json',destination/'training_manifest.json')
    result={'status':'completed','optimizer_updates':step,'intermediate_checkpoint':True,
            'checkpoint':str(checkpoint),'parent_training':str(out),'closed_loop_improvement':'not yet evaluated',
            'weights_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in checkpoint.glob('*.safetensors')}}
    (destination/'summary.json').write_text(json.dumps(result,indent=2))
    for path in [destination,*destination.rglob('*')]:path.chmod(path.stat().st_mode | (0o070 if path.is_dir() else 0o060))
    emit('intermediate_checkpoint_saved',step=step,checkpoint=str(checkpoint))
parameter_groups=([{'params':[p for p in model.backbone.parameters() if p.requires_grad],'lr':a.visual_lr},
                   {'params':[p for p in model.action_head.parameters() if p.requires_grad],'lr':a.lr}]
                  if online_visual else trainable)
optimizer=torch.optim.AdamW(parameter_groups,lr=a.lr,weight_decay=0. if decoder_only else 1e-5,foreach=False)
target_lrs=[group['lr'] for group in optimizer.param_groups]
rng=random.Random(a.seed);episodes=list(episode_indices)
for prefix in a.priority_episode_prefix:
    if not any(ep.startswith(prefix) for ep in episodes):raise ValueError('No training episode matches correction replay prefix: '+prefix)
variant_episodes={variant:[ep for ep in episodes if samples[episode_indices[ep][0]]['variant']==variant] for variant in ['normal','open_cut_top']}
episode_groups={ep:samples[indices[0]]['source_trajectory_group'] for ep,indices in episode_indices.items()}
def sample_training_index():
    if not a.balanced_phases:return rng.choice(episode_indices[rng.choice(episodes)])
    variant=(rng.choice(['normal','open_cut_top']) if a.normal_probability==.5
             else ('normal' if rng.random()<a.normal_probability else 'open_cut_top'))
    if a.balanced_source_groups:
        episode=(select_mixed_source_episode(rng,variant_episodes[variant],episode_groups,
                 a.priority_episode_prefix,a.priority_probability) if a.priority_episode_prefix else
                 select_source_balanced_episode(rng,variant_episodes[variant],episode_groups))
    elif a.priority_episode_prefix:
        episode,_=select_episode(rng,variant_episodes[variant],a.priority_episode_prefix,a.priority_probability)
    else:episode=rng.choice(variant_episodes[variant])
    indices=episode_indices[episode];last=max(samples[i]['step'] for i in indices)
    phases={phase:[i for i in indices if samples[i].get('phase','release' if samples[i]['step']>=last-200 else 'transport')==phase] for phase in ['transport','release']}
    return rng.choice(rng.choice([v for v in phases.values() if v]))
for step in range(1,a.steps+1):
    if (out/'STOP').exists():raise RuntimeError('Operator stopped training')
    for group,target_lr in zip(optimizer.param_groups,target_lrs):
        group['lr']=target_lr*warmup_factor(step,a.warmup_steps)
    model.action_head.train()
    if online_visual:model.backbone.train();processor.train()
    optimizer.zero_grad(set_to_none=True);loss_sum=0.;retention_sum=0.;selected=[]
    for _ in range(a.batch_size):
        index=sample_training_index()
        selected.append(index)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            features,inputs=load_batch([index])
            output=model.action_head(features,inputs);loss=output['loss']
            if decoder_only:
                mask=output['action_mask'];horizon=mask.shape[1]
                delta=(retained['prediction'][:,-horizon:].float()-retained['reference'][:,-horizon:].float()).square()
                preservation=(delta*mask).sum()/(mask.sum()+1e-6)
                coefficient=a.retention_release if samples[index].get('phase')=='release' else a.retention_transport
                loss=loss+coefficient*preservation
                retention_sum+=float(preservation.detach())/a.batch_size
        if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
        (loss/a.batch_size).backward();loss_sum+=float(loss.detach())/a.batch_size
    norm=float(torch.nn.utils.clip_grad_norm_(trainable,1.))
    if not np.isfinite(norm):raise RuntimeError('Non-finite gradient')
    optimizer.step()
    if online_visual and step==1:
        vision_grad=sum(float(p.grad.detach().float().norm()) for p in model.backbone.model.vision_model.parameters() if p.grad is not None)
        if vision_grad<=0:raise RuntimeError('No gradient reached the trainable vision model')
        emit('visual_gradient_verified',gradient_norm_sum=vision_grad,language_model_trainable=any(p.requires_grad for p in model.backbone.model.language_model.parameters()))
    used=[]
    for index in selected:
        sample=samples[index];sample_usage[index]+=1;variant_usage[sample['variant']]+=1
        control=sample.get('control_label','historical_learned_policy');control_usage[control]+=1
        used.append({'sample_index_0based':index,'episode':sample['episode'],'variant':sample['variant'],
            'source_step':sample['step'],'phase_declared':sample.get('phase'),
            'source_trajectory_group':sample.get('source_trajectory_group'),
            'control_label':control,'image':sample['image'],'image_sha256':sample['image_sha256']})
    sample_log.write(json.dumps({'optimizer_update':step,'samples':used})+'\n')
    if step==1 or step%10==0:emit('optimizer_update',step=step,loss=loss_sum,retention_loss=retention_sum,gradient_norm=norm,learning_rates=[g['lr'] for g in optimizer.param_groups],cuda_peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    if step%100==0 or step==a.steps:after=evaluate(step)
    if step in a.save_at_step:save_intermediate(step)
frozen_after={name:parameter_hash(module) for name,module in frozen_modules.items()}
if frozen_before!=frozen_after:raise RuntimeError('Frozen module weights changed during training')
(out/'frozen_weight_audit.json').write_text(json.dumps({'before':frozen_before,'after':frozen_after,'unchanged':True},indent=2))
if online_visual:
    visual_after=parameter_hash(model.backbone.model.vision_model)
    if visual_after==visual_before:raise RuntimeError('Vision parameters did not change')
    (out/'visual_weight_audit.json').write_text(json.dumps({'before':visual_before,'after':visual_after,'changed':True},indent=2))
checkpoint=out/'checkpoint';model.eval();model.to(dtype=torch.bfloat16)
model.save_pretrained(checkpoint,safe_serialization=True,max_shard_size='4GB')
for name in ['processor_config.json','statistics.json','embodiment_id.json']:
    if (base/name).exists():shutil.copy2(base/name,checkpoint/name)
# Shared desktop/container group must be able to inspect and reuse new weights.
for path in [out,*out.rglob('*')]:path.chmod(path.stat().st_mode | (0o070 if path.is_dir() else 0o060))
result={'status':'completed','optimizer_updates':a.steps,'validation_loss_before':before,'validation_loss_after':after,
    'wall_s':time.monotonic()-started,'checkpoint':str(checkpoint),'trainable_parameters':details['trainable_parameters'],
    'weights_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in checkpoint.glob('*.safetensors')},
    'closed_loop_improvement':'not yet evaluated; training loss is not task success'}
sample_log.close()
result['actual_training_samples']={'draws':sum(sample_usage.values()),'unique_anchors':len(sample_usage),
    'unique_episodes':len({samples[i]['episode'] for i in sample_usage}),
    'by_variant':dict(variant_usage),'by_control_label':dict(control_usage),
    'trace_file':'training_samples.jsonl',
    'trace_sha256':hashlib.sha256((out/'training_samples.jsonl').read_bytes()).hexdigest()}
(out/'summary.json').write_text(json.dumps(result,indent=2));emit('training_completed',**result);log.close()
