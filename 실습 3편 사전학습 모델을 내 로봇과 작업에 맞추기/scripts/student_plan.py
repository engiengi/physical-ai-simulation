"""Bounded learner plan; retain discovery and untouched test initial states."""
import copy

def apply_plan(protocol, plan):
    allowed={'hypothesis','train_count','validation_count','training_steps','training_seed'}
    if set(plan)-allowed:raise ValueError('Unknown student plan keys')
    if not str(plan.get('hypothesis','')).strip():raise ValueError('Write your failure hypothesis')
    defaults={'train_count':20,'validation_count':5,'training_steps':1000,'training_seed':20261021}
    bounds={'train_count':(15,20),'validation_count':(4,5),'training_steps':(2,2000),'training_seed':(0,2**31-1)}
    for key,(lo,hi) in bounds.items():
        value=plan.get(key,defaults[key])
        if type(value) is not int or not lo<=value<=hi:raise ValueError(f'{key}: {lo}..{hi}')
        defaults[key]=value
    result=copy.deepcopy(protocol)
    result['splits']['train']=list(range(10,10+defaults['train_count']))
    result['splits']['validation']=list(range(30,30+defaults['validation_count']))
    result['training'].update(steps=defaults['training_steps'],seed=defaults['training_seed'])
    result['student_plan']=dict(plan,**defaults)
    return result
