"""Validated experiment inputs; importing this module never starts a simulator."""
import copy
import math
import random

NAV_DEFAULTS = dict(nav_speed_m_s=.55, dock_speed_scale=1., lidar_height_m=.48,
                    amcl_min_particles=500, amcl_max_particles=2000)


def number(value, low, high, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be {low}..{high}')
    return value


def navigation_settings(values):
    if set(values)-set(NAV_DEFAULTS):raise ValueError('Unknown navigation setting')
    result=NAV_DEFAULTS | values
    for key,low,high in [('nav_speed_m_s',.05,.55),('dock_speed_scale',.25,1),('lidar_height_m',.2,.8),
                         ('amcl_min_particles',100,3000),('amcl_max_particles',100,5000)]:
        number(result[key],low,high,key)
    for key in ('amcl_min_particles','amcl_max_particles'):
        if type(result[key]) is not int:raise ValueError(key+' must be an integer')
    if result['amcl_min_particles']>result['amcl_max_particles']:raise ValueError('min_particles exceeds max_particles')
    return result


def pi05_plan(original, train_count=12, validation_count=4, offset_m=.01, yaw_deg=4, light_scale=1., seed=7100):
    """Change collection coverage while retaining the independent test conditions."""
    number(train_count,2,100,'train_count');number(validation_count,1,30,'validation_count')
    number(offset_m,0,.025,'offset_m');number(yaw_deg,0,8,'yaw_deg');number(light_scale,.5,1.5,'light_scale')
    if type(train_count) is not int or type(validation_count) is not int:raise ValueError('Counts must be integers')
    if train_count+validation_count<4:raise ValueError('At least four demonstrations are required for training')
    rng=random.Random(seed);result=copy.deepcopy(original);rows=[]
    for split,count in [('train',train_count),('validation',validation_count)]:
        for i in range(count):
            rows.append(dict(id=f'{split}_{i:03d}',split=split,
                offset_m_yaw_rad=[rng.uniform(-offset_m,offset_m),rng.uniform(-offset_m,offset_m),math.radians(rng.uniform(-yaw_deg,yaw_deg))],
                light_scale=light_scale,policy_seed=seed+len(rows)))
    result['demonstration_conditions']=rows
    result['training']['minimum_accepted_train']=train_count
    result['training']['minimum_accepted_validation']=validation_count
    result['learner_collection']=dict(seed=seed,offset_m=offset_m,yaw_deg=yaw_deg,light_scale=light_scale,
                                     train_count=train_count,validation_count=validation_count)
    return result


def groot_plan(offset_m=.005, yaw_deg=.5, seed=73117):
    number(offset_m,0,.005,'offset_m');number(yaw_deg,0,.5,'yaw_deg')
    rng=random.Random(seed);rows=[]
    for i in range(80):
        for variant in ('open_cut_top','normal'):
            size=[.198,.2,.202][i%3]
            rows.append(dict(name=f'{i:03d}_{variant}_student_{seed}',condition_id=f'student_{seed}_{i:03d}',variant=variant,
                delta_xy_m=[rng.uniform(-offset_m,offset_m),rng.uniform(-offset_m,offset_m)],
                delta_yaw_deg=rng.uniform(-yaw_deg,yaw_deg),carton_size_m=[size]*3))
    return rows


def validate_groot_plan(rows):
    if not rows or len({r['name'] for r in rows})!=len(rows):raise ValueError('Unique nonempty case names required')
    for r in rows:
        if not r['name'].replace('_','').isalnum():raise ValueError('Invalid case name')
        if r['variant'] not in ('normal','open_cut_top'):raise ValueError('Unknown carton variant')
        if len(r['delta_xy_m'])!=2:raise ValueError('Two xy offsets required')
        for x in r['delta_xy_m']:number(x,-.005,.005,'xy offset')
        number(r['delta_yaw_deg'],-.5,.5,'yaw')
        if len(r['carton_size_m'])!=3 or len(set(r['carton_size_m']))!=1 or r['carton_size_m'][0] not in (.198,.2,.202):
            raise ValueError('Collection sizes are 198/200/202 mm')
    return rows
