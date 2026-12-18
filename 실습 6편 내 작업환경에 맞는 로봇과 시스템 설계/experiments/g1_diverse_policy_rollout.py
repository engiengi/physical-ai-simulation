"""Autonomous G1 evaluation with explicit, static carton geometry per process."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def build(source):
    changes=[
        ('a = p.parse_args()', "p.add_argument('--carton-size',nargs=3,type=float,default=[.2,.2,.2])\na = p.parse_args()\nfrom factory.g1_diverse_demo_contract import checked_size\ncarton_size=checked_size(a.carton_size).tolist()"),
        ('build_supply(stage, config, [.2,.2,.2])','build_supply(stage, config, carton_size)'),
        ("torn_carton(stage, 'industrial_carton_000', [.2,.2,.2],", "torn_carton(stage, 'industrial_carton_000', carton_size,"),
        ('    nominal_corners=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]])',
         '    nominal_corners=np.array([[x,y,z] for x in [-carton_size[0]/2,carton_size[0]/2] for y in [-carton_size[1]/2,carton_size[1]/2] for z in [-carton_size[2]/2,carton_size[2]/2]])'),
        ("        carton_position=np.array(supply['source_center'])+np.asarray(row.get('carton_offset_m',[0,0,0]))",
         "        carton_position=np.array(supply['source_center'])+np.asarray(row.get('carton_offset_m',[0,0,0]))\n        carton_position[2]+=max(0.,(carton_size[2]-.2)/2)"),
    ]
    for old,new in changes:
        if source.count(old)!=1:raise ValueError('Geometry evaluation overlay changed: '+old)
        source=source.replace(old,new)
    return source


if __name__=='__main__':
    source=ROOT/'experiments/g1_replanning_rollout.py'
    exec(compile(build(source.read_text()),str(source),'exec'))
