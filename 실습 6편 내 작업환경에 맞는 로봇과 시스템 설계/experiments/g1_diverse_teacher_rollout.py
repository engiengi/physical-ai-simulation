"""Independent physical expert collection with explicitly varied carton geometry."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.g1_teacher_review_rollout import build as review_build


def build(source):
    source = review_build(source)
    replacements = [
        ('from experiments.g1_review_teacher import ReviewTeacher',
         'from experiments.g1_diverse_teacher import DiverseTeacher as ReviewTeacher'),
        ('    config = build_cell(stage, (.2,.2,.2))',
         "    from factory.g1_diverse_demo_contract import checked_size\n    carton_size=checked_size(review_config['options']['carton_size_m']).tolist()\n    config = build_cell(stage, (.2,.2,.2))"),
        ('build_supply(stage, config, [.2,.2,.2])', 'build_supply(stage, config, carton_size)'),
        ("torn_carton(stage, 'industrial_carton_000', [.2,.2,.2],", "torn_carton(stage, 'industrial_carton_000', carton_size,"),
        ('    nominal_corners=np.array([[x,y,z] for x in [-.1,.1] for y in [-.1,.1] for z in [-.1,.1]])',
         '    nominal_corners=np.array([[x,y,z] for x in [-carton_size[0]/2,carton_size[0]/2] for y in [-carton_size[1]/2,carton_size[1]/2] for z in [-carton_size[2]/2,carton_size[2]/2]])'),
        ("        carton_position=np.array(supply['source_center'])+np.asarray(row.get('carton_offset_m',[0,0,0]))",
         "        carton_position=np.array(supply['source_center'])+np.asarray(row.get('carton_offset_m',[0,0,0]))\n        carton_position[2]+=max(0.,(carton_size[2]-.2)/2)"),
    ]
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError('Diverse teacher integration needs review: '+old)
        source = source.replace(old, new)
    return source


if __name__ == '__main__':
    path = ROOT/'experiments/g1_adaptation_rollout.py'
    exec(compile(build(path.read_text()), str(path), 'exec'))
