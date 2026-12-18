"""Read-only inventory of the files needed by each learner exercise."""
import argparse
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
GROUPS = {
    'learning': ['scenes/factory_v2.usda',
                 'assets/arena_supply/galileo/supply_fixture_stock.usda',
                 'assets/arena_supply/brown_box/brown_box.usd',
                 'models/g1_homie/stand.onnx', 'models/g1_homie/walk.onnx',
                 '../실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인/models/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000/config.json',
                 'course/models/pi05_official/config.json',
                 '../실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기/LeRobot_env/bin/python'],
    'scene': ['scenes/factory_industrial_loading.usda', 'assets/signs/SupplyRack.png',
              'models/g1_homie/stand.onnx', 'models/g1_homie/walk.onnx', 'models/go2/exported/policy.onnx'],
    'groot': ['../실습 1편 Unitree G1과 Isaac Lab으로 경험하는 Physical AI 파이프라인/models/isaaclab_arena/locomanipulation_tutorial/checkpoint-20000/config.json',
              'models/groot_factory_checkpoint1500/config.json'],
    'inspection': ['outputs/development/carton_calibration_grid_01/summary.json',
                   'outputs/development/carton_calibration_grid_01/ground_truth.json'],
    'pi05': ['../실습 3편 사전학습 모델을 내 로봇과 작업에 맞추기/src/pi05_robustness/policies/pi05_policy.py',
             'scripts/run_loading_practice.py', 'scenes/factory_v2.usda',
             'assets/arena_supply/galileo/supply_fixture_stock.usda',
             'assets/arena_supply/brown_box/brown_box.usd',
             'models/g1_homie/stand.onnx', 'models/g1_homie/walk.onnx',
             'outputs/training/pi05_cube20_adaptation_v2_01/checkpoint/config.json'],
    'navigation': ['outputs/development/warehouse_survey_02/survey/warehouse_slam.yaml',
                   'outputs/development/warehouse_survey_02/survey_provenance_verified.json',
                   'configs/warehouse_map_calibration.json',
                   'ros2_sensor_ws/src/rf2o_laser_odometry/CMakeLists.txt'],
    'data': ['course/data/g1_teacher82/dataset/samples.jsonl',
             'course/data/g1_teacher82/dataset/manifest.json',
             'outputs/training/cube20_demonstrations_v2_02/demonstrations.jsonl',
             'outputs/training/cube20_demonstrations_v2_02/episodes.json'],
}
p=argparse.ArgumentParser(description=__doc__)
GROUPS['learning-g1'] = [name for name in GROUPS['learning']
                         if 'pi05' not in name and 'LeRobot_env' not in name]
p.add_argument('--part', choices=['all', *GROUPS], default='all')
p.add_argument('--json', action='store_true')
p.add_argument('--groot-checkpoint', default='models/groot_factory_checkpoint1500',
               help='Released factory checkpoint, or a locally trained checkpoint for comparison')
a=p.parse_args();rows=[]
GROUPS['groot'][1] = str(Path(a.groot_checkpoint) / 'config.json')
for group, files in GROUPS.items():
    if a.part!='all' and group!=a.part:continue
    for name in files:rows.append({'part':group,'file':name,'present':(ROOT/name).is_file()})
if a.json:print(json.dumps({'checks':rows,'all_present':all(r['present'] for r in rows)},indent=2))
else:
    for row in rows:print(('OK     ' if row['present'] else 'MISSING')+' '+row['part']+' / '+row['file'])
    print('\nFile inventory only. Models, images, ROS build and GPU execution are separate setup steps.')
raise SystemExit(0 if all(r['present'] for r in rows) else 1)
