"""Fetch the pinned RF2O source and apply the recorded identity-quaternion fix."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
COMMIT = 'b38c68e46387b98845ecbfeb6660292f967a00d3'
target = ROOT / 'ros2_sensor_ws/src/rf2o_laser_odometry'
if target.exists():
    raise SystemExit('Existing RF2O source preserved. Inspect it before changing versions.')
target.parent.mkdir(parents=True, exist_ok=True)
subprocess.run(['git', 'clone', 'https://github.com/MAPIRlab/rf2o_laser_odometry.git', str(target)], check=True)
subprocess.run(['git', '-C', str(target), 'checkout', '--detach', COMMIT], check=True)
source = target / 'src/CLaserOdometry2DNode.cpp'
text = source.read_text()
old = 'initial_robot_pose.pose.pose.orientation.w = 0;'
if text.count(old) != 1:
    raise SystemExit('Unexpected RF2O source. No patch applied.')
source.write_text(text.replace(old, 'initial_robot_pose.pose.pose.orientation.w = 1;'))
print('RF2O ready:', COMMIT)
print('License: ros2_sensor_ws/src/rf2o_laser_odometry/LICENSE (GPL-3.0).')
print('Next: build with colcon in the Nav2 container; see 실습6편_실행매뉴얼.pdf §1.3.')
