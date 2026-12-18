"""One episode per fresh simulator; audit state without supplying it to policy."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.g1_diverse_policy_rollout import build as geometry


def build(source):
    source=geometry(source)
    old="from isaacsim import SimulationApp"
    new="""if len(recipe['trials'])!=1:raise ValueError('Fresh audit requires one trial per simulator')
import random
import numpy as np
random.seed(recipe['trials'][0]['seed']);np.random.seed(recipe['trials'][0]['seed'])
from isaacsim import SimulationApp"""
    if source.count(old)!=1:raise ValueError('Application entry changed')
    source=source.replace(old,new)
    # read-only ground truth for evaluation, never included in inference request.
    old="                        captured['image_age_s']=captured['simulation_time_s']-captured['image_capture_time_s']"
    new=old+"""
                        captured['audit_only']={'robot_joint_positions':state.tolist(),
                            'robot_joint_velocities':robot.get_joint_velocities().tolist(),
                            'robot_position':robot.get_world_pose()[0].tolist(),
                            'robot_quaternion':robot.get_world_pose()[1].tolist(),
                            'robot_velocity':robot.get_linear_velocity().tolist(),
                            'carton_position':product.get_world_pose()[0].tolist(),
                            'carton_quaternion':product.get_world_pose()[1].tolist(),
                            'carton_velocity':product.get_linear_velocity().tolist()}
                        if step==0:(folder/'initial_observation.json').write_text(json.dumps(captured,indent=2))"""
    if source.count(old)!=1:raise ValueError('Observation audit insertion changed')
    return source.replace(old,new)


if __name__=='__main__':
    path=ROOT/'experiments/g1_replanning_rollout.py'
    exec(compile(build(path.read_text()),str(path),'exec'))
