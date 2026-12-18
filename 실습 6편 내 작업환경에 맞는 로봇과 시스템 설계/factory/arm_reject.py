"""Cosmos-gated rejection by the inspection Franka and a passive gravity chute.

The gripper is moved by normal articulated joint drives. No independently
powered reject mechanism, carton pose command or attachment is used.
"""
from itertools import product as cartesian_product

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdShade, UsdPhysics, PhysxSchema
from factory.layout_assets import Assets
from factory.inspection_layout import INSPECTION_X


def build_arm_reject_station(stage, height):
    art = Assets(stage)
    root = '/World/RejectStation'
    for path in [root, '/World/RejectBin', '/World/Signs/Reject', '/World/InspectionPortal']:
        stage.RemovePrim(path)
    steel = art.material('ArmRejectSteel', (.30, .34, .38), .65, .35)
    blue = art.material('ArmRejectBlue', (.025, .10, .32), .2, .55)
    liner = art.material('ArmRejectLiner', (.16, .19, .21), .2, .55)
    # Passive L-bracket and a broad push face on the side opposite the camera.
    # All shapes belong to the hand rigid body; there is no powered tool axis.
    # The face reaches the intact lower wall instead of slipping into open flaps.
    tool = '/World/Robots/InspectionFranka/panda_hand/geometry/RejectShoe'
    art.box(tool+'/Stem', [0.,0.,.105], [.025,.025,.12], steel, True)
    art.box(tool+'/Bracket', [-.04,.0175,.155], [.105,.06,.025], steel, True)
    art.box(tool+'/Face', [-.08,.035,.18], [.025,.12,.06], liner, True)
    hand=stage.GetPrimAtPath('/World/Robots/InspectionFranka/panda_hand')
    mass=UsdPhysics.MassAPI.Apply(hand)
    original_mass=mass.GetMassAttr().Get()
    if original_mass is not None and original_mass>0:
        mass.CreateMassAttr(float(original_mass)+.20)
    physics = UsdShade.Material.Define(stage, '/World/Looks/ArmRejectPhysics')
    mat = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    mat.CreateStaticFrictionAttr(.12); mat.CreateDynamicFrictionAttr(.10)
    PhysxSchema.PhysxMaterialAPI.Apply(physics.GetPrim()).CreateFrictionCombineModeAttr('min')

    def ramp(name, start, end, width, thickness=.012, guards=False):
        start, end = np.asarray(start), np.asarray(end)
        slope = float(np.degrees(np.arctan2(end[2]-start[2], end[1]-start[1])))
        mid = (start+end)/2
        length = float(np.linalg.norm(end-start))
        # Endpoints specify the top surface, not the centre of the plate.
        normal = Rotation.from_euler('x', slope, degrees=True).apply([0., 0., 1.])
        prim = art.box(root+'/'+name, mid-normal*thickness/2, [width, length, thickness],
                       liner, True, rotation=(slope, 0, 0))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(physics, UsdShade.Tokens.strongerThanDescendants, 'physics')
        if guards:
            for side in [-1, 1]:
                art.box(root+f'/{name}Guard_{"l" if side<0 else "r"}',
                        mid+[side*(width/2+.01), 0., .055], [.02, length, .11],
                        blue, True, rotation=(slope, 0, 0))
        return slope

    x = INSPECTION_X
    # A shallow passive bridge rises 4 cm over the original side rail.
    # Its entry is outside the normal centred carton footprint.
    ramp('EntryBridge', [x, -1.86, height-.002], [x, -1.62, height+.04], .44, .006)
    slope = ramp('Chute', [x, -1.62, height+.04], [x, -.88, .46], .44, guards=True)
    outer = np.array([.94, 1.04]); wall = .02; bin_y = -.68
    art.box(root+'/BinFloor', [x, bin_y, .32], [*outer, .03], blue, True)
    for axis in [0, 1]:
        for sign in [-1, 1]:
            pos = [x, bin_y, .44]; pos[axis] += sign*(outer[axis]-wall)/2
            dims = [*outer, .22]; dims[axis] = wall
            art.box(f'{root}/BinWall_{axis}_{sign}'.replace('-', 'm'), pos, dims, steel, True)
    for dx in [-.37, .37]:
        art.box(root+('/BinLegLeft' if dx<0 else '/BinLegRight'), [x+dx, bin_y, .15],
                [.06, .62, .30], steel, True)
    art.label('/World/Signs/InlineReject', 'REJECT / REWORK', [x, bin_y-.43, .50], .85, .16)
    return {'layout': 'arm_push', 'photoeye_x': x, 'station_y': -2.,
            'surface_height_m': height, 'entry_pose_interlock': True,
            'bin_min': [x-outer[0]/2+wall, bin_y-outer[1]/2+wall, .335],
            'bin_max': [x+outer[0]/2-wall, bin_y+outer[1]/2-wall, .70],
            'physical_bin_outer_size_m': outer.tolist(), 'physical_bin_wall_thickness_m': wall,
            'chute_slope_degrees': slope, 'reverse_conveyor_required': False,
            'independent_reject_actuator': False,
            'passive_hand_tool': {'push_face_size_m':[.025,.12,.06],
                                 'hand_local_position_m':[-.08,.035,.18],
                                 'added_hand_mass_kg':.20 if original_mass is not None and original_mass>0 else None,
                                 'powered_axes':0},
            'record_eye': [x+2.0, -.15, 3.05], 'record_look': [x, -1.65, .90],
            'machine_control': 'inspection Franka Lula IK and joint drives; passive hand-mounted push face; passive chute'}


class ArmReject:
    def __init__(self, config, inspector, emit):
        self.config, self.inspector, self.emit = config, inspector, emit

    def divert(self, product, advance, quality, placement_validator=None, station_observation=None):
        from isaacsim.core.api import World
        cycle_started = World.instance().current_time
        if quality != 'defect':
            raise RuntimeError('Robot reject requires an actual Cosmos defect decision')
        c = self.config; arm = self.inspector
        direct_handoff = arm.reject_ready(product.name)
        if not direct_handoff and not arm.line_clearance()['clear']:
            raise RuntimeError('Robot reject requires verified inspection completion and a clear arm')
        start_gate={'kind':'measured_inspection_pose' if direct_handoff else 'overhead_clearance',
                    'passed':True,'external_contacts':len(arm.contacts)}
        if direct_handoff:
            start_gate['joint_error_rad']=float(np.max(np.abs(
                arm.arm.get_joint_positions()-arm.pending_reject['joints'])))
        else:
            start_gate['joint_error_rad']=arm.line_clearance()['joint_error_rad']
        obs = station_observation() if station_observation else {
            'position': product.get_world_pose()[0], 'velocity': product.get_linear_velocity()}
        if obs is None:
            raise RuntimeError('No carton observation at inspection reject stop')
        pos = np.asarray(obs['position'])
        speed = float(np.linalg.norm(obs['velocity']))
        if abs(pos[0]-c['photoeye_x']) > .035 or abs(pos[1]-c['station_y']) > .05 or speed > .04:
            raise RuntimeError('Carton is not stopped inside the robot reject station')
        self.emit('reject_station_confirmed', object_id=product.name, position=pos.tolist(), speed_m_s=speed,
                  source='RGB-D' if station_observation else 'simulator geometry', reverse_transfer=False)
        self.emit('reject_actuator_start', object_id=product.name, quality=quality, layout=c['layout'],
                  control=c['machine_control'], object_pose_command=False, independent_reject_actuator=False,
                  arm_clearance=arm.line_clearance(),start_gate=start_gate)
        contact_begin = len(arm.push_contacts)
        arm.pending_reject = None  # One-shot handoff; interruptions cannot reuse it.
        # Calculate the taught tool orientation without physically visiting the
        # standby pose. The next joint motion still enforces contacts/tracking.
        if direct_handoff:
            _, matrix = arm.solver.get_kinematics_solver().compute_forward_kinematics(
                arm.solver.get_end_effector_frame(), np.array([0., -.785, 0., -2.356, 0., 1.571, -.785]))
        else:
            arm.move_joints([0., -.785, 0., -2.356, 0., 1.571, -.785], advance, 'high_standby')
            _, matrix = arm.solver.compute_end_effector_pose()
        rotation = Rotation.from_euler('z', 90., degrees=True)*Rotation.from_matrix(matrix)
        # Keep the tool on the taught station centreline. Small incoming
        # position variation must not select the opposite redundant IK branch.
        x, z = c['photoeye_x']+.035, c['surface_height_m']+.35
        # The verified front-left handoff goes straight to the taught overhead
        # branch. A lower shortcut was contact-blocked in simulation; it is not
        # used. Later-view defects retain the original standby/overhead route.
        arm.move_joints([-.00617650,-.93045603,-.14157569,-2.99112962,-.12888810,2.06215535,-2.38586661],
                        advance, 'reject_overhead_branch')
        hand_pos, hand_matrix = arm.solver.compute_end_effector_pose()
        error = float(np.linalg.norm(hand_pos-np.array([x, -2.24, z+.20])))
        angular = float((rotation.inv()*Rotation.from_matrix(hand_matrix)).magnitude())
        if not direct_handoff or error > .015 or angular > .08:
            arm.move_hand([x, -2.24, z+.20], rotation, advance, 'reject_overhead', phase_prefix='reject')
        else:
            self.emit('reject_overhead_verified', hand_position_error_m=error,
                      hand_orientation_error_rad=angular, redundant_hold_skipped=True)
        arm.push_contact_product = product.prim_path
        try:
            arm.move_hand([x, -2.24, z], rotation, advance, 'reject_approach', phase_prefix='reject')
            arm.move_hand([x, -1.7825, z], rotation, advance, 'reject_push',
                          seconds=4., phase_prefix='reject',
                          contact_position_tolerance=.025, contact_orientation_tolerance=.15)
            arm.move_hand([x, -1.7825, z+.18], rotation, advance, 'reject_release', phase_prefix='reject')
            advance(2., 'reject_gravity_settle')
            arm.move_joints([0., -.785, 0., -2.356, 0., 1.571, -.785], advance, 'reject_return_high')
        finally:
            arm.push_contact_product = None
        arm.move(pos+np.array([0., -.05, .46]), pos, advance, 'reject_clearance')
        arm.clearance_q = arm.arm.get_joint_positions().copy()
        # Optimized production disables the reject camera during the final
        # inspection-camera retreat. Re-enable it and collect fresh, settled
        # RGB-D observations before evaluating the handoff.
        if placement_validator:
            advance(.8, 'reject_bin_observation')
        p, q = product.get_world_pose()
        velocity = float(np.linalg.norm(product.get_linear_velocity()))
        corners = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(
            np.array(list(cartesian_product([-.1, .1], repeat=3))))+p
        lo, hi = np.asarray(c['bin_min']), np.asarray(c['bin_max'])
        inside = bool(np.all(corners[:, :2] >= lo[:2]) and np.all(corners[:, :2] <= hi[:2])
                      and corners[:, 2].min() >= lo[2]-.012 and corners[:, 2].min() < lo[2]+.035
                      and corners[:, 2].max() < hi[2])
        sensor = placement_validator() if placement_validator else None
        accepted = (bool(sensor is not None and sensor['inside'] and
                         np.linalg.norm(sensor.get('velocity', [1., 1., 1.])) < .04)
                    if placement_validator else bool(inside and velocity < .04))
        contacts = len(arm.push_contacts)-contact_begin
        accepted = accepted and contacts > 0 and not arm.contacts and arm.line_clearance()['clear']
        result = {'object_id': product.name, 'success': accepted, 'position': p.tolist(),
                  'quaternion': q.tolist(), 'speed_m_s': velocity, 'all_nominal_corners_in_bin': inside,
                  'corners_world': corners.tolist(), 'bin_min': c['bin_min'], 'bin_max': c['bin_max'],
                  'intentional_gripper_contacts': contacts, 'unexpected_arm_contacts': len(arm.contacts),
                  'object_pose_command': False, 'independent_reject_actuator': False,
                  'quality_authority': 'Cosmos', 'acceptance_source': 'RGB-D' if placement_validator else 'simulator geometry',
                  'sensor_observation': sensor, 'truth_is_evaluation_only': bool(placement_validator)}
        self.emit('reject_handoff', **result)
        self.emit('reject_cycle_complete', object_id=product.name, success=accepted,
                  inspection_arm_clear=arm.line_clearance(), reverse_transfer=False, layout=c['layout'],
                  actuator_cycle_s=World.instance().current_time-cycle_started)
        return result
