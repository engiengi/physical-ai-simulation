"""Robot-mounted multi-view inspection: conventional camera motion, real Cosmos vision.

The camera has one fixed hand-relative transform. Only joint drives move it.
NVIDIA's installed Franka Lula example supplies IK; IK itself is not collision
avoidance. Runtime contacts, tracking error and carton drift inhibit acceptance.
"""
import base64
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema, PhysicsSchemaTools
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.robot.manipulators.examples.franka import KinematicsSolver
from factory.evidence import save_rgb
from factory.layout_assets import Assets
from factory.inspection_layout import INSPECTION_X, INSPECTION_Y

ARM = '/World/Robots/InspectionFranka'
CAMERA = ARM + '/panda_hand/InspectionRGB'
MOUNT = np.array([.075, 0., .05])
FOCAL_LENGTH = 2.0  # Front views frame the full carton more tightly.
REAR_FOCAL_LENGTH = 1.2  # Retain wider context for the side-wall cutout views.
TOP_FOCAL_LENGTH = 2.4  # Optical zoom excludes adjacent machinery from the top inspection.
SCAN_CENTER = np.array([INSPECTION_X, INSPECTION_Y, .8713070984])
VIEWS = [
    ('front_left', [-.22, -.28, .25]),
    ('top', [0., -.05, .46]),
    ('front_right', [.30, -.16, .28]),
    # The passive push face extends beyond the fingers. Raise rear views so
    # the physical tool clears the open rim while moving around the carton.
    ('rear_right', [.15, .18, .28]),
    ('rear_left', [-.15, .18, .28]),
]


def install_station(stage):
    """Replace the fixed portal by a supported eye-in-hand inspection pedestal."""
    art = Assets(stage)
    stage.RemovePrim('/World/InspectionPortal')
    stage.RemovePrim('/World/Stations/InspectionFranka')
    # The support column remains outside the conveyor; a short overhanging plate
    # places the robot closer to the far wall without a column through the belt.
    base = [INSPECTION_X, -2.50, .95]
    support_y = base[1]-.20
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(ARM))
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*base))
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(2**-.5), 0., 0., float(2**-.5)))
    steel = art.material('InspectionSteel', (.29, .32, .35), .65, .4)
    dark = art.material('InspectionCameraBlack', (.025, .03, .035), .2, .4)
    glass = art.material('InspectionLens', (.06, .13, .22), .6, .15)
    art.box('/World/ActiveInspection/Base', [base[0], support_y, .04], [.36, .30, .08], steel, True)
    art.box('/World/ActiveInspection/Column', [base[0], support_y, (base[2]+.04)/2],
            [.16, .16, base[2]-.12], steel, True)
    art.box('/World/ActiveInspection/Plate', [base[0], base[1]-.10, base[2]-.02],
            [.30, .40, .04], steel, True)
    art.box(ARM+'/panda_hand/CameraBracket', [.04, 0, .015], [.10, .035, .02], steel, True)
    art.box(ARM+'/panda_hand/CameraHousing', [.075, 0, .03], [.035, .045, .035], dark, True)
    art.cylinder(ARM+'/panda_hand/CameraLens', [.075, 0, .049], .012, .006, glass)
    for p in stage.Traverse():
        if str(p.GetPath()).startswith(ARM+'/') and p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
    return {'inspection_active': True, 'inspection_two_views': False,
            'arm_base_m': base, 'camera_path': CAMERA, 'camera_local_position_m': MOUNT.tolist(),
            'pedestal_column_y_m': support_y, 'mount_offset_from_column_y_m': base[1]-support_y,
            'camera_focal_length': FOCAL_LENGTH, 'camera_horizontal_aperture': 3.6,
            'top_camera_focal_length': TOP_FOCAL_LENGTH,
            'rear_camera_focal_length': REAR_FOCAL_LENGTH,
            'calibrated_scan_center_m': SCAN_CENTER.tolist(),
            'camera_local_orientation_ros_wxyz': [1., 0., 0., 0.],
            'station_change': 'fixed camera portal replaced by supported robot camera pedestal',
            'motion_source': 'NVIDIA Franka Lula IK and joint drives; not a learned motion policy',
            'quality_source': 'Cosmos Reason1-7B facts_v4; RGB only',
            'image_preprocessing': 'lossless quarter-turn rectification from measured camera orientation; raw RGB preserved',
            'views': dict(VIEWS), 'underside_inspected': False}


def mount_camera(camera):
    camera.initialize()
    camera.set_focal_length(FOCAL_LENGTH)
    camera.set_horizontal_aperture(3.6)
    camera.set_clipping_range(.01, 100.)
    camera.set_local_pose(MOUNT, np.array([1., 0., 0., 0.]), camera_axes='ros')


def combine_views(rows):
    """Retain observed defects; never let another intact face erase a defect."""
    if any(r['response']['model']['decision'] == 'defect' for r in rows):
        return 'defect'
    facts = {r['view']: r['response']['model'].get('observed_facts', {}) for r in rows}
    if set(facts) != {n for n, _ in VIEWS}:
        return 'uncertain'
    if not all(f.get('carton_visible') is True for f in facts.values()):
        return 'uncertain'
    if facts['top'].get('lid_state') != 'closed_flat':
        return 'uncertain'
    for name, f in facts.items():
        if name != 'top' and (f.get('wall_state') != 'intact' or f.get('edge_state') != 'intact'):
            return 'uncertain'
    return 'good'


class ActiveInspection:
    def __init__(self, stage, arm, camera, emit):
        import omni.physx
        from omni.physx.bindings._physx import ContactEventType
        self.arm, self.camera, self.emit = arm, camera, emit
        self.solver = KinematicsSolver(arm, end_effector_frame_name='panda_hand')
        self.solver.get_kinematics_solver().set_robot_base_pose(*arm.get_world_pose())
        self.hand = SingleRigidPrim(ARM+'/panda_hand')
        self.hand.initialize()
        self.fingers = np.array([arm.get_dof_index(n) for n in ['panda_finger_joint1', 'panda_finger_joint2']])
        self.contacts = []
        self.push_contact_product = None
        self.push_contacts = []
        self.clearance_q = None
        self.pending_reject = None
        self.active = True
        self.contact_found = ContactEventType.CONTACT_FOUND
        for p in stage.Traverse():
            if str(p.GetPath()).startswith(ARM+'/') and p.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.)
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def _contact(self, headers, data):
        if not self.active:
            return
        for h in headers:
            if h.type != self.contact_found:
                continue
            paths = [str(PhysicsSchemaTools.intToSdfPath(v)) for v in [h.collider0, h.collider1]]
            arms = [p for p in paths if p.startswith(ARM+'/')]
            if len(arms) != 1:
                continue
            other = next(p for p in paths if not p.startswith(ARM+'/'))
            if '/panda_link0/' in arms[0] and other.startswith('/World/ActiveInspection/'):
                continue
            # Only the closed gripper may intentionally touch the current
            # rejected carton. Camera, arm links and all other contacts remain
            # interlocked; this exception is enabled only during the push.
            gripper_contact = (any('/'+link+'/' in arms[0] for link in ['panda_leftfinger', 'panda_rightfinger'])
                               or '/panda_hand/geometry/' in arms[0])
            if (self.push_contact_product and other.startswith(self.push_contact_product+'/')
                    and gripper_contact):
                self.push_contacts.append(paths)
                self.emit('reject_robot_contact', colliders=paths, intentional=True,
                          physical_hand_position=self.hand.get_world_pose()[0].tolist())
                continue
            self.contacts.append(paths)
            hand_pos, _ = self.hand.get_world_pose()
            self.emit('inspection_unexpected_contact', colliders=paths, physical_hand_position=hand_pos.tolist())

    def move(self, eye, target, advance, name, seconds=2.0):
        eye, target = np.asarray(eye), np.asarray(target)
        z = target-eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0., 0., 1.])
        x /= np.linalg.norm(x)
        look_rotation = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z]))
        candidates = []
        for roll in [0., 90., -90., 180.]:
            rotation = look_rotation*Rotation.from_euler('z', roll, degrees=True)
            goal = eye-rotation.apply(MOUNT)
            q = rotation.as_quat()[[3, 0, 1, 2]]
            action, ok = self.solver.compute_inverse_kinematics(goal, q, position_tolerance=.001, orientation_tolerance=.02)
            if ok:
                travel = np.max(np.abs(action.joint_positions-self.arm.get_joint_positions()[action.joint_indices]))
                plan = self.plan_hand(goal, rotation, seconds, action)
                if plan is not None:
                    candidates.append((float(travel)+abs(roll)/360., roll, rotation, goal, action, plan))
        if not candidates:
            self.emit('inspection_motion_failed', view=name, reason='IK unreachable', eye=eye.tolist(), target=target.tolist())
            raise RuntimeError(f'Inspection {name}: IK unreachable')
        _, roll, rotation, goal, action, plan = min(candidates, key=lambda c: c[0])
        self.move_hand(goal, rotation, advance, name, seconds, action=action,
                       camera_eye_target=eye.tolist(), optical_roll_deg=roll, planned_joints=plan)

    def plan_hand(self, goal, rotation, seconds, action):
        """Preflight the complete Cartesian path, not only its endpoint.

        This is reachability/continuity planning, not collision avoidance.
        Actual physical contact and tracking interlocks remain authoritative.
        """
        previous = self.arm.get_joint_positions()[action.joint_indices].copy()
        seconds = max(seconds, float(np.max(np.abs(action.joint_positions-previous)))/.45)
        count = round(seconds/.05)
        origin, matrix = self.solver.compute_end_effector_pose()
        rotations = Slerp([0.,1.], Rotation.from_matrix([matrix,rotation.as_matrix()]))
        plan = []
        for k in range(count):
            t=(k+1)/count; s=t*t*t*(10-15*t+6*t*t)
            solution, ok = self.solver.get_kinematics_solver().compute_inverse_kinematics(
                self.solver.get_end_effector_frame(), origin+s*(goal-origin),
                rotations(s).as_quat()[[3,0,1,2]], warm_start=previous,
                position_tolerance=.001, orientation_tolerance=.02)
            if not ok or np.max(np.abs(solution-previous))>.75:
                return None
            plan.append(np.asarray(solution).copy())
            previous = solution
        return plan

    def move_hand(self, goal, rotation, advance, name, seconds=2., action=None,
                  camera_eye_target=None, optical_roll_deg=None, phase_prefix='inspection',
                  contact_position_tolerance=None, contact_orientation_tolerance=None,
                  planned_joints=None):
        """Physically tracked Cartesian hand motion, also used for carton pushing."""
        goal = np.asarray(goal, dtype=float)
        if action is None:
            action, ok = self.solver.compute_inverse_kinematics(
                goal, rotation.as_quat()[[3, 0, 1, 2]],
                position_tolerance=.001, orientation_tolerance=.02)
            if not ok:
                raise RuntimeError(f'{name}: hand target IK unreachable')
        indices = action.joint_indices
        start = self.arm.get_joint_positions()[indices]
        finish = np.asarray(action.joint_positions)
        seconds = max(seconds, float(np.max(np.abs(finish-start)))/.45)
        origin, origin_matrix = self.solver.compute_end_effector_pose()
        rotations = Slerp([0., 1.], Rotation.from_matrix(np.array([origin_matrix, rotation.as_matrix()])))
        self.active = True
        contact_begin = len(self.contacts)
        previous_command = start.copy()
        self.emit('inspection_motion_start', view=name, camera_eye_target=camera_eye_target,
                  hand_target=goal.tolist(), joint_target=finish.tolist(), duration_sim_s=seconds, optical_roll_deg=optical_roll_deg,
                  source='traditional Lula IK / smooth Cartesian trajectory with orientation interpolation', camera_transform_fixed=True)
        for k in range(round(seconds/.05)):
            t = (k+1)/round(seconds/.05)
            s = t*t*t*(10-15*t+6*t*t)
            desired = origin+s*(goal-origin)
            orientation = rotations(s).as_quat()[[3, 0, 1, 2]]
            if phase_prefix == 'reject' or planned_joints is not None:
                if planned_joints is not None:
                    solution, reached = planned_joints[k], True
                else:
                    solution, reached = self.solver.get_kinematics_solver().compute_inverse_kinematics(
                        self.solver.get_end_effector_frame(), desired, orientation,
                        warm_start=previous_command, position_tolerance=.001, orientation_tolerance=.02)
                jump = float(np.max(np.abs(solution-previous_command)))
                if reached and jump > .75:
                    self.emit('reject_ik_discontinuity', view=name, joint_jump_rad=jump)
                    raise RuntimeError('Reject IK branch discontinuity; joint command withheld')
                if reached and jump > .035:
                    # Slow the redundant wrist adjustment instead of sending
                    # a multi-radian-per-second target change to the drives.
                    subdivisions=int(np.ceil(jump/.035))
                    self.emit(phase_prefix+'_ik_rate_limit',view=name,joint_change_rad=jump,
                              subdivisions=subdivisions,max_command_rate_rad_s=.7)
                    for alpha in np.linspace(0.,1.,subdivisions+1)[1:-1]:
                        bounded=previous_command+alpha*(solution-previous_command)
                        self.arm.apply_action(self.solver.get_joints_subset().make_articulation_action(bounded,None))
                        self.arm.apply_action(ArticulationAction(joint_positions=np.full(2,.015),joint_indices=self.fingers))
                        advance(.05,phase_prefix+'_move_'+name)
                        if len(self.contacts)>contact_begin:
                            raise RuntimeError('Inspection contact interlock during rate-limited reject motion')
                step_action = self.solver.get_joints_subset().make_articulation_action(solution, None)
                previous_command = solution.copy()
            else:
                step_action, reached = self.solver.compute_inverse_kinematics(
                    desired, orientation, position_tolerance=.001, orientation_tolerance=.02)
            if not reached:
                raise RuntimeError(f'Inspection {name}: intermediate IK unreachable at {t:.3f}')
            self.arm.apply_action(step_action)
            self.arm.apply_action(ArticulationAction(joint_positions=np.full(2, .015), joint_indices=self.fingers))
            advance(.05, phase_prefix+'_move_'+name)
            if len(self.contacts) > contact_begin:
                raise RuntimeError('Inspection contact interlock')
        advance(.35, phase_prefix+'_settle_'+name)
        if len(self.contacts) > contact_begin:
            raise RuntimeError('Inspection contact interlock while settling')
        pos, matrix = self.solver.compute_end_effector_pose()
        error = float(np.linalg.norm(pos-goal))
        angular = float((rotation.inv()*Rotation.from_matrix(matrix)).magnitude())
        self.emit('inspection_motion_end', view=name, hand_position_error_m=error,
                  hand_orientation_error_rad=angular, joint_positions=self.arm.get_joint_positions().tolist(),
                  measured_camera_eye=(pos+Rotation.from_matrix(matrix).apply(MOUNT)).tolist(),
                  contacts=len(self.contacts)-contact_begin)
        if contact_position_tolerance is not None:
            # This tolerance is exclusively for the drive's deflection while
            # physically pressing the carton. Bin containment is still a
            # separate measured completion gate; camera moves keep strict limits.
            if not self.push_contact_product or not self.push_contacts:
                raise RuntimeError('Contact tracking tolerance needs actual intended gripper contact')
            self.emit('reject_contact_tracking', hand_position_error_m=error,
                      hand_orientation_error_rad=angular,
                      allowed_position_error_m=contact_position_tolerance,
                      allowed_orientation_error_rad=contact_orientation_tolerance)
            if error > contact_position_tolerance or angular > contact_orientation_tolerance:
                raise RuntimeError('Robot push tracking exceeds contact-deflection limit')
            return
        if error > .015 or angular > .08:
            raise RuntimeError(f'Inspection tracking error: {error:.4f}m {angular:.3f}rad')

    def line_clearance(self):
        """Measured interlock for the tested overhead release pose."""
        error = float(np.max(np.abs(self.arm.get_joint_positions()-self.clearance_q))) if self.clearance_q is not None else None
        return {'clear': bool(error is not None and error < .025 and not self.contacts),
                'joint_error_rad': error, 'external_contacts': len(self.contacts),
                'source': 'actual joint positions compared with verified overhead release pose'}

    def reject_ready(self, object_id):
        """A stationary, checked defect pose may hand off to this same arm.

        This does not release the conveyor or certify overhead clearance.
        The reject controller still checks the carton stop and every movement.
        """
        pending = self.pending_reject
        error = (float(np.max(np.abs(self.arm.get_joint_positions()-pending['joints'])))
                 if pending and pending['object_id'] == object_id else None)
        return bool(error is not None and error < .025 and not self.contacts)

    def move_joints(self, target, advance, name, phase_prefix='reject'):
        """Return through a high standby configuration using actual joint drives."""
        target = np.asarray(target, dtype=float)
        start = self.arm.get_joint_positions()[:7].copy()
        seconds = max(2., float(np.max(np.abs(target-start)))/.45)
        count = round(seconds/.05)
        contact_begin = len(self.contacts)
        self.emit('inspection_joint_motion_start', view=name, joint_target=target.tolist(),
                  duration_sim_s=seconds, source='smooth joint-drive standby motion')
        for k in range(count):
            t = (k+1)/count
            s = t*t*t*(10-15*t+6*t*t)
            self.arm.apply_action(ArticulationAction(
                joint_positions=start+s*(target-start), joint_indices=np.arange(7)))
            advance(.05, phase_prefix+'_joint_'+name)
            if len(self.contacts) > contact_begin:
                raise RuntimeError('Robot standby contact interlock')
        advance(.35, phase_prefix+'_joint_settle')
        error = float(np.max(np.abs(self.arm.get_joint_positions()[:7]-target)))
        self.emit('inspection_joint_motion_end', view=name, joint_error_rad=error,
                  contacts=len(self.contacts)-contact_begin)
        if error > .025 or len(self.contacts) > contact_begin:
            raise RuntimeError('Robot standby tracking/contact interlock')

    def inspect(self, product, center, advance, output, job_id, server='http://127.0.0.1:18768',
                infer_wait=None, motion_only=False, direct_arm_reject=False, object_observer=None):
        self.clearance_q = None
        self.pending_reject = None
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        observed_center = np.asarray(center)
        if np.any(np.abs(observed_center-SCAN_CENTER)>np.array([.06,.06,.03])):
            raise RuntimeError('Carton outside the calibrated inspection stop')
        center = SCAN_CENTER.copy()
        self.emit('inspection_calibrated_station', object_id=product.name,
                  observed_center=observed_center.tolist(), camera_target_center=center.tolist(),
                  source='calibrated photoeye stop; no carton pose modification')
        if self.contacts:
            raise RuntimeError('Inspection blocked by a previously observed external contact')
        def observed_position():
            if object_observer is None:
                return np.asarray(product.get_world_pose()[0])
            observation=object_observer()
            if observation is None:
                raise RuntimeError('Inspection RGB-D observation missing; no truth fallback')
            return np.asarray(observation['position'])
        initial = observed_position().copy()
        rows, captures = [], []
        start = time.monotonic()
        contact_start = len(self.contacts)
        if not motion_only:
            with urllib.request.urlopen(server+'/health', timeout=5) as response:
                health = json.load(response)
            if not health.get('model_loaded') or health.get('protocol') != 'facts_v4':
                raise RuntimeError('Active inspection requires the real Cosmos facts_v4 service')
            self.emit('active_inspection_model_contract', model=health['model'], protocol=health['protocol'],
                      request_fields=['png_base64'], ground_truth_sent_to_model=False)
        for name, offset in VIEWS:
            focal_length = (TOP_FOCAL_LENGTH if name == 'top'
                            else REAR_FOCAL_LENGTH if name.startswith('rear_') else FOCAL_LENGTH)
            self.camera.set_focal_length(focal_length)
            self.emit('inspection_optical_zoom', view=name, focal_length=focal_length,
                      source='simulated camera lens; no digital crop')
            self.move(center+offset, center, advance, name)
            drift = float(np.linalg.norm(observed_position()-initial))
            if drift > .02:
                raise RuntimeError(f'Carton moved during inspection: {drift:.4f}m')
            raw_image = output/f'{job_id}_{name}_raw.png'
            save_rgb(self.camera, raw_image)
            pos, matrix = self.solver.compute_end_effector_pose()
            hand_pos, hand_q = self.hand.get_world_pose()
            physical_camera_eye = hand_pos+Rotation.from_quat(hand_q[[1, 2, 3, 0]]).apply(MOUNT)
            kinematic_camera_eye = pos+Rotation.from_matrix(matrix).apply(MOUNT)
            mount_error = float(np.linalg.norm(physical_camera_eye-kinematic_camera_eye))
            local_pos, local_q = self.camera.get_local_pose(camera_axes='ros')
            if (mount_error > .015 or np.linalg.norm(local_pos-MOUNT) > 1e-5
                    or abs(abs(local_q[0])-1.) > 1e-6):
                raise RuntimeError(f'Physical hand/camera transform mismatch: {mount_error:.4f}m')
            # The reachable wrist poses can roll the sensor by +/-90 or 180 deg.
            # Gravity provides orientation, not carton quality. This permutation
            # preserves every sensor pixel; it neither crops nor synthesizes content.
            gravity = Rotation.from_quat(hand_q[[1, 2, 3, 0]]).inv().apply([0., 0., -1.])
            clockwise_turns = int(np.rint(np.arctan2(gravity[0], gravity[1])/(np.pi/2))) % 4
            image = output/f'{job_id}_{name}.png'
            pixels = np.asarray(Image.open(raw_image).convert('RGB'))
            Image.fromarray(np.rot90(pixels, -clockwise_turns)).save(image, compress_level=1)
            raw = image.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            row = {'view': name, 'image': str(image), 'sha256': sha,
                   'camera_focal_length': focal_length,
                   'raw_image': str(raw_image), 'raw_sha256': hashlib.sha256(raw_image.read_bytes()).hexdigest(),
                   'clockwise_quarter_turns': clockwise_turns,
                   'preprocessing': 'lossless gravity-aligned pixel permutation; no crop, resize or generated pixels',
                   'camera_eye': physical_camera_eye.tolist(),
                   'physical_hand_position': hand_pos.tolist(), 'mount_fk_error_m': mount_error,
                   'camera_local_position': local_pos.tolist(), 'camera_local_quaternion_ros': local_q.tolist(),
                   'camera_focal_length': float(self.camera.get_focal_length()),
                   'joint_positions': self.arm.get_joint_positions().tolist(), 'carton_drift_m': drift}
            self.emit('inspection_capture', object_id=product.name, **row, model_input='orientation-rectified actual hand-mounted RGB only',
                      camera_prim=CAMERA, camera_local_pose_unchanged=True)
            captures.append(row)
            if motion_only:
                continue
            # Evaluate this physical view before travelling to another one.
            # A confirmed defect is sufficient to reject; good still requires
            # every configured view and the same completeness checks below.
            request = urllib.request.Request(server+'/inspect',
                json.dumps({'png_base64': base64.b64encode(raw).decode()}).encode(),
                {'Content-Type': 'application/json'})
            def infer():
                with urllib.request.urlopen(request, timeout=180) as response:
                    return json.load(response)
            response = infer_wait(infer) if infer_wait else infer()
            if response['image_sha256'] != row['sha256']:
                raise RuntimeError('Inspection response/image mismatch')
            row = {**row, 'response': response}
            rows.append(row)
            self.emit('inspection_model_result', object_id=product.name, view=row['view'], image=row['image'], **response)
            (output/f'{job_id}_responses.json').write_text(json.dumps(rows, indent=2))
            drift = float(np.linalg.norm(observed_position()-initial))
            if len(self.contacts) > contact_start or drift > .02:
                raise RuntimeError('Inspection acceptance blocked: contact or carton motion during inspection/inference')
            if response['model']['decision'] == 'defect':
                self.emit('inspection_defect_confirmed', object_id=product.name, view=name,
                          captured_views=[r['view'] for r in captures],
                          skipped_views=[n for n, _ in VIEWS[len(captures):]],
                          next_action='direct_arm_reject' if direct_arm_reject and name == 'front_left' else 'clearance_then_reject',
                          ground_truth_used=False)
                break
        decision = combine_views(rows) if not motion_only else 'not_evaluated'
        # Only same-arm rejection can start from the verified inspection pose.
        # Good/uncertain and independent reject actuators retain overhead release.
        direct_handoff = (direct_arm_reject and decision == 'defect'
                          and len(rows) == 1 and rows[0]['view'] == 'front_left')
        if not direct_handoff:
            self.move(center+np.array([0., -.05, .46]), center, advance, 'clearance')
            self.clearance_q = self.arm.get_joint_positions().copy()
            self.emit('inspection_line_clearance', object_id=product.name, **self.line_clearance())
        final_drift = float(np.linalg.norm(observed_position()-initial))
        if len(self.contacts) > contact_start or final_drift > .02:
            raise RuntimeError('Inspection acceptance blocked: contact or carton motion during inspection/inference')
        if direct_handoff:
            self.pending_reject = {'object_id': product.name, 'joints': self.arm.get_joint_positions().copy()}
            self.emit('inspection_reject_ready', object_id=product.name,
                      conveyor_clear=False, next_action='same_arm_reject_approach')
        self.emit('inspection_view_aggregation', object_id=product.name, decision=decision,
                  view_decisions={r['view']: r['response']['model']['decision'] for r in rows},
                  ground_truth_used=False, motion_source='traditional robot camera sweep',
                  rule='any observed defect rejects; otherwise top closed and all four oblique wall/edge views intact; missing evidence holds')
        result = {'decision': decision, 'views': rows or captures, 'wall_s': time.monotonic()-start,
                  'captured_views': [r['view'] for r in captures],
                  'skipped_views': [n for n, _ in VIEWS[len(captures):]],
                  'camera_moved_by_robot': True, 'quality_model_executed': not motion_only,
                  'motion_is_learned_policy': False, 'underside_inspected': False,
                  'position_monitor':'RGB-D' if object_observer else 'simulator geometry diagnostic'}
        (output/f'{job_id}_result.json').write_text(json.dumps(result, indent=2))
        return result
