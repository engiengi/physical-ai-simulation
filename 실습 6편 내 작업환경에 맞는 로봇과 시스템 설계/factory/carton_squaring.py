"""Conventional conveyor squaring cell. Actuates equipment, never product poses.

Physical belt/stop/side contact corrects lateral offset and yaw. It does not
upright a tipped carton. This concept is not a vendor CAD model or certification.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, UsdGeom, UsdPhysics, PhysxSchema
from factory.layout_assets import Assets


def prim_name(name):
    return name.replace('-', 'm').replace('.', 'p')


def build(stage, center=(0., -2., .80)):
    art = Assets(stage)
    steel = art.material('SquaringSteel', (.44, .48, .50), .7, .38)
    paint = art.material('SquaringPaint', (.76, .79, .80), .15, .5)
    belt = art.material('SquaringBelt', (.035, .20, .16), 0., .8)
    blue = art.material('SquaringDrive', (.025, .16, .30), .3, .4)
    dark = art.material('SquaringRubber', (.025, .032, .038), 0., .9)
    yellow = art.material('SquaringGuard', (.92, .60, .04), .1, .5)
    red = art.material('SquaringEmergency', (.65, .015, .015))
    green = art.material('SquaringGreen', (.025, .65, .20))
    c = np.asarray(center, dtype=float)
    root = '/World/CartonSquaring'
    def box(name, pos, size, mat, collision=False, moving=False):
        p = art.box(root+'/'+prim_name(name), c+pos, size, mat, collision)
        if moving:
            UsdPhysics.RigidBodyAPI.Apply(p).CreateKinematicEnabledAttr(True)
        return p
    deck = box('TransportBelt', [0, 0, -.018], [2.5, .50, .036], belt, True, True)
    surface = PhysxSchema.PhysxSurfaceVelocityAPI.Apply(deck)
    surface.CreateSurfaceVelocityLocalSpaceAttr(False)
    surface.CreateSurfaceVelocityAttr(Gf.Vec3f(0, 0, 0))
    for sign in (-1, 1):
        box(f'BedRail_{sign}', [0, sign*.28, -.065], [2.56, .045, .11], paint)
        for x in (-.94, .94):
            box(f'Leg_{x}_{sign}', [x, sign*.24, -c[2]/2-.04], [.055, .055, c[2]-.08], steel)
            box(f'LevelFoot_{x}_{sign}', [x, sign*.24, -c[2]+.025], [.11, .11, .05], dark)
        box(f'CrossMember_{sign}', [sign*.94, 0, -.32], [.06, .52, .045], steel)
        # Side belts run parallel to the transport direction on linear slides.
        box(f'SideBelt_{sign}', [-.03, sign*.235, .095], [.56, .024, .16], dark, True, True)
        box(f'SlideRail_{sign}', [-.03, sign*.31, -.025], [.62, .27, .035], steel)
        box(f'Gearmotor_{sign}', [-.34, sign*.30, .08], [.13, .12, .12], blue)
        box(f'BeltGuard_{sign}', [-.03, sign*.29, .12], [.60, .025, .23], paint)
        for x in (-.26, .20):
            p=art.cylinder(root+'/'+prim_name(f'Adjustment_{x}_{sign}'), c+[x,sign*.36,.035], .026,.035,dark)
        # Guards are outside the product channel; no invisible collision covers.
        for x in (-.47, .39):
            box(f'GuardPost_{x}_{sign}', [x, sign*.43, .20], [.025,.025,.40], yellow)
        box(f'GuardRail_{sign}', [-.04,sign*.43,.40], [.86,.025,.025],yellow)
        for i in range(7):
            box(f'GuardMesh_{sign}_{i}', [-.43+i*.13,sign*.43,.23], [.006,.006,.32],steel)
        box(f'PhotoeyeBracket_{sign}', [-.43,sign*.32,.15], [.025,.025,.24],steel)
        box(f'PhotoeyeHousing_{sign}', [-.43,sign*.28,.23], [.045,.035,.05],dark)
    stop=box('RetractingStop', [.19,0,.065], [.022,.40,.13], blue, True, True)
    box('StopCylinder', [.19,0,-.17], [.08,.08,.21],steel)
    box('MainDrive', [-1.05,.40,-.09], [.22,.20,.20],blue)
    for x in (-1.22,1.22):
        p=art.cylinder(root+'/'+prim_name(f'EndPulley_{x}'), c+[x,0,-.015], .043,.52,steel)
        UsdGeom.Xformable(p).AddRotateXOp().Set(90.)
    box('Cabinet', [.70,.52,-.22], [.32,.22,.48],paint)
    box('HMI', [.70,.395,-.08], [.20,.012,.13],dark)
    box('EmergencyStop', [.83,.388,-.08], [.035,.025,.035],red)
    art.cylinder(root+'/StackLightStem', c+[.85,.50,.12], .013,.32,steel)
    art.cylinder(root+'/StackLightGreen', c+[.85,.50,.31], .025,.055,green)
    art.label(root+'/Nameplate', 'P01  CARTON SQUARING', c+[0,-.31,-.07], .78,.085)
    return {'root':root, 'center':c.tolist(), 'belt_path':str(deck.GetPath()),
            'stop_path':str(stop.GetPath()), 'target_xy':(c+np.array([.079,0,0]))[:2].tolist(),
            'open_half_gap':.223, 'closed_half_gap':.105, 'carton_size_m':[.2,.2,.2],
            'method':'powered transport belt + retracting stop + parallel side belts',
            'correction_scope':'lateral position and yaw only; no roll/pitch inversion',
            'vendor_replica':False, 'sensor_housings':'visual only in this independent equipment test'}


class CartonSquaring:
    def __init__(self, stage, config, emit):
        self.stage,self.config,self.emit=stage,config,emit
        self.c=np.asarray(config['center'])
        self.surface=PhysxSchema.PhysxSurfaceVelocityAPI(stage.GetPrimAtPath(config['belt_path']))
        self.stop=UsdGeom.Xformable(stage.GetPrimAtPath(config['stop_path'])).GetOrderedXformOps()[0]
        self.sides={s:UsdGeom.Xformable(stage.GetPrimAtPath(config['root']+'/'+prim_name(f'SideBelt_{s}'))).GetOrderedXformOps()[0] for s in (-1,1)}
        self.side_surfaces={}
        for s in (-1,1):
            api=PhysxSchema.PhysxSurfaceVelocityAPI.Apply(stage.GetPrimAtPath(config['root']+'/'+prim_name(f'SideBelt_{s}')))
            api.CreateSurfaceVelocityLocalSpaceAttr(False);api.CreateSurfaceVelocityAttr(Gf.Vec3f(0,0,0))
            self.side_surfaces[s]=api
        self.reset()

    def speed(self, speed):
        for api in [self.surface,*self.side_surfaces.values()]:
            api.GetSurfaceVelocityAttr().Set(Gf.Vec3f(speed,0,0))

    def gap(self, inner_half_gap):
        for s,op in self.sides.items():op.Set(Gf.Vec3d(*(self.c+[-.03,s*(inner_half_gap+.012),.095])))

    def reset(self):
        self.speed(0);self.gap(self.config['open_half_gap'])
        self.stop.Set(Gf.Vec3d(*(self.c+[.19,0,.065])))

    def run(self, advance, measure):
        self.emit('squaring_start',control='traditional PLC; physical equipment contacts',policy_override=False)
        self.speed(.14);advance(7.,'infeed_to_stop')
        before=measure()
        for i in range(40):
            f=(i+1)/40
            self.gap((1-f)*self.config['open_half_gap']+f*self.config['closed_half_gap'])
            advance(.05,'side_belts_close')
        advance(1.,'seat_against_stop');self.speed(0);advance(.6,'stationary_check')
        aligned=measure()
        # Independent fixture test uses simulator metrology, explicitly NOT a
        # sensor-validated production handoff or a Cosmos quality decision.
        planar=(abs(aligned['position'][1]-self.c[1])<.018 and abs(aligned['yaw_error_deg'])<6
                and abs(aligned['position'][0]-self.config['target_xy'][0])<.025
                and aligned['speed_m_s']<.03)
        upright=aligned['upright_cosine']>=.9
        self.emit('squaring_metrology',before=before,after=aligned,planar_aligned=bool(planar),
                  upright=bool(upright),authority='simulator metrology in independent test')
        for i in range(30):
            self.gap(self.config['closed_half_gap']+(self.config['open_half_gap']-self.config['closed_half_gap'])*(i+1)/30)
            advance(.05,'side_belts_open')
        discharged=False
        if planar and upright:
            for i in range(20):
                self.stop.Set(Gf.Vec3d(*(self.c+[.19,0,.065-.16*(i+1)/20])))
                advance(.05,'stop_retract')
            self.speed(.14);advance(5.,'outfeed');self.speed(0);advance(.5,'outfeed_settle')
            discharged=bool(measure()['position'][0]>self.c[0]+.65)
        else:
            advance(1.,'hold_for_pose_or_jam_review')
        result={'planar_aligned':bool(planar),'upright':bool(upright),'discharged':discharged,
                'route':'inspection_ready' if discharged else 'hold_for_pose_or_jam_review',
                'before_squaring':before,'after_squaring':aligned,'final':measure(),
                'quality_decision':None,'learned_policy_executed':False,
                'object_pose_commands_after_initialization':False,
                'production_sensor_handoff_validated':False}
        self.emit('squaring_complete',**result)
        return result
