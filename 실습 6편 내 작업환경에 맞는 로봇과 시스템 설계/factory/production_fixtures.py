"""Optional physical production fixtures; never emit robot policy actions.

A larger rear receiver margin prevents cartons resting on its rim. Low-friction
rails and a retracting stop locate the carton before PI05 observes it. There are
no object transform writes, attachments or grasp/placement task trajectories.
"""
import numpy as np
from pxr import UsdGeom,UsdPhysics,UsdShade,Gf
from factory.layout_assets import Assets
from factory.carton_clearance import rail_half_extent,downstream_stop_x


def install(stage,config,inspection_stop_x=-1.25,wide_receiver=False,carton_clearance=False):
    receiver=np.asarray(config['supply']['receiver']);height=config['source_position'][2]
    def resize(path,position,size):
        for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
            value=op.Get()
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(type(value)(*position))
            elif op.GetOpType()==UsdGeom.XformOp.TypeScale:op.Set(type(value)(*size))
    # Front outlet and GR00T target stay fixed. Extend only the rear margin.
    resize('/World/SharedInfeed/Floor',receiver+[-.05,0,-.004],[.60,.80,.008])
    for suffix,sign in [('p1',1),('m1',-1)]:
        resize('/World/SharedInfeed/Side_'+suffix,receiver+[-.05,sign*.395,.025],[.60,.01,.05])
    resize('/World/SharedInfeed/Back',receiver+[-.345,0,.025],[.01,.80,.05])
    art=Assets(stage);blue=art.material('ProductionAlignmentBlue',(.025,.19,.48))
    if wide_receiver:
        # A receiving apron with a rear clearance margin and low side guides.
        # The outlet and learned target stay fixed; only real hardware moves.
        # Derive support bounds below from the new physical floor; keep the
        # contact/release, speed and dwell requirements unchanged.
        resize('/World/SharedInfeed/Floor',receiver+[-.15,0,-.004],[.80,1.0,.008])
        for suffix,sign in [('p1',1),('m1',-1)]:
            resize('/World/SharedInfeed/Side_'+suffix,receiver+[-.15,sign*.495,.015],[.80,.01,.03])
        resize('/World/SharedInfeed/Back',receiver+[-.545,0,.015],[.01,1.0,.03])
        steel=art.material('ReceiverApronFrame',(.25,.29,.32),metallic=.65)
        for sign in [-1,1]:
            art.box('/World/ReceiverApronSupport/Leg_'+('p' if sign>0 else 'm'),
                [receiver[0]-.30,receiver[1]+sign*.40,(receiver[2]-.035)/2],
                [.045,.045,receiver[2]-.035],steel,True)
        art.box('/World/ReceiverApronSupport/CrossMember',receiver+[-.30,0,-.035],[.06,.84,.05],steel,True)
    orange=art.material('ProductionStopOrange',(.9,.38,.02))
    y=-1.992371;half=.108
    material=UsdShade.Material(stage.GetPrimAtPath('/World/Looks/LowFrictionLineGuides'))
    size_xy=config['carton_size_m'][:2]
    guide_half=rail_half_extent(size_xy,.008) if carton_clearance else .115
    line_half=rail_half_extent(size_xy,.012) if carton_clearance else .115
    if carton_clearance:
        # The same unconstrained yaw must fit AFTER inspection as well. The
        # former 0.218 m throat wedged a diagonal 0.2 m square carton.
        for sign in [-1,1]:
            suffix='p' if sign>0 else 'm'
            start=np.array([-1.08,-2+sign*.35]);end=np.array([1.2,-2+sign*line_half])
            vector=end-start
            for segment,position,size,angle in [
                ('Taper_', [*((start+end)/2),height+.06], [np.linalg.norm(vector),.012,.12], np.degrees(np.arctan2(vector[1],vector[0]))),
                ('Straight_', [2.05,-2+sign*line_half,height+.06], [1.7,.012,.12], 0.)]:
                path='/World/LineFunnel/'+segment+suffix
                stage.RemovePrim(path)
                prim=art.box(path,position,size,blue,True,rotation=(0,0,angle))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
        half=guide_half
    early_guides=wide_receiver or carton_clearance
    # Keep the 10 cm-high taper out of the receiver's placement floor.
    # Starting at -3.55 intercepted the delivered carton before floor contact.
    # Both receiver variants keep their outlet at receiver.x + 0.25 m.
    receiver_outlet_x=float(receiver[0]+.25)
    taper_start_x=receiver_outlet_x+.008 if early_guides else -3.08
    # Centre the incoming carton before the inspection/reject opening. The
    # production receiver permits lateral placement variation; without these
    # ordinary passive side guides an off-centre carton can strike the chute
    # bridge while travelling longitudinally. End guides upstream of the stop
    # so the inspection arm can push sideways without a moving rail.
    for sign in [-1,1]:
        # With the apron, centre cartons on the transfer bridge before they
        # meet the official conveyor's fixed side frame at its entry.
        start=np.array([taper_start_x,-2.+sign*.35])
        end=np.array([-3.0 if early_guides else inspection_stop_x-.35,-2.+sign*guide_half])
        d=end-start;centre=(start+end)/2
        suffix='p' if sign>0 else 'm'
        prim=art.box('/World/InspectionInfeedGuides/Taper_'+suffix,
            [*centre,height+.05],[np.linalg.norm(d),.008,.10],blue,True,
            rotation=(0,0,np.degrees(np.arctan2(d[1],d[0]))))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
        if early_guides:
            exit_x=inspection_stop_x-.19
            prim=art.box('/World/InspectionInfeedGuides/EarlyStraight_'+suffix,
                [(-3.0+exit_x)/2,-2.+sign*guide_half,height+.05],[exit_x+3.0,.008,.10],blue,True)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
        prim=art.box('/World/InspectionInfeedGuides/Exit_'+suffix,
            [inspection_stop_x-.27,-2.+sign*guide_half,height+.05],[.16,.008,.10],blue,True)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
    for sign in [-1,1]:
        start=np.array([2.40,-2+sign*line_half]);end=np.array([3.08,y+sign*half])
        d=end-start;centre=(start+end)/2
        prim=art.box('/World/ProductionAlignment/Guide_'+('p' if sign>0 else 'm'),
            [*centre,height+.035],[np.linalg.norm(d),.008,.07],blue,True,rotation=(0,0,np.degrees(np.arctan2(d[1],d[0]))))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,UsdShade.Tokens.strongerThanDescendants,'physics')
    stop=[downstream_stop_x(3.25,size_xy) if carton_clearance else 3.36,y,height+.04]
    prim=art.box('/World/ProductionAlignment/Stop',stop,[.02,.27,.08],orange,True)
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
    result={'receiver_rear_extension_m':.10,'target_xy':[3.25,y],'guide_inner_gap_m':2*half-.008,
            'loading_position_control':'RGB-D conveyor stop' if carton_clearance else 'physical stop seating',
            'downstream_guide_inner_gap_m':2*line_half-.012,
            'inspection_infeed_passive_guide_gap_m':2*guide_half-.008,
            'inspection_guides_allow_carton_rotation':bool(carton_clearance),
            'inspection_guide_exit_x_m':inspection_stop_x-.19,
            'inspection_taper_start_x_m':taper_start_x,
            'receiver_outlet_x_m':receiver_outlet_x,
            'receiver_center_x_bounds_m':[-.32,.22],
            'receiver_gate_scope':'centre 3 cm inside floor edge; stable floor contact required, not full-carton containment',
            'stop_position':stop,'stop_stroke_m':.12,'path':str(prim.GetPath()),
            'method':'physical contact rails + PLC retracting stop; unchanged learned policies',
            'object_transform_commands':False,'status':'requires actual experimental verification'}
    if wide_receiver:
        # Erode the physical support rectangle by the carton half-diagonal
        # plus 5 mm. This guarantees nominal corner containment for any carton
        # orientation, instead of reusing the smaller receiver's centre gate.
        margin=float(np.linalg.norm(config['carton_size_m'])/2+.005)
        result.update(receiver_apron=True,receiver_floor_size_m=[.80,1.0],receiver_rear_extension_m=.30,
                      receiver_guide_height_m=.03,receiver_center_x_bounds_m=[-.55+margin,.25-margin],
                      receiver_center_y_half_extent_m=.50-margin,
                      receiver_gate_margin_m=margin,
                      receiver_gate_scope='physical floor rectangle eroded by carton half-diagonal plus 5 mm; unchanged speed, contact/release and dwell requirements')
    config['production_fixtures']=result
    return result


class LoadingAligner:
    def __init__(self,stage,config,emit):
        self.config=config;self.emit=emit
        self.op=UsdGeom.Xformable(stage.GetPrimAtPath(config['path'])).GetOrderedXformOps()[0]
    def align(self,conveyor,advance,observe):
        self.emit('physical_alignment_started',**self.config)
        if self.config.get('loading_position_control')=='RGB-D conveyor stop':
            # transfer() already stopped at the measured loading location.
            # Do not push an unsquared carton into a narrow mechanical nest.
            conveyor.stop()
        else:
            conveyor.set('x',.035)
            try:advance(1.5,'conveyor_contact_alignment')
            finally:conveyor.stop()
        advance(.5,'conveyor_alignment_settle')
        measured=observe()
        if measured is None:raise RuntimeError('Alignment has no RGB-D observation; loading blocked')
        delta=np.asarray(measured['position'])[:2]-self.config['target_xy']
        if np.max(np.abs(delta))>.025 or np.linalg.norm(measured['velocity'])>.03:
            raise RuntimeError('Physical alignment did not seat carton; loading blocked')
        for i in range(12):
            self.op.Set(Gf.Vec3d(*(np.asarray(self.config['stop_position'])+[0,0,-self.config['stop_stroke_m']*(i+1)/12])))
            advance(.05,'conveyor_stop_retract')
        advance(.5,'conveyor_alignment_verified')
        self.emit('physical_alignment_completed',measurement=observe(),object_reset=False,robot_policy_override=False)
