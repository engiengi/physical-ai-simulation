"""Official RTX 2D LiDAR writer + ROS odometry/velocity bridge for iw.hub.

Default odometry integrates measured wheel joint encoders. AMCL consumes the actual
RTX scan and the official warehouse map. Physics is driven only through wheel joints.
"""
import math,json
from pathlib import Path
import numpy as np
import omni.kit.commands
import omni.replicator.core as rep
from pxr import Gf
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.types import ArticulationAction
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Twist, TwistStamped, TransformStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry, OccupancyGrid, Path as NavPath
from nav2_msgs.action import NavigateToPose
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Empty
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from collections import deque


class AMRROS:
    def __init__(self,robot,emit,map_provenance=None,survey=False,calibration=None,odometry="wheel",initial_xy_yaw=(3.05,-3.4,0.),spin_budget=64,lidar_height=.48):
        if not .2<=lidar_height<=.8:raise ValueError('LiDAR height must be 0.2..0.8 m')
        self.lidar_height=float(lidar_height)
        self.spin_budget=spin_budget
        self.robot=robot;self.emit=emit;self.enabled=False;self.cmd=np.zeros(2);self.last_command=-1.;self.sim_time=0.
        self.external_command=None;self.external_command_stamp=-1.;self.external_command_source=None;self.latest_scan=None
        self.counts={'scan':0,'amcl':0,'cmd_vel':0};self.latest_amcl=None;self.goal=None;self.result=None;self.last_scan=-1.
        self.amcl_detail=None;self.telemetry_at=-1.;self.map_saved=False
        self.map_provenance=map_provenance;self.survey_map=None;self.survey_updates=0
        self.calibration=calibration
        from factory.wheel_odometry import WheelOdometry
        self.odometry_source=odometry
        self.encoder=WheelOdometry(initial_xy_yaw)
        self.output=Path(getattr(getattr(emit,'__self__',None),'output','outputs'))
        self.wheels=np.array([robot.get_dof_index(n) for n in ['left_wheel_joint','right_wheel_joint']])
        rclpy.init();self.node=rclpy.create_node('factory_iwhub_bridge')
        self.encoder_history=deque(maxlen=200);self.pose_failure_reason=None
        self.nomotion_client=self.node.create_client(Empty,'/request_nomotion_update')
        self.nomotion_future=None;self.nomotion_requested_at=-10.
        self.clock=self.node.create_publisher(Clock,'/clock',10)
        self.odom=self.node.create_publisher(Odometry,'/chassis/odom',10)
        self.tf=TransformBroadcaster(self.node);self.static=StaticTransformBroadcaster(self.node)
        self.node.create_subscription(Twist,'/cmd_vel',self.velocity,10)
        self.node.create_subscription(TwistStamped,'/cmd_vel_stamped',lambda m:self.velocity(m.twist),10)
        self.node.create_subscription(LaserScan,'/scan',self.scan,qos_profile_sensor_data)
        self.node.create_subscription(PoseWithCovarianceStamped,'/amcl_pose',self.amcl,qos_profile_sensor_data)
        self.node.create_subscription(OccupancyGrid,'/map',self.map_received,
            QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
        self.node.create_subscription(NavPath,'/plan',self.plan_received,10)
        if survey:
            self.node.create_subscription(OccupancyGrid,'/survey/map',self.survey_received,
                QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE))
        self.client=ActionClient(self.node,NavigateToPose,'navigate_to_pose')
        # World-space sensor avoids the source robot's centimetre scale. Its pose
        # follows measured chassis pose; no robot/object transform is commanded.
        _,sensor=omni.kit.commands.execute('IsaacSensorCreateRtxLidar',path='/World/AMRLidar',parent=None,
            config='Example_Rotary_2D',translation=(3.05,-3.4,.55),orientation=Gf.Quatd(1,0,0,0))
        self.sensor=SingleXFormPrim(str(sensor.GetPath()))
        self.render_product=rep.create.render_product(sensor.GetPath(),[1,1],name='FactoryLidar')
        self.writer=rep.writers.get('RtxLidarROS2PublishLaserScan')
        self.writer.initialize(topicName='scan',frameId='amr_lidar');self.writer.attach([self.render_product])
        tf=TransformStamped();tf.header.frame_id='base_link';tf.child_frame_id='amr_lidar'
        tf.transform.translation.x=.18;tf.transform.translation.z=self.lidar_height;tf.transform.rotation.w=1.
        self.static.sendTransform(tf)
        emit('amr_bridge_configuration',lidar='official Example_Rotary_2D RTX',odom_source=self.odometry_source,initial_odometry_pose=list(initial_xy_yaw),initialization='configured known dock; no online ground-truth correction',
             localization='Nav2 AMCL from actual scans',wheel_radius_m=.08,wheel_separation_m=.53)

    def count(self,key):self.counts[key]+=1
    def scan(self,msg):
        self.latest_scan=msg
        self.count('scan');self.last_scan=self.sim_time
        if self.counts['scan']%20==1:
            self.emit('amr_lidar_received',stamp_s=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
                      sim_time_s=self.sim_time,ranges=len(msg.ranges),finite_ranges=int(np.isfinite(msg.ranges).sum()))
    def amcl(self,msg):
        self.count('amcl');p=msg.pose.pose.position;self.latest_amcl=[p.x,p.y,p.z]
        q=msg.pose.pose.orientation
        self.amcl_detail={'position':self.latest_amcl,'quaternion_xyzw':[q.x,q.y,q.z,q.w],
            'stamp_s':msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
            'covariance_xy_yaw':[msg.pose.covariance[i] for i in [0,7,35]]}
        self.emit('amr_localization',**self.amcl_detail)

    def map_received(self,msg):
        if self.map_saved:return
        from PIL import Image
        folder=self.output/'navigation';folder.mkdir(parents=True,exist_ok=True)
        grid=np.asarray(msg.data,dtype=np.int16).reshape(msg.info.height,msg.info.width)
        pixels=np.where(grid<0,205,np.rint(254*(1-np.clip(grid,0,100)/100))).astype(np.uint8)
        image=folder/'received_map.png';Image.fromarray(np.flipud(pixels)).save(image)
        np.save(folder/'received_occupancy.npy',grid)
        display=folder/'received_map_display.png'
        # Presentation palette only. Preserve raw occupancy and navigation encoding.
        Image.fromarray(np.flipud(np.where(grid<0,255,np.where(grid>50,0,185)).astype(np.uint8))).save(display)
        o=msg.info.origin
        row={'image':str(image),'resolution':msg.info.resolution,'width':msg.info.width,'height':msg.info.height,
             'origin':[o.position.x,o.position.y,o.position.z],
             'origin_quaternion_xyzw':[o.orientation.x,o.orientation.y,o.orientation.z,o.orientation.w],
             'frame':msg.header.frame_id,'source':'actual ROS /map occupancy grid',
             'acquisition':'Isaac Sim USD collision occupancy map; 0.05 m cells; NOT SLAM',
             'builder':'experiments/build_factory_map.py','localization':'actual RTX scan -> AMCL',
             'odometry':self.odometry_source}
        row.update(display_image=str(display),raw_occupancy=str(folder/'received_occupancy.npy'),
                   display_legend={'observed_free':185,'occupied':0,'unknown':255})
        row['world_map_calibration']=self.calibration
        if self.map_provenance:
            row.update(acquisition=self.map_provenance['acquisition'],builder=self.map_provenance.get('builder'),
                       prior_mapping_run=self.map_provenance)
        (folder/'received_map.json').write_text(json.dumps(row,indent=2));self.map_saved=True
        self.emit('amr_map_received',**row)

    def survey_received(self,msg):
        self.survey_map=msg;self.survey_updates+=1
        grid=np.asarray(msg.data,dtype=np.int16)
        self.emit('slam_map_update',simulation_time_s=self.sim_time,width=msg.info.width,height=msg.info.height,
                  known_cells=int((grid>=0).sum()),occupied_cells=int((grid>50).sum()),update=self.survey_updates)
        from PIL import Image
        folder=self.output/'survey/updates';folder.mkdir(parents=True,exist_ok=True)
        image=folder/f'{self.survey_updates:05d}.png'
        Image.fromarray(np.flipud(np.where(grid<0,255,np.where(grid>50,0,185)).astype(np.uint8).reshape(msg.info.height,msg.info.width))).save(image)
        self.emit('slam_map_received',image=str(image),display_image=str(image),resolution=msg.info.resolution,
                  width=msg.info.width,height=msg.info.height,origin=[msg.info.origin.position.x,msg.info.origin.position.y,0.],
                  acquisition='Live RTX LiDAR + slam_toolbox mapping during a separately CAD-guided survey',mapping_now=True)

    def save_survey(self):
        if self.survey_map is None:raise RuntimeError('SLAM produced no map')
        import hashlib
        from PIL import Image
        msg=self.survey_map;folder=self.output/'survey';folder.mkdir(parents=True,exist_ok=True)
        grid=np.asarray(msg.data,dtype=np.int16).reshape(msg.info.height,msg.info.width)
        np.save(folder/'occupancy.npy',grid)
        Image.fromarray(np.flipud(np.where(grid<0,205,np.where(grid>50,0,254)).astype(np.uint8))).save(folder/'warehouse_slam.png')
        Image.fromarray(np.flipud(np.where(grid<0,255,np.where(grid>50,0,185)).astype(np.uint8))).save(folder/'warehouse_slam_display.png')
        origin=msg.info.origin.position;r=msg.info.resolution
        (folder/'warehouse_slam.yaml').write_text(f'image: warehouse_slam.png\nresolution: {r}\norigin: [{origin.x}, {origin.y}, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
        row={'acquisition':'Previous physical warehouse loop: RTX LiDAR + slam_toolbox; saved before this navigation run',
             'builder':'slam_toolbox online_async', 'map':str(folder/'warehouse_slam.yaml'),
             'mapping_output':str(self.output),'known_cells':int((grid>=0).sum()),'occupied_cells':int((grid>50).sum()),
             'map_updates':self.survey_updates,'resolution':r,'origin':[origin.x,origin.y,0.],
             'survey_navigation':'Nav2 guided using a separate USD prior; mapper received scan + '+self.odometry_source+' odometry',
             'autonomous_frontier_exploration':False,'odometry':self.odometry_source,
             'loop_completed':False}
        row['image_sha256']=hashlib.sha256((folder/'warehouse_slam.png').read_bytes()).hexdigest()
        (folder/'provenance.json').write_text(json.dumps(row,indent=2));return row

    def plan_received(self,msg):
        self.emit('amr_global_plan',frame_id=msg.header.frame_id,
            stamp_s=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9,
            xy=[[p.pose.position.x,p.pose.position.y] for p in msg.poses])
    def velocity(self,msg):
        self.count('cmd_vel');self.cmd=np.array([msg.linear.x,msg.angular.z]);self.last_command=self.sim_time

    def visual_docking_command(self,command,t,source='QR RGB/PnP'):
        if self.enabled:raise RuntimeError('Disable/cancel Nav2 before enabling visual docking')
        value=np.asarray(command,dtype=float)
        if value.shape!=(2,) or not np.isfinite(value).all() or abs(value[0])>.15 or abs(value[1])>.4:
            raise ValueError('Visual docking velocity outside low-speed envelope')
        self.external_command=value;self.external_command_stamp=t;self.external_command_source=source

    def update(self,t,dt):
        self.sim_time=t
        for _ in range(self.spin_budget):rclpy.spin_once(self.node,timeout_sec=0)
        if self.nomotion_future is not None and self.nomotion_future.done():
            error=self.nomotion_future.exception()
            self.emit('amr_nomotion_update_response',simulation_time_s=t,accepted=error is None,error=None if error is None else repr(error))
            self.nomotion_future=None
        # AMCL normally waits for motion before incorporating a scan. During
        # long loading waits request a real scan update; do not fabricate a
        # newer pose stamp or reset localization from simulator truth.
        amcl_age=float('inf') if self.amcl_detail is None else t-self.amcl_detail['stamp_s']
        if (amcl_age>1.5 and np.linalg.norm(self.encoder.velocity)<.05 and
                t-self.last_scan<.6 and t-self.nomotion_requested_at>=1. and
                self.nomotion_future is None and self.nomotion_client.service_is_ready()):
            self.nomotion_future=self.nomotion_client.call_async(Empty.Request())
            self.nomotion_requested_at=t
            self.emit('amr_nomotion_update_requested',simulation_time_s=t,amcl_age_s=amcl_age,
                      source='Nav2 request_nomotion_update; real next laser scan',ground_truth_reset=False)
        clock=Clock();clock.clock.sec=int(t);clock.clock.nanosec=int((t-int(t))*1e9);self.clock.publish(clock)
        pos,q=self.robot.get_world_pose();w,x,y,z=map(float,q)
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        v=self.robot.get_linear_velocity();omega=self.robot.get_angular_velocity()
        odom=Odometry();odom.header.stamp=clock.clock;odom.header.frame_id='odom';odom.child_frame_id='base_link'
        encoders=self.robot.get_joint_positions()[self.wheels]
        estimated,velocity=self.encoder.update(encoders,t)
        self.encoder_history.append((t,estimated.copy()))
        if self.odometry_source=='simulator':
            estimated=np.array([pos[0],pos[1],yaw]);velocity=np.array([math.cos(yaw)*v[0]+math.sin(yaw)*v[1],omega[2]])
        odom.pose.pose.position.x=float(estimated[0]);odom.pose.pose.position.y=float(estimated[1])
        odom.pose.pose.orientation.w=math.cos(estimated[2]/2);odom.pose.pose.orientation.z=math.sin(estimated[2]/2)
        odom.twist.twist.linear.x=float(velocity[0]);odom.twist.twist.angular.z=float(velocity[1])
        for index,value in zip([0,7,14,21,28,35],[.0025,.0025,1e3,1e3,1e3,.01]):odom.pose.covariance[index]=value
        for index,value in zip([0,7,14,21,28,35],[.01,.01,1e3,1e3,1e3,.02]):odom.twist.covariance[index]=value
        self.odom.publish(odom)
        tf=TransformStamped();tf.header=odom.header;tf.child_frame_id='base_link'
        tf.transform.translation.x=float(estimated[0]);tf.transform.translation.y=float(estimated[1]);tf.transform.rotation=odom.pose.pose.orientation
        self.tf.sendTransform(tf)
        self.sensor.set_world_pose(pos+np.array([.18*math.cos(yaw),.18*math.sin(yaw),self.lidar_height]),q)
        cmd=self.cmd if self.enabled and t-self.last_command<.5 else np.zeros(2)
        if not self.enabled and self.external_command is not None and 0<=t-self.external_command_stamp<.15:
            cmd=self.external_command
        speeds=np.array([cmd[0]-.53*.5*cmd[1],cmd[0]+.53*.5*cmd[1]])/.08
        self.robot.apply_action(ArticulationAction(joint_velocities=speeds,joint_indices=self.wheels))
        if t-self.telemetry_at>=.2:
            self.telemetry_at=t
            self.emit('amr_navigation',simulation_time_s=t,ground_truth_position=pos.tolist(),
                ground_truth_yaw=yaw,amcl=self.amcl_detail,
                odometry_source=self.odometry_source,encoder_positions_rad=encoders.tolist(),
                odometry_xy_yaw=estimated.tolist(),odometry_v_w=velocity.tolist(),
                supervisor_position_source='AMCL stamped pose plus measured encoder SE2 delta',
                supervisor_xy=None if self.estimated_world_xy() is None else self.estimated_world_xy().tolist(),
                amcl_age_s=None if self.amcl_detail is None else t-self.amcl_detail['stamp_s'],
                command_v_w=cmd.tolist(),command_source=self.external_command_source if not self.enabled and np.any(cmd) else 'Nav2' if self.enabled else 'hold',
                wheel_velocity_rad_s=speeds.tolist(),scan_count=self.counts['scan'],
                scan_age_s=t-self.last_scan,enabled=self.enabled)

    def estimated_world_xy(self):
        # AMCL pose is stamped at its laser observation. Propagate it to the
        # current encoder time with a measured SE(2) delta, not a command or
        # simulator pose. Nav2 still consumes the original AMCL TF normally.
        if self.amcl_detail is None or self.sim_time-self.last_scan>.6:
            self.pose_failure_reason='AMCL absent or LiDAR stale';return None
        stamp=self.amcl_detail['stamp_s'];history=list(self.encoder_history)
        if not history or stamp<history[0][0]-.05 or stamp>history[-1][0]+.05:
            self.pose_failure_reason='No encoder history for AMCL observation';return None
        if self.sim_time-stamp>3. and np.linalg.norm(self.encoder.velocity)>.05:
            self.pose_failure_reason='AMCL correction stale while moving';return None
        times=np.array([t for t,p in history]);poses=np.array([p for t,p in history])
        anchor=np.array([np.interp(stamp,times,poses[:,i]) for i in [0,1]]+
                        [np.interp(stamp,times,np.unwrap(poses[:,2]))])
        angle=anchor[2];c,s=math.cos(angle),math.sin(angle)
        delta=np.array([[c,s],[-s,c]])@(self.encoder.pose[:2]-anchor[:2])
        x,y,z,w=self.amcl_detail['quaternion_xyzw'];yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        c,s=math.cos(yaw),math.sin(yaw)
        map_xy=np.array(self.amcl_detail['position'][:2])+np.array([[c,-s],[s,c]])@delta
        angle=(self.calibration or {}).get('map_to_world_yaw_rad',0.);c,s=math.cos(angle),math.sin(angle)
        self.pose_failure_reason=None
        return np.array([[c,-s],[s,c]])@map_xy+np.array((self.calibration or {}).get('map_to_world_translation_m',[0.,0.]))

    def send_goal(self,x,y,yaw=0.):
        if not self.client.server_is_ready():return False
        self.external_command=None;self.external_command_source=None
        from factory.map_frames import world_to_map
        world_xy=[x,y];world_yaw=yaw;x,y=world_to_map(world_xy,self.calibration)
        if self.calibration:yaw-=self.calibration['map_to_world_yaw_rad']
        goal=NavigateToPose.Goal();goal.pose.header.frame_id='map'
        goal.pose.pose.position.x=float(x);goal.pose.pose.position.y=float(y)
        goal.pose.pose.orientation.w=math.cos(yaw/2);goal.pose.pose.orientation.z=math.sin(yaw/2)
        self.goal=self.client.send_goal_async(goal);self.result=None;self.enabled=True
        self.emit('nav2_goal_sent',xy=[x,y],yaw=yaw,world_xy=world_xy,world_yaw=world_yaw,
                  cargo_gate_already_verified=True,calibrated_map_frame=bool(self.calibration))
        return True

    def status(self):
        if self.goal and self.goal.done() and self.result is None:
            handle=self.goal.result()
            if not handle.accepted:return 'rejected'
            self.result=handle.get_result_async()
        if self.result and self.result.done():
            self.enabled=False
            return 'succeeded' if self.result.result().status==4 else 'failed'
        return 'running'

    def close(self):
        self.writer.detach();self.node.destroy_node();rclpy.shutdown()
