"""Actual RTX LaserScan acquisition separated from the pose-free map estimator."""
import math
from pathlib import Path
import numpy as np
from collections import deque
from pxr import Gf
import omni.kit.commands
import omni.replicator.core as rep
from isaacsim.core.prims import SingleXFormPrim
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from tf2_ros import Buffer,TransformListener
from rclpy.time import Time


class Go2Localization:
    def __init__(self,robot,node,emit,output,map_yaml,initial_pose,calibration=None):
        self.robot=robot;self.emit=emit;self.output=Path(output);self.now=0.;self.count=0
        self.estimated=np.asarray(initial_pose,dtype=float);self.last_odom=-1.;self.last_amcl=-1.;self.good=False;self.twist=np.zeros(2)
        self.calibration=calibration or {};self.buffer=Buffer();self.listener=TransformListener(self.buffer,node)
        self.planner_scan=None;self.pending_scans=deque(maxlen=20)
        node.create_subscription(Odometry,'/go2/odom',self.odom,qos_profile_sensor_data)
        node.create_subscription(PoseWithCovarianceStamped,'/go2/amcl_pose',self.amcl,qos_profile_sensor_data)
        _,prim=omni.kit.commands.execute('IsaacSensorCreateRtxLidar',path='/World/Go2Lidar',parent=None,
                config='Example_Rotary_2D',translation=(initial_pose[0],initial_pose[1],.65),orientation=Gf.Quatd(math.cos(initial_pose[2]/2),0,0,math.sin(initial_pose[2]/2)))
        self.sensor=SingleXFormPrim(str(prim.GetPath()))
        self.render_product=rep.create.render_product(prim.GetPath(),[1,1],name='Go2LocalizationLidar')
        self.writer=rep.writers.get('RtxLidarROS2PublishLaserScan')
        self.writer.initialize(topicName='go2/scan_raw',frameId='go2_lidar');self.writer.attach([self.render_product])
        self.scan_publisher=node.create_publisher(LaserScan,'/go2/scan',qos_profile_sensor_data)
        node.create_subscription(LaserScan,'/go2/scan_raw',self.scan,qos_profile_sensor_data)
        emit('go2_localization_configuration',method='actual RTX LaserScan -> upstream RF2O -> Nav2 AMCL saved-map localization',
             map=str(map_yaml),initial_prior=initial_pose,ground_truth_used_for_estimation=False,
             sensor_mount='ideal stabilized planar LiDAR at body centre, 0.28m above body',
             stale_stop_s=.6,scope='navigation localization; original RL proprioceptive observation contract retained')

    def scan(self,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        if stamp<.5:return
        import copy
        filtered=copy.deepcopy(msg)
        filtered.ranges=[float(v) if np.isfinite(v) and .4<float(v)<30. else 0. for v in msg.ranges[::5]]
        filtered.intensities=[];filtered.angle_increment=msg.angle_increment*5
        filtered.angle_max=filtered.angle_min+(len(filtered.ranges)-1)*filtered.angle_increment
        filtered.time_increment=msg.time_increment*5
        self.scan_publisher.publish(filtered)
        self.pending_scans.append(filtered)
        self.count+=1
        if self.count%10==1:
            folder=self.output/'localization/go2_scans';folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(folder/f'{self.count:06d}.npz',ranges=np.asarray(msg.ranges),
                                angle_min=msg.angle_min,angle_increment=msg.angle_increment,stamp_s=stamp)

    def odom(self,msg):
        self.last_odom=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        self.twist[:]=[msg.twist.twist.linear.x,msg.twist.twist.angular.z]
        self.emit('go2_laser_odometry',stamp_s=self.last_odom,
                  position=[msg.pose.pose.position.x,msg.pose.pose.position.y],
                  quaternion_xyzw=[msg.pose.pose.orientation.x,msg.pose.pose.orientation.y,msg.pose.pose.orientation.z,msg.pose.pose.orientation.w])

    def amcl(self,msg):
        self.last_amcl=msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
        self.emit('go2_amcl',stamp_s=self.last_amcl,position=[msg.pose.pose.position.x,msg.pose.pose.position.y],
                  covariance_xy_yaw=[msg.pose.covariance[i] for i in [0,7,35]])

    def acquire(self,now):
        self.now=now
        # Sensor mounting follows actual physics, as all rendered sensors do.
        # This pose is never passed to ScanMapLocalizer or the path follower.
        pos,q=self.robot.get_world_pose();w,x,y,z=q
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        self.sensor.set_world_pose(pos+np.array([0.,0.,.28]),np.array([math.cos(yaw/2),0,0,math.sin(yaw/2)]))
        try:
            stamped=self.buffer.lookup_transform('map','go2_base_link',Time());tf=stamped.transform
            q=tf.rotation;yaw_est=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            angle=self.calibration.get('map_to_world_yaw_rad',0.);c,s=math.cos(angle),math.sin(angle)
            self.estimated[:2]=np.array([[c,-s],[s,c]])@np.array([tf.translation.x,tf.translation.y])+np.array(self.calibration.get('map_to_world_translation_m',[0.,0.]))
            self.estimated[2]=yaw_est+angle
            age=now-(stamped.header.stamp.sec+stamped.header.stamp.nanosec/1e9)
            if 0<age<.3:
                v,w=np.clip(self.twist,[-1.5,-1.5],[1.5,1.5]);heading=self.estimated[2]+w*age/2
                self.estimated[:2]+=v*age*np.array([math.cos(heading),math.sin(heading)])
                self.estimated[2]+=w*age
            self.good=True
        except Exception:
            self.good=False
        # Navigation obstacles are projected with the sensor-time TF estimate,
        # never the simulator pose used above to mount the rendered LiDAR.
        for scan in reversed(self.pending_scans):
            stamp=scan.header.stamp.sec+scan.header.stamp.nanosec/1e9
            if self.planner_scan and stamp<=self.planner_scan['stamp']:break
            if now-stamp>.6:continue
            try:
                tf=self.buffer.lookup_transform('map','go2_lidar',Time.from_msg(scan.header.stamp)).transform
            except Exception:continue
            q=tf.rotation;angle=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            ranges=np.asarray(scan.ranges);angles=scan.angle_min+np.arange(len(ranges))*scan.angle_increment+angle
            valid=np.isfinite(ranges)&(ranges>.4)&(ranges<6.)
            points=np.column_stack([tf.translation.x+ranges[valid]*np.cos(angles[valid]),tf.translation.y+ranges[valid]*np.sin(angles[valid])])
            a=self.calibration.get('map_to_world_yaw_rad',0.);c,s=math.cos(a),math.sin(a)
            points=points@np.array([[c,s],[-s,c]])+np.asarray(self.calibration.get('map_to_world_translation_m',[0.,0.]))
            self.planner_scan={'stamp':stamp,'points':points}
            break
        if self.count:
            estimate=self.estimated
            self.emit('go2_localization_evaluation',simulation_time_s=now,ground_truth_position=pos.tolist(),
                      estimated_xy_yaw=estimate.tolist(),position_error_m=float(np.linalg.norm(pos[:2]-estimate[:2])),
                      yaw_error_rad=float(abs((yaw-estimate[2]+np.pi)%(2*np.pi)-np.pi)),
                      used_for_control=False,valid=self.valid(),odom_age_s=now-self.last_odom,amcl_age_s=now-self.last_amcl)

    def pose(self):return self.estimated.copy()
    def valid(self):return self.good and self.last_amcl>=0 and 0<=self.now-self.last_odom<.6
