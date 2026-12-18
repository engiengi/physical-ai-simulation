"""Send one Nav2 goal and log measured AMCL/odom and actual action result."""
import argparse,json,time
from pathlib import Path
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from nav2_msgs.action import NavigateToPose
from lifecycle_msgs.srv import GetState
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--x',type=float,default=-6.0);p.add_argument('--y',type=float,default=-4.0)
p.add_argument('--scan-topic',default='/scan')
a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
rclpy.init();node=rclpy.create_node('factory_shipping_evaluation')
log=(out/'nav_events.jsonl').open('w',buffering=1);counts={'scan':0,'odom':0,'amcl':0}
def receive(kind,msg):
    counts[kind]+=1
    if kind!='scan':
        pos=msg.pose.pose.position
        log.write(json.dumps({'kind':kind,'time':time.time(),'position':[pos.x,pos.y,pos.z]})+'\n')
subs=[node.create_subscription(cls,topic,lambda m,k=key:receive(k,m),qos_profile_sensor_data) for cls,topic,key in
      [(LaserScan,a.scan_topic,'scan'),(Odometry,'/chassis/odom','odom'),(PoseWithCovarianceStamped,'/amcl_pose','amcl')]]
client=ActionClient(node,NavigateToPose,'navigate_to_pose')
try:
    if not client.wait_for_server(timeout_sec=120):raise TimeoutError('Nav2 action server unavailable')
    lifecycle=node.create_client(GetState,'/bt_navigator/get_state')
    deadline=time.monotonic()+90
    active=False
    while time.monotonic()<deadline:
        if lifecycle.wait_for_service(timeout_sec=1):
            state=lifecycle.call_async(GetState.Request())
            rclpy.spin_until_future_complete(node,state,timeout_sec=2)
            if state.done() and state.result() and state.result().current_state.id==3:
                active=True;break
        rclpy.spin_once(node,timeout_sec=.2)
    if not active:raise TimeoutError('Nav2 action server exists but lifecycle never became active')
    goal=NavigateToPose.Goal();goal.pose.header.frame_id='map';goal.pose.header.stamp=node.get_clock().now().to_msg()
    goal.pose.pose.position.x=a.x;goal.pose.pose.position.y=a.y;goal.pose.pose.orientation.w=1.
    start=time.monotonic();future=client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node,future,timeout_sec=15)
    handle=future.result()
    if handle is None or not handle.accepted:raise RuntimeError('Goal rejected or timed out')
    result=handle.get_result_async();rclpy.spin_until_future_complete(node,result,timeout_sec=150)
    if not result.done():
        cancel=handle.cancel_goal_async();rclpy.spin_until_future_complete(node,cancel,timeout_sec=5)
        raise TimeoutError('Navigation exceeded 150 wall seconds; cancellation requested')
    status=result.result().status
    summary={'status':'succeeded' if status==4 else 'failed','action_status':status,'wall_s':time.monotonic()-start,
             'goal_xy':[a.x,a.y],'observations':counts,'prebuilt_map':True,'slam_executed':False}
except Exception as exc:summary={'status':'failed','error':repr(exc),'observations':counts}
finally:
    (out/'navigation_summary.json').write_text(json.dumps(summary,indent=2));print(summary)
    log.close();node.destroy_node();rclpy.shutdown()
raise SystemExit(0 if summary['status']=='succeeded' else 1)
