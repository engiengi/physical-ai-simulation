"""Measured RL cruise speed on the factory patrol route, with unretimed RGB evidence."""
import argparse,json,sys,time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--output',required=True)
p.add_argument('--seconds',type=float,default=30.)
p.add_argument('--speed',type=float,default=1.6)
p.add_argument('--gui',action='store_true')
a=p.parse_args();sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from factory.evidence import Evidence,FrameRecorder
e=Evidence(a.output,'actual Go2 RL speed on factory patrol route')
from isaacsim import SimulationApp
app=SimulationApp({'headless':not a.gui,'renderer':'RaytracedLighting','anti_aliasing':0})
try:
    import numpy as np,omni.usd,carb
    from isaacsim.core.api import World
    from isaacsim.core.prims import SingleArticulation
    from isaacsim.core.utils.stage import open_stage
    from isaacsim.core.utils.viewports import set_camera_view
    from isaacsim.sensors.camera import Camera
    from factory.go2_controller import Go2Patrol
    open_stage('/factory/scenes/factory_v2.usda');stage=omni.usd.get_context().get_stage()
    for name in ['G1','InspectionFranka','LoadingFranka','ShippingAMR']:
        stage.RemovePrim('/World/Robots/'+name)
    carb.settings.get_settings().set_int('/persistent/physics/numThreads',4)
    world=World(stage_units_in_meters=1,physics_dt=.005,rendering_dt=.005)
    world.get_physics_context().enable_fabric(True)
    robot=world.scene.add(SingleArticulation('/World/Robots/Go2/Model',name='go2'))
    camera=Camera('/World/SpeedCamera',resolution=(960,540))
    world.reset();camera.initialize();camera.set_clipping_range(.01,100.)
    camera.set_focal_length(2.4);camera.set_horizontal_aperture(3.6)
    set_camera_view(np.array([8,-1,4]),np.array([4.5,1.8,.3]),camera_prim_path=camera.prim_path)
    if a.gui:set_camera_view(np.array([8,-1,4]),np.array([4.5,1.8,.3]))
    policy=Go2Patrol(robot,e.event,cruise_speed=a.speed)
    for _ in range(12):world.render()
    recorder=FrameRecorder();samples=[];frame=0;started=time.perf_counter()
    for tick in range(round(a.seconds/.005)):
        policy.update();world.step(render=tick%5==4)
        if tick%5==4:
            recorder.save(camera,Path(a.output)/'frames'/f'{frame:06d}.png');frame+=1
        if tick%20==19:
            row={'simulation_time_s':world.current_time,'loop_wall_s':time.perf_counter()-started,
                 'position':robot.get_world_pose()[0].tolist(),
                 'velocity':robot.get_linear_velocity().tolist(),'command':policy.command.tolist(),
                 'waypoint':policy.waypoint}
            samples.append(row);e.event('speed_sample',**row)
        if policy.fallen:break
    recorder.flush();wall=time.perf_counter()-started
    # Independently measure displacement over a 0.5 s window, not the command.
    windows=[]
    for i in range(5,len(samples)):
        segment=samples[i-5:i+1];first,last=segment[0],segment[-1]
        dt=last['simulation_time_s']-first['simulation_time_s']
        distance=float(np.linalg.norm(np.array(last['position'][:2])-first['position'][:2]))
        cruise=all(s['command'][0]>=a.speed-.05 and abs(s['command'][2])<.25 for s in segment)
        # Explicit one-second startup allowance; preserve all raw windows so
        # launch acceleration cannot disappear from the evidence.
        steady_cruise=cruise and first['simulation_time_s']>=1.
        windows.append({'end_sim_s':last['simulation_time_s'],'duration_sim_s':dt,
                        'displacement_m':distance,'measured_m_s':distance/dt,'cruise':cruise,'steady_cruise':steady_cruise,
                        'wall_m_s':distance/(last['loop_wall_s']-first['loop_wall_s'])})
    cruise=[r['measured_m_s'] for r in windows if r['steady_cruise']]
    result={'command_m_s':a.speed,'required_m_s':1.3,'measurement':'0.5 s actual root XY displacement / physics time',
            'cruise_windows':len(cruise),'cruise_median_m_s':float(np.median(cruise)) if cruise else None,
            'cruise_min_m_s':min(cruise) if cruise else None,
            'cruise_p10_m_s':float(np.percentile(cruise,10)) if cruise else None,
            'cruise_max_m_s':max(cruise) if cruise else None,
            'waypoints':policy.waypoint,'fallen':policy.fallen,'loop_wall_s':wall,
            'simulation_s':world.current_time,'real_time_factor':world.current_time/wall,
            'startup_allowance_s':1.,'turns_deliberately_slower':True,'localization':'simulator pose; not SLAM',
            'joint_control':'unchanged official RL weights -> joint targets -> PD torques'}
    passed=bool(len(cruise)>=5 and min(cruise)>=1.3 and policy.waypoint>=4 and not policy.fallen)
    (Path(a.output)/'speed_measurements.json').write_text(json.dumps({'summary':result,'windows':windows,'samples':samples},indent=2))
    e.finish('succeeded' if passed else 'failed',**result,video_frames=frame,video_fps=40)
except Exception as exc:
    if 'recorder' in locals():recorder.flush()
    e.finish('failed',error=repr(exc));raise
finally:
    if 'recorder' in locals():recorder.close()
    app.close()
