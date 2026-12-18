"""Explicit surveyed warehouse world <-> recorded SLAM map coordinates."""
import math


def world_to_map(xy,calibration):
    if not calibration:return list(xy[:2])
    dx,dy=calibration['map_to_world_translation_m'];yaw=calibration['map_to_world_yaw_rad']
    x,y=xy[0]-dx,xy[1]-dy;c,s=math.cos(yaw),math.sin(yaw)
    return [c*x+s*y,-s*x+c*y]
