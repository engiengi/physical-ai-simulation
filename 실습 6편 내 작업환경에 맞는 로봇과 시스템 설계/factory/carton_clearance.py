"""Physical rail clearance for a carton whose yaw is not constrained."""
from math import hypot


def rail_half_extent(size_xy, rail_thickness, clearance=.03):
    return (hypot(*size_xy) + clearance + rail_thickness) / 2


def downstream_stop_x(target_x, size_xy, stop_thickness=.02, clearance=.03):
    return target_x + hypot(*size_xy) / 2 + stop_thickness / 2 + clearance
