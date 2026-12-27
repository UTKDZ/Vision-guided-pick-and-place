"""Top-down grasp planning with a simple finger collision check."""
from dataclasses import dataclass
import numpy as np
from pickplace import config as cfg

FINGER_INNER = 0.028   # region swept by each open finger, from the grasp centre
FINGER_OUTER = 0.058
FINGER_HALF_WIDTH = 0.015


@dataclass
class Grasp:
    pos: np.ndarray    # gripper target (x, y, z)
    yaw: float         # gripper rotation about the vertical axis


def plan(det, cloud):
    """Returns a Grasp, or None if a finger would hit something.

    With the gripper pointing down and rotated by the box yaw, the fingers
    close across the short side of the box.
    """
    z = max(det.top_z - cfg.BOX_HALF[2], 0.015)
    # Anything standing above the table counts, including boxes on the pallet
    height = cloud[..., 2]
    obstacles = cloud[(height > z - 0.01) & (height < 0.15) & ~det.mask]
    d = obstacles[:, :2] - det.xy
    closing = np.array([-np.sin(det.yaw), np.cos(det.yaw)])
    along = np.abs(d @ closing)
    across = np.abs(d @ np.array([np.cos(det.yaw), np.sin(det.yaw)]))
    hit = ((along > FINGER_INNER) & (along < FINGER_OUTER) &
           (across < FINGER_HALF_WIDTH))
    if hit.sum() > 10:
        return None
    return Grasp(np.array([det.xy[0], det.xy[1], z]), det.yaw)