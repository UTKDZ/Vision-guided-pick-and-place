"""Pallet slots, the goals that use them, and camera-based verification."""
from dataclasses import dataclass

import cv2
import numpy as np
import pybullet as p

from pickplace import config as cfg

# The pallet is outside the pick zone (y < 0.01) but still inside the camera view.
# Boxes lie with their long side along x, so the fingers open along y.
ROW_X = (0.46, 0.55)
COL_Y = (-0.17, -0.10, -0.03)
SLOT_YAW = 0.0
BOX_HEIGHT = 2 * cfg.BOX_HALF[2]
GOALS = ("grid", "sort", "layers")


@dataclass
class Slot:
    xy: np.ndarray
    layer: int = 0
    color: str = None    # None means any colour

    @property
    def centre_z(self):
        return cfg.BOX_HALF[2] + self.layer * BOX_HEIGHT

    @property
    def top_z(self):
        return self.centre_z + cfg.BOX_HALF[2]


def make_slots(goal):
    """Slots in filling order."""
    if goal == "grid":      # 2 x 3, one layer
        return [Slot(np.array([x, y])) for y in COL_Y for x in ROW_X]
    if goal == "sort":      # one column per colour
        return [Slot(np.array([x, y]), color=c)
                for c, y in zip(cfg.BOX_COLORS, COL_Y) for x in ROW_X]
    if goal == "layers":    # two layers of three
        return [Slot(np.array([0.50, y]), layer=k)
                for k in (0, 1) for y in COL_Y]
    if goal == "sort_layers":    # color columns, two layers of three
        return [Slot(np.array([x, y]), layer=k, color=c)
                for k in (0, 1) 
                for c, y in zip(cfg.BOX_COLORS, COL_Y) for x in ROW_X]
    raise ValueError(f"unknown goal: {goal}")


def draw_marker():
    """Flat grey plate under the slots. Visual only, so nothing collides with it."""
    half = [0.085, 0.095, 0.0005]
    centre = [float(np.mean(ROW_X)), COL_Y[1], 0.0005]
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                              rgbaColor=(0.45, 0.45, 0.45, 1))
    p.createMultiBody(0, -1, vis, centre)


def verify(rgb, cloud, slot):
    """Looks at one slot. Returns "ok", "misaligned" or "empty"."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    d = cloud[..., :2] - slot.xy
    seen = ((hsv[..., 1] > 100) & (hsv[..., 2] > 40) &
            (np.abs(cloud[..., 2] - slot.top_z) < 0.005) &
            (np.abs(d[..., 0]) < 0.04) & (np.abs(d[..., 1]) < 0.03))
    count = int(seen.sum())
    if count < 200:
        return "empty"
    pts = cloud[seen][:, :2]
    centre = pts.mean(axis=0)
    vals, vecs = np.linalg.eigh(np.cov((pts - centre).T))
    axis = vecs[:, np.argmax(vals)]
    yaw = np.arctan2(axis[1], axis[0])
    tilt = abs((yaw - SLOT_YAW + np.pi / 2) % np.pi - np.pi / 2)
    if count < 900 or np.linalg.norm(centre - slot.xy) > 0.015 or tilt > np.radians(10):
        return "misaligned"
    return "ok"
