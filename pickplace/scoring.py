"""Layout and scoring helpers shared by the scripts. Uses ground truth."""
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace import pallet


def crowd(scene, rng):
    """Two boxes side by side, too close for the fingers, and four spread out."""
    yaw = rng.uniform(-0.6, 0.6)
    closing = np.array([-np.sin(yaw), np.cos(yaw)])
    centre = np.array([0.50, 0.20])
    poses = [(centre - 0.0275 * closing, yaw), (centre + 0.0275 * closing, yaw)]
    for xy in ((0.39, 0.09), (0.61, 0.09), (0.39, 0.31), (0.61, 0.31)):
        poses.append((np.array(xy), rng.uniform(-np.pi / 2, np.pi / 2)))
    for box, (xy, a) in zip(scene.boxes, poses):
        p.resetBasePositionAndOrientation(
            box["id"], [xy[0], xy[1], cfg.BOX_HALF[2] + 0.002],
            p.getQuaternionFromEuler([0, 0, a]))
    scene.step(cfg.SIM_HZ)


def score(scene, slots):
    """Ground truth. Returns one (xy_mm, yaw_deg) or None for each slot."""
    results = []
    for slot in slots:
        found = None
        for box in scene.boxes:
            pos, yaw = scene.box_pose(box["id"])
            xy_err = np.linalg.norm(pos[:2] - slot.xy)
            if (xy_err > 0.03 or abs(pos[2] - slot.centre_z) > 0.012
                    or slot.color not in (None, box["color"])):
                continue
            diff = (yaw - pallet.SLOT_YAW + np.pi / 2) % np.pi - np.pi / 2
            found = (xy_err * 1000, abs(np.degrees(diff)))
        results.append(found)
    return results


def box_rows(scene, moment):
    """Ground truth poses, for the log only."""
    rows = []
    for i, box in enumerate(scene.boxes):
        pos, yaw = scene.box_pose(box["id"])
        rows.append((moment, i, box["color"], float(pos[0]), float(pos[1]),
                     float(pos[2]), float(yaw)))
    return rows
