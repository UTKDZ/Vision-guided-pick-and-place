"""Find boxes from camera data only (no simulator ground truth)."""
from dataclasses import dataclass

import cv2
import numpy as np

from pickplace import config as cfg

# OpenCV hue runs 0-180. Red wraps around, so it has two ranges.
HSV_RANGES = {
    "red": [((0, 100, 40), (10, 255, 255)), ((170, 100, 40), (180, 255, 255))],
    "green": [((40, 100, 40), (85, 255, 255))],
    "blue": [((100, 100, 40), (135, 255, 255))],
}
MARGIN = 0.04        # how far outside the pick zone we still look
MIN_PIXELS = 200


@dataclass
class Detection:
    color: str
    xy: np.ndarray      # centre of the top face (world, m)
    top_z: float        # height of the top face (m)
    yaw: float          # direction of the long side, in [-pi/2, pi/2)
    mask: np.ndarray    # pixels belonging to this box


def workspace_mask(cloud):
    """Pixels inside the pick zone and above the table."""
    x, y, z = cloud[..., 0], cloud[..., 1], cloud[..., 2]
    return ((x > cfg.PICK_X[0] - MARGIN) & (x < cfg.PICK_X[1] + MARGIN) &
            (y > cfg.PICK_Y[0] - MARGIN) & (y < cfg.PICK_Y[1] + MARGIN) &
            (z > 0.01) & (z < 0.10))


def detect(rgb, cloud, roi=None):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    roi = workspace_mask(cloud) if roi is None else roi
    found = []
    for color, ranges in HSV_RANGES.items():
        m = np.zeros(roi.shape, np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m[~roi] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels = cv2.connectedComponents(m)
        for i in range(1, n):
            blob = labels == i
            if blob.sum() < MIN_PIXELS:
                continue
            pts = cloud[blob]
            top_z = np.percentile(pts[:, 2], 95)
            top = pts[pts[:, 2] > top_z - 0.004][:, :2]   # drop side faces
            centre = top.mean(axis=0)
            # PCA: the eigenvector with the largest eigenvalue is the long side
            vals, vecs = np.linalg.eigh(np.cov((top - centre).T))
            long_axis = vecs[:, np.argmax(vals)]
            yaw = np.arctan2(long_axis[1], long_axis[0])
            yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
            found.append(Detection(color, centre, float(top_z), float(yaw), blob))
    return found


def draw(rgb, detections, camera):
    """Annotated BGR image: outline, colour name and yaw of every detection."""
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for d in detections:
        contours, _ = cv2.findContours(d.mask.astype(np.uint8),
                                       cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 255), 2)
        v, u = np.nonzero(d.mask)
        cv2.putText(img, f"{d.color} {np.degrees(d.yaw):.0f}deg",
                    (int(u.min()), int(v.min()) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img
