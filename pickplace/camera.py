"""Simulated RGB-D camera and depth-to-world-point-cloud conversion."""
import numpy as np
import pybullet as p
from pickplace import config as cfg


class Camera:
    def __init__(self, eye=cfg.CAM_EYE, target=cfg.CAM_TARGET, up=cfg.CAM_UP):
        self.w, self.h = cfg.CAM_WIDTH, cfg.CAM_HEIGHT
        self.near, self.far = cfg.CAM_NEAR, cfg.CAM_FAR
        self.view = p.computeViewMatrix(eye, target, up)
        self.proj = p.computeProjectionMatrixFOV(
            cfg.CAM_FOV_Y, self.w / self.h, self.near, self.far)
        # Intrinsics (square pixels)
        self.fy = self.h / (2 * np.tan(np.radians(cfg.CAM_FOV_Y) / 2))
        self.fx = self.fy
        self.cx, self.cy = self.w / 2, self.h / 2
        # PyBullet matrices are column-major, OpenGL convention
        self.T_world_cam = np.linalg.inv(np.array(self.view).reshape(4, 4, order="F"))

    def capture(self):
        """Returns rgb (H,W,3 uint8), depth in metres (H,W), body-id mask (H,W)."""
        _, _, rgba, zbuf, seg = p.getCameraImage(
            self.w, self.h, self.view, self.proj,
            renderer=p.ER_TINY_RENDERER)
        rgb = np.reshape(rgba, (self.h, self.w, 4))[:, :, :3].astype(np.uint8)
        zbuf = np.reshape(zbuf, (self.h, self.w))
        # The z-buffer is non-linear; convert it to metric depth
        depth = self.far * self.near / (self.far - (self.far - self.near) * zbuf)
        seg = np.reshape(seg, (self.h, self.w)).astype(np.int32)
        return rgb, depth.astype(np.float32), seg

    def point_cloud(self, depth):
        """(H,W,3) array: the world coordinates of every pixel."""
        u, v = np.meshgrid(np.arange(self.w) + 0.5, np.arange(self.h) + 0.5)
        x = (u - self.cx) * depth / self.fx
        y = (v - self.cy) * depth / self.fy
        # OpenGL camera frame: x right, y up, looking along -z
        pts = np.stack([x, -y, -depth, np.ones_like(depth)], axis=-1)
        return (pts @ self.T_world_cam.T)[..., :3]
