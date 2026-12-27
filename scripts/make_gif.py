"""Renders one episode to Media/demo.gif, at twice real speed.

    python -m scripts.make_gif                        # crowded layout, shows push-aside
    python -m scripts.make_gif --goal sort --normal   # a random layout instead
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from pickplace import config as cfg
from pickplace import pallet
from pickplace.agent import Agent
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.scoring import crowd
from pickplace.scene import Scene

FPS = 10
SPEED = 2
EVERY = cfg.SIM_HZ * SPEED // FPS       # simulation steps between frames
SIZE = (480, 360)


class FrameGrabber:
    """Plugs into the arm's recorder hook and keeps a picture every few steps."""

    def __init__(self):
        self.cam = Camera(eye=(1.35, -0.75, 0.75), target=(0.35, 0.05, 0.15),
                          up=(0, 0, 1))
        self.frames = []

    def tick(self, arm):
        if arm.steps % EVERY == 0:
            rgb = self.cam.capture()[0]
            image = Image.fromarray(np.ascontiguousarray(rgb))
            self.frames.append(image.resize(SIZE, Image.LANCZOS))

    def mark(self, label, t):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--goal", choices=pallet.GOALS, default="grid")
    ap.add_argument("--normal", action="store_true", help="not crowded")
    args = ap.parse_args()

    scene = Scene(gui=False, seed=args.seed)
    pallet.draw_marker()
    if not args.normal:
        crowd(scene, np.random.default_rng(args.seed))
    grabber = FrameGrabber()
    arm = Arm(scene)
    arm.recorder = grabber
    Agent(arm, Camera(), pallet.make_slots(args.goal)).run()
    scene.close()

    out = Path("Media") / "demo.gif"
    out.parent.mkdir(exist_ok=True)
    first, *rest = grabber.frames
    first.save(out, save_all=True, append_images=rest,
               duration=1000 // FPS, loop=0, optimize=True)
    print(f"{out}: {len(grabber.frames)} frames, "
          f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
