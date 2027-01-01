"""Renders a conveyor run to Media/conveyor.gif, at four times real speed.
    
    python -m scripts.make_conveyor_gif
    python -m scripts.make_conveyor_gif --boxes 24 --seed 0
"""
import argparse
from pathlib import Path
from pickplace import config as cfg
from pickplace import conveyor
from pickplace import pallet
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.stream import StreamSorter
from scripts import make_gif

SPEED = 4
make_gif.EVERY = cfg.SIM_HZ * SPEED // make_gif.FPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scene = conveyor.ConveyorScene(gui=False, seed=args.seed, total=args.boxes)
    pallet.draw_marker()
    grabber = make_gif.FrameGrabber()
    # Pulled back towards +y so the incoming boxes are in shot
    grabber.cam = Camera(eye=(1.5, -0.65, 0.9), target=(0.35, 0.15, 0.1),
                         up=(0, 0, 1))
    arm = Arm(scene)
    arm.recorder = grabber
    sorter = StreamSorter(arm, Camera(), pallet.make_slots("sort_layers"))

    # Remember where the last box finished, to cut the 40 s idle wait at the end
    last = 0
    verify = sorter._verify

    def verify_and_note():
        nonlocal last
        verify()
        last = len(grabber.frames)

    sorter._verify = verify_and_note
    print(dict(sorter.run()))
    scene.close()

    frames = grabber.frames[:last + make_gif.FPS] if last else grabber.frames
    out = Path("Media") / "conveyor.gif"
    out.parent.mkdir(exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:],
                   duration=1000 // make_gif.FPS, loop=0, optimize=True)
    print(f"{out}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()