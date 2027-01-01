"""Sorts a stream of boxes off the belt into colour columns, two layers high.

    python -m scripts.run_conveyor --gui
    python -m scripts.run_conveyor --boxes 20 --speed 0.015 --seed 3
"""
import argparse

from pickplace import conveyor
from pickplace import pallet
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.stream import StreamSorter

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=int, default=15)
    ap.add_argument("--speed", type=float, default=conveyor.BELT_SPEED,
                    help="belt speed, m/s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()
    if args.speed <= 0:
        ap.error("--speed must be positive")

    conveyor.BELT_SPEED = args.speed    # used by the belt and the pick
    scene = conveyor.ConveyorScene(gui=args.gui, seed=args.seed, total=args.boxes)
    try:
        arm, cam = Arm(scene), Camera()
        if args.gui:
            pallet.draw_marker()
        sorter = StreamSorter(arm, cam, pallet.make_slots("sort_layers"),
                              speed=args.speed)
        counts = sorter.run()
        for name, n in counts.items():
            print(f"{name}: {n}")
        print(f"boxes generated: {scene.spawned}")
        print(f"placed per minute: {60 * counts['placed'] / arm.now():.1f}")
    finally:
        scene.close()