"""One box per seed off the moving belt, onto the first pallet slot.

    python -m scripts.run_conveyor --seeds 20
    python -m scripts.run_conveyor --gui --seeds 1
"""
import argparse

from pickplace import pallet
from pickplace import skills
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.conveyor import ConveyorScene, detect_upstream, pick_moving


def run(seed, gui):
    scene = ConveyorScene(gui=gui, seed=seed)
    try:
        arm, cam = Arm(scene), Camera()
        if gui:
            pallet.draw_marker()
        slot = pallet.make_slots("grid")[0]

        arm.home()
        rgb, depth, _ = cam.capture()
        t_seen = arm.now()
        cloud = cam.point_cloud(depth)
        dets = detect_upstream(rgb, cloud)
        if len(dets) != 1:
            return f"saw {len(dets)} boxes"

        g, yaw, error = pick_moving(arm, dets[0], cloud, t_seen)
        if error:
            return error
        error = skills.place(arm, g, yaw, slot)
        if error:
            return error

        arm.home()
        rgb, depth, _ = cam.capture()
        return pallet.verify(rgb, cam.point_cloud(depth), slot)
    finally:
        scene.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()
    results = [run(s, args.gui) for s in range(args.seeds)]
    for s, r in enumerate(results):
        print(f"seed {s}: {r}")
    print(f"{results.count('ok')}/{len(results)} ok")
