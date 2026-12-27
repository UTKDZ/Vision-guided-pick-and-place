"""Detect boxes with OpenCV, plan a grasp, pick with IK.

    python -m scripts.pick_test                      # 10 layouts x 6 boxes, headless
    python -m scripts.pick_test --gui --seeds 1      # watch one layout
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace import grasp
from pickplace import perception
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.scene import Scene

OUT = Path("outputs")
HOVER = 0.15
LIFT = 0.25


def match(scene, det):
    """Nearest true box. Used only to score results, never to control."""
    return min(scene.boxes,
               key=lambda b: np.linalg.norm(scene.box_pose(b["id"])[0][:2] - det.xy))


def pick(arm, g):
    """Runs the pick motion. Returns an error string, or None if it completed."""
    above = np.array([g.pos[0], g.pos[1], HOVER])
    # The gripper is symmetric, so yaw + 180 deg is the same grasp
    for yaw in (g.yaw, g.yaw + np.pi, g.yaw - np.pi):
        q_above = arm.ik(above, yaw)
        if q_above is not None and arm.ik(g.pos, yaw) is not None:
            break
    else:
        return "unreachable"
    arm.gripper(cfg.GRIPPER_OPEN)
    arm.move_joints(q_above)
    if not arm.move_line(above, g.pos, yaw):
        return "unreachable"
    arm.gripper(0.0)
    if not arm.move_line(g.pos, np.array([g.pos[0], g.pos[1], LIFT]), yaw):
        return "unreachable"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    scene = Scene(gui=args.gui, seed=0)
    cam = Camera()
    side = Camera(eye=(1.2, -0.5, 0.6), target=(0.45, 0.15, 0.1), up=(0, 0, 1))
    attempts = successes = color_ok = 0
    xy_errs, yaw_errs, fails = [], [], Counter()
    saved_pick = False

    for seed in range(args.seeds):
        scene.rng = np.random.default_rng(seed)
        scene.reset()
        arm = Arm(scene)
        won = 0
        while scene.boxes:
            rgb, depth, _ = cam.capture()          # simulator mask is ignored
            cloud = cam.point_cloud(depth)
            dets = perception.detect(rgb, cloud)
            if len(scene.boxes) == cfg.NUM_BOXES:  # score perception once per layout
                if seed == 0:
                    cv2.imwrite(str(OUT / "day2_detections.png"),
                                perception.draw(rgb, dets, cam))
                for d in dets:
                    box = match(scene, d)
                    pos, yaw = scene.box_pose(box["id"])
                    color_ok += d.color == box["color"]
                    xy_errs.append(np.linalg.norm(d.xy - pos[:2]) * 1000)
                    diff = (d.yaw - yaw + np.pi / 2) % np.pi - np.pi / 2
                    yaw_errs.append(abs(np.degrees(diff)))
            if not dets:
                fails["not detected"] += len(scene.boxes)
                attempts += len(scene.boxes)
                break
            planned = [(d, grasp.plan(d, cloud)) for d in dets]
            free = [(d, g) for d, g in planned if g is not None]
            if not free:
                fails["no collision-free grasp"] += len(scene.boxes)
                attempts += len(scene.boxes)
                break
            det, g = free[0]
            box = match(scene, det)
            attempts += 1
            error = pick(arm, g)
            if error is None and scene.box_pose(box["id"])[0][2] > 0.15:
                successes += 1
                won += 1
                if not saved_pick:
                    cv2.imwrite(str(OUT / "day2_pick.png"),
                                cv2.cvtColor(side.capture()[0], cv2.COLOR_RGB2BGR))
                    saved_pick = True
            else:
                fails[error or "grasp missed or slipped"] += 1
            # Day 3 will place the box; for now take it off the table
            p.removeBody(box["id"])
            scene.boxes.remove(box)
            arm.gripper(cfg.GRIPPER_OPEN)
            arm.home()
        print(f"seed {seed}: {won}/{cfg.NUM_BOXES} picked", flush=True)

    total = args.seeds * cfg.NUM_BOXES
    lines = [
        f"detected: {len(xy_errs)}/{total}, correct colour: {color_ok}/{total}",
        f"xy error mm: mean {np.mean(xy_errs):.2f}, max {np.max(xy_errs):.2f}",
        f"yaw error deg: mean {np.mean(yaw_errs):.2f}, max {np.max(yaw_errs):.2f}",
        f"pick success: {successes}/{attempts} ({100 * successes / attempts:.1f}%)",
        f"failures: {dict(fails) or 'none'}",
    ]
    report = "\n".join(lines)
    print(report)
    (OUT / "day2_report.txt").write_text(report + "\n")
    scene.close()


if __name__ == "__main__":
    main()
