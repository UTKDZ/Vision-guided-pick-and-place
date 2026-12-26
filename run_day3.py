"""Palletize boxes with the skill agent and score the result.

    python run_day3.py                          # 2x3 layout, 20 seeds
    python run_day3.py --goal sort              # also: layers
    python run_day3.py --crowded --seeds 5      # forces push_aside
    python run_day3.py --gui --seeds 1
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pybullet as p

import config as cfg
import pallet
from agent import Agent
from camera import Camera
from control import Arm
from scene import Scene

OUT = Path("outputs")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--goal", choices=pallet.GOALS, default="grid")
    ap.add_argument("--crowded", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    tag = args.goal + ("_crowded" if args.crowded else "")

    scene = Scene(gui=args.gui, seed=0)
    cam = Camera()
    side = Camera(eye=(1.2, -0.7, 0.6), target=(0.45, 0.0, 0.05), up=(0, 0, 1))
    xy_errs, yaw_errs, fails = [], [], Counter()
    complete = placed = pushes = 0

    for seed in range(args.seeds):
        scene.rng = np.random.default_rng(seed)
        scene.reset()
        pallet.draw_marker()
        if args.crowded:
            crowd(scene, np.random.default_rng(seed))
        slots = pallet.make_slots(args.goal)
        agent = Agent(Arm(scene), cam, slots)
        agent.run()

        results = score(scene, slots)     # after the run, so later bumps count
        good = [r for r in results if r is not None]
        ok = len(good) == len(slots) and all(x < 10 and a < 5 for x, a in good)
        complete += ok
        placed += len(good)
        pushes += agent.pushes
        xy_errs += [x for x, _ in good]
        yaw_errs += [a for _, a in good]
        fails += agent.fails
        print(f"seed {seed}: {len(good)}/{len(slots)} placed, "
              f"{agent.pushes} pushes, {'PASS' if ok else 'FAIL'}", flush=True)
        if seed == 0:
            cv2.imwrite(str(OUT / f"day3_{tag}.png"),
                        cv2.cvtColor(side.capture()[0], cv2.COLOR_RGB2BGR))

    lines = [
        f"goal={args.goal} crowded={args.crowded} seeds={args.seeds}",
        f"complete runs: {complete}/{args.seeds} "
        f"({100 * complete / args.seeds:.1f}%)",
        f"boxes placed: {placed}/{args.seeds * cfg.NUM_BOXES}",
        (f"xy error mm: mean {np.mean(xy_errs):.2f}, max {np.max(xy_errs):.2f}"
         if xy_errs else "xy error: no boxes placed"),
        (f"yaw error deg: mean {np.mean(yaw_errs):.2f}, max {np.max(yaw_errs):.2f}"
         if yaw_errs else "yaw error: no boxes placed"),
        f"pushes: {pushes}",
        f"failed steps: {dict(fails) or 'none'}",
    ]
    report = "\n".join(lines)
    print(report)
    (OUT / f"day3_{tag}_report.txt").write_text(report + "\n")
    scene.close()


if __name__ == "__main__":
    main()
