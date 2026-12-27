"""Day 5: evaluation over randomized episodes.

    python -m scripts.evaluate                 # 200 nominal episodes
    python -m scripts.evaluate --stress        # 200 episodes under harder conditions
    python -m scripts.evaluate --episodes 10   # quick check

Episodes rotate through the three goals, and every fifth one starts crowded.
"""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace import db
from pickplace import pallet
from pickplace.agent import Agent
from pickplace.camera import Camera
from pickplace.control import Arm
from pickplace.scoring import crowd, score
from pickplace.scoring import box_rows
from pickplace.scene import Scene

OUT = Path("outputs")
FIRST_SEED = 1000            # seeds not used while building the system

# Stress settings. Fixed up front, so do not tune them to the results.
DEPTH_NOISE = 0.002          # m, standard deviation
MASS = (0.05, 0.30)          # kg
FRICTION = (0.4, 1.0)
MIN_BOX_DIST = 0.075         # m, instead of 0.09


class NoisyCamera(Camera):
    def __init__(self):
        super().__init__()
        self.rng = np.random.default_rng(0)

    def capture(self):
        rgb, depth, seg = super().capture()
        noise = self.rng.normal(0, DEPTH_NOISE, depth.shape)
        return rgb, (depth + noise).astype(np.float32), seg


def randomize_physics(scene, rng):
    for box in scene.boxes:
        p.changeDynamics(box["id"], -1, mass=rng.uniform(*MASS),
                         lateralFriction=rng.uniform(*FRICTION))


def failure_mode(scene, slots, results):
    """One label per failed episode, using ground truth."""
    if all(r is not None for r in results):
        if any(x >= 10 for x, _ in results):
            return "placement: position over 10 mm"
        return "placement: yaw over 5 deg"
    left = lost = 0
    for box in scene.boxes:
        x, y = scene.box_pose(box["id"])[0][:2]
        if y > cfg.PICK_Y[0] - 0.04:      # still on the pick side
            left += 1
            lost += not (cfg.PICK_X[0] - 0.04 < x < cfg.PICK_X[1] + 0.04 and
                         y < cfg.PICK_Y[1] + 0.04)
    if lost:
        return "box moved out of the pick zone"
    if left:
        return "box left in the pick zone"
    return "box misplaced on or near the pallet"


def wilson(passed, n):
    """95% confidence interval for a success rate, in percent."""
    z, rate = 1.96, passed / n
    mid = rate + z * z / (2 * n)
    half = z * np.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    scale = 100 / (1 + z * z / n)
    return (mid - half) * scale, min((mid + half) * scale, 100.0)


def run_episode(scene, cam, seed, goal, crowded, stress):
    scene.rng = np.random.default_rng(seed)
    scene.reset()
    pallet.draw_marker()
    if crowded:
        crowd(scene, np.random.default_rng(seed))
    if stress:
        cam.rng = np.random.default_rng(seed)
        randomize_physics(scene, np.random.default_rng([seed, 1]))
    start = box_rows(scene, "start")
    slots = pallet.make_slots(goal)
    agent = Agent(Arm(scene), cam, slots)
    agent.run()
    results = score(scene, slots)
    good = [r for r in results if r is not None]
    success = len(good) == len(slots) and all(x < 10 and a < 5 for x, a in good)
    reason = None if success else failure_mode(scene, slots, results)
    return agent, success, len(good), reason, start + box_rows(scene, "end")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--gui", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    name = "stress" if args.stress else "nominal"
    if args.stress:
        cfg.MIN_BOX_DIST = MIN_BOX_DIST
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{name}"

    scene = Scene(gui=args.gui, seed=0)
    cam = NoisyCamera() if args.stress else Camera()
    con = db.connect()
    passed = placed = pushes = done = 0
    groups, groups_ok, modes, steps_failed = Counter(), Counter(), Counter(), Counter()
    failed_seeds, cycle_s, cycle_boxes = [], 0.0, 0

    for n in range(args.episodes):
        seed = FIRST_SEED + n
        goal = pallet.GOALS[n % 3]
        crowded = n % 5 == 4
        try:
            agent, success, count, reason, rows = run_episode(
                scene, cam, seed, goal, crowded, args.stress)
            log, seconds = agent.log, agent.arm.now()
            pushes += agent.pushes
            steps_failed += agent.fails
        except Exception as e:      # a crash is a failed episode, not the end
            success, count, rows, log, seconds = False, 0, [], [], 0.0
            reason = f"crash: {type(e).__name__}: {e}"
        db.log_episode(con, {
            "run_id": run_id, "seed": seed, "goal": goal,
            "crowded": int(crowded), "success": int(success),
            "reason": reason, "placed": count, "sim_seconds": seconds,
        }, rows, log)

        done += 1
        passed += success
        placed += count
        group = goal + (" crowded" if crowded else "")
        groups[group] += 1
        groups_ok[group] += success
        if success:
            cycle_s += seconds
            cycle_boxes += count
        else:
            modes[reason] += 1
            failed_seeds.append(seed)
        print(f"[{n + 1}/{args.episodes}] seed {seed} {group}: "
              f"{'PASS' if success else 'FAIL: ' + reason}", flush=True)

    low, high = wilson(passed, done)
    lines = [
        f"evaluation: {name}, {done} episodes, run {run_id}",
        f"success: {passed}/{done} ({100 * passed / done:.1f}%), "
        f"95% interval {low:.1f} to {high:.1f}%",
        f"boxes placed: {placed}/{done * cfg.NUM_BOXES}",
        ("cycle time: "
         + (f"{cycle_s / cycle_boxes:.2f} simulated s per box"
            if cycle_boxes else "no successful episodes")),
        f"pushes: {pushes}",
        "by group:",
        *[f"  {g}: {groups_ok[g]}/{groups[g]}" for g in sorted(groups)],
        "failure modes (episodes):",
        *([f"  {m}: {c}" for m, c in modes.most_common()] or ["  none"]),
        f"failed steps, including recovered ones: {dict(steps_failed) or 'none'}",
        f"failed seeds: {failed_seeds or 'none'}",
        db.report(con),
    ]
    text = "\n".join(lines)
    print(text)
    (OUT / f"eval_{name}.txt").write_text(text + "\n")
    con.close()
    scene.close()


if __name__ == "__main__":
    main()
