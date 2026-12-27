"""Run episodes, log them, record trajectories, segment and score them.

    python run_day4.py                             # 5 seeds, 2x3 grid
    python run_day4.py --start 100 --seeds 20      # unseen seeds, for reporting
    python run_day4.py --crowded --seeds 5         # includes pushing
"""
import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import db
import pallet
import segment
from agent import Agent
from camera import Camera
from control import Arm
from recorder import SIGNALS, Recorder
from run_day3 import crowd, score
from scene import Scene

OUT = Path("outputs")


def box_rows(scene, moment):
    """Ground truth poses, for the log only."""
    rows = []
    for i, box in enumerate(scene.boxes):
        pos, yaw = scene.box_pose(box["id"])
        rows.append((moment, i, box["color"], float(pos[0]), float(pos[1]),
                     float(pos[2]), float(yaw)))
    return rows


def export(folder, episode, signals, segments, truth_of, index):
    """One .npz per detected segment, plus a row in the index."""
    for k, ((label, a, b), truth) in enumerate(zip(segments, truth_of)):
        name = f"ep{episode:03d}_seg{k:03d}_{label}.npz"
        np.savez_compressed(folder / name, label=label,
                            **{s: signals[s][a:b] for s in SIGNALS})
        index.writerow([name, episode, k, label, truth,
                        f"{signals['t'][a]:.3f}", f"{signals['t'][b - 1]:.3f}"])


def summary(name, c):
    pct = lambda a, b: 100 * a / b if b else 0.0
    return (f"{name}: boundaries found {pct(c['matched'], c['true']):.1f}% "
            f"({c['matched']}/{c['true']}), detections that are real "
            f"{pct(c['matched'], c['detected']):.1f}%, segments labelled "
            f"correctly {pct(c['correct'], c['true']):.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--start", type=int, default=0, help="first seed")
    ap.add_argument("--goal", choices=pallet.GOALS, default="grid")
    ap.add_argument("--crowded", action="store_true")
    args = ap.parse_args()

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    traj, data = OUT / "traj" / run_id, OUT / "dataset" / run_id
    traj.mkdir(parents=True)
    data.mkdir(parents=True)

    scene = Scene(gui=args.gui, seed=0)
    cam = Camera()
    con = db.connect()
    clean, noisy, confusions = Counter(), Counter(), Counter()

    with open(data / "index.csv", "w", newline="") as f:
        index = csv.writer(f)
        index.writerow(["file", "episode", "segment", "label", "true_label",
                        "t_start", "t_end"])
        for n, seed in enumerate(range(args.start, args.start + args.seeds)):
            agent = arm = None
            rec = Recorder()
            start_rows, end_rows = [], []
            success, placed, reason = False, 0, None
            try:
                scene.rng = np.random.default_rng(seed)
                scene.reset()
                pallet.draw_marker()
                if args.crowded:
                    crowd(scene, np.random.default_rng(seed))
                start_rows = box_rows(scene, "start")
                slots = pallet.make_slots(args.goal)
                arm = Arm(scene)
                arm.recorder = rec
                agent = Agent(arm, cam, slots)
                agent.run()
                end_rows = box_rows(scene, "end")
                good = [r for r in score(scene, slots) if r is not None]
                placed = len(good)
                success = placed == len(slots) and all(
                    x < 10 and a < 5 for x, a in good)
                if not success:
                    reason = (", ".join(sorted(agent.fails)) or
                              ("boxes missing" if placed < len(slots)
                               else "placement outside tolerance"))
            except Exception as e:        # log it, then carry on
                reason = f"crash: {type(e).__name__}: {e}"
            finally:                      # also runs on Ctrl+C
                if not success and reason is None:
                    reason = "interrupted"
                db.log_episode(con, {
                    "run_id": run_id, "seed": seed, "goal": args.goal,
                    "crowded": int(args.crowded), "success": int(success),
                    "reason": reason, "placed": placed,
                    "sim_seconds": arm.now() if arm else 0.0,
                }, start_rows + end_rows, agent.log if agent else [])
                if rec.data["t"]:
                    rec.save(traj / f"ep_{n:03d}.npz")

            print(f"seed {seed}: {'PASS' if success else 'FAIL: ' + reason}",
                  flush=True)
            if len(rec.data["t"]) < 2:
                continue
            signals = rec.signals()
            segments = segment.run(signals)
            counts, truth_of = segment.score(segments, signals["t"], rec.marks)
            clean.update(counts)
            confusions.update((t, s[0]) for s, t in zip(segments, truth_of)
                              if t and t != s[0])
            export(data, n, signals, segments, truth_of, index)
            rough = segment.add_noise(signals, seed)
            noisy.update(segment.score(segment.run(rough), rough["t"], rec.marks)[0])

    wrong = ", ".join(f"{t} read as {p}: {c}" for (t, p), c in confusions.items())
    text = "\n".join([
        f"run {run_id}: goal={args.goal} crowded={args.crowded} "
        f"seeds={args.start}..{args.start + args.seeds - 1}",
        summary("clean", clean),
        summary("noisy", noisy),
        f"wrong labels (clean): {wrong or 'none'}",
        db.report(con),
    ])
    print(text)
    (OUT / "day4_report.txt").write_text(text + "\n")
    con.close()
    scene.close()


if __name__ == "__main__":
    main()
