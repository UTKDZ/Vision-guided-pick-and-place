"""Splits a trajectory into phases using gripper width and velocities only.

    python -m pickplace.segment outputs/traj/<run>/ep_000.npz

The segmenter never sees the true labels. score() compares afterwards.
"""
import sys

import numpy as np

JOINT_SPEED = 0.03       # rad/s: the arm counts as moving above this
FINGER_SPEED = 0.03      # m/s: the fingers count as moving above this
FINGER_CHANGE = 0.006    # m: smaller width changes are just jitter
CLOSED = 0.02            # m: fingers closed below this hold nothing
TOLERANCE = 0.25         # s: how close a detected boundary must be


def runs(active, max_gap=2):
    """(first, last) index of each True stretch, bridging very short gaps."""
    out = []
    for i in np.flatnonzero(active):
        if out and i - out[-1][1] <= max_gap + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def find_events(t, qd, width):
    """Sorted (start_index, kind, end_index); kind is "gripper" or "arm"."""
    rate = np.zeros_like(width)
    rate[1:] = np.diff(width) / np.diff(t)
    grips = []
    for a, b in runs(np.abs(rate) > FINGER_SPEED):
        a = max(a - 1, 0)                    # last sample before the change
        if abs(width[b] - width[a]) > FINGER_CHANGE:
            grips.append((a, "gripper", b))
    moves = []
    for a, b in runs(np.abs(qd).max(axis=1) > JOINT_SPEED):
        if b - a < 2:                        # a one-off twitch
            continue
        # a brief jolt caused by the fingers closing is not a new motion
        if t[b] - t[a] < 0.3 and any(a <= gb + 2 and b >= ga - 2
                                     for ga, _, gb in grips):
            continue
        moves.append((a, "arm", b))
    return sorted(grips + moves)


def motion_label(delta, holding, closed):
    dz, dxy = delta[2], np.linalg.norm(delta[:2])
    vertical = abs(dz) > 0.05 and dxy < 0.03
    if holding:
        if vertical:
            return "lift" if dz > 0 else "place"
        return "carry"
    if vertical:
        return "retract" if dz > 0 else "descend"
    if closed and abs(dz) < 0.02 and dxy > 0.02:
        return "push"
    return "move"


def segment(t, qd, width, ee_pos):
    """List of (label, first_index, end_index); end is exclusive."""
    events = find_events(t, qd, width)
    holding = closed = False
    out = []
    for k, (a, kind, b) in enumerate(events):
        end = events[k + 1][0] if k + 1 < len(events) else len(t)
        if kind == "gripper":
            after = width[min(b + 3, len(t) - 1)]
            if after < width[a]:             # closing
                holding, closed = after > CLOSED, after <= CLOSED
                label = "grasp" if holding else "close"
            else:                            # opening
                label = "release" if holding else "open"
                holding = closed = False
        else:
            delta = ee_pos[max(end - 1, a)] - ee_pos[a]
            label = motion_label(delta, holding, closed)
        out.append((label, a, max(end, a + 1)))
    return out


def add_noise(signals, seed):
    """A harder test: sensor noise on velocity, finger width and position."""
    rng = np.random.default_rng(seed)
    noisy = dict(signals)
    for key, sigma in (("qd", 0.005), ("width", 0.0002), ("ee_pos", 0.001)):
        noisy[key] = signals[key] + rng.normal(0, sigma, signals[key].shape)
    return noisy


def run(signals):
    return segment(signals["t"], signals["qd"], signals["width"], signals["ee_pos"])


def score(segments, t, marks):
    """Counts for one trajectory. marks is a list of (true_label, start_time).

    Also returns the matched true label of every detected segment ("" if none).
    """
    starts = [t[a] for _, a, _ in segments]
    truth_of = [""] * len(segments)
    used, correct = set(), 0
    for label, when in marks:
        near = [(abs(s - when), i) for i, s in enumerate(starts)
                if i not in used and abs(s - when) <= TOLERANCE]
        if near:
            i = min(near)[1]
            used.add(i)
            truth_of[i] = label
            correct += segments[i][0] == label
    counts = {"true": len(marks), "detected": len(segments),
              "matched": len(used), "correct": correct}
    return counts, truth_of


if __name__ == "__main__":
    data = np.load(sys.argv[1])
    for label, a, b in run(data):
        print(f"{data['t'][a]:7.2f} to {data['t'][b - 1]:7.2f} s  {label}")
