"""Records the arm at 30 Hz while it moves."""
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace.control import ARM

RATE_HZ = 30
EVERY = cfg.SIM_HZ // RATE_HZ          # 240 / 30 = every 8th step
SIGNALS = ("t", "q", "qd", "width", "ee_pos", "ee_quat")


class Recorder:
    def __init__(self):
        self.data = {k: [] for k in SIGNALS}
        self.marks = []          # (true phase label, start time)

    def tick(self, arm):
        """Called by the arm after every simulation step."""
        if arm.steps % EVERY:
            return
        states = [p.getJointState(arm.robot, j) for j in ARM]
        link = p.getLinkState(arm.robot, cfg.EE_LINK, computeForwardKinematics=True)
        for key, value in zip(SIGNALS, (arm.now(), [s[0] for s in states],
                                        [s[1] for s in states], arm.opening(),
                                        link[4], link[5])):
            self.data[key].append(value)

    def mark(self, label, t):
        self.marks.append((label, t))

    def signals(self):
        return {k: np.array(v) for k, v in self.data.items()}

    def save(self, path):
        np.savez_compressed(
            path, **self.signals(),
            true_label=np.array([m[0] for m in self.marks], dtype=str),
            true_start=np.array([m[1] for m in self.marks], dtype=float))
