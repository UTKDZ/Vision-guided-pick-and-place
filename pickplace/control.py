"""Conventional controller: inverse kinematics + smooth trajectories."""
import time

import numpy as np
import pybullet as p

from pickplace import config as cfg

ARM = list(range(7))
FINGERS = (9, 10)


def smooth(t):
    """Quintic profile 0..1 with zero velocity and acceleration at both ends."""
    return t ** 3 * (10 - 15 * t + 6 * t * t)


class Arm:
    def __init__(self, scene):
        self.on_tick = None      # optional callback, run after every step
        self.scene = scene
        self.robot = scene.robot
        self.steps = 0           # simulation steps taken by this arm (its clock)
        self.recorder = None     # optional Recorder
        info = [p.getJointInfo(self.robot, j) for j in ARM]
        self.lower = np.array([i[8] for i in info])
        self.upper = np.array([i[9] for i in info])
        for j in FINGERS:
            p.changeDynamics(self.robot, j, lateralFriction=1.0)
        # Keep the two fingers moving symmetrically
        c = p.createConstraint(self.robot, 9, self.robot, 10, p.JOINT_GEAR,
                               [1, 0, 0], [0, 0, 0], [0, 0, 0])
        p.changeConstraint(c, gearRatio=-1, erp=0.1, maxForce=50)

    def q(self):
        return np.array([p.getJointState(self.robot, j)[0] for j in ARM])

    def ee_pos(self):
        return np.array(p.getLinkState(self.robot, cfg.EE_LINK,
                                       computeForwardKinematics=True)[4])

    def ik(self, pos, yaw):
        """Joint angles for a top-down gripper pose, or None if unreachable."""
        orn = p.getQuaternionFromEuler([np.pi, 0, yaw])
        saved = [p.getJointState(self.robot, j)[:2] for j in ARM]
        # Seed from a comfortable posture facing the table
        for j, q in zip(ARM, [0, -0.4, 0, -2.2, 0, 1.8, 0.785]):
            p.resetJointState(self.robot, j, q)


        for _ in range(10):
            sol = p.calculateInverseKinematics(self.robot, cfg.EE_LINK, pos, orn,maxNumIterations=100, residualThreshold=1e-5)[:7]
            for j, q in zip(ARM, sol):
                p.resetJointState(self.robot, j, q)
            # Measure the error AFTER applying the solution
            state = p.getLinkState(self.robot, cfg.EE_LINK,computeForwardKinematics=True)
            err = np.linalg.norm(np.array(state[4]) - pos)
            ang_err = 2 * np.arccos(min(1.0, abs(np.dot(state[5], orn))))
            if err < 1e-3 and ang_err < 0.02:
                break
            
        for j, (q, v) in zip(ARM, saved):
            p.resetJointState(self.robot, j, q, v)
        sol = np.array(sol)
        ok = err < 3e-3 and np.all(sol >= self.lower) and np.all(sol <= self.upper) and ang_err < 0.05
        return sol if ok else None

    def _command(self, q):
        p.setJointMotorControlArray(self.robot, ARM, p.POSITION_CONTROL,
                                    targetPositions=list(q), forces=[87] * 7)

    def _step(self, n=1):
        for _ in range(n):
            self.scene.step()
            self.steps += 1
            if self.recorder:
                self.recorder.tick(self)
            if self.scene.gui:
                time.sleep(1 / cfg.SIM_HZ)
            if self.on_tick:
                self.on_tick()

    def now(self):
        """Simulated seconds spent moving."""
        return self.steps / cfg.SIM_HZ

    def _mark(self, label):
        """Notes where a phase truly starts. Only used to score segmentation."""
        if self.recorder:
            self.recorder.mark(label, self.now())

    def move_joints(self, q_goal, speed=1.5, label="move"):
        """Smooth joint-space move; speed is the average rad/s of the busiest joint."""
        q0 = self.q()
        steps = max(int(np.abs(q_goal - q0).max() / speed * cfg.SIM_HZ), 60)
        if np.abs(q_goal - q0).max() > 0.02:
            self._mark(label)
        for k in range(1, steps + 1):
            self._command(q0 + smooth(k / steps) * (q_goal - q0))
            self._step()
        self._step(60)

    def move_line(self, start, goal, yaw, duration=1.0, end_yaw=None,
                  label="move"):
        """Straight-line gripper motion, optionally turning from yaw to end_yaw.

        Returns False, without moving, if any point is unreachable.
        """
        end_yaw = yaw if end_yaw is None else end_yaw
        n = 20
        path = []
        for k in range(1, n + 1):
            s = smooth(k / n)
            path.append(self.ik(start + s * (goal - start),
                                yaw + s * (end_yaw - yaw)))
        if any(q is None for q in path):
            return False
        sub = int(duration * cfg.SIM_HZ / n)
        prev = self.q()
        if np.linalg.norm(goal - start) > 0.005:
            self._mark(label)
        for q in path:
            for s in range(1, sub + 1):
                self._command(prev + s / sub * (q - prev))
                self._step()
            prev = q
        self._step(60)
        return True

    def opening(self):
        """Distance between the fingers, read from the joint sensors."""
        return sum(p.getJointState(self.robot, j)[0] for j in FINGERS)

    def gripper(self, opening, force=40, label="open"):
        if abs(2 * opening - self.opening()) > 0.005:    # fingers will move
            self._mark(label)
        for j in FINGERS:
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL,
                                    opening, force=force)
        self._step(cfg.SIM_HZ // 2)

    def home(self):
        self.move_joints(np.array(cfg.HOME_Q))