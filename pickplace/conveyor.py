"""Moving belt, upstream detection and a pick that follows the box."""
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace import grasp
from pickplace import perception
from pickplace import skills
from pickplace.control import FINGERS, smooth
from pickplace.scene import Scene

BELT_SPEED = 0.016          # m/s, towards -y
SPAWN_Y = 0.6              # new boxes appear here, above the entry band
SPAWN_GAP = 0.21            # m of belt travel between boxes
BELT_END_Y = 0.05           # boxes reaching this line are removed
DETECT_Y = (0.35, 0.62)     # upstream of the pick zone, still in the camera view
PICK_START_Y = 0.275         # default point where the gripper starts descending
T_DESCEND, T_CLOSE, T_LIFT = 1.25, 0.5, 0.75
WAYPOINT_STEPS = 20         # number of steps between each waypoint in pick_moving()


class ConveyorScene(Scene):
    """A frictionless belt (y > 0) that keeps delivering boxes, and a normal
    pallet area (y < 0). total=None never stops generating."""

    def __init__(self, gui=False, seed=0, total=15):
        self.total = total
        super().__init__(gui=gui, seed=seed)

    def _spawn_boxes(self):
        p.removeBody(self.table)
        # Same top surface (z = 0) as the old table, split in two at y = 0
        self.table = self._make_box((0.5, 0.3, 0.02), (0.3, -0.3, -0.02),
                                    (0.75, 0.68, 0.55, 1), mass=0)
        belt = self._make_box((0.5, 0.35, 0.02), (0.3, 0.35, -0.02),
                              (0.4, 0.4, 0.42, 1), mass=0)
        # Without this, friction cancels the belt velocity within each step
        p.changeDynamics(belt, -1, lateralFriction=0.0)
        self.boxes, self.spawned, self.since_spawn = [], 0, 0
        self._add_box()

    def _add_box(self):
        color = list(cfg.BOX_COLORS)[self.rng.integers(len(cfg.BOX_COLORS))]
        pos = (self.rng.uniform(0.42, 0.58), SPAWN_Y, cfg.BOX_HALF[2] + 0.001)
        body = self._make_box(cfg.BOX_HALF, pos, cfg.BOX_COLORS[color], mass=0.1,
                              yaw=self.rng.uniform(-np.pi / 2, np.pi / 2))
        p.changeDynamics(body, -1, lateralFriction=0.8)
        self.boxes.append({"id": body, "color": color})
        self.spawned += 1
        self.since_spawn = 0

    def step(self, n=1):
        for _ in range(n):
            self.since_spawn += 1
            more = self.total is None or self.spawned < self.total
            if more and self.since_spawn >= SPAWN_GAP / BELT_SPEED * cfg.SIM_HZ:
                self._add_box()
            for box in list(self.boxes):
                pos, _ = p.getBasePositionAndOrientation(box["id"])
                resting = pos[2] < cfg.BOX_HALF[2] + 0.005
                touched = p.getContactPoints(box["id"], self.robot)
                if touched or not resting or pos[1] <= 0.0:
                    continue
                if pos[1] <= BELT_END_Y:
                    p.removeBody(box["id"])
                    self.boxes.remove(box)
                    continue
                vz = p.getBaseVelocity(box["id"])[0][2]
                p.resetBaseVelocity(box["id"], [0, -BELT_SPEED, vz], [0, 0, 0])
            p.stepSimulation()


def detect_upstream(rgb, cloud):
    x, y, z = cloud[..., 0], cloud[..., 1], cloud[..., 2]
    roi = ((x > cfg.PICK_X[0] - perception.MARGIN) &
           (x < cfg.PICK_X[1] + perception.MARGIN) &
           (y > DETECT_Y[0]) & (y < DETECT_Y[1]) &
           (z > 0.01) & (z < 0.10))
    return perception.detect(rgb, cloud, roi)


def _pose(g, t, start_y):
    """Gripper target t seconds after the descent starts. y tracks the belt."""
    y = start_y - BELT_SPEED * t
    if t <= T_DESCEND:
        z = skills.HOVER + smooth(t / T_DESCEND) * (g.pos[2] - skills.HOVER)
    elif t <= T_DESCEND + T_CLOSE:
        z = g.pos[2]
    else:
        s = smooth(min((t - T_DESCEND - T_CLOSE) / T_LIFT, 1.0))
        z = g.pos[2] + s * (skills.LIFT - g.pos[2])
    return np.array([g.pos[0], y, z])


def pick_moving(arm, det, cloud, t_seen, start_y=PICK_START_Y):
    """Picks a box seen at time t_seen (arm.now() clock).

    Returns (grasp_at_lift_end, yaw, None), or (None, None, reason).
    """
    g = grasp.plan(det, cloud)
    if g is None:
        return None, None, "grasp blocked"

    dt = WAYPOINT_STEPS / cfg.SIM_HZ
    n = int(round((T_DESCEND + T_CLOSE + T_LIFT) / dt))
    times = [k * dt for k in range(n + 1)]
    for yaw in (g.yaw, g.yaw + np.pi, g.yaw - np.pi):
        path = []
        for t in times:
            q = arm.ik(_pose(g, t, start_y), yaw)
            if q is None:
                break
            path.append(q)
        if len(path) == len(times):
            break
    else:
        return None, None, "pick unreachable"

    arm.gripper(cfg.GRIPPER_OPEN)
    arm.move_joints(path[0])

    t_start = t_seen + (det.xy[1] - start_y) / BELT_SPEED
    wait = int(round((t_start - arm.now()) * cfg.SIM_HZ))
    if wait < 0:
        return None, None, "box passed"
    arm._step(wait)

    closing = False
    for k in range(1, len(path)):
        if not closing and times[k] > T_DESCEND:
            # Not arm.gripper(): that holds the arm still while the box moves on
            for j in FINGERS:
                p.setJointMotorControl2(arm.robot, j, p.POSITION_CONTROL,
                                        0.0, force=40)
            closing = True
        for s in range(1, WAYPOINT_STEPS + 1):
            arm._command(path[k - 1] + s / WAYPOINT_STEPS * (path[k] - path[k - 1]))
            arm._step()

    if arm.opening() < 0.02:
        arm.gripper(cfg.GRIPPER_OPEN)
        return None, None, "grasp missed"
    end = _pose(g, times[-1], start_y)
    # skills.place() starts from (pos.x, pos.y, LIFT), which is where we are now
    return grasp.Grasp(np.array([end[0], end[1], g.pos[2]]), g.yaw), yaw, None