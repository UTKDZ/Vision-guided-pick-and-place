"""Moving belt, upstream detection and a pick that follows the box."""
import numpy as np
import pybullet as p

from pickplace import config as cfg
from pickplace import grasp
from pickplace import perception
from pickplace import skills
from pickplace.control import FINGERS, smooth
from pickplace.scene import Scene

BELT_SPEED = 0.013          # m/s, towards -y
SPAWN_Y = (0.48, 0.55)
BELT_END_Y = 0.05 
DETECT_Y = (0.35, 0.62)     # upstream of the pick zone, still in the camera view
PICK_START_Y = 0.25         # the gripper starts descending when the box gets here
T_DESCEND, T_CLOSE, T_LIFT = 1.5, 0.6, 1.0
WAYPOINT_STEPS = 12         # one IK waypoint every 0.05 s


class ConveyorScene(Scene):
    """The table acts as the belt: boxes resting on it are driven towards -y."""

    def _spawn_boxes(self):
        # Without this, table friction cancels the belt velocity within each step
        p.changeDynamics(self.table, -1, lateralFriction=0.0)
        color = list(cfg.BOX_COLORS)[self.rng.integers(len(cfg.BOX_COLORS))]
        pos = (self.rng.uniform(0.42, 0.58), self.rng.uniform(*SPAWN_Y),
               cfg.BOX_HALF[2] + 0.002)
        body = self._make_box(cfg.BOX_HALF, pos, cfg.BOX_COLORS[color], mass=0.1,
                              yaw=self.rng.uniform(-np.pi / 2, np.pi / 2))
        p.changeDynamics(body, -1, lateralFriction=0.8)
        self.boxes = [{"id": body, "color": color}]

    def step(self, n=1):
        for _ in range(n):
            for box in self.boxes:
                pos, _ = p.getBasePositionAndOrientation(box["id"])
                if pos[2] < cfg.BOX_HALF[2] + 0.005:    # still resting on the belt
                    vz = p.getBaseVelocity(box["id"])[0][2]
                    vy = -BELT_SPEED if pos[1] > BELT_END_Y else 0.0
                    p.resetBaseVelocity(box["id"], [0, vy, vz], [0, 0, 0])
            p.stepSimulation()


def detect_upstream(rgb, cloud):
    x, y, z = cloud[..., 0], cloud[..., 1], cloud[..., 2]
    roi = ((x > cfg.PICK_X[0] - perception.MARGIN) &
           (x < cfg.PICK_X[1] + perception.MARGIN) &
           (y > DETECT_Y[0]) & (y < DETECT_Y[1]) &
           (z > 0.01) & (z < 0.10))
    return perception.detect(rgb, cloud, roi)


def _pose(g, t):
    """Gripper target t seconds after the descent starts. y tracks the belt."""
    y = PICK_START_Y - BELT_SPEED * t
    if t <= T_DESCEND:
        z = skills.HOVER + smooth(t / T_DESCEND) * (g.pos[2] - skills.HOVER)
    elif t <= T_DESCEND + T_CLOSE:
        z = g.pos[2]
    else:
        s = smooth(min((t - T_DESCEND - T_CLOSE) / T_LIFT, 1.0))
        z = g.pos[2] + s * (skills.LIFT - g.pos[2])
    return np.array([g.pos[0], y, z])


def pick_moving(arm, det, cloud, t_seen):
    """Picks a box seen at time t_seen (arm.now() clock).

    Returns (grasp_at_lift_end, yaw, None), or (None, None, reason).
    """
    g = grasp.plan(det, cloud)
    if g is None:
        return None, None, "grasp blocked"

    # shortcut: fixed pick station, so the arm waits for the box. Solve for the
    # earliest reachable meeting point when several boxes are queued.
    dt = WAYPOINT_STEPS / cfg.SIM_HZ
    n = int(round((T_DESCEND + T_CLOSE + T_LIFT) / dt))
    times = [k * dt for k in range(n + 1)]
    for yaw in (g.yaw, g.yaw + np.pi, g.yaw - np.pi):
        path = []
        for t in times:
            q = arm.ik(_pose(g, t), yaw)
            if q is None:
                break
            path.append(q)
        if len(path) == len(times):
            break
    else:
        return None, None, "pick unreachable"

    arm.gripper(cfg.GRIPPER_OPEN)
    arm.move_joints(path[0])

    t_start = t_seen + (det.xy[1] - PICK_START_Y) / BELT_SPEED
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
    end = _pose(g, times[-1])
    # skills.place() starts from (pos.x, pos.y, LIFT), which is where we are now
    return grasp.Grasp(np.array([end[0], end[1], g.pos[2]]), g.yaw), yaw, None
