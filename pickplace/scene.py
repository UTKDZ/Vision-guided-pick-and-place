"""Builds the PyBullet world: floor, table, Panda arm and randomised boxes."""
import numpy as np
import pybullet as p
import pybullet_data

from pickplace import config as cfg


class Scene:
    def __init__(self, gui=False, seed=0):
        self.gui = gui
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.rng = np.random.default_rng(seed)
        self.boxes = []   # list of {"id": int, "color": str}
        self.reset()

    def reset(self):
        p.resetSimulation()
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / cfg.SIM_HZ)
        p.loadURDF("plane.urdf", [0, 0, -0.65])
        self.table = self._make_box((0.5, 0.6, 0.02), (0.3, 0, -0.02),
                                    (0.75, 0.68, 0.55, 1), mass=0)
        self.robot = p.loadURDF("franka_panda/panda.urdf", [0, 0, 0],
                                useFixedBase=True)
        self._home_robot()
        self._spawn_boxes()
        self.step(cfg.SIM_HZ)   # let everything settle for 1 s

    def _make_box(self, half, pos, color, mass, yaw=0.0):
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
        return p.createMultiBody(mass, col, vis, pos,
                                 p.getQuaternionFromEuler([0, 0, yaw]))

    def _home_robot(self):
        for j, q in enumerate(cfg.HOME_Q):
            p.resetJointState(self.robot, j, q)
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL, q, force=87)
        for j in (9, 10):   # the two fingers
            p.resetJointState(self.robot, j, cfg.GRIPPER_OPEN)
            p.setJointMotorControl2(self.robot, j, p.POSITION_CONTROL,
                                    cfg.GRIPPER_OPEN, force=20)

    def _sample_positions(self):
        """Rejection sampling; restarts if the layout gets stuck."""
        for _ in range(100):
            pts = []
            for _ in range(1000):
                c = np.array([self.rng.uniform(*cfg.PICK_X),
                              self.rng.uniform(*cfg.PICK_Y)])
                if all(np.linalg.norm(c - o) >= cfg.MIN_BOX_DIST for o in pts):
                    pts.append(c)
                if len(pts) == cfg.NUM_BOXES:
                    return pts
        raise RuntimeError("Could not place boxes: enlarge the pick zone")

    def _spawn_boxes(self):
        self.boxes = []
        names = list(cfg.BOX_COLORS)
        for i, (x, y) in enumerate(self._sample_positions()):
            color = names[i % len(names)]
            body = self._make_box(cfg.BOX_HALF, (x, y, cfg.BOX_HALF[2] + 0.002),
                                  cfg.BOX_COLORS[color], mass=0.1,
                                  yaw=self.rng.uniform(-np.pi / 2, np.pi / 2))
            p.changeDynamics(body, -1, lateralFriction=0.8)
            self.boxes.append({"id": body, "color": color})

    def box_pose(self, body):
        """Ground truth, for checking and evaluation only."""
        pos, orn = p.getBasePositionAndOrientation(body)
        return np.array(pos), p.getEulerFromQuaternion(orn)[2]

    def step(self, n=1):
        for _ in range(n):
            p.stepSimulation()

    def close(self):
        p.disconnect()
