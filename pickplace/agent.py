"""State machine: perceive -> select -> pick -> place -> verify, with retries.

Uses camera data and joint sensors only, never simulator ground truth.
"""
from collections import Counter
from enum import Enum, auto

from pickplace import config as cfg
from pickplace import grasp
from pickplace import pallet
from pickplace import perception
from pickplace import skills

MAX_TRIES = 3      # per slot: the first attempt plus two retries
MAX_PUSHES = 3     # per run


class State(Enum):
    PERCEIVE = auto()
    SELECT = auto()
    PICK = auto()
    PLACE = auto()
    VERIFY = auto()
    PUSH = auto()
    DONE = auto()


class Agent:
    def __init__(self, arm, cam, slots):
        self.arm, self.cam, self.slots = arm, cam, slots
        self.done = [False] * len(slots)
        self.dead = [False] * len(slots)
        self.tries = [0] * len(slots)
        self.pushes = 0
        self.fails = Counter()
        self.log = []          # (skill, slot, result, t_start, t_end)

    def _open_slots(self):
        for i, s in enumerate(self.slots):
            if self.done[i] or self.dead[i] or self.tries[i] >= MAX_TRIES:
                continue
            if s.layer and not any(
                    self.done[j] and t.layer == s.layer - 1 and (t.xy == s.xy).all()
                    for j, t in enumerate(self.slots)):
                continue       # nothing to stack on
            yield i

    def _select(self, dets, cloud):
        """Returns ("pick", slot, grasp), ("push", None, plan) or None."""
        open_slots = list(self._open_slots())
        if not open_slots:
            return None
        planned = [(d, grasp.plan(d, cloud)) for d in dets]
        for i in open_slots:
            want = self.slots[i].color
            for d, g in planned:
                if g is not None and want in (None, d.color):
                    return "pick", i, g
        if self.pushes < MAX_PUSHES:
            wanted = {self.slots[i].color for i in open_slots}
            for d, g in planned:
                if g is None and (None in wanted or d.color in wanted):
                    plan = skills.plan_push(d, dets, cloud)
                    if plan is not None:
                        return "push", None, plan
        return None

    def _record(self, skill, i, error, start=None):
        now = self.arm.now()
        self.log.append((skill, i, error or "ok",
                         now if start is None else start, now))
        if error:
            self.fails[error] += 1

    def run(self):
        state = State.PERCEIVE
        i = action = yaw = rgb = cloud = None
        pending = None         # slot waiting to be verified
        while state is not State.DONE:
            if state is State.PERCEIVE:
                self.arm.home()                    # clear the camera view
                rgb, depth, _ = self.cam.capture()  # simulator mask is ignored
                cloud = self.cam.point_cloud(depth)
                state = State.VERIFY if pending is not None else State.SELECT

            elif state is State.VERIFY:
                result = pallet.verify(rgb, cloud, self.slots[pending])
                self._record("verify", pending,
                             None if result == "ok" else f"slot {result}")
                if result == "ok":
                    self.done[pending] = True
                elif result == "misaligned":
                    self.dead[pending] = True       # occupied: do not add another box
                pending = None
                state = State.SELECT

            elif state is State.SELECT:
                choice = self._select(perception.detect(rgb, cloud), cloud)
                if choice is None:
                    state = State.DONE
                else:
                    kind, i, action = choice
                    state = State.PICK if kind == "pick" else State.PUSH

            elif state is State.PICK:
                self.tries[i] += 1
                start = self.arm.now()
                yaw, error = skills.pick(self.arm, action)
                self._record("pick", i, error, start)
                if error:
                    self.arm.gripper(cfg.GRIPPER_OPEN)
                    state = State.PERCEIVE
                else:
                    state = State.PLACE

            elif state is State.PLACE:
                slot = self.slots[i]
                skill = skills.stack if slot.layer else skills.place
                start = self.arm.now()
                error = skill(self.arm, action, yaw, slot)
                self._record(skill.__name__, i, error, start)
                if error:
                    self.arm.gripper(cfg.GRIPPER_OPEN)
                pending = i
                state = State.PERCEIVE

            elif state is State.PUSH:
                self.pushes += 1
                start = self.arm.now()
                error = skills.push_aside(self.arm, action)
                self._record("push_aside", -1, error, start)
                state = State.PERCEIVE