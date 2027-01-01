"""Continuous sorting off the belt: track boxes at an entry band, sort by colour.

Camera data and joint sensors only, never simulator ground truth.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from pickplace import config as cfg
from pickplace import pallet
from pickplace import skills
from pickplace.conveyor import BELT_SPEED, detect_upstream, pick_moving

ENTRY_Y = (0.45, 0.55)     # a box is registered only while its centre is in here
MIN_BOX_PIXELS = 1200      # ignore boxes that are partly hidden
SAME_BOX_DIST = 0.06       # closer than this to a predicted position: already known
CAPTURE_EVERY = 1.0        # s
PARK_XY = (0.50, 0.25)     # waiting point, clear of the entry band
START_Y = (0.12, 0.30)     # where a pick may begin
LEAD = 3.0                 # s needed to open the gripper and get above the box
IDLE_TIMEOUT = 40.0        # s without a new box means the stream has ended
MAX_TRIES = 3              # per slot


@dataclass
class Track:
    det: object            # Detection made at time t_seen
    cloud: np.ndarray      # point cloud of that frame, for grasp planning
    t_seen: float
    status: str = "waiting"

    def y_at(self, t, speed):
        return self.det.xy[1] - speed * (t - self.t_seen)


class Tracker:
    def __init__(self, arm, cam, speed=BELT_SPEED):
        self.arm, self.cam, self.speed = arm, cam, speed
        self.tracks = []
        self.t_next = 0.0
        self.t_last_new = arm.now()

    def tick(self):
        """Called after every simulation step; looks once per CAPTURE_EVERY."""
        now = self.arm.now()
        if now < self.t_next:
            return
        self.t_next = now + CAPTURE_EVERY

        rgb, depth, _ = self.cam.capture()
        cloud = self.cam.point_cloud(depth)
        for d in detect_upstream(rgb, cloud):
            if not ENTRY_Y[0] <= d.xy[1] <= ENTRY_Y[1]:
                continue
            if d.mask.sum() < MIN_BOX_PIXELS:
                continue
            known = any(
                np.linalg.norm(d.xy - (t.det.xy[0], t.y_at(now, self.speed)))
                < SAME_BOX_DIST
                for t in self.tracks)
            if not known:
                self.tracks.append(Track(d, cloud, now))
                self.t_last_new = now

    def waiting(self):
        """Tracks not yet handled, frontmost first."""
        now = self.arm.now()
        return sorted((t for t in self.tracks if t.status == "waiting"),
                      key=lambda t: t.y_at(now, self.speed))


class StreamSorter:
    def __init__(self, arm, cam, slots, speed=BELT_SPEED):
        # pick_moving() and the belt use BELT_SPEED, so pass a different speed
        # only after making them take it too
        self.arm, self.cam, self.slots = arm, cam, slots
        self.speed = speed
        self.tracker = Tracker(arm, cam, speed)
        arm.on_tick = self.tracker.tick
        self.done = [False] * len(slots)
        self.dead = [False] * len(slots)
        self.tries = [0] * len(slots)
        self.pending = None    # slot placed but not yet verified
        self.counts = Counter()

    def _usable(self, i):
        return (not self.done[i] and not self.dead[i]
                and self.tries[i] < MAX_TRIES)

    def _free_slot(self, color):
        """First slot of this colour that can take a box now, or None."""
        for i, s in enumerate(self.slots):
            if s.color not in (None, color) or not self._usable(i):
                continue
            if s.layer and not any(
                    self.done[j] and t.layer == s.layer - 1
                    and (t.xy == s.xy).all()
                    for j, t in enumerate(self.slots)):
                continue       # nothing to stack on
            # The hand would clip this stack while filling a neighbouring bottom slot
            if s.layer and any(
                    t.layer == 0 and t.xy[0] == s.xy[0]
                    and 0 < abs(t.xy[1] - s.xy[1]) < 0.1 and self._usable(j)
                    for j, t in enumerate(self.slots)):
                continue
            return i
        return None

    def _park(self):
        q = self.arm.ik(skills.at(PARK_XY, skills.HOVER), 0.0)
        if q is None:
            self.arm.home()
        else:
            self.arm.move_joints(q)

    def _verify(self):
        if self.pending is None:
            return
        rgb, depth, _ = self.cam.capture()
        result = pallet.verify(rgb, self.cam.point_cloud(depth),
                               self.slots[self.pending])
        if result == "ok":
            self.done[self.pending] = True
            self.counts["placed"] += 1
        else:
            self.counts[f"slot {result}"] += 1
            if result == "misaligned":
                self.dead[self.pending] = True    # occupied: leave it alone
        s = self.slots[self.pending]
        print(f"{s.color} layer {s.layer} at {s.xy}: {result}")
        self.pending = None

    def _next_job(self):
        """Returns (track, slot index, start_y), or None if nothing is ready."""
        for track in self.tracker.waiting():
            y_meet = track.y_at(self.arm.now() + LEAD, self.speed)
            if y_meet < START_Y[0]:
                track.status = "missed"
                self.counts["missed"] += 1
                continue
            i = self._free_slot(track.det.color)
            if i is None:
                track.status = "passed"
                self.counts["passed (no free slot)"] += 1
                continue
            return track, i, min(y_meet, START_Y[1])
        return None

    def _handle(self, track, i, start_y):
        track.status = "handled"
        slot = self.slots[i]
        g, yaw, error = pick_moving(self.arm, track.det, track.cloud,
                                    track.t_seen, start_y=start_y)
        if not error:
            self.tries[i] += 1
            skill = skills.stack if slot.layer else skills.place
            error = skill(self.arm, g, yaw, slot)
            if not error:
                self.pending = i
        if error:
            self.counts[error] += 1
            self.arm.gripper(cfg.GRIPPER_OPEN)

    def run(self):
        """Sorts until every slot is closed or the stream ends. Returns counts."""
        self._park()
        while any(self._usable(i) for i in range(len(self.slots))):
            job = self._next_job()
            if job is not None:
                self._handle(*job)
                self._park()       # the pallet is visible from here
                self._verify()
            elif self.arm.now() - self.tracker.t_last_new > IDLE_TIMEOUT:
                break
            else:
                self.arm._step(cfg.SIM_HZ // 2)
        self.arm.on_tick = None
        return self.counts