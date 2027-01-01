"""Skill library: pick, place, stack, push_aside."""
import numpy as np

from pickplace import config as cfg
from pickplace import pallet

HOVER = 0.15
LIFT = 0.25
RELEASE_OPEN = 0.024     # per finger: lets go without hitting the next slot
PUSH_Z = 0.02
PUSH_BACK = 0.06         # start this far behind the box centre
PUSH_PAST = 0.03         # stop this far beyond the original centre
PUSH_TRAVEL = 0.06       # rough distance the box is expected to move
TIP_CLEARANCE = 0.022    # free radius needed to lower the closed fingers


def at(xy, z):
    return np.array([xy[0], xy[1], z])


def pick(arm, g):
    """Returns (gripper_yaw, None) when holding a box, else (None, reason)."""
    above = at(g.pos, HOVER)
    # The gripper is symmetric, so yaw + 180 deg is the same grasp
    for yaw in (g.yaw, g.yaw + np.pi, g.yaw - np.pi):
        q_above = arm.ik(above, yaw)
        if q_above is not None and arm.ik(g.pos, yaw) is not None:
            break
    else:
        return None, "pick unreachable"
    arm.gripper(cfg.GRIPPER_OPEN)
    arm.move_joints(q_above)
    if not arm.move_line(above, g.pos, yaw, label="descend"):
        return None, "pick unreachable"
    arm.gripper(0.0, label="grasp")
    if not arm.move_line(g.pos, at(g.pos, LIFT), yaw, label="lift"):
        return None, "pick unreachable"
    if arm.opening() < 0.02:     # fingers closed on nothing
        return None, "grasp missed"
    return yaw, None


def place(arm, g, yaw, slot):
    """Carries the held box to a slot. Returns None, or a failure reason."""
    start = at(g.pos, LIFT)
    above = at(slot.xy, LIFT)
    down = at(slot.xy, slot.centre_z + 0.002)
    # Long side along the slot: either 180 deg option, the smaller turn first
    options = sorted((pallet.SLOT_YAW + k * np.pi for k in (-1, 0, 1)),
                     key=lambda a: abs(a - yaw))
    for end in options:
        if arm.ik(above, end) is None or arm.ik(down, end) is None:
            continue
        if not arm.move_line(start, above, yaw, duration=1.5, end_yaw=end,
                             label="carry"):
            continue
        if not arm.move_line(above, down, end, label="place"):
            return "place unreachable"
        arm.gripper(RELEASE_OPEN, label="release")
        if not arm.move_line(down, above, end, label="retract"):
            return "place unreachable"
        arm.gripper(cfg.GRIPPER_OPEN)
        return None
    # No way to the slot: put the box back where it came from, do not drop it
    if arm.move_line(start, g.pos, yaw, label="place"):
        arm.gripper(cfg.GRIPPER_OPEN, label="release")
        arm.move_line(g.pos, start, yaw, label="retract")
    return "place unreachable"


def stack(arm, g, yaw, slot):
    """Places the held box on top of the box already in the layer below."""
    if slot.layer < 1:
        raise ValueError("stack needs a slot above the first layer")
    return place(arm, g, yaw, slot)    # the slot already carries the height


def plan_push(target, dets, cloud):
    """Chooses how to push the box nearest to `target` away from it.

    Returns (start_xy, end_xy, gripper_yaw), or None.
    """
    others = [d for d in dets if d is not target]
    if not others:
        return None
    blocker = min(others, key=lambda d: np.linalg.norm(d.xy - target.xy))
    rest = np.array([d.xy for d in dets if d is not blocker])
    height = cloud[..., 2]
    solid = cloud[(height > 0.01) & (height < 0.15)][:, :2]
    best_gap = np.linalg.norm(rest - blocker.xy, axis=1).min()
    best = None
    for angle in np.linspace(-np.pi, np.pi, 16, endpoint=False):
        u = np.array([np.cos(angle), np.sin(angle)])
        start = blocker.xy - PUSH_BACK * u
        moved = blocker.xy + PUSH_TRAVEL * u
        if not (cfg.PICK_X[0] <= moved[0] <= cfg.PICK_X[1] and
                cfg.PICK_Y[0] <= moved[1] <= cfg.PICK_Y[1]):
            continue
        if np.linalg.norm(solid - start, axis=1).min() < TIP_CLEARANCE:
            continue
        gap = np.linalg.norm(rest - moved, axis=1).min()
        if gap > best_gap:
            best_gap = gap
            # Fingers side by side across the push direction
            yaw = (angle + np.pi / 2) % np.pi - np.pi / 2
            best = (start, blocker.xy + PUSH_PAST * u, float(yaw))
    return best


def push_aside(arm, plan):
    """Pushes with closed fingers. Returns None, or a failure reason."""
    start, end, yaw = plan
    a_hi, a_lo = at(start, HOVER), at(start, PUSH_Z)
    b_lo, b_hi = at(end, PUSH_Z), at(end, HOVER)
    q = arm.ik(a_hi, yaw)
    if q is None or any(arm.ik(x, yaw) is None for x in (a_lo, b_lo, b_hi)):
        return "push unreachable"
    arm.gripper(0.0, label="close")
    arm.move_joints(q)
    ok = (arm.move_line(a_hi, a_lo, yaw, label="descend") and
          arm.move_line(a_lo, b_lo, yaw, duration=1.5, label="push") and
          arm.move_line(b_lo, b_hi, yaw, label="retract"))
    arm.gripper(cfg.GRIPPER_OPEN)
    return None if ok else "push unreachable"