"""Event-driven frozen language planner over the original six-step PushT MPC."""

import math

import numpy as np

from pusht_env import BLOCK_COG, BOARD_HIGH, BOARD_LOW, T_VERTICES, rotate
from world_model import MPCPlanner


PREFIX = (
    "Choose one PushT strategy for a six-step controller. The T must match both "
    "target center and rotation. A prioritize translation, B prioritize rotation, "
    "C create room away from a nearby wall, D advance both in stages, "
    "E aim directly at full alignment. Staging can help large turns or wall traps. "
    "Use E for unobstructed finishing. Return one permitted letter only."
)


def _center(pose):
    return pose[:2] + rotate(BLOCK_COG, pose[2])


def _turn(current, target):
    return (target[2] - current[2] + math.pi) % (2 * math.pi) - math.pi


def _error(current, target):
    # Use the same conversion from radians to pixel-scale error as MPC's guide.
    return math.hypot(np.linalg.norm(_center(target) - _center(current)),
                      55.0 * _turn(current, target))


def _wall_gap(pose):
    corners = rotate(T_VERTICES, pose[2]) + pose[:2]
    return float(min(corners.min() - BOARD_LOW, BOARD_HIGH - corners.max()))


def _legal_pose(center, angle, margin=0.0):
    offsets = rotate(T_VERTICES - BLOCK_COG, angle)
    bounded = np.clip(center, BOARD_LOW + margin - offsets.min(axis=0),
                      BOARD_HIGH - margin - offsets.max(axis=0))
    return np.r_[bounded - rotate(BLOCK_COG, angle), angle]


def _options(pose, goal):
    center = _center(pose)
    delta = _center(goal) - center
    turn = _turn(pose, goal)
    choices = {}
    # Interpolate around the center of mass, not the top edge of the T.
    if np.linalg.norm(delta) >= 20:
        choices["A"] = _legal_pose(center + 0.85 * delta, pose[2] + 0.25 * turn)
    if abs(turn) >= math.radians(20):
        choices["B"] = _legal_pose(center + 0.25 * delta, pose[2] + 0.85 * turn)
    if _wall_gap(pose) < 24:
        choices["C"] = _legal_pose(center, pose[2], margin=44)
    choices["D"] = _legal_pose(center + 0.75 * delta, pose[2] + 0.75 * turn)
    # Projection against a wall can turn a waypoint into a no-op.
    choices = {k: v for k, v in choices.items() if _error(pose, v) > 14}
    choices["E"] = goal.copy()
    return choices


class HybridPolicy:
    """The model chooses a strategy only at events. All motion uses the same MPC."""

    def __init__(self, checkpoint, client):
        self.client = client
        self.mpc = MPCPlanner(checkpoint, seed=0, horizon=6)

    def reset(self, seed, goal):
        self.goal = np.array(goal, dtype=float, copy=True)
        self.mpc.reset(seed, goal=self.goal)
        self.strategy = None
        self.subgoal = None
        self.finishing = False

    def _commit(self, pose, index, strategy, subgoal):
        self.subgoal = subgoal.copy()
        self.strategy = strategy
        self.started = index
        self.last_gain = index
        self.best_error = _error(pose, subgoal)
        # Reach a waypoint to coarse tolerance, reserving exact placement for E.
        self.tolerance = min(26.0, max(9.0, self.best_error * 0.22))

    def _event(self, pose, index, remaining):
        if self.strategy is None:
            return "start"
        if self.finishing:
            # Hysteresis keeps small oscillations from restarting the controller.
            return "lost_alignment" if remaining > 48 else None
        if remaining <= 26:
            return "fine_alignment"
        error = _error(pose, self.subgoal)
        if self.strategy != "E" and error <= self.tolerance:
            return "waypoint_reached"
        if error < self.best_error - 2:
            self.best_error = error
            self.last_gain = index
        # A productive approach may require circling the T before the first push.
        # Wait for an entire contact-search cycle before declaring a stall.
        idle = index - self.last_gain
        if idle >= 10 and error > self.best_error + 40:
            return "diverging"
        if idle >= 36:
            return "stalled"
        return None

    def step(self, obs, index):
        pose = np.asarray(obs[2:5], dtype=float)
        remaining = _error(pose, self.goal)
        reason = self._event(pose, index, remaining)
        previous = self.strategy
        allowed = ""
        chosen = None
        if reason is not None:
            self.finishing = remaining <= 26
            if self.finishing:
                # No intermediate pose is needed in the precision region.
                # Record this deterministic hand-off separately from a model call.
                self._commit(pose, index, "E", self.goal)
            else:
                options = _options(pose, self.goal)
                if reason in ("stalled", "diverging") and len(options) > 2:
                    options.pop(previous, None)
                allowed = "".join(options)
                if len(options) == 1:
                    self._commit(pose, index, "E", self.goal)
                else:
                    delta = _center(self.goal) - _center(pose)
                    scene = (
                        f"Event {reason}, previous {previous or 'none'}. "
                        f"Target minus block center ({delta[0]:.0f},{delta[1]:.0f}) px, "
                        f"distance {np.linalg.norm(delta):.0f} px, "
                        f"required clockwise turn {math.degrees(_turn(pose, self.goal)):.0f} deg. "
                        f"Nearest wall clearance {_wall_gap(pose):.0f} px. Choose from {allowed}."
                    )
                    chosen = self.client.choose(PREFIX, scene, allowed)
                    if chosen not in options:
                        raise ValueError(f"Invalid strategy {chosen!r} for {allowed}")
                    self._commit(pose, index, chosen, options[chosen])
        action = self.mpc.act(obs, goal=self.subgoal)
        meta = {
            "llm_call": chosen is not None, "chosen": chosen, "allowed": allowed,
            "strategy": self.strategy, "previous_strategy": previous, "trigger": reason,
            "phase": "fine" if self.finishing else "coarse",
            "subgoal": self.subgoal.tolist(), "goal": self.goal.tolist(),
            "strategy_age": int(index - self.started), "goal_error": float(remaining),
        }
        return action, meta
