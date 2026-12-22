"""Single-step, geometry-assisted policies sharing one contact executor.

Letters A-L refer to thrust in the T's rotating frame, not to table positions.
Only the rule comparator scores contacts against the goal. The language policy
gets the current errors, fixed action semantics and measured recent changes.
"""
from collections import deque
import heapq
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from pusht_env import (BLOCK_COG, BOARD_HIGH, BOARD_LOW, CONTACTS, NORMALS,
                       PUSHER_RADIUS, T_VERTICES, _approach_waypoint, rotate)


PREFIX = (
    "PushT. Choose ONE allowed letter per servo update. All directions use the "
    "current T's frame: bar on top, stem down. Need = goal minus current center "
    "and shortest required turn. Align both. At SELECT choose a push direction "
    "matching the larger translation, with the required turn. For tiny turns "
    "prefer straight. For large turns favor a matching spin. Contact menu "
    "(straight / clockwise CW / counterclockwise CCW): RIGHT A/B/C, LEFT D/E/F, "
    "DOWN G/H/I, UP J/K/L. A selected contact starts an approach. "
    "During APPROACH choose N to continue around the T; little block motion is "
    "normal until contact. During PUSH choose N to push with adaptive pressure. "
    "M halves the remaining approach or push depth. X/Y/Z tap 1/2/4 px past "
    "tangency when almost aligned. R retreat and choose a different contact "
    "if blocked or pushing away. Report just the letter."
)
SHORT = (
    "Align T. Directions in T frame, stem down. SELECT thrust (straight/CW/CCW): "
    "RIGHT A/B/C; LEFT D/E/F; DOWN G/H/I; UP J/K/L. Match biggest required shift "
    "and turn. APPROACH or PUSH: N continue, M gentler, X/Y/Z tap 1/2/4 px, "
    "R retreat if blocked. One allowed letter only."
)
LOW = BOARD_LOW + PUSHER_RADIUS
HIGH = BOARD_HIGH - PUSHER_RADIUS
DOCKS = CONTACTS - 24.0 * NORMALS
ARMS = CONTACTS - BLOCK_COG
SPIN = (ARMS[:, 0] * NORMALS[:, 1] - ARMS[:, 1] * NORMALS[:, 0]) / 55.0
EFFECTS = np.column_stack((NORMALS, SPIN))
AXIS = {(1, 0): "ABC", (-1, 0): "DEF", (0, 1): "GHI", (0, -1): "JKL"}
TAPS = {"X": 1.0, "Y": 2.0, "Z": 4.0}
LABELS = {key: f"{direction} {spin}"
          for direction, group in zip(("RIGHT","LEFT","DOWN","UP"),("ABC","DEF","GHI","JKL"))
          for key, spin in zip(group, ("straight","clockwise","anticlockwise"))}


def describe(delta,angle,allowed):
    """Describe the goal in the block frame; never assign values to actions."""
    x,y=delta
    (mag,major),(minor,second)=sorted([(abs(x),"RIGHT" if x>=0 else "LEFT"),
                                      (abs(y),"DOWN" if y>=0 else "UP")],reverse=True)
    a=abs(math.degrees(angle))
    level="small" if a<max(6,mag*.34) else "large"
    tilt="clockwise" if angle>=0 else "anticlockwise"
    options="  ".join(k+"="+LABELS[k] for k in allowed)
    return (f"Goal: {major} {mag:.0f}px and {second} {minor:.0f}px. Turn error {level}, "
            f"{tilt} {a:.1f} degrees.\n{options}\nWhich letter best matches {major} with "
            f"{level} {tilt} error? Prefer straight if turn is small. Answer:")


def _contact_types():
    # Ignore inaccessible concave corners, even if the nominal dock is clear.
    outline = Polygon(T_VERTICES)
    result = {}
    for i, point in enumerate(CONTACTS):
        tangent = point - PUSHER_RADIUS * NORMALS[i]
        if outline.distance(Point(tangent)) < PUSHER_RADIUS - 1e-5:
            continue
        column = 0 if abs(SPIN[i]) < .2 else (1 if SPIN[i] > 0 else 2)
        letter = AXIS[tuple(NORMALS[i])][column]
        result.setdefault(letter, []).append(i)
    return dict(sorted(result.items()))


CONTACT_TYPES = _contact_types()


class NoReachableContact(RuntimeError):
    """There is no legal approach point left, including the last attempted one."""


def _route(pusher,dock,vertices):
    """Avoid stitching two off-board corners onto the same clipped waypoint."""
    first=_approach_waypoint(pusher,dock,vertices)
    if np.all((first>=LOW)&(first<=HIGH)):
        return first
    poly=Polygon(vertices)
    obstacle=poly.buffer(13,join_style="mitre")
    corners=poly.buffer(21,join_style="mitre").exterior.coords[:-1]
    nodes=[pusher,dock]
    for corner in np.clip(corners,LOW,HIGH):
        if not obstacle.intersects(Point(corner)) and np.linalg.norm(corner-pusher)>2:
            nodes.append(corner)
    queue=[(0.,0,0)]
    seen=set()
    while queue:
        dist,i,first_id=heapq.heappop(queue)
        if i in seen:
            continue
        if i==1:
            return nodes[first_id]
        seen.add(i)
        for j,point in enumerate(nodes):
            if j in seen or obstacle.intersects(LineString([nodes[i],point])):
                continue
            heapq.heappush(queue,(dist+np.linalg.norm(point-nodes[i]),j,first_id or j))
    return np.clip(first,LOW,HIGH)


def _menu(docks, pusher, excluded):
    """Filter wall/obstacle conflicts. This function never sees the goal."""
    valid = np.all((docks >= LOW) & (docks <= HIGH), axis=1)
    if excluded is not None:
        valid[excluded] = False
    menu = {}
    for code, group in CONTACT_TYPES.items():
        available = [i for i in group if valid[i]]
        if available:
            # Long lever for intentional torque. Prefer a centered push otherwise.
            straight = code in "ADGJ"
            def priority(i):
                leverage = -abs(SPIN[i]) if straight else abs(SPIN[i])
                return leverage - .001 * np.linalg.norm(docks[i] - pusher)
            menu[code] = max(available, key=priority)
    if not menu:
        if excluded is not None:
            return _menu(docks, pusher, None)
        raise NoReachableContact("No accessible contact on this board")
    return menu


def _geometry_rule(menu, docks, pusher, error):
    # Only called by the hand-coded ablation, never to sort the LLM's choices.
    def score(code):
        i = menu[code]
        effect = EFFECTS[i]
        return (effect @ error / np.linalg.norm(effect)
                - .035 * np.linalg.norm(docks[i] - pusher))
    return max(menu, key=score)


def _need(delta, angle):
    x, y = delta
    turn = math.degrees(angle)
    return (f"Need {'RIGHT' if x >= 0 else 'LEFT'} {abs(x):.0f}px, "
            f"{'DOWN' if y >= 0 else 'UP'} {abs(y):.0f}px, "
            f"{'CW' if turn >= 0 else 'CCW'} {abs(turn):.1f}deg.")


class ContactPolicy:
    def __init__(self, mode, client, examples, variant="full"):
        if mode not in ("llm", "rule", "random"):
            raise ValueError(mode)
        self.mode = mode
        self.client = client
        self.prefix = SHORT if variant == "short" else PREFIX
        if variant != "no_examples" and examples:
            self.prefix += " " + examples

    def reset(self, seed, goal):
        self.rng = np.random.default_rng(seed)
        self.goal = np.asarray(goal, dtype=float).copy()
        self.goal_center = self.goal[:2] + rotate(BLOCK_COG, self.goal[2])
        self.goal_shape = Polygon(rotate(T_VERTICES, self.goal[2]) + self.goal[:2])
        self.history = deque(maxlen=3)
        self.previous = None
        self.last_push_face = None
        self.face = None
        self.code = None
        self.excluded = None
        self.push_left = 0
        self.age = 0

    def _record(self, pusher, center, theta, metrics):
        if self.previous is None:
            return False
        old_center, old_theta, old_metrics, last_action = self.previous
        self.history.append(metrics - old_metrics)
        # An ordinary completed approach should transition to a push. Suppress
        # only an exhausted push or a physically immobile, repeated waypoint.
        at_point = np.linalg.norm(pusher - last_action) <= 3.0
        still = (np.linalg.norm(center - old_center) < 1.0 and
                 abs(theta - old_theta) < math.radians(1))
        return bool(at_point and still)

    def _release(self, exclude=False):
        self.excluded = self.face if exclude else None
        self.face = self.code = None
        self.age = self.push_left = 0

    def step(self, obs, index):
        obs = np.asarray(obs, dtype=float)
        pusher, origin, theta = obs[:2], obs[2:4], obs[4]
        vertices = rotate(T_VERTICES, theta) + origin
        center = origin + rotate(BLOCK_COG, theta)
        delta = rotate(self.goal_center - center, -theta)
        angle = (self.goal[2] - theta + math.pi) % (2 * math.pi) - math.pi
        error = np.r_[delta, 55.0 * angle]
        residual = float(np.linalg.norm(error))
        coverage = Polygon(vertices).intersection(self.goal_shape).area / self.goal_shape.area
        metrics = np.array([np.linalg.norm(delta), abs(math.degrees(angle)), 100 * coverage])
        quiet = self._record(pusher, center, theta, metrics)
        stalled = len(self.history) == 3 and all(
            d[0] >= -.5 and d[1] >= -.5 and d[2] <= .25 for d in self.history)
        if quiet and self.last_push_face is not None:
            self._release()
            self.excluded = self.last_push_face
        docks = rotate(DOCKS, theta) + origin
        if self.face is not None:
            dock = docks[self.face]
            if not self.push_left and np.linalg.norm(pusher - dock) < 12:
                self.push_left = 3
            invalid = not self.push_left and np.any((dock < LOW) | (dock > HIGH))
            if self.age >= 35 or invalid:
                self._release(exclude=True)

        phase = "SELECT"
        approach = None
        if self.face is not None:
            if self.push_left:
                phase = "PUSH"
            else:
                phase = "APPROACH"
                approach = _route(pusher, docks[self.face], vertices)
                if quiet and np.linalg.norm(approach - self.previous[3]) < 3:
                    self._release(exclude=True)
                    phase = "SELECT"
        if phase == "SELECT":
            menu = _menu(docks, pusher, self.excluded)
            if quiet and stalled:
                # Some different contacts map to the same, clipped waypoint.
                # Eliminate stationary approaches independently of goal error.
                movable={k:i for k,i in menu.items() if np.linalg.norm(pusher-docks[i])<12
                         or np.linalg.norm(_route(pusher,docks[i],vertices)-pusher)>3}
                if movable:
                    menu=movable
                elif min(np.min(pusher-LOW),np.min(HIGH-pusher))<4:
                    # Fully pinched against a wall. With no reachable approach
                    # choose one of three inward motions, in table coordinates.
                    axis=int(np.argmax(np.abs(pusher-(LOW+HIGH)/2)))
                    inward=np.zeros(2)
                    inward[axis]=1 if pusher[axis]<(LOW+HIGH)/2 else -1
                    tangent=np.array([-inward[1],inward[0]])
                    offsets={"N":inward*24,"M":inward*18+tangent*30,"R":inward*18-tangent*30}
                    scene=(f"PINNED against wall. All approaches blocked. {_need(delta,angle)} "
                           "N push inward, M slide clockwise inward, R slide counterclockwise inward. Choose N, M or R.")
                    if self.mode=="llm":
                        choice=self.client.choose(self.prefix,scene,"NMR")
                    else:
                        choice="NMR"[int(self.rng.integers(3))] if self.mode=="random" else "N"
                    action=np.clip(pusher+offsets[choice],LOW,HIGH).astype(np.float32)
                    self.previous=(center,theta,metrics,action)
                    self.last_push_face=None
                    return action,dict(phase="PINNED",operation="unpin",allowed="NMR",chosen=choice,
                                       llm_call=self.mode=="llm",scene=scene,stalled=True,
                                       coverage_before=coverage,face=None,depth=None)
            allowed = "".join(menu)
        else:
            allowed = "NMR"
            if phase == "PUSH" and residual < 35:
                allowed += "XYZ"
        scene = f"{phase} {_need(delta, angle)} Coverage {100*coverage:.1f}%."
        if self.face is not None:
            scene += f" Contact {self.code}, dock gap {np.linalg.norm(pusher-docks[self.face]):.0f}px."
        if self.history:
            changes = " ".join(f"{t[0]:+.1f}/{t[1]:+.1f}/{t[2]:+.1f}" for t in self.history)
            scene += f" Recent distance/angle-error/coverage changes: {changes}."
        if stalled:
            scene += " No block progress in 3 steps."
        if phase=="SELECT":
            scene += "\n"+describe(delta,angle,allowed)
        else:
            scene += f" Allowed {allowed}."
        if self.mode == "llm":
            choice = self.client.choose(self.prefix, scene, allowed)
        elif self.mode == "random":
            choice = allowed[int(self.rng.integers(len(allowed)))]
        else:
            choice = _geometry_rule(menu, docks, pusher, error) if phase == "SELECT" else "N"
        if len(choice) != 1 or choice not in allowed:
            raise ValueError(f"Invalid contact choice {choice!r} for {allowed}")

        if phase == "SELECT":
            self.face = menu[choice]
            self.code = choice
            self.excluded = None
            if np.linalg.norm(pusher - docks[self.face]) < 12:
                self.push_left = 3
            else:
                approach = _route(pusher, docks[self.face], vertices)
        i = self.face
        self.age += 1
        normal = rotate(NORMALS[i], theta)
        contact = rotate(CONTACTS[i], theta) + origin
        depth = None
        if choice == "R":
            action = pusher - normal * 22 if self.push_left else pusher + .25 * (pusher - center)
            operation = "retreat"
            self._release(exclude=True)
        elif self.push_left:
            operation = "fine" if residual < 35 else "push"
            # Measure requested penetration from where the pusher circle first
            # touches the T. A fixed surface target overdrives close alignments.
            depth = max(1., .8 * residual) if residual < 35 else PUSHER_RADIUS + min(38., .6 * residual)
            if choice == "M":
                depth *= .5
            if choice in TAPS:
                depth = TAPS[choice]
            action = contact + normal * (depth - PUSHER_RADIUS)
            self.push_left -= 1
            if not self.push_left:
                self._release()
        else:
            operation = "approach"
            action = (pusher + approach) * .5 if choice == "M" else approach
        action = np.clip(action, LOW, HIGH).astype(np.float32)
        self.last_push_face = i if depth is not None else None
        self.previous = (center, theta, metrics, action)
        details = {"phase": phase, "operation": operation, "allowed": allowed, "chosen": choice,
                   "face": i, "depth": depth, "stalled": stalled, "coverage_before": coverage,
                   "llm_call": self.mode == "llm", "scene": scene}
        if phase == "SELECT":
            details["choices"] = menu
        return action, details
