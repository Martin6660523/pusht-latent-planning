"""PushT with independently sampled, physically legal start and target poses."""
import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
import gym_pusht  # noqa: F401 -- registers gym_pusht/PushT-v0
import numpy as np
from shapely.geometry import LineString, Point, Polygon


# Kept for the original fixed-goal reference; random episodes use PushT.goal.
GOAL = np.array([256., 256., np.pi / 4])
T_VERTICES = np.array([[-60, 0], [60, 0], [60, 30], [15, 30],
                       [15, 120], [-15, 120], [-15, 30], [-60, 30]], dtype=float)
BLOCK_COG = np.array([0., 45.])
# The interior surfaces of the official walls are at coordinates 7 and 504.
BOARD_LOW, BOARD_HIGH = 9., 502.
PUSHER_RADIUS = 15.


class PushT:
    def __init__(self, render_size=384):
        self.gym = gym.make("gym_pusht/PushT-v0", obs_type="state", render_mode="rgb_array",
                            visualization_width=render_size, visualization_height=render_size)

    @property
    def goal(self):
        """The same physical target used by the simulator for reward and rendering."""
        return self.gym.unwrapped.goal_pose

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        block, block_polygon = sample_block_pose(rng)
        while True:
            goal, goal_polygon = sample_block_pose(rng)
            initial_coverage = block_polygon.intersection(goal_polygon).area / goal_polygon.area
            if initial_coverage <= self.gym.unwrapped.success_threshold:
                break
        while True:
            agent = rng.uniform(BOARD_LOW + PUSHER_RADIUS, BOARD_HIGH - PUSHER_RADIUS, 2)
            if block_polygon.distance(Point(agent)) > PUSHER_RADIUS + 1:
                break
        # gym-pusht sets position before angle; its off-centre pivot shifts the
        # origin. Compensate so the actual rigid body starts at the sampled pose.
        raw_position = block[:2] - BLOCK_COG + rotate(BLOCK_COG, block[2])
        state = np.r_[agent, raw_position, block[2]]
        obs, _ = self.gym.reset(seed=seed, options={"reset_to_state": state})
        self.gym.unwrapped.goal_pose = goal
        self.gym.unwrapped._last_action = None
        return obs.astype(np.float32)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (2,) or not np.isfinite(action).all() or np.any((action < 0) | (action > 512)):
            raise ValueError(f"Expected finite absolute target in [0,512]^2, got {action}")
        obs, reward, success, truncated, info = self.gym.step(action)
        info["truncated"] = bool(truncated)
        return obs.astype(np.float32), float(reward), bool(success), info

    def coverage(self):
        return float(self.gym.unwrapped._get_coverage())

    def render(self):
        return self.gym.render()

    def close(self):
        self.gym.close()


def rotate(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(points) @ np.array([[c, s], [-s, c]])


def sample_block_pose(rng):
    """Sample an unrestricted angle and a uniform legal origin for that angle."""
    angle = rng.uniform(0., 2 * np.pi)
    offsets = rotate(T_VERTICES, angle)
    origin = rng.uniform(BOARD_LOW - offsets.min(axis=0), BOARD_HIGH - offsets.max(axis=0))
    return np.r_[origin, angle], Polygon(offsets + origin)


def _contact_samples():
    points, normals = [], []
    for a, b in zip(T_VERTICES, np.roll(T_VERTICES, -1, axis=0)):
        edge = b - a
        normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
        for f in (0.18, 0.5, 0.82):
            points.append(a + f * edge)
            normals.append(normal)
    return np.array(points), np.array(normals)


CONTACTS, NORMALS = _contact_samples()


def _approach_waypoint(agent, desired, vertices):
    """Find a collision-free waypoint around the T using its expanded outline."""
    polygon = Polygon(vertices)
    obstacle = polygon.buffer(13, join_style="mitre")
    def visible(p, q):
        return not LineString([p, q]).intersects(obstacle)
    if visible(agent, desired):
        return desired
    guide = np.array(polygon.buffer(21, join_style="mitre").exterior.coords[:-1])
    if obstacle.covers(Point(agent)):
        return guide[np.argmin(np.linalg.norm(guide - agent, axis=1))]
    nodes = np.vstack((agent, desired, guide))
    costs = np.full(len(nodes), np.inf)
    first = np.zeros(len(nodes), dtype=int)
    visited = np.zeros(len(nodes), dtype=bool)
    costs[0] = 0
    for _ in nodes:
        i = int(np.argmin(np.where(visited, np.inf, costs)))
        if not np.isfinite(costs[i]):
            break
        if i == 1:
            return nodes[first[i]]
        visited[i] = True
        for j in np.flatnonzero(~visited):
            cost = costs[i] + np.linalg.norm(nodes[j] - nodes[i])
            if cost < costs[j] and visible(nodes[i], nodes[j]):
                costs[j] = cost
                first[j] = j if i == 0 else first[i]
    return desired


class ScriptedPlanner:
    """Geometry-based contact heuristic. It sees the same five numbers as the learned planners."""
    def __init__(self, goal):
        self.goal = np.array(goal, dtype=float, copy=True)
        self.index = None
        self.push_left = 0
        self.age = 0

    def act(self, obs):
        agent, origin, angle = obs[:2], obs[2:4], float(obs[4])
        contacts = rotate(CONTACTS, angle) + origin
        normals = rotate(NORMALS, angle)
        com = rotate([0, 45], angle) + origin
        goal_com = rotate(BLOCK_COG, self.goal[2]) + self.goal[:2]
        angle_error = (self.goal[2] - angle + np.pi) % (2 * np.pi) - np.pi
        error = np.r_[goal_com - com, angle_error * 55]
        arms = contacts - com
        spin = (arms[:, 0] * normals[:, 1] - arms[:, 1] * normals[:, 0]) / 55
        effects = np.column_stack((normals, spin))
        utility = (effects @ error) / np.linalg.norm(effects, axis=1)
        starts = contacts - 24 * normals
        utility -= 0.035 * np.linalg.norm(starts - agent, axis=1)
        utility[np.any((starts < 8) | (starts > 504), axis=1)] -= 1000
        if self.index is None or self.age >= 35:
            self.index = int(np.argmax(utility))
            self.age = 0
        self.age += 1
        i = self.index
        if self.push_left == 0 and np.linalg.norm(agent - starts[i]) < 12:
            self.push_left = 3
        if self.push_left:
            depth = np.clip(np.linalg.norm(error) * .6, 5, 38)
            target = contacts[i] + normals[i] * depth
            self.push_left -= 1
            if self.push_left == 0:
                self.index = None
        else:
            target = _approach_waypoint(agent, starts[i], rotate(T_VERTICES, angle) + origin)
        return np.asarray(np.clip(target, 0, 512), dtype=np.float32)
