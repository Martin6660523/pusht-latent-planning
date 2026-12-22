"""Small action-conditioned joint-embedding model and CEM controller for PushT.

Positions are normalized internally in units of 100 pixels. The representation
retains explicit pose anchors beside a learned embedding. The neural dynamics
predict the next embedding and the pose change, without consulting the simulator.
NumPy loads the exported model. The planner reuses the environment's public T
outline and its collision-free waypoint geometry for a contact proposal.
"""
from pathlib import Path

import numpy as np


# Centre of the 512-pixel board in 100-pixel units, for feature scaling.
BOARD_CENTER = 2.56
CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "pusht_jepa.npz"
EMBED_DIM = 12


class LatentDynamics:
    """The same forward equations are used with NumPy and with training tensors."""

    def __init__(self, params, backend=np):
        self.w = params
        self.xp = backend
        self.numpy = backend is np

    def cat(self, *xs):
        return self.xp.concatenate(xs, axis=-1) if self.numpy else self.xp.cat(xs, dim=-1)

    def clip(self, x, low, high):
        return self.xp.clip(x, low, high)

    def mlp(self, x, prefix):
        for i in range(3):
            x = x @ self.w[f"{prefix}{i}w"] + self.w[f"{prefix}{i}b"]
            if i != 2:
                x = self.xp.maximum(x, np.float32(0)) if self.numpy else x.relu()
        return x

    def local(self, xy, c, s):
        x, y = xy[..., :1], xy[..., 1:2]
        return self.cat(c * x + s * y, -s * x + c * y)

    def world(self, xy, c, s):
        x, y = xy[..., :1], xy[..., 1:2]
        return self.cat(c * x - s * y, s * x + c * y)

    def rect_dist(self, point):
        """Signed L-infinity distance to the union of the two PushT rectangles."""
        x, y = point[..., :1], point[..., 1:2]
        bar = self.xp.maximum(abs(x) - .60, abs(y - .15) - .15)
        leg = self.xp.maximum(abs(x) - .15, abs(y - .75) - .45)
        return self.xp.minimum(bar, leg)

    def encode(self, obs, prev_dp, prev_error):
        angle = obs[..., 4:5]
        p, b = obs[..., :2] / 100, obs[..., 2:4] / 100
        cs = self.cat(self.xp.cos(angle), self.xp.sin(angle))
        c, s = cs[..., :1], cs[..., 1:2]
        rel = self.local(p - b, c, s)
        vel = self.local(prev_dp, c, s)
        geometry = self.cat(rel, self.rect_dist(rel), vel, (b - BOARD_CENTER) * .4, cs)
        embedding = self.xp.tanh(self.mlp(geometry, "e"))
        return self.cat(p, b, cs, prev_dp, prev_error, embedding)

    def predict(self, z, action):
        p, b, c, s = z[..., :2], z[..., 2:4], z[..., 4:5], z[..., 5:6]
        prev_dp, prev_error, emb = z[..., 6:8], z[..., 8:10], z[..., 10:]
        error = action / 100 - p
        k = self.w["pusher"]
        dp = k[0] * error + k[1] * prev_dp + k[2] * prev_error
        rel = self.local(p - b, c, s)
        step = self.local(dp, c, s)
        end = rel + step
        d0, dm, d1 = self.rect_dist(rel), self.rect_dist(rel + .5 * step), self.rect_dist(end)
        nearest = self.xp.minimum(self.xp.minimum(d0, dm), d1)
        # Known silhouette and pusher radius bound the contact region. The neural
        # net learns the displacement and torque inside this region from data.
        gate = self.clip((.28 - nearest) * 9, 0, 1)
        features = self.cat(rel, end, step, self.local(prev_dp, c, s), d0, dm, d1,
                            (b - BOARD_CENTER) * .4, c, s, emb)
        delta = self.mlp(features, "d")
        angle = self.clip(delta[..., 2:3], -1.25, 1.25) * gate
        ca, sa = self.xp.cos(angle), self.xp.sin(angle)
        nc, ns = c * ca - s * sa, s * ca + c * sa
        dc = self.world(delta[..., :2] * gate, c, s)
        # Predict translation of a point midway along the T to decouple rotation
        # from motion of the origin at the top edge.
        nb = b + dc + self.cat(.45 * (ns - s), .45 * (c - nc))
        ne = self.xp.tanh(emb + delta[..., 3:])
        return self.cat(p + dp, nb, nc, ns, dp, error, ne)


def score_pose(z, goal):
    """Mean squared distance of corresponding T landmarks in predicted and goal poses."""
    b, c, s = z[:, 2:4], z[:, 4], z[:, 5]
    gc, gs = np.cos(goal[2]), np.sin(goal[2])
    d = b - goal[:2] / 100
    # Mean local landmark offset is (0,.45). Central second moment is .399.
    cx = d[:, 0] - .45 * (s - gs)
    cy = d[:, 1] + .45 * (c - gc)
    return np.sqrt(cx * cx + cy * cy + .399 * ((s - gs) ** 2 + (c - gc) ** 2) + 1e-8)


class MPCPlanner:
    def __init__(self, checkpoint=None, seed=0, horizon=6, population=80,
                 iterations=2, device="cpu"):
        if device != "cpu":
            raise ValueError("The exported NumPy planner runs on CPU.")
        if horizon < 1 or population < 8 or iterations < 1:
            raise ValueError("Require horizon >= 1, population >= 8 and iterations >= 1.")
        with np.load(checkpoint or CHECKPOINT) as data:
            self.dynamics = LatentDynamics({k: data[k] for k in data.files})
        self.horizon, self.population, self.iterations = horizon, population, iterations
        self.reset(seed)

    def reset(self, seed=0, goal=None):
        self.rng = np.random.default_rng(seed)
        self.goal = None if goal is None else self._checked_goal(goal)
        self.planned_goal = None
        self.last_p = None
        self.last_error = np.zeros(2, np.float32)
        self.warm = None
        self.face = None
        self.face_age = 0
        self.push_steps = 0

    @staticmethod
    def _checked_goal(goal):
        pose = np.asarray(goal, dtype=np.float32)
        if pose.shape != (3,) or not np.isfinite(pose).all():
            raise ValueError("A goal requires three finite values: x, y and angle in radians.")
        return pose.copy()

    def _guide(self, obs, goal):
        from pusht_env import CONTACTS, NORMALS, T_VERTICES, rotate, _approach_waypoint
        p, b, theta = obs[:2], obs[2:4], obs[4]
        com = b + rotate([0, 45], theta)
        target_com = goal[:2] + rotate([0, 45], goal[2])
        contact = rotate(CONTACTS, theta) + b
        normal = rotate(NORMALS, theta)
        arms = contact - com
        torque = (arms[:, 0] * normal[:, 1] - arms[:, 1] * normal[:, 0]) / 55
        wrench = np.column_stack((normal, torque))
        angle_error = (goal[2] - theta + np.pi) % (2 * np.pi) - np.pi
        desired = np.r_[target_com - com, angle_error * 55]
        merit = (wrench @ desired) / np.linalg.norm(wrench, axis=1)
        starts = contact - normal * 24
        merit -= .04 * np.linalg.norm(starts - p, axis=1)
        merit[np.any((starts < 8) | (starts > 504), axis=1)] -= 1000
        if self.face is None or self.face_age >= 30:
            self.face = int(np.argmax(merit))
            self.face_age = 0
        self.face_age += 1
        i = self.face
        if self.push_steps == 0 and np.linalg.norm(p - starts[i]) < 15:
            self.push_steps = 3
        push = contact[i] + normal[i] * np.clip(np.linalg.norm(desired) * .5, 4, 35)
        pushing = self.push_steps > 0
        if pushing:
            waypoint = push
            self.push_steps -= 1
            if self.push_steps == 0:
                self.face = None
        else:
            waypoint = _approach_waypoint(p, starts[i], rotate(T_VERTICES, theta) + b)
        return np.clip(waypoint, 0, 512), np.clip(starts[i], 0, 512), np.clip(push, 0, 512), pushing

    def _proposals(self, obs, goal, guide):
        """Sample smooth approach-and-push trajectories, including tangential pushes."""
        n, h, rng = self.population, self.horizon, self.rng
        p = obs[:2]
        center = obs[2:4] + 45 * np.array([-np.sin(obs[4]), np.cos(obs[4])])
        target = goal[:2] + 45 * np.array([-np.sin(goal[2]), np.cos(goal[2])])
        angle = np.arctan2(*(target - center)[::-1])
        headings = rng.uniform(-np.pi, np.pi, n)
        heads_near_goal = n // 2
        headings[:heads_near_goal] = angle + rng.normal(0, .75, heads_near_goal)
        forward = np.column_stack((np.cos(headings), np.sin(headings)))
        normal = forward[:, ::-1] * [-1, 1]
        contacts = center + normal * rng.uniform(-50, 50, (n, 1))
        approach = contacts - forward * rng.uniform(42, 90, (n, 1))
        push = contacts + forward * rng.uniform(15, 115, (n, 1))
        time = np.arange(h)[None, :, None]
        switch = rng.integers(0, h + 1, (n, 1, 1))
        seq = np.where(time < switch, approach[:, None, :], push[:, None, :])
        # Local short moves are useful for fine alignment close to the goal.
        count = max(n // 5, 1)
        seq[-count:] = p + np.cumsum(rng.normal(0, 36, (count, h, 2)), axis=1)
        if self.warm is not None:
            nearby = max(n // 6, 1)
            seq[:nearby] = self.warm + rng.normal(0, 24, (nearby, h, 2))
            seq[0] = self.warm
        waypoint, start, push, pushing = guide
        count = max(4, n // 3)
        start_at = rng.integers(1, h + 1, (count, 1, 1))
        push_at = start_at + rng.integers(0, max(1, h // 2), (count, 1, 1))
        guided = np.where(time < start_at, waypoint, np.where(time < push_at, start, push))
        if pushing:
            guided = np.broadcast_to(push, (count, h, 2))
        variation = rng.normal(0, 11, (count, h, 2))
        variation[0] = 0
        seq[-count:] = guided + variation
        return np.clip(seq, 0, 512).astype(np.float32)

    def _score(self, z0, seq, goal, guide):
        z = np.repeat(z0, len(seq), axis=0)
        accumulated, approach = 0, 0
        for i in range(self.horizon):
            z = self.dynamics.predict(z, seq[:, i])
            err = score_pose(z, goal)
            accumulated += err
            approach += np.linalg.norm(z[:, :2] - guide[0] / 100, axis=1)
        # While the pusher is far away the world model predicts a stationary T.
        # A small smooth approach cost breaks ties among such rollouts.
        t_center = z[:, 2:4] + .45 * np.column_stack((-z[:, 5], z[:, 4]))
        separation = np.linalg.norm(z[:, :2] - t_center, axis=1)
        # Construct the goal embedding with exactly the same predicted pusher
        # position/motion as this candidate. PushT imposes no target pusher pose.
        goal_obs = np.concatenate((z[:, :2] * 100, np.broadcast_to(goal, (len(z), 3))), axis=1)
        goal_latent = self.dynamics.encode(goal_obs, z[:, 6:8], z[:, 8:10])[:, 10:]
        embedding_error = np.sqrt(((z[:, 10:] - goal_latent) ** 2).mean(axis=1))
        approach_weight = .55 if not guide[3] else .15
        return (err + .35 * accumulated / self.horizon + .30 * embedding_error
                + .05 * np.maximum(separation - .65, 0)
                + approach_weight * approach / self.horizon)

    def act(self, obs, goal=None):
        obs = np.asarray(obs, dtype=np.float32)
        if goal is None:
            if self.goal is None:
                raise ValueError("Provide the episode goal to reset() or act().")
            goal = self.goal
        else:
            goal = self._checked_goal(goal)
        if self.planned_goal is not None and not np.array_equal(self.planned_goal, goal):
            # Hybrid control can replace the subgoal while the same object is moving.
            self.warm = self.face = None
            self.face_age = self.push_steps = 0
        self.planned_goal = goal
        p = obs[:2] / 100
        dp = np.zeros_like(p) if self.last_p is None else p - self.last_p
        z0 = self.dynamics.encode(obs[None], dp[None], self.last_error[None])
        guide = self._guide(obs, goal)
        seq = self._proposals(obs, goal, guide)
        for i in range(self.iterations):
            scores = self._score(z0, seq, goal, guide)
            if i + 1 == self.iterations:
                break
            k = max(4, self.population // 8)
            elite = seq[np.argpartition(scores, k)[:k]]
            mean, std = elite.mean(axis=0), np.maximum(elite.std(axis=0), 10)
            seq = np.clip(self.rng.normal(mean, std, seq.shape), 0, 512).astype(np.float32)
            seq[:k] = elite
        best = seq[scores.argmin()]
        action = best[0].copy()
        self.warm = np.concatenate((best[1:], best[-1:]))
        self.last_error = action / 100 - p
        self.last_p = p.copy()
        return action
