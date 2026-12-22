"""Collect random-goal PushT transitions with a predefined whole-episode split."""
import argparse
from pathlib import Path
import tempfile

import numpy as np

from pusht_env import CONTACTS, NORMALS, PushT, ScriptedPlanner, rotate


def trajectory(env, obs, steps, seed, kind):
    # Generate actions from a separate RNG stream from the episode layout.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    scripted = ScriptedPlanner(goal=env.goal)
    point = None
    for t in range(steps):
        if kind == 0:
            action = scripted.act(obs)
        elif kind == 1:
            if t % 4 == 0:
                point = np.clip(obs[:2] + rng.normal(0, 80, 2), 0, 512)
            action = point
        else:
            # Pick a new face every twelve controls. Move to a point behind the
            # face, then push through it; include oblique pushes and misses.
            phase = t % 12
            if phase == 0:
                i = rng.integers(len(CONTACTS))
                normal = rotate(NORMALS[i], obs[4])
                contact = rotate(CONTACTS[i], obs[4]) + obs[2:4]
                tangent = np.array([-normal[1], normal[0]])
                start = contact - normal * rng.uniform(19, 85)
                end = contact + normal * rng.uniform(6, 114) + tangent * rng.normal(0, 24)
            point = start if phase < 5 else end
            action = np.clip(point + rng.normal(0, 3, 2), 0, 512)
        action = np.asarray(action, dtype=np.float32)
        nxt, _, success, info = env.step(action)
        yield obs, action, nxt, info["coverage"]
        obs = nxt
        if success or info["truncated"]:
            break


def generate(output, episodes=10000, steps=96, seed=100000, validation_episodes=1000,
             validation_seed=200000):
    if min(episodes, validation_episodes) < 1 or not 1 <= steps <= 300:
        raise ValueError("Both splits need at least one episode, with 1 to 300 steps.")
    if min(seed, validation_seed) < 0:
        raise ValueError("Episode seeds must be nonnegative.")
    if max(seed, validation_seed) < min(seed + episodes, validation_seed + validation_episodes):
        raise ValueError("Training and validation seeds overlap.")
    seeds = np.r_[np.arange(seed, seed + episodes, dtype=np.int64),
                  np.arange(validation_seed, validation_seed + validation_episodes, dtype=np.int64)]
    capacity = len(seeds) * steps
    # At the standard scale these contiguous arrays need about 60 MB total.
    observations = np.empty((capacity, 5), np.float32)
    following = np.empty_like(observations)
    actions = np.empty((capacity, 2), np.float32)
    coverages = np.empty(capacity, np.float32)
    episode_ids = np.empty(capacity, np.int32)
    episode_goals = np.empty((len(seeds), 3), np.float64)
    episode_policies = np.empty(len(seeds), dtype="U12")
    rows = 0
    env = PushT()
    try:
        for ep, ep_seed in enumerate(seeds):
            obs = env.reset(seed=int(ep_seed))
            episode_goals[ep] = env.goal
            kind = (ep if ep < episodes else ep - episodes) % 7
            episode_policies[ep] = {0: "scripted", 1: "random_walk"}.get(kind, "contact")
            for current, action, nxt, coverage in trajectory(env, obs, steps, int(ep_seed), kind):
                observations[rows], actions[rows], following[rows] = current, action, nxt
                episode_ids[rows], coverages[rows] = ep, coverage
                rows += 1
            if (ep + 1) % 250 == 0:
                print(f"Collected {ep + 1}/{len(seeds)} episodes, {rows} transitions.", flush=True)
    finally:
        env.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".",
                                     suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as handle:
            np.savez_compressed(handle, obs=observations[:rows], action=actions[:rows],
                                next_obs=following[:rows], episode=episode_ids[:rows],
                                coverage=coverages[:rows], episode_goal=episode_goals, episode_seed=seeds,
                                episode_policy=episode_policies,
                                training_episode_ids=np.arange(episodes, dtype=np.int32),
                                validation_episode_ids=np.arange(episodes, len(seeds), dtype=np.int32))
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {rows} transitions from {episodes} training and {validation_episodes} validation "
          f"episodes to {output}. Mean post-action coverage {coverages[:rows].mean():.3f}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/pusht_data.npz"))
    parser.add_argument("--episodes", type=int, default=10000, help="Number of training episodes")
    parser.add_argument("--validation-episodes", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--validation-seed", type=int, default=200000)
    args = parser.parse_args()
    generate(args.output, args.episodes, args.steps, args.seed, args.validation_episodes,
             args.validation_seed)
