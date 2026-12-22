"""Select a fixed, goal-independent record of measured training transitions."""
from pathlib import Path

import numpy as np


def _centers(obs):
    # PushT stores the bar's origin. Its mass center is (0, 45) in object axes.
    angle = obs[:, 4]
    return obs[:, 2:4] + 45.0 * np.column_stack((-np.sin(angle), np.cos(angle)))


def build(data_file: Path) -> dict:
    """Build once before evaluation. No goal, validation outcome or test query is used."""
    with np.load(data_file, allow_pickle=False) as data:
        train = data["training_episode_ids"]
        seeds = data["episode_seed"]
        policies = data["episode_policy"]
        if (not np.array_equal(np.sort(seeds[train]), np.arange(100000, 110000))
                or np.intersect1d(train, data["validation_episode_ids"]).size):
            raise ValueError("Expected the non-overlapping PushT 10k training split")
        episode = data["episode"]
        rows = np.flatnonzero(np.isin(episode, train))
        obs = data["obs"][rows].astype(np.float64)
        nxt = data["next_obs"][rows].astype(np.float64)
        commands = data["action"][rows] - obs[:, :2]

    center = _centers(obs)
    pusher = obs[:, :2] - center
    motion = nxt[:, :2] - obs[:, :2]
    displacement = _centers(nxt) - center
    angle = np.rad2deg(nxt[:, 4] - obs[:, 4])
    turn = (angle + 180.0) % 360.0 - 180.0

    # Match measured motion as well as command direction. At 10 degrees or
    # less from east, the pusher's vertical offset gives a readable example.
    tolerance = np.tan(np.deg2rad(10.0))
    right = ((commands[:, 0] > 0) & (np.abs(commands[:, 1]) < tolerance * commands[:, 0])
             & (motion[:, 0] > 0) & (np.abs(motion[:, 1]) < tolerance * motion[:, 0]))
    push = right & (pusher[:, 0] < 0) & (displacement[:, 0] > 0.5)
    moved = np.linalg.norm(displacement, axis=1)
    translating = (push & (np.abs(turn) < 1) &
                   (np.abs(displacement[:, 1]) < 0.35 * displacement[:, 0]))
    # Deterministic earliest matching row from each of five distinct episodes.
    filters = {
        "straight": translating & (np.abs(pusher[:, 1]) < 10) & (displacement[:, 0] >= 5),
        "above": push & (pusher[:, 1] < -15) & (turn >= 4),
        "below": push & (pusher[:, 1] > 15) & (turn <= -4),
        "tap": translating & (motion[:, 0] <= 4) & (moved <= 3),
        "clear": ((np.linalg.norm(pusher, axis=1) > 140) & (moved < 0.01)
                  & (np.abs(turn) < 0.01) & (np.linalg.norm(motion, axis=1) > 8)),
    }
    examples = []
    used = set()
    for kind, mask in filters.items():
        match = next((i for i in np.flatnonzero(mask) if int(episode[rows[i]]) not in used), None)
        if match is None:
            raise ValueError(f"No measured training example matched {kind}")
        i = match
        row = int(rows[i])
        ep = int(episode[row])
        used.add(ep)
        examples.append({
            "kind": kind, "episode_id": ep, "seed": int(seeds[ep]),
            "transition_index_zero_based": row, "collector": str(policies[ep]),
            "pusher_minus_block_center_px": pusher[i].tolist(),
            "command_minus_pusher_px": commands[i].tolist(),
            "pusher_motion_px": motion[i].tolist(),
            "block_center_motion_px": displacement[i].tolist(),
            "clockwise_turn_degrees": float(turn[i]),
        })

    straight, above, below, tap, clear = examples
    text = (
        "Measured training examples (one step). Pushing right near center height moved T "
        f"right {straight['block_center_motion_px'][0]:.1f}px with <1 deg turn. "
        f"Pushing right above center turned it CW {above['clockwise_turn_degrees']:.1f} deg; "
        f"below center CCW {-below['clockwise_turn_degrees']:.1f} deg. "
        f"A short tap moved T {np.linalg.norm(tap['block_center_motion_px']):.1f}px. "
        f"Moving {np.linalg.norm(clear['pusher_motion_px']):.1f}px far away left T still."
    )
    return {"text": text, "examples": examples}
