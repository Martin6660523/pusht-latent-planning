"""Validate the 50-scene motion ablation or repeat it with the frozen MPC."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = range(200200, 200250)
NAMES = ("latent", "persistence", "scripted")


def summarize(records):
    if [r["seed"] for r in records] != list(SEEDS):
        raise ValueError("Incorrect ablation split")
    for row in records:
        for name in NAMES:
            result = row["records"][name]
            if result["success"] != (result["best"] > 0.95) or not 1 <= result["steps"] <= 300:
                raise ValueError(f"Invalid record for {row['seed']} and {name}")
    wins = {m: {r["seed"] for r in records if r["records"][m]["success"]} for m in NAMES}
    for name in NAMES:
        print(f"{name:12} {len(wins[name])}/50")
    print("Shared latent and persistence wins:", len(wins["latent"] & wins["persistence"]))
    return wins


def repeat():
    import numpy as np
    from threadpoolctl import threadpool_limits
    from pusht_env import PushT, ScriptedPlanner
    from world_model import LatentDynamics, MPCPlanner
    from run_eval import frozen_files
    frozen_files()

    class PersistenceDynamics(LatentDynamics):
        """Advance the fitted pusher servo and re-encode a stationary T at every rollout step."""

        def predict(self, z, action):
            p = z[..., :2]
            error = action / 100 - p
            k = self.w["pusher"]
            dp = k[0] * error + k[1] * z[..., 6:8] + k[2] * z[..., 8:10]
            next_p = p + dp
            angle = np.arctan2(z[..., 5:6], z[..., 4:5])
            obs = self.cat(next_p * 100, z[..., 2:4] * 100, angle)
            encoded = self.encode(obs, dp, error)
            # Copy the original pose anchors exactly, including their angle encoding.
            return self.cat(next_p, z[..., 2:6], dp, error, encoded[..., 10:])


    class PersistencePlanner(MPCPlanner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.dynamics = PersistenceDynamics(self.dynamics.w)


    runs = []
    with threadpool_limits(limits=1):
        for seed in SEEDS:
            cases, initial = {}, None
            for method in NAMES:
                env = PushT()
                try:
                    obs = env.reset(seed=seed)
                    scene = obs.tolist() + env.goal.tolist()
                    if initial is not None and initial != scene:
                        raise ValueError("Mismatched scenes")
                    initial = scene
                    if method == "scripted":
                        policy = ScriptedPlanner(goal=env.goal)
                    else:
                        planner = MPCPlanner if method == "latent" else PersistencePlanner
                        policy = planner(ROOT / "pusht_jepa.npz", horizon=6)
                        policy.reset(seed, goal=env.goal)
                    peak = env.coverage()
                    for n in range(1, 301):
                        action = np.asarray(policy.act(obs), dtype=np.float32)
                        obs, _, success, info = env.step(action)
                        final = float(info["coverage"])
                        peak = max(peak, final)
                        if success or info.get("truncated", False):
                            break
                    cases[method] = dict(success=bool(success), steps=n, best=float(peak), final=final)
                finally:
                    env.close()
            runs.append(dict(seed=seed, records=cases))
            print(f"Completed {len(runs)}/50", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", type=Path, metavar="NEW_JSON", help="Simulate all 50 held-out scenes")
    out = parser.parse_args().rerun
    if out is None:
        archive = json.loads((ROOT / "Results/persistence.json").read_bytes())
        wins = summarize(archive["per_seed"])
        for method in NAMES:
            if len(wins[method]) != archive["methods"][method]["successes"]:
                raise ValueError(f"Incorrect archived count for {method}")
        return
    if out.exists():
        parser.error("Select a fresh filename.")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = repeat()
    summarize(rows)
    with out.open("x", encoding="utf-8") as f:
        json.dump({"per_seed": rows}, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
