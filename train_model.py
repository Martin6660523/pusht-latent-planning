"""Train the PushT joint-embedding predictor, validate on whole held-out episodes."""
import argparse
import copy
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from filelock import FileLock
from threadpoolctl import threadpool_limits

from world_model import BOARD_CENTER, CHECKPOINT, EMBED_DIM, LatentDynamics


def previous_inputs(obs, action, episode):
    previous_dp = np.zeros((len(obs), 2), np.float32)
    previous_error = np.zeros_like(previous_dp)
    links = np.flatnonzero((episode[1:] == episode[:-1])) + 1
    previous_dp[links] = (obs[links, :2] - obs[links - 1, :2]) / 100
    previous_error[links] = (action[links - 1] - obs[links - 1, :2]) / 100
    return previous_dp, previous_error


def build_weights(device):
    weights = torch.nn.ParameterDict()
    for prefix, widths in (("e", [9, 32, 32, EMBED_DIM]),
                           ("d", [15 + EMBED_DIM, 80, 80, 3 + EMBED_DIM])):
        for i, (nin, nout) in enumerate(zip(widths, widths[1:])):
            w = torch.empty(nin, nout)
            torch.nn.init.xavier_uniform_(w, gain=.25 if i == 2 and prefix == "d" else 1)
            weights[f"{prefix}{i}w"] = torch.nn.Parameter(w)
            weights[f"{prefix}{i}b"] = torch.nn.Parameter(torch.zeros(nout))
    weights["readout"] = torch.nn.Parameter(torch.randn(EMBED_DIM, 9) * .1)
    weights["pusher"] = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
    return weights.to(device)


@contextmanager
def atomic_file(path):
    """Keep the previous checkpoint usable if the machine is interrupted during a write."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     delete=False) as handle:
        temp = Path(handle.name)
    try:
        with temp.open("wb") as stream:
            yield stream
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_split(obs, action, next_obs, episode, val_ids):
    rows = len(episode)
    if (not rows or episode.ndim != 1 or not np.issubdtype(episode.dtype, np.integer)
            or obs.shape != (rows, 5) or next_obs.shape != (rows, 5)
            or action.shape != (rows, 2)):
        raise ValueError("Expected aligned state, action and integer episode arrays.")
    if not all(np.isfinite(x).all() for x in (obs, action, next_obs)):
        raise ValueError("Dataset contains non-finite state or action values.")
    starts = np.r_[True, episode[1:] != episode[:-1]]
    ids = episode[starts]
    if len(np.unique(ids)) != len(ids):
        raise ValueError("The rows of each episode must be stored contiguously.")
    if (val_ids.ndim != 1 or not np.issubdtype(val_ids.dtype, np.integer)
            or not 0 < len(val_ids) < len(ids) or len(np.unique(val_ids)) != len(val_ids)
            or not np.isin(val_ids, ids).all()):
        raise ValueError("Invalid held-out episode list in dataset.")
    return ids, np.isin(episode, val_ids)


def validate(export, obs, ac, nx, episode, dp, prev, val_rows):
    model = LatentDynamics(export)
    metrics = {}
    for horizon in (1, 3, 6):
        starts = val_rows[val_rows + horizon <= len(obs)]
        starts = starts[episode[starts] == episode[starts + horizon - 1]]
        if not len(starts):
            continue
        totals = np.zeros(5, dtype=np.float64)
        def angle_error(a, b):
            return np.abs(np.rad2deg(np.arctan2(np.sin(a - b), np.cos(a - b))))
        for offset in range(0, len(starts), 2048):
            idx = starts[offset:offset + 2048]
            z = model.encode(obs[idx], dp[idx], prev[idx])
            for j in range(horizon):
                z = model.predict(z, ac[idx + j])
            actual = nx[idx + horizon - 1]
            angle = np.arctan2(z[:, 5], z[:, 4])
            errors = (
                np.linalg.norm(z[:, 2:4] * 100 - actual[:, 2:4], axis=1),
                np.linalg.norm(obs[idx, 2:4] - actual[:, 2:4], axis=1),
                angle_error(angle, actual[:, 4]), angle_error(obs[idx, 4], actual[:, 4]),
                np.linalg.norm(z[:, :2] * 100 - actual[:, :2], axis=1))
            totals += [values.sum(dtype=np.float64) for values in errors]
        keys = ("block_position_mae_px", "static_position_mae_px", "block_angle_mae_deg",
                "static_angle_mae_deg", "pusher_position_mae_px")
        metrics[str(horizon)] = dict(windows=len(starts), **dict(zip(keys, (totals / len(starts)).tolist())))
    return metrics


def train(args):
    start = time.perf_counter()
    device = torch.device(args.device)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    with np.load(args.data) as ds:
        obs, ac, nx, episode = (ds[k] for k in ("obs", "action", "next_obs", "episode"))
        val_ids = ds["validation_episode_ids"]
    all_episodes, is_val = check_split(obs, ac, nx, episode, val_ids)
    dp, prev = previous_inputs(obs, ac, episode)
    train_ids, val_rows = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    error = (ac - obs[:, :2]) / 100
    dp_next = (nx[:, :2] - obs[:, :2]) / 100
    # Identify the agent's linear servo from training transitions. Body dynamics
    # are learned separately by the nonlinear action-conditioned predictor.
    x = np.stack((error[train_ids], dp[train_ids], prev[train_ids]), -1).reshape(-1, 3)
    coeff = np.linalg.lstsq(x, dp_next[train_ids].reshape(-1), rcond=None)[0]
    del x
    weights = build_weights(device)
    with torch.no_grad():
        weights["pusher"].copy_(torch.as_tensor(coeff))
    ema = copy.deepcopy(weights)
    ema.requires_grad_(False)
    model, teacher = LatentDynamics(weights, torch), LatentDynamics(ema, torch)
    opt = torch.optim.AdamW(weights.parameters(), lr=.002, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=.00015)
    O, A, N, D, P, DN, E = [
        torch.as_tensor(a, dtype=torch.float32, device=device)
        for a in [obs, ac, nx, dp, prev, dp_next, error]]
    moving = (np.linalg.norm(nx[:, 2:4] - obs[:, 2:4], axis=1) > .5)
    hmax = 3
    whole = np.arange(max(0, len(episode) - hmax + 1))
    whole = whole[(episode[whole] == episode[whole + hmax - 1]) & ~is_val[whole]]
    contact = whole[moving[whole] | moving[whole + 1] | moving[whole + 2]]
    if not len(whole) or not len(contact):
        raise ValueError("Training requires contiguous three-step trajectories and some object motion.")

    def geometry_targets(z):
        p, b, c, s = z[:, :2], z[:, 2:4], z[:, 4:5], z[:, 5:6]
        rel = model.local(p - b, c, s)
        vel = model.local(z[:, 6:8], c, s)
        return model.cat(rel * .4, model.rect_dist(rel) * .4, vel, (b - BOARD_CENTER) * .4, c, s).tanh()

    meta = dict(dataset_sha256=sha256(args.data), steps=args.steps, seed=args.seed, batch=args.batch,
                device_type=device.type, torch_version=str(torch.__version__), numpy_version=np.__version__,
                trainer_sha256=sha256(Path(__file__)),
                dynamics_sha256=sha256(Path(__file__).with_name("world_model.py")))
    restart = args.out.with_suffix(".train.pt")
    first = 0
    previous_seconds = 0.0
    history = []
    if restart.exists() and args.resume:
        saved = torch.load(restart, map_location="cpu", weights_only=True)
        if saved["meta"] != meta:
            raise ValueError("Training settings, inputs or source differ from this restart checkpoint.")
        weights.load_state_dict(saved["weights"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["scheduler"])
        rng.bit_generator.state = saved["rng"]
        first, history, previous_seconds = saved["step"], saved["history"], saved["seconds"]
        if not 0 <= first <= args.steps:
            raise ValueError("Invalid restart update number.")
        print(f"Resuming from completed update {first}/{args.steps}", flush=True)
        del saved
    elif restart.exists() or args.out.exists() or args.out.with_suffix(".json").exists():
        raise FileExistsError("Output exists. Resume the matching checkpoint or use another --out path.")
    for update in range(first, args.steps):
        batch = args.batch
        sample = np.r_[rng.choice(whole, batch // 2), rng.choice(contact, batch - batch // 2)]
        idx = torch.as_tensor(sample, device=device)
        z = model.encode(O[idx], D[idx], P[idx])
        # Auxiliary reconstruction anchors the learned embedding to observable
        # geometry and prevents the constant-embedding solution.
        loss = .05 * (z[:, 10:] @ weights["readout"] - geometry_targets(z)).square().mean()
        h = 1 if update < args.steps // 2 else hmax
        for j in range(h):
            ii = idx + j
            pred = model.predict(z, A[ii])
            with torch.no_grad():
                target = teacher.encode(N[ii], DN[ii], E[ii])
            pose = (pred[:, 2:6] - target[:, 2:6]).square().mean()
            latent = (pred[:, 10:] - target[:, 10:]).square().mean()
            loss = loss + (16 * pose + .20 * latent) / h
            z = pred
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights.parameters(), 2)
        opt.step()
        schedule.step()
        with torch.no_grad():
            for key in weights:
                if key.startswith("e"):
                    ema[key].lerp_(weights[key], .015)
        if (update + 1) % 200 == 0 or update + 1 == args.steps:
            value = float(loss.detach())
            history.append([update + 1, value])
            print(f"Iteration {update + 1}/{args.steps} loss {value:.6f}", flush=True)
        if (update + 1) % args.checkpoint_every == 0 or update + 1 == args.steps:
            state = dict(meta=meta, step=update + 1, weights=weights.state_dict(), ema=ema.state_dict(),
                         optimizer=opt.state_dict(), scheduler=schedule.state_dict(), history=history,
                         rng=rng.bit_generator.state, seconds=previous_seconds + time.perf_counter() - start)
            with atomic_file(restart) as handle:
                torch.save(state, handle)

    export = {k: v.detach().cpu().numpy() for k, v in weights.items() if k != "readout"}
    metrics = validate(export, obs, ac, nx, episode, dp, prev, val_rows)
    with atomic_file(args.out) as handle:
        np.savez_compressed(handle, **export)
    facts = dict(seed=args.seed, training_steps=args.steps, batch=args.batch,
                 optimizer="AdamW", device=str(device), gpu=torch.cuda.get_device_name(device)
                 if device.type == "cuda" else None, torch_version=str(torch.__version__),
                 checkpoint_sha256=sha256(args.out), dataset_sha256=meta["dataset_sha256"],
                 trainable_parameters=sum(w.numel() for w in weights.values() if w.requires_grad),
                 inference_parameters=sum(w.size for w in export.values()),
                 representation="10 pose/motion anchors and 12 learned coordinates",
                 training_rows=len(train_ids), validation_rows=len(val_rows),
                 training_episodes=len(all_episodes)-len(val_ids), validation_episodes=len(val_ids),
                 validation_episode_ids=val_ids.tolist(),
                 pusher_coefficients=coeff.tolist(), history=history, heldout=metrics,
                 elapsed_seconds=round(previous_seconds + time.perf_counter()-start, 2))
    with atomic_file(args.out.with_suffix(".json")) as handle:
        handle.write(json.dumps(facts, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/pusht_data.npz"))
    p.add_argument("--out", type=Path, default=CHECKPOINT)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=72)
    p.add_argument("--resume", action="store_true", help="Continue a matching restart file when present.")
    p.add_argument("--checkpoint-every", type=int, default=1000)
    args = p.parse_args()
    if args.steps < 1 or args.batch < 2 or args.checkpoint_every < 1 or args.seed < 0:
        p.error("Require positive --steps and --checkpoint-every, --batch >= 2 and --seed >= 0.")
    if args.out.suffix != ".npz":
        p.error("--out must be a .npz inference checkpoint.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.out.with_suffix(".train.lock")), timeout=0), threadpool_limits(limits=3):
        train(args)
