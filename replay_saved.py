"""Verify three paper examples, optionally export their traces and render a movie."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SAMPLES = (946000, 946078, 946092)


def validated_examples():
    with gzip.open(ROOT/"Results/examples.json.gz", "rt", encoding="utf-8") as src:
        records = json.load(src)
    rows = {(r["method"], r["seed"]): r for r in records}
    wanted = {(m, s) for m in "ABC" for s in SAMPLES}
    if len(records) != len(wanted) or set(rows) != wanted:
        raise ValueError("Expected three methods on three paired scenes.")
    found = set()
    with gzip.open(ROOT/"Results/decision_log.jsonl.gz", "rt", encoding="utf-8") as src:
        for line in src:
            log = json.loads(line)
            key = (log["method"], log["seed"])
            if key not in wanted:
                continue
            rec = rows[key]
            states = [[s["action"], s["after"]] for s in rec["steps"]]
            raw = json.dumps(states, separators=(",", ":")).encode()
            if hashlib.sha256(raw).hexdigest() != log["path_hash"]:
                raise ValueError(f"Action or state mismatch for {key}")
            if any(rec[k] != log[k] for k in ["initial", "goal", "stop", "elapsed_ms"]):
                raise ValueError(f"Episode metadata mismatch for {key}")
            times = [[s["ms"], s["end_ms"], s["coverage"]] for s in rec["steps"]]
            if times != [step[:3] for step in log["steps"]]:
                raise ValueError(f"Timing or coverage mismatch for {key}")
            found.add(key)
    if found != wanted:
        raise ValueError("Missing matching traces in the score archive.")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SAMPLES, default=SAMPLES[0])
    p.add_argument("--render", action="store_true", help="Also run replay.py with the optional figure packages")
    p.add_argument("--check", action="store_true", help="Verify the nine traces only")
    args = p.parse_args()
    rows = validated_examples()
    print("Verified 9 trajectories against the archived decisions.")
    if args.check:
        return
    base = ROOT / "build" / ("scene-" + str(args.seed))
    base.mkdir(exist_ok=True, parents=True)
    (base / "protocol.json").write_text(json.dumps({"seeds": [args.seed]}), encoding="utf-8")
    for method in "ABC":
        rec = rows[method, args.seed]
        (base / method).mkdir(exist_ok=True)
        (base / method / f"{args.seed}.json").write_text(json.dumps(rec), encoding="utf-8")
        print(f"{method}: {len(rec['steps']):3d} steps, {rec['elapsed_ms']/1000:.3f} s, peak {rec['peak']:.2%}")
    if args.render:
        subprocess.run([sys.executable, str(ROOT/"replay.py"), str(base)], check=True)
    print(f"Written under {base}")


if __name__ == "__main__":
    main()

