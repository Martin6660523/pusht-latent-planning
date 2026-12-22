"""Run the locked PushT benchmark in a fresh Linux workspace. See docs/EVALUATION.md."""

import argparse
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
METHODS = ("A", "B", "C", "rule", "random")
SERVER_REV = "56fc38b9655fbe1869d8bd6cfb269418196cea69"  # llama.cpp b6750
ADDRESS = ("127.0.0.1", 18724)
PINS = {
    "formal.lock.json": "d2596e397fe6e7d9aee0f6238f2b5f2056d73bf9483e63515daafb28efabfdf7",
    "prepare_qwen.py": "5b62819809f00fadc19a239e5114c7e8774beab0b72a3ffc9fb9979242c08924",
}


def digest(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(folder, expected):
    for name, value in expected.items():
        if digest(folder / name) != value:
            raise ValueError(f"Changed input: {folder / name}. Check your checkout and line endings.")


def frozen_files():
    verify(ROOT, PINS)
    lock = read(ROOT / "formal.lock.json")
    if lock["variant"] != "no_examples":
        raise ValueError("The formal prompt selection changed.")
    verify(ROOT, lock["sha256"])
    return {**PINS, **lock["sha256"]}


def split_definition(split, smoke):
    # bench.make_seeds independently reconstructs these from simulator states.
    if split == "formal":
        seeds = [i for i in range(946000, 946201) if i != 946159]
        return {"seeds": seeds, "excluded_initial_ge80": [946159]}
    return {"seeds": list(range(944000, 944001 if smoke else 944020)), "excluded_initial_ge80": []}


def server_command(binary, models):
    from prepare_qwen import SHARDS, matches

    binary = binary.resolve(strict=True)
    identity = subprocess.check_output(
        [str(binary), "--version"], stderr=subprocess.STDOUT, text=True, timeout=30
    )
    if SERVER_REV[:7] not in identity.lower():
        raise ValueError(f"Expected llama-server built from {SERVER_REV}. See docs/EVALUATION.md.")
    for name, size, sha256, _ in SHARDS:
        if not matches(models / name, size, sha256):
            raise ValueError(f"Missing or incorrect Q4_K_M shard: {models / name}")
    return [str(binary), "-m", str((models / SHARDS[0][0]).absolute()),
            "--host", ADDRESS[0], "--port", str(ADDRESS[1]), "--alias", "Qwen2.5-7B-Instruct-Q4_K_M",
            "-ngl", "99", "-c", "2048", "-np", "1", "-t", "4", "--log-disable"]


@contextmanager
def local_server(command):
    # Never reuse a server that may already be serving a different model.
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(ADDRESS)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_ARG_")}
    proc = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError("llama-server stopped during startup.")
            conn = http.client.HTTPConnection(*ADDRESS, timeout=2)
            try:
                conn.request("GET", "/health")
                response = conn.getresponse()
                if response.status == 200 and proc.poll() is None:
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(0.5)
        else:
            raise RuntimeError("The local model did not become ready in 180 seconds.")
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def prepare_workspace(args, pins, command, split):
    out = args.out.resolve()
    if out.is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside the source checkout.")
    manifest = dict(split=args.split, methods=args.methods, smoke=args.smoke, variant="no_examples",
                    runner_sha256=digest(Path(__file__)), inputs=pins,
                    server_sha256=digest(Path(command[0])) if command else None)
    marker = out / "launcher.json"
    if args.resume:
        if read(marker) != manifest:
            raise ValueError("Cannot resume a different experiment. Select a new --out.")
        verify(out, pins)
        run = out / "runs" / args.split
        for path in run.glob("*/*.json"):
            if path.stem.isdecimal() and (
                path.parent.name not in args.methods or int(path.stem) not in split["seeds"]
                or read(path).get("variant") != "no_examples"
            ):
                raise ValueError(f"Unexpected prior trace: {path}")
    else:
        if out.exists():
            raise ValueError("Output already exists. Use a fresh --out or explicitly --resume.")
        out.mkdir(parents=True)
        # bench.py records file hashes relative to the evaluation directory.
        for name in pins:
            (out / name).write_bytes((ROOT / name).read_bytes())
        (out / "splits").mkdir()
        (out / "splits" / (args.split + ".json")).write_text(json.dumps(split), encoding="utf-8")
        marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if read(out / "splits" / (args.split + ".json")) != split:
        raise ValueError("Changed scene list. Select a new --out.")
    return out


def run(args, pins, command):
    # Match the original single-threaded CPU setup before loading NumPy.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(SDL_AUDIODRIVER="dummy", SDL_VIDEODRIVER="dummy")
    import bench

    split = split_definition(args.split, args.smoke)
    out = prepare_workspace(args, pins, command, split)
    os.chdir(out)
    if args.smoke:
        bench.SPLITS["dev"] = (944000, 1)
    # The selected A prompt never reads the training examples. Return the
    # hash-checked frozen text instead of recomputing it from the training set.
    bench.experience = lambda: read(out / "experience.json")["text"]
    sys.argv = ["bench.py", args.split, *args.methods, "--variant", "no_examples"]
    with local_server(command) if command else nullcontext():
        bench.main()

    folder = out / "runs" / args.split
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if ({r["method"] for r in rows} != set(args.methods)
            or any(int(r["n"]) != len(split["seeds"]) for r in rows)
            or any(r["llm_calls"] != r["decisions"] for r in rows if r["method"] == "A")):
        raise RuntimeError("Incomplete run or incorrect per-step language call count.")
    print(f"Completed {len(split['seeds'])} scenes per method. Results: {folder / 'summary.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New directory outside this checkout")
    parser.add_argument("--split", choices=("dev", "formal"), default="dev")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["B"])
    parser.add_argument("--smoke", action="store_true", help="Use just the first development scene")
    parser.add_argument("--resume", action="store_true", help="Continue a matching interrupted run")
    parser.add_argument("--server", type=Path, help="Path to the pinned llama-server executable")
    parser.add_argument("--models", type=Path, help="Directory with both verified Q4_K_M shards")
    parser.add_argument("--check", action="store_true", help="Check frozen inputs and exit before evaluation")
    args = parser.parse_args()
    if args.smoke and args.split != "dev":
        parser.error("Smoke tests may only use the development split.")
    if len(set(args.methods)) != len(args.methods):
        parser.error("Each method must be listed once.")
    if not args.check and not args.out:
        parser.error("Provide --out for a new run.")
    if bool(args.server) != bool(args.models):
        parser.error("Provide --server and --models together.")
    needs_llm = bool(set(args.methods) & {"A", "C"})
    if needs_llm and not args.server:
        parser.error("A and C require --server and --models.")
    if not args.check and not needs_llm and args.server:
        parser.error("Remove --server and --models for CPU-only methods.")
    pins = frozen_files()
    command = server_command(args.server, args.models) if args.server else None
    print(f"Verified {len(pins)} frozen files." + (" Verified llama.cpp and Qwen shards." if command else ""))
    if args.check:
        return
    if not sys.platform.startswith("linux") or not __debug__:
        parser.error("Use Linux and enable Python assertions (do not use -O).")
    run(args, pins, command)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f"Evaluation stopped: {exc}")
