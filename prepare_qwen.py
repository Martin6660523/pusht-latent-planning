"""Download the two official Q4_K_M shards and verify their complete contents."""
import argparse
import hashlib
import subprocess
from pathlib import Path


REPOSITORY = "Qwen/Qwen2.5-7B-Instruct-GGUF"
REVISION = "bb5d59e06d9551d752d08b292a50eb208b07ab1f"
MODEL_ID = f"{REPOSITORY}@{REVISION}:Q4_K_M"
SHARDS = [
    ("qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf", 3993201344,
     "dfce12e3862a5283ccfb88221b48480e58745165de856439950d0f22590580db",
     "a6df5b898bfd48f46cbc7ec856fba0c4b9d0a34c"),
    ("qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf", 689872288,
     "539cf93f78e887edea1c04e2d7d8cdaca9d01dae9c9025bcb8accbe29df3d72a",
     "9532e0c95f30394d0bb1e3c9ca422dbadb4f0da9"),
]


def matches(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, size, expected, ms_revision in SHARDS:
        destination = folder / name
        if matches(destination, size, expected):
            continue
        partial = folder / (name + ".part")
        urls = [
            f"https://modelscope.cn/models/{REPOSITORY}/resolve/{ms_revision}/{name}",
            f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{name}",
        ]
        for url in urls:
            if partial.exists() and partial.stat().st_size >= size:
                if matches(partial, size, expected):
                    partial.replace(destination)
                    break
                partial.unlink()
            print(f"Downloading {name} from {url.split('/')[2]}", flush=True)
            command = ["curl", "--fail", "--location", "--show-error", "--silent",
                       "--retry", "2", "--connect-timeout", "15", "--speed-limit", "1024",
                       "--speed-time", "90", "--continue-at", "-", "--output", str(partial), url]
            result = subprocess.run(command)
            if result.returncode == 33:  # This mirror does not accept HTTP Range.
                partial.unlink(missing_ok=True)
                result = subprocess.run(command)
            if result.returncode == 0 and matches(partial, size, expected):
                partial.replace(destination)
                break
        else:
            raise RuntimeError(f"Could not download a verified copy of {name}. Rerun to resume.")
    return folder / SHARDS[0][0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
