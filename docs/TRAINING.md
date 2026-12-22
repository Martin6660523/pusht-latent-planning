# Train the PushT world model

The released [checkpoint](../pusht_jepa.npz) and [training record](../Results/training.json) come from one training run with seed 72. Use the release checkpoint for the reported comparison. The commands below train a separate predictor from simulated transitions, validate it, and save it under `build/train-72/`. They do not load Qwen or require a hosted inference service.

## Environment

Run the commands in Bash from the repository root. The training host ran Linux x86-64, Python 3.12.3, PyTorch 2.8.0+cu128 and CUDA 12.8 on one NVIDIA RTX PRO 6000 Blackwell Server Edition. The export and validation took place in the training script. Its recorded elapsed time of 761.2 seconds includes optimization and validation but excludes data collection. The formal comparison later used a different host, with CPU inference for the exported world model.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0
python -m pip install -r requirements-training.txt
python -m pip check
python -c "import gym_pusht, torch; print(torch.__version__, torch.cuda.is_available())"
```

For a CPU run, select the `https://download.pytorch.org/whl/cpu` index instead and use `--device cpu` below. The recorded run used CUDA. A headless Linux host still needs the native libraries required by OpenCV and Pygame. On Ubuntu a missing `libGL.so.1` commonly means the host needs `libgl1`. Set `SDL_VIDEODRIVER=dummy` if the machine has no display.

The pinned simulator dependencies in [requirements.txt](../requirements.txt) follow the recorded training environment. The original package list referenced a machine-local build of pycparser, so this environment uses version 2.23 from the project's Linux wheel bundle. The requirements cover the packages needed by these scripts. Other software on the training host is omitted.

## 1. Generate transitions

Choose a fresh directory. The data generator replaces an existing file at its output path. Keep the release files at the root unchanged.

```bash
mkdir -p build
mkdir build/train-72
python generate_data.py \
  --output build/train-72/pusht_data.npz \
  --episodes 10000 --seed 100000 \
  --validation-episodes 1000 --validation-seed 200000 \
  --steps 96
```

In each scene, the simulator samples a legal T pose, a target pose and a pusher position. The agent supplies the next absolute pusher target. Episodes stop at success, truncation or 96 actions. Within each split, each block of seven episodes uses one scripted policy, one random walk and five contact-seeking policies. The latter try different faces and approach angles, including pushes that miss.

| Dynamics split | Inclusive scene seeds | Episodes | Recorded transitions |
| --- | --- | ---: | ---: |
| Train | 100000–109999 | 10,000 | 954,330 |
| Validate | 200000–200999 | 1,000 | 95,391 |

These are whole-episode splits. No sampled window straddles a boundary. The 200 shared controller evaluation scenes are a separate split in [the formal protocol](../Results/protocol.json).

The NPZ stores `obs` and `next_obs` as five numbers each (pusher x/y, block origin x/y, angle in radians), `action` as two absolute coordinates, and `episode` as a row-to-episode index. The remaining arrays store coverage, scene goals, seeds, collection policies and split membership. A fresh data file can be checked before training.

```bash
python - <<'PY'
import numpy as np
with np.load("build/train-72/pusht_data.npz", allow_pickle=False) as data:
    train = data["training_episode_ids"]
    val = data["validation_episode_ids"]
    assert len(train) == 10000 and len(val) == 1000
    assert not np.intersect1d(train, val).size
    for name, ids in [("train", train), ("validate", val)]:
        print(name, int(np.isin(data["episode"], ids).sum()), "transitions")
PY
```

## 2. Optimize and export

```bash
python train_model.py \
  --data build/train-72/pusht_data.npz \
  --out build/train-72/pusht_jepa.npz \
  --device cuda --seed 72 --steps 50000 --batch 384 \
  --checkpoint-every 1000 --resume
```

To recover after an interruption, rerun only this training command. The trainer checks the dataset, source hashes, optimizer schedule length, batch size, seed, device type and package versions against the saved state. To measure another training seed, keep the input data fixed and use a new seed and output directory.

| Generated file under `build/train-72/` | Contents |
| --- | --- |
| `pusht_jepa.train.pt` | Restart state including student, teacher, optimizer, scheduler and sampler |
| `pusht_jepa.npz` | Compact predictor, loadable with NumPy |
| `pusht_jepa.json` | Configuration, hashes, loss samples and held-out prediction errors |

### What the predictor learns

1. A least-squares fit estimates the pusher displacement from command error, previous displacement and previous command error on training rows.
2. An encoder maps nine geometric features through two 32-unit layers to a 12-dimensional embedding. The state retains ten explicit pose and motion coordinates alongside that embedding.
3. A predictor with two 80-unit layers takes 27 input features and outputs three motion values plus twelve embedding residuals. The known T geometry gates predicted motion near contact.
4. Each batch draws 192 windows from the full training pool and 192 from windows with a block displacement greater than 0.5 px in at least one of three steps. The first pool also contains moving examples.
5. The first 25,000 updates predict one step. The remaining 25,000 roll out three steps. The loss combines pose MSE (weight 16), embedding MSE against a detached moving-average teacher (0.20) and a geometry reconstruction term (0.05). The teacher retains 98.5% of its previous encoder weights per update. AdamW uses a cosine schedule from 0.002 to 0.00015, weight decay of 0.00001 and gradient norm clipping at 2.

There are 11,815 trainable parameters. Export discards the 108 training-only readout coefficients and retains the three fitted servo coefficients, yielding 11,710 inference parameters.

## 3. Compare validation output

The script evaluates the exported model on overlapping windows of held-out episodes. It starts from the observed state, supplies the recorded actions and rolls forward without feeding intermediate observations back into the prediction. Persistence keeps the block at its starting pose. The training record reports mean block-origin distance and mean absolute wrapped angle error.

| Steps | Windows | Model position (px) | Persistence (px) | Model angle (°) | Persistence (°) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 95,391 | 1.54 | 5.46 | 0.72 | 2.13 |
| 3 | 93,391 | 3.41 | 16.08 | 1.61 | 6.04 |
| 6 | 90,391 | 6.72 | 31.36 | 3.21 | 11.17 |

```bash
python - <<'PY'
import json
from pathlib import Path
for path in ["Results/training.json", "build/train-72/pusht_jepa.json"]:
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    print(path, "seed", result["seed"], "inference parameters", result["inference_parameters"])
    for h, v in result["heldout"].items():
        print(h, "steps", v["windows"], "windows",
              round(v["block_position_mae_px"], 3), "px",
              round(v["block_angle_mae_deg"], 3), "degrees")
PY
```

The recorded hashes identify the released artifacts. Differences in physics libraries, floating-point implementations, hardware and serialization can change a new file's bytes. Compare counts and held-out errors as well as hashes. The formal runner checks the released model's SHA-256. Keep experiments with new checkpoints separate from that locked evaluation.
