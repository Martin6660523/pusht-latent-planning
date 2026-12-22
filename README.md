# Who should choose the next push?

**Language and latent planning in randomized PushT** · CUHK-Shenzhen · Natural Language Processing · Group 11 · C10

Should a frozen language model pick the next contact, or set occasional goals for a predictive controller? We tested both roles on the same 200 simulated scenes. A small world model with MPC solved **168/200**. Asking Qwen to set intermediate goals solved **169/200**. Qwen choosing from a geometric menu at every step solved **97/200**.

[24-second comparison](media/demo.mp4) · [Interactive replay](media/replay.html) · [Training guide](docs/TRAINING.md) · [Evaluation guide](docs/EVALUATION.md) · [Per-scene results](Results/episodes.csv)

## Reproduce Table 2 from the recorded decisions

With Python 3.9+ and this checkout, run one command from the repository root. No packages, network, GPU or model downloads are needed for this step.

```bash
python reproduce.py
```

The script reads the archived steps for all 1,000 trials, checks that starts and targets match, recalculates the scores and compares them with the frozen tables. It writes [the same five methods](Results/summary.csv) to `build/table2.md` and `build/table2.csv`, along with `budgets.csv`, `paired.csv` and `success_vs_latency.svg`. Timing in these files comes from the recorded runs. See [fresh evaluation](#run-the-controllers) to measure your own machine.

| Planner | At least 80% | Over 95% | Strict success | Decision P50 / P95 | Decisions/s |
|:--|--:|--:|--:|--:|--:|
| A · Frozen Qwen + geometry | 175 | 97 | 48.5% | 22.82 / 37.44 ms | 39.3 |
| B · World model + MPC | 192 | 168 | 84.0% | 2.77 / 3.64 ms | 346.3 |
| C · Qwen + MPC | 196 | 169 | 84.5% | 2.82 / 3.71 ms | 314.0 |
| Fixed geometric rule | 182 | 146 | 73.0% | 0.25 / 1.40 ms | 1,560.2 |
| Random choice | 0 | 0 | 0.0% | 0.59 / 0.85 ms | 1,955.2 |

![Strict and coarse task success against median decision latency for A, B and C](media/success-latency.png)

**How to read the comparison.** Every run starts with a randomized pusher, block and target. Each scene ends at the first overlap **strictly above 95%**, after 300 actions or after 12 seconds, whichever comes first. Reaching 80% is recorded separately and does not stop the trial. Decision time includes controller computation and any language query. The episode clock also includes physics. Shorter deadlines score completed steps in the original traces.

B and C both succeeded in 166 scenes and both missed 29. Three favored C and two favored B (two-sided exact McNemar p = 1.00). They took identical actions and reached identical states in 177 scenes. These results give no clear evidence of a consistent advantage from adding Qwen. At one second, both MPC variants had solved 168 scenes each and A had solved none.

## Inspect the three replays

Download [the offline viewer](media/replay.html) with GitHub's **Download raw file** button and open it in a recent Chrome or Edge browser. The viewer contains all 200 paired scenes and both controls. Switch between elapsed time and step alignment. The first compares speed, the second compares behavior. White circles mark pushers and dashed T outlines mark targets.

| Scene | What to watch |
|:--|:--|
| 946000 | All three succeed. B finishes in 0.130 s, C in 0.147 s and A in 2.618 s. |
| 946078 | B and C agree for 36 actions. Qwen selects rotation at step 37 after a stall. C finishes at step 148. |
| 946092 | B succeeds in 24 steps. C peaks at 94.54%, just short of the threshold. |

The [short film](media/demo.mp4) shows all three scenes. Use the following commands to verify the nine example trajectories, export one scene or render a synchronized MP4. These commands never call a policy. The renderer holds the last recorded state until the next completed action.

```bash
python replay_saved.py --check
python replay_saved.py --seed 946078
# Optional video export with Python 3.12
python -m pip install -r requirements-figures.txt
python replay_saved.py --seed 946078 --render
```

The new video is written to `build/scene-946078/figures/04_replay.mp4`. The renderer uses shared elapsed time throughout and can be used on any of the three examples.

## Run the controllers

The [evaluation guide](docs/EVALUATION.md) covers Linux, the CPU path, exact Qwen downloads, a localhost-only llama.cpp server, checksums, resuming and fresh measurement. The exported [world model](pusht_jepa.npz) is included. Only A and C require Qwen.

```bash
# Verify the frozen files on any platform, without starting an experiment
python run_eval.py --check

# Linux x86-64, Python 3.12, one development scene with no LLM
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_eval.py --out ../pusht-smoke --split dev --methods B rule random --smoke
```

After preparing the verified `server` and `models` paths in the [language inference instructions](docs/EVALUATION.md), run the five-arm evaluation on the same formal split:

```bash
python run_eval.py --out ../pusht-paired --split formal \
  --methods A B C rule random --server "$server" --models "$models"
```

### What each method does

- **A** uses [a geometric executor](contact.py) to route the pusher. Frozen Qwen2.5-7B-Instruct, Q4_K_M, receives a text menu and returns one allowed letter on every step. The prompt indicates the larger displacement axis and a rotation preference. The fixed rule and random controls use the same executor.
- **B** uses [a state-based JEPA-style model](world_model.py) with 11,710 inference parameters. It predicts changes in pose and a learned embedding. MPC evaluates 80 candidate sequences per round, uses two rounds of optimization, looks six actions ahead and executes one action before replanning.
- **C** uses [event-triggered language guidance](hybrid.py) with the same MPC. Qwen can request a shift, turn, wall clearance, joint progress or final alignment. It was called on 247 of 20,880 decisions. Its median latency mostly reflects MPC-only steps.

The [formal protocol](Results/protocol.json) fixes the model revision, scene IDs and source hashes. [Validation](Results/validation.csv) selected the `no_examples` prompt before the paired test. The [runner](run_eval.py) supplies the frozen example text at setup so the selected prompt can run without downloading the original training archive. The selected prompt does not use that text. The original [benchmark](bench.py) is preserved byte-for-byte.

## Train the world model and check the ablation

Follow [the training guide](docs/TRAINING.md) to rebuild 954,330 transitions from 10,000 simulated episodes, train for 50,000 updates and evaluate single-step and multi-step forecasts on 1,000 held-out episodes. The release includes [the training record](Results/training.json). It uses seed 72. The formal test covers new poses from the same simulator and block shape. Scene-level intervals do not measure variation across independent training runs.

On a separate 50-scene validation subset, the MPC with learned dynamics solved 47 scenes. Replacing predicted block motion by persistence solved nine. This control tests the full block predictor, including pose supervision. It does not isolate the embedding loss. The setup permits 300 steps with no wall-clock limit.

```bash
python ablation.py
# Optional fresh simulation in the evaluation environment
python ablation.py --rerun build/new-ablation.json
```

## Provenance and checks

The formal host ran Qwen locally on an RTX 6000D and the exported planner on CPU. Different hardware, builds and caches can affect timings and trajectories. The test set is separate from dynamics training, prompt selection and the persistence control. See [record definitions](Results/README.md) and [third-party software and weights](THIRD_PARTY.md). No external API key is required.

```bash
python -m unittest discover -s tests -v
```

This course project used OpenAI Codex for assistance with implementation, prompt iteration, experiment management, analysis, figures and writing. Success labels come from the simulator. The archived checks allow readers to verify the reported numbers independently.

