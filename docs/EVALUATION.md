# Running the paired PushT benchmark

Use a Linux x86-64 machine with Python 3.12 for fresh simulations. The frozen benchmark uses a POSIX file lock. To inspect the saved results without running a model, follow the offline instructions in the [README](../README.md).

Run the commands below from the project root in an activated Python environment. All output directories in these examples are new siblings of the checkout. The launcher refuses to write into the checkout or silently reuse a previous run.

## 1. Verify the release

~~~bash
python -m pip install -r requirements.txt
python run_eval.py --check
~~~

The second command checks the selected prompt, code, checkpoint and frozen training examples against the release digests. It works with the Python standard library alone and does not start a simulation. Preserve the original line endings when copying files.

## 2. CPU checks

~~~bash
# First development scene only, with the NumPy MPC and both executor controls
python run_eval.py --out ../pusht-smoke --split dev --methods B rule random --smoke

# Optional complete, 200-scene CPU subset
python run_eval.py --out ../pusht-cpu --split formal --methods B rule random
~~~

The smoke run uses development seed 944000. Omitting `--smoke` on the development split runs 20 scenes. Neither command loads the language model, requires training data or opens a connection to an inference service. The small exported checkpoint is already in the checkout.

## 3. Local language inference for A and C

Use the exact two [Qwen2.5-7B-Instruct GGUF shards](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f) at quantization **Q4_K_M**. The shards total approximately 4.68 GB. They stay outside Git. This download uses only the public Hugging Face URLs and requires `curl`.

~~~bash
set -eu
models="$PWD/../pusht-models"
mkdir -p "$models"
revision=bb5d59e06d9551d752d08b292a50eb208b07ab1f
for part in 00001 00002; do
  file="qwen2.5-7b-instruct-q4_k_m-${part}-of-00002.gguf"
  curl -fL --retry 3 -C - -o "$models/$file" \
    "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/$revision/$file"
done
~~~

Build [llama.cpp b6750](https://github.com/ggml-org/llama.cpp/tree/56fc38b9655fbe1869d8bd6cfb269418196cea69) with Git, CMake, a C++ compiler and a matching CUDA toolkit. The recorded RTX 6000D used CUDA architecture 120. For a different GPU, replace that value with its CUDA architecture and record the change.

~~~bash
llama="$PWD/../pusht-llama"
git clone --depth 1 --branch b6750 https://github.com/ggml-org/llama.cpp.git "$llama"
test "$(git -C "$llama" rev-parse HEAD)" = 56fc38b9655fbe1869d8bd6cfb269418196cea69
cmake -S "$llama" -B "$llama/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build "$llama/build" --target llama-server -j 8
server="$llama/build/bin/llama-server"
python run_eval.py --check --server "$server" --models "$models"
~~~

The launcher checks the commit reported by the executable and the size and SHA-256 digest of each shard against [prepare_qwen.py](../prepare_qwen.py). Build from the Git checkout so that the binary reports its commit. If either shard is incomplete or incorrect, re-download it before proceeding.

## 4. Run the formal protocol

In the same shell, with `server` and `models` set as above:

~~~bash
# Optional one-scene pipeline test, kept separate from the test split
python run_eval.py --out ../pusht-language-smoke --split dev --smoke \
  --methods A B C --server "$server" --models "$models"

# Paired test: 200 scenes per method, 1,000 controller–scene pairs in total
python run_eval.py --out ../pusht-paired --split formal \
  --methods A B C rule random --server "$server" --models "$models"
~~~

The launcher starts its own server on **127.0.0.1:18724** and closes it on completion. Leave the port free. The flags match the measured configuration (`-ngl 99 -c 2048 -np 1 -t 4`). A uses one constrained text completion per decision. C queries the same frozen model at strategy events. The server predicts one permitted letter with greedy decoding, seed 314159 and prompt caching. B, the fixed rule and the random policy operate on the CPU. No hosted inference endpoint or API key is used.

Each arm receives the same scenes. The formal split spans 946000–946200 inclusive, excluding seed 946159 because its initial coverage already reached 80%. The benchmark rebuilds the split from the simulator and compares it to the expected list. It warms up each active policy on seed 943001 before timing its episodes. An episode ends on coverage strictly above 95%, after 300 actions, or at 12 seconds. Timing includes simulation for the episode budget and excludes it for controller latency. Slower devices can reach the time limit earlier, so fresh runs may differ from the archived measurements.

**What the launcher changes.** The original [bench.py](../bench.py) always rebuilds example text from the original training archive when A or C is requested. The selected prompt was `no_examples` after validation. The launcher supplies the verified text from [experience.json](../experience.json) at that preparation step. A discards it under this variant and C never consumes it. This removes the unused data dependency without changing the observations, policy, actions or scoring. The original benchmark files remain unchanged. Do not run bare `bench.py` with its default `full` prompt to reproduce the selected configuration.

**After an interruption.** Reissue the same command with `--resume` only for your own matching output directory. The launcher checks its manifest, frozen inputs and scene list. The benchmark skips completed scene files and restarts incomplete episodes. Use a new directory to measure a fresh run. Avoid mixing runs from different machines or changing the language server between sessions.

## 5. Read or regenerate results

The launcher writes a manifest, the fixed inputs and scene list under the new output directory. In `../pusht-paired/runs/formal/`, each controller folder contains per-scene JSON logs. The generated `summary.csv`, `episodes.csv`, `paired.csv` and `budgets.csv` contain aggregate, episode, paired and wall-clock metrics. The frozen script also writes its original Chinese-language report. To recompute the CSVs and render charts and a replay from a completed three-arm or five-arm run:

~~~bash
results=../pusht-paired/runs/formal
python report_v4.py "$results"
python -m pip install -r requirements-figures.txt
python figures.py "$results"
python replay.py "$results"
~~~

The direct success versus median decision latency plot and the first paired scene video are written to `$results/figures/`. The replay holds the latest recorded state at each time point. It requires A, B and C for the first preassigned seed.
