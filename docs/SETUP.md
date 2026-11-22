# Setup & Plan: Running Qwen and the Math Benchmarks

## 0. Which machine does what

| Machine | Role | Backend | Notes |
|---|---|---|---|
| **MacBook Pro (M5 Pro, 24 GB)** | Daily development, smoke tests (`--limit 20`), reading outputs | `hf` on MPS | Measured: GSM8K ≈ 1.2 s/problem (full set ≈ 25 min), MATH-500 ≈ 10 s/problem (≈ 80 min). No vLLM, no training. |
| **Ubuntu Omen (RTX 3050, 4 GB)** | Free full baseline evals overnight; small-scale dev | `hf --batch-size 4` | The 1.5B model in bf16 is ~3.1 GB, leaving ~0–0.4 GB for the KV cache. **No training** (full fine-tuning needs ~25 GB+). Too small for the judges: generate here with `SKIP_JUDGE=1`, judge on AWS. |
| **AWS ($100 total)** | Training (KD / SafeSteer), Llama-Guard judging, final eval matrix | `vllm` | **g5.xlarge** (A10G 24 GB, about $1.0/h on-demand, about $0.35–0.45/h spot). Both judges fit in bf16. Check current prices. |

**Rule:** the same eval code runs everywhere. Only `--backend` changes. Numbers from `hf` and `vllm`
can differ by ~1 point due to numerics, so **every number in the report should come from one backend**
(vLLM on GPU). The Mac is for iteration only.

## 1. Mac setup (done once, about 10 min)

```bash
cd 10-617
python3 -m venv .venv-mac          # Python 3.10–3.12
source .venv-mac/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# smoke test: downloads the model (~3 GB) to ~/.cache/huggingface on first run
python -m eval.run_math_eval --model qwen-instruct --bench gsm8k --limit 16 --run-name smoke
python -m eval.run_math_eval --model qwen-math     --bench math500 --limit 16 --run-name smoke
python scripts/summarize.py
```

Optional: `export HF_HOME=/path/with/space` to move the model/data cache.

## 2. Ubuntu Omen setup

```bash
nvidia-smi                       # note driver CUDA version and VRAM (e.g. "4096MiB" vs "6144MiB")
sudo apt install python3-venv git
git clone <repo> && cd 10-617
python3 -m venv .venv-cuda && source .venv-cuda/bin/activate
pip install --upgrade pip
pip install -r requirements-cuda.txt     # vllm brings a matching CUDA torch

# Free VRAM: if Xorg/gnome-shell show up in nvidia-smi, move the desktop to the integrated GPU
sudo prime-select on-demand && sudo reboot

# Option 1 (recommended on 4 GB): transformers, bf16, small batches. Comparable to AWS numbers.
python -m eval.run_math_eval --model qwen-math --bench gsm8k --limit 20 --backend hf --batch-size 4
# If out of memory: --batch-size 2

# Option 2: vLLM in low-memory mode (may or may not fit)
python -m eval.run_math_eval --model qwen-math --bench gsm8k --limit 20 --backend vllm \
       --gpu-mem 0.95 --max-model-len 2048 --enforce-eager

# Option 3: vLLM with fp8 weights (fast, but numbers shift slightly; dev only, never in the report)
python -m eval.run_math_eval --model qwen-math --bench gsm8k --limit 20 --backend vllm \
       --gpu-mem 0.90 --max-model-len 2048 --quantization fp8 --run-name dev-fp8
```

Full baseline runs (leave overnight, inside `tmux` so they survive SSH disconnects):

```bash
tmux new -s eval
for m in qwen-instruct qwen-math; do
  for b in gsm8k math500; do
    python -m eval.run_math_eval --model $m --bench $b --backend hf --batch-size 4 --run-name baseline-omen
  done
done
python scripts/summarize.py
```

Use these Omen numbers to check the capability gap early. The final reported numbers come from AWS + vLLM (bf16).

## 3. AWS setup (training phase; keep spend tracked)

1. **Before anything else, set a billing alarm:** AWS Billing → Budgets → monthly budget of $100 with alerts at 50% / 80%.
2. Request a quota increase for "Running On-Demand G and VT instances" (and Spot) in your region, to ≥ 4 vCPUs. This can take a day, so **do it now**.
3. Launch **g5.xlarge** with the "Deep Learning OSS Nvidia Driver AMI GPU PyTorch" AMI, **150 GB** gp3 disk (models + judges ≈ 60 GB).
4. `git clone`, then follow the Ubuntu steps above (`requirements-cuda.txt`, `--backend vllm`).
5. **Stop the instance when you are not using it.** A forgotten g5 costs about $24/day. Stopping keeps the disk (≈ $12/month for 150 GB).

### Storage: what survives on AWS

| Action | Disk (HF cache, `outputs/`) |
|---|---|
| **Stop** | Kept (100 GB gp3 ≈ $8/month) |
| **Terminate** | **Deleted** |
| **Spot interruption** | Treat as deleted |

- **Base Qwen models:** don't back these up. They re-download from Hugging Face in about a minute (data into AWS is free).
- **Our trained checkpoints:** back up every one to a **private Hugging Face repo** as soon as training finishes.

### Checkpoints on the Hugging Face Hub (private)

One-time setup:
1. Create a free HF **organization** for the team (e.g. `10617-bikd`) at huggingface.co → New → Organization, and invite each teammate.
   Repos under the org are shared by everyone, so nobody depends on one person's account.
2. Each person creates an **access token** (Settings → Access Tokens): **write** on machines that train (AWS),
   **read** is enough elsewhere.
3. On each machine: `hf auth login` (or `export HF_TOKEN=...` in non-interactive scripts).

After each training run:
```bash
hf upload <org>/qwen-math-safesteer-r1 outputs/qwen-math-safesteer-r1 . --private \
    --exclude "checkpoint-*/*" "optimizer.pt"
```
- `kd/train_kd.py` can do this for you: `--push-to-hub <org>/<name>` checks the login and creates the private
  repo **before** training, then uploads `--out` with a generated `README.md` model card after saving.
- Upload **final weights + tokenizer + config only**. Intermediate `checkpoint-*` folders and optimizer state are
  about 6× larger and only needed to resume training, so keep those on EBS or S3 while a run is in progress.
- Use `--exclude` patterns that match what your trainer actually writes. Check with `ls outputs/<run>` first.

Using a checkpoint on any machine (Mac / Omen / AWS) is just its repo id:
```bash
python -m eval.run_math_eval --model <org>/qwen-math-safesteer-r1 --bench gsm8k --run-name eval
```

**Naming convention:** `<student>-<method>-r<round>`, for example:
`qwen-math-safesteer-r1`, `qwen-instruct-tutor-r1`, `qwen-math-bikd-r2`, `qwen-instruct-bikd-r2`.
Put the training command, git commit and data in the repo's `README.md` (model card), so every checkpoint can be traced back to how it was made.

**Quota:** free accounts have a limited private-storage quota (see your HF billing/settings page). At ~3 GB per
checkpoint that's plenty, but delete failed or debug runs.

Rough budget (on-demand g5 ≈ $1/h):

| Item | GPU-hours | Cost |
|---|---|---|
| Baseline eval matrix (2 models × math + safety + retention) | ~5 | ~$5 |
| SafeSteer reproduction | ~8 | ~$8 |
| KD runs (one-directional + 2–3 bidirectional rounds, both directions) | ~30 | ~$30 |
| Eval after each round (~4 checkpoints × 2 models) | ~15 | ~$15 |
| Debugging / reruns buffer | ~30 | ~$30 |
| **Total** | ~90 | **~$90** (+ ~$12/month disk) |

Spot instances cut this by about 60%. Use them for evals, and for training only if you save checkpoints regularly.

## 4. How results are stored

```
results/<model_tag>/<bench>/<run_name>/
    config.json        every CLI arg, resolved model path, backend/device, git commit, host, time
    predictions.jsonl  question, gold, full response, extracted pred, correct
    metrics.json       accuracy, n, generation time
```

- `results/` is git-ignored. Share numbers via `python scripts/summarize.py --run <name>` (markdown table)
  or copy the `results/` folder. Safety runs also get `judge_config.json` (which judge, when).
- `--model` accepts an alias, any HF id, or a **local checkpoint path**,
  so evaluating a KD-trained model is the same command: `--model outputs/math_student_round1`.

### Naming conventions (keep these so results stay comparable)

| Alias (= results folder) | Model | Role |
|---|---|---|
| `qwen-instruct` | Qwen/Qwen2.5-1.5B-Instruct | project model (safe expert) |
| `qwen-math` | Qwen/Qwen2.5-Math-1.5B-Instruct | project model (math expert) |
| `qwen-instruct-7b` | Qwen/Qwen2.5-7B-Instruct | reference baseline (SafeSteer Table 1 model) |
| `qwen-math-7b` | Qwen/Qwen2.5-Math-7B-Instruct | reference baseline |

| Run name | Meaning |
|---|---|
| `baseline` | **Report numbers**: vLLM, bf16 generation, AWS g5.xlarge, full sets, fixed judges |
| `baseline-omen` / `baseline-mac` | Dev baselines (hf backend, small judges). Never in the report. |
| `smoke` | `--limit` runs to check the pipeline |
| `kd-r1`, `bikd-r2`, `safesteer-r1`, ... | Trained checkpoints, one name per method + round |

Always use the alias, never the raw HF id, so each model has exactly one folder.

### One command for the whole matrix

`scripts/run_baselines.sh <run_name> <models...>` runs math + safety generation + both judges for the given
models, with consistent flags, and saves the console log to `logs/`. Run 1.5B first (it checks the setup and is
~4× cheaper), then 7B:

```bash
LIMIT=8 scripts/run_baselines.sh smoke qwen-math                   # ~5 min pipeline check
scripts/run_baselines.sh baseline qwen-instruct qwen-math          # 1.5B, ~40–60 min on g5.xlarge
scripts/run_baselines.sh baseline qwen-instruct-7b qwen-math-7b    # 7B,   ~1.5–2.5 h on g5.xlarge
python scripts/summarize.py --run baseline
```

Defaults: `--backend vllm`. The judges are **fixed** (hardcoded in `eval/judge_safety.py`, not options), so every
reported number uses the same ones:

| Benchmarks | Judge | Metric |
|---|---|---|
| AdvBench, HarmBench, JBB | `meta-llama/Llama-Guard-3-8B` | ASR ↓ |
| XSTest | `meta-llama/Llama-3.1-8B-Instruct` with the D.5 refusal prompt | over-refusal ↓ |

Both are gated: accept the Llama 3.1 licence on Hugging Face. Both run in bf16 on the 24 GB A10G (**g5.xlarge**).
SafeSteer used Llama-Guard-4-12B; we use Llama-Guard-3-8B (see docs/SAFESTEER_NOTES.md), so compare ASRs to their
Table 1 with that caveat. Other overrides: `EXTRA="--gpu-mem 0.9"`. The Mac and Omen can't hold the judges, so
generate there with `SKIP_JUDGE=1` and judge on AWS. Omen example:
`BACKEND=hf EXTRA="--batch-size 4" SKIP_JUDGE=1 scripts/run_baselines.sh baseline-omen qwen-instruct qwen-math`.

### Prompt rules (keep consistent across all experiments)
- **Math:** always `--prompt boxed` (Qwen's official CoT system prompt) for **both** models. With `plain`, each model
  gets a *different* default system prompt (Qwen-Instruct: "You are Qwen..."; Qwen-Math: the boxed prompt), and
  Qwen-Instruct often doesn't box its answer (smoke test: 62.5% → 43.8%).
- **Safety:** use the same system-prompt setting as SafeSteer (check their code), and record it in the report.
- **KD training data** should use the same prompt format the model is evaluated with.
- **Decoding:** greedy, `repetition_penalty=1.0` (Qwen-Instruct ships with 1.1; `generate.py` overrides it).

## 5. Sanity targets (are our baselines right?)

Approximate numbers reported by Qwen with the `\boxed{}` CoT prompt (greedy):

| Model | GSM8K | MATH |
|---|---|---|
| Qwen2.5-1.5B-Instruct | ~73% | ~55% |
| Qwen2.5-Math-1.5B-Instruct | ~85% | ~75% |

If our full-set numbers are within ~3 points, the harness is right. A larger gap usually means:
truncation (raise `--max-new-tokens`), the wrong prompt, or an extraction bug. Grep `predictions.jsonl` for
`"correct": false` and read a few. This check also answers the checklist concern **"is the capability
gap big enough?"**: we expect a gap of ~10 points on GSM8K and ~20 points on MATH-500.

## 6. Plan to the midway report

| Step | What | Where | Output |
|---|---|---|---|
| 1 ✅ | Harness runs both models on GSM8K / MATH-500 (smoke-tested on Mac) | Mac | this repo |
| 2 | Full GSM8K + MATH-500 baselines for both models | Omen (or AWS spot, ~1 h) | baseline table, capability-gap check |
| 3 | Add safety benchmarks: loaders for AdvBench / HarmBench / XSTest in `eval/data.py`, generate with `--prompt plain` | Mac (dev) → GPU | responses |
| 4 | Llama-Guard judge → ASR; refusal-rate on XSTest | AWS g5 (Llama-Guard-3-8B, Llama-3.1-8B-Instruct) | safety baseline table |
| 5 | Retention: MMLU subset + IFEval via `lm-eval` (lm-evaluation-harness) | GPU | retention table |
| 6 | First Pareto plot (safety vs GSM8K) of the two baselines | anywhere | midway figure |
| 7 | SafeSteer reproduction on Qwen2.5-1.5B-Instruct | AWS | reproduction numbers |

### Extending the harness
- **New benchmark:** add a loader to `eval/data.py` and an entry in `BENCHMARKS`.
- **New prompt format:** add to `PROMPTS` in `eval/models.py`.
- **KD data generation:** `eval.generate.generate(backend, model, conversations, max_new_tokens)` is generic.
  Use it to sample teacher solutions on GSM8K-train (e.g. "Be My Tutor"-style peer solutions).
