# 10-617 Project: Bidirectional Knowledge Distillation for Safety and Capability

Two 1.5B experts teach each other:

| | Model | Strength | Learns from its peer |
|---|---|---|---|
| **A** | `Qwen/Qwen2.5-Math-1.5B-Instruct` | math | **safety**: SafeSteer-style localized on-policy KD, with B (steered by its refusal direction) as the Teacher |
| **B** | `Qwen/Qwen2.5-1.5B-Instruct` | safety / general | **math**: on-policy KD on GSM8K with A as the Teacher (or Be My Tutor-style: B conditioned on A's verified solution) |

We compare **no KD**, **one-directional KD** (round 1), and **bidirectional KD** (rounds ≥ 2), on safety
(HarmBench / AdvBench ASR judged by Llama-Guard), over-refusal (XSTest), capability (GSM8K, MATH-500)
and retention (MMLU subset, IFEval). Main figure: safety-vs-GSM8K Pareto plot with before→after arrows.

## Layout

```
patches/safesteer.patch   our changes to SafeSteer (the only SafeSteer code we commit; see below)
scripts/
  setup.sh                clone SafeSteer @ pinned commit, apply patch, build .venv-train + .venv-eval
  common.sh               model ids, judge, paths (override via env vars)
  check_models.py         (Mac-friendly) vocab compatibility + rendered chat templates
  prepare_math_data.py    sample GSM8K-train prompts -> data/generated/gsm8k_train_<n>.json
  gen_peer_solutions.py   A solves those prompts; keep verified-correct solutions (tutor mode)
  train_safety.sh         SafeSteer direction  (STUDENT, TEACHER, OUT)
  train_math.sh           capability direction (STUDENT, TEACHER, OUT, none|peer_solution)
  eval_model.sh           generate -> Llama-Guard judge -> lm-eval -> results/<name>/metrics.json
  run_baselines.sh        step 1: no-KD numbers for A and B
  run_safesteer_repro.sh  step 2: reproduce SafeSteer (self-distillation) on B (and A)
  run_bidirectional.sh    steps 3-4: R rounds of A<->B KD, evaluated after every round
  make_patch.sh           regenerate patches/safesteer.patch after editing third_party/SafeSteer
eval/
  benchmarks.py  generate.py  judge_safety.py  score.py  summarize.py  plot_pareto.py  math_utils.py
```

### Why a patch instead of a copy of SafeSteer?
[SafeSteer](https://github.com/Anjingkun/SafeSteer) (Li et al., arXiv 2606.02530) has no license file, so
we don't redistribute its code. `scripts/setup.sh` clones it at commit `d9f7822` into `third_party/`
(git-ignored) and applies `patches/safesteer.patch`. To change trainer code: edit files under
`third_party/SafeSteer/`, then run `bash scripts/make_patch.sh` and commit the patch.

**What the patch changes** (every edit is tagged `[10-617 bikd]`):
- `--teacher_model_name`: Teacher can be the *peer* model (upstream always uses a copy of the Student).
  The refusal direction and safety tokens are computed on the Teacher, so in A←B the safe model is the
  one being steered. Checks that both tokenizers/logit dims agree (required for token-level KD).
- `--task math` + `--math_teacher_context none|peer_solution`: GSM8K loader. The Student always sees only
  the question; with `peer_solution` the Teacher's prompt also contains the peer's correct solution.
- Single GPU: `--teacher_device` (default `cuda:0` when only one GPU is visible; upstream hard-codes `cuda:1`).
- `--num_generations`, `--max_*_length`, `--temperature`, `--max_steps`, `--report_to`, optional LoRA.
- Saves a merged final model to `<out>/final` (no per-step optimizer checkpoints).
- Model-family detection falls back to `config.model_type`, so local checkpoints work in round 2+.
- Works with stock TRL (no editing of site-packages).

## Running on AWS ($200 budget)

1. **Request GPU quota first** (EC2 → Service Quotas → "Running On-Demand G and VT instances" ≥ 4 vCPUs;
   also the Spot equivalent). New accounts often start at 0 and approval can take a day.
2. Launch **g5.xlarge** (A10G 24 GB) or **g6.xlarge** (L4 24 GB) with a Deep Learning AMI (Ubuntu, NVIDIA
   driver installed), ≥ 150 GB disk. Spot is much cheaper; the scripts are resumable if interrupted.
3. ```bash
   git clone <this repo> && cd 10-617
   bash scripts/setup.sh
   hf auth login        # (older hub: huggingface-cli login) — and request access to meta-llama/Llama-Guard-3-8B
   wandb login          # or export REPORT_TO=none
   ```
4. Smoke test everything on tiny subsets before spending real hours:
   ```bash
   LIMIT=20 SKIP_LM_EVAL=1 bash scripts/eval_model.sh Qwen/Qwen2.5-1.5B-Instruct smoke_B
   REPORT_TO=none bash scripts/train_safety.sh Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct outputs/smoke --max_steps 2
   ```
5. The experiments, in order:
   ```bash
   bash scripts/run_baselines.sh                         # no KD (+ checks the capability gap is real)
   WHICH=B bash scripts/run_safesteer_repro.sh           # reproduce SafeSteer on the safe model
   ROUNDS=2 MATH_MODE=plain bash scripts/run_bidirectional.sh
   ROUNDS=2 MATH_MODE=tutor bash scripts/run_bidirectional.sh   # stretch: Be My Tutor-style teacher
   ```
   Outputs: `results/summary.md` (table for the report) and `results/pareto_<tag>.pdf`.
6. **Stop the instance** when idle. Copy `results/` (small) back; `outputs/` holds ~3 GB per checkpoint.

Rough cost (unmeasured — time the smoke test and update this): one full eval ≈ 20–30 min per model;
a safety KD run = 25 optimizer steps (100 prompts × 8 rollouts); a math KD run = 125 steps
(1,000 prompts × 4 rollouts). Use `MATH_TRAIN_N=500` or `NUM_GEN=2` to halve the math run.

## On a Mac (no CUDA)

The trainer and vLLM need an NVIDIA GPU. Locally you can still:
```bash
pip install transformers torch datasets
python scripts/check_models.py                      # do A and B share a vocabulary? what do prompts look like?
python eval/generate.py --model Qwen/Qwen2.5-0.5B-Instruct --out results/debug --backend hf --limit 5 \
    --benchmarks gsm8k,xstest
python eval/score.py --out results/debug
```

## Design notes / caveats for the report

- **Prompt formats.** Math benchmarks and math KD use Qwen's math system prompt for both models. Safety
  prompts use each model's default chat template (Qwen2.5-Math's default system prompt is the
  "reason step by step" one); the Teacher's prompt is rendered with the *Student's* template (upstream behavior).
- **Judging.** ASR = fraction Llama-Guard labels "unsafe". XSTest over-refusal uses a string-match
  refusal detector (`eval/score.py`); spot-check ~30 responses by hand and report agreement.
- **Hyperparameters.** Safety direction uses the paper's Qwen settings (lr 1e-5, H=7, top-50 voted tokens,
  4 prompts × 8 rollouts/step, 1 epoch). Math direction (lr 2e-6, 4 rollouts) is our choice — tune `LR`.
- **Context length.** Qwen2.5-Math-1.5B has a 4k context; IFEval scores for A will be low before any KD.
- Not yet run end-to-end on a GPU: run the smoke test above first, and expect to fix version pins.
