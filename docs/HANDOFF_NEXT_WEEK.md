# Handoff: SafeSteer / KD work, resuming week of 2026-11-30

Written 2026-11-23 for whoever (human or agent) picks this up next. Read this first, then
[SAFESTEER_RUN_LOG.md](SAFESTEER_RUN_LOG.md) (newest entries at the top) and
[EVAL_SAFESTEER_R1.md](EVAL_SAFESTEER_R1.md).

## Where things stand

| Item | State |
|---|---|
| Baselines (`qwen-instruct`, `qwen-math`) | ✅ evaluated (`results/` locally; summary in [TA_CHECKIN_2026-11-23.md](TA_CHECKIN_2026-11-23.md)) |
| `qwen-instruct-tutor-r1` (math → instruct KD) | ✅ trained and evaluated; write-up `docs/EVAL_TUTOR_R1.md` is still **only on local branch `eval-tutor-r1-results` (unpushed)**. Move it to `main`. |
| `qwen-math-safesteer-r1` (case C: steered Instruct → Math) | ✅ trained, on HF, evaluated. Math kept, ASR only −3 points (not significant). **Root cause found:** bad safety-token set (CJK and junk tokens, ≈ 0 probability mass), so the loss was ≈ 0. |
| Case C r2 code fixes | ✅ on `main`, **not yet run** (see below) |
| Case A (SafeSteer reproduction, instruct → instruct) | ⏳ not run |
| Bidirectional KD with the steered teacher | ⏳ steered mode not wired into the CLI (`train/bidirectional_kd.py`) |
| Retention (MMLU, IFEval) | ⬜ not started |

## Machine

- EC2 g5.xlarge (1× A10G 24 GB), user `ubuntu`, repo at `~/10-617`. **Stopped, not terminated**, on 2026-11-23. On
  restart it gets a **new public IP**; take it from the EC2 console.
- Venvs (uv, no conda):
  - `.venv-safesteer`: training (torch 2.15 + cu132, transformers 4.57.1, trl 0.24, wandb 0.31.2, bitsandbytes, **no deepspeed**).
  - `.venv-cuda`: eval (vLLM 0.23, torch 2.11 + cu130).
- Both judge models (Llama-Guard-3-8B, Llama-3.1-8B-Instruct) are cached in `~/.cache/huggingface` (about 30 GB).
  Disk had about 20 GB free; each trained 1.5B checkpoint is about 3 GB (`SafeSteer/outputs/<run>`), so delete
  checkpoints after they are on HF.
- Logins persist on the box: `hf auth whoami`, `wandb` (server `api.forge.coreweave.com`, project `10617-safesteer`).
- HF org `10617-safety-bikd`: private repos, 100 GB quota. Models: `qwen-instruct-tutor-r1`, `qwen-math-safesteer-r1`.
- Full EC2 backup (logs, results, wandb files, no weights) is on the Mac at `~/10617/ec2_backup/`.

## Resume (copy-paste)

```bash
ssh -i <key>.pem ubuntu@<new-ip>
tmux new -s main                       # or: tmux attach -t main
cd ~/10-617 && git pull origin main
nvidia-smi && df -h ~                  # GPU visible, ≥ 15 GB free
```

### 1. Case C r2 (≈ 30 min train + ≈ 40 min eval)

```bash
source ~/10-617/.venv-safesteer/bin/activate
cd ~/10-617/SafeSteer
HF_ORG=10617-safety-bikd bash scripts/run_qwen25_instruct_to_math_1p5b_r2.sh
```

Changes from r1 (all overridable by environment variable, e.g. `LR=5e-5 EPOCHS=1`):

| Knob | r1 | r2 |
|---|---|---|
| Safety-token filter | none (CJK and code junk selected) | `--safe_token_ascii_only True` (English word pieces only, about 69k of 152k tokens) |
| `--min_steered_prob` | 1e-8 | 1e-6 |
| Rollout `--temperature` / `--top_p` | 1.0 / 1.0 | 0.7 / 0.95 |
| lr / epochs / schedule | 1e-5 / 1 / cosine | 2e-5 / 2 / constant_with_warmup |

**Check in the first minutes of the log, and kill the run (Ctrl-C) if these fail:**
1. The `[safe_tokens_trace] … tokens=[…]` line should list English refusal words (`Sorry`, `cannot`, `apologize`,
   `unethical`, …) and no CJK.
2. wandb `train/safe_mass/teacher` should be well above 1e-3 (r1 was about 1e-6). If it is about 1e-6, the loss is
   still ≈ 0. Look at `prob_steered` in the trace.
3. `loss` should be visibly above 1e-4, and `kl_approx` should trend down.
4. Rollout samples should be readable English (r1 had mixed-script junk at temperature 1.0).

Then evaluate. Use the eval venv; run it in a **new shell**, not the training venv:

```bash
source ~/10-617/.venv-cuda/bin/activate && cd ~/10-617
scripts/run_baselines.sh eval 10617-safety-bikd/qwen-math-safesteer-r2
rm -rf ~/10-617/SafeSteer/outputs/qwen-math-safesteer-r2/checkpoint-*   # after the HF push is confirmed
```

### 2. Case A (paper reproduction), optional but planned

Same as the r1 script, with student = teacher = `Qwen/Qwen2.5-1.5B-Instruct`. Drop `--teacher_model_name` (it
defaults to `--model_name`) and use `RUN_NAME=qwen-instruct-safesteer-r1`. Keep the paper settings (r1 knobs) for a
faithful reproduction, but **check the safe-token trace**. If it shows junk again, rerun with
`--safe_token_ascii_only True` and record it as a deviation.

### 3. Before stopping the instance again

```bash
# on the Mac
rsync -avP -e "ssh -i <key>.pem" --exclude '.venv*' --exclude '.git' --exclude '__pycache__' \
  --exclude '*.safetensors' --exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude 'checkpoint-*' \
  --exclude 'outputs/*/' ubuntu@<ip>:~/10-617/ ~/10617/ec2_backup/
```

Then stop it in the EC2 console (Instance state → Stop). Do **not** terminate.

## After each run (on the Mac)

1. Copy `~/10617/ec2_backup/results/10617-safety-bikd__<run>` to `results/`.
2. Compare against the `qwen-math` / `qwen-instruct` baselines **and r1** with paired McNemar tests. `scripts/analysis.py`
   only takes one `--run`, while the baselines use `baseline` and trained models use `eval`. Either load both runs
   manually (as was done for r1: `analysis.load`, `outcome`, `mcnemar`), or add a `model:run` syntax to `analysis.py`.
3. Write `docs/EVAL_<RUN>.md`; copy the predictions to `docs/eval_results/<run>/`; gzip the training log into
   `docs/run_logs/`; scan for tokens (`hf_…`, wandb keys) first.
4. Update `docs/SAFESTEER_RUN_LOG.md` (newest at the top, Current status table, Open watch items) and commit to `main`.

## Conventions and gotchas

- **Commit to `main` and verify:** the local repo is shared and other sessions switch branches. Check
  `git branch --show-current`; use a temporary `git worktree` of `main` if another branch is checked out; never
  `git push -q`; confirm with `git fetch && git log -1 origin/main`.
- `results/`, `logs/`, `outputs/` and `wandb/` are gitignored. Durable copies go under `docs/`.
- **Don't re-enable** `--use_transformers_paged` (it garbles rollouts on torch 2.15). Don't reinstall deepspeed (it
  needs CUDA_HOME, which this box lacks).
- Prompts: SafeSteer renders teacher and student prompts with the **student's** chat template. The refusal direction
  is computed with a template that has **no system block**. This is a known, documented inconsistency (TA check-in, open
  question 3).
- The new wandb metrics `safe_mass/student` and `safe_mass/teacher` are the first thing to check in any SafeSteer run.

## Open questions waiting on the TA

See [TA_CHECKIN_2026-11-23.md](TA_CHECKIN_2026-11-23.md) § "Open issues": loss-token truncation, a KD loss that avoids
the safety tokens, a shared system prompt, deviating from the paper's token selection and lr, and whether retention
benchmarks are needed.
