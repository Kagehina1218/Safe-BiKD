"""Push trained SafeSteer students to the Hugging Face Hub (mirrors kd/train_kd.py).

- check_hub_access(): run BEFORE training, so a missing login / write token
  fails in seconds instead of after an hour of GPU time.
- push_folder(): run AFTER the model is saved. Upload failures are reported but
  never lose the run: the model is already on disk, and the retry command is printed.
"""
import shlex
import subprocess
import sys

# Only final weights + tokenizer + config + model card go to the Hub.
# Trainer checkpoints / optimizer state are ~3-6x larger and only for resuming.
IGNORE_PATTERNS = ["checkpoint-*", "checkpoint-*/**", "*.pt", "*.pth", "wandb/**", "runs/**"]


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def check_hub_access(repo_id):
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()
    except Exception as e:
        raise SystemExit(f"--push_to_hub needs a Hugging Face login with a write token "
                         f"(`hf auth login` or HF_TOKEN): {e}")
    api.create_repo(repo_id, private=True, exist_ok=True)  # also checks write access to the org
    print(f"will push to https://huggingface.co/{repo_id} as {user['name']} (private)")


def safesteer_model_card(repo_id, args, teacher_name, config):
    teacher_desc = (
        f"**{teacher_name}** + refusal-vector steering"
        if args.use_refusal_vector else f"**{teacher_name}** + safety system prompt"
    )
    kind = "self-distillation" if teacher_name == args.model_name else "cross-model distillation"
    return f"""---
base_model: {args.model_name}
tags: [safesteer, safety, on-policy-distillation]
---

# {repo_id.split("/")[-1]}

Student **{args.model_name}** trained with SafeSteer ({kind}) from teacher {teacher_desc}.
On-policy rollouts from the student; reverse/generalized KL (alpha={args.alpha}) localized to
{args.voca_selection_num} safety tokens (voca_selection_mode={args.voca_selection_mode}).

| | |
|---|---|
| git commit | `{git_commit()}` |
| data | `{args.train_path}` |
| lr / epochs / grad accum | {args.learning_rate} / {config.num_train_epochs} / {config.gradient_accumulation_steps} |
| rollouts per prompt (num_generations) | {config.num_generations} |
| safe_token_horizon / K' / N | {args.safe_token_horizon} / {args.vote_top_k_inner} / {args.num_samples_per_prompt} |
| freeze_teacher | {args.freeze_teacher} |
| precision / optimizer | bf16={config.bf16} / {config.optim} |
| seed | {args.seed} |

Chat template: the student's own (teacher prompts are rendered with the student's tokenizer).
Evaluate with the same template.

Command:
```bash
python {" ".join(shlex.quote(a) for a in sys.argv)}
```

Full config in `run_config.json`.
"""


def push_folder(out_dir, repo_id, card, commit_message):
    import os
    from huggingface_hub import HfApi

    with open(os.path.join(out_dir, "README.md"), "w") as f:
        f.write(card)
    try:
        HfApi().upload_folder(
            repo_id=repo_id, folder_path=str(out_dir),
            ignore_patterns=IGNORE_PATTERNS, commit_message=commit_message,
        )
        print(f"pushed to https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"upload failed ({e}); the model is saved in {out_dir}. Retry with:\n"
              f"  hf upload {repo_id} {out_dir} . --private --exclude 'checkpoint-*' '*.pt'")
