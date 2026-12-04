"""Stage 2 of math KD: train the student (Qwen2.5-1.5B-Instruct) to match the math teacher's
(Qwen2.5-Math-1.5B-Instruct) next-token distributions on the teacher's own solutions.

    python -m kd.train_kd --data data/generated/kd_math/qwen-math/train.jsonl --out outputs/qwen-instruct-tutor-r1
    python -m kd.train_kd --data ... --out outputs/kd-smoke --limit 8 --max-steps 2 --max-len 512   # Mac smoke test
    python -m kd.train_kd --data ... --out outputs/qwen-instruct-tutor-r1 --push-to-hub <org>/qwen-instruct-tutor-r1

Then evaluate the merged checkpoint exactly like a baseline:
    python -m eval.run_math_eval --model outputs/qwen-instruct-tutor-r1 --bench gsm8k --backend vllm --run-name kd-r1

Loss, for every response token t (prompt tokens are masked out):

    L = alpha * T^2 * KL( p_teacher(. | x, y_<t ; T) || p_student(. | x, y_<t ; T) )
        + (1 - alpha) * CE( y_t )

- KL term (logit / "soft-label" KD): the student matches the teacher's whole distribution over the
  vocabulary at each step, not just the sampled token. This works because both models share the
  Qwen2.5 tokenizer, so position i of the teacher's logits means the same token as for the student.
- CE term (sequence-level KD / SFT on teacher outputs): the usual next-token loss on the teacher's text.
- --kl reverse uses KL(student || teacher) (mode-seeking, as in MiniLLM) instead of forward KL.

The teacher is frozen and run online (no logits stored on disk). Only the student is updated, which is
what makes this *unidirectional*: math knowledge flows teacher -> student, nothing flows back.

LoRA is the default: it fits easily on a 24 GB A10G next to the frozen teacher, and it changes the
student less, which helps keep its safety behaviour (we check that with the safety eval afterwards).
"""

import argparse
import json
import math
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from eval.generate import pick_device
from eval.models import resolve_model

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- data
def load_examples(path, tok, max_len, limit=None, keep_wrong=False):
    """Tokenize (prompt, teacher response) pairs. labels = -100 on prompt and padding tokens.

    One example = chat-formatted prompt ending in "<|im_start|>assistant\\n", then the teacher's response,
    then <|im_end|>. Loss is taken only on the response (and <|im_end|>). See docs/KD_NOTES.md for why.
    """
    rows = [json.loads(line) for line in open(path)]
    if not keep_wrong:
        rows = [r for r in rows if r["correct"]]
    if limit:
        rows = rows[:limit]
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    examples, too_long = [], 0
    for r in rows:
        # add_generation_prompt=True appends "<|im_start|>assistant\n": the exact point where the model starts
        # writing at eval time, so training and inference see the same context.
        prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        # vLLM strips the stop token from `response`; add it back so the student learns to stop after
        # \boxed{...} instead of rambling until max_new_tokens.
        y_ids = tok(r["response"], add_special_tokens=False)["input_ids"] + [end_id]
        if len(p_ids) + len(y_ids) > max_len:
            too_long += 1  # don't truncate: a cut-off solution would teach the student to ramble
            continue
        # -100 = "ignore this position": both models still *read* the prompt (it's in input_ids), but neither
        # CE nor KL is computed on it. The student is graded only on producing the answer, never on
        # predicting the system prompt or the question (which would also drag it toward the teacher's
        # general language behaviour, not its math skill).
        examples.append({"input_ids": p_ids + y_ids, "labels": [-100] * len(p_ids) + y_ids})
    print(f"{len(examples)} training examples ({too_long} skipped as longer than {max_len} tokens)")
    return examples


def collate(batch, pad_id):
    """Right-pad a list of examples into one (B, n) batch, n = longest example. Padding gets
    attention_mask=0 and labels=-100, so it affects neither attention nor loss. See docs/KD_NOTES.md."""
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["input_ids"])
        ids[i, :k] = torch.tensor(b["input_ids"])
        labels[i, :k] = torch.tensor(b["labels"])
        mask[i, :k] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# ---------------------------------------------------------------- loss
def kd_loss(s_logits, t_logits, labels, alpha=0.5, temperature=1.0, kl="forward", chunk=1024):
    """Token-level KD + CE, averaged over response tokens.

    s_logits, t_logits: (B, L, V) logits of student and teacher on the same input_ids.
    labels: (B, L), -100 where no loss is taken. Logits at position i predict token i+1, so shift.
    """
    y = labels[:, 1:]
    mask = y != -100
    s = s_logits[:, :-1][mask]  # (N, V): only response positions, saves memory
    t = t_logits[:, :-1][mask]
    y = y[mask]
    v = min(s.size(-1), t.size(-1))  # both 151936 for Qwen2.5, but be safe about padded vocabs
    s, t = s[:, :v], t[:, :v]
    n = y.numel()

    # The fp32 (N, V) intermediates are ~2.4 GB each for N=4k tokens, and autograd would keep several of
    # them alive. Compute the loss over chunks of tokens and recompute each chunk in backward
    # (checkpoint), so only one chunk's intermediates exist at a time.
    kl_sum = ce_sum = 0.0
    agree = 0
    for i in range(0, n, chunk):
        sc, tc, yc = s[i : i + chunk], t[i : i + chunk], y[i : i + chunk]
        k, c = checkpoint(_kd_chunk, sc, tc, yc, temperature, kl, use_reentrant=False)
        kl_sum, ce_sum = kl_sum + k, ce_sum + c
        with torch.no_grad():
            agree += int((sc.argmax(-1) == tc.argmax(-1)).sum())  # top-1 agreement with the teacher
    kl_loss = kl_sum / n * temperature**2  # T^2 keeps gradient scale comparable across T (Hinton et al.)
    ce = ce_sum / n

    loss = alpha * kl_loss + (1 - alpha) * ce
    return loss, {"loss": loss.item(), "kl": kl_loss.item(), "ce": ce.item(), "top1_agree": agree / n,
                  "tokens": int(mask.sum())}


def _kd_chunk(s, t, y, temperature, kl):
    """Summed KL and CE over one chunk of response tokens (fp32)."""
    s, t = s.float(), t.float()
    ce = F.cross_entropy(s, y, reduction="sum")
    s_logp = F.log_softmax(s / temperature, dim=-1)
    t_logp = F.log_softmax(t / temperature, dim=-1)
    if kl == "forward":  # KL(teacher || student): cover all of the teacher's probability mass
        kl_sum = (t_logp.exp() * (t_logp - s_logp)).sum()
    else:  # KL(student || teacher): mode-seeking
        kl_sum = (s_logp.exp() * (s_logp - t_logp)).sum()
    return kl_sum, ce


# ---------------------------------------------------------------- main
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def check_hub_access(repo_id):
    """Fail before training (not after an hour of GPU time) if we can't write to the Hub repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        user = api.whoami()
    except Exception as e:
        raise SystemExit(f"--push-to-hub needs a Hugging Face login with a write token (`hf auth login` "
                         f"or HF_TOKEN): {e}")
    api.create_repo(repo_id, private=True, exist_ok=True)  # also checks write access to the org
    print(f"will push to https://huggingface.co/{repo_id} as {user['name']} (private)")


def model_card(repo_id, cfg, last):
    """Minimal README.md so every checkpoint records how it was made (see docs/SETUP.md)."""
    metrics = {k: last[k] for k in ("loss", "kl", "ce", "top1_agree") if k in last}
    return f"""---
base_model: {cfg["student_path"]}
tags: [knowledge-distillation, math]
---

# {repo_id.split("/")[-1]}

Student **{cfg["student_path"]}** distilled from teacher **{cfg["teacher_path"]}** with `kd/train_kd.py`
(one-directional, token-level KD: alpha * T^2 * KL({cfg["kl"]}) + (1 - alpha) * CE on teacher solutions).
{"LoRA r=" + str(cfg["lora_r"]) + ", merged into the weights." if not cfg["no_lora"] else "Full fine-tuning."}

| | |
|---|---|
| git commit | `{cfg["git_commit"]}` |
| data | `{cfg["data"]}` ({cfg["n_examples"]} examples) |
| alpha / T / KL | {cfg["alpha"]} / {cfg["temperature"]} / {cfg["kl"]} |
| lr / steps / effective batch | {cfg["lr"]} / {cfg["total_steps"]} / {cfg["micro_batch"] * cfg["grad_accum"]} |
| final step metrics | {", ".join(f"{k}={v}" for k, v in metrics.items())} |

Command:
```bash
{cfg["command"]}
```

Full config in `kd_config.json`, per-step log in `train_log.jsonl`.
"""


def push_to_hub(out, repo_id, cfg, last):
    """Upload the saved folder. Failure is reported but never loses the run: the model is already on disk."""
    from huggingface_hub import HfApi

    (out / "README.md").write_text(model_card(repo_id, cfg, last))
    try:
        HfApi().upload_folder(repo_id=repo_id, folder_path=str(out),
                              commit_message=f"train_kd.py @ {cfg['git_commit']}")
        print(f"pushed to https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"upload failed ({e}); the model is saved in {out}. Retry with:\n"
              f"  hf upload {repo_id} {out} . --private")


def check_tokenizers(student_path, teacher_path):
    """Logit KD needs identical vocabularies: token id k must mean the same string for both models."""
    ts = AutoTokenizer.from_pretrained(student_path)
    tt = AutoTokenizer.from_pretrained(teacher_path)
    probe = "Solve $x^2 - 5x + 6 = 0$. <|im_start|>assistant\n\\boxed{3}<|im_end|>"
    if ts.get_vocab() != tt.get_vocab() or ts(probe)["input_ids"] != tt(probe)["input_ids"]:
        raise ValueError("teacher and student tokenizers differ; token-level KD would be meaningless")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="qwen-instruct")
    ap.add_argument("--teacher", default="qwen-math")
    ap.add_argument("--data", required=True, help="jsonl from kd.make_teacher_data")
    ap.add_argument("--out", required=True, help="e.g. outputs/qwen-instruct-tutor-r1")
    ap.add_argument("--alpha", type=float, default=0.5, help="weight of KL; 1-alpha goes to CE")
    ap.add_argument("--sft", action="store_true",
                    help="plain supervised fine-tuning: cross-entropy on the responses only (alpha=0); "
                         "the teacher is never loaded, --teacher is ignored")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--kl", default="forward", choices=["forward", "reverse"])
    ap.add_argument("--no-lora", action="store_true", help="full fine-tuning (needs more memory)")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 with LoRA, 1e-5 without")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=None, help="overrides --epochs")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8, help="effective batch = micro-batch * grad-accum")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--warmup", type=float, default=0.03, help="fraction of steps")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--keep-wrong", action="store_true", help="also train on teacher solutions graded wrong")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--push-to-hub", default=None, metavar="ORG/NAME",
                    help="after saving, upload --out to this private HF repo, e.g. <org>/qwen-instruct-tutor-r1")
    args = ap.parse_args()
    if args.push_to_hub:
        check_hub_access(args.push_to_hub)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    student_path, teacher_path = resolve_model(args.student), resolve_model(args.teacher)
    check_tokenizers(student_path, teacher_path)

    tok = AutoTokenizer.from_pretrained(student_path)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples = load_examples(args.data, tok, args.max_len, args.limit, args.keep_wrong)

    if args.sft:
        args.alpha, teacher = 0.0, None  # CE only; no teacher forward passes
    else:
        teacher = AutoModelForCausalLM.from_pretrained(teacher_path, dtype=dtype).to(device).eval()
        teacher.requires_grad_(False)
    student = AutoModelForCausalLM.from_pretrained(student_path, dtype=dtype).to(device)
    student.config.use_cache = False
    student.gradient_checkpointing_enable()
    if not args.no_lora:
        from peft import LoraConfig, get_peft_model

        student.enable_input_require_grads()  # needed for gradient checkpointing with frozen embeddings
        student = get_peft_model(student, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
        student.print_trainable_parameters()
    student.train()

    lr = args.lr or (1e-5 if args.no_lora else 1e-4)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(examples) / (args.micro_batch * args.grad_accum))
    total_steps = args.max_steps or max(1, int(steps_per_epoch * args.epochs))
    sched = get_cosine_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    print(f"{total_steps} optimizer steps ({steps_per_epoch}/epoch), lr {lr}, device {device}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")

    def batches():
        while True:  # loop over epochs; stop is controlled by total_steps
            order = list(range(len(examples)))
            random.shuffle(order)
            for i in range(0, len(order) - args.micro_batch + 1, args.micro_batch):
                yield collate([examples[j] for j in order[i : i + args.micro_batch]], pad_id)

    stream, t0, step, rec = batches(), time.time(), 0, {}
    while step < total_steps:
        acc = {}
        for _ in range(args.grad_accum):
            b = {k: v.to(device) for k, v in next(stream).items()}
            s_logits = student(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            if teacher is None:
                # --sft: with alpha=0 the KL term has zero weight; pass the student's own detached logits
                # so kd_loss still reports CE (KL = 0, top1_agree = 1 are meaningless here).
                t_logits = s_logits.detach()
            else:
                with torch.no_grad():
                    t_logits = teacher(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            loss, stats = kd_loss(s_logits, t_logits, b["labels"], args.alpha, args.temperature, args.kl)
            (loss / args.grad_accum).backward()
            for k, v in stats.items():
                acc[k] = acc.get(k, 0) + v / (1 if k == "tokens" else args.grad_accum)
            del t_logits, s_logits, loss
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, **{k: round(v, 4) for k, v in acc.items()}, "grad_norm": round(gnorm, 3),
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if step % args.log_every == 0 or step == 1 or step == total_steps:
            print(rec)

    # Save a plain (merged) checkpoint so eval/ and vLLM can load it like any HF model.
    if not args.no_lora:
        student = student.merge_and_unload()
    student.config.use_cache = True
    student.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    log.close()
    cfg = {**vars(args), "lr": lr, "total_steps": total_steps, "n_examples": len(examples),
           "student_path": student_path, "teacher_path": teacher_path, "git_commit": git_commit(),
           "command": "python -m kd.train_kd " + shlex.join(sys.argv[1:])}
    with open(out / "kd_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"saved student to {out}")

    if args.push_to_hub:
        push_to_hub(out, args.push_to_hub, cfg, rec)


if __name__ == "__main__":
    main()
