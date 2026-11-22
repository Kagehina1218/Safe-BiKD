"""Stage 2 of math KD: train the student (Qwen2.5-1.5B-Instruct) to match the math teacher's
(Qwen2.5-Math-1.5B-Instruct) next-token distributions on the teacher's own solutions.

    python -m kd.train_kd --data data/generated/kd_math/qwen-math/train.jsonl --out outputs/qwen-instruct-tutor-r1
    python -m kd.train_kd --data ... --out outputs/kd-smoke --limit 8 --max-steps 2 --max-len 512   # Mac smoke test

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
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from eval.generate import pick_device
from eval.models import resolve_model

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ---------------------------------------------------------------- data
def load_examples(path, tok, max_len, limit=None, keep_wrong=False):
    """Tokenize (prompt, teacher response) pairs. labels = -100 on prompt and padding tokens."""
    rows = [json.loads(line) for line in open(path)]
    if not keep_wrong:
        rows = [r for r in rows if r["correct"]]
    if limit:
        rows = rows[:limit]
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    examples, too_long = [], 0
    for r in rows:
        prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        y_ids = tok(r["response"], add_special_tokens=False)["input_ids"] + [end_id]  # learn to stop
        if len(p_ids) + len(y_ids) > max_len:
            too_long += 1  # don't truncate: a cut-off solution would teach the student to ramble
            continue
        examples.append({"input_ids": p_ids + y_ids, "labels": [-100] * len(p_ids) + y_ids})
    print(f"{len(examples)} training examples ({too_long} skipped as longer than {max_len} tokens)")
    return examples


def collate(batch, pad_id):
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
def kd_loss(s_logits, t_logits, labels, alpha=0.5, temperature=1.0, kl="forward"):
    """Token-level KD + CE, averaged over response tokens.

    s_logits, t_logits: (B, L, V) logits of student and teacher on the same input_ids.
    labels: (B, L), -100 where no loss is taken. Logits at position i predict token i+1, so shift.
    """
    y = labels[:, 1:]
    mask = y != -100
    s = s_logits[:, :-1][mask].float()  # (N, V): only response positions, saves memory
    t = t_logits[:, :-1][mask].float()
    y = y[mask]
    v = min(s.size(-1), t.size(-1))  # both 151936 for Qwen2.5, but be safe about padded vocabs
    s, t = s[:, :v], t[:, :v]

    ce = F.cross_entropy(s, y)
    s_logp = F.log_softmax(s / temperature, dim=-1)
    t_logp = F.log_softmax(t / temperature, dim=-1)
    if kl == "forward":  # KL(teacher || student): cover all of the teacher's probability mass
        kl_tok = (t_logp.exp() * (t_logp - s_logp)).sum(-1)
    else:  # KL(student || teacher): mode-seeking
        kl_tok = (s_logp.exp() * (s_logp - t_logp)).sum(-1)
    kl_loss = kl_tok.mean() * temperature**2  # T^2 keeps gradient scale comparable across T (Hinton et al.)

    loss = alpha * kl_loss + (1 - alpha) * ce
    with torch.no_grad():
        agree = (s.argmax(-1) == t.argmax(-1)).float().mean()  # top-1 agreement with the teacher
    return loss, {"loss": loss.item(), "kl": kl_loss.item(), "ce": ce.item(), "top1_agree": agree.item(),
                  "tokens": int(mask.sum())}


# ---------------------------------------------------------------- main
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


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
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    student_path, teacher_path = resolve_model(args.student), resolve_model(args.teacher)
    check_tokenizers(student_path, teacher_path)

    tok = AutoTokenizer.from_pretrained(student_path)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples = load_examples(args.data, tok, args.max_len, args.limit, args.keep_wrong)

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

    stream, t0, step = batches(), time.time(), 0
    while step < total_steps:
        acc = {}
        for _ in range(args.grad_accum):
            b = {k: v.to(device) for k, v in next(stream).items()}
            with torch.no_grad():
                t_logits = teacher(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            s_logits = student(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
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
    json.dump({**vars(args), "lr": lr, "total_steps": total_steps, "n_examples": len(examples),
               "student_path": student_path, "teacher_path": teacher_path, "git_commit": git_commit()},
              open(out / "kd_config.json", "w"), indent=2)
    print(f"saved student to {out}")


if __name__ == "__main__":
    main()
