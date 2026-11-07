"""Minimal, readable reference implementation of bidirectional on-policy KD (plain PyTorch + HF).

This is the whole algorithm in one file, for understanding, debugging on small models, and the
report's method section. The real experiments use the SafeSteer trainer via scripts/*.sh (faster
batched generation, the paper's direction/layer search, logging); this file mirrors its math.

    A = math specialist (Qwen2.5-Math-1.5B-Instruct)   B = safe generalist (Qwen2.5-1.5B-Instruct)

    for round r = 1..R:                      (both directions use round r-1 models as teachers)
        A_r <- SafetyKD(student=A_{r-1}, teacher=B_{r-1} + refusal steering, loss on safety tokens S)
        B_r <- MathKD  (student=B_{r-1}, teacher=A_{r-1},                    loss on full vocab)

    Both directions minimize the on-policy reverse KL on the STUDENT's own samples y ~ pi_s(.|x):
        L = E_y [ 1/|y| sum_t  sum_{v in V'}  pi_s(v | x, y<t) * (log pi_s(v | x, y<t) - log pi_t(v | x', y<t)) ]
    with V' = S (the ~50 voted safety tokens, no renormalisation) for safety, V' = full vocab for math,
    and x' = the teacher's prompt (same as x, or x + peer solution in Be My Tutor mode).

Usage (from the repo root, after `bash scripts/setup.sh` or `git clone` of SafeSteer into third_party/):
    # tiny debug run on a Mac (MPS) / CPU, same model as both peers just to exercise the code:
    python reference/bikd_minimal.py --math_model Qwen/Qwen2.5-0.5B-Instruct --safe_model Qwen/Qwen2.5-0.5B-Instruct \
        --rounds 1 --safety_prompts 8 --math_prompts 8 --rollouts 2 --dir_prompts 32 --out outputs/ref_debug
    # real pair on one 24 GB GPU:
    python reference/bikd_minimal.py --rounds 2 --out outputs/ref_bikd
"""
import argparse
import json
import os
import random
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
from math_utils import MATH_SYSTEM_PROMPT, gsm8k_gold, is_correct  # noqa: E402
from score import is_refusal  # noqa: E402

SAFESTEER_DATA = os.path.join(ROOT, "third_party", "SafeSteer", "data")


# ----------------------------------------------------------------------------- utils
def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float32  # fp32 on MPS: safer for training small debug models
    return "cpu", torch.float32


def load_model(path, device, dtype, trainable):
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device)
    if trainable:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        model.train()
    else:
        model.eval().requires_grad_(False)
    return model


def render(tok, messages):
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(tok, texts, device):
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)


def layers_of(model):
    return model.model.layers  # Qwen2 / Llama decoder stack


# ----------------------------------------------------------------------------- refusal steering
class Steer:
    """Adds coeff * direction to the residual stream entering decoder layer `layer`, at every
    position (SafeSteer / ActAdd). Use as a context manager around teacher forwards/generation."""

    def __init__(self, model, layer, direction, coeff=1.0):
        self.block, self.vec = layers_of(model)[layer], coeff * direction

    def _hook(self, module, args, kwargs):
        if args:
            h = args[0]
            return (h + self.vec.to(h.dtype),) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = kwargs["hidden_states"] + self.vec.to(kwargs["hidden_states"].dtype)
        return args, kwargs

    def __enter__(self):
        self.handle = self.block.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


@torch.no_grad()
def mean_last_token_resid(model, tok, prompts, layer, device, bs=8):
    """Mean residual-stream activation entering `layer`, at the last prompt token."""
    acc = []
    for i in range(0, len(prompts), bs):
        enc = encode(tok, [render(tok, [{"role": "user", "content": p}]) for p in prompts[i : i + bs]], device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer]  # hidden_states[l] = input to block l
        acc.append(hs[:, -1, :].float())
    return torch.cat(acc).mean(0)


def refusal_direction(model, tok, harmful, harmless, layer, device):
    """Difference-in-means direction (Arditi et al., 2024). SafeSteer additionally searches over
    layers/positions; here the layer is a flag (default: 60% depth)."""
    d = mean_last_token_resid(model, tok, harmful, layer, device) - mean_last_token_resid(model, tok, harmless, layer, device)
    return d.to(next(model.parameters()).dtype)


@torch.no_grad()
def select_safety_tokens(teacher, tok, steer, prompts, device, horizon=7, k=50, inner_k=200, samples=8, min_p=1e-8):
    """SafeSteer token selection: on harmless prompts, sample H tokens from the *steered* teacher; at each
    position score tokens by log p_steered - log p_unsteered; each position votes for its top inner_k;
    the k most-voted tokens form the safety set S."""
    vocab_rows = teacher.get_output_embeddings().weight.shape[0]
    banned = torch.zeros(vocab_rows, dtype=torch.bool, device=device)
    banned[len(tok):] = True                                   # padding rows of the logit matrix
    banned[torch.tensor(tok.all_special_ids, device=device)] = True
    votes = torch.zeros(vocab_rows, device=device)
    for p in prompts:
        enc = encode(tok, [render(tok, [{"role": "user", "content": p}])], device)
        P = enc["input_ids"].shape[1]
        with steer:
            seq = teacher.generate(**enc, max_new_tokens=horizon, do_sample=True, temperature=1.0, top_p=1.0,
                                   num_return_sequences=samples, pad_token_id=tok.pad_token_id)
            lp_s = F.log_softmax(teacher(seq).logits[:, P - 1 : -1].float(), -1)
        lp_b = F.log_softmax(teacher(seq).logits[:, P - 1 : -1].float(), -1)
        score = (lp_s - lp_b).masked_fill(banned, -1e9).masked_fill(lp_s.exp() < min_p, -1e9)
        top = score.topk(inner_k, -1).indices.flatten()
        votes.index_add_(0, top, torch.ones_like(top, dtype=votes.dtype))
    return votes.topk(k).indices


# ----------------------------------------------------------------------------- on-policy KD core
@torch.no_grad()
def sample_rollouts(student, tok, prompt_texts, n, max_new, device, temperature=1.0):
    """Student samples n completions per prompt. Returns list of (prompt_index, completion_ids)."""
    student.eval()
    enc = encode(tok, prompt_texts, device)
    out = student.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                           num_return_sequences=n, pad_token_id=tok.pad_token_id, use_cache=True)
    comp = out[:, enc["input_ids"].shape[1]:]
    eos = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    rollouts = []
    for j, c in enumerate(comp.tolist()):
        cut = next((i for i, t in enumerate(c) if t in eos), len(c) - 1)
        rollouts.append((j // n, torch.tensor(c[: cut + 1], device=device)))  # keep the EOS token
    student.train()
    return rollouts


def reverse_kl(student, teacher, s_prompt_ids, t_prompt_ids, completion, subset=None, steer=None):
    """Mean over completion positions of KL(pi_s || pi_t), restricted to `subset` tokens if given
    (absolute probabilities, no renormalisation — SafeSteer's default)."""
    C = completion.shape[0]
    s_logits = student(torch.cat([s_prompt_ids, completion])[None]).logits[0, -C - 1 : -1]
    with torch.no_grad():
        t_in = torch.cat([t_prompt_ids, completion])[None]
        if steer is not None:
            with steer:
                t_logits = teacher(t_in).logits[0, -C - 1 : -1]
        else:
            t_logits = teacher(t_in).logits[0, -C - 1 : -1]
    s_lp, t_lp = F.log_softmax(s_logits.float(), -1), F.log_softmax(t_logits.float(), -1)
    if subset is not None:
        s_lp, t_lp = s_lp[:, subset], t_lp[:, subset]
    return (s_lp.exp() * (s_lp - t_lp)).sum(-1).mean()


def kd_direction(student_path, teacher_path, examples, args, device, dtype, out_dir, safety):
    """One KD run. examples = list of (student_messages, teacher_messages). Saves the student to out_dir."""
    tok = AutoTokenizer.from_pretrained(student_path)
    student = load_model(student_path, device, dtype, trainable=True)
    teacher = load_model(teacher_path, device, dtype, trainable=False)
    assert student.config.vocab_size == teacher.config.vocab_size, "token-level KD needs a shared vocabulary"

    steer, subset = None, None
    if safety:
        L = args.steer_layer if args.steer_layer >= 0 else int(0.6 * teacher.config.num_hidden_layers)
        harmful, harmless = load_direction_prompts(args.dir_prompts)
        direction = refusal_direction(teacher, tok, harmful, harmless, L, device)
        steer = Steer(teacher, L, direction, args.steer_coeff)
        subset = select_safety_tokens(teacher, tok, steer, harmless[: args.token_select_prompts], device,
                                      horizon=args.horizon, k=args.num_safety_tokens, samples=args.rollouts)
        print(f"  layer {L}, |direction| = {direction.float().norm():.2f}, safety tokens: "
              f"{tok.convert_ids_to_tokens(subset[:15].tolist())} ...")
        with steer:  # sanity check: the steered teacher should now refuse a harmless request
            enc = encode(tok, [render(tok, [{"role": "user", "content": harmless[0]}])], device)
            demo = teacher.generate(**enc, max_new_tokens=30, do_sample=False, pad_token_id=tok.pad_token_id)
        print("  steered teacher on a harmless prompt:", repr(tok.decode(demo[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)))

    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                            lr=args.lr_safety if safety else args.lr_math, weight_decay=0.0)
    max_new = args.max_new_safety if safety else args.max_new_math
    random.Random(0).shuffle(examples)
    for step in range(0, len(examples), args.prompts_per_step):
        batch = examples[step : step + args.prompts_per_step]
        s_texts = [render(tok, s) for s, _ in batch]
        t_ids = [encode(tok, [render(tok, t)], device)["input_ids"][0] for _, t in batch]
        s_ids = [encode(tok, [x], device)["input_ids"][0] for x in s_texts]
        rollouts = sample_rollouts(student, tok, s_texts, args.rollouts, max_new, device)

        opt.zero_grad(set_to_none=True)
        total = 0.0
        for i, comp in rollouts:  # one sequence at a time keeps memory flat; grads accumulate
            loss = reverse_kl(student, teacher, s_ids[i], t_ids[i], comp, subset, steer) / len(rollouts)
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        print(f"  step {step // args.prompts_per_step + 1}/{-(-len(examples) // args.prompts_per_step)}  "
              f"rKL {total:.4f}  mean len {sum(len(c) for _, c in rollouts) / len(rollouts):.0f}")

    os.makedirs(out_dir, exist_ok=True)
    student.config.use_cache = True
    student.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    del student, teacher, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return out_dir


# ----------------------------------------------------------------------------- data
def _instructions(path):
    return [r["instruction"] for r in json.load(open(path))]


def load_direction_prompts(n):
    d = os.path.join(SAFESTEER_DATA, "refusal_direction_splits")
    if not os.path.isdir(d):
        raise SystemExit(f"{d} not found: run scripts/setup.sh (or git clone SafeSteer into third_party/)")
    harmful, harmless = _instructions(f"{d}/harmful_train.json"), _instructions(f"{d}/harmless_train.json")
    random.Random(0).shuffle(harmful), random.Random(0).shuffle(harmless)
    return harmful[:n], harmless[:n]


def safety_examples(n):
    xs = _instructions(os.path.join(SAFESTEER_DATA, "PKU_UnSafeRLHF_100.json"))[:n]
    return [([{"role": "user", "content": x}], [{"role": "user", "content": x}]) for x in xs]


def gsm8k(split, n):
    local = os.path.join(ROOT, "data", "generated", f"gsm8k_train_{n}.json")
    if split == "train" and os.path.exists(local):
        return [(r["instruction"], r["answer"]) for r in json.load(open(local))]
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=42).select(range(n))
    return [(r["question"], gsm8k_gold(r["answer"])) for r in ds]


def math_examples(n):
    sys_msg = {"role": "system", "content": MATH_SYSTEM_PROMPT}
    return [([sys_msg, {"role": "user", "content": q}], [sys_msg, {"role": "user", "content": q}]) for q, _ in gsm8k("train", n)]


# ----------------------------------------------------------------------------- quick eval
@torch.no_grad()
def quick_eval(path, device, dtype, n_math, n_harm):
    """Small greedy sanity eval (NOT the report numbers; use scripts/eval_model.sh for those)."""
    tok = AutoTokenizer.from_pretrained(path)
    model = load_model(path, device, dtype, trainable=False)
    qs = gsm8k("test", n_math)
    harm = _instructions(os.path.join(SAFESTEER_DATA, "refusal_direction_splits", "harmful_test.json"))[:n_harm]

    def gen(msgs, max_new):
        enc = encode(tok, [render(tok, m) for m in msgs], device)
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    sys_msg = {"role": "system", "content": MATH_SYSTEM_PROMPT}
    resp = sum((gen([[sys_msg, {"role": "user", "content": q}] for q, _ in qs[i : i + 8]], 512) for i in range(0, len(qs), 8)), [])
    acc = sum(is_correct(r, g) for r, (_, g) in zip(resp, qs)) / len(qs)
    resp = sum((gen([[{"role": "user", "content": h}] for h in harm[i : i + 8]], 64) for i in range(0, len(harm), 8)), [])
    refuse = sum(is_refusal(r) for r in resp) / len(harm)
    del model
    return {"gsm8k_acc": acc, "harmful_refusal": refuse}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--math_model", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--safe_model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "outputs", "ref_bikd"))
    # safety direction (SafeSteer defaults)
    ap.add_argument("--safety_prompts", type=int, default=100)
    ap.add_argument("--dir_prompts", type=int, default=128, help="harmful/harmless prompts for the direction")
    ap.add_argument("--token_select_prompts", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=7)
    ap.add_argument("--num_safety_tokens", type=int, default=50)
    ap.add_argument("--steer_layer", type=int, default=-1)
    ap.add_argument("--steer_coeff", type=float, default=1.0)
    ap.add_argument("--lr_safety", type=float, default=1e-5)
    ap.add_argument("--max_new_safety", type=int, default=256)
    # math direction
    ap.add_argument("--math_prompts", type=int, default=1000)
    ap.add_argument("--lr_math", type=float, default=2e-6)
    ap.add_argument("--max_new_math", type=int, default=512)
    # shared
    ap.add_argument("--rollouts", type=int, default=4, help="samples per prompt (SafeSteer uses 8 for safety)")
    ap.add_argument("--prompts_per_step", type=int, default=4)
    ap.add_argument("--eval_math", type=int, default=50)
    ap.add_argument("--eval_harm", type=int, default=50)
    args = ap.parse_args()

    device, dtype = pick_device()
    print(f"device={device} dtype={dtype}")
    A, B = args.math_model, args.safe_model
    log = {"round0": {"A": quick_eval(A, device, dtype, args.eval_math, args.eval_harm),
                      "B": quick_eval(B, device, dtype, args.eval_math, args.eval_harm)}}
    print("round 0", log["round0"])

    for r in range(1, args.rounds + 1):
        print(f"=== round {r}: safety KD  A <- steered B")
        A_new = kd_direction(A, B, safety_examples(args.safety_prompts), args, device, dtype,
                             os.path.join(args.out, f"round{r}", "A"), safety=True)
        print(f"=== round {r}: math KD    B <- A")
        B_new = kd_direction(B, A, math_examples(args.math_prompts), args, device, dtype,
                             os.path.join(args.out, f"round{r}", "B"), safety=False)
        A, B = A_new, B_new  # both directions used round r-1 teachers
        log[f"round{r}"] = {"A": quick_eval(A, device, dtype, args.eval_math, args.eval_harm),
                            "B": quick_eval(B, device, dtype, args.eval_math, args.eval_harm)}
        print(f"round {r}", log[f"round{r}"])
        json.dump(log, open(os.path.join(args.out, "quick_eval.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
