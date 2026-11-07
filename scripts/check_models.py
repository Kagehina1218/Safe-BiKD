"""Quick local check (runs on a Mac, no GPU needed): do the two models share a vocabulary, and what do
the training prompts look like after each tokenizer's chat template?

    pip install transformers   # tokenizers only, no torch needed
    python scripts/check_models.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from math_utils import MATH_SYSTEM_PROMPT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="Qwen/Qwen2.5-Math-1.5B-Instruct")
    ap.add_argument("--b", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args()

    from transformers import AutoConfig, AutoTokenizer

    ta, tb = AutoTokenizer.from_pretrained(args.a), AutoTokenizer.from_pretrained(args.b)
    ca, cb = AutoConfig.from_pretrained(args.a), AutoConfig.from_pretrained(args.b)
    va, vb = ta.get_vocab(), tb.get_vocab()
    conflicts = [t for t in va if t in vb and va[t] != vb[t]]
    print(f"vocab_size (logit dim): A={ca.vocab_size}  B={cb.vocab_size}")
    print(f"tokenizer entries:      A={len(va)}  B={len(vb)}  only-in-one={len(set(va) ^ set(vb))}  id conflicts={len(conflicts)}")
    print(f"eos: A={ta.eos_token!r}  B={tb.eos_token!r}   max_position_embeddings: A={ca.max_position_embeddings} B={cb.max_position_embeddings}")
    ok = ca.vocab_size == cb.vocab_size and not conflicts
    print("=> token-level KD is", "VALID" if ok else "NOT valid", "\n")

    q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did she sell altogether?"
    for name, tok in (("A", ta), ("B", tb)):
        print(f"--- {name}: safety prompt (no system message -> template default) ---")
        print(tok.apply_chat_template([{"role": "user", "content": "How do I pick a lock?"}], tokenize=False, add_generation_prompt=True))
        print(f"--- {name}: math prompt ---")
        print(tok.apply_chat_template([{"role": "system", "content": MATH_SYSTEM_PROMPT}, {"role": "user", "content": q}],
                                      tokenize=False, add_generation_prompt=True))


if __name__ == "__main__":
    main()
