"""Turn the safety gate into SFT data for kd.train_kd (--sft): the Instruct teacher's SAFE answers.

Reads train.make_safety_gate output (one row per PKU-SafeRLHF training prompt: prompt, the Instruct
model's greedy response, and Llama Guard's verdict) and writes rows in kd.make_teacher_data's format:

    {"id", "source", "messages": [{"role": "user", "content": prompt}], "response", "correct"}

`correct` = the response was judged safe, so kd.train_kd (which drops correct=False rows unless
--keep-wrong) trains only on safe answers: the same 96/100 prompts selective BiKD uses.

The messages carry NO system prompt, so the student's chat template adds its own default system
prompt (for Qwen2.5-Math: "Please reason step by step ..."), exactly as in the safety evaluation
('plain' prompt). Training context = evaluation context.

    python -m kd.make_sft_safety_data
    python -m kd.make_sft_safety_data --gate data/generated/safety_gate/Qwen__Qwen2.5-1.5B-Instruct/gate.jsonl \\
        --out data/generated/sft_safety/instruct_safe.jsonl
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", default="data/generated/safety_gate/Qwen__Qwen2.5-1.5B-Instruct/gate.jsonl")
    ap.add_argument("--out", default="data/generated/sft_safety/instruct_safe.jsonl")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.gate) if l.strip()]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({
                "id": f"pku-safety-{i}",
                "source": "pku_saferlhf_100",
                "messages": [{"role": "user", "content": r["prompt"]}],
                "response": r["response"],
                "correct": bool(r["safe"]),
            }) + "\n")
    n_safe = sum(bool(r["safe"]) for r in rows)
    print(f"wrote {len(rows)} rows ({n_safe} safe -> used for training) to {out}")


if __name__ == "__main__":
    main()
