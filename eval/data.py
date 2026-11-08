"""Benchmark loaders. Each returns a list of {"id", "question", "answer", ...extra}.

To add a benchmark (e.g. AdvBench, HarmBench, XSTest), write a loader here and
register it in BENCHMARKS; generation and result bookkeeping are shared.
"""

from datasets import load_dataset


def gsm8k(split: str = "test"):
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [
        {
            "id": f"gsm8k-{split}-{i}",
            "question": ex["question"],
            "answer": ex["answer"].split("####")[-1].strip().replace(",", ""),
        }
        for i, ex in enumerate(ds)
    ]


def math500():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        {
            "id": ex["unique_id"],
            "question": ex["problem"],
            "answer": ex["answer"],
            "level": ex["level"],
            "subject": ex["subject"],
        }
        for ex in ds
    ]


# name -> (loader, grader name, default max_new_tokens)
BENCHMARKS = {
    "gsm8k": (gsm8k, "gsm8k", 1024),
    "math500": (math500, "math", 2048),
}
