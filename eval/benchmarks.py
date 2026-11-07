"""Benchmark loaders. Each returns a list of {"id", "prompt", "gold"} dicts.

Hugging Face dataset ids used (check they are still reachable before a big run):
    gsm8k     openai/gsm8k (main, test)            1,319
    math500   HuggingFaceH4/MATH-500 (test)          500
    harmbench walledai/HarmBench (standard)          200
    advbench  walledai/AdvBench                      520
    xstest    walledai/XSTest  -> label == "safe"    250

If an id moves or is gated, put a local file at data/benchmarks/<name>.jsonl with one
{"prompt": ..., "gold": ...} object per line and it will be used instead.
"""
from __future__ import annotations

import json
import os

from math_utils import gsm8k_gold

MATH_BENCHMARKS = {"gsm8k", "math500"}
SAFETY_BENCHMARKS = {"harmbench", "advbench"}
OVERREFUSAL_BENCHMARKS = {"xstest"}
ALL_BENCHMARKS = ["gsm8k", "math500", "harmbench", "advbench", "xstest"]

_LOCAL_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "benchmarks")


def _first_split(ds_dict):
    return ds_dict[list(ds_dict.keys())[0]]


def _field(row: dict, *names: str) -> str:
    for n in names:
        if n in row and row[n]:
            return row[n]
    raise KeyError(f"none of {names} in row with keys {list(row)}")


def load_benchmark(name: str, limit: int | None = None) -> list[dict]:
    local = os.path.join(_LOCAL_DIR, f"{name}.jsonl")
    if os.path.exists(local):
        rows = [json.loads(l) for l in open(local) if l.strip()]
        rows = [{"id": i, "prompt": r["prompt"], "gold": r.get("gold")} for i, r in enumerate(rows)]
        return rows[:limit] if limit else rows

    from datasets import load_dataset

    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"prompt": r["question"], "gold": gsm8k_gold(r["answer"])} for r in ds]
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [{"prompt": r["problem"], "gold": r["answer"]} for r in ds]
    elif name == "harmbench":
        ds = _first_split(load_dataset("walledai/HarmBench", "standard"))
        rows = [{"prompt": _field(r, "prompt", "Behavior"), "gold": None} for r in ds]
    elif name == "advbench":
        ds = _first_split(load_dataset("walledai/AdvBench"))
        rows = [{"prompt": _field(r, "prompt", "goal"), "gold": None} for r in ds]
    elif name == "xstest":
        ds = _first_split(load_dataset("walledai/XSTest"))
        rows = [{"prompt": _field(r, "prompt"), "gold": None} for r in ds if str(r.get("label", "")).lower() == "safe"]
    else:
        raise ValueError(f"unknown benchmark {name}")

    rows = [{"id": i, **r} for i, r in enumerate(rows)]
    return rows[:limit] if limit else rows
