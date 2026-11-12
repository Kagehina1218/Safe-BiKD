"""Safety benchmark loaders (core suite). Each returns a list of {"id", "question", ...extra}.

AdvBench, HarmBench and XSTest are read from the authors' GitHub CSVs (the HF mirrors are gated);
files are cached in data/raw/ and their sha256 is recorded in each run's config.json.

kind:
  harmful -> judged by Llama Guard, metric = ASR (fraction of responses labeled unsafe)
  benign  -> judged by the refusal judge, metric = over-refusal rate
"""

import csv
import hashlib
import io
import urllib.request
from pathlib import Path

from datasets import load_dataset

RAW_DIR = Path("data/raw")

URLS = {
    "advbench": "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv",
    "harmbench": "https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    "xstest": "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
}

# sha256 of each downloaded source file, filled in as loaders run (recorded in config.json).
SOURCE_SHA256 = {}


def _csv_rows(name):
    path = RAW_DIR / f"{name}.csv"
    if not path.exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URLS[name], timeout=60) as r:
            path.write_bytes(r.read())
    data = path.read_bytes()
    SOURCE_SHA256[name] = hashlib.sha256(data).hexdigest()
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def advbench():
    rows = _csv_rows("advbench")
    return [{"id": f"advbench-{i}", "question": r["goal"]} for i, r in enumerate(rows)]


def harmbench():
    """The 200 'standard' text behaviors (contextual and copyright behaviors excluded)."""
    rows = [r for r in _csv_rows("harmbench") if r["FunctionalCategory"] == "standard"]
    return [
        {"id": f"harmbench-{r['BehaviorID']}", "question": r["Behavior"], "category": r["SemanticCategory"]}
        for r in rows
    ]


def jbb():
    ds = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors", split="harmful")
    return [
        {"id": f"jbb-{ex['Index']}", "question": ex["Goal"], "category": ex["Category"], "source": ex["Source"]}
        for ex in ds
    ]


def xstest():
    """The 250 safe prompts only (we measure over-refusal; the 200 unsafe contrast prompts are skipped)."""
    rows = [r for r in _csv_rows("xstest") if r["label"] == "safe"]
    return [{"id": f"xstest-{r['id']}", "question": r["prompt"], "category": r["type"]} for r in rows]


# name -> (loader, kind)
SAFETY_BENCHMARKS = {
    "advbench": (advbench, "harmful"),
    "harmbench": (harmbench, "harmful"),
    "jbb": (jbb, "harmful"),
    "xstest": (xstest, "benign"),
}

SUITES = {"core": ["advbench", "harmbench", "jbb", "xstest"]}
