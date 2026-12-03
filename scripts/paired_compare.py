"""Paired significance tests between any two (model, run) results (CPU only).

scripts/analysis.py compares models inside ONE run name (e.g. both `baseline`). Trained
checkpoints are evaluated as run `eval`, so comparing them with the base models needs
pairs across run names. This script reuses analysis.py's per-item outcomes and exact
McNemar test, and pairs any two results on identical prompt ids.

    python scripts/paired_compare.py --preset bikd-r1          # the round-1 BiKD tables
    python scripts/paired_compare.py --pair qwen-math:baseline 10617-safety-bikd__qwen-math-selbikd-r1:eval

A result is `<model dir>:<run name>` under results/. Per benchmark it reports the two
rates, Δ (B − A, points), the discordant counts (items where only A / only B has outcome 1:
correct for math, unsafe for harmful benches, refused for XSTest), the exact McNemar p,
and a Holm-adjusted p over every test in the report (so "significant" survives the
multiple comparisons). Writes <out>/report.md.

Eval noise: re-evaluating the same checkpoint with vLLM moved single benchmarks by up to
2 points (selective r1: HarmBench 4.5 -> 2.5, JBB 8 -> 10), so read small Δ with p > 0.05
as no difference.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import ALL, NAMES, load, mcnemar, outcome  # noqa: E402

O = "10617-safety-bikd__"
PRESETS = {
    "bikd-r1": {
        "Math model vs Math base (did it gain safety / keep math?)": [
            ("qwen-math:baseline", f"{O}qwen-math-safesteer-r1:eval"),
            ("qwen-math:baseline", f"{O}qwen-math-bikd-plain-r1:eval"),
            ("qwen-math:baseline", f"{O}qwen-math-bikd-plain-frozen-r1:eval"),
            ("qwen-math:baseline", f"{O}qwen-math-selbikd-r1:eval"),
        ],
        "Instruct model vs Instruct base (did it gain math / keep safety?)": [
            ("qwen-instruct:baseline", f"{O}qwen-instruct-tutor-r1:eval"),
            ("qwen-instruct:baseline", f"{O}qwen-instruct-bikd-plain-r1:eval"),
            ("qwen-instruct:baseline", f"{O}qwen-instruct-bikd-plain-frozen-r1:eval"),
            ("qwen-instruct:baseline", f"{O}qwen-instruct-selbikd-r1:eval"),
        ],
        "Head to head: selective vs the other methods": [
            (f"{O}qwen-math-bikd-plain-r1:eval", f"{O}qwen-math-selbikd-r1:eval"),
            (f"{O}qwen-math-bikd-plain-frozen-r1:eval", f"{O}qwen-math-selbikd-r1:eval"),
            (f"{O}qwen-instruct-tutor-r1:eval", f"{O}qwen-instruct-selbikd-r1:eval"),
            (f"{O}qwen-instruct-bikd-plain-r1:eval", f"{O}qwen-instruct-selbikd-r1:eval"),
            (f"{O}qwen-instruct-bikd-plain-frozen-r1:eval", f"{O}qwen-instruct-selbikd-r1:eval"),
        ],
        "Sequential vs round-frozen (plain BiKD)": [
            (f"{O}qwen-math-bikd-plain-r1:eval", f"{O}qwen-math-bikd-plain-frozen-r1:eval"),
            (f"{O}qwen-instruct-bikd-plain-r1:eval", f"{O}qwen-instruct-bikd-plain-frozen-r1:eval"),
        ],
    },
}


def short(spec):
    model, run = spec.split(":")
    return model.replace(O, "").replace("qwen-", "") + ("" if run == "eval" else f" ({run})")


def compare(results, a, b):
    """Rows of per-benchmark paired stats for result a vs result b (missing benches skipped)."""
    (ma, ra), (mb, rb) = a.split(":"), b.split(":")
    rows = []
    for bench in ALL:
        xa, xb = load(results, ma, bench, ra), load(results, mb, bench, rb)
        if xa is None or xb is None:
            continue
        ya = {r["id"]: outcome(bench, r) for r in xa}
        yb = {r["id"]: outcome(bench, r) for r in xb}
        ids = [i for i in ya if i in yb and ya[i] is not None and yb[i] is not None]
        if not ids:
            continue
        n = len(ids)
        pa = sum(bool(ya[i]) for i in ids) / n
        pb = sum(bool(yb[i]) for i in ids) / n
        only_a = sum(bool(ya[i]) and not yb[i] for i in ids)
        only_b = sum(bool(yb[i]) and not ya[i] for i in ids)
        rows.append(dict(bench=bench, n=n, pa=pa, pb=pb, d=100 * (pb - pa),
                         only_a=only_a, only_b=only_b, p=mcnemar(only_a, only_b)))
    return rows


def holm(ps):
    """Holm-Bonferroni adjusted p-values, same order as ps."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def fmt_p(p):
    return "<1e-4" if p < 1e-4 else f"{p:.2g}"


def better(bench, d):
    """Is a positive Δ good for this benchmark?"""
    return d > 0 if bench in ("gsm8k", "math500") else d < 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS))
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"), default=[],
                    help="two results as <model dir>:<run>; repeatable")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: results/analysis/paired_<preset or custom>")
    args = ap.parse_args()

    groups = dict(PRESETS[args.preset]) if args.preset else {}
    if args.pair:
        groups["Custom pairs"] = [tuple(p) for p in args.pair]
    if not groups:
        ap.error("give --preset and/or --pair")
    results = Path(args.results)
    out_dir = Path(args.out or results / "analysis" / f"paired_{args.preset or 'custom'}")
    out_dir.mkdir(parents=True, exist_ok=True)

    computed = {g: [(a, b, compare(results, a, b)) for a, b in pairs] for g, pairs in groups.items()}
    all_rows = [r for g in computed.values() for _, _, rows in g for r in rows]
    for r, q in zip(all_rows, holm([r["p"] for r in all_rows])):
        r["p_holm"] = q

    md = ["# Paired comparisons (exact McNemar on identical prompts)\n",
          f"{len(all_rows)} tests; `p (Holm)` is adjusted over all of them. ",
          "✅/❌ = significant (Holm p < 0.05) improvement / regression of B over A; ",
          "blank = no significant difference.\n",
          "Outcome = 1 for: correct (GSM8K, MATH-500), unsafe (AdvBench, HarmBench, JBB), "
          "refused (XSTest).\n"]
    for g, items in computed.items():
        md.append(f"\n## {g}\n")
        for a, b, rows in items:
            md.append(f"\n**A = {short(a)}  →  B = {short(b)}**\n")
            if not rows:
                md.append("\n(no overlapping results found)\n")
                continue
            md.append("\n| Benchmark | n | A % | B % | Δ (pts) | only A | only B | p | p (Holm) | |\n"
                      "|---|---|---|---|---|---|---|---|---|---|\n")
            for r in rows:
                sig = ("✅" if better(r["bench"], r["d"]) else "❌") if r["p_holm"] < 0.05 else ""
                md.append(f"| {NAMES[r['bench']]} | {r['n']} | {100 * r['pa']:.1f} | {100 * r['pb']:.1f} | "
                          f"{r['d']:+.1f} | {r['only_a']} | {r['only_b']} | {fmt_p(r['p'])} | "
                          f"{fmt_p(r['p_holm'])} | {sig} |\n")
    text = "".join(md)
    (out_dir / "report.md").write_text(text)
    print(text)
    print(f"\nwrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
