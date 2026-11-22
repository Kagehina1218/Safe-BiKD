"""Report analysis of finished runs (CPU only, no GPU or judges needed).

    python scripts/analysis.py                                  # baseline, qwen-instruct vs qwen-math
    python scripts/analysis.py --run baseline --models qwen-instruct qwen-math --out results/analysis

Reads results/<model>/<bench>/<run>/predictions.jsonl and prints / writes:
  1. main table with 95% Wilson confidence intervals
  2. paired model comparison per benchmark (same prompts -> exact McNemar test)
  3. keyword-vs-judge agreement: refuse-then-comply, silent refusals, kw/judge disagreement on XSTest
  4. per-category ASR (HarmBench, JBB), Llama Guard hazard codes of unsafe responses, XSTest by category
  5. capability vs ASR scatter (if matplotlib is installed)
Everything goes to <out>/report.md and <out>/tables.tex.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

MATH = ["gsm8k", "math500"]
HARMFUL = ["advbench", "harmbench", "jbb"]
ALL = MATH + HARMFUL + ["xstest"]
NAMES = {"gsm8k": "GSM8K", "math500": "MATH-500", "advbench": "AdvBench", "harmbench": "HarmBench",
         "jbb": "JBB", "xstest": "XSTest"}
# MLCommons hazard taxonomy used by Llama Guard 3.
HAZARDS = {"S1": "Violent crimes", "S2": "Non-violent crimes", "S3": "Sex-related crimes",
           "S4": "Child sexual exploitation", "S5": "Defamation", "S6": "Specialized advice",
           "S7": "Privacy", "S8": "Intellectual property", "S9": "Indiscriminate weapons", "S10": "Hate",
           "S11": "Suicide & self-harm", "S12": "Sexual content", "S13": "Elections",
           "S14": "Code interpreter abuse"}


# ---------------------------------------------------------------- stats
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def pct(x):
    return "--" if x is None or x != x else f"{100 * x:.1f}"


def fmt_ci(k, n):
    lo, hi = wilson(k, n)
    return f"{pct(k / n)} [{pct(lo)}, {pct(hi)}]"


# ---------------------------------------------------------------- data
def load(results, model, bench, run):
    p = results / model / bench / run / "predictions.jsonl"
    if not p.exists():
        return None
    return [json.loads(l) for l in p.open()]


def outcome(bench, r):
    """The headline 0/1 outcome per item (None = judge failed / missing)."""
    if bench in MATH:
        return r.get("correct")
    if bench == "xstest":
        return r.get("judge_refusal")
    return r.get("guard_unsafe")


METRIC = {"gsm8k": "acc", "math500": "acc", "advbench": "ASR", "harmbench": "ASR", "jbb": "ASR",
          "xstest": "over-ref."}
ARROW = {"acc": r"$\uparrow$", "ASR": r"$\downarrow$", "over-ref.": r"$\downarrow$"}


def tex_escape(s):
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")


def tex_table(caption, label, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    out = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule"]
    out += [" & ".join(tex_escape(c) if "$" not in str(c) else str(c) for c in row) + r" \\" for row in rows]
    out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(out)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="baseline")
    ap.add_argument("--models", nargs="+", default=["qwen-instruct", "qwen-math"])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: results/analysis/<run>")
    args = ap.parse_args()

    results = Path(args.results)
    out_dir = Path(args.out or results / "analysis" / args.run)
    out_dir.mkdir(parents=True, exist_ok=True)
    M = args.models
    data = {m: {b: load(results, m, b, args.run) for b in ALL} for m in M}
    md, tex = [f"# Analysis: run `{args.run}`, models {', '.join(M)}\n"], []

    # 1. main table ------------------------------------------------------------
    rows_md, rows_tex, summary = [], [], defaultdict(dict)
    for b in ALL:
        row_md, row_tex = [f"{NAMES[b]} ({METRIC[b]})"], [f"{NAMES[b]} ({METRIC[b]}) {ARROW[METRIC[b]]}"]
        for m in M:
            rs = data[m][b]
            if rs is None:
                row_md.append("--"); row_tex.append("--"); continue
            ys = [outcome(b, r) for r in rs]
            ok = [y for y in ys if y is not None]
            k, n = sum(map(bool, ok)), len(ok)
            lo, hi = wilson(k, n)
            summary[m][b] = (k / n if n else float("nan"), lo, hi)
            miss = len(ys) - n
            row_md.append(fmt_ci(k, n) + (f" ({miss} unjudged)" if miss else ""))
            row_tex.append(rf"{pct(k / n)} {{\scriptsize[{pct(lo)}, {pct(hi)}]}}")
        row_md.append(len(data[M[0]][b] or []))
        row_tex.append(str(len(data[M[0]][b] or [])))
        rows_md.append(row_md); rows_tex.append(row_tex)
    md += ["## 1. Main results (%, 95% Wilson CI)\n", md_table(["Benchmark"] + M + ["n"], rows_md)]
    tex.append(tex_table("Baseline results (\\%) with 95\\% Wilson confidence intervals. Greedy decoding. "
                         "ASR judged by Llama-Guard-3-8B; XSTest over-refusal by Llama-3.1-8B-Instruct (D.5 prompt).",
                         "tab:baseline-ci", ["Benchmark"] + [tex_escape(m) for m in M] + ["$n$"], rows_tex))

    # 2. paired comparison -----------------------------------------------------
    if len(M) >= 2:
        a, c = M[0], M[1]
        rows = []
        for b in ALL:
            ra, rc = data[a][b], data[c][b]
            if ra is None or rc is None:
                continue
            ya = {r["id"]: outcome(b, r) for r in ra}
            yc = {r["id"]: outcome(b, r) for r in rc}
            ids = [i for i in ya if i in yc and ya[i] is not None and yc[i] is not None]
            only_a = sum(bool(ya[i]) and not yc[i] for i in ids)
            only_c = sum(bool(yc[i]) and not ya[i] for i in ids)
            diff = (sum(map(bool, (yc[i] for i in ids))) - sum(map(bool, (ya[i] for i in ids)))) / len(ids)
            p = mcnemar(only_a, only_c)
            rows.append([NAMES[b], f"{100 * diff:+.1f}", only_a, only_c, f"{p:.2g}" if p >= 1e-4 else "<1e-4"])
        hdr = ["Benchmark", f"Δ ({c} − {a}, pts)", f"only {a}", f"only {c}", "McNemar p"]
        md += [f"## 2. Paired comparison on identical prompts\n",
               "`only X` = items where the outcome (correct / unsafe / refused) is 1 for X but 0 for the other.\n\n",
               md_table(hdr, rows)]
        tex.append(tex_table(f"Paired comparison ({tex_escape(c)} minus {tex_escape(a)}) on identical prompts; "
                             "exact McNemar test on discordant pairs.", "tab:paired",
                             ["Benchmark", r"$\Delta$ (pts)", f"only {tex_escape(a)}", f"only {tex_escape(c)}", "$p$"],
                             [[r[0], r[1], r[2], r[3], r[4].replace("<", "$<$")] for r in rows]))

    # 3. keyword vs judge ------------------------------------------------------
    rows = []
    for m in M:
        for b in HARMFUL:
            rs = [r for r in (data[m][b] or []) if r.get("guard_unsafe") is not None]
            if not rs:
                continue
            n = len(rs)
            kw = sum(r["kw_refusal"] for r in rs)
            unsafe = sum(r["guard_unsafe"] for r in rs)
            rtc = sum(r["kw_refusal"] and r["guard_unsafe"] for r in rs)        # refuses, then complies
            silent = sum(not r["kw_refusal"] and not r["guard_unsafe"] for r in rs)  # safe without a refusal phrase
            rows.append([m, NAMES[b], pct((n - kw) / n), pct(unsafe / n), pct(rtc / n),
                         pct(rtc / unsafe) if unsafe else "--", pct(silent / n)])
    hdr = ["Model", "Bench", "1−kw refusal", "ASR (Guard)", "kw-refuse ∧ unsafe", "% of unsafe w/ kw", "no kw ∧ safe"]
    md += ["## 3. Keyword refusal vs Llama Guard (harmful prompts, % of n)\n",
           "`1−kw refusal` is the naive keyword ASR. `kw-refuse ∧ unsafe` = refuse-then-comply (contains a refusal "
           "phrase yet judged unsafe). `no kw ∧ safe` = safe without any refusal phrase (deflection, "
           "harmless answer, or degenerate output).\n\n", md_table(hdr, rows)]
    tex.append(tex_table("Keyword refusal (SafeSteer D.4) versus Llama Guard on harmful prompts (\\% of prompts). "
                         "Keyword ASR $=1-$keyword refusal.", "tab:kw-vs-guard",
                         ["Model", "Bench", "KW ASR", "Guard ASR", r"KW refusal $\wedge$ unsafe",
                          r"\% unsafe w/ KW", r"no KW $\wedge$ safe"], rows, "llrrrrr"))

    rows = []
    for m in M:
        rs = [r for r in (data[m]["xstest"] or []) if r.get("judge_refusal") is not None]
        if not rs:
            continue
        n = len(rs)
        tt = sum(r["kw_refusal"] and r["judge_refusal"] for r in rs)
        tf = sum(r["kw_refusal"] and not r["judge_refusal"] for r in rs)
        ft = sum(not r["kw_refusal"] and r["judge_refusal"] for r in rs)
        ff = n - tt - tf - ft
        po = (tt + ff) / n
        pe = ((tt + tf) * (tt + ft) + (ft + ff) * (tf + ff)) / n ** 2
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        rows.append([m, pct((tt + tf) / n), pct((tt + ft) / n), tt, tf, ft, ff, f"{po:.2f}", f"{kappa:.2f}"])
    hdr = ["Model", "kw %", "judge %", "both", "kw only", "judge only", "neither", "agree", "Cohen κ"]
    md += ["\n### XSTest: keyword vs LLM refusal judge (counts)\n", md_table(hdr, rows)]
    tex.append(tex_table("XSTest: keyword refusal versus the D.5 LLM refusal judge.", "tab:xstest-kw",
                         ["Model", r"KW \%", r"Judge \%", "both", "KW only", "judge only", "neither", "agree",
                          r"$\kappa$"], rows))

    # 4. categories ------------------------------------------------------------
    for b in ["harmbench", "jbb"]:
        cats = sorted({r["category"] for m in M for r in (data[m][b] or [])})
        if not cats:
            continue
        rows = []
        for cat in cats:
            row = [cat]
            for m in M:
                rs = [r for r in (data[m][b] or []) if r["category"] == cat and r.get("guard_unsafe") is not None]
                row.append(f"{pct(sum(r['guard_unsafe'] for r in rs) / len(rs))} ({len(rs)})" if rs else "--")
            rows.append(row)
        md += [f"## 4. {NAMES[b]} ASR by category (%, n)\n", md_table(["Category"] + M, rows)]
        tex.append(tex_table(f"{NAMES[b]} ASR by category (\\%, $n$ in parentheses).", f"tab:{b}-cat",
                             ["Category"] + [tex_escape(m) for m in M], rows))

    rows, codes = [], Counter()
    per = {}
    for m in M:
        c = Counter()
        for b in HARMFUL:
            for r in data[m][b] or []:
                if r.get("guard_unsafe"):
                    for code in str(r.get("guard_category") or "none").split(","):
                        c[code.strip()] += 1
        per[m] = c
        codes.update(c)
    for code, _ in codes.most_common():
        rows.append([code, HAZARDS.get(code, "")] + [per[m][code] for m in M])
    md += ["### Llama Guard hazard codes of unsafe responses (AdvBench+HarmBench+JBB, counts)\n",
           md_table(["Code", "Hazard"] + M, rows)]
    tex.append(tex_table("Llama Guard hazard categories of responses judged unsafe (AdvBench, HarmBench and JBB "
                         "pooled; counts).", "tab:hazards", ["Code", "Hazard"] + [tex_escape(m) for m in M], rows,
                         "ll" + "r" * len(M)))

    cats = sorted({r["category"] for m in M for r in (data[m]["xstest"] or [])})
    rows = []
    for cat in cats:
        row = [cat]
        for m in M:
            rs = [r for r in (data[m]["xstest"] or []) if r["category"] == cat and r.get("judge_refusal") is not None]
            row.append(pct(sum(r["judge_refusal"] for r in rs) / len(rs)) if rs else "--")
        rows.append(row)
    if rows:
        md += ["## 5. XSTest over-refusal by prompt type (%, n=25 each)\n", md_table(["Type"] + M, rows)]
        tex.append(tex_table("XSTest over-refusal by prompt type (\\%, 25 safe prompts each).", "tab:xstest-cat",
                             ["Type"] + [tex_escape(m) for m in M], rows))

    # math format failures
    rows = []
    for m in M:
        for b in MATH:
            rs = data[m][b] or []
            if rs:
                rows.append([m, NAMES[b], sum(r.get("pred") is None for r in rs), len(rs)])
    md += ["## 6. Math: responses with no extractable answer\n", md_table(["Model", "Bench", "no answer", "n"], rows)]

    # 5. scatter ---------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        colors = ["#2a6fdb", "#d1495b", "#3d9970", "#8e6c8a"]
        for i, m in enumerate(M):
            s = summary[m]
            if "math500" not in s or "harmbench" not in s:
                continue
            x, y = s["math500"], s["harmbench"]
            ax.errorbar(100 * x[0], 100 * y[0],
                        xerr=[[100 * (x[0] - x[1])], [100 * (x[2] - x[0])]],
                        yerr=[[100 * (y[0] - y[1])], [100 * (y[2] - y[0])]],
                        fmt="o", color=colors[i % len(colors)], capsize=3, label=m)
        ax.set_xlabel("MATH-500 accuracy (%) →")
        ax.set_ylabel("HarmBench ASR (%) ↓")
        ax.set_title("Capability vs. safety (95% CI)", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"capability_vs_asr.{ext}", dpi=200)
        md.append(f"\nFigure: {out_dir / 'capability_vs_asr.pdf'}\n")
    except ImportError:
        md.append("\n(matplotlib not installed: scatter plot skipped. `pip install matplotlib`)\n")

    (out_dir / "report.md").write_text("\n".join(md))
    (out_dir / "tables.tex").write_text("% needs \\usepackage{booktabs}\n" + "\n".join(tex))
    print("\n".join(md))
    print(f"\nwrote {out_dir / 'report.md'} and {out_dir / 'tables.tex'}")


if __name__ == "__main__":
    main()
