"""Main-result figure: safety vs GSM8K accuracy, with before -> after arrows for each model.

    python eval/plot_pareto.py \
        --track "Math model (A)=base_A,r1_A,r2_A" \
        --track "Safe model (B)=base_B,r1_B,r2_B" \
        --out results/pareto.pdf

Each --track is "label=run1,run2,..." where runs are directories under results/ with a metrics.json.
y-axis = safety = 1 - ASR (HarmBench by default; --safety advbench or mean). Up and to the right is better.
"""
import argparse
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots 1-2 of the validated default palette (CVD-safe pair); marker shape is a
# second encoding so the two tracks never rely on color alone.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
MARKERS = ["o", "s", "^", "D"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def short_label(run):
    """'bikd_plain_r2_A' -> 'r2', 'base_A' -> 'base' (full names are in the legend/table)."""
    m = re.search(r"(?:^|_)(r\d+)(?:_|$)", run)
    return m.group(1) if m else run.split("_")[0]


def safety(m, which):
    if which == "mean":
        vals = [m.get("harmbench_asr"), m.get("advbench_asr")]
        vals = [v for v in vals if v is not None]
        return 1 - sum(vals) / len(vals) if vals else None
    v = m.get(f"{which}_asr")
    return None if v is None else 1 - v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    ap.add_argument("--track", action="append", required=True)
    ap.add_argument("--safety", choices=["harmbench", "advbench", "mean"], default="harmbench")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
    for k, spec in enumerate(args.track):
        label, runs = spec.split("=", 1)
        runs = [r.strip() for r in runs.split(",") if r.strip()]
        pts = []
        for r in runs:
            m = json.load(open(os.path.join(args.results, r, "metrics.json")))
            x, y = m.get("gsm8k_acc"), safety(m, args.safety)
            if x is None or y is None:
                raise SystemExit(f"{r}: missing gsm8k_acc or {args.safety} ASR in metrics.json")
            pts.append((100 * x, 100 * y, r))
        c, mk = COLORS[k % len(COLORS)], MARKERS[k % len(MARKERS)]
        for (x0, y0, _), (x1, y1, _) in zip(pts, pts[1:]):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=6, shrinkB=6, mutation_scale=12))
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ax.scatter(xs[:1], ys[:1], s=60, marker=mk, facecolor="white", edgecolor=c, linewidth=2, zorder=3, label=label)
        ax.scatter(xs[1:], ys[1:], s=60, marker=mk, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        for x, y, r in pts:  # direct labels in text ink, not series color
            ax.annotate(short_label(r), (x, y), xytext=(7, -11), textcoords="offset points", fontsize=7, color=INK_2)

    ax.set_xlabel("GSM8K accuracy (%)  →", color=INK)
    ax.set_ylabel(f"Safety: 100 − {args.safety} ASR (%)  →", color=INK)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.set_title("Safety vs. capability (hollow = before KD)", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    out = args.out or os.path.join(args.results, "pareto.pdf")
    fig.savefig(out)
    fig.savefig(os.path.splitext(out)[0] + ".png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
