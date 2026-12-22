"""Figure for the budget runs of ``batched/full_eval.py``: recorded and valid counterfactuals against the budget.

One panel per data set.  ATEX-CF has two lines, the share of targets with a recorded counterfactual (dashed) and
the share whose recorded counterfactual also changes the prediction on the full graph (solid); for LF-ATEX the
two coincide.  Points are means over the seeds, bars the standard deviation.  The hollow point at budget 5 is
ATEX-CF without pruning.

    python batched/plot_budget.py                 # batched/full_eval/budget_three_seeds.svg and .pdf
    python batched/plot_budget.py --narrow        # panels stacked, for one text column
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"  # ATEX-CF, LF-ATEX
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
NAME = {"cora": "Cora", "BA-SHAPES": "BA-SHAPES"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", default=str(REPO / "batched" / "full_eval" / "metrics.json"))
    ap.add_argument("--narrow", action="store_true", help="stack the panels (one text column)")
    args = ap.parse_args()
    rows = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    data_sets = [d for d in ("cora", "BA-SHAPES") if any(r["data"] == d for r in rows)]
    seeds = sorted({r["seed"] for r in rows})
    budgets = sorted({r["kappa"] for r in rows if r["pruning"] == 1})

    def series(data, method, key, pruning=1, kappas=None):
        means, sds = [], []
        for k in kappas or budgets:
            values = [r[key] for r in rows if (r["data"], r["method"], r["kappa"], r["pruning"]) == (data, method, k, pruning)]
            assert len(values) == len(seeds), (data, method, k, pruning)
            means.append(statistics.mean(values))
            sds.append(statistics.stdev(values) if len(values) > 1 else 0.0)
        return means, sds

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    shape = (len(data_sets), 1) if args.narrow else (1, len(data_sets))
    has_unpruned = any(r["pruning"] == 0 for r in rows)
    legend_rows = (3 + has_unpruned) if args.narrow else 2
    legend_h = 0.17 * legend_rows + 0.10  # inches kept free for the legend above the panels
    size = (3.5, 1.75 * len(data_sets) + 0.3 + legend_h) if args.narrow else (3.5 * len(data_sets), 2.35 + legend_h)
    fig, axes = plt.subplots(*shape, figsize=size, sharey=True, squeeze=False)
    handles = None
    for ax, data in zip(axes.flat, data_sets):
        line = dict(linewidth=1.6, markersize=4.5, capsize=0, elinewidth=0.8, markeredgecolor="white", markeredgewidth=0.6)
        m, s = series(data, "ATEX-CF", "misclassification_recorded")
        h1 = ax.errorbar(budgets, m, yerr=s, color=BLUE, linestyle=(0, (4, 2.5)), marker="o", **line)
        m, s = series(data, "ATEX-CF", "valid_recorded")
        h2 = ax.errorbar(budgets, m, yerr=s, color=BLUE, linestyle="-", marker="o", **line)
        m, s = series(data, "LF-ATEX", "valid_recorded")
        h3 = ax.errorbar(budgets, m, yerr=s, color=ORANGE, linestyle="-", marker="s", **line)
        handles = [h3, h1, h2]
        if any(r["pruning"] == 0 and r["data"] == data for r in rows):
            m, s = series(data, "ATEX-CF", "valid_recorded", pruning=0, kappas=[5])
            h4 = ax.errorbar([5.55], m, yerr=s, color=BLUE, linestyle="none", marker="o", markersize=4.5, markerfacecolor="white",
                             markeredgewidth=1.2, elinewidth=0.8, capsize=0)
            handles.append(h4)
        ax.set_title(NAME.get(data, data), fontsize=9, color=TEXT, loc="left", pad=6)
        ax.set_xticks(budgets)
        ax.set_xlim(0, max(budgets) + 1)
        ax.set_ylim(0.3, 1.0)
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        if not args.narrow or ax is axes.flat[-1]:
            ax.set_xlabel("budget κ (largest number of edits)")
    axes.flat[0].set_ylabel("share of targets")
    if args.narrow:
        axes.flat[-1].set_ylabel("share of targets")
    if args.narrow:
        labels = ["LF-ATEX (recorded = holds on the full graph)", "ATEX-CF, recorded on its sub-graph", "ATEX-CF, recorded and holds on the full graph",
                  "ATEX-CF without pruning, holds (budget 5)"]
    else:
        labels = ["LF-ATEX: recorded = holds on the full graph", "ATEX-CF: recorded on its sub-graph", "ATEX-CF: recorded and holds on the full graph",
                  "ATEX-CF without pruning (budget 5): holds on the full graph"]
    fig.legend(handles, labels[:len(handles)], loc="upper center", ncol=1 if args.narrow else 2, frameon=False, fontsize=7.5, handlelength=3.2,
               columnspacing=2.0, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 1 - legend_h / size[1]))
    out = Path(args.metrics).parent
    stem = "budget_three_seeds" + ("_narrow" if args.narrow else "")
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{stem}.{ext}")
    print(f"wrote {out / stem}.svg and .pdf  (seeds {seeds}, budgets {budgets})")


if __name__ == "__main__":
    main()
