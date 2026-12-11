"""Round 3 figures: what explains the gap, and the descending-only check."""
import json

import numpy as np
import pandas as pd

from analyze import sorted_kind
from analyze3 import BINS
from figures import BG, CLS, FIG, GRID, INK, INK2, RES, footer, plt, title

R1, R2 = "#9c9c9c", "#338ced"


def gap(s):
    a = s["part_a"]
    fig = plt.figure(figsize=(13.5, 7.2))
    l1 = a["L1"]
    title(fig, "Length does not explain the gap: it opens in long tables",
          f"Fully sorted share by column length, dates in time order. Overall: GitHub {l1['round1_share']:.1%}, "
          f"open data {l1['round2_share']:.1%}.\nGiven GitHub's mix of lengths and classes, open data would be "
          f"{l1['round2_standardised_to_round1']['est']:.1%}: length closes "
          f"{l1['gap_closed']['est']:.0%} of the gap, not the half I predicted.")
    ax = fig.add_axes([0.07, 0.14, 0.5, 0.62])
    x = np.arange(len(BINS))
    for name, col, lab, dx in (("round1", R1, "Round 1, GitHub", -0.06), ("round2", R2, "Round 2, open data", 0.06)):
        sb = a["share_by_length"][name]
        xs = [i + dx for i, b in enumerate(BINS) if b in sb and sb[b]["columns"] >= 100]
        bs = [b for b in BINS if b in sb and sb[b]["columns"] >= 100]
        est = np.array([sb[b]["est"] for b in bs])
        lo = np.array([sb[b]["lo"] for b in bs])
        hi = np.array([sb[b]["hi"] for b in bs])
        ax.vlines(xs, lo, hi, color=col, linewidth=1.5)
        ax.plot(xs, est, color=col, linewidth=2, marker="o", markersize=8, markeredgecolor=BG,
                markeredgewidth=2, label=lab)
    ax.set_xticks(x, BINS)
    ax.set_xlabel("Values in the column")
    ax.set_ylabel("Share fully sorted")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(0, 0.26)
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    ax.set_title("GitHub columns get more sorted with length; open data less", color=INK, fontsize=12, loc="left")
    # right: where the columns are
    ax = fig.add_axes([0.66, 0.14, 0.3, 0.62])
    n1 = np.array([a["share_by_length"]["round1"].get(b, {"columns": 0})["columns"] for b in BINS], float)
    n2 = np.array([a["share_by_length"]["round2"].get(b, {"columns": 0})["columns"] for b in BINS], float)
    ax.barh(x + 0.2, n1 / n1.sum(), height=0.38, color=R1, edgecolor=BG, linewidth=1.5, label="Round 1, GitHub")
    ax.barh(x - 0.2, n2 / n2.sum(), height=0.38, color=R2, edgecolor=BG, linewidth=1.5, label="Round 2, open data")
    ax.set_yticks(x, BINS)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Share of columns")
    ax.set_title("How long the columns are", color=INK, fontsize=12, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, labelcolor=INK, loc="center right")
    footer(fig, "Round 1 counts each repository once, round 2 each dataset once; vertical lines are 95% intervals "
                "(repositories or portals resampled). Bins with fewer than 100 columns are not drawn.")
    fig.savefig(FIG / "round3_length.png", dpi=170)
    plt.close(fig)


def check():
    fig = plt.figure(figsize=(13.5, 6.6))
    title(fig, "Checking only for backwards order",
          "Stable argsort time with a check first, divided by plain numpy stable argsort, on the 4,229 "
          "round-1 GitHub columns.\nBelow 1: the check helps. Medians of 7 runs per column, one thread.")
    t = pd.read_parquet(RES / "timing3_round1.parquet")
    sk = sorted_kind(t)
    kinds = [("ascending", "Ascending"), ("descending with ties", "Descending,\nwith ties"), ("not sorted", "Not sorted")]
    ax = fig.add_axes([0.08, 0.14, 0.5, 0.62])
    x = np.arange(len(kinds))
    for j, (col, lab, c) in enumerate((("pre_argsort_stable_ns", "Round 2: check both directions", CLS["value"]),
                                       ("desc_argsort_stable_ns", "Round 3: check descending only", CLS["key"]))):
        v = [float((t[col] / t["np_argsort_stable_ns"])[sk == k].median()) for k, _ in kinds]
        ax.bar(x + (j - 0.5) * 0.36, v, width=0.34, color=c, edgecolor=BG, linewidth=1.5, label=lab)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.36, vi + 0.02, f"{vi:.2f}", ha="center", fontsize=9.5, color=INK)
    ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 4)))
    ax.set_xticks(x, [f"{lab}\n({(sk == k).sum():,} columns)" for k, lab in kinds])
    ax.set_ylabel("Time ratio (check ÷ plain)")
    ax.set_ylim(0, 1.55)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    ax.set_title("Time ratio by kind of column", color=INK, fontsize=12, loc="left")
    ax = fig.add_axes([0.67, 0.14, 0.29, 0.62])
    m = sk == "ascending"
    extra = (t["desc_argsort_stable_ns"] - t["np_argsort_stable_ns"])[m] / 1000
    ax.scatter(t["n"][m], extra, s=10, color=CLS["key"], alpha=0.5, linewidths=0)
    ax.axhline(float(extra.median()), color=INK, linewidth=1.2)
    ax.text(t["n"][m].max(), float(extra.median()) + 0.3, f"median {extra.median():.1f} µs", ha="right",
            color=INK, fontsize=10)
    ax.set_xscale("log")
    ax.set_ylim(-3, 8)
    ax.set_xlabel("Values in the column")
    ax.set_ylabel("Extra time on ascending columns (µs)")
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_title("A fixed cost, not a scan", color=INK, fontsize=12, loc="left")
    footer(fig, "The descending-only check stops at the first increase, so on ascending input it reads two values. "
                "The extra time does not grow with length: it is the cost of calling into Python and Numba.")
    fig.savefig(FIG / "round3_check.png", dpi=170)
    plt.close(fig)


def main():
    s = json.loads((RES / "summary_round3.json").read_text())
    gap(s)
    check()


if __name__ == "__main__":
    main()
