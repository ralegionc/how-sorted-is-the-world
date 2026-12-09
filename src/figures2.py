"""Round 2 figures: replication on open data, and the linear pre-check."""
import json

import numpy as np
import pandas as pd

from analyze import repo_weights, sorted_kind
from analyze2 import load_round2
from corpus import load_columns
from figures import BG, CLS, CLS_LABEL, FIG, GRID, INK, INK2, RES, footer, plt, title

R1, R2 = "#9c9c9c", "#338ced"   # round 1 grey, round 2 blue (the new evidence carries the colour)


def wmedian(x, w):
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def replication(r1, r2, s2):
    fig = plt.figure(figsize=(13.5, 7.2))
    a = s2["part_a"]
    title(fig, "Round 2: same shape, lower levels, in government open data",
          f"Round 1: GitHub CSVs, each repository counted once. Round 2: {a['datasets']:,} datasets from "
          f"{a['portals']} open-data portals (at most 25 each), each dataset counted once.")
    # A: fully sorted share by class
    ax = fig.add_axes([0.2, 0.14, 0.27, 0.6])
    w1 = repo_weights(r1)
    w2 = (1.0 / r2.groupby("member")["member"].transform("size")).to_numpy()
    for j, c in enumerate(("key", "value", "text")):
        m1, m2 = (r1["cls"] == c).to_numpy(), (r2["cls"] == c).to_numpy()
        v1 = np.average(r1["fully_sorted"][m1], weights=w1[m1])
        v2 = a["P1"]["fully_sorted_share"][c]
        ax.barh(j + 0.2, v1, height=0.36, color=R1, edgecolor=BG, linewidth=2)
        ax.barh(j - 0.2, v2["est"], height=0.36, color=R2, edgecolor=BG, linewidth=2)
        ax.plot([v2["lo"], v2["hi"]], [j - 0.2, j - 0.2], color=INK, linewidth=1.4)
        ax.text(v1 + 0.008, j + 0.2, f"{v1:.0%}", va="center", fontsize=9.5, color=INK2)
        ax.text(v2["hi"] + 0.008, j - 0.2, f"{v2['est']:.0%}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks([0, 1, 2], [CLS_LABEL[c].replace(" (", "\n(") for c in ("key", "value", "text")])
    ax.invert_yaxis()
    ax.set_xlabel("Share of columns already fully sorted")
    ax.set_title("Where the sorted columns are", color=INK, fontsize=12, loc="left")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=R1), plt.Rectangle((0, 0), 1, 1, color=R2)],
              labels=["Round 1, GitHub", "Round 2, open data"], frameon=False, labelcolor=INK, loc="lower right")
    # B: the savings cliff
    ax = fig.add_axes([0.57, 0.14, 0.38, 0.6])
    cm = pd.read_parquet(RES / "comparisons.parquet")
    wc = repo_weights(cm)
    edges = np.linspace(-0.2, 1.0, 25)
    mid = (edges[:-1] + edges[1:]) / 2
    r2r = (r2["cmp_real"] / r2["cmp_shuf"]).to_numpy()
    for lab, s, ratio, w, col in (("Round 1, GitHub", cm["S"].to_numpy(), cm["cmp_ratio"].to_numpy(), wc, R1),
                                  ("Round 2, open data", r2["S"].to_numpy(), r2r, w2, R2)):
        b = np.digitize(s, edges) - 1
        med = [wmedian(ratio[b == j], w[b == j]) if (b == j).sum() >= 30 else np.nan for j in range(len(mid))]
        ax.plot(mid, med, color=col, linewidth=2, marker="o", markersize=8, markeredgecolor=BG,
                markeredgewidth=2, label=lab)
    ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 4)))
    ax.axvspan(0.85, 1.0, color="#2c2c2c", zorder=0)
    ax.text(0.86, 1.08, "the cliff", color=INK2, fontsize=10)
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel("Run sortedness S of the column as found")
    ax.set_ylabel("Comparisons, as found ÷ shuffled")
    ax.set_title("What Python's sort saves", color=INK, fontsize=12, loc="left")
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, labelcolor=INK, loc="lower left")
    footer(fig, "Bars: weighted shares; lines through the round-2 bars are 95% intervals that resample whole portals. "
                "Right: weighted medians per S bin (bins with at least 30 columns). Exact CPython 3.13 comparison counts.")
    fig.savefig(FIG / "round2_replication.png", dpi=170)
    plt.close(fig)


def fix(t, t1, s2):
    cats = ["ascending", "descending strict", "descending with ties", "not sorted"]
    labels = ["Ascending", "Descending,\nno ties", "Descending,\nwith ties", "Not sorted"]
    fig = plt.figure(figsize=(13.5, 7.0))
    b = s2["part_b_round2"]
    title(fig, "A one-pass check before sorting",
          "Speed-up from first checking whether the column is already in order (and reversing it if it runs "
          "backwards).\n"
          f"Numeric columns with n ≥ 1,000: {b['columns']:,} from open data, "
          f"{s2['part_b_round1']['columns']:,} from the round-1 timing set. "
          "Right of the line: the check helps.")
    pairs = (("Sort values, open data\ncheck + quicksort vs quicksort", "np_quick_ns", "pre_quick_ns", t),
             ("Stable argsort, open data\ncheck + argsort vs argsort", "np_argsort_stable_ns", "pre_argsort_stable_ns", t),
             ("Stable argsort, round-1 GitHub\ncheck + argsort vs argsort", "np_argsort_stable_ns", "pre_argsort_stable_ns", t1))
    for i, (lab, base, new, d) in enumerate(pairs):
        sk = sorted_kind(d)
        ax = fig.add_axes([0.13 + i * 0.29, 0.13, 0.24, 0.6])
        y = np.arange(len(cats))[::-1]
        for yy, c in zip(y, cats):
            m = sk == c
            if m.sum() < 5:
                ax.text(np.log2(1.15), yy, "too few columns", ha="left", va="center", fontsize=9, color=INK2)
                continue
            sp = float((d[base] / d[new])[m].median())
            ax.barh(yy, np.log2(sp), height=0.55, color=CLS["key"] if sp >= 1 else CLS["value"],
                    edgecolor=BG, linewidth=2)
            ax.text(np.log2(sp) + (0.2 if sp >= 1 else -0.2), yy + 0.36, f"{sp:.2g}×  ({m.sum():,})",
                    ha="left" if sp >= 1 else "right", va="center", fontsize=9.5, color=INK)
        ax.axvline(0, color=INK2, linewidth=1)
        ticks = [1 / 4, 1, 4, 16, 64]
        ax.set_xticks(np.log2(ticks), ["¼", "1", "4", "16", "64"])
        ax.set_xlim(np.log2(1 / 4), np.log2(128))
        ax.set_yticks(y, labels if i == 0 else [""] * len(y))
        ax.set_title(lab, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("Median speed-up (log scale)")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.spines["left"].set_visible(False)
    f1 = b["F1"]["sum_ms"]
    footer(fig, f"Total time over all columns: numpy quicksort {f1['np_quick']:.0f} ms, numpy stable "
                f"{f1['np_stable']:.0f} ms, check + quicksort {f1['pre_quick']:.0f} ms (open data). Median of 7 runs, one laptop CPU. "
                "Output identical to numpy's (tests/test_precheck.py).")
    fig.savefig(FIG / "round2_precheck.png", dpi=170)
    plt.close(fig)


def main():
    s2 = json.loads((RES / "summary_round2.json").read_text())
    replication(load_columns(), load_round2(), s2)
    if (RES / "timing2_round2.parquet").exists() and "part_b_round2" in s2:
        fix(pd.read_parquet(RES / "timing2_round2.parquet"), pd.read_parquet(RES / "timing2_round1.parquet"), s2)


if __name__ == "__main__":
    main()
