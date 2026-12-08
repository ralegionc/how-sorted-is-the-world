"""Figures for How Sorted Is the World. Dark posters, palette checked for colour blindness
(dataviz validator: key/value/text = blue/orange/aqua pass all-pairs on #191919)."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm  # noqa: E402

from corpus import ROOT, load_columns  # noqa: E402

FIG = ROOT / "figures"
RES = ROOT / "results"
BG, INK, INK2, GRID = "#191919", "#efefef", "#9c9c9c", "#2c2c2c"
CLS = {"key": "#338ced", "value": "#e76624", "text": "#00a888"}
CLS_LABEL = {"key": "Key columns (IDs, dates, counters)", "value": "Other numbers", "text": "Other text"}
GLOW = LinearSegmentedColormap.from_list("glow", [BG, "#0f4a96", "#338ced", "#9dc8f7", "#ffffff"])
DIVERGE = LinearSegmentedColormap.from_list("div", ["#eb6263", "#383838", "#338ced"])

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def title(fig, main, sub):
    fig.text(0.05, 0.965, main, fontsize=20, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.915, sub, fontsize=11.5, color=INK2, va="top")


def footer(fig, text):
    fig.text(0.05, 0.02, text, fontsize=8.5, color="#6c6c6c")


def hero(df, summary):
    """Every column as a point in (tau, S): random order collapses to the centre."""
    fig = plt.figure(figsize=(13, 9.5))
    title(fig, "How sorted is the world?",
          f"{len(df):,} distinct columns from {summary['tables_with_eligible_columns']:,} GitHub CSV files, each "
          "placed by how sorted it already is.\nLeft: the files as found. Right: the same columns shuffled, the "
          "random order that sort benchmarks usually assume.")
    bins = [np.linspace(-1, 1, 161), np.linspace(-0.6, 1.0, 129)]
    for i, (col_t, col_s, label) in enumerate((("tau", "S", "As found in the file"),
                                                ("tau_shuf", "S_shuf", "Same columns, shuffled"))):
        ax = fig.add_axes([0.06 + i * 0.47, 0.12, 0.42, 0.66])
        h, xe, ye = np.histogram2d(df[col_t].clip(-1, 1), df[col_s].clip(-0.6, 1.0), bins=bins)
        ax.imshow(h.T, origin="lower", extent=[-1, 1, -0.6, 1.0], aspect="auto", cmap=GLOW,
                  norm=LogNorm(vmin=1, vmax=h.max()), interpolation="nearest")
        ax.set_xlabel("Kendall tau between position and value\n(−1 sorted descending, +1 ascending)")
        if i == 0:
            ax.set_ylabel("Run sortedness S (1 = one single run, 0 = random)")
        ax.set_title(label, color=INK, fontsize=13, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
        share = (df["fully_sorted"] if i == 0 else df["fully_sorted_shuf"]).mean()
        ax.text(0.98, 0.02, f"{share:.1%} already fully sorted", transform=ax.transAxes,
                ha="right", va="bottom", color=INK, fontsize=11)
    footer(fig, "Data: GitTables 1M (Hulsebos et al. 2023), deduplicated by column content. Colour is log "
                "count of columns per cell. S uses the exact tie-aware expected number of runs.")
    fig.savefig(FIG / "hero_poles.png", dpi=170)
    plt.close(fig)


def class_hist(df):
    fig = plt.figure(figsize=(13, 6.8))
    title(fig, "Most of the order sits in the key columns",
          "Run sortedness S per column, by what the column holds. Grey outline: the same columns shuffled.")
    bins = np.linspace(-0.4, 1.0, 71)
    for i, c in enumerate(("key", "value", "text")):
        ax = fig.add_axes([0.06 + i * 0.31, 0.14, 0.27, 0.62])
        sub = df[df["cls"] == c]
        w = np.full(len(sub), 1 / len(sub))
        ax.hist(sub["S"].clip(-0.4, 1.0), bins=bins, weights=w, color=CLS[c], edgecolor=BG, linewidth=0.6)
        ax.hist(sub["S_shuf"].clip(-0.4, 1.0), bins=bins, weights=w, histtype="step", color=INK2, linewidth=1.2)
        ax.set_title(f"{CLS_LABEL[c]}\n{len(sub):,} columns, median S {sub['S'].median():.2f}",
                     color=INK, fontsize=11.5, loc="left")
        ax.set_xlabel("Run sortedness S")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1)
        if i == 0:
            ax.set_ylabel("Share of columns (log)")
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    footer(fig, "Classes come from a pre-registered rule on column name and type (PREREG.md). Columns below S = -0.4 are piled into the left-most bar. "
                "Column-weighted: one repository supplies 22% of columns; see README for repository-weighted numbers.")
    fig.savefig(FIG / "class_hist.png", dpi=170)
    plt.close(fig)


def dose(cm, summary):
    fig = plt.figure(figsize=(12, 7.5))
    h3 = summary["H3"]
    title(fig, "What the existing order saves Python's sort",
          f"Comparisons made by list.sort on the column as found, divided by comparisons on a shuffle of it. "
          f"{len(cm):,} sampled columns.\nAcross all of them together, the existing order saves "
          f"{h3['total_saving']:.0%} of comparisons.")
    ax = fig.add_axes([0.08, 0.12, 0.86, 0.66])
    edges = np.linspace(-0.2, 1.0, 25)
    mid = (edges[:-1] + edges[1:]) / 2
    for c in ("key", "value", "text"):
        sub = cm[cm["cls"] == c]
        idx = np.digitize(sub["S"], edges) - 1
        med = [sub["cmp_ratio"][idx == j].median() if (idx == j).sum() >= 30 else np.nan for j in range(len(mid))]
        q1 = [sub["cmp_ratio"][idx == j].quantile(0.25) if (idx == j).sum() >= 30 else np.nan for j in range(len(mid))]
        q3 = [sub["cmp_ratio"][idx == j].quantile(0.75) if (idx == j).sum() >= 30 else np.nan for j in range(len(mid))]
        ax.fill_between(mid, q1, q3, color=CLS[c], alpha=0.18, linewidth=0)
        ax.plot(mid, med, color=CLS[c], linewidth=2, marker="o", markersize=8, markeredgecolor=BG,
                markeredgewidth=2, label=CLS_LABEL[c])
    ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 4)))
    ax.text(-0.19, 1.02, "no saving", color=INK2, fontsize=9.5)
    ax.set_xlabel("Run sortedness S of the column as found")
    ax.set_ylabel("Comparisons, as found ÷ shuffled")
    ax.set_xlim(-0.2, 1.0)
    ax.set_ylim(0, 1.25)
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    footer(fig, "Lines are medians per S bin (bins with at least 30 columns), bands the middle half. CPython 3.13 "
                "list.sort (Powersort merge policy). Counts are exact, not timed.")
    fig.savefig(FIG / "comparison_dose.png", dpi=170)
    plt.close(fig)


def concentration(cm, df):
    """Where the savings are: a minority of columns carry nearly all of them."""
    fig = plt.figure(figsize=(13, 6.8))
    title(fig, "A fifth of the columns carry the savings",
          "Left: columns ranked by comparisons saved, against the running share of all savings. "
          "Right: longer columns are more often already sorted.")
    ax = fig.add_axes([0.07, 0.13, 0.4, 0.62])
    saved = (cm["cmp_shuf"] - cm["cmp_real"]).clip(lower=0).sort_values(ascending=False).to_numpy()
    cum = np.cumsum(saved) / saved.sum()
    x = np.arange(1, len(saved) + 1) / len(saved)
    ax.plot(x, cum, color=CLS["key"], linewidth=2)
    ax.plot([0, 1], [0, 1], color=INK2, linewidth=1, linestyle=(0, (4, 4)))
    for q in (0.05, 0.2):
        y = cum[int(q * len(cum)) - 1]
        ax.plot([q], [y], "o", color=CLS["key"], markersize=8, markeredgecolor=BG, markeredgewidth=2)
        ax.annotate(f"top {q:.0%} of columns:\n{y:.0%} of all savings", (q, y), xytext=(q + 0.08, y - 0.18),
                    color=INK, fontsize=10, arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.8))
    ax.text(0.55, 0.42, "if every column\nsaved the same", color=INK2, fontsize=9.5, rotation=0)
    ax.set_xlabel("Share of columns, most savings first")
    ax.set_ylabel("Share of all comparisons saved")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(color=GRID, linewidth=0.6)

    ax = fig.add_axes([0.56, 0.13, 0.4, 0.62])
    edges = [32, 100, 300, 1000, 3000, 10000, 10**9]
    labels = ["32–99", "100–299", "300–999", "1k–3k", "3k–10k", "10k+"]
    for c in ("key", "value", "text"):
        sub = df[df["cls"] == c]
        b = np.digitize(sub["n"], edges) - 1
        share = [sub["fully_sorted"][b == j].mean() for j in range(len(labels))]
        ax.plot(range(len(labels)), share, color=CLS[c], linewidth=2, marker="o", markersize=8,
                markeredgecolor=BG, markeredgewidth=2, label=CLS_LABEL[c])
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Column length (values)")
    ax.set_ylabel("Share already fully sorted")
    ax.set_ylim(0, None)
    ax.grid(color=GRID, linewidth=0.6)
    ax.legend(frameon=False, labelcolor=INK, loc="upper left")
    footer(fig, "Left: 200,000 sampled columns, exact CPython list.sort comparison counts, as found vs one shuffle. "
                "Right: all distinct columns.")
    fig.savefig(FIG / "savings_concentration.png", dpi=170)
    plt.close(fig)


def winner(t):
    real = t[t["order"] == "real"].copy()
    fig = plt.figure(figsize=(13, 7.2))
    title(fig, "When does the adaptive sort win?",
          "Share of real numeric columns where the run-aware sort beats the default fast sort, by how sorted "
          "the column is and how long.\nBlue: adaptive wins. Red: it loses.")
    sb = np.array([-0.3, 0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.01])
    nb = np.array([1e3, 3e3, 1e4, 3e4, 1e5, 1e7])
    pairs = (("numpy: Timsort (kind='stable') vs quicksort", "np_stable_ns", "np_quick_ns"),
             ("Rust: driftsort (sort) vs ipnsort (sort_unstable)", "rs_stable_ns", "rs_unstable_ns"))
    for i, (lab, ad, nad) in enumerate(pairs):
        ax = fig.add_axes([0.06 + i * 0.45, 0.15, 0.38, 0.6])
        win = (real[ad] < real[nad]).astype(float)
        si = np.digitize(real["S"].clip(-0.29, 1.0), sb) - 1
        ni = np.digitize(real["n"], nb) - 1
        grid = np.full((len(nb) - 1, len(sb) - 1), np.nan)
        cnt = np.zeros_like(grid)
        for a in range(len(nb) - 1):
            for b in range(len(sb) - 1):
                m = (ni == a) & (si == b)
                cnt[a, b] = m.sum()
                if m.sum() >= 10:
                    grid[a, b] = win[m].mean()
        im = ax.imshow(grid, origin="lower", aspect="auto", cmap=DIVERGE, norm=TwoSlopeNorm(0.5, 0, 1))
        for a in range(grid.shape[0]):
            for b in range(grid.shape[1]):
                if not np.isnan(grid[a, b]):
                    ax.text(b, a, f"{grid[a, b]:.0%}", ha="center", va="center", fontsize=8.5, color=INK)
        ax.set_xticks(np.arange(len(sb)) - 0.5, ["", "0", ".1", ".25", ".5", ".75", ".9", ".99", "1"])
        ax.set_yticks(np.arange(len(nb)) - 0.5, ["1k", "3k", "10k", "30k", "100k", ""])
        ax.set_xlabel("Run sortedness S")
        ax.set_ylabel("Column length")
        ax.set_title(lab, color=INK, fontsize=11.5, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    cax = fig.add_axes([0.9, 0.15, 0.012, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Share of columns where adaptive wins", color=INK2)
    cb.outline.set_visible(False)
    footer(fig, "Median of 7 timed runs per column on one laptop CPU (Intel, AVX2). Cells need at least 10 columns. "
                "Timings are machine-specific; the comparison counts are not.")
    fig.savefig(FIG / "winner_map.png", dpi=170)
    plt.close(fig)


ORDER_CATS = ["ascending", "descending strict", "descending with ties", "partly sorted (S ≥ 0.5)", "unsorted (S < 0.5)"]
SYNTH_FOR = {"ascending": "sorted", "descending strict": "reversed (strict)",
             "descending with ties": "reversed with ties", "partly sorted (S ≥ 0.5)": "two sorted halves",
             "unsorted (S < 0.5)": "random"}


def order_cat(d):
    return np.select([d["runs_up"] == 1, (d["runs_down"] == 1) & (d["k"] == d["n"]),
                      (d["runs_down"] == 1) & (d["k"] < d["n"]), d["S"] >= 0.5], ORDER_CATS[:4], ORDER_CATS[4])


def direction(t, synth):
    real = t[t["order"] == "real"].copy()
    real["cat"] = order_cat(real)
    fig = plt.figure(figsize=(13, 6.6))
    title(fig, "Which kind of order pays?",
          "Median speed-up of the run-aware sort over the default sort on real numeric columns (n ≥ 1,000), "
          "by the kind of order found.\nRight of the line: the run-aware sort is faster. Hollow rings: made-up "
          "inputs of the same kind (n = 2,000), the textbook answer.")
    pairs = (("numpy: Timsort vs quicksort", "np_stable_ns", "np_quick_ns", "numpy_timsort_speedup"),
             ("Rust: driftsort vs ipnsort", "rs_stable_ns", "rs_unstable_ns", "rust_driftsort_speedup"))
    syn = synth[synth["n"] == 2000].set_index("case")
    for i, (lab, ad, nad, scol) in enumerate(pairs):
        ax = fig.add_axes([0.2 + i * 0.41, 0.14, 0.33, 0.62])
        y = np.arange(len(ORDER_CATS))[::-1]
        for yy, c in zip(y, ORDER_CATS):
            sub = real[real["cat"] == c]
            if len(sub) >= 10:
                sp = float((sub[nad] / sub[ad]).median())
                ax.barh(yy, np.log2(sp), height=0.55, color=CLS["key"], edgecolor=BG, linewidth=2)
                ax.text(np.log2(sp) + (0.15 if sp >= 1 else -0.15), yy + 0.3, f"{sp:.2g}×  ({len(sub):,})",
                        va="center", ha="left" if sp >= 1 else "right", fontsize=9.5, color=INK)
            s = syn.loc[SYNTH_FOR[c], scol]
            ax.plot(np.log2(s), yy, "o", markersize=9, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.6)
        ax.axvline(0, color=INK2, linewidth=1)
        ticks = [1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16]
        ax.set_xticks(np.log2(ticks), ["⅛", "¼", "½", "1", "2", "4", "8", "16"])
        ax.set_xlim(np.log2(1 / 8), np.log2(16))
        ax.set_yticks(y, ORDER_CATS if i == 0 else [""] * len(y))
        ax.set_xlabel("Speed-up of the run-aware sort (log scale)")
        ax.set_title(lab, color=INK, fontsize=11.5, loc="left")
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    footer(fig, "Numbers in brackets: real columns per bar. Median of 7 timed runs per column on one laptop CPU (AVX2). "
                "numpy's Timsort and Rust's driftsort only reverse strictly descending runs (to keep ties in order).")
    fig.savefig(FIG / "which_order_pays.png", dpi=170)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    summary = json.loads((RES / "summary.json").read_text())
    df = load_columns()
    hero(df, summary)
    class_hist(df)
    if (RES / "comparisons.parquet").exists():
        cm = pd.read_parquet(RES / "comparisons.parquet")
        dose(cm, summary)
        concentration(cm, df)
    if (RES / "timing.parquet").exists():
        t = pd.read_parquet(RES / "timing.parquet")
        winner(t)
        if (RES / "synthetic.csv").exists():
            direction(t, pd.read_csv(RES / "synthetic.csv"))


if __name__ == "__main__":
    main()
