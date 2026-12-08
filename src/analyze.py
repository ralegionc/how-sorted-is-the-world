"""Test the pre-registered hypotheses (PREREG.md) and write results/summary.json.

Confidence intervals are repository-clustered Poisson bootstraps (1,000 draws): each repository
gets a Poisson(1) weight per draw, so all columns from one repository move together.
"""
import json
import sys

import numpy as np
import pandas as pd

from corpus import ROOT, load_columns

B = 1000
RES = ROOT / "results"


class Boot:
    """Clustered bootstrap for shares and medians over one set of rows."""

    def __init__(self, clusters, seed=20261206):
        codes, uniq = pd.factorize(clusters)
        self.codes = codes
        self.k = len(uniq)
        self.w = np.random.default_rng(seed).poisson(1.0, size=(B, self.k)).astype(np.float64)

    def share(self, x):
        x = np.asarray(x, dtype=np.float64)
        num = np.bincount(self.codes, weights=x, minlength=self.k)
        den = np.bincount(self.codes, minlength=self.k).astype(np.float64)
        draws = (self.w @ num) / (self.w @ den)
        return float(x.mean()), *np.percentile(draws, [2.5, 97.5])

    def median(self, x):
        x = np.asarray(x, dtype=np.float64)
        order = np.argsort(x, kind="stable")
        xs, cs = x[order], self.codes[order]
        draws = np.empty(B)
        for b in range(B):
            cw = np.cumsum(self.w[b][cs])
            draws[b] = xs[np.searchsorted(cw, cw[-1] / 2)]
        return float(np.median(x)), *np.percentile(draws, [2.5, 97.5])


def cluster_ids(df):
    # tables without a GitHub URL are their own cluster
    return np.where(df["repo"] != "", df["repo"], df["zip"] + "/" + df["member"])


def subset_boot(df, mask):
    sub = df[mask]
    return sub, Boot(cluster_ids(sub))


def fmt(t):
    return {"est": round(t[0], 4), "lo": round(t[1], 4), "hi": round(t[2], 4)}


def weighted_median(x, w):
    order = np.argsort(x, kind="stable")
    cw = np.cumsum(w[order])
    return float(np.asarray(x)[order][np.searchsorted(cw, cw[-1] / 2)])


def shape_of(df):
    """Exploratory pattern labels (not pre-registered)."""
    at, s = df["tau"].abs(), df["S"]
    lab = np.full(len(df), "other", dtype=object)
    lab[(s.abs() < 0.1) & (at < 0.1)] = "random-like"
    lab[(s > 0.5) & (at < 0.5)] = "grouped"
    lab[(at >= 0.5) & ~df["fully_sorted"]] = "nearly sorted"
    lab[df["fully_sorted"]] = "fully sorted"
    lab[s < -0.2] = "zig-zag"
    return lab


def sorted_kind(d):
    """Ascending, strictly descending, descending with ties, or not sorted (exploratory)."""
    return np.select([d["runs_up"] == 1, (d["runs_down"] == 1) & (d["k"] == d["n"]),
                      (d["runs_down"] == 1) & (d["k"] < d["n"])],
                     ["ascending", "descending strict", "descending with ties"], "not sorted")


def repo_weights(df):
    """Weights that make every repository (or URL-less table) count once in total."""
    cl = pd.Series(cluster_ids(df))
    return 1.0 / cl.map(cl.value_counts()).to_numpy()


def h12_view(df, w):
    """H1 and H2 point estimates under a given column weighting (robustness, not the test)."""
    w = np.asarray(w, dtype=float)
    r = {"columns": len(df),
         "fully_sorted_share": round(float(np.average(df["fully_sorted"], weights=w)), 4),
         "median_abs_tau": round(weighted_median(df["abs_tau"].to_numpy(), w), 4)}
    for c in ("key", "value", "text"):
        m = (df["cls"] == c).to_numpy()
        r[f"median_S_{c}"] = round(weighted_median(df.loc[m, "S"].to_numpy(), w[m]), 4)
        r[f"median_abs_tau_{c}"] = round(weighted_median(df.loc[m, "abs_tau"].to_numpy(), w[m]), 4)
        r[f"fully_sorted_share_{c}"] = round(float(np.average(df.loc[m, "fully_sorted"], weights=w[m])), 4)
    r["H1_pass"] = bool(r["fully_sorted_share"] >= 0.10 and r["median_abs_tau"] >= 0.20)
    r["H2_pass"] = bool(r["median_S_value"] < 0.10 and r["median_abs_tau_value"] < 0.10 and r["median_S_key"] > 0.80)
    return r


def exploratory(df):
    ex = {}
    # every repository counts equally (robustness against a few huge repositories)
    vc = df["repo"][df["repo"] != ""].value_counts()
    ex["concentration"] = {"top1_repo": vc.index[0], "top1_share": round(vc.iloc[0] / len(df), 4),
                           "top10_share": round(vc.head(10).sum() / len(df), 4),
                           "top100_share": round(vc.head(100).sum() / len(df), 4)}
    ex["views"] = {"column_level": h12_view(df, np.ones(len(df))),
                   "repo_equal_weight": h12_view(df, repo_weights(df))}
    drop = ~df["repo"].isin(vc.index[:10])
    ex["views"]["without_top10_repos"] = h12_view(df[drop], np.ones(int(drop.sum())))
    lab = shape_of(df)
    ex["shapes"] = {k: round(v, 4) for k, v in pd.Series(lab).value_counts(normalize=True).items()}
    ex["shapes_by_class"] = {c: {k: round(v, 4) for k, v in pd.Series(lab[(df["cls"] == c).to_numpy()])
                                 .value_counts(normalize=True).items()} for c in ("key", "value", "text")}
    ex["fully_sorted_first_col"] = round(float(df.loc[df["pos"] == 0, "fully_sorted"].mean()), 4)
    ex["fully_sorted_other_cols"] = round(float(df.loc[df["pos"] > 0, "fully_sorted"].mean()), 4)
    ex["fully_sorted_desc_share_of_sorted"] = round(float((df.loc[df["fully_sorted"], "tau"] < 0).mean()), 4)
    sk = sorted_kind(df)
    fs = sk != "not sorted"
    rw = repo_weights(df)
    ex["sorted_kind_column_level"] = {k: round(float((sk[fs] == k).mean()), 4) for k in np.unique(sk[fs])}
    ex["sorted_kind_repo_equal"] = {k: round(float(rw[fs][sk[fs] == k].sum() / rw[fs].sum()), 4)
                                    for k in np.unique(sk[fs])}
    ex["by_n"] = {f"{lo}-{hi}": round(float(df.loc[(df["n"] >= lo) & (df["n"] < hi), "fully_sorted"].mean()), 4)
                  for lo, hi in ((32, 100), (100, 1000), (1000, 10000), (10000, 10**9))}
    return ex


def main():
    raw = load_columns(dedup=False)
    df = load_columns()
    out = {"columns_scanned": len(raw), "columns_dedup": len(df),
           "tables_with_eligible_columns": int(raw[["zip", "member"]].drop_duplicates().shape[0]),
           "repos_with_eligible_columns": int(raw.loc[raw["repo"] != "", "repo"].nunique()),
           "tables": int(df[["zip", "member"]].drop_duplicates().shape[0]),
           "repos": int(df.loc[df["repo"] != "", "repo"].nunique()),
           "by_class": df["cls"].value_counts().to_dict(), "by_kind": df["kind"].value_counts().to_dict(),
           "median_n": float(df["n"].median())}
    boot = Boot(cluster_ids(df))
    df["abs_tau"] = df["tau"].abs()
    df["abs_tau_shuf"] = df["tau_shuf"].abs()

    # placebo (shuffled copies through the same pipeline)
    out["placebo"] = {"fully_sorted_share": fmt(boot.share(df["fully_sorted_shuf"])),
                      "median_S": fmt(boot.median(df["S_shuf"])),
                      "median_abs_tau": fmt(boot.median(df["abs_tau_shuf"]))}

    # H1
    h1a = boot.share(df["fully_sorted"])
    h1b = boot.median(df["abs_tau"])
    out["H1"] = {"fully_sorted_share": fmt(h1a), "median_abs_tau": fmt(h1b),
                 "pass": bool(h1a[0] >= 0.10 and h1b[0] >= 0.20)}

    # H2
    h2 = {}
    for c in ("key", "value", "text"):
        sub, b = subset_boot(df, df["cls"] == c)
        h2[c] = {"n": len(sub), "median_S": fmt(b.median(sub["S"])),
                 "median_abs_tau": fmt(b.median(sub["abs_tau"])),
                 "fully_sorted_share": fmt(b.share(sub["fully_sorted"]))}
    h2["pass"] = bool(h2["value"]["median_S"]["est"] < 0.10 and h2["value"]["median_abs_tau"]["est"] < 0.10
                      and h2["key"]["median_S"]["est"] > 0.80)
    out["H2"] = h2

    # H3
    cmpf = RES / "comparisons.parquet"
    if cmpf.exists():
        cm = pd.read_parquet(cmpf)
        b = Boot(cluster_ids(cm))
        h3 = {"n": len(cm), "median_ratio_all": fmt(b.median(cm["cmp_ratio"])),
              "placebo_median_ratio": fmt(b.median(cm["cmp_ratio_placebo"])),
              "total_saving": round(1 - cm["cmp_real"].sum() / cm["cmp_shuf"].sum(), 4)}
        for c in ("key", "value", "text"):
            sub, bb = subset_boot(cm, cm["cls"] == c)
            h3[f"median_ratio_{c}"] = fmt(bb.median(sub["cmp_ratio"]))
        h3["pass"] = bool(h3["median_ratio_all"]["est"] <= 0.80 and h3["median_ratio_value"]["est"] >= 0.95)
        w = repo_weights(cm)
        h3["repo_equal_weight"] = {"median_ratio_all": round(weighted_median(cm["cmp_ratio"].to_numpy(), w), 4),
                                   **{f"median_ratio_{c}": round(weighted_median(
                                       cm.loc[cm["cls"] == c, "cmp_ratio"].to_numpy(), w[(cm["cls"] == c).to_numpy()]), 4)
                                      for c in ("key", "value", "text")},
                                   "total_saving": round(1 - float(np.sum(w * cm["cmp_real"]) / np.sum(w * cm["cmp_shuf"])), 4)}
        h3["share_saving_at_least_20pct"] = round(float((cm["cmp_ratio"] <= 0.8).mean()), 4)
        sk = sorted_kind(cm)
        h3["median_ratio_by_sorted_kind"] = {k: round(float(cm["cmp_ratio"][sk == k].median()), 4) for k in np.unique(sk)}
        saved = np.sort((cm["cmp_shuf"] - cm["cmp_real"]).clip(lower=0).to_numpy())[::-1]
        cum = np.cumsum(saved) / saved.sum()
        h3["savings_share_top5pct"] = round(float(cum[int(0.05 * len(cum)) - 1]), 4)
        h3["savings_share_top20pct"] = round(float(cum[int(0.20 * len(cum)) - 1]), 4)
        out["H3"] = h3

    # H4
    tf = RES / "timing.parquet"
    if tf.exists():
        t = pd.read_parquet(tf)
        real = t[t["order"] == "real"].copy()
        h4 = {"n_columns": len(real)}
        for lib, ad, nad in (("numpy", "np_stable_ns", "np_quick_ns"), ("rust", "rs_stable_ns", "rs_unstable_ns")):
            win = real[ad] < real[nad]
            hi, lo = real["S"] >= 0.5, real["S"] < 0.1
            sh, bh = subset_boot(real, hi)
            sl, bl = subset_boot(real, lo)
            r = {"n_hi": int(hi.sum()), "n_lo": int(lo.sum()),
                 "adaptive_wins_when_S_ge_0.5": fmt(bh.share(win[hi])),
                 "adaptive_loses_when_S_lt_0.1": fmt(bl.share(~win[lo])),
                 "median_speedup_adaptive_over_other_hi": round(float((real.loc[hi, nad] / real.loc[hi, ad]).median()), 3),
                 "median_speedup_adaptive_over_other_lo": round(float((real.loc[lo, nad] / real.loc[lo, ad]).median()), 3)}
            r["pass"] = bool(r["adaptive_wins_when_S_ge_0.5"]["est"] >= 0.70
                             and r["adaptive_loses_when_S_lt_0.1"]["est"] >= 0.70)
            w = repo_weights(real)
            r["repo_equal_weight"] = {
                "adaptive_wins_when_S_ge_0.5": round(float(np.average(win[hi], weights=w[hi.to_numpy()])), 4),
                "adaptive_loses_when_S_lt_0.1": round(float(np.average(~win[lo], weights=w[lo.to_numpy()])), 4)}
            sk = sorted_kind(real)
            r["median_speedup_by_sorted_kind"] = {k: {"columns": int((sk == k).sum()),
                                                      "speedup": round(float((real[nad] / real[ad])[sk == k].median()), 3)}
                                                  for k in np.unique(sk)}
            h4[lib] = r
        out["H4"] = h4

    out["exploratory"] = exploratory(df)
    text = json.dumps(out, indent=1)
    (RES / "summary.json").write_text(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())
