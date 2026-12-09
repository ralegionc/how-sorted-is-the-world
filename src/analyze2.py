"""Round 2: test PREREG_ROUND2.md and write results/summary_round2.json.

Primary weighting: every dataset counts equally (column weight = 1 / eligible columns in its
dataset). Intervals: 1,000 bootstrap draws that resample whole portals (Poisson weights).
"""
import json
import pathlib

import numpy as np
import pandas as pd

from analyze import sorted_kind

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
B = 1000


def load_round2(dedup=True):
    parts = sorted((RES / "opendata_cols").glob("*.parquet"))
    if parts:  # per-dataset files from opendata.py; also refresh the combined copy kept in git
        df = pd.concat([pd.read_parquet(p) for p in parts if p.stat().st_size > 0], ignore_index=True)
        df.to_parquet(RES / "opendata_columns.parquet", index=False)
    else:
        df = pd.read_parquet(RES / "opendata_columns.parquet")
    df = df.sort_values(["repo", "member", "pos"], kind="stable").reset_index(drop=True)
    if dedup:
        df = df.drop_duplicates("hash", keep="first").reset_index(drop=True)
    return df


class WBoot:
    """Portal-clustered bootstrap with fixed column weights."""

    def __init__(self, df, seed=20261209):
        self.codes, uniq = pd.factorize(df["repo"])
        self.k = len(uniq)
        self.cw = (1.0 / df.groupby("member")["member"].transform("size")).to_numpy()
        self.pw = np.random.default_rng(seed).poisson(1.0, size=(B, self.k)).astype(float)

    def sub(self, mask):
        s = object.__new__(WBoot)
        mask = np.asarray(mask)
        s.codes, s.k, s.cw, s.pw = self.codes[mask], self.k, self.cw[mask], self.pw
        return s

    def share(self, x):
        x = np.asarray(x, dtype=float)
        num = np.bincount(self.codes, weights=x * self.cw, minlength=self.k)
        den = np.bincount(self.codes, weights=self.cw, minlength=self.k)
        draws = (self.pw @ num) / (self.pw @ den)
        return float(np.sum(x * self.cw) / np.sum(self.cw)), *np.nanpercentile(draws, [2.5, 97.5])

    def median(self, x):
        x = np.asarray(x, dtype=float)
        o = np.argsort(x, kind="stable")
        xs, cs, ws = x[o], self.codes[o], self.cw[o]
        est = xs[np.searchsorted(np.cumsum(ws), ws.sum() / 2)]
        draws = np.empty(B)
        for b in range(B):
            cw = np.cumsum(self.pw[b][cs] * ws)
            draws[b] = xs[min(np.searchsorted(cw, cw[-1] / 2), len(xs) - 1)]
        return float(est), *np.percentile(draws, [2.5, 97.5])


def fmt(t):
    return {"est": round(t[0], 4), "lo": round(t[1], 4), "hi": round(t[2], 4)}


def ratio_ci(boot, x, m1, m2):
    """Weighted mean of x in m1 divided by weighted mean in m2, with portal bootstrap."""
    x = np.asarray(x, dtype=float)
    out = []
    for m in (m1, m2):
        m = np.asarray(m)
        num = np.bincount(boot.codes[m], weights=(x * boot.cw)[m], minlength=boot.k)
        den = np.bincount(boot.codes[m], weights=boot.cw[m], minlength=boot.k)
        out.append((num.sum() / den.sum(), (boot.pw @ num) / (boot.pw @ den)))
    est = out[0][0] / out[1][0]
    with np.errstate(divide="ignore", invalid="ignore"):
        draws = out[0][1] / out[1][1]
    draws = np.where(np.isfinite(draws), draws, np.nan)  # draws that lost every portal of a class
    return float(est), *np.nanpercentile(draws, [2.5, 97.5])


def savings_top20(boot, saved):
    """Share of (weighted) comparisons saved carried by the top 20% of (weighted) columns."""
    def stat(w):
        o = np.argsort(-saved, kind="stable")
        cw = np.cumsum(w[o]) / w.sum()
        cs = np.cumsum((saved * w)[o]) / np.sum(saved * w)
        return cs[min(np.searchsorted(cw, 0.2), len(cs) - 1)]
    est = stat(boot.cw)
    draws = [stat(boot.cw * boot.pw[b][boot.codes]) for b in range(200)]
    return float(est), *np.percentile(draws, [2.5, 97.5])


def part_a(df):
    out = {"columns_measured": int(len(load_round2(dedup=False))), "columns_dedup": len(df),
           "datasets": int(df["member"].nunique()), "portals": int(df["repo"].nunique()),
           "by_class": df["cls"].value_counts().to_dict(), "median_n": float(df["n"].median())}
    sel = pd.read_csv(RES / "opendata_selection.csv")
    out["datasets_selected"] = len(sel)
    bt = WBoot(df)
    df["ratio"] = df["cmp_real"] / df["cmp_shuf"]
    df["ratio_placebo"] = df["cmp_shuf2"] / df["cmp_shuf"]

    out["placebo"] = {"fully_sorted_share": fmt(bt.share(df["fully_sorted_shuf"])),
                      "median_S": fmt(bt.median(df["S_shuf"])),
                      "median_cmp_ratio": fmt(bt.median(df["ratio_placebo"]))}
    pl = out["placebo"]
    out["placebo"]["pass"] = bool(pl["fully_sorted_share"]["est"] < 0.005 and abs(pl["median_S"]["est"]) <= 0.02
                                  and abs(pl["median_cmp_ratio"]["est"] - 1) <= 0.02)

    fs = df["fully_sorted"].to_numpy()
    cls = df["cls"].to_numpy()
    shares = {c: fmt(bt.sub(cls == c).share(fs[cls == c])) for c in ("key", "value", "text")}
    kv = ratio_ci(bt, fs, cls == "key", cls == "value")
    kt = ratio_ci(bt, fs, cls == "key", cls == "text")
    out["P1"] = {"fully_sorted_share": shares, "key_over_value": fmt(kv), "key_over_text": fmt(kt),
                 "pass": bool(kv[0] >= 2 and kt[0] >= 4)}
    p2 = bt.share(fs)
    out["P2"] = {"fully_sorted_share": fmt(p2), "pass": bool(0.05 <= p2[0] <= 0.30)}
    mid = ((df["S"] >= 0.3) & (df["S"] < 0.85)).to_numpy()
    top = (df["S"] >= 0.95).to_numpy()
    r_mid = bt.sub(mid).median(df["ratio"].to_numpy()[mid])
    r_top = bt.sub(top).median(df["ratio"].to_numpy()[top])
    out["P3"] = {"median_ratio_S_0.3_to_0.85": fmt(r_mid), "n_mid": int(mid.sum()),
                 "median_ratio_S_ge_0.95": fmt(r_top), "n_top": int(top.sum()),
                 "pass": bool(r_mid[0] >= 0.85 and r_top[0] <= 0.35)}
    saved = (df["cmp_shuf"] - df["cmp_real"]).clip(lower=0).to_numpy(dtype=float)
    p4 = savings_top20(bt, saved)
    out["P4"] = {"top20_share_of_savings": fmt(p4), "pass": bool(p4[0] >= 0.80),
                 "total_saving_weighted": round(float(1 - np.sum(bt.cw * df["cmp_real"]) / np.sum(bt.cw * df["cmp_shuf"])), 4),
                 "total_saving_columns": round(float(1 - df["cmp_real"].sum() / df["cmp_shuf"].sum()), 4)}
    sk = sorted_kind(df)
    m = fs
    p5 = bt.sub(m).share((sk == "descending with ties")[m])
    out["P5"] = {"desc_ties_share_of_sorted": fmt(p5), "pass": bool(p5[0] >= 0.05),
                 "sorted_kind_shares": {k: round(float(bt.sub(m).share((sk == k)[m])[0]), 4)
                                        for k in ("ascending", "descending strict", "descending with ties")}}
    first = (df["pos"] == 0).to_numpy()
    p6 = ratio_ci(bt, fs, first, ~first)
    out["P6"] = {"first_col_sorted": round(bt.sub(first).share(fs[first])[0], 4),
                 "other_cols_sorted": round(bt.sub(~first).share(fs[~first])[0], 4),
                 "ratio": fmt(p6), "pass": bool(p6[0] >= 2)}
    # secondary: plain column-level numbers
    out["column_level"] = {"fully_sorted_share": round(float(fs.mean()), 4),
                           **{f"fully_sorted_{c}": round(float(fs[cls == c].mean()), 4) for c in ("key", "value", "text")},
                           "median_ratio_mid": round(float(df["ratio"][mid].median()), 4),
                           "median_ratio_top": round(float(df["ratio"][top].median()), 4),
                           "median_ratio_all": round(float(df["ratio"].median()), 4),
                           "desc_ties_share_of_sorted": round(float((sk[m] == "descending with ties").mean()), 4)}
    vc = df["repo"].value_counts()
    out["concentration"] = {"top_portal": vc.index[0], "top_portal_share": round(vc.iloc[0] / len(df), 4),
                            "top10_share": round(vc.head(10).sum() / len(df), 4)}
    return out


def part_b(t):
    sk = sorted_kind(t)
    srt = sk != "not sorted"
    r = {"columns": len(t), "fully_sorted": int(srt.sum()), "desc_ties": int((sk == "descending with ties").sum())}
    q, p, st = t["np_quick_ns"], t["pre_quick_ns"], t["np_stable_ns"]
    r["F1"] = {"median_speedup_sorted": round(float((q / p)[srt].median()), 3),
               "median_time_ratio_unsorted": round(float((p / q)[~srt].median()), 4),
               "sum_ms": {"np_quick": round(q.sum() / 1e6, 2), "np_stable": round(st.sum() / 1e6, 2),
                          "pre_quick": round(p.sum() / 1e6, 2)}}
    f1 = r["F1"]
    f1["pass"] = bool(f1["median_speedup_sorted"] >= 5 and f1["median_time_ratio_unsorted"] <= 1.05
                      and f1["sum_ms"]["pre_quick"] < min(f1["sum_ms"]["np_quick"], f1["sum_ms"]["np_stable"]))
    a, pa = t["np_argsort_stable_ns"], t["pre_argsort_stable_ns"]
    dt = sk == "descending with ties"
    r["F2"] = {"median_speedup_desc_ties": round(float((a / pa)[dt].median()), 3) if dt.any() else None,
               "median_time_ratio_unsorted": round(float((pa / a)[~srt].median()), 4),
               "sum_ms": {"np_argsort_stable": round(a.sum() / 1e6, 2), "pre_argsort_stable": round(pa.sum() / 1e6, 2)}}
    f2 = r["F2"]
    f2["pass"] = bool(f2["median_speedup_desc_ties"] is not None and f2["median_speedup_desc_ties"] >= 3
                      and f2["median_time_ratio_unsorted"] <= 1.05)
    r["exploratory"] = {
        "median_speedup_by_kind": {k: {"pre_quick_vs_quick": round(float((q / p)[sk == k].median()), 3),
                                       "pre_argsort_vs_argsort": round(float((a / pa)[sk == k].median()), 3),
                                       "pandas_vs_pre_quick": round(float((t["pd_sort_values_ns"] / p)[sk == k].median()), 3),
                                       "columns": int((sk == k).sum())}
                                   for k in np.unique(sk)},
        "sum_ms_pandas": {"sort_values": round(t["pd_sort_values_ns"].sum() / 1e6, 2),
                          "sort_values_stable": round(t["pd_sort_values_stable_ns"].sum() / 1e6, 2)}}
    return r


def main():
    df = load_round2()
    out = {"part_a": part_a(df)}
    for which in ("round2", "round1"):
        f = RES / f"timing2_{which}.parquet"
        if f.exists():
            out[f"part_b_{which}"] = part_b(pd.read_parquet(f))
    text = json.dumps(out, indent=1, default=str)
    (RES / "summary_round2.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
