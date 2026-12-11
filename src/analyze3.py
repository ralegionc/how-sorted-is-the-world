"""Round 3: test PREREG_ROUND3.md and write results/summary_round3.json.

Round 1 counts each repository once and resamples repositories; round 2 counts each dataset
once and resamples portals. Every statistic is a ratio of weighted sums, so each bootstrap draw
reweights per-cluster sums with Poisson(1) weights.
"""
import json
import pathlib

import numpy as np
import pandas as pd

from analyze import cluster_ids, repo_weights, sorted_kind, weighted_median
from analyze2 import load_round2
from corpus import load_columns

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
B, CHUNK = 1000, 100
EDGES = [32, 64, 128, 256, 512, 1024, 4096, 10**9]
BINS = ["32-63", "64-127", "128-255", "256-511", "512-1023", "1024-4095", "4096+"]
CLASSES = ("key", "value", "text")


class CBoot:
    def __init__(self, clusters, cw, seed):
        self.codes, uniq = pd.factorize(pd.Series(clusters))
        self.k, self.cw, self.seed = len(uniq), np.asarray(cw, float), seed

    def sums(self, vecs):
        """Point sums (len(vecs),) and bootstrap sums (B, len(vecs))."""
        per = np.stack([np.bincount(self.codes, weights=self.cw * np.asarray(v, float), minlength=self.k)
                        for v in vecs], axis=1)
        rng = np.random.default_rng(self.seed)
        draws = np.vstack([rng.poisson(1.0, size=(CHUNK, self.k)).astype(np.float32) @ per.astype(np.float32)
                           for _ in range(B // CHUNK)])
        return per.sum(0), draws.astype(float)


def ci(est, draws):
    d = draws[np.isfinite(draws)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"est": round(float(est), 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4)}


def share(bt, x, m=None):
    m = np.ones(len(x), bool) if m is None else np.asarray(m)
    p, d = bt.sums([np.asarray(x, float) * m, m])
    return p[0] / p[1], d[:, 0] / d[:, 1]


def ratio_of_shares(bt, x1, x2, m=None):
    """Weighted mean of x1 over weighted mean of x2, same rows (e.g. after vs before parsing)."""
    m = np.ones(len(x1), bool) if m is None else np.asarray(m)
    p, d = bt.sums([np.asarray(x1, float) * m, np.asarray(x2, float) * m])
    return p[0] / p[1], d[:, 0] / d[:, 1]


def apply_dates(df, parsed, keys):
    """Copy of df with parsed date columns measured in time order and classed as key."""
    df = df.merge(parsed, on=keys, how="left")
    p = df["fmt"].notna().to_numpy()
    df["fs_before"] = df["fully_sorted"].astype(bool)
    df["cls_before"] = df["cls"]
    for c in ("fully_sorted", "S", "n", "k", "runs_up", "runs_down"):
        df.loc[p, c] = df.loc[p, f"p_{c}"]
    df.loc[p, "fully_sorted_shuf"] = df.loc[p, "p_fully_sorted_shuf"]
    df.loc[p, "S_shuf"] = df.loc[p, "p_S_shuf"]
    df.loc[p, "cls"] = "key"
    df["parsed"] = p
    df["fully_sorted"] = df["fully_sorted"].astype(bool)
    df["nbin"] = pd.cut(df["n"], EDGES, right=False, labels=BINS)
    return df


def round1():
    d = load_columns()
    parts = [pd.read_parquet(p) for p in sorted((RES / "r3_r1").glob("*.parquet"))]
    parsed = pd.concat([p for p in parts if len(p)], ignore_index=True).drop_duplicates("hash")
    d = apply_dates(d, parsed, ["hash"])
    return d, CBoot(cluster_ids(d), repo_weights(d), 20261209)


def round2():
    d = load_round2()
    parts = [pd.read_parquet(p) for p in sorted((RES / "r3_r2").glob("*.parquet"))]
    r3 = pd.concat([p for p in parts if len(p)], ignore_index=True)
    info = {"datasets_refetched": len(parts),
            "string_columns_round2": int((d["kind"] == "str").sum())}
    m = d[d["kind"] == "str"].merge(r3[["member", "pos", "hash"]], on=["member", "pos"], how="left",
                                    suffixes=("", "_new"))
    info["string_columns_matched"] = int((m["hash"] == m["hash_new"]).sum())
    info["string_columns_changed"] = int((m["hash_new"].notna() & (m["hash"] != m["hash_new"])).sum())
    info["string_columns_not_refetched"] = int(m["hash_new"].isna().sum())
    parsed = r3[r3["fmt"].notna()].drop(columns=["col"])
    d = apply_dates(d, parsed, ["member", "pos", "hash"])
    cw = (1.0 / d.groupby("member")["member"].transform("size")).to_numpy()
    return d, CBoot(d["repo"], cw, 20261209), info


def placebo(d, bt):
    s, sd = share(bt, d["fully_sorted_shuf"])
    med = weighted_median(d["S_shuf"].to_numpy(float), bt.cw)
    return {"fully_sorted_share": ci(s, sd), "median_S": round(float(med), 4),
            "pass": bool(s < 0.005 and abs(med) <= 0.02)}


def cell_shares(d, bt):
    vecs, cells = [], []
    fs = d["fully_sorted"].to_numpy(float)
    for c in CLASSES:
        for b in BINS:
            m = ((d["cls"] == c) & (d["nbin"] == b)).to_numpy(float)
            vecs += [fs * m, m]
            cells.append((c, b))
    p, dr = bt.sums(vecs)
    return cells, p[0::2], p[1::2], dr[:, 0::2], dr[:, 1::2]


def standardise(src, src_bt, tgt, tgt_bt):
    """Share in src, reweighted to tgt's class-by-length mix."""
    cells, num_s, den_s, dnum_s, dden_s = cell_shares(src, src_bt)
    _, _, den_t, _, dden_t = cell_shares(tgt, tgt_bt)
    w_t, dw_t = den_t / den_t.sum(), dden_t / dden_t.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_s, dp_s = num_s / den_s, dnum_s / dden_s
    ok = den_s > 0
    est = np.sum(w_t[ok] * p_s[ok]) / w_t[ok].sum()
    draws = np.nansum(dw_t * dp_s, 1) / np.sum(np.where(np.isfinite(dp_s), dw_t, 0), 1)
    table = [{"cls": c, "bin": b, "src_share": round(float(p_s[i]), 4) if ok[i] else None,
              "tgt_weight": round(float(w_t[i]), 4)} for i, (c, b) in enumerate(cells)]
    return est, draws, table, bool(ok.all())


def part_a():
    d1, b1 = round1()
    d2, b2, info = round2()
    out = {"refetch": info}
    out["formats"] = {"round1": d1.loc[d1["parsed"], "fmt"].value_counts().to_dict(),
                      "round2": d2.loc[d2["parsed"], "fmt"].value_counts().to_dict()}
    out["parsed_columns"] = {"round1": int(d1["parsed"].sum()), "round2": int(d2["parsed"].sum())}
    out["placebo"] = {"round1": placebo(d1, b1), "round2": placebo(d2, b2)}
    out["placebo"]["pass"] = out["placebo"]["round1"]["pass"] and out["placebo"]["round2"]["pass"]

    e, dr = ratio_of_shares(b2, d2["fully_sorted"], d2["fs_before"])
    sa, sad = share(b2, d2["fully_sorted"])
    sb, sbd = share(b2, d2["fs_before"])
    out["D1"] = {"share_before": ci(sb, sbd), "share_after": ci(sa, sad), "after_over_before": ci(e, dr),
                 "pass": bool(e >= 1.3)}
    nonISO = (d2["parsed"] & (d2["fmt"] != "ISO8601")).to_numpy()
    sa2, sad2 = share(b2, d2["fully_sorted"], nonISO)
    sb2, sbd2 = share(b2, d2["fs_before"], nonISO)
    e2, dr2 = ratio_of_shares(b2, d2["fully_sorted"], d2["fs_before"], nonISO)
    out["D2"] = {"columns": int(nonISO.sum()), "share_before": ci(sb2, sbd2), "share_after": ci(sa2, sad2),
                 "after_over_before": ci(e2, dr2), "pass": bool(e2 >= 2)}
    e3, dr3 = ratio_of_shares(b1, d1["fully_sorted"], d1["fs_before"])
    s1a, s1ad = share(b1, d1["fully_sorted"])
    s1b, s1bd = share(b1, d1["fs_before"])
    out["D3"] = {"share_before": ci(s1b, s1bd), "share_after": ci(s1a, s1ad), "after_over_before": ci(e3, dr3),
                 "pass": bool(abs(e3 - 1) < 0.10)}

    std, stdd, table, full = standardise(d2, b2, d1, b1)
    r1, r1d = s1a, s1ad
    r2, r2d = sa, sad
    clo = (std - r2) / (r1 - r2)
    clod = (stdd - r2d) / (r1d - r2d)
    out["L1"] = {"round1_share": round(float(r1), 4), "round2_share": round(float(r2), 4),
                 "round2_standardised_to_round1": ci(std, stdd), "gap_closed": ci(clo, clod),
                 "all_cells_filled": full, "cells": table, "pass": bool(clo >= 0.5)}
    rev, revd, rtable, _ = standardise(d1, b1, d2, b2)
    out["reverse_standardisation"] = {"round1_standardised_to_round2": ci(rev, revd),
                                      "gap_closed": round(float((r1 - rev) / (r1 - r2)), 4)}
    by_bin = {}
    for name, d, bt in (("round1", d1, b1), ("round2", d2, b2)):
        by_bin[name] = {}
        for b in BINS:
            m = (d["nbin"] == b).to_numpy()
            if m.sum():
                s, sd = share(bt, d["fully_sorted"], m)
                by_bin[name][b] = {**ci(s, sd), "columns": int(m.sum())}
    out["share_by_length"] = by_bin
    return out, d1, d2


def part_b():
    out = {}
    for which in ("round2", "round1"):
        f = RES / f"timing3_{which}.parquet"
        if not f.exists():
            continue
        t = pd.read_parquet(f)
        sk = sorted_kind(t)
        base, old, new = t["np_argsort_stable_ns"], t["pre_argsort_stable_ns"], t["desc_argsort_stable_ns"]
        r = {"columns": len(t), "by_kind": {}}
        for k in np.unique(sk):
            m = sk == k
            r["by_kind"][k] = {"columns": int(m.sum()),
                               "desc_check_time_ratio": round(float((new / base)[m].median()), 4),
                               "desc_check_speedup": round(float((base / new)[m].median()), 3),
                               "round2_check_time_ratio": round(float((old / base)[m].median()), 4)}
        r["sum_ms"] = {"np_argsort_stable": round(base.sum() / 1e6, 2), "round2_check": round(old.sum() / 1e6, 2),
                       "desc_check": round(new.sum() / 1e6, 2)}
        out[which] = r
    if len(out) == 2:
        bk = {w: out[w]["by_kind"] for w in out}
        out["G1"] = {"pass": bool(all(bk[w]["ascending"]["desc_check_time_ratio"] <= 1.02 for w in bk))}
        out["G2"] = {"pass": bool(bk["round1"]["descending with ties"]["desc_check_speedup"] >= 3)}
        out["G3"] = {"pass": bool(all(bk[w]["not sorted"]["desc_check_time_ratio"] <= 1.02 for w in bk))}
    return out


def main():
    a, d1, d2 = part_a()
    out = {"part_a": a, "part_b": part_b()}
    text = json.dumps(out, indent=1, default=str)
    (RES / "summary_round3.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
