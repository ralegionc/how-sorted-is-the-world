"""Round 2, Part B: time the pre-check against numpy and pandas on real numeric columns (n >= 1,000).

  python src/timing2.py round2   # primary: open-data columns
  python src/timing2.py round1   # secondary: the 4,229 GitTables columns timed in round 1

Single-threaded on purpose. Each method is called on the same array; every method returns a
new array, so allocation cost is the same for all of them.
"""
import pathlib
import sys
import time

import numpy as np
import pandas as pd

from corpus import load_columns, read_values
from precheck import argsort_stable, direction, sort_values
from scan import digest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results"
VALS = ROOT / "data" / "opendata" / "values"

METHODS = {
    "np_quick": lambda a, s: np.sort(a, kind="quicksort"),
    "np_stable": lambda a, s: np.sort(a, kind="stable"),
    "pre_quick": lambda a, s: sort_values(a, "quicksort"),
    "np_argsort_stable": lambda a, s: np.argsort(a, kind="stable"),
    "pre_argsort_stable": lambda a, s: argsort_stable(a),
    "pd_sort_values": lambda a, s: s.sort_values(),
    "pd_sort_values_stable": lambda a, s: s.sort_values(kind="stable"),
}


def time_all(a):
    s = pd.Series(a)
    m = max(1, (1 << 16) // a.size)
    out = {}
    for name, f in METHODS.items():
        reps = []
        for _ in range(7):
            t = time.perf_counter_ns()
            for _ in range(m):
                f(a, s)
            reps.append((time.perf_counter_ns() - t) / m)
        out[name + "_ns"] = float(np.median(reps))
    return out


def round2_columns():
    from analyze2 import load_round2
    df = load_round2()
    pool = df[(df["kind"] != "str") & (df["n"] >= 1000)]
    for rid, grp in pool.groupby("member"):
        f = VALS / f"{rid}.parquet"
        if not f.exists():
            continue
        vals = pd.read_parquet(f)
        for idx, r in grp.iterrows():
            col = vals.get(f"c{int(r['pos'])}")
            if col is None:
                continue
            a = col.dropna().to_numpy()
            a = a.astype(np.int64) if r["kind"] == "int" else a.astype(np.float64)
            if digest(a, r["kind"]) != r["hash"]:  # padding or precision changed it: skip
                continue
            yield idx, r, a


def round1_columns():
    t = pd.read_parquet(RES / "timing.parquet")
    sample = t[t["order"] == "real"].drop_duplicates("idx").set_index("idx")
    for idx, arr, kind in read_values(sample):
        a = np.ascontiguousarray(arr, dtype=np.int64 if kind == "int" else np.float64)
        yield idx, sample.loc[idx], a


def main():
    which = sys.argv[1]
    gen = round2_columns() if which == "round2" else round1_columns()
    # warm numba
    direction(np.arange(10))
    argsort_stable(np.arange(10)[::-1].copy())
    rows, t0 = [], time.time()
    for i, (idx, r, a) in enumerate(gen):
        rows.append({"idx": idx, "member": r["member"], "repo": r["repo"], "n": a.size, "S": r["S"],
                     "runs_up": r["runs_up"], "runs_down": r["runs_down"], "k": r["k"],
                     "cls": r["cls"], "kind": r["kind"], **time_all(a)})
        if (i + 1) % 250 == 0:
            print(f"{i + 1} columns  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(RES / f"timing2_{which}.parquet")
    print("done", len(rows))


if __name__ == "__main__":
    main()
