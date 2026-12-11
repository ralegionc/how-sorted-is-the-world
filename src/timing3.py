"""Round 3, Part B (PREREG_ROUND3.md): the descending-only check before a stable argsort.

  python src/timing3.py round2   # the 8,742 open-data columns timed in round 2
  python src/timing3.py round1   # the 4,229 GitTables columns

Times plain stable argsort, round 2's two-way check and round 3's descending-only check in
the same session, with the same harness as round 2. Single-threaded on purpose.
"""
import sys
import time

import numpy as np
import pandas as pd

from precheck import argsort_stable, argsort_stable_desc, direction, is_non_increasing
from timing2 import RES, round1_columns, round2_columns

METHODS = {
    "np_argsort_stable": lambda a: np.argsort(a, kind="stable"),
    "pre_argsort_stable": argsort_stable,
    "desc_argsort_stable": argsort_stable_desc,
}


def time_all(a):
    m = max(1, (1 << 16) // a.size)
    out = {}
    for name, f in METHODS.items():
        reps = []
        for _ in range(7):
            t = time.perf_counter_ns()
            for _ in range(m):
                f(a)
            reps.append((time.perf_counter_ns() - t) / m)
        out[name + "_ns"] = float(np.median(reps))
    return out


def main():
    which = sys.argv[1]
    gen = round2_columns() if which == "round2" else round1_columns()
    for w in (np.arange(10), np.arange(10.0)):  # warm numba for both dtypes
        direction(w); is_non_increasing(w); argsort_stable(w[::-1].copy()); argsort_stable_desc(w[::-1].copy())
    rows, t0 = [], time.time()
    for i, (idx, r, a) in enumerate(gen):
        rows.append({"idx": idx, "member": r["member"], "repo": r["repo"], "n": a.size, "S": r["S"],
                     "runs_up": r["runs_up"], "runs_down": r["runs_down"], "k": r["k"],
                     "cls": r["cls"], "kind": r["kind"], **time_all(a)})
        if (i + 1) % 500 == 0:
            print(f"{i + 1} columns  {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(RES / f"timing3_{which}.parquet")
    print("done", len(rows))


if __name__ == "__main__":
    main()
