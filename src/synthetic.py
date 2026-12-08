"""Known-answer timing check: made-up inputs with textbook behaviour, through the same harness.

Writes results/synthetic.csv. Expected: the run-aware sorts win big on sorted, reversed and
two-run inputs, and lose on random input. Descending data with ties is the case under study.
"""
import struct
import subprocess

import numpy as np
import pandas as pd

from measures import count_comparisons
from timing import BENCH, OUT, np_time


def cases(n, rng):
    base = np.sort(rng.integers(0, 10**12, n))
    swaps = base.copy()
    i = rng.integers(0, n, (n // 200, 2))
    swaps[i[:, 0]], swaps[i[:, 1]] = swaps[i[:, 1]].copy(), swaps[i[:, 0]].copy()
    half = n // 2
    return {
        "sorted": base,
        "reversed (strict)": base[::-1].copy(),
        "reversed with ties": np.repeat(np.sort(rng.integers(0, 10**12, n // 5))[::-1], 5),
        "two sorted halves": np.concatenate([np.sort(rng.integers(0, 10**12, half)),
                                             np.sort(rng.integers(0, 10**12, n - half))]),
        "sorted, 1% swapped": swaps,
        "sorted + random tail": np.concatenate([base[: n - n // 100], rng.integers(0, 10**12, n // 100)]),
        "random": rng.permutation(base),
    }


def main():
    rng = np.random.default_rng(20261207)
    rows, blobs = [], []
    for n in (2_000, 100_000):
        for name, a in cases(n, rng).items():
            a = a.astype(np.int64)
            rows.append({"case": name, "n": n, "np_stable_ns": np_time(a, "stable"),
                         "np_quick_ns": np_time(a, "quicksort"),
                         "cpython_cmp_per_elem": count_comparisons(a) / n})
            blobs.append(struct.pack("<BI", 0, a.size) + a.tobytes())
    binpath = OUT / "synthetic.bin"
    binpath.write_bytes(struct.pack("<I", len(blobs)) + b"".join(blobs))
    res = subprocess.run([str(BENCH), str(binpath)], capture_output=True, text=True, check=True).stdout
    binpath.unlink()
    rust = pd.read_csv(pd.io.common.StringIO(res))
    df = pd.DataFrame(rows)
    df["rs_stable_ns"], df["rs_unstable_ns"], df["rs_radix_ns"] = rust["stable_ns"], rust["unstable_ns"], rust["radix_ns"]
    df["numpy_timsort_speedup"] = df["np_quick_ns"] / df["np_stable_ns"]
    df["rust_driftsort_speedup"] = df["rs_unstable_ns"] / df["rs_stable_ns"]
    df.to_csv(OUT / "synthetic.csv", index=False)
    print(df[["case", "n", "cpython_cmp_per_elem", "numpy_timsort_speedup", "rust_driftsort_speedup"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
