"""H4: wall-clock sort times on real numeric columns with n >= 1,000, real order and shuffled.

numpy: kind="stable" (Timsort for 64-bit) vs kind="quicksort" (introsort / SIMD quicksort).
Rust:  slice::sort (driftsort) vs slice::sort_unstable (ipnsort), plus an LSD radix sort.

Takes a random sample of up to 20,000 deduplicated columns (seed fixed) to bound run time.
Runs single-threaded on purpose: timing in parallel would make the numbers noisy.
Usage: python src/timing.py [sample]
"""
import pathlib
import struct
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from corpus import ROOT, load_columns, read_values

BENCH = ROOT / "bench" / "target" / "release" / "sortbench.exe"
OUT = ROOT / "results"


def np_time(a, kind):
    n = a.size
    m = max(1, (1 << 16) // n)
    reps = []
    for _ in range(7):
        copies = [a.copy() for _ in range(m)]
        t = time.perf_counter_ns()
        for c in copies:
            c.sort(kind=kind)
        reps.append((time.perf_counter_ns() - t) / m)
    return float(np.median(reps))


def main():
    sample_n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000
    df = load_columns()
    pool = df[(df["kind"] != "str") & (df["n"] >= 1000)]
    sample = pool.sample(n=min(sample_n, len(pool)), random_state=20261206).sort_values(["zip", "member"])
    print(f"{len(pool)} eligible numeric columns with n >= 1000; timing {len(sample)}", flush=True)
    rng = np.random.default_rng(7)
    rows, blobs = [], []
    t0 = time.time()
    for i, (idx, arr, kind) in enumerate(read_values(sample)):
        arr = np.ascontiguousarray(arr, dtype=np.int64 if kind == "int" else np.float64)
        for order, a in (("real", arr), ("shuf", rng.permutation(arr))):
            rows.append({"idx": idx, "order": order, "np_stable_ns": np_time(a, "stable"),
                         "np_quick_ns": np_time(a, "quicksort")})
            blobs.append(struct.pack("<BI", 0 if kind == "int" else 1, a.size) + a.tobytes())
        if (i + 1) % 500 == 0:
            print(f"numpy {i + 1}/{len(sample)}  {time.time() - t0:.0f}s", flush=True)
    binpath = OUT / "timing_input.bin"
    with open(binpath, "wb") as f:
        f.write(struct.pack("<I", len(blobs)))
        for b in blobs:
            f.write(b)
    print("running rust bench", flush=True)
    csv = OUT / "timing_rust.csv"
    with open(csv, "w") as f:
        subprocess.run([str(BENCH), str(binpath)], stdout=f, check=True)
    rust = pd.read_csv(csv)
    res = pd.concat([pd.DataFrame(rows), rust[["stable_ns", "unstable_ns", "radix_ns"]]
                     .rename(columns=lambda c: "rs_" + c)], axis=1)
    res = res.merge(sample, left_on="idx", right_index=True)
    res.to_parquet(OUT / "timing.parquet")
    binpath.unlink()
    print("done", flush=True)


if __name__ == "__main__":
    main()
