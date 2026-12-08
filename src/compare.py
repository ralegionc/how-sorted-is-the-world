"""H3: comparisons made by CPython's list.sort on real order vs one shuffle of the same column.

Samples 200,000 deduplicated eligible columns (seed fixed) and writes results/comparisons.parquet.
Usage: python src/compare.py [workers]
"""
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from corpus import ROOT, load_columns, read_values
from measures import count_comparisons, to_ranks

SAMPLE = 200_000
CHUNK = 2_000


def work(chunk):
    rng = np.random.default_rng(int(chunk.index[0]))
    out = []
    for idx, arr, kind in read_values(chunk):
        ranks, _ = to_ranks(arr)
        real = count_comparisons(ranks)
        shuf = count_comparisons(rng.permutation(ranks))
        shuf2 = count_comparisons(rng.permutation(ranks))  # placebo: shuffle vs shuffle
        out.append((idx, real, shuf, shuf2))
    return out


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    df = load_columns()
    sample = df.sample(n=min(SAMPLE, len(df)), random_state=20261206)
    # group by zip so each worker opens few zips
    sample = sample.sort_values(["zip", "member"])
    chunks = [sample.iloc[i:i + CHUNK] for i in range(0, len(sample), CHUNK)]
    res = []
    with mp.Pool(workers) as pool:
        for i, part in enumerate(pool.imap_unordered(work, chunks)):
            res.extend(part)
            print(f"{i + 1}/{len(chunks)}", flush=True)
    r = pd.DataFrame(res, columns=["idx", "cmp_real", "cmp_shuf", "cmp_shuf2"]).set_index("idx")
    out = sample.join(r, how="inner")
    out["cmp_ratio"] = out["cmp_real"] / out["cmp_shuf"]
    out["cmp_ratio_placebo"] = out["cmp_shuf2"] / out["cmp_shuf"]
    out.to_parquet(ROOT / "results" / "comparisons.parquet")
    print(out.groupby("cls")["cmp_ratio"].median())


if __name__ == "__main__":
    main()
