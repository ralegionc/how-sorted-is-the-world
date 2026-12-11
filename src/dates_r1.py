"""Round 3, Part A: run every distinct round-1 string column through the date rule.

  python src/dates_r1.py [workers]

Writes results/r3_r1/<zip>.parquet with one row per column that parses as dates: its hash, the
format, and its measures in time order (plus a shuffled placebo). Columns that do not parse keep
their round-1 measurement and are not written.
"""
import hashlib
import multiprocessing as mp
import pathlib
import sys
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from corpus import load_columns  # noqa: E402
from dates import parse_dates  # noqa: E402
from measures import measure, to_ranks  # noqa: E402
from scan import MIN_K, MIN_N, RAW, column_values  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_r1"


def parsed_record(arr, rng):
    t, fmt = parse_dates(arr)
    if t is None or t.size < MIN_N:
        return None
    ranks, counts = to_ranks(t)
    if counts.size < MIN_K:
        return None
    r = measure(ranks, counts)
    s = measure(rng.permutation(ranks), counts)
    return {"fmt": fmt, **{f"p_{k}": v for k, v in r.items()},
            "p_S_shuf": s["S"], "p_fully_sorted_shuf": s["fully_sorted"]}


def do_zip(args):
    zname, items = args
    out = OUT / f"{zname}.parquet"
    if out.exists():
        return zname, -1
    rng = np.random.default_rng(int(hashlib.md5(zname.encode()).hexdigest()[:8], 16))
    z = zipfile.ZipFile(RAW / f"{zname}_tables_licensed.zip")
    by_member = defaultdict(list)
    for h, member, pos in items:
        by_member[member].append((h, pos))
    rows = []
    for member, cols in by_member.items():
        table = pq.ParquetFile(pa.BufferReader(z.read(member))).read(use_threads=False)
        for h, pos in cols:
            arr, kind = column_values(table.column(pos))
            rec = parsed_record(arr, rng)
            if rec:
                rows.append({"hash": h, **rec})
    pd.DataFrame(rows, columns=None if rows else ["hash"]).to_parquet(out)
    return zname, len(rows)


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    d = load_columns()
    d = d[d["kind"] == "str"]
    jobs = [(z, list(zip(g["hash"], g["member"], g["pos"].astype(int)))) for z, g in d.groupby("zip")]
    jobs.sort(key=lambda j: -len(j[1]))
    print(len(d), "string columns in", len(jobs), "zips", flush=True)
    with mp.Pool(workers, maxtasksperchild=5) as pool:
        for i, (zname, k) in enumerate(pool.imap_unordered(do_zip, jobs)):
            print(f"{i + 1}/{len(jobs)} {zname} {k}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
