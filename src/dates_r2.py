"""Round 3, Part A: fetch each round-2 dataset again and run its string columns through the date rule.

  python src/dates_r2.py [workers]

Same export URL and 20,000-row cap as round 2. Writes results/r3_r2/<id>.parquet: for every
eligible string column, its hash (to match round 2), and for those that parse as dates, the
format and measures in time order (plus a shuffled placebo).
"""
import hashlib
import multiprocessing as mp
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dates_r1 import parsed_record  # noqa: E402
from measures import to_ranks  # noqa: E402
from opendata import MAX_ROWS, UA, column_values  # noqa: E402
from scan import MIN_K, MIN_N, digest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "r3_r2"


def fetch_one(row):
    out = OUT / f"{row['member']}.parquet"
    if out.exists():
        return row["member"], "skip"
    req = urllib.request.Request(row["url"], headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        df = pd.read_csv(resp, nrows=MAX_ROWS, low_memory=False)
    rng = np.random.default_rng(int(hashlib.md5(row["member"].encode()).hexdigest()[:8], 16))
    recs = []
    for pos, name in enumerate(df.columns):
        arr, kind = column_values(df[name])
        if kind != "str" or arr.size < MIN_N:
            continue
        try:
            _, counts = to_ranks(arr)
        except TypeError:
            continue
        if counts.size < MIN_K:
            continue
        rec = parsed_record(arr, rng) or {}
        recs.append({"member": row["member"], "pos": pos, "col": str(name), "hash": digest(arr, kind), **rec})
    pd.DataFrame(recs, columns=None if recs else ["member", "pos", "col", "hash"]).to_parquet(out)
    return row["member"], len(recs)


def safe(row):
    try:
        return fetch_one(row)
    except Exception as e:
        return row["member"], f"ERROR {type(e).__name__}: {str(e)[:120]}"


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_parquet(ROOT / "results" / "opendata_columns.parquet")
    ds = d[d["kind"] == "str"].drop_duplicates("member")[["member", "repo", "url"]]
    sel = ds.sample(frac=1, random_state=1).to_dict("records")
    print(len(sel), "datasets with string columns", flush=True)
    log = open(ROOT / "data" / "opendata" / "fetch_r3.log", "a", encoding="utf-8")
    with mp.Pool(workers, maxtasksperchild=25) as pool:
        for i, (rid, msg) in enumerate(pool.imap_unordered(safe, sel)):
            log.write(f"{rid}\t{msg}\n")
            log.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(sel)}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
