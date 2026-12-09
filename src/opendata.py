"""Round 2 corpus: Socrata open-data portals (PREREG_ROUND2.md, Part A).

  python src/opendata.py select      # draw up to 25 datasets per portal, write the selection
  python src/opendata.py fetch [w]   # stream each export, measure every column, keep long numerics

Each dataset is streamed and parsed in memory; only measurements and the numeric columns with
n >= 1,000 (needed for timing) are kept, so disk use stays small.
"""
import hashlib
import json
import multiprocessing as mp
import pathlib
import random
import sys
import traceback
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measures import count_comparisons, measure, to_ranks  # noqa: E402
from scan import MIN_K, MIN_N, classify, digest  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OD = ROOT / "data" / "opendata"
VALS = OD / "values"
OUT = ROOT / "results" / "opendata_cols"
SELECTION = ROOT / "results" / "opendata_selection.csv"
CATALOG = "https://api.us.socrata.com/api/catalog/v1"
PER_PORTAL, MAX_ROWS, SEED = 25, 20_000, 20261209
UA = {"User-Agent": "sortedness-research-script"}


def get_json(url):
    req = urllib.request.Request(url, headers=UA)
    return json.load(urllib.request.urlopen(req, timeout=120))


def select():
    domains = [d for d, _ in json.loads((OD / "domains_first10k.json").read_text())]
    rng = random.Random(SEED)
    rows, seen = [], set()
    for d in domains:
        found, off = [], 0
        while off < 10_000:
            q = urllib.parse.urlencode({"domains": d, "search_context": d, "only": "datasets",
                                        "limit": 1000, "offset": off})
            res = get_json(f"{CATALOG}?{q}")["results"]
            found += [r for r in res if r["metadata"]["domain"] == d]
            if len(res) < 1000:
                break
            off += 1000
        found = sorted({r["resource"]["id"]: r for r in found}.values(), key=lambda r: r["resource"]["id"])
        pick = rng.sample(found, min(PER_PORTAL, len(found)))
        for r in pick:
            rid = r["resource"]["id"]
            if rid in seen:
                continue
            seen.add(rid)
            rows.append({"domain": d, "id": rid, "name": r["resource"]["name"],
                         "updated": r["resource"].get("data_updated_at")})
        print(d, len(found), "->", len(pick), flush=True)
    pd.DataFrame(rows).to_csv(SELECTION, index=False)
    print(len(rows), "datasets selected")


def column_values(s):
    s = s.dropna()
    k = s.dtype.kind
    if k in "iu":
        return s.to_numpy(np.int64), "int"
    if k == "f":
        a = s.to_numpy(np.float64)
        return a[~np.isnan(a)], "float"
    if k == "O":
        return np.array([str(v) for v in s], dtype=object), "str"
    return None, None


def fetch_one(row):
    out = OUT / f"{row['id']}.parquet"
    if out.exists():
        return row["id"], "skip"
    url = f"https://{row['domain']}/api/views/{row['id']}/rows.csv?accessType=DOWNLOAD"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as resp:
        df = pd.read_csv(resp, nrows=MAX_ROWS, low_memory=False)
    rng = np.random.default_rng(int(hashlib.md5(row["id"].encode()).hexdigest()[:8], 16))
    recs, keep = [], {}
    first_sorted = None
    for pos, name in enumerate(df.columns):
        arr, kind = column_values(df[name])
        if arr is None or arr.size < MIN_N:
            continue
        try:
            ranks, counts = to_ranks(arr)
        except TypeError:
            continue
        if counts.size < MIN_K:
            continue
        r = measure(ranks, counts)
        sh = rng.permutation(ranks)
        s = measure(sh, counts)
        if pos == 0:
            first_sorted = r["fully_sorted"]
        cmp_real, cmp_shuf = count_comparisons(ranks), count_comparisons(sh)
        cmp_shuf2 = count_comparisons(rng.permutation(ranks))
        recs.append({"zip": "socrata", "member": row["id"], "repo": row["domain"], "url": url,
                     "col": str(name), "pos": pos, "ncols": df.shape[1], "table_rows": len(df),
                     "kind": kind, "cls": classify(name, kind, arr, counts.size), "hash": digest(arr, kind),
                     "first_col_sorted": first_sorted, **r,
                     "tau_shuf": s["tau"], "S_shuf": s["S"], "rem_shuf": s["rem"],
                     "fully_sorted_shuf": s["fully_sorted"],
                     "cmp_real": cmp_real, "cmp_shuf": cmp_shuf, "cmp_shuf2": cmp_shuf2})
        if kind != "str" and arr.size >= 1000:
            keep[f"c{pos}"] = pd.Series(arr)
    if keep:
        pd.DataFrame(keep).to_parquet(VALS / f"{row['id']}.parquet", compression="zstd")
    pd.DataFrame(recs).to_parquet(out)
    return row["id"], len(recs)


def safe(row):
    try:
        return fetch_one(row)
    except Exception as e:
        return row["id"], f"ERROR {type(e).__name__}: {str(e)[:120]}"


def fetch(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    VALS.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(SELECTION).sample(frac=1, random_state=1).to_dict("records")  # spread load over portals
    log = open(OD / "fetch.log", "a", encoding="utf-8")
    with mp.Pool(workers, maxtasksperchild=25) as pool:
        for i, (rid, msg) in enumerate(pool.imap_unordered(safe, sel)):
            log.write(f"{rid}\t{msg}\n")
            log.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(sel)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    else:
        fetch(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
