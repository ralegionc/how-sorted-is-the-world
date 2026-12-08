"""Measure every column of every GitTables table, in file order and once shuffled (placebo).

One output parquet per topic zip in results/cols/. Re-running skips finished zips and zips that
are still downloading, so it can run while download.py is going.

Usage: python src/scan.py [workers]
"""
import hashlib
import io
import json
import multiprocessing as mp
import pathlib
import re
import sys
import traceback
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from measures import measure, to_ranks  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "cols"

MIN_N, MIN_K = 32, 8
KEY_TOKENS = set("""id idx index key no num number seq sequence rank row date time timestamp datetime
year month day week hour minute second epoch period step iteration iter frame t ts""".split())
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")


def tokens(name):
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    return [t for t in re.split(r"[^a-zA-Z]+", name.lower()) if t]


def classify(name, kind, values, k):
    if any(t in KEY_TOKENS for t in tokens(name)):
        return "key"
    if kind == "int" and k == values.size:
        return "key"
    if kind == "str":
        hits = sum(1 for v in values if ISO_DATE.match(v))
        if hits >= 0.9 * values.size:
            return "key"
        return "text"
    return "value"


def column_values(col):
    """Non-null values as a numpy array plus a kind label, or None if unusable."""
    t = col.type
    if pa.types.is_integer(t):
        kind = "int"
    elif pa.types.is_floating(t):
        kind = "float"
    elif pa.types.is_string(t) or pa.types.is_large_string(t):
        kind = "str"
    else:
        return None, None
    col = col.drop_null()
    if kind == "float":
        arr = col.to_numpy(zero_copy_only=False)
        arr = arr[~np.isnan(arr)]
    elif kind == "int":
        arr = col.to_numpy(zero_copy_only=False)
    else:
        arr = np.array(col.to_pylist(), dtype=object)
    return arr, kind


def digest(arr, kind):
    h = hashlib.blake2b(digest_size=12)
    h.update(kind.encode())
    if kind == "str":
        h.update("\x1f".join(arr).encode("utf-8", "surrogatepass"))
    else:
        h.update(np.ascontiguousarray(arr, dtype=np.float64 if kind == "float" else np.int64).tobytes())
    return h.hexdigest()


def repo_of(url):
    m = re.match(r"https?://github\.com/([^/]+)/([^/]+)/", url or "")
    return f"{m.group(1)}/{m.group(2)}".lower() if m else ""


PART_BYTES = 40_000_000  # big zips are split into parts so all workers stay busy


def parts_of(path):
    return max(1, -(-path.stat().st_size // PART_BYTES))


def part_out(path, part, nparts):
    return OUT / (path.stem + ".parquet" if nparts == 1 else f"{path.stem}__{part:03d}.parquet")


def scan_zip(path, part=0, nparts=1):
    out = part_out(path, part, nparts)
    if out.exists():
        return out.name, 0
    tag = path.name if nparts == 1 else f"{path.name}:{part}"
    rng = np.random.default_rng(int(hashlib.md5(tag.encode()).hexdigest()[:8], 16))
    rows = []
    z = zipfile.ZipFile(path)
    names = z.namelist()
    for member in names[part::nparts]:
        if not member.endswith(".parquet"):
            continue
        try:
            table = pq.ParquetFile(pa.BufferReader(z.read(member))).read(use_threads=False)
        except Exception:
            continue
        meta = {}
        if table.schema.metadata and b"gittables" in table.schema.metadata:
            try:
                meta = json.loads(table.schema.metadata[b"gittables"])
            except Exception:
                meta = {}
        anon = set(meta.get("anonymized_columns") or [])
        url = meta.get("csv_url", "")
        first_sorted = None
        for pos, name in enumerate(table.column_names):
            if name in anon:
                continue
            arr, kind = column_values(table.column(pos))
            if arr is None or arr.size < MIN_N:
                continue
            try:
                ranks, counts = to_ranks(arr)
            except TypeError:  # mixed types that cannot be ordered
                continue
            if counts.size < MIN_K:
                continue
            r = measure(ranks, counts)
            s = measure(rng.permutation(ranks), counts)
            if pos == 0:
                first_sorted = r["fully_sorted"]
            rows.append({
                "zip": path.stem.replace("_tables_licensed", ""), "member": member, "repo": repo_of(url),
                "url": url, "col": str(name), "pos": pos, "ncols": table.num_columns,
                "table_rows": table.num_rows, "kind": kind, "cls": classify(name, kind, arr, counts.size),
                "hash": digest(arr, kind), "first_col_sorted": first_sorted,
                **r,
                "tau_shuf": s["tau"], "S_shuf": s["S"], "rem_shuf": s["rem"],
                "fully_sorted_shuf": s["fully_sorted"],
            })
    df = pd.DataFrame(rows)
    tmp = out.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out)
    return out.name, len(rows)


def safe_scan(task):
    try:
        return scan_zip(*task)
    except Exception:
        return str(task), "ERROR " + traceback.format_exc(limit=3)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {f["key"]: f["size"] for f in json.loads((RAW / "manifest.json").read_text())}
    ready = [p for p in sorted(RAW.glob("*.zip"), key=lambda p: -p.stat().st_size)
             if manifest.get(p.name) == p.stat().st_size and not (OUT / (p.stem + ".parquet")).exists()]
    tasks = [(p, i, parts_of(p)) for p in ready for i in range(parts_of(p))
             if not part_out(p, i, parts_of(p)).exists()]
    print(f"{len(ready)} zips, {len(tasks)} parts to scan", flush=True)
    with mp.Pool(workers, maxtasksperchild=20) as pool:
        for name, n in pool.imap_unordered(safe_scan, tasks):
            print(name, n, flush=True)


if __name__ == "__main__":
    main()
