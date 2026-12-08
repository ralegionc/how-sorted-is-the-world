"""Load the deduplicated column table and re-read chosen columns' values from the zips."""
import io
import pathlib
import zipfile
from collections import defaultdict

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from scan import RAW, column_values

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLS = ROOT / "results" / "cols"


def load_columns(dedup=True):
    """All scanned columns. With dedup, each distinct column content is kept once.

    The copy kept is the first in a fixed order (zip name, member, position), so the choice
    does not depend on scan order.
    """
    df = pd.concat([pd.read_parquet(p) for p in sorted(COLS.glob("*.parquet"))], ignore_index=True)
    df = df.sort_values(["zip", "member", "pos"], kind="stable").reset_index(drop=True)
    if dedup:
        df = df.drop_duplicates("hash", keep="first").reset_index(drop=True)
    return df


def read_values(rows):
    """Yield (row index, numpy values, kind) for each row of a column-table slice."""
    by_zip = defaultdict(list)
    for idx, r in rows.iterrows():
        by_zip[r["zip"]].append((idx, r["member"], int(r["pos"])))
    for zname, items in by_zip.items():
        z = zipfile.ZipFile(RAW / f"{zname}_tables_licensed.zip")
        by_member = defaultdict(list)
        for idx, member, pos in items:
            by_member[member].append((idx, pos))
        for member, cols in by_member.items():
            table = pq.ParquetFile(pa.BufferReader(z.read(member))).read(use_threads=False)
            for idx, pos in cols:
                arr, kind = column_values(table.column(pos))
                yield idx, arr, kind
