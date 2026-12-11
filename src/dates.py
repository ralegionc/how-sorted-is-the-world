"""Round 3 date rule (PREREG_ROUND3.md): read a string column as dates if 99% of it parses
under one fixed format, tried in a fixed order. Returns int64 nanoseconds in file order."""
import re
import warnings

import numpy as np
import pandas as pd

_T = ["%I:%M:%S %p", "%I:%M %p", "%H:%M:%S", "%H:%M"]
FORMATS = (["ISO8601"]
           + [f"%m/%d/%Y {t}" for t in _T] + ["%m/%d/%Y"]
           + [f"%d/%m/%Y {t}" for t in _T] + ["%d/%m/%Y"]
           + ["%Y/%m/%d %H:%M:%S", "%Y/%m/%d"]
           + ["%m/%d/%y", "%d-%b-%Y", "%d-%b-%y", "%b %d, %Y", "%B %d, %Y"])
# cheap gate: a value must start like one of the formats above
LOOKS = re.compile(r"^\s*(\d{4}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2}|\d{4}/\d{1,2}/\d{1,2}|\d{1,2}-[A-Za-z]{3}-\d{2}"
                   r"|[A-Za-z]{3,9} \d{1,2}, \d{4})")
THRESH = 0.99


def parse_dates(values):
    """values: object array of str. Returns (int64 ns array without unparsed values, format) or (None, None)."""
    n = len(values)
    if n == 0:
        return None, None
    probe = values[:: max(1, n // 50)][:50]
    if sum(1 for v in probe if LOOKS.match(v)) < 0.9 * len(probe):
        return None, None
    s = pd.Series(values, dtype=object)
    for fmt in FORMATS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                t = pd.to_datetime(s, format=fmt, errors="coerce", utc=True)
            except (ValueError, TypeError, OverflowError):
                continue
        ok = t.notna().to_numpy()
        if ok.mean() >= THRESH:
            return t[ok].astype("int64").to_numpy(), fmt
    return None, None
