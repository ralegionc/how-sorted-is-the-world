import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pytest
from dates import parse_dates
from measures import measure, to_ranks
from precheck import argsort_stable_desc


def sorted_us_dates(n=200):
    d = pd_dates(n)
    return np.array([x.strftime("%m/%d/%Y %I:%M:%S %p") for x in d], dtype=object)


def pd_dates(n):
    import pandas as pd
    return pd.date_range("2019-11-20", periods=n, freq="7D")


def test_us_dates_known_answer():
    v = sorted_us_dates()
    before = measure(*to_ranks(v))["fully_sorted"]
    t, fmt = parse_dates(v)
    assert not before                       # string order breaks across years
    assert fmt == "%m/%d/%Y %I:%M:%S %p"
    assert measure(*to_ranks(t))["fully_sorted"]


def test_iso_and_dayfirst():
    iso = np.array(["2020-01-0%d" % i for i in range(1, 10)] * 5, dtype=object)
    assert parse_dates(iso)[1] == "ISO8601"
    dm = np.array(["%02d/01/2020" % d for d in range(13, 29)] * 3, dtype=object)
    assert parse_dates(dm)[1] == "%d/%m/%Y"
    us = np.array(["01/%02d/2020" % d for d in range(1, 13)] * 3, dtype=object)
    assert parse_dates(us)[1] == "%m/%d/%Y"   # ambiguous: US first


def test_rejects_text_and_threshold():
    assert parse_dates(np.array(["apple", "pear"] * 30, dtype=object)) == (None, None)
    v = list(sorted_us_dates(100))
    v[3] = "unknown"; v[50] = "n/a"        # 2% bad: below the 99% bar
    assert parse_dates(np.array(v, dtype=object)) == (None, None)
    v = list(sorted_us_dates(200)); v[7] = "unknown"   # 0.5% bad: parsed, bad value dropped
    t, _ = parse_dates(np.array(v, dtype=object))
    assert t.size == 199


@pytest.mark.parametrize("seed", range(20))
def test_desc_check_matches_numpy(seed):
    r = np.random.default_rng(seed)
    cases = [r.integers(0, 5, 300), np.sort(r.integers(0, 5, 300))[::-1], np.sort(r.normal(size=300)),
             np.sort(r.normal(size=300))[::-1], np.full(50, 3.0), np.array([2.0, np.nan, 1.0]),
             np.array([np.nan, 1.0, 0.0]), np.array([0.0, -0.0, -0.0, -1.0]), np.array([5]), np.array([], float)]
    for a in cases:
        assert np.array_equal(argsort_stable_desc(a), np.argsort(a, kind="stable"))
