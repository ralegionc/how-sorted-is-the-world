"""The pre-check must give exactly numpy's answer on every input (PREREG_ROUND2.md, Part B)."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from precheck import argsort_stable, direction, sort_values  # noqa: E402

rng = np.random.default_rng(20261209)


def inputs():
    for n in (0, 1, 2, 3, 10, 257, 5000):
        for dt in (np.int64, np.float64):
            base = rng.integers(-50, 50, n).astype(dt)
            yield base                                  # random with ties
            yield np.sort(base)                         # non-decreasing with ties
            yield np.sort(base)[::-1].copy()            # non-increasing with ties
            yield np.full(n, 7, dtype=dt)               # constant
            yield np.arange(n, dtype=dt)[::-1].copy()   # strictly decreasing
            if n > 2:
                s = np.sort(base)
                s[n // 2], s[n // 2 + 1] = s[n // 2 + 1], s[n // 2] - 1  # one break
                yield s
        if n > 1:
            f = np.sort(rng.normal(size=n))
            g = f.copy()
            g[-1] = np.nan                               # numpy puts NaN last
            yield g
            yield g[::-1].copy()                         # NaN first, then decreasing
            h = f.copy()
            h[0] = np.nan
            yield h
            z = np.array([0.0, -0.0] * (n // 2 + 1))[:n]
            yield z                                      # signed zeros compare equal


def test_sort_values_matches_numpy():
    for a in inputs():
        for kind in ("quicksort", "stable"):
            assert np.array_equal(sort_values(a, kind), np.sort(a, kind=kind), equal_nan=True)


def test_argsort_matches_stable_numpy_exactly():
    for a in inputs():
        assert np.array_equal(argsort_stable(a), np.argsort(a, kind="stable"))


def test_direction_known_answers():
    assert direction(np.array([1, 2, 2, 3])) == 1
    assert direction(np.array([3, 2, 2, 1])) == -1
    assert direction(np.array([1, 3, 2])) == 0
    assert direction(np.array([5, 5, 5])) == 1
    assert direction(np.array([1.0, np.nan, 2.0])) == 0
    assert direction(np.array([], dtype=np.int64)) == 1


def test_early_exit_is_fast_on_random():
    import time
    a = rng.permutation(10**6).astype(np.int64)
    direction(a)  # compile
    t = time.perf_counter()
    for _ in range(100):
        direction(a)
    assert (time.perf_counter() - t) / 100 < 1e-4  # stops within a few elements
