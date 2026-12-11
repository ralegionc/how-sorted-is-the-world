"""The round-2 fix (PREREG_ROUND2.md, Part B): a linear, early-exit check for already sorted input.

    sort_values(a, kind)    same result as np.sort(a, kind=kind)
    argsort_stable(a)       same result as np.argsort(a, kind="stable")

If the array is non-decreasing, the answer is the array itself (or arange). If it is
non-increasing, the answer is its reversal; for a stable argsort, runs of equal values keep
their indices in ascending order. Anything else falls through to numpy unchanged.
NaN never passes the check (a <= NaN is false), so NaN inputs always go to numpy.
"""
import numba
import numpy as np


@numba.njit(cache=True)
def direction(a):
    """1 if non-decreasing, -1 if non-increasing (and not constant), 0 otherwise."""
    up = True
    down = True
    for i in range(a.size - 1):
        x, y = a[i], a[i + 1]
        if not (x <= y):
            up = False
        if not (x >= y):
            down = False
        if not up and not down:
            return 0
    if up:
        return 1
    return -1


@numba.njit(cache=True)
def _stable_reverse_index(a):
    n = a.size
    out = np.empty(n, dtype=np.int64)
    k = 0
    i = n - 1
    while i >= 0:
        j = i
        while j > 0 and a[j - 1] == a[i]:
            j -= 1
        for t in range(j, i + 1):
            out[k] = t
            k += 1
        i = j - 1
    return out


def sort_values(a, kind="quicksort"):
    d = direction(a)
    if d == 1:
        return a.copy()
    if d == -1:
        return a[::-1].copy()
    return np.sort(a, kind=kind)


def argsort_stable(a):
    d = direction(a)
    if d == 1:
        return np.arange(a.size, dtype=np.int64)
    if d == -1:
        return _stable_reverse_index(a)
    return np.argsort(a, kind="stable")


@numba.njit(cache=True)
def is_non_increasing(a):
    """Round 3 (PREREG_ROUND3.md, Part B): stops at the first increase. NaN fails."""
    for i in range(a.size - 1):
        if not (a[i] >= a[i + 1]):
            return False
    return True


def argsort_stable_desc(a):
    """Same result as np.argsort(a, kind="stable"); only the non-increasing case is special-cased."""
    if a.size > 1 and is_non_increasing(a):
        return _stable_reverse_index(a)
    return np.argsort(a, kind="stable")
