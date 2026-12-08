"""Presortedness measures for one column.

Every column is first turned into integer ranks (0..k-1) with np.unique, so numbers and strings
are handled the same way and ties are kept as ties. All measures depend only on the order
relations between values, so ranks lose nothing.
"""
import math

import numba
import numpy as np


def to_ranks(values):
    """Ranks of the values in sort order plus the count of each distinct value."""
    uniq, inv, counts = np.unique(values, return_inverse=True, return_counts=True)
    return inv.astype(np.int64).ravel(), counts.astype(np.int64)


@numba.njit(cache=True)
def _runs(a):
    up = 1
    down = 1
    for i in range(a.size - 1):
        if a[i] > a[i + 1]:
            up += 1
        elif a[i] < a[i + 1]:
            down += 1
    return up, down


@numba.njit(cache=True)
def _inversions(a, buf):
    """Strict inversions (i < j, a[i] > a[j]) by bottom-up merge sort. Sorts `a` in place."""
    n = a.size
    inv = 0
    width = 1
    src = a
    dst = buf
    while width < n:
        i = 0
        while i < n:
            mid = min(i + width, n)
            hi = min(i + 2 * width, n)
            l, r, k = i, mid, i
            while l < mid and r < hi:
                if src[r] < src[l]:  # strict: equal values are not inversions
                    dst[k] = src[r]
                    inv += mid - l
                    r += 1
                else:
                    dst[k] = src[l]
                    l += 1
                k += 1
            while l < mid:
                dst[k] = src[l]
                l += 1
                k += 1
            while r < hi:
                dst[k] = src[r]
                r += 1
                k += 1
            i += 2 * width
        src, dst = dst, src
        width *= 2
    return inv


@numba.njit(cache=True)
def _lnds(a):
    """Length of the longest non-decreasing subsequence (patience sorting, bisect right)."""
    tails = np.empty(a.size, dtype=np.int64)
    length = 0
    for x in a:
        lo, hi = 0, length
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] <= x:
                lo = mid + 1
            else:
                hi = mid
        tails[lo] = x
        if lo == length:
            length += 1
    return length


def expected_runs(n, counts):
    """Exact expected number of non-decreasing runs under a random order of these values."""
    p = counts / n
    return 1.0 + (n - 1) * (1.0 - float(np.sum(p * p))) / 2.0


def measure(ranks, counts):
    """All measures for a column given as ranks. Returns a dict."""
    n = ranks.size
    up, down = _runs(ranks)
    inv = _inversions(ranks.copy(), np.empty(n, dtype=np.int64))
    n0 = n * (n - 1) // 2
    ties = int(np.sum(counts * (counts - 1) // 2))
    concordant_minus_discordant = (n0 - ties) - 2 * inv
    denom = math.sqrt(n0 * (n0 - ties)) if n0 > ties else float("nan")
    tau = concordant_minus_discordant / denom
    e_runs = expected_runs(n, counts)
    if tau >= 0:
        r_dir = up
        lnds = _lnds(ranks)
    else:
        r_dir = down
        lnds = _lnds(ranks.max() - ranks)
    return {
        "n": n,
        "k": counts.size,
        "runs_up": up,
        "runs_down": down,
        "exp_runs": e_runs,
        "tau": tau,
        "S": 1.0 - r_dir / e_runs,
        "rem": (n - lnds) / n,
        "inversions": inv,
        "fully_sorted": up == 1 or down == 1,
    }


class Counted:
    """Wraps a value so list.sort's comparisons can be counted."""
    __slots__ = ("v",)
    count = 0

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        Counted.count += 1
        return self.v < other.v


def count_comparisons(seq):
    """Number of comparisons CPython's list.sort makes on seq."""
    items = [Counted(int(x)) for x in seq]
    Counted.count = 0
    items.sort()
    return Counted.count
