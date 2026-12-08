"""Known-answer checks from PREREG.md. These must pass before the corpus run."""
import math
import pathlib
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from measures import count_comparisons, expected_runs, measure, to_ranks  # noqa: E402

rng = np.random.default_rng(20261206)


def m(values):
    return measure(*to_ranks(np.asarray(values)))


def test_sorted_input():
    r = m(np.arange(1000))
    assert r["runs_up"] == 1 and r["fully_sorted"]
    assert r["tau"] == 1.0 and r["rem"] == 0.0 and r["S"] > 0.99


def test_reversed_distinct_input():
    r = m(np.arange(1000)[::-1])
    assert r["runs_up"] == 1000 and r["runs_down"] == 1
    assert r["tau"] == -1.0 and r["rem"] == 0.0 and r["fully_sorted"]


def test_random_permutation_moments():
    n, reps = 2000, 300
    runs, invs, taus = [], [], []
    for _ in range(reps):
        r = m(rng.permutation(n))
        runs.append(r["runs_up"])
        invs.append(r["inversions"])
        taus.append(r["tau"])
    assert abs(np.mean(runs) / ((n + 1) / 2) - 1) < 0.01
    assert abs(np.mean(invs) / (n * (n - 1) / 4) - 1) < 0.01
    sd = math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))
    assert abs(np.std(taus) / sd - 1) < 0.10  # 300 draws: sd of the sd ratio about 4%
    assert abs(np.mean(taus)) < 3 * sd / math.sqrt(reps)


def test_random_tau_sd_tighter():
    n, reps = 200, 4000
    taus = [m(rng.permutation(n))["tau"] for _ in range(reps)]
    sd = math.sqrt(2 * (2 * n + 5) / (9 * n * (n - 1)))
    assert abs(np.std(taus) / sd - 1) < 0.05


def test_lis_of_random_permutation():
    n = 10_000
    lis = [n * (1 - m(rng.permutation(n))["rem"]) for _ in range(20)]
    # Vershik-Kerov: 2 sqrt(n) minus a Tracy-Widom correction of order n^(1/6)
    assert abs(np.mean(lis) / (2 * math.sqrt(n)) - 1) < 0.10


def test_inversions_against_brute_force():
    for _ in range(200):
        a = rng.integers(0, 6, size=rng.integers(2, 60))
        brute = sum(1 for i in range(a.size) for j in range(i + 1, a.size) if a[i] > a[j])
        assert m(a)["inversions"] == brute


def test_tau_matches_scipy_with_ties():
    for _ in range(100):
        a = rng.integers(0, 20, size=300)
        if np.unique(a).size < 2:
            continue
        ref = stats.kendalltau(np.arange(a.size), a, variant="b").statistic
        assert abs(m(a)["tau"] - ref) < 1e-12


def test_lnds_against_brute_force():
    for _ in range(200):
        a = rng.integers(0, 5, size=rng.integers(1, 25))
        best = [1] * a.size
        for j in range(a.size):
            for i in range(j):
                if a[i] <= a[j]:
                    best[j] = max(best[j], best[i] + 1)
        r = m(a)
        if r["tau"] >= 0:
            assert round(a.size * (1 - r["rem"])) == max(best)


def test_expected_runs_with_ties_matches_shuffles():
    for k in (3, 10, 500):
        a = rng.integers(0, k, size=400)
        ranks, counts = to_ranks(a)
        sims = [m(rng.permutation(a))["runs_up"] for _ in range(2000)]
        assert abs(np.mean(sims) / expected_runs(a.size, counts) - 1) < 0.01


def test_strings_use_code_point_order():
    r = m(np.array(["Zebra", "apple", "banana"], dtype=object))
    assert r["runs_up"] == 1  # 'Z' (90) sorts before 'a' (97)


def test_comparison_counter_on_runs():
    n = 5000
    assert count_comparisons(range(n)) == n - 1
    assert count_comparisons(range(n, 0, -1)) == n - 1


def test_comparison_counter_on_random():
    n = 5000
    c = count_comparisons(rng.permutation(n))
    lower = math.log2(math.factorial(n))
    assert lower <= c <= 1.1 * n * math.log2(n)
