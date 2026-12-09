# Pre-registration, round 2: does it replicate, and can it be fixed?

Written 2026-12-09, before any round-2 data was downloaded. At this point I had only listed the
Socrata catalog (dataset names, ids and portals) and opened the first five lines of one export
to check the format.

Round 1 (PREREG.md, README) found five patterns on GitTables. All of them were exploratory or
came out of failed hypotheses, and the corpus was dominated by a few repositories. Round 2
turns them into predictions and tests them on data from a different source. It also tests a
fix suggested by round 1.

## Part A: replication on government open data

**Corpus.** The Socrata open-data catalog, which hosts city, state, national and agency
portals.
- Portals: the 142 that appear among the first 10,000 datasets of the catalog listing.
- Datasets: up to 25 per portal, drawn at random (seed 20261209) from that portal's dataset
  list. Duplicate ids across portals are counted once.
- Download: each dataset's standard CSV export, which is the order a person downloading it
  gets. Only the first 20,000 data rows are read.
- Parsing: `pandas.read_csv` with default type inference, as GitTables used.

The capped draw is the point: no single publisher can dominate.

**Unit, measures and classes.** Exactly as in round 1, and using the same code: eligibility
(at least 32 non-null and 8 distinct values), S, tau, fully sorted, the key/value/text rule,
deduplication by content hash, and the shuffled placebo. CPython `list.sort` comparisons are
counted on all eligible columns, or on a random 100,000 if there are more.

**Weighting and uncertainty (primary).** Every dataset counts equally: a column's weight is
1 / (eligible columns in its dataset). The 95% intervals come from a bootstrap that resamples
whole portals (1,000 draws). I chose this because round 1 showed that column counts follow the
biggest publishers. Column-level numbers are reported as secondary.

**Predictions.** Each is pass/fail on the primary point estimate.

- **P1, order sits in key columns.** The fully sorted share among key columns is at least
  2 times the share among value columns, and at least 4 times the share among text columns.
  Round 1, repository-weighted: 0.269 vs 0.107 vs 0.047.
- **P2, a moderate minority is fully sorted.** The fully sorted share of all columns is between
  5% and 30%. Round 1: 10.5% repository-weighted, 14.7% per column.
- **P3, the savings cliff.** The median comparison ratio (as found / shuffled) is 0.85 or
  higher for columns with 0.3 <= S < 0.85, and 0.35 or lower for columns with S >= 0.95.
  Round 1: 0.91 and 0.18.
- **P4, savings are concentrated.** The 20% of columns with the largest savings carry at least
  80% of all comparisons saved, with dataset weights. Round 1: 93% repository-weighted.
- **P5, descending order with ties is common.** At least 5% of fully sorted columns are
  non-increasing with at least one tie. Round 1: 9.8% repository-weighted.
- **P6, the first column is special.** The fully sorted share among first columns is at least
  2 times the share among all other columns. Round 1: 21.2% vs 6.6%.

**Placebo, required.** On shuffled copies the fully sorted share must be below 0.5%, the
median S within ±0.02 of 0, and the median comparison ratio within ±0.02 of 1. If the placebo
fails, Part A is void.

## Part B: a linear pre-check for numpy

Round 1 found that real order is mostly the fully sorted kind. numpy's default quicksort does
not check for it, and numpy's Timsort cannot use non-increasing runs with ties.

**The fix (fixed now, not tuned afterwards).** First, one pass that stops early checks whether
the array is non-decreasing or non-increasing.
- If non-decreasing: return a copy (for `argsort`: `arange(n)`).
- If non-increasing: return the reversal (for a stable `argsort`: reverse the order of the
  runs of equal values while keeping the indices inside each run ascending, which is what a
  stable sort gives).
- Otherwise: fall through to the numpy sort unchanged.

The pre-check is written in numba. It must give results identical to numpy's on every test
input, including NaN and ties, before any timing.

**Columns timed.** All distinct numeric round-2 columns with n >= 1,000, real order. Each gets
the median of 7 runs, single-threaded, on the same laptop as round 1. The round-1 timed set
(4,229 columns) is reported as secondary, because the fix was designed after seeing it.

**Predictions (round-2 columns):**

- **F1, values.** Compare `precheck + np.sort(kind="quicksort")` with plain
  `np.sort(kind="quicksort")`. All three must hold:
  - (a) the median speed-up on fully sorted columns is at least 5x;
  - (b) the median time ratio on columns that are not fully sorted is at most 1.05;
  - (c) the summed time over all timed columns is lower than both plain quicksort and plain
    `kind="stable"`.
- **F2, stable argsort** (what pandas uses for stable and multi-key sorts). Compare
  `precheck + np.argsort(kind="stable")` with plain `np.argsort(kind="stable")`. Both must
  hold:
  - (a) the median speed-up on columns that are non-increasing with ties is at least 3x;
  - (b) the median time ratio on columns that are not fully sorted is at most 1.05.

**Exploratory, not tested:** pandas `Series.sort_values` timings on the same columns, and the
summed time saved per portal.
