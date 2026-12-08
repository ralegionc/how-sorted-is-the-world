# Pre-registration: How Sorted Is the World?

Written 2026-12-06, before any presortedness number was computed on the corpus. At this point
only one small topic zip (clotting_time, 65 tables) had been opened, to read the file format,
column types and row counts. No sortedness measure had been run on it.

## Question

Timsort (Python, Java), Powersort (CPython 3.11+) and driftsort (Rust) all assume that the
data programs sort is often partly in order already. That belief comes from anecdotes in
Tim Peters' `listsort.txt`. It has never been measured on a large body of real data. This
project measures it on GitTables 1M: about one million CSV files from GitHub.

## Data and unit

- Corpus: GitTables 1M v0.0.6 (Zenodo 6517052), all 96 topic zips.
- Unit: one column, read in the order the rows appear in the file.
- Eligible: at least 32 non-null values and at least 8 distinct values. Nulls are dropped.
  Columns listed in `anonymized_columns` are skipped.
- Order: numbers by value, strings by Python string order (code point). This is the order a
  plain `sorted()` call would use.
- Deduplication: GitHub is full of forks and copied files. A column is counted once per
  identical content (hash of its values in file order). The table it was first seen in keeps it.
- Clusters: tables are grouped by GitHub repository (owner/name from `csv_url`). All
  confidence intervals are repository-clustered bootstraps (1,000 draws).

## Measures

For a column `a` of length `n`:

- **Runs.** `R_up` is the number of maximal non-decreasing runs and `R_down` the number of
  non-increasing runs. Under a random order of the same values, the expected number of descents
  is `(n-1)(1 - sum p_k^2)/2`, where `p_k` are the value frequencies. That gives `E[R]` exactly,
  with ties included.
- **Kendall tau-b** between position and value: +1 is sorted ascending, -1 descending, about
  0 random.
- **Direction-aligned sortedness** `S = 1 - R_dir / E[R]`. Here `dir` is up if tau >= 0,
  otherwise down. S is 1 for a single run, about 0 for random order, and can go negative.
- **Rem** = `n - LNDS` (longest non-decreasing subsequence, in the tau direction), divided by n.
- **Fully sorted**: `R_up = 1` or `R_down = 1`.

## Column classes (rule fixed now)

Lower-case the column name and split it on any non-letter character, and on camelCase.

- **key**: a token in {id, idx, index, key, no, num, number, seq, sequence, rank, row,
  date, time, timestamp, datetime, year, month, day, week, hour, minute, second, epoch,
  period, step, iteration, iter, frame, t, ts}. Also key: an integer column whose values
  are all distinct, or a string column where 90% or more of the values start with an ISO
  date `YYYY-MM-DD`.
- **value**: every other numeric column.
- **text**: every other string column.

## Hypotheses

**H1 (real data is presorted).** Both must hold:
- (a) at least 10% of eligible columns are fully sorted;
- (b) the median |tau| over eligible columns is at least 0.20. Under random order the median
  |tau| is about 0.08 at n = 32 and smaller for larger n.

**H2 (the order lives in key columns).** All three must hold:
- the median S among value columns is below 0.10;
- the median |tau| among value columns is below 0.10;
- the median S among key columns is above 0.80.

**H3 (adaptive sorting pays on real data).** Sample 200,000 eligible columns at random. For
each, count the comparisons Python's `list.sort` makes on the real order and on one random
shuffle of the same values. Both must hold:
- the median ratio (real / shuffled) over all sampled columns is 0.80 or lower;
- the median ratio among value columns is 0.95 or higher.

**H4 (the winning algorithm flips with sortedness).** Use numeric columns with n >= 1,000 and
take the median wall time of 7 runs.
- Compare numpy `kind="stable"` (Timsort for 64-bit types) with `kind="quicksort"` (introsort
  or SIMD quicksort).
- Compare Rust `slice::sort` (driftsort, adaptive) with `slice::sort_unstable` (ipnsort).
- For each pair, the prediction is that the adaptive sort wins on at least 70% of columns with
  S >= 0.5 and loses on at least 70% of columns with S < 0.1.
- H4 is tested separately for numpy and for Rust.

## Checks that must pass before the corpus run (tests/)

- Random permutations: mean runs within 1% of (n+1)/2 and mean inversions within 1% of
  n(n-1)/4. The tau standard deviation must be within 5% of sqrt(2(2n+5)/(9n(n-1))), and the
  LIS must be about 2 sqrt(n) (within 10% at n = 10,000).
- Sorted input: 1 run, tau = 1, Rem = 0. Reversed distinct input: n up-runs, 1 down-run,
  tau = -1.
- The exact tie-aware expected runs formula must match the mean of 2,000 shuffles within 1%.
- The comparison counter must give exactly n-1 comparisons on sorted input and on strictly
  descending input (CPython reverses descending runs).
- A placebo: the whole pipeline run on shuffled columns from the corpus must give a
  fully-sorted share below 0.5%, a median S within ±0.02 of 0, and a median comparison ratio
  within ±0.02 of 1.

## Exploratory (not tested)

- The winner map in (S, n) space.
- The dose curve of comparison savings against S.
- Sortedness by GitTables semantic type.
- How often a column is sorted given that its table's first column is sorted.
