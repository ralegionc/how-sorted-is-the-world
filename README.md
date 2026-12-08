# How Sorted Is the World?

**Timsort, Powersort and driftsort are built on the belief that real data often arrives partly
sorted. This project measures that belief on a million real columns from GitHub. Mostly it is
false. The typical column is as jumbled as a shuffle. But about one column in seven is already
fully sorted, and that minority is enough to save 27% of all the comparisons Python's sort makes.**

![Every column placed by how sorted it is](figures/hero_poles.png)

## The short answer

- **Sorted or random, rarely in between.** 14.7% of distinct columns are already fully sorted.
  The median column is close to random: its Kendall tau is 0.11, against 0.05 for a shuffle of
  the same values.
- **Almost all of the order is in key columns** (IDs, dates, counters). 44% of them are fully
  sorted, against 12% of other numbers and 1.7% of text.
- **The savings are lopsided.** On a sample of 200,000 columns, Python's `list.sort` makes 99% as
  many comparisons on the median column as on a shuffle of it. Across all columns together it
  saves 27%. The top 5% of columns carry 74% of the savings, and the top 20% carry 96%.
- **Partial order barely pays.** Savings stay small (mostly under 10%) until a column is about
  85 to 90% of the way to a single run, then fall off a cliff. Moderately ordered real data is
  made of short runs, which adaptive sorts cannot use.
- **Half of the sorted columns run backwards, and the backwards ones often contain ties.**
  numpy's Timsort and Rust's driftsort only reverse *strictly* descending runs, so a newest-first
  timestamp or a ranked count column defeats them. numpy's Timsort is 8.7x faster than quicksort
  on ascending real columns but 3x slower on descending ones with ties. CPython 3.13 handles this
  case: it uses 1.8 comparisons per element.
- **In Rust, the unstable sort (ipnsort) wins almost everywhere on real data.** It already checks
  for the fully sorted case, which is where nearly all real order lives.

All four pre-registered hypotheses failed. The placebos passed.

## Data

[GitTables 1M](https://zenodo.org/records/6517052) (Hulsebos et al. 2023), v0.0.6: about one
million CSV files from GitHub, stored as parquet in 96 topic zips (16.25 GB).

| | count |
|---|---|
| Columns with at least 32 non-null and 8 distinct values | 3,972,867 |
| ... after removing copies (same content, kept once) | **993,921** |
| Tables with at least one eligible column | 681,249 |
| GitHub repositories | 19,050 |
| Median column length | 81 values |
| Classes (fixed by rule in advance) | 196,436 key, 443,566 other numbers, 353,919 text |

Each column is read in the order its rows appear in the file. Numbers sort by value and strings
by code point, the order a plain `sorted()` call uses.

**The corpus is very concentrated.** One repository (`alixaxel/dump.hn`, a Hacker News dump
stored newest first) supplies 22% of the distinct columns. The top 10 repositories supply 50%
and the top 100 supply 79%. So every result below is also given with each repository counted
equally, and with the top 10 repositories removed. The confidence intervals cluster by
repository and are wide for this reason.

## Measures

- **Runs:** the number of maximal non-decreasing runs (and non-increasing runs). Under a random
  order of the same values, the expected number of runs is exactly
  `1 + (n-1)(1 - sum p_k^2)/2`, with ties included.
- **Run sortedness S** = 1 - runs / expected runs, taken in the direction of the column's
  overall trend. S is 1 for a single run, about 0 for random order, and negative for zig-zags.
- **Kendall tau-b** between row position and value.
- **Rem:** the share of values outside the longest non-decreasing subsequence.
- **Comparisons:** CPython 3.13 `list.sort` on the column as found and on a shuffle of it,
  counted exactly with a wrapper class. These counts are machine-independent.
- **Timing:** numpy (`kind="stable"` is Timsort for 64-bit types, `kind="quicksort"` is the
  default) and Rust 1.97 (`slice::sort` is driftsort, `slice::sort_unstable` is ipnsort), plus an
  LSD radix sort. Median of 7 runs per column, single-threaded, on one laptop CPU with AVX2.

## Pre-registered hypotheses ([PREREG.md](PREREG.md))

The intervals are 95% repository-clustered bootstraps.

| | Prediction | Result | Verdict |
|---|---|---|---|
| **H1a** | at least 10% of columns fully sorted | 14.7% [6.6, 21.3] | met |
| **H1b** | median \|tau\| at least 0.20 | 0.112 [0.096, 0.136] | **failed** |
| **H1** | both | | **failed** |
| **H2** | value columns: median S < 0.10 | 0.042 [0.021, 0.095] | met |
| | value columns: median \|tau\| < 0.10 | 0.113 [0.093, 0.159] | **failed** |
| | key columns: median S > 0.80 | 0.842 [0.160, 0.961] | met |
| **H2** | all three | | **failed** (narrowly) |
| **H3** | median comparison ratio, all columns, 0.80 or lower | 0.989 [0.984, 0.992] | **failed** |
| | median ratio, value columns, 0.95 or higher | 0.991 [0.984, 0.995] | met |
| **H3** | both | | **failed** |
| **H4 numpy** | Timsort wins on at least 70% of columns with S >= 0.5 | 24.6% [13.1, 45.4] | **failed** |
| | and loses on at least 70% with S < 0.1 | 100% | met |
| **H4 Rust** | driftsort wins on at least 70% with S >= 0.5 | 10.5% [8.0, 15.6] | **failed** |
| | and loses on at least 70% with S < 0.1 | 88.3% [86.2, 90.6] | met |

**Placebo** (the same pipeline on shuffled copies): 0.0% fully sorted (limit 0.5%), median S
-0.007 (limit ±0.02), median comparison ratio 1.000 (limit ±0.02). All three passed.

### Do the verdicts depend on the big repositories?

| | column-level | each repository equal | without top 10 repositories |
|---|---|---|---|
| Fully sorted share | 14.7% | 10.5% | 8.6% |
| Median \|tau\| | 0.112 | 0.125 | 0.115 |
| Key columns: median S | 0.84 | 0.50 | 0.16 |
| Key columns: fully sorted | 44% | 27% | 22% |
| Other numbers: median S | 0.042 | 0.055 | 0.065 |
| Other numbers: median \|tau\| | 0.113 | 0.120 | 0.144 |
| H1 / H2 verdict | fail / fail | fail / fail | fail / fail |
| Comparisons saved, all columns together | 27.3% | 27.8% | |
| numpy Timsort wins when S >= 0.5 | 24.6% | 50.2% | |

The verdicts do not change. The size of the key-column effect does: it shrinks sharply once the
largest repositories stop dominating. The comparison savings barely move.

## What I did not predict (exploratory)

![Savings concentration](figures/savings_concentration.png)

**1. Order comes in all-or-nothing form.** Using rough, post-hoc labels, 14.7% of columns are
fully sorted, 6.6% nearly sorted (|tau| >= 0.5) and 33% random-like. Longer columns are more
often sorted: 13% at 32 to 99 values, 30% above 1,000. The first column of a table is fully
sorted 48% of the time, against 10% for the others.

**2. A savings cliff near S = 0.9.**

![Dose curve](figures/comparison_dose.png)

Key and text columns with S between 0.3 and 0.8 save under 10% of comparisons, and other
number columns at most about 20%. Their order comes
in runs of a handful of values, and Timsort-style sorts extend short runs to a minimum length
anyway, so those runs give no benefit. The real savings come only from columns that are nearly
one run.

**3. Grouped columns.** About 6% of columns have few runs but no overall trend (S above 0.5,
|tau| below 0.5): equal values sit together in blocks whose order is random. This is the band at
S ≈ 0.8, tau ≈ 0 in the hero figure.

**4. Backwards order with ties defeats two of the three adaptive sorts.**

![Which order pays](figures/which_order_pays.png)

Among fully sorted columns, 49% are ascending, 36% strictly descending and 15% descending with
ties (counted per repository: 87%, 4% and 10%). The tied descending columns are things like
`created` timestamps newest first, `count`, `score` and `frequency`. Their sort-kind breakdown:

| | numpy Timsort speed-up | Rust driftsort speed-up | CPython comparisons, as found ÷ shuffled |
|---|---|---|---|
| Ascending | **8.7x** | 0.81x | 0.18 |
| Descending with ties | 0.31x | 0.75x | 0.20 |
| Not sorted | 0.31x | 0.81x | 0.99 |

CPython 3.13 exploits descending runs with ties (a 3.13 change to how `list.sort` finds runs). numpy's Timsort
and Rust's driftsort do not. In this corpus, H4's failure for numpy comes down to which
repository supplies the long columns.

The winner map by sortedness and length is in [figures/winner_map.png](figures/winner_map.png).

## Known-answer checks

- **12 unit tests** ([tests/test_measures.py](tests/test_measures.py)), all passing:
  - random-permutation runs, inversions and tau spread match theory;
  - the longest increasing subsequence matches 2√n;
  - inversions match brute force, and tau-b matches scipy with ties;
  - the exact expected-runs formula matches 2,000 shuffles within 1%;
  - the comparison counter gives exactly n-1 on sorted and reversed input.
- **Synthetic timing** ([src/synthetic.py](src/synthetic.py), [results/synthetic.csv](results/synthetic.csv))
  reproduces the textbook pattern through the same harness:
  - numpy's Timsort beats quicksort 10.6x on sorted input (n = 2,000), 2.6x on two sorted
    halves, and loses 4x on random input;
  - driftsort beats ipnsort 3.6x on two sorted halves but not on fully sorted input, which
    ipnsort detects.
- **The Rust radix sort** checks its own output against a reference sort on every column.

## Deviations and things to know

- **Interim numbers before the full run.** A dry run of `analyze.py` on about 1.5% of the
  corpus printed interim numbers while the rest downloaded. No threshold was changed.
- **Analyses added after seeing data:** the repository-weighted views, the shape labels, the
  sort-kind split and the savings-concentration curve. They are labelled exploratory here and in
  `summary.json`.
- **Timing sample.** All 4,229 distinct numeric columns with at least 1,000 values were timed;
  the 20,000-column cap was never reached. The timing batch was shortened from 2^18 to 2^16
  elements per repetition before H4 was run, to bound run time.
- **File order is a proxy.** GitTables shows the order data is stored in, not the order a
  program hands to `sort()`. Data sorted earlier in a pipeline and then saved would count as
  "presorted" here.
- **GitTables was collected by topic search,** so it is not a random sample of GitHub CSVs. It
  is dominated by a few large dumps (see above).
- **Timings are from one machine.** The comparison counts are exact and portable.
- **Classification by name** misses some keys, for example `domainid` or a float `Created`
  column. The rule was fixed in advance and not tuned.

## Run it

```
python src/download.py        # 16 GB from Zenodo, 8 connections (each is capped near 0.85 MB/s)
python -m pytest tests        # known-answer checks
python src/scan.py 8          # measures every column, about 50 min on 8 cores
python src/compare.py 8       # H3, exact comparison counts on 200,000 columns
cargo build --release --manifest-path bench/Cargo.toml
python src/timing.py          # H4, single-threaded on purpose
python src/synthetic.py       # timing known-answer check
python src/analyze.py         # writes results/summary.json
python src/figures.py
```

Python 3.13 with numpy, pandas, pyarrow, numba, scipy and matplotlib. Rust 1.97. The raw
zips go in `data/raw` and are not part of the repository.
