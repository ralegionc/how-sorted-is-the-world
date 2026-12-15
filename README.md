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

**Round 2** ([below](#round-2-does-it-hold-elsewhere-and-can-numpy-use-it-prereg_round2md))
repeated the study on 2,152 government open-data datasets and tested a fix. The shape held (4
of 6 predictions), but open data is much less sorted: 3.4% of columns against 10.5%. A one-pass
"already sorted?" check makes numpy's stable argsort 3 to 6x faster on descending columns with
ties, but it is not worth adding to plain value sorting.

**Round 3** ([below](#round-3-why-is-open-data-less-sorted-prereg_round3md)) found and fixed a
measurement error: US-format dates had been compared as text. Fixed, open-data date columns are
4.7 times as often sorted, but the overall gap barely closes (4.0% against 10.6%). Column length
does not explain it either: long GitHub columns are *more* often sorted, and long open-data
columns less. The gap is in long tables.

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

## Round 2: does it hold elsewhere, and can numpy use it? ([PREREG_ROUND2.md](PREREG_ROUND2.md))

Round 1 had two weak spots. GitTables is dominated by a few big repositories, and the study
found a problem without testing a fix. Round 2 was pre-registered and committed before any new
data was downloaded. It has two parts.

### Part A: replication on government open data

**Data.** I drew 3,045 datasets at random from 142 Socrata open-data portals (cities, counties,
states and agencies), at most 25 per portal, so that no publisher can dominate. Each was read
as the CSV a person downloading it gets, first 20,000 rows only. 209 could not be read: 69
portals no longer resolve, 50 have broken certificates, and the rest returned 404, 503 or 403,
or (2) could not be parsed. That left 2,836 datasets; 2,152 of them, from 128 portals, had at
least one eligible column. They held 28,924 distinct columns (5,560 key, 13,270 value, 10,094
text). The largest portal holds 3.5% of the columns, against 22% for the largest repository in
round 1.

Every dataset counts equally, and the 95% intervals resample whole portals. Exact CPython 3.13
comparison counts were taken on every column.

![Round 2 against round 1](figures/round2_replication.png)

| | Prediction | Round 2 | Verdict |
|---|---|---|---|
| Placebo | shuffled copies look random | 0% sorted, median S −0.0004, ratio 1.000 | **passes** |
| P1 | key ≥ 2x value and ≥ 4x text, fully sorted share | 9.2% vs 1.0% vs 1.9%; 9.0x [5.6, 15.5] and 4.8x [3.3, 7.1] | **holds** |
| P2 | 5% to 30% of columns fully sorted | 3.4% [2.7, 4.1] | **fails** |
| P3 | median ratio ≥ 0.85 for 0.3 ≤ S < 0.85, ≤ 0.35 for S ≥ 0.95 | 0.83 [0.80, 0.85] and 0.18 | **fails** (first half) |
| P4 | top 20% of columns carry ≥ 80% of savings | 95% [94, 96] | **holds** |
| P5 | ≥ 5% of sorted columns are descending with ties | 10.6% [5.0, 17.1] | **holds** |
| P6 | first column sorted ≥ 2x as often as others | 15.4% vs 1.7%, 9.3x [6.6, 13.1] | **holds** |

**The shape replicates; the level does not.** Open data has the same structure: order lives in
key columns and the first column, savings come from a few nearly sorted columns, and about one
sorted column in ten runs backwards with ties. But much less of it is sorted. 3.4% of columns
are fully sorted (1.6% per column), against 10.5% (14.7%) on GitHub. Key columns are sorted 9%
of the time, against 27%. Across all columns Python's sort saves 22% of comparisons (dataset
weights), against 27%.

P3 failed narrowly, and in an interesting direction. Moderately ordered open-data columns save a
little more than GitHub ones (median ratio 0.83 against 0.91), so partial order pays slightly
more here. The cliff above S = 0.85 is the same in both.

I did not predict the lower level and cannot pin down why. Two plausible causes are below in
"Deviations". One is that a portal's CSV export may come in the portal's own row order, not the
order the data was uploaded in. The other is that government tables are often appended event
logs rather than tidy sorted lookups.

### Part B: a one-pass "already sorted?" check

Round 1 showed that real order is mostly the fully sorted kind, and that descending columns
with ties defeat Timsort. The fix is the obvious one: before sorting, scan once to see whether
the column is already non-decreasing or non-increasing. If it is, copy it, or reverse it while
keeping ties in their original order for a stable sort. [`src/precheck.py`](src/precheck.py)
does this in about 60 lines of Python and Numba. Its output matches numpy's exactly, including NaN
placement, signed zeros and stable order among ties
([`tests/test_precheck.py`](tests/test_precheck.py)).

I timed it on every numeric column with at least 1,000 values: 8,742 from open data (the
primary set) and the 4,229 from round 1 (secondary). Each figure is the median of 7 runs, on
one laptop CPU, single-threaded.

![Speed-up from the check](figures/round2_precheck.png)

| | Prediction | Open data | Round-1 set |
|---|---|---|---|
| F1 (a) | check + quicksort ≥ 5x faster on fully sorted columns | 3.4x | 2.6x |
| F1 (b) | ≤ 5% slower on unsorted columns | 2.2% slower | 7.1% slower |
| F1 (c) | less total time than plain quicksort and plain stable | 1,812 vs 1,814 and 10,640 ms | 102 vs 160 and 392 ms |
| **F1** | | **fails** on (a) | **fails** on (a), (b) |
| F2 (a) | check + stable argsort ≥ 3x faster on descending-with-ties | 3.05x (17 columns) | 6.1x (1,584 columns) |
| F2 (b) | ≤ 5% slower on unsorted columns | 0.3% slower | 1.7% slower |
| **F2** | | **holds** | **holds** |

**For sorting values, the check is not worth adding.** numpy's quicksort already copes well
with sorted input, so the check wins 2.6 to 3.5x on the rare sorted column and costs a few
percent everywhere else. On open data, where only 155 of 8,742 columns are sorted, total time
barely moves (1,812 against 1,814 ms).

**For stable argsort, it is worth adding where descending-with-ties columns are common.**
Stable argsort is what pandas uses for stable and multi-key sorts. On the GitHub columns, 1,584
of 4,229 are descending with ties; the check makes them 6.1x faster and cuts total stable
argsort time by 34% (479 to 315 ms). On open data the same 3x gain holds, but only 17 columns
qualify, so total time does not change. F2 passed on open data by a hair (3.05x against a 3x
bar), on few columns.

One thing I did not expect: the check makes stable argsort about 10% *slower* on ascending
columns. numpy's Timsort already finishes an ascending column in one pass, so the check just
adds a second. A version for a library should check only for descending order before a stable
argsort. That is a post-hoc suggestion and has not been tested.

Exploratory: pandas `sort_values` was 8 to 27x slower than the check plus `np.sort` on the same
columns. That gap is pandas' own per-call overhead, not the check, so it says nothing about the
fix.

## Round 3: why is open data less sorted? ([PREREG_ROUND3.md](PREREG_ROUND3.md))

Round 2 left a gap: 3.4% of open-data columns are fully sorted, against 10.5% on GitHub. A
pilot before round 3 also found a measurement flaw in both earlier rounds. Socrata exports
dates as text such as `08/30/2021 12:00:00 AM`, and the study measured them in string order,
where `01/05/2022` comes before `12/01/2021`. A column in perfect time order could count as
unsorted. Round 3 was pre-registered and committed before any of its measurements. It tests
two explanations for the gap, and a narrower version of round 2's check.

### Part A: dates and length

Every string column in both rounds was run through a fixed date rule: at least 99% of values
must parse under one format from a fixed list. Matching columns were measured in time order and
classed as keys. Round 1's 417,056 string columns were re-read from the GitTables files.
Round 2's 2,090 datasets with string columns were downloaded again; all 2,090 downloads
succeeded. 1,935 string columns (15%) had changed in the hours since round 2. As pre-registered,
they kept their round-2 measurement.

| | Prediction | Result | Verdict |
|---|---|---|---|
| Placebo | shuffled copies look random, both rounds | 0% sorted; median S −0.0045 and −0.0004 | **passes** |
| D1 | open data: dates in time order raise the sorted share ≥ 30% | 3.4% → 4.0%, ×1.19 [1.11, 1.29] | **fails** |
| D2 | open-data date columns (non-ISO): sorted share ≥ 2x | 3.3% → 15.6%, ×4.7 [3.0, 9.4] | **holds** |
| D3 | GitHub: sorted share changes < 10% | 10.5% → 10.6%, ×1.01 | **holds** |
| L1 | matching GitHub's mix of length and class closes ≥ half the gap | closes 28% [14, 45] | **fails** |

**Dates were a real error, but a small part of the gap.** 1,040 open-data columns parse as
dates, almost all in US format. In time order they are 4.7 times as often fully sorted as in
string order. On GitHub, 12,301 of the 16,234 date columns are ISO, which already sorts
correctly as text, so the fix barely moves the total. Across all open-data columns the fix
raises the sorted share from 3.4% to 4.0%, short of the predicted 30%.

**Length does not explain the gap; it runs the other way on GitHub.** I expected long columns
to be rarely sorted, because one value out of place spoils the whole column, and open-data
columns are long (median 2,377 values against 81). That holds for open data: the sorted share
falls from 6 to 8% for the shortest columns to 2% for those over 4,096 values. On GitHub it
rises, from 9% to 19%. Long GitHub CSVs are probably often machine-written logs and series,
which come out in order; I did not test this. Giving open data GitHub's mix of lengths and classes lifts it only from 4.0% to
5.9%, and giving GitHub open data's mix would push GitHub *up*, to 21%.

So the gap is mostly in long tables. Short tables are sorted at similar rates in both sources
(9% against 6 to 8%). Long
GitHub tables are often sorted, and long government tables rarely are. Why, I can only guess:
government exports are often database dumps whose row order is set by the database, not by
whoever wrote the data. That is a hypothesis for a later round, not a finding.

![Sorted share by length](figures/round3_length.png)

### Part B: checking only for backwards order

Round 2's check cost about 10% on ascending columns, and I guessed that the cause was a wasted
scan. The narrower check stops at the first increase, so on ascending input it reads two values
and hands over to numpy.

| | Prediction | GitHub columns | Open-data columns | Verdict |
|---|---|---|---|---|
| G1 | ascending columns: ≤ 2% slower than plain | 16% slower | 11% slower | **fails** |
| G2 | descending with ties: ≥ 3x faster (GitHub) | 7.6x (1,584 columns) | 3.7x (17) | **holds** |
| G3 | unsorted columns: ≤ 2% slower | 2.0% slower | 0.2% slower | **holds** |

**My round-2 explanation was wrong.** The extra time on ascending columns is a fixed 1 to 2
microseconds per call, and it does not grow with column length. It is the cost of calling
through Python and Numba. numpy's Timsort finishes an ascending column of 1,000 to 4,000 values
in about 11 microseconds, so a fixed cost that small still shows up as 10 to 16%. The narrower
check did not help. On GitHub's ascending columns it was worse than round 2's check (1.16 against
1.08), because round 2's check skips numpy entirely when the column is ascending. Written in C
inside numpy, either check would cost a few nanoseconds; that is my reading, not something I
tested.

The useful part holds: on descending columns with ties, a check before stable argsort makes it
7.6 times faster, and cuts total stable-argsort time on the GitHub columns by 36%.

![The descending-only check](figures/round3_check.png)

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
- **Round 2, fetch order.** The first fetch went through the selection in catalogue order. I
  stopped it after 100 datasets because one portal was returning 503s, and restarted it with
  the same selection in shuffled order, then retried failures twice with fewer connections.
  The measurements do not depend on order.
- **Round 2, export order.** The Socrata CSV export is what a downloader gets, but its row
  order is set by the portal and may differ from the order the data was uploaded in. This is
  one candidate explanation for the lower sorted share.
- **Round 2, 20,000-row cap.** A prefix of a sorted column is sorted, so the cap cannot create
  false "unsorted" columns. It can make a mostly sorted column look fully sorted, if the
  disorder is all near the end.
- **Round 2, column padding.** Columns are read by pandas, so integer columns with blanks
  become floats. This does not change their order.
- **Round 2, partial runs.** `analyze2.py` and `figures2.py` were first run on partial data to
  check that the code worked; the outputs were deleted unread. The only change between that
  check and the full run silenced a divide-by-zero warning on bootstrap draws that lost every
  portal of one class. The pandas panel was dropped from the timing figure after seeing
  it, for the reason given above.
- **Round 3, changed data.** 1,935 of 12,747 open-data string columns changed between the
  round-2 and round-3 downloads, 332 of them date columns. As pre-registered they kept their
  round-2 measurement. A sensitivity run that uses the new download for them gives the same D1
  result (×1.20 instead of ×1.19; `results/round3_sensitivity.json`).
- **Round 3, earlier rounds' numbers.** The round-1 and round-2 sections above keep their
  original string-order measurement of dates, as registered. Round 3's corrected shares are
  10.6% (GitHub) and 4.0% (open data).
- **Round 3, pilot.** Before the pre-registration I fetched 3 datasets to check the API and
  the date format, and counted columns by length in both rounds (no sortedness). Both are
  listed in PREREG_ROUND3.md.
- **D: drive.** Round-2 values for timing are kept in `data/opendata/` (about 200 MB) and are
  not part of the repository.

## Run it

```
pip install -r requirements.txt
python src/download.py        # 16 GB from Zenodo, 8 connections (each is capped near 0.85 MB/s)
python -m pytest tests        # known-answer checks
python src/scan.py 8          # measures every column, about 50 min on 8 cores
python src/compare.py 8       # H3, exact comparison counts on 200,000 columns
cargo build --release --manifest-path bench/Cargo.toml
python src/timing.py          # H4, single-threaded on purpose
python src/synthetic.py       # timing known-answer check
python src/analyze.py         # writes results/summary.json
python src/figures.py

# round 2
python src/opendata.py select     # draws the 3,045 datasets (seed 20261209)
python src/opendata.py fetch 12   # streams and measures each one; rerun to retry failures
python src/timing2.py round2      # Part B, single-threaded
python src/timing2.py round1
python src/analyze2.py            # writes results/summary_round2.json
python src/figures2.py

# round 3
python src/timing3.py round2      # Part B, single-threaded, before anything else runs
python src/timing3.py round1
python src/dates_r1.py 6          # re-reads round-1 string columns, about 40 min
python src/dates_r2.py 8          # downloads round-2 datasets again, about 1.5 h
python src/analyze3.py            # writes results/summary_round3.json
python src/figures3.py
```

Python 3.13 with numpy, pandas, pyarrow, numba, scipy and matplotlib. Rust 1.97. The raw
zips go in `data/raw` and are not part of the repository.
