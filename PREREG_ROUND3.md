# Round 3 pre-registration: why is open data less sorted, and a narrower check

Written 2026-12-09, after round 2 was pushed and before any measurement described here was
run. Round 2 found the same shape as round 1 but a much lower level: 3.4% of open-data columns
are fully sorted (dataset weights), against 10.5% of GitHub columns (repository weights). It
also found that a one-pass "already sorted?" check before numpy's stable argsort costs about 10%
on ascending columns. Round 3 tests two explanations for the gap and one fix for the cost.

## What I looked at before writing this

- A feasibility pilot on 3 open-data datasets: the export writes dates as text such as
  `08/30/2021 12:00:00 AM` or `2/14/2012`. Both earlier rounds measured such columns in string
  order, where `01/05/2022` sorts before `12/01/2021`. A column in perfect time order can
  therefore count as unsorted. No sortedness was computed in the pilot.
- In the round-2 column table, 1,500 string columns have date-like names (name contains
  date, time, updated or created). I counted them by type and class only.
- Column lengths in both rounds, with no outcome attached. Round 1: median 81 values, 99th
  percentile 999. Round 2: median 2,377, capped at 20,000. Counts per length bin are in the
  table below. Every bin has at least 2,000 columns in each round, except round 1 above 4,096.

| length bin | round 1 | round 2 |
|---|---|---|
| 32 to 63 | 376,201 | 2,209 |
| 64 to 127 | 351,811 | 2,460 |
| 128 to 255 | 140,904 | 2,342 |
| 256 to 511 | 66,539 | 2,509 |
| 512 to 1,023 | 50,903 | 2,319 |
| 1,024 to 4,095 | 7,127 | 4,081 |
| 4,096 and up | 436 | 13,004 |

I dropped a third candidate, the portal's export row order, after the pilot: Socrata's `:id`
is an opaque row key, not an upload time, so there is no clean "original order" to compare.

## Part A: dates and length

**Date parsing rule (fixed).** A string column is treated as dates if at least 99% of its
non-null values parse under one single format from this list, tried in this order:

1. ISO 8601 (`2021-03-04`, with optional time, `T`, fraction and zone; `2021-03` too)
2. `%m/%d/%Y %I:%M:%S %p`, `%m/%d/%Y %I:%M %p`, `%m/%d/%Y %H:%M:%S`, `%m/%d/%Y %H:%M`, `%m/%d/%Y`
3. the same five with day first (`%d/%m/%Y ...`)
4. `%Y/%m/%d` with optional `%H:%M:%S`
5. `%m/%d/%y`, `%d-%b-%Y`, `%d-%b-%y`, `%b %d, %Y`, `%B %d, %Y`

US order is tried before day-first, so a column whose days never exceed 12 is read as US.
Values that do not parse (at most 1%) are dropped. The parsed column is measured in time order
with the same code as before (ties are equal times). A parsed date column is classed as a key
column, as ISO dates already were.

**Data.**
- Round 1: every distinct string column (417,056) is re-read from the GitTables zips and run
  through the rule.
- Round 2: every dataset that was read in round 2 is fetched again with the same export and the
  same 20,000-row cap, and every string column is run through the rule. A column replaces its
  round-2 record only if its content hash is unchanged; columns whose data changed since
  round 2, or whose dataset can no longer be read, keep their round-2 measurement. I report how
  many.

**Weights and intervals** as before: round 1 counts each repository once and resamples
repositories; round 2 counts each dataset once and resamples portals.

**Predictions.** Pass or fail on the point estimate.

- **D1, dates matter in open data.** In round 2, the fully sorted share of all columns rises by
  at least 30% (relative) when date columns are measured in time order.
- **D2, date columns hide order.** Among round-2 columns that parse as dates under a non-ISO
  format, the fully sorted share in time order is at least 2 times the share in string order.
- **D3, dates matter little on GitHub.** In round 1, the fully sorted share of all columns
  changes by less than 10% (relative).
- **L1, length explains most of the gap.** After date parsing in both rounds, the round-2 fully
  sorted share is standardised to round 1's mix of class (key, value, text) by length bin
  (the 7 bins above, with round 1's 36 columns over 20,000 put in the top bin). Within each
  cell the round-2 share uses dataset weights; the cell weights are round 1's
  repository-weighted shares. L1 passes if the standardised share closes at least half of the
  gap: (standardised − round 2) / (round 1 − round 2) ≥ 0.5.

**Placebo, required.** After parsing, shuffled copies in both rounds must show a fully sorted
share below 0.5% and a median S within ±0.02 of 0. If either fails, Part A is void.

**Reported but not tested.** The reverse standardisation (round 1 to round 2's mix), the
fully sorted share by length bin in each round, and the formats found.

## Part B: check only for descending order before a stable argsort

Round 2's check looked for both directions. On an ascending column it scans the whole column
and then builds the identity order, which was about 10% slower than numpy's Timsort, because
Timsort already handles that case in one pass. The narrower version checks only whether the
column is non-increasing, stops at the first increase, and otherwise calls
`np.argsort(kind="stable")` unchanged.

Same columns as round 2: 8,742 open-data numeric columns and 4,229 round-1 numeric columns, all
with n ≥ 1,000. Same harness: median of 7 repetitions, batched to about 2^16 elements, one
thread.

- **G1, the ascending cost is gone.** On ascending columns, the median time ratio (narrow check
  plus stable argsort ÷ plain stable argsort) is 1.02 or less, in both sets.
- **G2, the descending gain is kept.** On round-1 columns that are descending with ties, the
  median speed-up over plain stable argsort is at least 3x. (Round 2 has only 17 such columns,
  so it is reported but not tested.)
- **G3, little cost elsewhere.** On columns that are not sorted, the median time ratio is 1.02
  or less, in both sets.

Output must equal `np.argsort(kind="stable")` exactly, checked by tests before timing.
