# Dataset preprocessing: raw sources to binary and categorical panels

This document describes the preprocessing implemented in this repository,
reviewed on 2026-09-21 against commit `55969c7`. It covers every built-in dataset
mode and the final selection of rows and time steps before the algorithms run.
Configuration examples refer to the existing experiment settings; population
counts are tied to the sources or saved runs identified below.

The common output is a nonempty matrix with **one row per experimental unit**
and **one column per time step**. Binary entries are 0 or 1. Categorical entries
belong to an ordered alphabet. The meaning of a row and a time step depends on
the dataset:

| Dataset / `DATASET_MODE` | One row | One time step | Final entry |
|---|---|---|---|
| SIPP / `sipp` | Household `(SSUID, SHHADID)` | Month, in `MONTHCODE` order | 1 if the selected poverty ratio is below 1; otherwise 0 |
| London / `london_smartmeter_binary` | Household / meter `LCLid` | Half-hour on a shared calendar grid | 1 if consumption exceeds that household's calibration median; otherwise 0 |
| London / `london_smartmeter_categorical` | Household / meter `LCLid` | Half-hour on the same grid | Number of household calibration quantile thresholds strictly exceeded, from 0 to `d-1` |
| ASSISTments / `assistments_2009_2010_binary` | Student `user_id` | Next eligible interaction for that student | Supplied `correct` value, 0 or 1 |
| SEC / `sec_insider_2025_binary` | Reporting owner `RPTOWNERCIK`, across issuers | Next eligible transaction record for that owner | Purchase `P` = 1; sale `S` = 0 |
| Artificial binary / `demo` | Generated user | Generated Markov-chain step | 0 or 1 |
| Artificial categorical / `categorical_demo` | Generated user | Generated Markov-chain step | Integer category in `0, ..., d-1` |
| `matrix` / `categorical_matrix` | Supplied matrix row | Supplied matrix column | Existing binary value / category label |

SIPP, ASSISTments, and SEC currently have binary source adapters only. London
has both binary and categorical adapters. Artificial binary and categorical
panels are generated separately. The code does not automatically create a
multicategory version of each binary real-world dataset.

## 1. Shared loading and selection

The route into an experiment is:

```text
Source files or synthetic generator
  -> dataset-specific filtering, ordering, and value encoding
  -> validation of the users-by-time matrix
  -> selection of the leading HORIZON columns
  -> optional MAX_USERS sample without replacement
  -> categorical alphabet resolution, when applicable
  -> fixed input panel shared by the algorithms and their trials
```

Source adapters can use `HORIZON` while constructing the panel. In particular,
SIPP and London check completeness for the selected time interval; ASSISTments
and SEC require at least that many events. Thus, the cohort is often selected
before the common column slicing step.

The shared rules in [data_loader.py](data_loader.py),
`load_with_dataset_loader` and `_postprocess_loaded_data`, are:

1. Require a nonempty two-dimensional matrix. Binary matrices must contain
   only 0/1 values and are converted to `numpy.uint8`. Categorical matrices
   retain their labels, which must be nonmissing and hashable. If an explicit
   alphabet is declared, every entry must belong to it.
2. With `HORIZON=T`, keep the first `T` columns. Reject a requested horizon
   longer than the translated panel. `HORIZON=None` uses all available columns
   for SIPP, London, and matrix modes; the event-based and generated modes
   require an explicit positive horizon.
3. With `MAX_USERS=n`, sample `n` rows uniformly without replacement when more
   than `n` rows are available. The sampled indices are sorted to preserve their
   original relative row order. The random generator uses
   `SeedSequence([seed, 0x53554253])`. In ordinary single-dataset runs, `seed` is
   `RANDOM_SEED`, currently 2025.
4. `MAX_USERS=None` retains every eligible row. In fixed and window-sweep runs,
   `MAX_USERS` is a **cap**: if fewer eligible rows exist, all are used and the
   actual `n` is reported. T-scaling requires the exact requested population.
5. Resolve one categorical alphabet for the experiment. A declared ordered
   alphabet is authoritative, including categories absent from the selected
   data. Otherwise, infer it in first-occurrence order while scanning the
   retained matrices row by row. At least two categories must be declared or
   collectively observed.

Ordinary trials reuse the same selected input panel; they do not resample users
on each trial. The built-in `MULTI_DATASET_MODE` is supported by the two
artificial generators, which produce independently seeded panels. Real-world
adapters and matrix files represent one fixed source. A custom `DATASET_LOADER`
can define other behavior and must document its own source translation.

There is no common scaling, class balancing, train/test split, or missing-value
imputation. `K` and query length `ell` control the subsequent algorithms and
queries; they do not change the raw-data translation. Mechanism padding is
applied after this stage and is separate from constructing the input panel.

## 2. SIPP: monthly poverty indicators

**Source.** The configured input is the Census 2021 SIPP public-use file
`pu2021.csv`. The loader also supports compressed inputs. An optional download
uses the Census archive URL stored as `SIPP_2021_URL`; automatic download is
currently disabled. The twelve time positions are `MONTHCODE=1,...,12` in
that release. The release name alone should not be used to assign calendar
years to these positions.

**Implemented steps**, in `preprocess_sipp_2021` in
[data_loader.py](data_loader.py):

1. Read the source in chunks, currently 250,000 rows. Resolve column names
   case-insensitively. Read `SSUID`, `SHHADID`, `PNUM`, `MONTHCODE`,
   `THINCPOVT2`, and, when present, `ERELRPE`.
2. Identify a household by the pair `(SSUID, SHHADID)`. Convert person number,
   month, poverty ratio, and reference-person code to numeric values, coercing
   unparseable values to missing.
3. If `ERELRPE` is available, keep records with codes 1 or 2. Among the remaining
   people in a household, select the lowest `PNUM`. For extracts without
   `ERELRPE`, issue a warning and select the lowest `PNUM` among all people.
   Select this representative before checking whether their series is complete;
   an incomplete representative is not replaced by another household member.
4. Convert negative `THINCPOVT2` codes to missing. Keep months 1 through `T`,
   where `1 <= T <= 12`. Drop rows lacking household identifiers, person number,
   or month.
5. Assemble the representative's monthly series across chunks. Within a
   person-month group, pandas `first()` selects the first nonmissing value;
   across chunks, the first retained nonmissing value fills that month.
   Conflicting nonmissing duplicate values are **not explicitly rejected** by
   this adapter. Household rows follow first encounter in the input.
6. Retain a household only if all selected months have a nonmissing poverty
   ratio. No month is interpolated or copied from another person.
7. Store the monthly ratios as `float32` and form
   $x_{i,t}=\mathbf{1}\{\mathrm{THINCPOVT2}_{i,t}<1\}$.
   A ratio exactly equal to 1 becomes 0. Return the binary household-by-month
   matrix, then apply the common user cap if configured.

Each retained household contributes equally; survey weights do not enter this
matrix. For `T<12`, completeness is required only for those leading months, so
a shorter-horizon fixed run may include additional households.

**Existing result.** The saved main comparison has `(n,T)=(24038,12)`, recorded
in [its CSV directory](outputs/sipp/k=4_T=12_n=24038/csv) and
[the table source notes](experiments_table_sources.md). This is a saved-run
count, not a new preprocessing audit. The code warns when a twelve-month panel
differs from the paper's reported 23,374 households; it does not force that
population size or establish the cause of the difference.

## 3. London smart meters: half-hourly binary and categorical consumption

**Source.** The loader reads the selected `LCL-June2015v2_*.csv` partitions in
`data/london_smartmeter/`. Discovery is nonrecursive and filename-sorted; a
single CSV can also be supplied. Observations are combined across partitions
before checking household completeness. Required fields are household ID,
tariff, timestamp, and half-hourly energy consumption; header aliases and common
spelling variations are recognized, while ambiguous headers raise an error.

**Filtering and alignment**, shared by both variants in
[london_smartmeter.py](london_smartmeter.py), `_preprocess_london_smartmeter`:

1. Read selected columns as strings in chunks. Strip household IDs. Normalize
   tariff case and whitespace, accepting `standard` as `Std`. Keep the
   configured tariff, currently `Std`.
2. Parse timestamps. A reading is assigned to the **preceding half-hour**:
   a day's 48 expected timestamps run from 00:30 that day through 00:00 the
   following day. There is no daily sum, daily mean, or timezone conversion.
3. Use the configured calibration period and leading evaluation prefix. The
   current inclusive date settings are January 1–31, 2013 for calibration and
   February 1–March 2, 2013 for evaluation. These correspond to 1,488 calibration
   slots and up to 1,440 evaluation slots. `HORIZON=500` keeps the first 500
   evaluation half-hours; `HORIZON=None` uses all 1,440.
4. Ignore rows without an ID or parseable timestamp, outside the target tariff,
   or off the expected calibration/evaluation grid. A missing required slot
   subsequently makes the household incomplete.
5. Convert energy to a number. An expected slot with a nonnumeric or nonfinite
   value invalidates the household. Equal numeric duplicates for the same
   household and timestamp count once, even across files. Conflicting numeric
   duplicates invalidate the household. The finite-value check does not impose
   a separate nonnegative-consumption constraint.
6. Require every calibration slot and every selected evaluation slot to be
   present. Exclude incomplete or invalid households without imputation.
   Missing readings after the selected evaluation prefix do not matter.
7. Sort retained household IDs lexicographically and calculate thresholds
   independently for each household using **all calibration half-hours**.
   Thresholds are neither pooled across households nor estimated separately
   by time of day.

**Binary encoding.** Let $c_{i,t}$ be evaluation consumption and $b_i$ the
household's calibration median. Set

$$
x_{i,t}=\mathbf{1}\{c_{i,t}>b_i\}.
$$

Equality becomes 0. A 1 means consumption above that household's own baseline,
not above a shared absolute kWh threshold.

**Categorical encoding.** Declare the ordered alphabet `(0, ..., d-1)`, with
`LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE=4` currently. Compute calibration
quantiles $q_{i,j}$ at probabilities $j/d$, for $j=1,\ldots,d-1$, using
`numpy.quantile` with its default linear interpolation. Set

$$
x_{i,t}=\sum_{j=1}^{d-1}\mathbf{1}\{c_{i,t}>q_{i,j}\}.
$$

For `d=4`, the thresholds are the calibration 25th, 50th, and 75th percentiles.
Equality stays in the lower bin. Repeated thresholds can leave a category
empty, and evaluation categories need not occur equally often. The declared
alphabet is retained even when a category is absent. With `d=2`, this produces
exactly the binary matrix. With identical source, period, horizon, and sampling
settings, both variants use the same eligible households.

**Reproducibility issue already identified.** The manuscript's daily `T=30`
description does not describe this implementation. Existing London results
include a half-hourly `(n,T)=(155,500)` panel. The current source directory
contains partitions 70–99, so a wildcard selects those 30 files. Selecting 155
users from a changed set of files does not by itself recover a previous cohort.
Specify the file set and half-hourly interpretation when reporting these
results; a daily version would require a separately defined translation.

## 4. ASSISTments: student correctness sequences

**Source.** The adapter expects
`data/assistments_2009_2010/skill_builder_data_corrected_collapsed.csv`, the
corrected, collapsed release. It does not recreate that upstream correction
from an older release.

**Implemented steps**, in [assistments_2009.py](assistments_2009.py),
`_load_events` and `preprocess_assistments_2009`:

1. Read only `user_id`, `order_id`, `problem_id`, `original`, and `correct`.
   Try UTF-8 with optional BOM, then Windows-1252. Validate all five fields as
   nonmissing integers in the `int64` range, using decimal parsing to avoid
   rounding large IDs. Require `original` and `correct` to be 0 or 1. Invalid
   required values raise an error, including before scaffolding is filtered.
2. Collapse records agreeing on all five fields. Treat `order_id` as the event
   identity; repeated IDs with conflicting required fields raise an error.
   Distinct events for the same student and problem remain separate.
3. With `ASSISTMENTS_ORIGINAL_ONLY=True`, keep only `original=1` main problems.
   Setting it to `False` also includes scaffolding. Skill columns are not used,
   and missing skill labels do not cause exclusions.
4. Sort by numeric `user_id`, then numeric `order_id`. A column is a student's
   next eligible interaction; it is not a shared calendar time or a shared
   problem across students.
5. Require an explicit positive horizon `T`. Retain students with at least `T`
   eligible interactions and keep their first `T` outcomes. Discard shorter
   histories and later events. No sequences are padded or imputed.
6. Preserve the supplied `correct` values as the binary entries, with students
   ordered by ID. The adapter does not derive outcomes from attempts, skills,
   or help-use fields. Apply the common `MAX_USERS` cap afterward.

**Verified saved audit.** The
[preprocessing report](outputs/assistments_2009_2010_binary/preprocessing_report.json)
records 346,860 rows and 4,217 students, with no duplicate events removed.
Excluding 71,402 scaffolding events leaves 275,458 interactions. The report's
source SHA-256 matches the current CSV.

| Required history `T` | Eligible students before `MAX_USERS` |
|---:|---:|
| 50 | 1,109 |
| 65 | 954 |
| 100 | 688 |
| 500 | 136 |
| 548 | 100 |
| 973 | 1 |

The main `(n,T)=(100,548)` comparison uses all 100 eligible students. The
alternative `(946,65)` setting samples 946 of 954 eligible students. Longer
histories select students with more recorded eligible interactions.

## 5. SEC: purchase/sale sequences by reporting owner

**Source.** The adapter reads all four original ZIP archives
`2025q1_form345.zip` through `2025q4_form345.zip` from
`data/sec_insider_transactions_2025/`, without extracting or modifying them.
`SEC_INSIDER_YEAR` chooses quarterly **filing releases**; it does not restrict
transaction dates to that calendar year.

**Implemented steps**, in [sec_insider.py](sec_insider.py), `_load_events` and
`preprocess_sec_insider`:

1. Combine the four quarters' required columns from `SUBMISSION.tsv`,
   `REPORTINGOWNER.tsv`, and `NONDERIV_TRANS.tsv`. Strip surrounding whitespace.
   Require accession numbers and positive integer owner CIKs and transaction
   keys. Integer parsing preserves large identifiers exactly.
2. Collapse equal records on the required fields. Reject conflicting records
   sharing a table key: accession for submissions; `(accession, owner CIK)`
   for owners; `(accession, NONDERIV_TRANS_SK)` for transactions. Reject owner
   and transaction records with no matching submission.
3. Keep only `DOCUMENT_TYPE == "4"` filings with exactly one distinct reporting
   owner CIK. Exclude Form 4 amendments, other forms, multi-owner filings, and
   filings without an owner. Original filings are not reconciled against later
   amendments.
4. Use only non-derivative transaction records with `TRANS_CODE` exactly `P`
   or `S`. Holdings and derivative tables do not enter the panel. Other
   transaction codes are excluded. Join retained records to their filing and
   owner by accession number.
5. Parse transaction and filing dates for eligible events. Invalid calendar
   dates raise an error. Valid dates are preserved as reported, even if they
   precede the source year or look implausible; no date repair or cutoff is
   applied.
6. Encode `P` as 1 and `S` as 0. Group by reporting owner CIK across issuers,
   including both individuals and organizations. Transaction amounts, prices,
   and issuer identities are not matrix entries or weights.
7. Sort by numeric owner CIK, transaction date, filing date, accession number,
   then numeric transaction key. The last three fields resolve same-day ties
   deterministically; actual intraday order is unavailable. Distinct retained
   lines remain separate, including lines on the same date.
8. Retain owners with at least `T` events and keep their first `T`, with rows
   ordered by CIK. Exclude short histories; discard longer tails; do not pad.
   Apply `MAX_USERS` afterward. Zero means a sale, not inactivity. All-purchase
   and all-sale histories remain eligible.

**Verified saved audit.** The
[preprocessing report](outputs/sec_insider_2025_binary/preprocessing_report.json)
records 284,747 non-derivative transaction rows. Sequential filtering excludes
5,485 rows outside original Form 4 filings, 12,342 outside single-owner filings,
and 172,258 with other transaction codes. The remaining 94,662 events belong to
16,536 owners: 18,264 purchases and 76,398 sales. All four source hashes in the
report match the current ZIP files.

| Required history `T` | Eligible owners before `MAX_USERS` |
|---:|---:|
| 26 | 508 |
| 50 | 212 |
| 51 | 206 |
| 84 | 102 |
| 100 | 80 |
| 2,013 | 1 |

The main `(n,T)=(200,50)` comparison samples 200 of 212 eligible owners. Before
that sample, 179 owners have all-sale first-50 histories, 23 have all-purchase
histories, and 10 have mixed histories. The audit also records 995 transactions
before 2025, including one valid but anomalous reported date in year 0025;
the loader preserves it under the stated date policy.

## 6. Artificial datasets

The generators in [data_loader.py](data_loader.py) directly produce the final
value domains; there is no raw-file cleaning or binning step. Users are generated
independently, using `numpy.random.default_rng(seed)`.

**Binary (`generate_demo_data`).** Draw the first bit with probability
`DEMO_INITIAL_ONE_PROBABILITY`. At each later time, draw a 1 with probability
`DEMO_ZERO_TO_ONE_PROBABILITY` after a 0, and
`DEMO_ONE_TO_ONE_PROBABILITY` after a 1. The current values are all 0.50, which
gives independent fair bits across time as well as users. The saved main example
has `DEMO_N_USERS=10000` and `T=500`. The common user cap still applies in fixed
runs, so use `MAX_USERS=None` to retain the entire generated population.

**Categorical (`generate_categorical_demo_data`).** Declare the alphabet
`0,...,d-1`, with `d=CATEGORICAL_ALPHABET_SIZE`. Draw the initial category
uniformly. At each later step, keep the previous category with probability
`CATEGORICAL_DEMO_STAY_PROBABILITY`; otherwise choose uniformly among the
other `d-1` categories. The current settings use `d=4`, stay probability 0.90,
and `CATEGORICAL_DEMO_N_USERS=2000`; the saved main example has `T=500`.
Each particular different category therefore has transition probability
`0.10/3`. Categories are not obtained by grouping binary bits from `demo`.

## 7. Already-preprocessed matrix files

`matrix` and `categorical_matrix` accept `.npy`, `.npz`, `.csv`, `.txt`, and
`.tsv` files. For `.npz`, choose the array named `data`, or the first array if
that name is absent. NumPy loading does not enable object unpickling.

Text files are read with a **header row**. Every loaded column is treated as a
time column: omit a row-ID/index column, and include headers when exporting a
matrix. CSV and TSV delimiters are fixed; TXT delimiters are inferred. A raw
SIPP person-month table is not a valid input for `matrix` mode.

Binary mode validates existing 0/1 entries; it does not threshold arbitrary
numbers. Categorical text cells remain literal strings, including `NA` and
`001`; empty cells are missing and are rejected. NumPy categorical files keep
their stored dtype. For text inputs, an explicit `CATEGORICAL_ALPHABET` must
therefore use matching string labels, even when the strings look numeric.

Input validation occurs before the common horizon and user selection, so an
invalid entry in a later-discarded row or column can still cause rejection.
An inferred alphabet is resolved after selection; an explicit alphabet keeps
absent categories and fixes their encoding order.

## 8. Selection for horizon and window sweeps

In ordinary fixed runs, changing `HORIZON` can change which real-world rows are
eligible. Two separate fixed runs at different horizons therefore need not
compare the same population.

The T-scaling runner in [t_scaling.py](t_scaling.py), `_load_masters` and
`_point_rows`, instead:

1. Uses the largest requested horizon and population as the master dimensions.
   Those settings replace ordinary `HORIZON`, `MAX_USERS`, and demo population
   settings for this run.
2. Loads or generates a master panel at those dimensions, using separately
   derived seeds. Fails if the real source cannot provide the requested number
   of rows at the largest horizon.
3. Applies a reproducible row permutation to the master panel.
4. Uses `master[:n, :T]` at each grid point. For a fixed `n`, all horizons use
   the same cohort; smaller populations are nested within larger ones. All
   algorithms use that same selected panel at a grid point.

Changing the maximum population or horizon can change the master panel.
T-scaling and fixed runs use different seed derivations, so equal displayed
`n`, `T`, and root seed do not guarantee identical selected/generated panels
across the two runners. In a `k_sweep`, the dataset is loaded once at the fixed
horizon and reused for all requested window lengths.

## 9. Internal binary encoding of categorical inputs

At the end of the steps above, categorical data are already ready for the
algorithms. Ours-Cat and BGNZ-Red additionally use an internal encoding,
implemented by `_encode_codes` in
[categorical_algorithms.py](categorical_algorithms.py) and reused by
`bun_blackbox_categorical` in [algorithms.py](algorithms.py).

Map each category to its index in the ordered alphabet. For `d` categories,
write each index in `b=ceil(log2(d))` bits, **least-significant bit first**,
concatenating blocks along the time axis. For `d=4`:

| Category code | Emitted bits |
|---:|---|
| 0 | `00` |
| 1 | `10` |
| 2 | `01` |
| 3 | `11` |

Thus an `n x T` categorical input becomes an `n x (b*T)` binary input and the
internal window is `b*K`. BGNZ-Dir works in the native categorical domain.
Metrics are evaluated on the original categorical alphabet and time steps.
Invalid bit patterns can arise in synthetic output when `d` is not a power of
two; the default decoder maps those patterns to the first category. All
original input categories have valid codes.

## 10. Provenance, inspection, and remaining manuscript choices

The implementation references above describe current behavior. Numerical
retention figures for ASSISTments and SEC come from their saved JSON audits,
whose source checksums were verified while preparing this document. SIPP's
24,038 is taken from saved experiment output. The full SIPP and London sources
were not reprocessed for this documentation task.

The existing preprocessing commands can inspect the real-world adapters
without running any privacy mechanisms:

```bash
python assistments_2009.py --horizon 548 --horizons 50 65 100 500 548 973
python sec_insider.py --horizon 50 --horizons 26 50 51 84 100
python london_smartmeter.py --data-dir data/london_smartmeter --horizon 500
```

These commands report the eligible population **before** `MAX_USERS` and do
not save a processed matrix. ASSISTments and SEC support `--report path.json`
to save an audit. The London CLI currently reports the binary variant; the
Python function `preprocess_london_smartmeter_categorical` provides the
categorical matrix, household IDs, and metadata. Its binary counterpart and
the ASSISTments and SEC preprocessing functions also return row IDs and
metadata; the common experiment loaders pass only the matrices onward.

Generated datasets are saved as `datasets/dataset_*.csv` within the relevant
run directory. Built-in real-world loaders do not automatically save the
translated matrix, final sampled row IDs, or London's per-household thresholds.
T-scaling configuration files retain source settings; ASSISTments and SEC also
include source hashes and policy. To reproduce a real-world panel, preserve
the exact input files, source filters, horizon, sampling seed and cap, loader
version, and experiment runner. For London, record the explicit partition list
as well as the filename pattern.

The remaining choices relevant to the manuscript are:

- **London time unit and source files:** use the implemented half-hourly
  translation, or define and implement the desired daily aggregation and
  calibration rule before reporting daily results. Choose the exact partition
  set and then establish the resulting population.
- **Dataset variants:** the current source policies are main problems only for
  ASSISTments and original single-owner Form 4 P/S records for SEC. Changes to
  those policies produce different datasets and require matching results.
- **SIPP population discrepancy:** report the actual retained population of the
  chosen source and procedure; the saved 24,038 should not be described as an
  exact reproduction of the earlier reported 23,374.

This document records those choices and the implemented behavior; it does not
change preprocessing, experiment settings, or saved results.
