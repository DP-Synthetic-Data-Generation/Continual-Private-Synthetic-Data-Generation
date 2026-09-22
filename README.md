# Continual Differentially Private Synthetic Data

Experimental code for comparing two mechanisms from our work—the continual
synthetic-data mechanism and Sparse private synopsis (ours)—with the
fixed-window mechanism of Bun, Gaboardi, Neunhoeffer, and Zhang (2024).

The original comparison uses a longitudinal binary dataset with one row per
user and one column per time step. The binary synthetic-data mechanisms publish
consistent counts for suffix queries. Sparse private synopsis (ours) instead
publishes thresholded counts at selected lengths; its released bins need not
form a consistent population histogram. The categorical modes compare
Algorithm 1 and Bun through the same categorical-to-binary reduction with an
experimental direct $d$-ary extension of Bun's mechanism. All three outputs
are evaluated using native categorical suffix histograms. Every mechanism
protects each user's complete trajectory.

For the complete path from raw source files to the binary and categorical
input panels, see [Dataset preprocessing](dataset_preprocessing.md), including
filtering, duplicate handling, time units, cohort selection, and source audits.


## How the three binary algorithms compare

| Property | Algorithm 1 (ours) | Sparse private synopsis (ours) | Bun et al. fixed-window mechanism |
|---|---|---|---|
| Main randomization | Recursive exponential mechanism | Discrete Gaussian noise and thresholding | Discrete Gaussian noise |
| Released population | Exactly $n$ synthetic users | No synthetic population | Padded population, much larger than $n$ |
| Consistency | Enforced while recursively selecting counts | Not required; active bins are clipped independently | Enforced by reconciliation |
| Artificial records | None | None | Padding in each of the $2^k$ bins |
| Query lengths | All suffix lengths $1,\ldots,k$ | $1,2,4,\ldots,L$, and $k$ when $k>L$ | Length $k$; shorter counts are aggregated |
| Privacy accounting | $\rho$-zCDP through exponential-mechanism composition | $\rho$-zCDP through discrete Gaussian composition | $\rho$-zCDP through discrete Gaussian composition |

The comparison studies how normalized error changes across window lengths,
horizons, and populations, using configurable aggregations over trials,
times, strings, and query lengths.

The implementation also records runtime, mechanism-specific operation counts,
privacy parameters, failures caused by insufficient padding, and length-based
error summaries.

## Methodology

Let $D \in \{0,1\}^{n \times T}$, where each row is a user's full trajectory.
For a binary string $s$ of length $\ell$, the query at time $t$ counts
users whose most recent $\ell$ bits equal $s$.


### Algorithm 1: continual recursive exponential mechanism

At each time step, Algorithm 1:

- privately selects the one-bit counts while preserving a total population of
  $n$;
- constructs longer suffix counts level by level;
- splits each local $2 \times 2$ consistency block using one feasible integer
  parameter; and
- scores candidates by the largest deficit relative to the true counts.

The construction maintains both within-time and cross-time consistency and
does not add artificial users.

### Sparse private synopsis (ours)

Let $L$ be the largest power of two at most $k$. This mechanism processes
lengths $1,2,4,\ldots,L$, plus $k$ when $k>L$. It evaluates both one-bit
patterns. At each larger power-of-two length, it considers only concatenations
whose two halves were active at the required earlier and current times. At a
non-power-of-two length $k$, it joins active length-$L$ prefix and suffix blocks
only when their overlapping bits agree.

Every evaluated count receives independent discrete Gaussian noise with

$$
\sigma^2=\frac{(m+1)T}{\rho},
\qquad 2^{m-1}\le k<2^m.
$$

A pattern is active only when its unprojected noisy count strictly exceeds its
length-specific threshold. Active values are clipped to $[0,n]`; inactive
patterns have implicit count zero. Unprocessed lengths are not released. The
implementation therefore evaluates this mechanism only at its processed
lengths and does not impose a sum-to-$n$ check on its output.

Candidate sets, active-pattern sets, and the canonical `sparse_counts` output
are represented sparsely. The additional `counts` arrays are a dense
compatibility layer because the existing metrics exhaustively score all
$2^\ell$ patterns; consequently, plotting at very large $k$ still has
exponential memory cost.

### Bun et al. fixed-window baseline

The baseline:

- adds independent discrete Gaussian noise to all $2^k$ length $k$
  histogram bins;
- adds a common nonnegative padding value to every bin; and
- reconciles each new histogram with the preceding release using randomized
  rounding.


Padding is essential because reconciliation is only valid when the resulting
counts remain nonnegative. This repository supports both the bound stated in
Bun et al. and the corrected high-probability padding bound analyzed in our
paper, recalibrated to the replace-one variance:

$$
n_{\mathrm{pad}} =
\left\lceil
2\sqrt{\left(\frac{2T}{\rho}+9\right)
\left(k+\log T+\log\frac{4}{\beta}\right)}
\right\rceil.
$$

Since padding is applied to every length $k$ bin, the planned number of
artificial records is $2^k n_{\mathrm{pad}}$.

The shared normalized-count benchmark reports the baseline in two forms:

- **padding included**: the released padded count is left unchanged and both
  its error and every other mechanism's count error are divided by the original
  population $n$;
- **Bun fixed-window private synopsis (potentially negative)**: the known
  padding contribution is subtracted before normalization by the original
  population. The resulting padding-subtracted counts can be negative.

Bun et al.'s Corollary 3.3 instead evaluates the raw synthetic-data proportion
$|p/n^*-C/n|$. That is a valid but different estimand: it measures query
accuracy after normalizing the padded synthetic data by its own released size
$n^*$. Set `RAW_BASELINE_ESTIMAND = "paper-proportion"` to select it instead;
only one raw estimand is plotted at a time, so the two are never presented as
the same metric. Pattern-error distributions and T-scaling always use count
errors divided by the original $n$, independently of this setting.

### Categorical mechanisms

The categorical mechanisms operate on a public, ordered alphabet of size $d$.
The first two mechanisms assign codes $0,\ldots,d-1$ in alphabet order and
encode each category using

$$
b=\lceil\log_2 d\rceil
$$

bits, least-significant bit first. Each reduction invokes its binary
black box exactly once on the expanded panel with internal window length $bk$,
internal horizon $bT$, and the unchanged total privacy budget `RHO`. The budget
is not divided by $b$, and the code does not run $b$ independent mechanisms.
Coherent binary rows are decoded back into categorical rows. When $d$ is not a
power of two, every unused bit code is deterministically mapped to the first
alphabet category.

`Categorical continual mechanism` uses Algorithm 1 as its binary black box and
preserves $n$ rows. `Bun et al. through binary reduction` runs the existing Bun
fixed-window mechanism on the same single encoded stream. Bun returns coherent
length-$bk$ count histograms, so deterministic post-processing materializes its
padded $n^*$ binary rows before decoding. The wrapper preserves that row count,
padding, discrete Gaussian noise, randomized reconciliation, privacy accounting,
and random-number stream. Only categorical boundary releases $t=k,\ldots,T$ are
evaluated; internal binary-time releases are not reported.

`Direct categorical extension of Bun et al.` is the experimental native
$d$-ary generalization. At each release it privatizes all $d^k$ categorical
window counts directly. For every length-$(k-1)$ overlap, it applies the equal
correction and uniform balanced-subset rounding, preserving the required group
sum exactly, and then extends the corresponding synthetic rows in stable order.
With $R=T-k+1$, its discrete Gaussian variance is $R/\rho$, matching this
repository's replace-one adjacency convention. It does not encode categories
as binary strings.

Categorical accuracy is evaluated natively rather than on the intermediate
bits. A length-$\ell$ categorical suffix histogram has $d^\ell$ bins, and the
reported errors use the same normalized absolute count discrepancy and the same
aggregations over patterns, times, datasets, and trials as the binary flow.
`K` and `ELL_VALUES` are therefore measured in categorical time steps, not
bits. The privacy summary records expanded $bk$ and $bT$ parameters for the two
reductions and native categorical parameters for the direct extension.

Categorical dataset modes run all three mechanisms and do not run Sparse
private synopsis. The black-box
Bun reduction uses the configured padding rule with $K=bk$ and $H=bT$; the
direct extension applies the corresponding rule over $d^k$ native cells at
horizon $T$. For `bun-original`, this replaces $2^k$ by $d^k$. For
`corrected`, the native-domain term is extrapolated as $k\log d$. These direct
categorical padding substitutions are experimental, not a theorem from Bun et
al. A negative reconciled count fails that complete mechanism trial instead of
being clipped or retried. `fixed` uses `FIXED_PADDING_PER_BIN` unchanged.
Native evaluation histograms have $d^\ell$ bins for each requested $\ell$.
Independently of `ELL_VALUES`, the two binary reductions have largest internal
domain $2^{bK}$, while the direct extension has $d^K$ cells and a padded
population of roughly $n+d^K n_{\mathrm{pad}}$. Start with a small `K` and
increase it gradually.




## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick start

The default configuration uses binary SEC insider transaction sequences from
the four 2025 quarterly releases. Keep the ZIPs described under
[SEC insider transactions](#sec-insider-transactions-2025) in
`data/sec_insider_transactions_2025/` and inspect the available horizons:

```bash
python sec_insider.py --horizon 50
```

Then run the shared experiment pipeline:

```bash
python main.py
```

Edit `config.py` to change the dataset, privacy budget, window size, selected
horizon, number of trials, number of generated datasets, padding rule, or
output location.

The initial run uses `MAX_USERS = 200`, `HORIZON = 50`, `K = 4`,
`N_TRIALS = 50`, and `RUN_T_SCALING = False`.

Results are separated automatically by `DATASET_MODE`. The nine built-in modes
write to `outputs/sipp`, `outputs/london_smartmeter_binary`, `outputs/matrix`,
`outputs/demo`, `outputs/london_smartmeter_categorical`,
`outputs/categorical_matrix`, `outputs/categorical_demo`, and
`outputs/assistments_2009_2010_binary`, and `outputs/sec_insider_2025_binary`. A custom adapter
uses its configured mode as the output namespace. Multi-dataset runs add a
`multi_dataset/` subtree so they do
not overwrite single-dataset results.

For a quick smoke test, keep:

```python
DATASET_MODE = "demo"
HORIZON = 20
N_TRIALS = 25
```

For a paper-scale comparison, use the intended dataset and increase the number
of repetitions:

```python
DATASET_MODE = "sipp"
HORIZON = 12
K = 11
ELL_VALUES = [1, 2]
N_TRIALS = 1000
```

### Sweeping the window length

Set `EXPERIMENT_MODE = "k_sweep"` to compare error across user-configured
window lengths instead of query lengths within one fixed-window run:

```python
EXPERIMENT_MODE = "k_sweep"
HORIZON = 50
K_SWEEP_VALUES = None
```

For binary data the pattern domain has size $2^k$, so the relevant logarithm is
base 2. When `K_SWEEP_VALUES` is `None`, the runner automatically chooses up to
ten consecutive values ending at $\lceil\log_2 n\rceil+1$, limited by the
loaded horizon. For the default demo population $n=2000$,
$\log_2 n\approx10.97$, so the automatic values are `[3, 4, ..., 12]`; this
includes $k=11$ and $k=12$ in the requested $k>\log_2 n$ regime. To choose the
points directly, assign an explicit list such as
`K_SWEEP_VALUES = [8, 10, 11, 12]`.

Categorical sweeps likewise rerun all three categorical mechanisms from scratch with
$\ell=k$ at every point, but the native metric has $d^k$ bins and the binary
reduction works over $2^{bk}$ patterns. When `K_SWEEP_VALUES` is `None`, the
automatic upper endpoint scales the binary $\lceil\log_2 n\rceil+1$ boundary
down by the encoding width $b$, rounding up so the encoded window reaches that
boundary. Prefer an explicit, conservative list when even that range is too
expensive.

For every value `k` in `K_SWEEP_VALUES`, the runner starts each selected
mechanism from scratch with the same horizon $T$ and with pattern length
$\ell=k$. The plotted value is

$$
E_k=\frac1R\sum_r\frac1D\sum_d
\max_{k\le t\le T}\max_{s\in\mathcal X^k}
\frac1n|e_{r,d,t,s}|.
$$

Here $\mathcal X=\{0,1\}$ for binary data and is the ordered alphabet for
categorical data. Also, $D=1$ in single-dataset mode and `N_DATASETS`
otherwise. The same fixed dataset (or generated collection of datasets) is
reused at every value of $k$, while every `(k, dataset, trial, mechanism)`
execution has its own reproducible random-number stream. Every mechanism run at
a sweep point uses the full configured `RHO`; the privacy budget is not divided
across sweep points. If the resulting releases were jointly deployed on the
same people, their privacy losses would therefore need to be composed.

For binary data, the two option lists independently control their figure
families in this mode. The runner executes the deduplicated union of mechanisms
named in `private_synopsis_plot_options` and `synthetic_dataset_plot_options`,
while each figure shows only the mechanisms in its own list. Categorical modes
instead run all three categorical mechanisms. `K` and `ELL_VALUES` remain the
fixed-mode settings and do not choose the sweep points.

The implementation stores dense suffix histograms, so peak memory and work
grow exponentially with $k$. For binary data, one all-length `int64`
collection alone uses approximately $8T(2^{k+1}-2)$ bytes and each increment
of $k$ roughly doubles it. Native categorical counts instead scale as
$8T\sum_{\ell=1}^k d^\ell$, while the reduction also runs a binary mechanism at
window $bk$ and horizon $bT$. Several collections and temporary arrays are
needed in either case. Keep `K_SWEEP_VALUES` conservative and increase it
gradually; reducing the horizon or number of trials does not remove the
dominant per-run allocation. Sweep points run sequentially, so completed
points do not retain their large mechanism arrays while the next point runs.

Long runs can be expensive, particularly for Algorithm 1 because the
exponential mechanism enumerates feasible integer counts.

### Sweeping the horizon

The T-scaling experiment runs a configurable grid of population sizes, window
lengths, and horizons. Enable it in `config.py` and run the usual entry point:

```python
RUN_T_SCALING = True
DATASET_MODE = "demo"

T_SCALING_T_VALUES = list(range(50, 550, 10))  # Exactly 50: 50, 60, ..., 540.
T_SCALING_K_VALUES = [4, 8, 16]
T_SCALING_N_VALUES = [2000, 20000]
T_SCALING_N_TRIALS = 10
T_SCALING_OUTPUT_DIR = EVALUATION_OUTPUT_DIR / "T_scaling"
T_SCALING_Y_SCALE = "linear"
```

```bash
python main.py
```

`RUN_T_SCALING = True` runs only this experiment and takes precedence over
`EXPERIMENT_MODE`. Set it back to `False` to use your existing `"fixed_k"` or
`"k_sweep"` setting again. Alternatively, select `EXPERIMENT_MODE = "t_scaling"`
directly; in that case, change the mode back when you finish. The old modes keep
their existing settings and use the parameter-based output folders below.

The lists above are examples for generated data. The current SEC
configuration instead uses horizons `[10, 20, 30, 40, 50]`, windows
`[2, 3]`, population `[200]`, and five trials. You can
supply any nonempty lists of distinct positive integers. Every window length
must fit every requested horizon. T-scaling uses its own lists and trial count,
independently of `HORIZON`, `K`, `K_SWEEP_VALUES`, `ELL_VALUES`, `N_TRIALS`,
`MAX_USERS`, and the two demo population-size settings. It continues to use
`DATASET_MODE`, the dataset's paths and generator parameters, `RHO`, `BETA`,
the padding settings, `RANDOM_SEED`, and the existing multi-dataset settings.
For binary data, the existing `private_synopsis_plot_options` and
`synthetic_dataset_plot_options` select the comparison families and their
mechanisms. Categorical data uses the three existing categorical mechanisms.

Each dataset is loaded or generated once at the largest requested horizon.
Demo populations are generated at the largest requested size. Fixed data is
sampled reproducibly without replacement, and smaller populations use nested
subsets of the same selected users. Every horizon uses a time prefix of that
master panel. The categorical alphabet is resolved once for the complete
master collection so that missing categories in smaller slices do not change
the encoding. An undersized source produces a clear error rather than silently
changing the requested population or horizon.

At every `(n, k, T)`, each selected mechanism is run from scratch using its
actual horizon and the same configured total `RHO`. Mechanism randomness is
reproducible and indexed by the parameter values, dataset, trial, and mechanism.
Adding or reordering sweep points therefore does not change the randomness at
existing points. Both binary Bun estimators share one underlying mechanism run.

Only query length `ell = k` is evaluated. For a single dataset the plotted
statistic is

$$
\operatorname{avg}_{\mathrm{trials}}
\left[\max_{k\le t\le T}\max_{s,\,|s|=k}\frac1n|e_{r,s}^{t}|\right].
$$

For each trial, this takes the largest normalized absolute error among all
length-`k` patterns and all release times from `k` through `T`; the plotted
point averages those trial maxima. Only trials in which that mechanism
completed contribute to the average. A failure does not contribute a zero.
In multi-dataset mode, the maximum is computed separately on each dataset,
then averaged across datasets within the trial before averaging trials. A
logical trial contributes only if the mechanism completes on every dataset.
Failures remain recorded in the CSV files without special plot annotations.

All denominators are the original input population `n`, including the
padding-included Bun estimator. `RAW_BASELINE_ESTIMAND` remains a setting for
the old experiments; T-scaling always uses normalized count error. The
padding-subtracted Bun curve, when selected, uses its existing potentially
negative count estimator. T-scaling also saves the maximum-over-time L1
error for length-k patterns from the same releases. It does not evaluate
other query lengths or save average-over-time statistics.

Each `(n, k)` and comparison family gets a separate figure under
`outputs/<dataset>/T_scaling/<run>/`, where `<run>` records `k`, the complete
horizon grid, and `n`; for example,
`k=8_T=50-540_step=10_n=2000`. Multi-dataset runs insert `multi_dataset/`
before `T_scaling/`. `T_SCALING_OUTPUT_DIR` can override that base directory.
Synthetic-data figures use `L_inf/`, and an enabled private-synopsis comparison
uses `L_inf_private_synopsis/`. No empty plot-family directories are created.
Each figure is saved after the first completed horizon and updated after every
later horizon. It shows the completed horizon values, so a partial sweep also
has images. Updates replace the PNG only after the new image has been written.

The title is **Error across horizons**, followed by the aggregation formula
above. The y-axis is **Normalized error**, and the footer gives the run's
parameters in the same style as the other experiments. Legend names and colors
match the existing plots. The x-axis is always linear;
`T_SCALING_Y_SCALE` controls only the y-axis (`"linear"` or `"log"`). Curves show
the across-trial means with point markers, without shaded bands or theoretical
reference curves. Individual trial values remain in the CSV outputs. A horizon
with no completed trials has no numeric mean and remains a gap.

Each parameter run has its own configuration JSON recording the grids,
alphabet, privacy settings, seed, dataset source settings, padding settings,
and estimator definition. When `SAVE_CSV_RESULTS = True`, compact trial
results, summaries, and mechanism tracking are saved incrementally in that
run's `csv/` folder. When the dataset adapter requests snapshots, the run's
`datasets/` folder stores its selected users through the largest horizon.
These files preserve completed work if a later point fails; automatic
resumption of an interrupted run is not implemented.

After validating and loading a run's input, managed outputs from an earlier
run with the same parameters are archived together under that run's
`previous_runs/` directory. Different parameter runs and unrelated files are
preserved.

There is no preliminary trial stage. `T_SCALING_N_TRIALS` is the number of
repetitions at every point. Configurations run sequentially, and completed
points retain only compact results. The algorithms still use their existing
per-run arrays, so large windows can consume substantial memory and runtime.

Choose compatible grids when changing datasets. The current SIPP adapter
supports at most 12 time steps, so the default horizon list cannot be used with
SIPP. Matrix and London sources must contain enough eligible users and time
steps. For categorical data, the binary reductions use internal window
`ceil(log2(d)) * k`; the direct extension has `d**k` bins. With four categories
and `k=16`, a single native `int64` histogram row already requires 32 GiB,
before the time history or padded synthetic rows. Use smaller categorical
windows for such alphabets.

## Datasets

Seven input modes are built in: four binary modes and three categorical modes.
Additional sources can be supplied by a small translation adapter without
changing `main.py`, the mechanisms, or metrics.

### Generated demo data

```python
DATASET_MODE = "demo"
HORIZON = 20
```

This creates a reproducible binary Markov panel. Its size and transition
probabilities are configured through `DEMO_N_USERS`, `HORIZON`, and the
remaining `DEMO_*` transition-probability settings. Demo horizons are not
limited to 12; that limit applies only to the 2021 SIPP data.

The exact panel used by the run is saved as
`outputs/demo/<run>/datasets/dataset_1.csv`. In multi-dataset mode, the directory
contains one users-by-time binary matrix per panel, named `dataset_1.csv`
through `dataset_<N_DATASETS>.csv`. At the next valid demo run, all prior
managed `dataset_*.csv` files in this shared directory are deleted before the
new collection is written, including when switching between single- and
multi-dataset mode. Other files in the directory are preserved.

To average every logical trial over independent panels from this distribution,
use:

```python
DATASET_MODE = "demo"
MULTI_DATASET_MODE = True
N_DATASETS = 5
N_TRIALS = 50
```

The `N_DATASETS` panels are generated once and reused across all `N_TRIALS`
algorithm trials. Each dataset-level error metric is computed separately, then
the `N_DATASETS` metric values are averaged into one trial value. Multi-dataset
mode is rejected for loaders that do not declare support for independent
draws. Both built-in demo loaders support independent draws. The built-in SIPP,
London smart-meter, ASSISTments, matrix, and categorical-matrix loaders are fixed-file
loaders; a custom bootstrap or resampling adapter can enable multi-dataset mode
explicitly.

### Generated categorical demo data

```python
DATASET_MODE = "categorical_demo"
CATEGORICAL_DEMO_N_USERS = 2000
CATEGORICAL_ALPHABET_SIZE = 4
CATEGORICAL_DEMO_STAY_PROBABILITY = 0.90
HORIZON = 20
K = 3
```

This creates a reproducible categorical Markov panel with integer alphabet
`0, ..., CATEGORICAL_ALPHABET_SIZE - 1`. Every user's initial category is
uniform over that alphabet. At each later time it remains unchanged with
probability `CATEGORICAL_DEMO_STAY_PROBABILITY`; otherwise it changes uniformly
to a different category. The alphabet must contain at least two categories,
and the stay probability must lie in `[0, 1]`.

`HORIZON` and `MAX_USERS` have the same meanings as in binary modes. The exact
generated panels are saved under `outputs/categorical_demo/<run>/datasets/`, and
`MULTI_DATASET_MODE = True` requests `N_DATASETS` independent panels that are
then averaged within each logical trial.

### 2021 SIPP data

```python
DATASET_MODE = "sipp"
AUTO_DOWNLOAD_SIPP = True
```

The loader downloads the public 2021 Survey of Income and Program Participation
(SIPP) archive from the US Census Bureau when it is absent. It follows the Bun
et al. preprocessing described in the code:

- one reference-person trajectory per `(SSUID, SHHADID)` household;
- the leading `HORIZON` monthly observations (at most twelve);
- poverty indicator `THINCPOVT2 < 1`; and
- removal of households with a missing selected month.

`ERELRPE` identifies the household reference person. For reduced extracts that
omit that column, the loader deterministically uses the lowest `PNUM` in each
household. The public archive may change, so the loader warns when the processed
household count differs from the 23,374 households reported in the paper.

The configured SIPP comparison uses all twelve months and an eleven-month
rolling window. This leaves releases at months 11 and 12 and tests whether a
mechanism designed for long histories can also answer operationally important
current-month and two-month poverty queries. On the current public archive,
Algorithm 1 has a clear empirical advantage at length 1 and is approximately
tied at length 2. The twelve-month panel is not long enough to exhibit a broad
advantage at lengths 3 and above; those results should not be hidden or
described as an across-the-board SIPP improvement.

### London smart-meter data

Download the **SmartMeter Energy Consumption Data in London Households** from
the [London Datastore dataset page](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d).
Extract the archive and place the desired CSV partition files in
`data/london_smartmeter/` inside the repository. With the default configuration,
files such as `LCL-June2015v2_99.csv` are selected by:

```python
DATASET_MODE = "london_smartmeter_binary"
LONDON_SMARTMETER_DATA_DIR = ROOT / "data" / "london_smartmeter"
LONDON_SMARTMETER_FILE_PATTERN = "LCL-June2015v2_*.csv"
```

Every matching CSV directly inside `LONDON_SMARTMETER_DATA_DIR` is combined;
subdirectories are not scanned. To use only one partition, set
`LONDON_SMARTMETER_FILE_PATTERN` to its exact filename. To use ten partitions,
place all ten in that directory and leave the wildcard pattern, or narrow the
pattern to the desired subset. The loader combines observations before testing
completeness, so a household trajectory may be split across partitions. It
does not assume that any one partition contains a complete trajectory. Exact
duplicate observations are collapsed after combining the files; conflicting
values for the same household and timestamp exclude that household.

The loader inspects the source headers to identify the household, tariff,
timestamp, and half-hourly energy fields instead of requiring one exact header
format. It constructs the binary panel as follows, without aggregating readings
by day:

1. Keep the configured tariff group, `Std` by default.
2. Interpret each timestamp as the end of the preceding half-hour. The 48
   slots associated with a calendar day therefore run from 00:30 on that day
   through 00:00 on the following day, in that order.
3. Convert each energy reading to a numeric value. A household is retained only
   if every expected half-hour slot in the calibration period and the selected
   evaluation prefix has one finite reading. Missing or nonnumeric readings
   are not imputed.
4. For household $i$, compute $b_i$, the median of all its half-hour readings
   in the fixed calibration period. For every evaluation half-hour $t$, set

   $$
   x_i^t=\mathbf 1\{\text{half-hour consumption}_{i,t}>b_i\}.
   $$

   The comparison is strictly greater than: consumption equal to the median is
   encoded as 0.

The default inclusive periods are January 1--31, 2013 for calibration and
February 1--March 2, 2013 for evaluation. They contain 1,488 calibration
half-hours and produce a users-by-half-hours matrix with 1,440 evaluation
columns. `HORIZON = 100`, for example, uses the first 100 evaluation readings,
which is 50 hours. `HORIZON = None` uses all 1,440 columns.

The categorical London mode uses exactly the same files, tariff filtering,
complete-case households, half-hour ordering, and calibration/evaluation
periods:

```python
DATASET_MODE = "london_smartmeter_categorical"
LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE = 4
K = 3  # Keep the encoded Bun domain tractable while validating a setup.
TIME_VARIABILITY_ELL_VALUES = None
COMBINED_TIME_VARIABILITY_ELL_VALUES = None
EVALUATE_PATTERN_ERROR_DISTRIBUTION = True
PATTERN_ERROR_DISTRIBUTION_ELL_VALUES = None  # Use quarter-K, half-K, and K.
```

For alphabet size $d$, all of a household's calibration half-hour readings
define quantile thresholds at $1/d,\ldots,(d-1)/d$. Each evaluation half-hour
reading is categorized independently by the number of thresholds it strictly
exceeds, giving the authoritative ordered alphabet `(0, ..., d - 1)`. Equality
stays in the lower bin. Consequently, setting $d=2$ reproduces the binary
strict-above-median matrix exactly; the default $d=4$ gives household-relative
low-to-high consumption quartiles. Repeated calibration values can make some
quantile thresholds equal and leave a declared category empty; that is valid.

For London data, `HORIZON`, `K`, and every queried `ell` are measured in
half-hour steps. Categorical truth histograms contain $d^\ell$ bins, and the
binary reduction expands both `HORIZON` and `K` by $\lceil\log_2 d\rceil$.
Keep categorical `K` small; with $d=4$, `K=3` has 64 categorical patterns,
whereas `K=16` would require more than four billion bins per time step.

Run the preprocessing and validation pass independently with:

```bash
python london_smartmeter.py --data-dir data/london_smartmeter
```

This reads all matching files, builds the matrix in memory, and reports the
number of distinct households in the files, the retained household count, the
minimum and maximum source timestamps, and the fraction of ones. It does not
create a processed-data cache. The command accepts the same choices as the
configuration; for example:

```bash
python london_smartmeter.py --data-dir path/to/partitions \
  --file-pattern "LCL-June2015v2_*.csv" \
  --calibration-start 2013-01-01 --calibration-end 2013-01-31 \
  --evaluation-start 2013-02-01 --evaluation-end 2013-03-02 \
  --horizon 100 --tariff Std --chunk-rows 250000
```

After validation, run Algorithm 1 and the Bun et al. baseline through the same
experiment and plotting code used for every binary dataset:

```bash
python main.py
```

Change `LONDON_SMARTMETER_DATA_DIR`, `LONDON_SMARTMETER_FILE_PATTERN`, the
period, tariff, and chunk-size settings listed below, `HORIZON`, and the
ordinary experiment settings in `config.py` as needed. Common dataset
postprocessing uses the leading `HORIZON` half-hours from the configured
evaluation period. The London translator checks completeness over the full
calibration period and only that selected evaluation prefix, so a missing
unused later reading does not exclude a household. Consequently, changing
`HORIZON` can also change the retained complete-case cohort. To use more than
the default 1,440 half-hours, extend
`LONDON_SMARTMETER_EVALUATION_END` within the timestamps covered by the raw
partitions.

### ASSISTments 2009–10 Skill Builder data

Use the [corrected, collapsed CSV](https://drive.google.com/file/d/1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE/view)
linked from the [official dataset page](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010).
The older release has known duplicate records. Keep the downloaded file at
`data/assistments_2009_2010/skill_builder_data_corrected_collapsed.csv`.
The raw directory is ignored by Git; preprocessing never modifies the input.

```python
DATASET_MODE = "assistments_2009_2010_binary"
DATASET_LOADER = None
ASSISTMENTS_PATH = (
    ROOT / "data" / "assistments_2009_2010"
    / "skill_builder_data_corrected_collapsed.csv"
)
ASSISTMENTS_ORIGINAL_ONLY = True
HORIZON = 50
K = 3
N_TRIALS = 5
RUN_T_SCALING = False
MULTI_DATASET_MODE = False
MAX_USERS = None
```

Each row is one student (`user_id`). Main problems (`original=1`) are retained
by default; set `ASSISTMENTS_ORIGINAL_ONLY=False` to include scaffolding.
Interactions are sorted by numeric `order_id` within each student. A student
must have at least `HORIZON` eligible interactions, and contributes exactly
their first `HORIZON` outcomes. Short histories are excluded, never padded or
imputed. `HORIZON` must be an explicit positive integer; `None` is rejected.
Skill fields are ignored, including missing skill labels.

The outcome `correct=1` means correct on the first attempt; `0` includes
incorrect responses or requesting help. Column `t` is the student's `t`-th
eligible interaction, not a calendar date or a shared problem/skill.
The supplied outcomes are preserved without deriving new labels. Required
identifiers and binary outcomes are validated strictly. Repeated event IDs
with matching required fields count once; conflicting events fail clearly.
Different event IDs for the same student/problem remain separate interactions.
The reader tries UTF-8 first and falls back to Windows-1252 for the original
download's non-UTF-8 text fields.

Audit the source and optionally validate a selected panel:

```bash
python assistments_2009.py --horizon 50 \
  --report outputs/assistments_2009_2010_binary/preprocessing_report.json
```

The report records source checksum, preprocessing policy, exclusions, history
lengths, and retained students at candidate horizons. It is a local data audit,
not a private mechanism release. The loader returns only the binary matrix to
the existing mechanisms; student IDs and skill fields are not matrix columns.

For the supplied corrected CSV, there are 346,860 records and 4,217 students,
with no repeated `order_id` values. Main-problem filtering retains 275,458
interactions. The measured horizon/retention tradeoff is:

| Horizon `T` | Students with at least `T` main-problem interactions |
|---|---:|
| 1 | 4,217 |
| 20 | 2,112 |
| 50 | 1,109 |
| 100 | 688 |
| 200 | 322 |
| 300 | 225 |
| 500 | 136 |
| 750 | 17 |
| 973 | 1 |

The mathematical range for a nonempty panel is `1 <= T <= 973`, with
`K <= T` also required. For a requested population `n`, the maximum horizon
is the `n`-th largest eligible history length: for example, `n=1000` allows
`T<=60`, `n=946` allows `T<=65`, `n=500` allows `T<=138`, and `n=100` allows
`T<=548`. These figures describe this file and preprocessing policy; rerun the
audit after changing either. Including scaffolding instead gives a maximum
of 1,383 interactions, but changes the unit of an interaction.

T-scaling loads the panel once at the largest requested horizon and reuses
prefixes of the same selected students at every smaller horizon. For ASSISTments,
`T_SCALING_N_VALUES=[100]` fits a `T=50,100,...,500` grid. Fixed
runs with different `HORIZON` values can retain different cohorts; use the
T-scaling runner for comparisons that require a fixed cohort. Increasing the
horizon selects students with longer recorded histories, so report retention
alongside results. One row per student matches the existing fixed-panel,
replace-one privacy unit; cohort selection and raw diagnostic reports are not
automatically covered by the mechanisms' privacy accounting.

### SEC insider transactions, 2025

Download all four **2025** ZIP files from the
[SEC Insider Transactions Data Sets page](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets).
Keep the original archives together; the loader reads their TSV tables directly:

```text
data/sec_insider_transactions_2025/
    2025q1_form345.zip
    2025q2_form345.zip
    2025q3_form345.zip
    2025q4_form345.zip
```

All four quarters are required. The raw data directory is ignored by Git and
the loader does not modify the archives. No new dependencies are needed.

```python
DATASET_MODE = "sec_insider_2025_binary"
DATASET_LOADER = None
SEC_INSIDER_DATA_DIR = ROOT / "data" / "sec_insider_transactions_2025"
SEC_INSIDER_YEAR = 2025
MAX_USERS = 200
HORIZON = 50
K = 4
RUN_T_SCALING = False
MULTI_DATASET_MODE = False
```

Each row represents one reporting owner (`RPTOWNERCIK`), which can be a person
or an organization. The same owner stays in one row across issuers. Join
`SUBMISSION`, `REPORTINGOWNER`, and `NONDERIV_TRANS` by `ACCESSION_NUMBER`.
Keep original Form 4 filings (`DOCUMENT_TYPE=4`) with one distinct reporting
owner. Exclude amendments (`4/A`), other forms, joint filings, derivative
transactions, and holdings. In `NONDERIV_TRANS`, purchase code `P` becomes
`1`, sale code `S` becomes `0`, and other transaction codes are excluded.
These codes include open-market and private purchases/sales; they do not cover
every acquisition or disposal. See the [SEC table definitions](https://www.sec.gov/files/insider_transactions_readme.pdf)
and [Form 4 transaction codes](https://www.sec.gov/files/form4.pdf).

One time step is one retained reported transaction line. Sort within each owner
by transaction date, then filing date, accession number, and numeric transaction
key. The last three fields give repeatable ordering for same-day records;
they do not establish actual intraday order. Distinct transaction lines remain
separate even if their dates and codes match. Repeated primary keys with equal
required fields count once; conflicting records raise an error.

The year selects **filing releases**, not a transaction-date interval. Earlier
reported transactions remain in the sequences. Dates are kept as filed, without
repairing apparent typos, and invalid calendar dates raise an error. The supplied
archives contain one reported date `25-JUL-0025`; the audit flags it among dates
before 2000. Its owner has four retained records and does not enter the default
`T=50` panel. Excluding amendments means these are sequences from original
filings, not histories reconciled against later corrections.

An owner needs at least `HORIZON` retained records and contributes the first
`HORIZON`. Short histories are excluded without padding or imputation. A `0`
means a sale, never a day without a transaction. `MAX_USERS` then caps the owner
count by reproducible sampling without replacement; `None` retains all eligible
owners. For a nonempty panel, require `1 <= K <= HORIZON`.

The supplied four archives contain 94,662 eligible records across 16,536 owners:
18,264 purchases and 76,398 sales. History lengths support these choices:

| Horizon `T` | Eligible reporting owners |
|---|---:|
| 1 | 16,536 |
| 16 | 917 |
| 20 | 693 |
| 26 | 508 |
| 50 | 212 |
| 84 | 102 |
| 100 | 80 |
| 200 | 26 |
| 500 | 5 |
| 2,013 | 1 |

The config records `(n=500, T=26)`, `(n=200, T=50)` (active), and
`(n=100, T=84)` presets. The maximum horizon for a population of 500, 200, or
100 owners is 26, 51, or 84, respectively. The overall maximum is 2,013, with
only one owner remaining. These counts depend on the supplied archives and
filters. Longer horizons select owners who report more transactions. Of the
212 owners eligible at `T=50`, the first 50 records are all sales for 179,
all purchases for 23, and mixed for 10. The audit records this imbalance;
owners are not filtered by their purchase/sale pattern.

Audit the archives and validate a panel before running experiments:

```bash
python sec_insider.py --horizon 50 \
  --report outputs/sec_insider_2025_binary/preprocessing_report.json
python main.py
```

The report records source checksums, filters, exclusions, date ranges, same-day
ties, and retention at candidate horizons. The CLI panel contains all owners
eligible at the requested horizon; `main.py` also applies `MAX_USERS`. Raw audit
statistics are local diagnostics, not private releases. The mechanisms receive
only the binary matrix and use the reporting owner's complete row as the
privacy unit on the selected fixed panel.

T-scaling uses prefixes of the same cohort selected at the largest requested
horizon. Its defaults `[10, 20, 30, 40, 50]` and population `[200]` fit these
archives. Each T-scaling configuration records the source hashes and filtering
policy. Separate fixed runs at different horizons may select different owners.

### Preprocessed binary matrix

```python
DATASET_MODE = "matrix"
DATASET_PATH = ROOT / "my_binary_panel.npy"
```

Accepted formats are `.npy`, `.npz`, `.csv`, `.txt`, and `.tsv`. The matrix
must be nonempty, binary, and shaped as users by time steps.

`matrix` mode does not preprocess the raw Census SIPP person-month file. In
particular, `DATASET_MODE = "matrix"` cannot be paired with `pu2021.csv`; use
`DATASET_MODE = "sipp"` for that file. Matrix mode expects an already
materialized array with one user per row and one time step per column.

### Preprocessed categorical matrix

```python
DATASET_MODE = "categorical_matrix"
DATASET_PATH = ROOT / "my_categorical_panel.csv"
CATEGORICAL_ALPHABET = None
```

This mode accepts the same `.npy`, `.npz`, `.csv`, `.txt`, and `.tsv` formats as
binary matrix mode. The file must contain a nonempty users-by-time matrix. With
`CATEGORICAL_ALPHABET = None`, the loader infers an ordered alphabet in stable
first-seen order from the panel remaining after `HORIZON` and `MAX_USERS` are
applied. Text formats preserve every nonempty cell literally as a string,
including labels such as `NA` and `001`; use a string-valued explicit alphabet
with those formats. NumPy files retain their numeric or Unicode dtype.
Object-dtype NumPy arrays are intentionally not unpickled; save string labels
as a Unicode array or use a text format instead. Alternatively, provide an
explicit ordered sequence, for example
`("unemployed", "part_time", "full_time")`.
An explicit alphabet fixes the encoding order, may include unobserved
categories, and causes values outside that alphabet to be rejected.

`CATEGORICAL_ALPHABET_SIZE` controls only `categorical_demo`; it is not used to
infer a matrix alphabet. Common post-processing applies `HORIZON` first and a
reproducible `MAX_USERS` subsample second. Like binary matrix mode,
`categorical_matrix` represents one fixed file and therefore does not support
built-in multi-dataset draws.

### Custom dataset translation layer

Every translation returns a nonempty NumPy matrix shaped as users by time
steps. `DatasetLoaderSpec.data_kind` determines whether the shared wrapper
validates a binary or categorical domain. To add a raw binary source, translate
it in a separate module:

```python
# my_dataset.py
import numpy as np

from data_loader import DatasetLoaderSpec


def translate(*, seed: int, horizon: int | None) -> np.ndarray:
    # Read and transform the source here. `seed` is available for reproducible
    # sampling; `horizon` may be used to avoid loading unnecessary periods.
    panel = ...
    return np.asarray(panel)


LOADER = DatasetLoaderSpec(
    load=translate,
    data_kind="binary",
    supports_independent_draws=False,
    snapshot_loaded_data=False,
)
```

Then select it in `config.py`:

```python
from my_dataset import LOADER

DATASET_MODE = "my_dataset"  # Stable output-directory identifier.
DATASET_LOADER = LOADER
```

For a future categorical source, including a SIPP-like source with any mode
name, declare the data kind and its ordered alphabet in the adapter rather than
teaching `main.py` about that name:

```python
# my_categorical_dataset.py
import numpy as np

from data_loader import DatasetLoaderSpec


ALPHABET = ("category_a", "category_b", "category_c")


def translate(*, seed: int, horizon: int | None) -> np.ndarray:
    panel = ...
    return np.asarray(panel)


LOADER = DatasetLoaderSpec(
    load=translate,
    data_kind="categorical",
    alphabet=ALPHABET,
    supports_independent_draws=False,
    snapshot_loaded_data=False,
)
```

Select it using any stable identifier, for example
`DATASET_MODE = "my_categorical_dataset"`, and assign `DATASET_LOADER = LOADER`.
The `data_kind="categorical"` metadata—not a prefix or hard-coded dataset
name—routes it through the categorical algorithm and metrics.

`DATASET_MODE` is normalized to lowercase and must be a single safe path
component containing letters, numbers, underscores, or hyphens.

The shared loader wrapper validates shape and values against the declared
domain, applies `HORIZON`, and performs the reproducible `MAX_USERS` subsample
using a random stream separated from source generation. Binary matrices are
converted to `uint8`; categorical values retain their category labels. Set
`supports_independent_draws=True` only when repeated seeds produce genuinely
independent panels with the same shape. Set `snapshot_loaded_data=True` to save
the translated panels under `outputs/<DATASET_MODE>/<run>/datasets/`. A bare
translation callable is also accepted and remains a binary loader with both
capability flags set to `False`; use `DatasetLoaderSpec` for categorical data
or to enable either capability.

## Important configuration

| Setting | Meaning |
|---|---|
| `DATASET_MODE` | Built-in loader name (`demo`, `matrix`, `sipp`, `london_smartmeter_binary`, `london_smartmeter_categorical`, `assistments_2009_2010_binary`, `sec_insider_2025_binary`, `categorical_demo`, or `categorical_matrix`), or the stable output identifier for a custom loader |
| `ASSISTMENTS_PATH` | Corrected, collapsed 2009–10 Skill Builder CSV |
| `ASSISTMENTS_ORIGINAL_ONLY` | Keep main problems before applying the per-student horizon requirement; default `True` |
| `SEC_INSIDER_DATA_DIR` | Directory containing all four quarterly Form 3/4/5 ZIPs for the chosen filing year |
| `SEC_INSIDER_YEAR` | Year in the quarterly archive filenames; default 2025, not a transaction-date filter |
| `MAX_USERS` | Reproducible population cap after horizon filtering; `None` keeps all eligible rows |
| `DATASET_LOADER` | `None` selects a built-in loader; otherwise provide a translation callable or `DatasetLoaderSpec` with domain metadata |
| `LONDON_SMARTMETER_DATA_DIR` | Directory containing the London partition CSVs; defaults to `ROOT / "data" / "london_smartmeter"`; matching is nonrecursive |
| `LONDON_SMARTMETER_FILE_PATTERN` | Filename or glob for the partition CSVs to combine, such as `LCL-June2015v2_*.csv` |
| `LONDON_SMARTMETER_CALIBRATION_START` | First calibration day, inclusive |
| `LONDON_SMARTMETER_CALIBRATION_END` | Last calibration day, inclusive |
| `LONDON_SMARTMETER_EVALUATION_START` | First evaluation day, inclusive |
| `LONDON_SMARTMETER_EVALUATION_END` | Last evaluation day, inclusive |
| `LONDON_SMARTMETER_TARIFF` | Tariff group retained by the London loader; the initial experiment uses `Std` |
| `LONDON_SMARTMETER_CHUNK_ROWS` | Number of raw London CSV rows read per chunk |
| `LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE` | Ordered category count for household-relative quantiles over calibration half-hours; default 4, and 2 exactly matches the binary preprocessing |
| `CATEGORICAL_DEMO_N_USERS` | Population generated by `categorical_demo` |
| `CATEGORICAL_ALPHABET_SIZE` | Number of integer categories generated by `categorical_demo`; require at least 2 |
| `CATEGORICAL_DEMO_STAY_PROBABILITY` | Probability that a categorical-demo user retains its preceding category; a change is uniform over the other categories |
| `CATEGORICAL_ALPHABET` | Optional ordered alphabet for `categorical_matrix`; `None` infers stable first-seen order from the postprocessed panel |
| `EXPERIMENT_MODE` | `fixed_k` for the query-length experiment, `k_sweep` for a fresh run at every configured $k$, or `t_scaling` for the horizon/population/window grid |
| `RUN_T_SCALING` | `True` runs only T scaling; `False` uses `EXPERIMENT_MODE` |
| `T_SCALING_T_VALUES` | Editable horizon list; current `[10, 20, 30, 40, 50]` |
| `T_SCALING_K_VALUES` | Editable window list for T scaling; current `[2, 3]` |
| `T_SCALING_N_VALUES` | Editable population list for T scaling; current `[200]` fits SEC at the largest configured horizon |
| `T_SCALING_N_TRIALS` | Repetitions per T-scaling configuration; current 10 |
| `T_SCALING_OUTPUT_DIR` | T-scaling base directory; default `outputs/<dataset>/T_scaling` (inside `multi_dataset/` when enabled) |
| `T_SCALING_Y_SCALE` | `linear` (default) or `log`; the horizon x-axis stays linear |
| `HORIZON` | Original data time steps to generate/use; SEC counts retained P/S records per owner, ASSISTments counts eligible interactions per student, one London step is 30 minutes (48 steps/day), SIPP is limited to 12, and matrix/demo modes use their native column units |
| `K` | Maximum suffix length in original data steps (30-minute steps for London); also the Bun et al. window size for binary `fixed_k` runs |
| `K_SWEEP_VALUES` | Window lengths for `k_sweep`; `None` selects up to ten values near the $\log_2 n$ boundary (scaled by categorical bit width), or provide values in $1,\ldots,T$ |
| `ELL_VALUES` | Fixed-mode query lengths to evaluate; `None` means all $1,\ldots,k$ |
| `RHO` | Total zCDP privacy budget |
| `BETA` | Failure probability used in the padding bound |
| `DELTA` | Used only to report the equivalent $(\epsilon,\delta)$-DP value |
| `N_TRIALS` | Independent repetitions |
| `MULTI_DATASET_MODE` | `False` uses one fixed dataset; `True` averages each trial over independent panels from a capable loader |
| `N_DATASETS` | Number of panels averaged inside each trial when multi-dataset mode is enabled |
| `PADDING_RULE` | `corrected`, `bun-original`, or `fixed`; used by the direct binary Bun baseline, the categorical Bun reduction at transformed $K=bk$, $H=bT$, and the experimental direct categorical extension over $d^K$ native cells |
| `RAW_BASELINE_ESTIMAND` | `normalized-count` for the shared denominator or `paper-proportion` for Bun et al.'s $p/n^*$ metric; pattern-error distributions and T-scaling always use the original-$n$ count error |
| `private_synopsis_plot_options` | Ordered algorithms for binary private-synopsis figures: `bun_et_al_debiased` (Bun fixed-window private synopsis (potentially negative)), `algorithm_1_ours`, and/or `our_private_synopsis` (Sparse private synopsis (ours)) |
| `synthetic_dataset_plot_options` | Ordered algorithms for binary synthetic-dataset figures: `bun_et_al_padding_included`, `bun_et_al_debiased` (Bun fixed-window private synopsis (potentially negative)), and/or `algorithm_1_ours`; the padding-included estimator follows `RAW_BASELINE_ESTIMAND` |
| `MAX_USERS` | Optional reproducible user subsample |
| `EVALUATE_AVERAGE_TRIALS_REST_MAX` | Enable average over trials after maximizing over times and strings |
| `EVALUATE_TRIAL_VARIABILITY` | Enable strip and violin plots for both per-trial error statistics described below |
| `PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE` | Vertical scale for private synopsis figures; `False` is linear and `True` is log |
| `PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE` | Vertical scale for private synthetic dataset figures; `False` is linear and `True` is log |
| `CATEGORICAL_PLOTS_USE_LOG_SCALE` | Vertical scale for categorical mechanism figures; `False` is linear and `True` is log |
| `EVALUATE_TIME_VARIABILITY` | Enable time-indexed violin plots of worst-string error across trials |
| `TIME_VARIABILITY_ELL_VALUES` | Lengths for time-indexed violins; `None` selects the available lengths nearest $k/4$ and $k/2$, plus $k$ |
| `COMBINED_TIME_VARIABILITY_ELL_VALUES` | Two lengths compared by across-trial mean curves in an additional single-axis time figure; `None` chooses approximately $k/2$ and $k$ |
| `COMBINED_TIME_Y_SCALE` | Scale used only by the combined mean-curve figure: `linear` or `log` (default); log mode uses tight data-driven limits and decimal $1$-$2$-$5$ ticks |
| `EVALUATE_PATTERN_ERROR_DISTRIBUTION` | Enable fixed-mode histograms of absolute per-pattern error |
| `PATTERN_ERROR_DISTRIBUTION_ELL_VALUES` | Histogram lengths; `None` chooses distinct available lengths closest to $K/4$ and $K/2$, plus $K$; $\ell=1$ is used only when $K=1$. An explicit list creates one figure per length |
| `PATTERN_ERROR_DISTRIBUTION_BINS` | Positive number of equal-width error intervals; defaults to 100. Edges and limits are selected separately for each comparison and $\ell$, shared by the mechanisms in that figure, and rounded upward to a two-significant-digit upper bound |

For binary runs, list order determines legend order. An empty list disables
that figure family, but at least one of the two algorithm lists must be
nonempty. Categorical runs ignore both binary algorithm lists and always plot
the categorical Algorithm 1 reduction, Bun binary reduction, and direct Bun
categorical extension using
`CATEGORICAL_PLOTS_USE_LOG_SCALE`. Unknown
entries and duplicates are rejected before data is loaded. When
`our_private_synopsis` is selected, mechanisms that support every configured
length retain all of those lengths. The green Sparse private synopsis (ours)
series has points only at its processed lengths—powers of two and, when needed,
the final non-power-of-two length $k$—and its line connects those points across
the intervening x-axis values. These two lists affect figures only; all three
mechanisms are still run and exported to the CSV outputs in `fixed_k` mode.
In `k_sweep` mode, the deduplicated union of the two lists determines which
mechanisms run, and each figure family still displays only its own configured
list.

Linear is the default scale in the y-axis label. When a
pair's scale switch is `True`, the label states that the scale is logarithmic;
symmetric-log is used and identified if the plotted errors include zero.


## Outputs

Running `main.py` produces:

Every experiment uses a folder named from its actual window length(s),
horizon(s), and population. For example, a fixed run with `k=8`, `T=30`, and
`n=2000` writes:

```text
outputs/categorical_demo/k=8_T=30_n=2000/
    L_inf/
    L_1/
    L_inf_private_synopsis/  # Only when this comparison is plotted.
    L_1_private_synopsis/    # Only when this comparison is plotted.
    csv/                    # When CSV saving is enabled.
    datasets/               # When the loader requests snapshots.
```

`L_inf/` and `L_1/` contain private synthetic-data comparisons, using the
worst-pattern and sum-over-pattern error respectively. Private-synopsis
comparisons use their corresponding `*_private_synopsis/` folders. All figure
folders are created only when a plot is saved. Categorical runs use the
synthetic-data folders and the `categorical_private_synthetic_data` filename
suffix, with the three existing categorical mechanisms.

A k sweep uses its selected window values in the run name, for example
`outputs/demo/k=4,8,16_T=200_n=2000/`. A T sweep lives under
`outputs/<dataset>/T_scaling/`, with one parameter folder per `(n,k)` and its
horizon grid. Short grids are written explicitly; longer equally spaced grids
use `first-last_step=step`. Multi-dataset runs insert `multi_dataset/` after
the dataset name. Actual loaded population and horizon determine the run name,
so loader truncation or subsampling is reflected in the saved paths.

Every figure footer reports the experiment's parameters, including the number
of datasets averaged per trial when applicable. At the start of a valid fixed
or k-sweep run, managed `error_*.png` files in that parameter run's four figure
folders are removed, and folders that become empty are removed. This prevents
obsolete plots when a comparison or query length is disabled. Managed CSV
tables in the current run's `csv/` folder are also removed before computation,
including when `SAVE_CSV_RESULTS = False`. A disabled metric or interrupted
rerun therefore cannot leave an old table alongside the new results. Other
parameter runs, historical result folders, and unrelated files (including
custom CSVs) are preserved. Dataset snapshots, when enabled by the loader,
replace only the current run's `datasets/dataset_*.csv` files.

For binary runs, each error metric produces up to two comparison figures.
In the filenames below, `<figure-folder>` is `L_inf_private_synopsis` or
`L_inf`, and `<comparison>` is respectively `ours_vs_private_synopsis` or
`ours_vs_private_synthetic_data`. Each figure contains the algorithms selected
in that family's configuration list. Categorical runs substitute their
categorical filename suffix and three mechanisms.
For fixed-mode plots, the title gives the aggregation formula and the y-axis
gives a short verbal description. The worst-case length-summary title includes
its outer average over trials, while trial-level strip and violin titles retain
their per-trial formulas. The sweep title likewise shows the complete $E_k$
formula, including its average over trials.

Each k-sweep parameter folder contains these sweep-specific outputs:

| File | Contents |
|---|---|
| `<figure-folder>/error_average_trials_rest_max_vs_k_<comparison>.png` | $E_k$ versus $k$ for the mechanisms selected for that figure family |
| `csv/error_by_k_trials.csv` | Per-trial, per-$k$ worst-time/worst-pattern errors before averaging over trials |
| `csv/error_by_k_summary.csv` | Mean sweep error and supporting summary fields by mechanism and $k$ |
| `csv/mechanism_tracking.csv` | Per-$k$, per-dataset runtime, success status, padding, and operation counters |
| `csv/privacy_summary.csv` | Per-run privacy parameters for each mechanism and $k$; categorical reduction rows include internal $bk$ and $bT$, while the direct extension records native $k$, $T$, and $d^k$ |

The sweep filenames are separate from the fixed-mode length CSVs, and run
folders distinguish the selected parameter grids. The following files belong
to the `fixed_k` experiment:

| File | Contents |
|---|---|
| `datasets/dataset_<number>.csv` | Exact translated panel when the loader enables snapshots |
| `<figure-folder>/error_average_trials_rest_max_vs_string_length_<comparison>.png` | Mean across trials after maximizing within each trial over times and strings |
| `<figure-folder>/error_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's maximum over times and strings |
| `<figure-folder>/error_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's maximum over times and strings |
| `<figure-folder>/error_average_time_max_string_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's time-average after maximizing over strings |
| `<figure-folder>/error_average_time_max_string_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's time-average after maximizing over strings |
| `<figure-folder>/error_max_string_trial_violin_ell_<ell>_vs_time_<comparison>.png` | Across-trial violin of the worst-string error at every time for one selected string length |
| `<figure-folder>/error_average_trials_max_string_combined_vs_time_<comparison>.png` | Across-trial mean curve for every mechanism-length combination in `COMBINED_TIME_VARIABILITY_ELL_VALUES` |
| `<figure-folder>/error_pattern_distribution_ell_<ell>_<comparison>.png` | Mean number of length-$\ell$ patterns in each shared interval of worst-time normalized error, averaged over trials and datasets |
| `csv/error_by_length_trials.csv` | Per-trial statistics required by enabled length-based definitions |
| `csv/error_by_length_summary.csv` | Combined data for enabled length-based figures |
| `csv/error_trial_variability_summary.csv` | Mean, variance, standard deviation, and quantiles for both trial statistics by mechanism and length |
| `csv/error_max_string_by_time_trials.csv` | Per-trial worst-string error at each time for all individual and combined-figure lengths |
| `csv/error_pattern_distribution.csv` | Numeric interval edges, mean pattern counts, observation totals, and explicit `time_aggregation=max` metadata |
| `csv/mechanism_tracking.csv` | Per-dataset runtime, failures, whole-trial validity, padding, and operation counters |
| `csv/privacy_summary.csv` | zCDP and converted $(\epsilon,\delta)$-DP parameters; categorical reduction rows include internal $bk$ and $bT$, while the direct extension records native categorical parameters |

Following the paper, let the signed, unnormalized count error be

$$
e_{r,d,t,s}=C_{d,t,s}-p_{r,d,t,s}.
$$

Here $C$ is the true count and $p$ denotes the selected method's count
estimate. For synthetic-data methods, $p$ is the released synthetic count;
for the padding-subtracted synopsis, it is the debiased count estimate.
The dataset index $d$ is omitted in single-dataset mode. Plot formulas show
$|e|/n$ explicitly; their numeric inputs already include this division.

Equivalently, the normalized estimate $\widehat f=p/n$ depends on the
reported mode as follows, writing $p^{\mathrm{pad}}$ for Bun's padded count:

$$
\widehat f_{r,d,t,s} =
\begin{cases}
\widehat C_{r,d,t,s}/n,
  & \text{Algorithm 1},\\
\widehat C^{\mathrm{cat}}_{r,d,t,s}/n,
  & \text{any categorical mechanism},\\
\widetilde C_{r,d,t,s}/n,
  & \text{Sparse private synopsis (ours)},\\
p^{\mathrm{pad}}_{r,d,t,s}/n,
  & \text{padding-included baseline},\\
(p^{\mathrm{pad}}_{r,d,t,s}-2^{k-\ell}n_{\mathrm{pad}})/n,
  & \text{Bun fixed-window private synopsis (potentially negative)}.
\end{cases}
$$

Under the default `RAW_BASELINE_ESTIMAND = "normalized-count"`, every curve
in these figures uses the same original-population
denominator. The categorical count ranges over the $d^\ell$ native categorical
patterns in the released synthetic panel. Padding-included and
padding-subtracted estimates need
not be valid proportions, so their errors are not bounded by $1$. Selecting
`RAW_BASELINE_ESTIMAND = "paper-proportion"` instead uses
$p^{\mathrm{pad}}_{r,d,t,s}/n_{r,d}^*$ and is bounded by $1$, because it
compares two valid proportions. For comparisons containing this optional
estimator, plot formulas use a separate normalized residual $\delta$:
$\delta=e/n$ for count estimators and
$\delta=C/n-p^{\mathrm{pad}}/n^*$ for Bun's raw proportions, with $n^*$ the
synthetic population. Replace $|e|/n$ by $|\delta|$ in the definitions below
for those comparisons. Pattern-error distributions and T-scaling always
retain the original-$n$ count-error definition.

In the definitions below, let $\mathcal X=\{0,1\}$ for binary data and let
$\mathcal X$ be the ordered size-$d$ alphabet for categorical data. Let $R$
be the number of successful logical trials and let $D$ be the effective
dataset count: $D=1$ in single-dataset mode and `N_DATASETS` otherwise.

### Runtime comparisons from saved logs

Generate duration tables and horizon curves from the current tracking CSVs
without running any mechanisms:

```bash
python runtime_report.py --input-root outputs_paper_v2 --output-dir reports/runtime_v2
```

The report includes a dataset/configuration-by-algorithm table of fixed-run
durations, per-execution and summary CSVs, source provenance, and PNG/PDF
violin plots with horizon T on the x-axis and individual trial duration in
seconds on the y-axis. Violin densities use the saved trial observations;
connected lines and short bars show arithmetic means. Algorithms share
their actual T coordinates, allowing overlap. Parameters appear at the
bottom, matching the error plots, with no additional footer caption.
Each horizon plot holds the dataset, population n, window k, and saved
privacy settings fixed. Axes are linear. Counts and failures are reported;
missing or failed runs are not assigned zero duration. Archived runs are
excluded, and each binary BGNZ execution is counted once even when its
output supplies multiple error estimators.

Existing timers have different scopes: fixed binary logs measure internal
release loops, while categorical and horizon logs measure mechanism calls.
The report keeps those scopes separate. Hardware and system-load metadata
are absent from the old logs, so these are observed implementation runtimes.
See [runtime_reporting.md](runtime_reporting.md) for the aggregation rules
and timing limitations.

### Algorithm labels and violin positions

All current plot families, including horizon plots, use the shared labels in
`plot_labels.py`:

| Saved mode | Figure label |
|---|---|
| `ours` | Ours-Bin |
| `categorical` | Ours-Cat |
| `bun-raw` | BGNZ-Bin |
| `bun_blackbox_categorical` | BGNZ-Red |
| `bun_direct_categorical` | BGNZ-Dir |

Saved algorithm identifiers are unchanged, so older CSVs also receive these
labels when passed to the current plotting functions. The optional
`bun-raw-proportion` view is labeled `BGNZ-Bin (proportions)`; the additional
private-synopsis methods retain their descriptive names. All violin bodies,
mean indicators, and mean curves are centered on the actual time or pattern
length, including when distributions overlap. Strip-chart points retain
their small within-position jitter.

### $L_1$-error plots and saved results

The same fixed or k-sweep run also writes an $L_1$ mirror in the
same parameter folder. Here `<figure-folder>` is `L_1_private_synopsis` or
`L_1`, with categorical comparisons using `L_1` and their usual
`categorical_private_synthetic_data` filename suffix. These folders are
siblings of the corresponding `L_inf` folders. T-scaling saves both norms;
its default figures still display the worst-pattern error only.

For a fixed pattern length $\ell$, define the per-release $L_1$ error by

$$
L_{r,d,t,\ell}
=\frac1n\sum_{s\in\mathcal X^\ell}|e_{r,d,t,s}|.
$$

Each signed coordinate error $e=C-p$ is a count. The factor $1/n$ converts
its absolute value to the normalized count error. The $L_1$ value is the sum
of these normalized absolute errors: it is not divided by the
number of patterns $|\mathcal X|^\ell$, and it is not multiplied by $1/2$.
In particular, these figures report $L_1$ error rather than total-variation
distance.

The outer aggregations match their existing worst-pattern counterparts. The
fixed-length summary plots

$$
E^{(1)}_\ell
=\frac1R\sum_r\frac1D\sum_d\max_{k\le t\le T}
L_{r,d,t,\ell},
$$

the two trial-variability families use

$$
M^{(1)}_{r,\ell}
=\frac1D\sum_d\max_{k\le t\le T}L_{r,d,t,\ell}
$$

and

$$
A^{(1)}_{r,\ell}
=\frac1D\sum_d\frac1{T-k+1}\sum_{t=k}^{T}L_{r,d,t,\ell},
$$

and the time-indexed figures use

$$
B^{(1)}_{r,t,\ell}=\frac1D\sum_d L_{r,d,t,\ell}.
$$

The $k$-sweep applies the same definition with $\ell=k$ independently at
each sweep point. Trial selection, dataset averaging, time ranges, configured
lengths, comparison families, colors, markers, line styles, and axis-scale
settings are shared with the corresponding existing figures.

The $L_1$ mirror contains the following figures when their associated
`EVALUATE_*` settings enable them:

| Experiment | File | Contents |
|---|---|---|
| `k_sweep` | `<figure-folder>/error_average_trials_max_time_l1_vs_k_<comparison>.png` | Average-over-trials, maximum-over-time $L_1$ error versus independently run $k$ |
| `fixed_k` | `<figure-folder>/error_average_trials_max_time_l1_vs_string_length_<comparison>.png` | Average-over-trials, maximum-over-time $L_1$ error versus $\ell$ |
| `fixed_k` | `<figure-folder>/error_max_time_l1_trial_strip_vs_string_length_<comparison>.png` | Strip plot of $M^{(1)}_{r,\ell}$ |
| `fixed_k` | `<figure-folder>/error_max_time_l1_trial_violin_vs_string_length_<comparison>.png` | Violin plot of $M^{(1)}_{r,\ell}$ |
| `fixed_k` | `<figure-folder>/error_average_time_l1_trial_strip_vs_string_length_<comparison>.png` | Strip plot of $A^{(1)}_{r,\ell}$ |
| `fixed_k` | `<figure-folder>/error_average_time_l1_trial_violin_vs_string_length_<comparison>.png` | Violin plot of $A^{(1)}_{r,\ell}$ |
| `fixed_k` | `<figure-folder>/error_l1_trial_violin_ell_<ell>_vs_time_<comparison>.png` | Across-trial distribution of $B^{(1)}_{r,t,\ell}$ at each selected time |
| `fixed_k` | `<figure-folder>/error_average_trials_l1_combined_vs_time_<comparison>.png` | Across-trial mean $L_1$ curves for the configured mechanism-length combinations |

The mechanisms are not executed a second time for this mirror. Both error
families are derived from the same released histograms and the same absolute
coordinate-error matrices, so their random seeds, successful logical trials,
and privacy expenditure are identical.

Only the norm-dependent figures above are mirrored. No CSV files are written
under the `L_1` figure folders. The per-pattern error distributions are not
copied because they display individual coordinate errors rather than an
aggregation over patterns. Privacy summaries and mechanism tracking use the
shared run's `csv/` folder, and dataset snapshots use its `datasets/` folder.

With `SAVE_CSV_RESULTS = True`, the following additional files in that same
`csv/` folder retain the numeric inputs for later L1 plotting:

| Experiment | File | Saved values |
|---|---|---|
| `fixed_k` | `error_l1_by_length_trials.csv` | `max_time_l1_error` and, when evaluated, `average_time_l1_error`, for each trial, mode, and length |
| `fixed_k` | `error_l1_by_length_summary.csv` | Trial-mean worst-time L1 error in `normalized_error` |
| `fixed_k` | `error_l1_by_time_trials.csv` | `l1_error` for each trial, mode, length, and release time |
| `k_sweep` | `error_l1_by_k_trials.csv` | Per-trial `max_time_l1_error` at each independently run k |
| `k_sweep` | `error_l1_by_k_summary.csv` | Trial-mean worst-time L1 error at each k |

These files include the same normalization, estimator, dataset-count, and
experiment-parameter metadata as their Linf counterparts. Only evaluated
lengths and statistics are saved. Trial tables retain the observations
needed to reconstruct the violins and time-mean curves. A rerun removes stale
managed L1 CSVs, including when exports or those measurements are disabled.

For T-scaling, the existing `*_t_scaling_trials.csv` and
`*_t_scaling_dataset_trials.csv` now also contain `max_time_l1_error`.
The existing `*_t_scaling_summary.csv` contains `mean_l1_error` and
`std_l1_error`; these aggregate the same successful logical trials as the
Linf summary. Each per-dataset value takes the sum over length-k patterns
before the maximum over release times. Dataset averaging occurs within a
trial, then the summary averages trials. The saved configuration JSON
documents both metric definitions and their columns.

No additional mechanism runs are needed to collect these values in a new
experiment. Historical CSVs without L1 measurements cannot be backfilled
from the saved Linf maxima alone.

For the existing worst-pattern plots, every dataset-level metric is computed
before the average over $d$; this order matters for maxima and absolute
errors. Summary curves then average the $R$ logical trial values, while strip
and violin plots retain those $R$ values:

1. **Worst-case length summary**

   $$
   E_\ell=\frac1R\sum_r\frac1D\sum_d\max_{k\le t\le T}
   \max_{s\in\mathcal X^{\ell}}\frac1n|e_{r,d,t,s}|.
   $$

   The summary curve averages these per-trial worst-case values, and its plot
   formula explicitly shows that outer average over trials.

2. **Trial variability**

   $$
   M_{r,\ell}=\frac1D\sum_d\max_{k\le t\le T}
   \max_{s\in\mathcal X^{\ell}}\frac1n|e_{r,d,t,s}|
   $$

   and

   $$
   A_{r,\ell}=\frac1D\sum_d\frac1{T-k+1}\sum_{t=k}^{T}
   \max_{s\in\mathcal X^{\ell}}\frac1n|e_{r,d,t,s}|.
   $$

   The single dataset or generated collection of $D$ datasets is fixed across
   trials. A mechanism trial is successful only if it succeeds on all $D$
   datasets; an expected mechanism failure excludes that complete logical
   trial, while any other incomplete metric group raises an error. The tracking
   CSV retains each execution's `succeeded` value and adds
   `logical_trial_succeeded` to identify all rows from an excluded trial. For
   each successful trial and each $\ell$, one value of $M_{r,\ell}$ and one
   value of $A_{r,\ell}$ is computed. Thus the plots contain $R$ points per
   mechanism and length, not $D\,R$ points. The strip plots show those values as
   individual points, while the violin plots estimate their across-trial
   densities. Solid lines connect the across-trial means

   $$
   \mu^M_\ell=\frac1R\sum_r M_{r,\ell},
   \qquad
   \mu^A_\ell=\frac1R\sum_r A_{r,\ell}.
   $$

   Thus $\mu^A_\ell$ is the average-over-trials, average-over-time,
   maximum-over-strings statistic. The violin and strip plots show its
   individual per-trial inputs instead of collapsing them to that mean. The
   supporting CSV also reports the population variance for each statistic, for
   example

   $$
   (\sigma^A_\ell)^2=\frac1R\sum_r(A_{r,\ell}-\mu^A_\ell)^2.
   $$

3. **Trial variability over time**

   For each selected string length, the time-indexed violin plots use one value
   per successful trial at every comparable time:

   $$
   B_{r,t,\ell}=\frac1D\sum_d
   \max_{s\in\mathcal X^{\ell}}\frac1n|e_{r,d,t,s}|.
   $$

   The x-axis is $t$, and each violin is the across-trial distribution of
   $B_{r,t,\ell}$. Solid lines connect the means across trials. By default,
   the available lengths nearest $k/4$ and $k/2$, plus exactly $k$, are
   selected independently of `ELL_VALUES`. When Sparse private synopsis
   (ours) is plotted, the nearest lengths are chosen from its processed
   lengths; for $k=16$, they are $\ell\in\{4,8,16\}$.
   Explicit `TIME_VARIABILITY_ELL_VALUES` must likewise be processed lengths
   when that mechanism is enabled.

   One additional figure places every mechanism-length combination for
   `COMBINED_TIME_VARIABILITY_ELL_VALUES` on the same time axis after averaging
   $B_{r,t,\ell}$ over successful trials. With two mechanisms, this produces
   four mean curves; categorical runs now have three mechanisms and therefore
   six. Mechanism is encoded with the same colors as the other
   figures: Algorithm 1 is orange and the padding-included Bun baseline is
   cyan. String length is encoded by line style: the shorter selected length
   (normally near $k/2$) is dashed and the larger length (normally $k$) is
   solid. Algorithm 1 retains circle markers and Bun retains square markers.
   Marker positions are staggered so nearly coincident curves remain
   distinguishable. The legend names every
   algorithm-length combination directly and uses longer line samples that
   visibly preserve these styles. No style words are added to its labels. No
   matter how an explicit pair is ordered, the shorter length remains dashed
   and the longer length remains solid. If additional configured mechanisms
   are present, the sparse synopsis retains its green color and triangle
   marker, while Bun's debiased variant retains its blue color and diamond
   marker. No violins are drawn in this
   combined figure. Its default standard logarithmic scale uses tight
   data-driven limits, decimal ticks at $1$, $2$, and $5$ within each decade,
   and matching major gridlines. Log mode requires every plotted mean error to
   be strictly positive; select `linear` if a curve can contain zero. This
   setting affects only this figure; the comparison-family scale settings
   continue to control every other error plot. Categorical runs use orange
   circles for Algorithm 1, cyan squares for Bun through the binary reduction,
   and dark-blue diamonds for the direct extension, giving three curves per
   selected length. `None` chooses
   $k$ and the available length closest to $k/2$; an explicit setting such as
   `[4, 16]` overrides it. When Sparse private synopsis is enabled, both
   explicit lengths must be processed by that mechanism. The existing
   individual violin figures remain unchanged. The displayed time range is
   $t=k,\ldots,T$.

4. **Per-pattern error distribution**

   For every configured length and shared error interval $I_j$, the histogram
   height counts each pattern once according to its maximum error over all
   release times, then averages the counts over trials:

   $$
   \operatorname{avg}_{\mathrm{trials}}
   \left|\left\{s,\ |s|=\ell:\ \max_{k\le t\le T}\frac1n|e^t_{r,s}|\in I_j\right\}\right|.
   $$

   This expression appears above the plot. In multi-dataset mode it also
   includes the dataset average and uses $e^t_{r,d,s}$. Only complete trials
   are retained for each mechanism. Each length-$\ell$ pattern contributes
   once per dataset/trial, including patterns absent from the real data and
   patterns whose error is zero at every time. The maximum is computed for
   each pattern before binning; the code does not maximize histogram heights.
   Heights sum to $2^\ell$ for binary
   data or $d^\ell$ for categorical data, and can be fractional because of
   averaging. Their total does not grow with `N_TRIALS` or `HORIZON`, although
   longer horizons can move patterns into larger-error intervals. The y-axis
   says "Mean number of patterns $s$" and uses a linear scale with enough
   space to show every bin.

   The x-axis says "Worst-time normalized count error intervals $I_j$". Every mechanism's absolute count
   error is divided by the original population $n$, including Bun's padded
   output, even if `RAW_BASELINE_ESTIMAND = "paper-proportion"` is selected
   for other plots. Errors are not clipped to $[0,1]$ or filtered by a
   threshold. Each comparison and length uses 100 equal-width intervals by
   default, shared by all mechanisms within that figure. All errors fit
   within the displayed range, starting at zero and rounding the maximum
   upward to two significant digits (for example, $438$ becomes $440$).
   An all-zero distribution uses an upper endpoint of $1/n$ solely to give
   the bins positive width. Automatic ticks avoid overlapping labels at
   zero and one and use consistent numeric formatting. Intervals are closed
   on the left and open on the right, except the final interval, which
   includes its right endpoint.

   The CSV records `time_aggregation=max`, `pattern_observations`,
   `evaluated_dataset_trials`, and `mean_patterns_per_dataset`; the last is
   the first divided by the second. `evaluated_releases` records how many
   time steps were examined and is not the averaging denominator. Earlier
   release-average CSVs cannot reconstruct this statistic because they lost
   pattern identity across time. They must be recomputed from the releases
   or by replaying the mechanism. Legacy true-count weighting columns are
   omitted from this new schema. The plotting helper can replot archived
   release-average CSVs only with an explicit `time_aggregation="mean"`;
   those replots keep the old formula and labels.

   `None` selects three
   distinct representative lengths: the available lengths closest to $K/4$
   and $K/2$, followed by $K$. The default avoids $\ell=1$ unless $K=1$;
   fewer plots are emitted when there are not enough distinct non-unit
   lengths. They get separate figures because Bun padding is aggregated
   differently at shorter lengths and its peak moves. The padding-included
   binary Bun peak is expected near $2^{K-\ell}n_{\mathrm{pad}}/n$. This can
   place Bun's distribution far from ours; a full-range linear comparison
   preserves that separation, even when it makes individual distributions
   look narrow. The configured trial count
   is reported once in the figure footer rather than repeated in the legend.

All binary comparisons use the common range $t=k,\ldots,T$, because the Bun et
al. implementation does not release comparable suffix histograms before
$t=k$. Categorical metrics use the same range, so every requested suffix length
is compared over one consistent set of release times.
Every summary reports `normalized_error` and `n_scaled_error`, which is the
same error multiplied by the original population $n$. The `estimator` column
records the mode-specific formula above. For the shared plotted modes,
`n_scaled_error` is the literal count discrepancy (after padding subtraction
for Bun fixed-window private synopsis (potentially negative)). An image and its
supporting statistics are produced only when the associated `EVALUATE_*`
switch is `True`.

## Repository structure

```text
.
|-- algorithms.py   # Count-space implementations of all three mechanisms
|-- categorical_algorithms.py # Categorical reductions and direct d-ary Bun extension
|-- config.py       # Experiment and dataset settings
|-- data_loader.py  # Domain-aware adapter boundary and built-in loaders
|-- london_smartmeter.py # London CSV translation and validation CLI
|-- assistments_2009.py # Binary student-interaction panels and horizon audit CLI
|-- sec_insider.py  # Binary SEC owner-transaction panels and horizon audit CLI
|-- main.py         # Experiment runner and plots
|-- metrics.py      # Padding, configurable error, privacy, and tracking metrics
|-- tests/           # Exact checks for every error aggregation
`-- requirements.txt
```

## Reproducibility and interpretation

- All pseudo-randomness is derived from `RANDOM_SEED`.
- Multi-dataset loaders receive reproducible independent dataset seeds.
- Every `(dataset, trial, algorithm)` execution uses a separate child random-
  number stream. In `k_sweep`, $k$ is also part of that stream identity, while
  the same dataset collection is reused across sweep points. The fixed-mode
  one-dataset seed layout remains backward compatible.
- Every sweep point receives the full `RHO` budget as a separate accuracy
  experiment; the runner does not divide `RHO` across `K_SWEEP_VALUES`.
- Keep `N_TRIALS` fixed when comparing configurations so the average-over-trials
  estimates have comparable Monte Carlo precision.
- The privacy table describes one mechanism invocation. Dataset generation and
  repeated experimental invocations evaluate accuracy; they are not a combined
  release on one shared population and are not composed in that table.
- Each categorical mechanism invocation uses the unchanged configured `RHO`
  once. Its privacy accounting is based on the expanded binary window $bk$ and
  horizon $bT$, not on a composition of $b$ separately released mechanisms.
- `bun-original` reproduces the padding expression attributed to Bun et al.;
  it may produce negative reconciled counts. Such trials are marked as failures
  rather than silently clipped.
- `corrected` uses the correction developed in our paper.
- The shared padding-included and potentially negative curves use the same
  denominator $n$. The paper's raw $p/n^*$ proportion diagnostic answers a
  different question and is kept out of those figures.
- The code validates experimental behavior; it is not a substitute for the
  privacy and accuracy proofs.

## Reference

Mark Bun, Marco Gaboardi, Marcel Neunhoeffer, and Wanrong Zhang. "Continual
Release of Differentially Private Synthetic Data from Longitudinal Data
Collections." *Proceedings of the ACM on Management of Data*, 2024.
