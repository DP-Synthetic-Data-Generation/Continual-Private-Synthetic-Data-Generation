# Continual Differentially Private Synthetic Data

Minimal experimental code for comparing the continual synthetic-data mechanism
in our paper, **Continual Synthetic Data Generation**, with the fixed-window
mechanism of Bun, Gaboardi, Neunhoeffer, and Zhang (2024).

The setting is a longitudinal binary dataset with one row per user and one
column per time step. At every time step, the mechanisms publish consistent
counts for binary suffix queries of length at most $k$. These counts represent
a continually updated synthetic longitudinal dataset while protecting each
user's complete trajectory.

> This repository accompanies our evolving research paper. It is intended for
> experiments and comparison, not as a production differential privacy library.

## What this repository compares

| Property | Algorithm 1 (ours) | Bun et al. fixed-window mechanism |
|---|---|---|
| Main randomization | Recursive exponential mechanism | Discrete Gaussian noise |
| Released population | Exactly $n$ synthetic users | Padded population, generally larger than $n$ |
| Consistency | Enforced while recursively selecting counts | Enforced by reconciling consecutive noisy histograms |
| Artificial records | None | Padding in each of the $2^k$ bins |
| Query lengths | Directly maintains all suffix lengths $1,\ldots,k$ | Releases length-$k$ counts; shorter counts are aggregated |
| Privacy accounting | $\rho$-zCDP through composition of exponential-mechanism calls | $\rho$-zCDP through discrete Gaussian releases |
| Main cost highlighted here | Exponential-mechanism candidate evaluations | Exponential padding growth with $k$ |

The comparison focuses on two questions:

1. **How much artificial padding does the Bun et al. construction require as
   $k$ grows?**
2. **How does suffix-frequency error change when trial results are averaged
   under different aggregations over times, strings, and query lengths?**

The implementation also records runtime, mechanism-specific operation counts,
privacy parameters, failures caused by insufficient padding, and length-based
error summaries.

## Methodology

Let $D \in \{0,1\}^{n \times T}$, where each row is a user's full trajectory.
For a binary string $s$ of length $\ell$, the query at time $t$ counts
users whose most recent $\ell$ bits equal $s$.

Both implementations operate in **count space**. They store the complete family
of suffix histograms needed by the benchmark instead of materializing every
synthetic row. For Algorithm 1, the consistency result in our paper guarantees
that these nonnegative integer counts correspond to a valid synthetic
longitudinal dataset.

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

### Bun et al. fixed-window baseline

The baseline:

- adds independent discrete Gaussian noise to all $2^k$ length-$k$
  histogram bins;
- adds a common nonnegative padding value to every bin; and
- reconciles each new histogram with the preceding release using randomized
  rounding.

Our paper uses fixed-size, replace-one user adjacency. A length-$k$ histogram
therefore has squared $\ell_2$ sensitivity $2$. For
$R=T-k+1$ releases, this implementation uses
$\sigma^2=R/\rho$. The variance $R/(2\rho)$ printed in Bun et al.'s
Algorithm 1 would give
$2\rho$-zCDP under that neighboring relation, rather than the stated
$\rho$-zCDP.

Padding is essential because reconciliation is only valid when the resulting
counts remain nonnegative. This repository supports both the bound stated in
Bun et al. and the corrected high-probability padding bound analyzed in our
paper, recalibrated to the replace-one variance:

\[
n_{\mathrm{pad}} =
\left\lceil
2\sqrt{\left(\frac{2T}{\rho}+9\right)
\left(k+\log T+\log\frac{4}{\beta}\right)}
\right\rceil.
\]

Since padding is applied to every length-$k$ bin, the planned number of
artificial records is $2^k n_{\mathrm{pad}}$.

The shared normalized-count benchmark reports the baseline in two forms:

- **padding included**: the released padded count is left unchanged and both
  its error and every other mechanism's count error are divided by the original
  population $n$;
- **debiased**: the known padding contribution is subtracted before
  normalization by the original population.

Bun et al.'s Corollary 3.3 instead evaluates the raw synthetic-data proportion
$|p/n^*-C/n|$. That is a valid but different estimand: it measures query
accuracy after normalizing the padded synthetic data by its own released size
$n^*$. Set `RAW_BASELINE_ESTIMAND = "paper-proportion"` to select it instead;
only one raw estimand is plotted at a time, so the two are never presented as
the same metric.

When a raw baseline is included, figures place it on a separate right-hand
y-axis. The left-hand scale remains shared by our method and the debiased Bun
baseline, so the padding-inclusive values cannot flatten the informative
curves near zero.

For a suffix of length $\ell<k$, the debiased estimate sums
$m=2^{k-\ell}$ released length-$k$ bins. Its error is therefore the signed sum
of the $m$ constituent errors. The deterministic triangle-inequality bound can
grow as $m$, but at the initial release the independent centered Gaussian
terms typically cancel and have standard deviation proportional to
$\sqrt{m}$. The output figures show realized errors, not the worst-case
triangle bound. Later reconciliation makes the errors dependent, although the
signed-sum identity remains exact.

This does not imply that Algorithm 1 must have smaller realized error at every
length. Its uniform parameter
$\varepsilon_0=\sqrt{\rho/(kT)}$ gives the level-1 exponential mechanism a
typical interior error scale of approximately
$2/\varepsilon_0=2\sqrt{kT/\rho}$. At the initial Bun baseline release, the
corresponding length-$\ell$ Gaussian mean absolute error is approximately
$\sqrt{2/\pi}\sqrt{2^{k-\ell}(T-k+1)/\rho}$. Which mechanism is smaller at
finite $k,T$ depends on these constants and on error propagated through the
higher recursive levels. Ordering loose theoretical upper bounds does not
imply the same ordering of empirical errors.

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

The default configuration uses a generated binary Markov dataset, so no
download is needed:

```bash
python main.py
```

Edit `config.py` to change the dataset, privacy budget, window size, selected
horizon, number of trials, padding rule, or output location.

Results are separated automatically by dataset mode: SIPP, matrix, and demo
runs write to `outputs/sipp`, `outputs/matrix`, and `outputs/demo`,
respectively.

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

Long runs can be expensive, particularly for Algorithm 1 because the
exponential mechanism enumerates feasible integer counts.

## Datasets

Three input modes are supported.

### Generated demo data

```python
DATASET_MODE = "demo"
HORIZON = 20
```

This creates a reproducible binary Markov panel. Its size and transition
probabilities are configured through `DEMO_N_USERS`, `HORIZON`, and the
remaining `DEMO_*` transition-probability settings. Demo horizons are not
limited to 12; that limit applies only to the 2021 SIPP data.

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

## Important configuration

| Setting | Meaning |
|---|---|
| `HORIZON` | Time steps to generate/use; SIPP is limited to 12, while demo can be longer |
| `K` | Maximum suffix length and Bun et al. window size |
| `ELL_VALUES` | Query lengths to evaluate; `None` means all $1,\ldots,k$ |
| `RHO` | Total zCDP privacy budget |
| `BETA` | Failure probability used in the padding bound |
| `DELTA` | Used only to report the equivalent $(\epsilon,\delta)$-DP value |
| `N_TRIALS` | Independent repetitions |
| `PADDING_RULE` | `corrected`, `bun-original`, or `fixed` |
| `RAW_BASELINE_ESTIMAND` | `normalized-count` for the shared denominator or `paper-proportion` for Bun et al.'s $p/n^*$ metric |
| `MAX_USERS` | Optional reproducible user subsample |
| `EVALUATE_AVERAGE_TRIALS_REST_MAX` | Enable average over trials after maximizing over times and strings |
| `EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS` | Enable average over trials, maximum over time, and average over strings |
| `EVALUATE_ALL_AVERAGE` | Enable average over trials, times, and strings |
| `EVALUATE_TRIAL_VARIABILITY` | Enable strip and violin plots for both per-trial error statistics described below |
| `PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE` | Vertical scale for ours vs. private synopsis figures; `False` is linear and `True` is log |
| `PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE` | Vertical scale for ours vs. private synthetic dataset figures; `False` is linear and `True` is log |
| `EVALUATE_TIME_VARIABILITY` | Enable time-indexed violin plots of mean string error across trials |
| `TIME_VARIABILITY_ELL_VALUES` | Lengths for time-indexed violins; `None` selects representative beginning/middle/end lengths |

Linear is the default scale and is not repeated in the y-axis label. When a
pair's scale switch is `True`, the label states that the scale is logarithmic;
symmetric-log is used and identified if the plotted errors include zero.

For either mechanism, the reported conversion from $\rho$-zCDP is

\[
\epsilon = \rho + 2\sqrt{\rho\log(1/\delta)}.
\]

Use the same `RHO`, dataset, $k$, and query-time range when comparing the two
mechanisms.

## Outputs

Running `main.py` produces:

Figures are saved directly under `outputs/<mode>/`. CSV files are saved under
`outputs/<mode>/csv/` (for example, `outputs/demo/csv/`). Every figure footer
reports $k$, $T$, $n$, the configured number of trials, $\rho$, and $\beta$.
Every error metric produces two separate figures. In the filenames below,
`<comparison>` is either `ours_vs_private_synopsis` or
`ours_vs_private_synthetic_data`; no error figure combines all three modes.
The title above each error plot is its exact aggregation formula, while the
y-axis uses a short verbal description of the plotted error.

| File | Contents |
|---|---|
| `padding_size_vs_k.png` | Total artificial records across the $2^k$ padded bins |
| `error_average_trials_rest_max_vs_string_length_<comparison>.png` | Mean across trials after maximizing within each trial over times and strings |
| `error_average_trials_max_time_average_strings_vs_string_length_<comparison>.png` | Mean across trials after averaging strings and maximizing over time within each trial |
| `error_all_average_vs_string_length_<comparison>.png` | Mean absolute error across trials, times, and strings |
| `error_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's maximum over times and strings |
| `error_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's maximum over times and strings |
| `error_average_time_max_string_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's time-average after maximizing over strings |
| `error_average_time_max_string_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's time-average after maximizing over strings |
| `error_average_string_trial_violin_ell_<ell>_vs_time_<comparison>.png` | Across-trial violin at every time for one selected string length |
| `csv/padding_results.csv` | Per-bin and total padding calculations |
| `csv/error_by_length_trials.csv` | Per-trial statistics required by enabled length-based definitions |
| `csv/error_by_length_summary.csv` | Combined data for enabled length-based figures |
| `csv/error_trial_variability_summary.csv` | Mean, variance, standard deviation, and quantiles for both trial statistics by mechanism and length |
| `csv/error_average_string_by_time_trials.csv` | Per-trial mean string error at each time and selected string length |
| `csv/mechanism_tracking.csv` | Runtime, failures, padding, and operation counters |
| `csv/privacy_summary.csv` | zCDP and converted $(\epsilon,\delta)$-DP parameters |

Let

\[
e_{r,t,s}=\widehat f_{r,t,s}-f_{t,s}
\]

The estimate $\widehat f$ depends on the reported mode:

\[
\widehat f_{r,t,s} =
\begin{cases}
\widehat C_{r,t,s}/n,
  & \text{Algorithm 1},\\
p_{r,t,s}/n,
  & \text{padding-included baseline},\\
(p_{r,t,s}-2^{k-\ell}n_{\mathrm{pad}})/n,
  & \text{debiased baseline}.
\end{cases}
\]

Thus every curve in these figures uses the same original-population
denominator. Padding-included and debiased estimates need not be valid
proportions, so their errors are not bounded by $1$. Selecting
`RAW_BASELINE_ESTIMAND = "paper-proportion"` instead uses
$p_{r,t,s}/n_r^*$ and is bounded by $1$, because it compares two valid
proportions.

Let $R$ be the number of successful trials. Every summary curve uses an
average over trials; the strip and violin plots additionally retain the
individual trial values:

1. **Average over trials, the rest max**

   \[
   E_\ell=\frac1R\sum_r\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

2. **Average over trials and strings, max over time**

   \[
   E_\ell=\frac1R\sum_r\max_{k\le t\le T}
   \frac1{2^\ell}\sum_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

3. **All average**

   \[
   E_\ell=\frac1R\sum_r\frac1{T-k+1}
   \sum_{t=k}^{T}\frac1{2^\ell}
   \sum_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

4. **Trial variability**

   \[
   M_{r,\ell}=\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|
   \]

   and

   \[
   A_{r,\ell}=\frac1{T-k+1}\sum_{t=k}^{T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

   The dataset is fixed across trials, so these distributions reflect the
   mechanisms' internal randomness. Failed mechanism runs are excluded. For
   each successful trial and each $\ell$, one value of $M_{r,\ell}$ and one
   value of $A_{r,\ell}$ are computed. The strip plots show those values as
   individual points, while the violin plots estimate their across-trial
   densities. Solid lines connect the across-trial means

   \[
   \mu^M_\ell=\frac1R\sum_r M_{r,\ell},
   \qquad
   \mu^A_\ell=\frac1R\sum_r A_{r,\ell}.
   \]

   Thus $\mu^A_\ell$ is exactly the requested
   average-over-trials, average-over-time, maximum-over-strings statistic; the
   violin and strip plots show its individual per-trial inputs instead of
   collapsing them to that mean. The supporting CSV also reports the population
   variance for each statistic, for example

   \[
   (\sigma^A_\ell)^2=\frac1R\sum_r(A_{r,\ell}-\mu^A_\ell)^2.
   \]

5. **Trial variability over time**

   For each selected string length, the time-indexed violin plots use one value
   per successful trial at every comparable time:

   \[
   B_{r,t,\ell}=\frac1{2^\ell}
   \sum_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

   The x-axis is $t$, and each violin is the across-trial distribution of
   $B_{r,t,\ell}$. Solid lines connect the means across trials. By default,
   representative beginning, middle, and end lengths are selected independently
   of `ELL_VALUES`; for $k=16$, these are $\ell\in\{3,8,15\}$. Set
   `TIME_VARIABILITY_ELL_VALUES` to choose different lengths explicitly. As in
   every comparison, the displayed time range is $t=k,\ldots,T$.

All comparisons use the common range $t=k,\ldots,T$, because the Bun et al.
implementation does not release comparable suffix histograms before $t=k$.
Every summary reports `normalized_error` and `n_scaled_error`, which is the
same error multiplied by the original population $n$. The `estimator` column
records the mode-specific formula above. For the shared plotted modes,
`n_scaled_error` is the literal count discrepancy (after padding subtraction
for the debiased mode). An image and its supporting statistics are produced
only when the associated `EVALUATE_*` switch is `True`.

## Repository structure

```text
.
|-- algorithms.py   # Count-space implementations of both mechanisms
|-- config.py       # Experiment and dataset settings
|-- data_loader.py  # Demo, SIPP, and matrix loaders
|-- main.py         # Experiment runner and plots
|-- metrics.py      # Padding, configurable error, privacy, and tracking metrics
|-- tests/           # Exact checks for every error aggregation
`-- requirements.txt
```

## Reproducibility and interpretation

- All pseudo-randomness is derived from `RANDOM_SEED`.
- Each trial uses separate child random-number streams for the two algorithms.
- Keep `N_TRIALS` fixed when comparing configurations so the average-over-trials
  estimates have comparable Monte Carlo precision.
- `bun-original` reproduces the padding expression attributed to Bun et al.;
  it may produce negative reconciled counts. Such trials are marked as failures
  rather than silently clipped.
- `corrected` uses the correction developed in our paper.
- The shared padding-included and debiased curves use the same denominator
  $n$. The paper's raw $p/n^*$ proportion diagnostic answers a different
  question and is kept out of those figures.
- The code validates experimental behavior; it is not a substitute for the
  privacy and accuracy proofs.

## Reference

Mark Bun, Marco Gaboardi, Marcel Neunhoeffer, and Wanrong Zhang. "Continual
Release of Differentially Private Synthetic Data from Longitudinal Data
Collections." *Proceedings of the ACM on Management of Data*, 2024.
