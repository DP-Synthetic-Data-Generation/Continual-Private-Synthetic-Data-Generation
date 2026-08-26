# Continual Differentially Private Synthetic Data

Experimental code for comparing two mechanisms from our work—the continual
synthetic-data mechanism and Sparse private synopsis (ours)—with the
fixed-window mechanism of Bun, Gaboardi, Neunhoeffer, and Zhang (2024).

The setting is a longitudinal binary dataset with one row per user and one
column per time step. The synthetic-data mechanisms publish consistent counts
for binary suffix queries. Sparse private synopsis (ours) instead publishes
thresholded counts at selected lengths; its released bins need not form a
consistent population histogram. Every mechanism protects each user's complete
trajectory.


## How the three algorithms compare

| Property | Algorithm 1 (ours) | Sparse private synopsis (ours) | Bun et al. fixed-window mechanism |
|---|---|---|---|
| Main randomization | Recursive exponential mechanism | Discrete Gaussian noise and thresholding | Discrete Gaussian noise |
| Released population | Exactly $n$ synthetic users | No synthetic population | Padded population, much larger than $n$ |
| Consistency | Enforced while recursively selecting counts | Not required; active bins are clipped independently | Enforced by reconciliation |
| Artificial records | None | None | Padding in each of the $2^k$ bins |
| Query lengths | All suffix lengths $1,\ldots,k$ | $1,2,4,\ldots,L$, and $k$ when $k>L$ | Length $k$; shorter counts are aggregated |
| Privacy accounting | $\rho$-zCDP through exponential-mechanism composition | $\rho$-zCDP through discrete Gaussian composition | $\rho$-zCDP through discrete Gaussian composition |

The comparison focuses on two questions:

1. **How much artificial padding does the Bun et al. construction require as
   $k$ grows?**
2. **How does the error change when trial results are averaged
   under different aggregations over times, strings, and query lengths?**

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
the same metric.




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
horizon, number of trials, number of generated datasets, padding rule, or
output location.

Results are separated automatically by `DATASET_MODE`: the built-in SIPP,
matrix, and demo runs write to `outputs/sipp`, `outputs/matrix`, and
`outputs/demo`, respectively. A custom adapter uses its configured mode as the
output namespace. Multi-dataset runs add a `multi_dataset/` subtree so they do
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

Because the pattern domain has size $2^k$, the relevant logarithm is base 2.
When `K_SWEEP_VALUES` is `None`, the runner automatically chooses up to ten
consecutive values ending at $\lceil\log_2 n\rceil+1$, limited by the loaded
horizon. For the default demo population $n=2000$, $\log_2 n\approx10.97$, so
the automatic values are `[3, 4, ..., 12]`; this includes $k=11$ and $k=12$
in the requested $k>\log_2 n$ regime. To choose the points directly, assign
an explicit list such as `K_SWEEP_VALUES = [8, 10, 11, 12]`.

For every value `k` in `K_SWEEP_VALUES`, the runner starts each selected
mechanism from scratch with the same horizon $T$ and with pattern length
$\ell=k$. The plotted value is

$$
E_k=\frac1R\sum_r\frac1D\sum_d
\max_{k\le t\le T}\max_{s\in\{0,1\}^k}
|e_{r,d,t,s}|.
$$

Here $D=1$ in single-dataset mode and `N_DATASETS` otherwise. The same fixed
dataset (or generated collection of datasets) is reused at every value of
$k$, while every `(k, dataset, trial, mechanism)` execution has its own
reproducible random-number stream. Every mechanism run at a sweep point uses
the full configured `RHO`; the privacy budget is not divided across sweep
points. If the resulting releases were jointly deployed on the same people,
their privacy losses would therefore need to be composed.

The two option lists independently control their figure families in this
mode. The runner executes the deduplicated union of mechanisms named in
`private_synopsis_plot_options` and `synthetic_dataset_plot_options`, while
each figure shows only the mechanisms in its own list. `K` and `ELL_VALUES`
remain the fixed-mode settings and do not choose the sweep points.

The implementation stores dense length-$k$ histograms, so peak memory and
work grow exponentially with $k$. One all-length `int64` histogram collection
alone uses approximately $8T(2^{k+1}-2)$ bytes, and several collections and
temporary arrays are needed during a run. Each increment of $k$ therefore
roughly doubles memory. Keep `K_SWEEP_VALUES` conservative and increase it
gradually; reducing the horizon or number of trials does not remove this
dominant per-run allocation. Sweep points run sequentially, so completed
points do not retain their large mechanism arrays while the next point runs.

Long runs can be expensive, particularly for Algorithm 1 because the
exponential mechanism enumerates feasible integer counts.

## Datasets

Three input modes are built in. Additional sources can be supplied by a small
translation adapter without changing `main.py`, the mechanisms, or metrics.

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
`outputs/demo/datasets/dataset_1.csv`. In multi-dataset mode, the directory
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
draws. The built-in SIPP and matrix loaders are fixed-file loaders; a custom
bootstrap or resampling adapter can enable multi-dataset mode explicitly.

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

### Custom dataset translation layer

All downstream mechanisms and metrics consume the same canonical contract: a
nonempty binary NumPy matrix shaped as users by time steps. To add a raw data
source, translate it to that representation in a separate module:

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

`DATASET_MODE` is normalized to lowercase and must be a single safe path
component containing letters, numbers, underscores, or hyphens.

The shared loader wrapper validates binary values and shape, converts to
`uint8`, applies `HORIZON`, and performs the reproducible `MAX_USERS`
subsample using a random stream separated from source generation. Set
`supports_independent_draws=True` only when repeated seeds
produce genuinely independent panels with the same shape. Set
`snapshot_loaded_data=True` to save the translated panels under
`outputs/<DATASET_MODE>/datasets/`. A bare translation callable is also
accepted and defaults both capability flags to `False`; use
`DatasetLoaderSpec` to enable either capability.

These existing metrics are source-independent but intentionally binary. A raw
categorical source must first define a binary translation to reuse them as-is;
native categorical histograms require categorical metrics.

## Important configuration

| Setting | Meaning |
|---|---|
| `DATASET_MODE` | Built-in loader name, or the stable output identifier for a custom loader |
| `DATASET_LOADER` | `None` selects a built-in loader; otherwise provide a translation callable or `DatasetLoaderSpec` |
| `EXPERIMENT_MODE` | `fixed_k` for the existing query-length experiment or `k_sweep` for a from-scratch run at every configured $k$ |
| `HORIZON` | Time steps to generate/use; SIPP is limited to 12, while demo can be longer |
| `K` | Maximum suffix length and Bun et al. window size in `fixed_k` mode |
| `K_SWEEP_VALUES` | Window lengths for `k_sweep`; `None` automatically selects up to ten values around the $\log_2 n$ boundary, or provide a list whose values lie in $1,\ldots,T$ |
| `ELL_VALUES` | Fixed-mode query lengths to evaluate; `None` means all $1,\ldots,k$ |
| `RHO` | Total zCDP privacy budget |
| `BETA` | Failure probability used in the padding bound |
| `DELTA` | Used only to report the equivalent $(\epsilon,\delta)$-DP value |
| `N_TRIALS` | Independent repetitions |
| `MULTI_DATASET_MODE` | `False` uses one fixed dataset; `True` averages each trial over independent panels from a capable loader |
| `N_DATASETS` | Number of panels averaged inside each trial when multi-dataset mode is enabled |
| `PADDING_RULE` | `corrected`, `bun-original`, or `fixed` |
| `RAW_BASELINE_ESTIMAND` | `normalized-count` for the shared denominator or `paper-proportion` for Bun et al.'s $p/n^*$ metric |
| `private_synopsis_plot_options` | Ordered algorithms for private-synopsis figures: `bun_et_al_debiased` (Bun fixed-window private synopsis (potentially negative)), `algorithm_1_ours`, and/or `our_private_synopsis` (Sparse private synopsis (ours)) |
| `synthetic_dataset_plot_options` | Ordered algorithms for synthetic-dataset figures: `bun_et_al_padding_included`, `bun_et_al_debiased` (Bun fixed-window private synopsis (potentially negative)), and/or `algorithm_1_ours`; the padding-included estimator follows `RAW_BASELINE_ESTIMAND` |
| `MAX_USERS` | Optional reproducible user subsample |
| `EVALUATE_AVERAGE_TRIALS_REST_MAX` | Enable average over trials after maximizing over times and strings |
| `EVALUATE_TRIAL_VARIABILITY` | Enable strip and violin plots for both per-trial error statistics described below |
| `PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE` | Vertical scale for private synopsis figures; `False` is linear and `True` is log |
| `PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE` | Vertical scale for private synthetic dataset figures; `False` is linear and `True` is log |
| `EVALUATE_TIME_VARIABILITY` | Enable time-indexed violin plots of worst-string error across trials |
| `TIME_VARIABILITY_ELL_VALUES` | Lengths for time-indexed violins; `None` selects representative beginning/middle/end lengths |
| `COMBINED_TIME_VARIABILITY_ELL_VALUES` | Two lengths compared by across-trial mean curves in an additional single-axis time figure; `None` chooses approximately $k/2$ and $k$ |
| `COMBINED_TIME_Y_SCALE` | Scale used only by the combined mean-curve figure: `linear`, `log`, or `symlog` |
| `COMBINED_TIME_SYMLOG_LINTHRESH` | Boundary of the combined figure's linear symlog region; default `0.25` |
| `COMBINED_TIME_SYMLOG_LINSCALE` | Relative visual size of that linear region; default `2.0` |

List order determines legend order. An empty list disables that figure family,
but at least one of the two algorithm lists must be nonempty. Unknown entries
and duplicates are rejected before data is loaded. When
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

In `fixed_k` mode, private-synopsis figures are saved under
`outputs/<mode>/<evaluation>/private_synopsis/`, while private-synthetic-data
figures are saved under
`outputs/<mode>/<evaluation>/private_synthetic_data/`. Here `<evaluation>` is
empty in single-dataset mode and `multi_dataset/` in multi-dataset mode, so all
existing fixed-mode paths are unchanged. In `k_sweep` mode, `k_sweep/` is
inserted after that evaluation folder; for example, a single-dataset demo run
uses `outputs/demo/k_sweep/`, and a multi-dataset demo run uses
`outputs/demo/multi_dataset/k_sweep/`. Its `csv/`, `private_synopsis/`, and
`private_synthetic_data/` directories live beneath that dedicated subtree.

The fixed-mode padding figure remains directly under the evaluation folder,
and CSV files remain in its `csv/` folder. Every multi-dataset figure footer
reports the number of datasets averaged per trial in addition to $k$, $T$,
$n$, the number of trials, $\rho$, and $\beta$.
At the start of a valid run, old `error_*.png` files in the active mode's two
figure folders are removed so query-length-dependent filenames cannot
accumulate across configurations. Padding figures, CSVs, and unrelated files
are not removed. Dataset snapshots are the exception when the configured
loader enables them: old
`outputs/<mode>/datasets/dataset_*.csv` files are replaced as described above.
Every error metric produces up to two separate figures. In the filenames below,
`<figure-folder>` is `private_synopsis` or `private_synthetic_data`, and
`<comparison>` is respectively `ours_vs_private_synopsis` or
`ours_vs_private_synthetic_data`. Each figure contains the algorithms selected
in its corresponding configuration list, so a figure may contain three modes.
For fixed-mode plots, the title gives the within-trial aggregation formula and
the y-axis gives a short verbal description; the outer average over trials is
intentionally omitted from that formula label. The sweep title instead shows
the complete $E_k$ formula, including its average over trials.

The dedicated `k_sweep/` subtree contains these sweep-specific outputs:

| File | Contents |
|---|---|
| `<figure-folder>/error_average_trials_rest_max_vs_k_<comparison>.png` | $E_k$ versus $k$ for the mechanisms selected for that figure family |
| `csv/error_by_k_trials.csv` | Per-trial, per-$k$ worst-time/worst-pattern errors before averaging over trials |
| `csv/error_by_k_summary.csv` | Mean sweep error and supporting summary fields by mechanism and $k$ |
| `csv/mechanism_tracking.csv` | Per-$k$, per-dataset runtime, success status, padding, and operation counters |
| `csv/privacy_summary.csv` | Per-run privacy parameters for each mechanism and $k$ |

These filenames are separate from the fixed-mode length CSVs, and the
dedicated subtree prevents the identically named tracking and privacy files
from overwriting fixed-mode results. The following files belong to the
existing `fixed_k` experiment:

| File | Contents |
|---|---|
| `datasets/dataset_<number>.csv` | Exact translated panel when the loader enables snapshots |
| `padding_size_vs_k.png` | Total artificial records across the $2^k$ padded bins |
| `<figure-folder>/error_average_trials_rest_max_vs_string_length_<comparison>.png` | Mean across trials after maximizing within each trial over times and strings |
| `<figure-folder>/error_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's maximum over times and strings |
| `<figure-folder>/error_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's maximum over times and strings |
| `<figure-folder>/error_average_time_max_string_trial_strip_vs_string_length_<comparison>.png` | Strip plot of each trial's time-average after maximizing over strings |
| `<figure-folder>/error_average_time_max_string_trial_violin_vs_string_length_<comparison>.png` | Violin plot of each trial's time-average after maximizing over strings |
| `<figure-folder>/error_max_string_trial_violin_ell_<ell>_vs_time_<comparison>.png` | Across-trial violin of the worst-string error at every time for one selected string length |
| `<figure-folder>/error_average_trials_max_string_combined_vs_time_<comparison>.png` | Across-trial mean curve for every mechanism-length combination in `COMBINED_TIME_VARIABILITY_ELL_VALUES` |
| `csv/padding_results.csv` | Per-bin and total padding calculations |
| `csv/error_by_length_trials.csv` | Per-trial statistics required by enabled length-based definitions |
| `csv/error_by_length_summary.csv` | Combined data for enabled length-based figures |
| `csv/error_trial_variability_summary.csv` | Mean, variance, standard deviation, and quantiles for both trial statistics by mechanism and length |
| `csv/error_max_string_by_time_trials.csv` | Per-trial worst-string error at each time for all individual and combined-figure lengths |
| `csv/mechanism_tracking.csv` | Per-dataset runtime, failures, whole-trial validity, padding, and operation counters |
| `csv/privacy_summary.csv` | zCDP and converted $(\epsilon,\delta)$-DP parameters |

Let

$$
e_{r,d,t,s}=\widehat f_{r,d,t,s}-f_{d,t,s}.
$$

The dataset index $d$ is omitted in single-dataset mode.

The estimate $\widehat f$ depends on the reported mode:

$$
\widehat f_{r,d,t,s} =
\begin{cases}
\widehat C_{r,d,t,s}/n,
  & \text{Algorithm 1},\\
\widetilde C_{r,d,t,s}/n,
  & \text{Sparse private synopsis (ours)},\\
p_{r,d,t,s}/n,
  & \text{padding-included baseline},\\
(p_{r,d,t,s}-2^{k-\ell}n_{\mathrm{pad}})/n,
  & \text{Bun fixed-window private synopsis (potentially negative)}.
\end{cases}
$$

Thus every curve in these figures uses the same original-population
denominator. Padding-included and padding-subtracted estimates need not be
valid proportions, so their errors are not bounded by $1$. Selecting
`RAW_BASELINE_ESTIMAND = "paper-proportion"` instead uses
$p_{r,d,t,s}/n_{r,d}^*$ and is bounded by $1$, because it compares two valid
proportions.

Let $R$ be the number of successful logical trials and let $D$ be the effective
dataset count: $D=1$ in single-dataset mode and `N_DATASETS` otherwise.
Every dataset-level metric is computed before the average over $d$; this order
matters for maxima and absolute errors. Summary curves then average the $R$
logical trial values, while strip and violin plots retain those $R$ values:

1. **Worst-case length summary**

   $$
   E_\ell=\frac1R\sum_r\frac1D\sum_d\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,d,t,s}|.
   $$

   The summary curve averages these per-trial worst-case values. Its plot
   formula shows only the dataset average and the maxima over times and
   strings; the outer average over trials is omitted from the label.

2. **Trial variability**

   $$
   M_{r,\ell}=\frac1D\sum_d\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,d,t,s}|
   $$

   and

   $$
   A_{r,\ell}=\frac1D\sum_d\frac1{T-k+1}\sum_{t=k}^{T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,d,t,s}|.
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
   \max_{s\in\{0,1\}^{\ell}}|e_{r,d,t,s}|.
   $$

   The x-axis is $t$, and each violin is the across-trial distribution of
   $B_{r,t,\ell}$. Solid lines connect the means across trials. By default,
   representative beginning, middle, and end lengths are selected independently
   of `ELL_VALUES`. When Sparse private synopsis (ours) is plotted, these are
   chosen from its processed lengths; for $k=16$, they are
   $\ell\in\{1,4,16\}$.
   Explicit `TIME_VARIABILITY_ELL_VALUES` must likewise be processed lengths
   when that mechanism is enabled.

   One additional figure places every mechanism-length combination for
   `COMBINED_TIME_VARIABILITY_ELL_VALUES` on the same time axis after averaging
   $B_{r,t,\ell}$ over successful trials. With two mechanisms, this produces
   four mean curves. String length is encoded by color, while mechanism is
   encoded by line style and marker shape. The legend names every combination
   directly. No violins are drawn in this combined figure. Its default symlog
   scale is linear through error `0.25` and logarithmic above it, with an enlarged
   linear region so nearby small errors remain distinguishable while large
   padding-inclusive errors remain visible. Its y-axis includes regular ticks
   throughout the linear region instead of placing values next to individual
   curves. These settings affect only this figure; the comparison-family scale
   settings continue to control every other error plot. `None` chooses $k$ and
   the available length closest to $k/2$; an explicit setting such as `[4, 16]`
   overrides it. When Sparse private synopsis is enabled, both explicit lengths
   must be processed by that mechanism. The existing individual violin figures
   remain unchanged. The displayed time range is $t=k,\ldots,T$.

All comparisons use the common range $t=k,\ldots,T$, because the Bun et al.
implementation does not release comparable suffix histograms before $t=k$.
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
|-- config.py       # Experiment and dataset settings
|-- data_loader.py  # Generic adapter boundary plus demo, SIPP, and matrix loaders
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
