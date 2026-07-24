# Continual Differentially Private Synthetic Data

Minimal experimental code for comparing the continual synthetic-data mechanism
in our draft, **Continual Synthetic Data Generation**, with Algorithm 2 of Bun,
Gaboardi, Neunhoeffer, and Zhang (2024).

The setting is a longitudinal binary dataset with one row per user and one
column per time step. At every time step, the mechanisms publish consistent
counts for binary suffix queries of length at most \(k\). These counts represent
a continually updated synthetic longitudinal dataset while protecting each
user's complete trajectory.

> This repository accompanies an evolving research draft. It is intended for
> experiments and comparison, not as a production differential privacy library.

## What this repository compares

| Property | Algorithm 1 (ours) | Algorithm 2 (Bun et al.) |
|---|---|---|
| Main randomization | Recursive exponential mechanism | Discrete Gaussian noise |
| Released population | Exactly \(n\) synthetic users | Padded population, generally larger than \(n\) |
| Consistency | Enforced while recursively selecting counts | Enforced by reconciling consecutive noisy histograms |
| Artificial records | None | Padding in each of the \(2^k\) bins |
| Query lengths | Directly maintains all suffix lengths \(1,\ldots,k\) | Releases length-\(k\) counts; shorter counts are aggregated |
| Privacy accounting | \(\rho\)-zCDP through composition of exponential-mechanism calls | \(\rho\)-zCDP through discrete Gaussian releases |
| Main cost highlighted here | Exponential-mechanism candidate evaluations | Exponential padding growth with \(k\) |

The comparison focuses on two questions:

1. **How much artificial padding does the Bun et al. construction require as
   \(k\) grows?**
2. **How does suffix-frequency error change under maximum and average
   aggregations over trials, times, strings, and query lengths?**

The implementation also records runtime, mechanism-specific operation counts,
privacy parameters, failures caused by insufficient padding, and separate
length-based and time-based error summaries.

## Methodology

Let \(D \in \{0,1\}^{n \times T}\), where each row is a user's full trajectory.
For a binary string \(s\) of length \(\ell\), the query at time \(t\) counts
users whose most recent \(\ell\) bits equal \(s\).

Both implementations operate in **count space**. They store the complete family
of suffix histograms needed by the benchmark instead of materializing every
synthetic row. For Algorithm 1, the consistency result in the draft guarantees
that these nonnegative integer counts correspond to a valid synthetic
longitudinal dataset.

### Algorithm 1: continual recursive exponential mechanism

At each time step, Algorithm 1:

- privately selects the one-bit counts while preserving a total population of
  \(n\);
- constructs longer suffix counts level by level;
- splits each local \(2 \times 2\) consistency block using one feasible integer
  parameter; and
- scores candidates by the largest deficit relative to the true counts.

The construction maintains both within-time and cross-time consistency and
does not add artificial users.

### Algorithm 2: Bun et al. baseline

The baseline:

- adds independent discrete Gaussian noise to all \(2^k\) length-\(k\)
  histogram bins;
- adds a common nonnegative padding value to every bin; and
- reconciles each new histogram with the preceding release using randomized
  rounding.

Padding is essential because reconciliation is only valid when the resulting
counts remain nonnegative. This repository supports both the bound stated in
Bun et al. and the corrected high-probability padding bound analyzed in our
draft:

\[
n_{\mathrm{pad}} =
\left\lceil
2\sqrt{\left(\frac{T}{\rho}+9\right)
\left(k+\log T+\log\frac{4}{\beta}\right)}
\right\rceil.
\]

Since padding is applied to every length-\(k\) bin, the planned number of
artificial records is \(2^k n_{\mathrm{pad}}\).

The benchmark reports the baseline in two forms:

- **raw padded**: frequencies normalized by the released padded population;
- **debiased**: the known padding contribution is subtracted before
  normalization by the original population.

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

Edit `config.py` to change the dataset, privacy budget, window size, number of
trials, padding rule, or output location.

For a quick smoke test, keep:

```python
DATASET_MODE = "demo"
N_TRIALS = 25
```

For a paper-scale comparison, use the intended dataset and increase the number
of repetitions:

```python
DATASET_MODE = "sipp"
N_TRIALS = 1000
```

Long runs can be expensive, particularly for Algorithm 1 because the
exponential mechanism enumerates feasible integer counts.

## Datasets

Three input modes are supported.

### Generated demo data

```python
DATASET_MODE = "demo"
```

This creates a reproducible binary Markov panel. Its size and transition
probabilities are configured through the `DEMO_*` settings.

### 2021 SIPP data

```python
DATASET_MODE = "sipp"
AUTO_DOWNLOAD_SIPP = True
```

The loader downloads the public 2021 Survey of Income and Program Participation
(SIPP) archive from the US Census Bureau when it is absent. It follows the Bun
et al. preprocessing described in the code:

- one trajectory per household;
- twelve monthly observations;
- poverty indicator `THINCPOVT2 < 1`; and
- removal of households with a missing month.

The public archive may change. The loader warns when the processed household
count differs from the 23,374 households reported in the paper.

### Preprocessed binary matrix

```python
DATASET_MODE = "matrix"
DATASET_PATH = ROOT / "my_binary_panel.npy"
```

Accepted formats are `.npy`, `.npz`, `.csv`, `.txt`, and `.tsv`. The matrix
must be nonempty, binary, and shaped as users by time steps.

## Important configuration

| Setting | Meaning |
|---|---|
| `K` | Maximum suffix length and Bun et al. window size |
| `ELL_VALUES` | Query lengths to evaluate; `None` means all \(1,\ldots,k\) |
| `RHO` | Total zCDP privacy budget |
| `BETA` | Failure probability used in the padding bound |
| `DELTA` | Used only to report the equivalent \((\epsilon,\delta)\)-DP value |
| `N_TRIALS` | Independent repetitions |
| `PADDING_RULE` | `corrected`, `bun-original`, or `fixed` |
| `INCLUDE_RAW_BASELINE` | Include the raw padded Bun et al. release |
| `MAX_USERS` | Optional reproducible user subsample |
| `EVALUATE_ALL_MAX` | Enable maximum over trials, times, and strings |
| `EVALUATE_AVERAGE_TRIALS_REST_MAX` | Enable average over trials after maximizing over times and strings |
| `EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS` | Enable average over trials, maximum over time, and average over strings |
| `EVALUATE_ALL_AVERAGE` | Enable average over trials, times, and strings |
| `EVALUATE_WORST_CASE_OVER_TIME` | Enable the time plot maximizing over trials, lengths, and strings |

For either mechanism, the reported conversion from \(\rho\)-zCDP is

\[
\epsilon = \rho + 2\sqrt{\rho\log(1/\delta)}.
\]

Use the same `RHO`, dataset, \(k\), and query-time range when comparing the two
mechanisms.

## Outputs

Running `main.py` produces:

| File | Contents |
|---|---|
| `padding_size_vs_k.png` | Total planned padding versus \(k\) |
| `error_all_max_vs_string_length.png` | Maximum over trials, times, and strings |
| `error_average_trials_rest_max_vs_string_length.png` | Average over trials of each trial's maximum |
| `error_average_trials_max_time_average_strings_vs_string_length.png` | Average over trials of the maximum-time, average-string error |
| `error_all_average_vs_string_length.png` | Average over trials, times, and strings |
| `error_worst_case_over_time.png` | At each time, maximum over trials, lengths, and strings |
| `padding_results.csv` | Per-bin and total padding calculations |
| `error_by_length_trials.csv` | Per-trial statistics required by enabled length-based definitions |
| `error_by_length_summary.csv` | Combined data for enabled length-based figures |
| `worst_case_error_over_time_trials.csv` | Per-trial maxima over lengths and strings at each time |
| `worst_case_error_over_time_summary.csv` | Maxima over trials for the time figure |
| `mechanism_tracking.csv` | Runtime, failures, padding, and operation counters |
| `privacy_summary.csv` | zCDP and converted \((\epsilon,\delta)\)-DP parameters |

Let

\[
e_{r,t,s}=\widehat f_{r,t,s}-f_{t,s}
\]

and let \(R\) be the number of successful trials. The supported definitions
are:

1. **All max**

   \[
   E_\ell=\max_r\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

2. **Average over trials, the rest max**

   \[
   E_\ell=\frac1R\sum_r\max_{k\le t\le T}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

3. **Average over trials and strings, max over time**

   \[
   E_\ell=\frac1R\sum_r\max_{k\le t\le T}
   \frac1{2^\ell}\sum_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

4. **All average**

   \[
   E_\ell=\frac1R\sum_r\frac1{T-k+1}
   \sum_{t=k}^{T}\frac1{2^\ell}
   \sum_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|.
   \]

5. **Worst-case error over time**

   \[
   E_t=\max_r\max_{\ell\in L}
   \max_{s\in\{0,1\}^{\ell}}|e_{r,t,s}|,
   \]

   where \(L\) is the set selected by `ELL_VALUES`.

All comparisons use the common range \(t=k,\ldots,T\), because the Bun et al.
implementation does not release comparable suffix histograms before \(t=k\).
Every summary reports both frequency error and the corresponding error in user
count units. An image and its supporting statistics are produced only when the
associated `EVALUATE_*` switch is `True`.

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
- Keep `N_TRIALS` fixed when comparing configurations. Maximum-over-trials
  definitions generally increase with more trials, while average-over-trials
  definitions estimate an expectation.
- `bun-original` reproduces the padding expression attributed to Bun et al.;
  it may produce negative reconciled counts. Such trials are marked as failures
  rather than silently clipped.
- `corrected` uses the correction developed in our draft.
- The raw and debiased Bun et al. results answer different questions and should
  not be combined into one curve or statistic.
- The code validates experimental behavior; it is not a substitute for the
  privacy and accuracy proofs.

## Reference

Mark Bun, Marco Gaboardi, Marcel Neunhoeffer, and Wanrong Zhang. "Continual
Release of Differentially Private Synthetic Data from Longitudinal Data
Collections." *Proceedings of the ACM on Management of Data*, 2024.

If you use this repository, please also cite the accompanying draft,
*Continual Synthetic Data Generation*. A formal citation will be added when the
paper is public.
