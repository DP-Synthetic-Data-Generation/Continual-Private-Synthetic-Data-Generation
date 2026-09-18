# Verification notes for the experiments draft

The manuscript is in `experiments_draft.tex`. The checks below concern the
experiment description and the saved evidence; they do not verify accuracy
proofs in other sections of the paper. No experiment implementation or
configuration was changed during this review.

## Methods and notation

- Preserve the preliminaries' signed count error, `e = C - p`. Every reported
  error norm includes division by the original population `n`, including the
  padded synthetic datasets. The draft distinguishes this from comparing
  synthetic and true proportions using different population denominators.
- Both norms take the maximum over release times **inside** each trial for the
  pattern-length and horizon plots. Release-time plots average trials at each
  time. The L1 norm sums absolute errors over all patterns without dividing by
  the number of patterns.
- The binary artificial generator uses initial and both transition
  probabilities 0.5. The categorical generator uses four categories, a uniform
  initial distribution, and probability 0.9 of staying in the same category.
- London uses half-hour readings and household calibration quantiles, not
  daily totals. The specified files and filters give 155 households at T=500;
  binary and categorical encodings use the same household eligibility rule.
- The replace-one histogram has squared L2 sensitivity 2. The implementation's
  Gaussian parameter `(H-K+1)/rho` and modified padding rule are identified as
  implementation choices. The direct categorical padding rule is experimental;
  the draft does not assign it a proved failure probability.
- A negative reconciled output count can prevent dataset construction. At
  later releases, a negative preliminary noisy count alone need not do so.
  At the first release, a negative padded noisy count prevents construction.
  The implementation
  also rejects a nonpositive initial population. It does not reject an output
  for exceeding an accuracy bound.

The comparison with the original mechanism was checked against
[Bun et al., Sections 3.1–3.2 and Corollary 3.1](https://arxiv.org/html/2306.07884v2#S3).
Their uniform deviation failure event is not identical to failure to generate
a dataset: sufficient padding prevents negative reconciled counts on the good
event. The binary paper does not prove the particular categorical padding
formula used here. Dataset bibliography entries remain the author's requested
`\nb{todo: cite the dataset}` placeholders.

## Evidence used for the results

| Dataset / experiment | Evidence location | Status used in the draft |
| --- | --- | --- |
| SIPP, k=4, T=12, n=24038 | `outputs/sipp/k=4_T=12_n=24038/` | Completed; numerical L-infinity and qualitative L1 comparisons |
| London binary, k=16, T=500, n=155 | `outputs/london_smartmeter_binary/k=16_T=500_n=155/` | Completed; numerical L-infinity and qualitative L1 comparisons |
| Artificial binary, k=16, T=200, n=10000 | `outputs_old/demo/` | Earlier run; qualitative reference for the requested T=500 run |
| Artificial categorical, k=4, T=200, n=2000 | `outputs_old/categorical_demo/` | Earlier run; qualitative reference for the requested T=500 run |
| London categorical, k=4, T=200, n=162 | `outputs_old/london_smartmeter_categorical/k=4_T=200_n=162/` | Earlier run; qualitative reference for T=500, n=155 |
| Artificial binary horizon sweep, n=2000 | `outputs_old/T_scaling/` | All 50 horizons for k=4 and k=8; T=50,60,70,80,90 for k=16 |

For fixed runs, numerical L-infinity comparisons come from
`csv/error_by_length_summary.csv` and `csv/error_max_string_by_time_trials.csv`.
The L1 comparisons were checked against the saved L1 figures; the CSV exports
do not supply their numerical coordinates. No precise L1 values were inferred
from pixels.

The horizon means were recomputed from `demo_t_scaling_trials.csv` and checked
against `demo_t_scaling_summary.csv`: 210 mechanism/configuration means from
10,500 trial records, with maximum discrepancy below 3e-16. All these recorded
runs returned outputs. The overlapping current results agree with the older
files.

The stored horizon populations provide an additional mathematical comparison:

| k | Minimum padded population / n | Lower bound on normalized L1 error |
| --- | --- | --- |
| 4 | 3.386 | 2.386 |
| 8 | 46.694 | 45.694 |
| 16 | 14476.7115 | 14475.7115 |

These values come from `demo_t_scaling_tracking.csv`. A nonnegative count
vector with population `n_star` has normalized L1 error at least
`abs(n_star - n) / n`. Algorithm 1 preserves `n`, giving L1 error at most 2.
Thus its L1 error is smaller at every stored horizon configuration. This proves
an ordering; it does **not** reconstruct measured L1 curves or their growth rate.

## Work remaining before inserting final figures

1. Check the artificial and categorical comparisons against the requested
   T=500 runs. The draft explicitly attributes the current qualitative
   comparisons to the earlier runs; no older numerical values are presented as
   measurements at T=500.
2. Complete the k=16 horizon sweep and the n=20000 configurations. The draft
   makes no numerical claim about missing configurations and does not claim
   that the existing data demonstrate an exact square-root or logarithmic law.
3. Retain and save the L1 horizon statistic in the runner before creating its
   figures. The current horizon outputs save only L-infinity values. The
   manuscript specifies the intended L1 metric and labels the population-based
   comparison as a deduction rather than a measured curve.
4. Before inserting existing plot images, update their displayed formulas to
   use the preliminaries' raw signed `e` and show `1/n` explicitly. The numeric
   data already use the requested normalization; some existing plot labels
   assume `e` was normalized instead. This review changed the manuscript only.

The draft contains six figure placeholders, one per norm and plot type, without
prescribing a multi-panel layout. Static checks passed for balanced braces and
environments, unique figure labels, and resolved local references. A PDF build
was not run because this workspace has no LaTeX compiler or full manuscript
preamble. The expected external references are `alg:continual`,
`alg:categorical`, and `sec:categorical`.
