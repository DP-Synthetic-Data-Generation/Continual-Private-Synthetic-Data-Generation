"""Edit this file, then run main.py in VS Code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# "sipp": 2021 SIPP household-poverty panel (at most 12 months).
# "matrix": preprocessed binary users-by-time matrix.
# "demo": reproducible binary Markov panel.
DATASET_MODE = "demo"

# Input file for sipp/matrix mode; ignored in demo mode.
DATASET_PATH = ROOT / "pu2021.csv"

# Download the public SIPP archive when its input file is missing.
AUTO_DOWNLOAD_SIPP = False

# SIPP rows processed per chunk; smaller values reduce peak memory.
SIPP_CHUNK_ROWS = 250_000

# Optional reproducible user subsample; None keeps all users.
MAX_USERS = None

# Demo population size and Markov transition probabilities.
DEMO_N_USERS = 2000
DEMO_INITIAL_ONE_PROBABILITY = 0.10
DEMO_ZERO_TO_ONE_PROBABILITY = 0.02
DEMO_ONE_TO_ONE_PROBABILITY = 0.95

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------
# Demo generates this many steps; matrix uses this many leading columns.
# SIPP requires 1 <= HORIZON <= 12; None uses the full matrix/SIPP horizon.
HORIZON = 30

# Maximum suffix length and Bun et al. window size; require 1 <= K <= HORIZON.
# For a clear, tractable demo at 20 <= T <= 30, use
# max(12, ceil(T/2)) <= K <= min(16, T-2).
K = 16

# Evaluated query lengths; None uses every ell in {1, ..., K}.
# Short-query demo plots are clearest when max(ELL_VALUES) <= K - 10.
ELL_VALUES = None

RHO = 0.05       # Total zCDP privacy budget.
BETA = 0.05      # Failure probability in the padding guarantee.
DELTA = 1e-6      # Used only for the reported (epsilon, delta)-DP conversion.
N_TRIALS = 250    # Independent runs; Bun et al. use 1000.
RANDOM_SEED = 2025  # Reproduces data generation and mechanism randomness.

# Bun fixed-window padding per length-K bin:
# "corrected": our paper's sufficient bound for nonnegative reconciliation.
# "bun-original": Bun et al.'s form, recalibrated to replace-one adjacency.
# "fixed": the manually specified FIXED_PADDING_PER_BIN value.
PADDING_RULE = "corrected"
FIXED_PADDING_PER_BIN = None

# Window sizes included in the padding plot; values above HORIZON are skipped.
PADDING_K_VALUES = list(range(1, 17))

# Include padding-inclusive Bun counts in the shared normalized-error plots.
# This uses |released padded count - true count| / n, so every plotted
# mechanism has the same original-population denominator. Bun et al.'s
# paper instead studies |p/n* - C/n| for the raw synthetic-data proportions;
# select "paper-proportion" below to evaluate that distinct estimand instead.
INCLUDE_RAW_BASELINE = True
RAW_BASELINE_ESTIMAND = "normalized-count"
# Valid choices: "normalized-count" or "paper-proportion".

# Each switch controls one error summary and figure over times t = K,...,T.
# For a successful trial r, time t, and length-ell string s, let
#   e[r,t,s] = |estimated_count[r,t,s] - true_count[t,s]| / n.
# estimated_count is the released count for Algorithm 1, the padded count for
# the raw baseline, and the padding-subtracted count for the debiased baseline.
# Here R is the number of successful trials and s ranges over {0,1}^ell.
# For the paper-proportion raw baseline only, e[r,t,s] is instead
#   |released_padded_count[r,t,s] / n_star - true_count[t,s] / n|.

# E_ell = max_{1<=r<=R} max_{K<=t<=T} max_{s in {0,1}^ell} e[r,t,s].
EVALUATE_ALL_MAX = True

# E_ell = (1/R) sum_{r=1}^R max_{K<=t<=T}
#         max_{s in {0,1}^ell} e[r,t,s].
EVALUATE_AVERAGE_TRIALS_REST_MAX = True

# E_ell = (1/R) sum_{r=1}^R max_{K<=t<=T}
#         ((1/2^ell) sum_{s in {0,1}^ell} e[r,t,s]).
EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS = True

# E_ell = (1/(R*(T-K+1)*2^ell)) sum_{r=1}^R sum_{t=K}^T
#         sum_{s in {0,1}^ell} e[r,t,s].
EVALUATE_ALL_AVERAGE = True

# E_t = max_{1<=r<=R} max_{ell in ELL_VALUES}
#       max_{s in {0,1}^ell} e[r,t,s].
EVALUATE_WORST_CASE_OVER_TIME = True

# M[r,ell] = max_{K<=t<=T} max_{s in {0,1}^ell} e[r,t,s]; the plots show
# the distribution of M[r,ell] across successful trials r.
EVALUATE_TRIAL_VARIABILITY = True

# ---------------------------------------------------------------------------
# Results are separated by dataset mode under OUTPUT_ROOT.
# ---------------------------------------------------------------------------
OUTPUT_ROOT = ROOT / "outputs"
OUTPUT_DIR = OUTPUT_ROOT / DATASET_MODE.strip().lower()
PADDING_FIGURE = "padding_size_vs_k.png"
ALL_MAX_ERROR_FIGURE = "error_all_max_vs_string_length.png"
AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE = (
    "error_average_trials_rest_max_vs_string_length.png"
)
AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_ERROR_FIGURE = (
    "error_average_trials_max_time_average_strings_vs_string_length.png"
)
ALL_AVERAGE_ERROR_FIGURE = "error_all_average_vs_string_length.png"
WORST_CASE_OVER_TIME_ERROR_FIGURE = "error_worst_case_over_time.png"
TRIAL_VARIABILITY_ERROR_FIGURE = (
    "error_trial_variability_vs_string_length.png"
)
TRIAL_STRIP_ERROR_FIGURE = "error_trial_strip_vs_string_length.png"
TRIAL_VIOLIN_ERROR_FIGURE = "error_trial_violin_vs_string_length.png"
TRIAL_PERCENTILE_BAND_ERROR_FIGURE = (
    "error_trial_percentile_band_vs_string_length.png"
)
SAVE_CSV_RESULTS = True
FIGURE_DPI = 300  # Resolution of saved PNG figures.
