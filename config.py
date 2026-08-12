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
DEMO_INITIAL_ONE_PROBABILITY = 0.20
DEMO_ZERO_TO_ONE_PROBABILITY = 0.30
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
N_TRIALS = 50    # Independent runs; Bun et al. use 1000.
RANDOM_SEED = 2025  # Reproduces data generation and mechanism randomness.

# False: preserve the original experiment on one fixed dataset.
# True: generate N_DATASETS independent demo panels once, then average their
# separately computed error metrics within each algorithm trial.
MULTI_DATASET_MODE = True
N_DATASETS = 5  # Used only when MULTI_DATASET_MODE is True.

# Bun fixed-window padding per length-K bin:
# "corrected": our paper's sufficient bound for nonnegative reconciliation.
# "bun-original": Bun et al.'s form, recalibrated to replace-one adjacency.
# "fixed": the manually specified FIXED_PADDING_PER_BIN value.
PADDING_RULE = "corrected"
FIXED_PADDING_PER_BIN = None

# Window sizes included in the padding plot; values above HORIZON are skipped.
PADDING_K_VALUES = list(range(1, 17))

# Padding-inclusive Bun counts can be included in the error plots.
# This uses |released padded count - true count| / n, so every plotted
# mechanism has the same original-population denominator. Bun et al.'s
# paper instead studies |p/n* - C/n| for the raw synthetic-data proportions;
# select "paper-proportion" below to evaluate that distinct estimand instead.
RAW_BASELINE_ESTIMAND = "normalized-count"
# Valid choices: "normalized-count" or "paper-proportion".

# Each switch controls related error outputs over times t = K,...,T.
# For a successful trial r, dataset d, time t, and length-ell string s, let
#   e[r,d,t,s] = |estimated_count[r,d,t,s] - true_count[d,t,s]| / n.
# estimated_count is the released count for Algorithm 1 or Our Private
# Synopsis, the padded count for the raw baseline, or the padding-subtracted
# count for the debiased baseline.
# Here R is the number of successful logical trials and s ranges over
# {0,1}^ell. In multi-dataset mode, each displayed per-trial metric is first
# computed separately on every dataset, then averaged over d. A trial is kept
# only when that mechanism succeeds on all N_DATASETS panels.
# Let D be N_DATASETS in multi-dataset mode and 1 otherwise. For the
# paper-proportion raw baseline only, e[r,d,t,s] is instead
#   |released_padded_count[r,d,t,s] / n_star - true_count[d,t,s] / n|.

# E_ell = (1/R) sum_r (1/D) sum_d max_{K<=t<=T}
#         max_{s in {0,1}^ell} e[r,d,t,s].
EVALUATE_AVERAGE_TRIALS_REST_MAX = True

# E_ell = (1/R) sum_r (1/D) sum_d max_{K<=t<=T}
#         ((1/2^ell) sum_{s in {0,1}^ell} e[r,d,t,s]).
EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS = True

# E_ell = (1/(R*D*(T-K+1)*2^ell)) sum_r sum_d sum_{t=K}^T
#         sum_{s in {0,1}^ell} e[r,d,t,s].
EVALUATE_ALL_AVERAGE = True

# The strip and violin plots show the across-trial distributions of
#   M[r,ell] = (1/D) sum_d max_{K<=t<=T}
#              max_{s in {0,1}^ell} e[r,d,t,s]
# and
#   A[r,ell] = (1/(D*(T-K+1))) sum_d sum_{t=K}^T
#              max_{s in {0,1}^ell} e[r,d,t,s].
EVALUATE_TRIAL_VARIABILITY = True

# Vertical scale for the two error-plot families. False uses the
# default linear axis. True uses log, or symmetric-log if an error is zero.
PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE = False
PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE = True

# ---------------------------------------------------------------------------
# Algorithms shown in each plot family
# ---------------------------------------------------------------------------
# Algorithms included in each family of error figures. Remove entries to hide
# a mechanism from that family; the order here is also the legend order. These
# lists affect plots only; every mechanism is still run and written to CSV.
private_synopsis_plot_options = [
    "bun_et_al_debiased",
    "algorithm_1_ours",
    "our_private_synopsis",
]
# Valid entries: bun_et_al_debiased, algorithm_1_ours,
# and our_private_synopsis.

synthetic_dataset_plot_options = [
    "bun_et_al_padding_included",
    # "bun_et_al_debiased",
    "algorithm_1_ours",
]
# Valid entries: bun_et_al_padding_included, bun_et_al_debiased,
# and algorithm_1_ours.
# bun_et_al_padding_included uses the estimator selected above by
# RAW_BASELINE_ESTIMAND.

# At each selected ell and time t, show the across-trial distribution of the
# error averaged over all length-ell strings. None chooses representative
# processed lengths when Our Private Synopsis is plotted; for K=16 this gives
# [1, 4, 16].
EVALUATE_TIME_VARIABILITY = True
TIME_VARIABILITY_ELL_VALUES = None

# ---------------------------------------------------------------------------
# Results are separated by dataset and evaluation mode under OUTPUT_ROOT.
# ---------------------------------------------------------------------------
OUTPUT_ROOT = ROOT / "outputs"
DATASET_OUTPUT_DIR = OUTPUT_ROOT / DATASET_MODE.strip().lower()
OUTPUT_DIR = (
    DATASET_OUTPUT_DIR / "multi_dataset"
    if MULTI_DATASET_MODE
    else DATASET_OUTPUT_DIR
)
CSV_OUTPUT_DIR = OUTPUT_DIR / "csv"
PRIVATE_SYNOPSIS_OUTPUT_DIR = OUTPUT_DIR / "private_synopsis"
PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR = OUTPUT_DIR / "private_synthetic_data"
PADDING_FIGURE = "padding_size_vs_k.png"
AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE = (
    "error_average_trials_rest_max_vs_string_length.png"
)
AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_ERROR_FIGURE = (
    "error_average_trials_max_time_average_strings_vs_string_length.png"
)
ALL_AVERAGE_ERROR_FIGURE = "error_all_average_vs_string_length.png"
MAX_TIME_MAX_STRING_TRIAL_STRIP_FIGURE = (
    "error_trial_strip_vs_string_length.png"
)
MAX_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE = (
    "error_trial_violin_vs_string_length.png"
)
AVERAGE_TIME_MAX_STRING_TRIAL_STRIP_FIGURE = (
    "error_average_time_max_string_trial_strip_vs_string_length.png"
)
AVERAGE_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE = (
    "error_average_time_max_string_trial_violin_vs_string_length.png"
)
TIME_AVERAGE_STRING_TRIAL_VIOLIN_FIGURE_TEMPLATE = (
    "error_average_string_trial_violin_ell_{ell}_vs_time.png"
)
SAVE_CSV_RESULTS = True
FIGURE_DPI = 300  # Resolution of saved PNG figures.
