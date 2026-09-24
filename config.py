"""Edit this file, then run main.py in VS Code."""

from pathlib import Path

from data_loader import normalize_dataset_identifier

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# Stable dataset identifier and output-directory name. Built-in identifiers are
# "sipp", "london_smartmeter_binary", "london_smartmeter_categorical",
# "assistments_2009_2010_binary", "sec_insider_2025_binary", "matrix", "demo",
# "categorical_matrix", and "categorical_demo". For a new source, use a new
# identifier and set DATASET_LOADER to a translation-layer
# DatasetLoaderSpec (see README.md).
DATASET_MODE = "assistments_2009_2010_binary"

# None selects the built-in loader named by DATASET_MODE. A future dataset can
# assign a callable or data_loader.DatasetLoaderSpec here. Use the spec's
# data_kind and alphabet metadata for a categorical source.
DATASET_LOADER = None

# Input file for sipp, matrix, or categorical_matrix mode; ignored by the two
# generated demo modes, ASSISTments, SEC, and both London smart-meter modes.
DATASET_PATH = ROOT / "pu2021.csv"

# Download the public SIPP archive when its input file is missing.
AUTO_DOWNLOAD_SIPP = False

# SIPP rows processed per chunk; smaller values reduce peak memory.
SIPP_CHUNK_ROWS = 250_000

# Corrected, collapsed ASSISTments Skill Builder CSV. Each student contributes
# their first HORIZON chronological eligible interactions; shorter histories
# are excluded, never padded. Skill labels do not enter the binary panel.
ASSISTMENTS_PATH = (
    ROOT / "data" / "assistments_2009_2010"
    / "skill_builder_data_corrected_collapsed.csv"
)
# True keeps main problems (original=1); False also includes scaffolding.
# This filtering happens before the per-student horizon requirement.
ASSISTMENTS_ORIGINAL_ONLY = True

# Keep the four quarterly ZIPs here, with their original filenames:
# 2025q1_form345.zip, ..., 2025q4_form345.zip. No extraction is needed.
# One row per reporting owner CIK, including people and organizations.
# Original Form 4, one owner per filing, non-derivative P=1 / S=0 only.
# HORIZON counts transaction records, not days; shorter histories are excluded.
SEC_INSIDER_DATA_DIR = ROOT / "data" / "sec_insider_transactions_2025"
SEC_INSIDER_YEAR = 2025  # Quarterly filing releases, not a transaction-date filter.

# London smart-meter partition files. Matching CSV files are combined without
# recursively scanning subdirectories, so this can select one partition or a
# collection without changing the shared experiment pipeline.
LONDON_SMARTMETER_DATA_DIR = ROOT / "data" / "london_smartmeter"
LONDON_SMARTMETER_FILE_PATTERN = "LCL-June2015v2_*.csv"
LONDON_SMARTMETER_CALIBRATION_START = "2013-01-01"
LONDON_SMARTMETER_CALIBRATION_END = "2013-01-31"
LONDON_SMARTMETER_EVALUATION_START = "2013-02-01"
LONDON_SMARTMETER_EVALUATION_END = "2013-03-02"
LONDON_SMARTMETER_TARIFF = "Std"
# Source rows processed per chunk; smaller values reduce peak memory.
LONDON_SMARTMETER_CHUNK_ROWS = 250_000
# london_smartmeter_categorical uses the ordered alphabet 0, ..., d-1. For
# each household, quantiles j/d over all calibration half-hour readings split
# each evaluation half-hour reading into d bins; equality with a threshold
# stays in the lower bin. Setting d=2 exactly recovers the binary translation.
LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE = 4

# Optional reproducible user subsample; None keeps all users.
# ASSISTments main-problem presets for fixed_k or k_sweep (change BOTH values):
#   Larger population: MAX_USERS = 946, HORIZON = 65
#   Longer histories:  MAX_USERS = 100, HORIZON = 548
# Students first need at least HORIZON interactions; MAX_USERS then caps the
# eligible population. These are the largest horizons supporting each n.
# SEC 2025 presets (change BOTH MAX_USERS and HORIZON):
#   Larger population: MAX_USERS = 500, HORIZON = 26  (508 eligible owners)
#   Initial run:       MAX_USERS = 200, HORIZON = 50  (212 eligible owners)
#   Longer histories:  MAX_USERS = 100, HORIZON = 84  (102 eligible owners)
# The largest supported T for n=200 is 51; for n=500 it is 26, for n=100, 84.
# MAX_USERS is a cap after the horizon filter, with reproducible random sampling.
MAX_USERS = 100

# Demo population size and Markov transition probabilities.
DEMO_N_USERS = 10000
DEMO_INITIAL_ONE_PROBABILITY = 0.8
DEMO_ZERO_TO_ONE_PROBABILITY = 0.08
DEMO_ONE_TO_ONE_PROBABILITY = 0.98

# categorical_demo uses integer categories 0, ..., d-1. Initial categories are
# uniform. At later times a user stays in the same category with the configured
# probability; otherwise it moves uniformly to one of the other categories.
CATEGORICAL_DEMO_N_USERS = 2000
CATEGORICAL_ALPHABET_SIZE = 4
CATEGORICAL_DEMO_STAY_PROBABILITY = 0.90

# Optional ordered alphabet for categorical_matrix. None infers the alphabet in
# stable first-seen order after HORIZON/MAX_USERS processing. Set an explicit
# sequence to retain absent categories or control their encoding order.
CATEGORICAL_ALPHABET = None

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------
# "fixed_k": run the existing experiment once with K and ELL_VALUES.
# "k_sweep": run each K_SWEEP_VALUES entry from scratch with ell = k and use
#             k as the x-axis.
# "t_scaling": run the configurable population/window/horizon sweep below.
EXPERIMENT_MODE = "fixed_k"

# True runs only the T-scaling experiment, without changing EXPERIMENT_MODE.
# False uses EXPERIMENT_MODE as usual. Leave EXPERIMENT_MODE at "fixed_k" or
# "k_sweep" to enable/disable T scaling using this switch alone.
RUN_T_SCALING = False

# T-scaling settings are independent of HORIZON, K, K_SWEEP_VALUES, ELL_VALUES,
# N_TRIALS, MAX_USERS, and the demo population sizes used by other experiments.
# Every requested population must fit the largest requested horizon. SEC 2025:
# n=200 permits T<=51; n=500 permits T<=26; n=100 permits T<=84.
# ASSISTments: n=100 permits T<=548, or n=946 permits T<=65.
# These are editable defaults; any nonempty unique positive integer lists are
# supported, provided each k <= every T and the selected dataset is large enough.
T_SCALING_T_VALUES = list(range(50, 501, 50)) 
T_SCALING_K_VALUES = [2, 3, 4]
# The supplied SEC archives retain 212 owners at T=50.
# Every horizon uses prefixes of the same cohort selected at maximum T.
T_SCALING_N_VALUES = [946]
T_SCALING_N_TRIALS = 10
T_SCALING_Y_SCALE = "linear"  # "linear" or "log"; T always uses a linear axis.
# Uses DATASET_MODE and its existing source settings, privacy/padding settings,
# random seed, and multi-dataset settings. Binary algorithm selections use the
# existing plot-option lists below; categorical modes use all three mechanisms.
# Only ell=k is evaluated: average over trials of maximum normalized absolute
# count error over patterns and times k,...,T. Every denominator is the original
# n, including Bun's padded output; RAW_BASELINE_ESTIMAND applies to other modes.
# CSVs also retain maximum-over-time L1 error from the same mechanism releases.
# SIPP needs T <= 12. Categorical alphabets larger than binary generally require
# much smaller k than these binary defaults because their domains grow as d**k.

# Demo modes generate this many steps; matrix and London modes use this many
# leading columns. Each London column is one half-hour, so HORIZON = 100 means
# the first 100 evaluation half-hours. SIPP requires 1 <= HORIZON <= 12; None
# uses the full translated horizon. ASSISTments requires an explicit positive
# HORIZON, measured in eligible problem interactions per student. The supplied
# corrected file supports T<=973 with main problems only (n decreases with T).
# SEC also requires an explicit positive HORIZON, measured in retained P/S
# records per owner. Its maximum is 2013 for n=1; see the n/T presets above.
HORIZON = 548
# Fixed-mode maximum suffix length in original data steps and, for binary data,
# the Bun et al. window size; require 1 <= K <= HORIZON. k_sweep uses
# K_SWEEP_VALUES instead. A categorical alphabet of size d expands this to an
# internal binary window ceil(log2(d)) * K, so keep categorical K small.
# For a clear, tractable binary demo at 20 <= T <= 30, use
# max(12, ceil(T/2)) <= K <= min(16, T-2).
K = 16

# Window/pattern lengths evaluated in k_sweep mode. Each value is run as an
# independent experiment with K = ell = value and the configured HORIZON.
# None automatically selects up to 10 consecutive values ending near the
# encoded log2(n) boundary: ceil(log2(n)) + 1 for binary data, divided by
# ceil(log2(d)) and rounded up for categorical data. Categorical metrics still
# have d^k bins, so prefer a short explicit list when this is too expensive.
K_SWEEP_VALUES = None

# Fixed-mode query lengths; None uses every ell in {1, ..., K}.
# Short-query demo plots are clearest when max(ELL_VALUES) <= K - 10.
ELL_VALUES = None

RHO = 0.05       # Total zCDP privacy budget.
BETA = 0.05      # Binary padding failure probability; also used by the
                 # experimental direct categorical padding extrapolation.
DELTA = 1e-6      # Used only for the reported (epsilon, delta)-DP conversion.
N_TRIALS = 50   # Independent runs; Bun et al. use 1000.
RANDOM_SEED = 2025  # Reproduces data generation and mechanism randomness.

# False: preserve the original experiment on one fixed dataset.
# True: request N_DATASETS independent panels from a loader whose
# DatasetLoaderSpec declares supports_independent_draws=True, then average their
# separately computed error metrics within each algorithm trial.
MULTI_DATASET_MODE = False
N_DATASETS = 5  # Used only when MULTI_DATASET_MODE is True.

# Bun fixed-window padding per length-K bin. The categorical black-box
# baseline applies this after expanding its window and horizon to b*k and b*T.
# The direct categorical extension applies the corresponding native d-ary
# extrapolation over d**K bins at the original categorical horizon. That
# extrapolation is experimental: Bun et al. do not prove a d-way padding bound.
# "corrected": our paper's sufficient binary bound. Its direct categorical
#              analogue replaces the binary domain term K by K*log(d).
# "bun-original": Bun et al.'s form, recalibrated to replace-one adjacency;
#                 the direct analogue replaces 2**K by d**K.
# "fixed": the manually specified FIXED_PADDING_PER_BIN value.
PADDING_RULE = "corrected"
FIXED_PADDING_PER_BIN = None

# Padding-inclusive Bun counts can be included in the error plots.
# This uses |released padded count - true count| / n, so every plotted
# mechanism has the same original-population denominator. Bun et al.'s
# paper instead studies |p/n* - C/n| for the raw synthetic-data proportions;
# select "paper-proportion" below to evaluate that distinct estimand instead
# in the other error plots. Pattern-error distributions always divide count
# errors by the original n, as do T-scaling plots.
RAW_BASELINE_ESTIMAND = "normalized-count"
# Valid choices: "normalized-count" or "paper-proportion".

# Each switch controls related error outputs over times t = K,...,T.
# For a successful trial r, dataset d, time t, and length-ell string s, let
#   e[r,d,t,s] = true_count[d,t,s] - estimated_count[r,d,t,s],
#   a[r,d,t,s] = |e[r,d,t,s]| / n.
# Thus e is the paper's signed, unnormalized count error; plot equations
# show 1/n explicitly, and a denotes the normalized absolute metric below.
# estimated_count is the released count for Algorithm 1 or the sparse private
# synopsis, the padded count for the raw baseline, or the padding-subtracted
# count for the potentially negative baseline.
# Here R is the number of successful logical trials. The pattern s ranges over
# {0,1}^ell for binary data and the d^ell alphabet strings for categorical
# data. In multi-dataset mode, each displayed per-trial metric is first computed
# separately on every dataset, then averaged over d. A trial is kept only when
# that mechanism succeeds on all N_DATASETS panels.
# Let D be N_DATASETS in multi-dataset mode and 1 otherwise. For the
# paper-proportion raw baseline only, a[r,d,t,s] is instead
#   |released_padded_count[r,d,t,s] / n_star - true_count[d,t,s] / n|.

# E_ell = (1/R) sum_r (1/D) sum_d max_{K<=t<=T}
#         max_{s in domain^ell} a[r,d,t,s].
EVALUATE_AVERAGE_TRIALS_REST_MAX = True

# The strip and violin plots show the across-trial distributions of
#   M[r,ell] = (1/D) sum_d max_{K<=t<=T}
#              max_{s in domain^ell} a[r,d,t,s]
# and
#   A[r,ell] = (1/(D*(T-K+1))) sum_d sum_{t=K}^T
#              max_{s in domain^ell} a[r,d,t,s].
EVALUATE_TRIAL_VARIABILITY = True

# Vertical scales for error figures. False uses the default linear axis. True
# uses log, or symmetric-log if an error is zero.
PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE = False
PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE = False
# Vertical scale for the categorical mechanisms' error figures.
CATEGORICAL_PLOTS_USE_LOG_SCALE = False

# ---------------------------------------------------------------------------
# Algorithms shown in each plot family
# ---------------------------------------------------------------------------
# Binary algorithms included in each family of error figures. Categorical runs
# ignore both lists and plot all three categorical mechanisms: Algorithm 1
# through the binary reduction, Bun through the binary reduction, and the
# direct d-ary Bun extension. Remove entries to hide a binary
# mechanism from that family; order is also the legend order.
# In fixed_k these lists affect plots only and every mechanism is still run.
# In k_sweep their deduplicated union determines which mechanisms run, while
# each list independently determines the lines in its own figure family.
private_synopsis_plot_options = [
    # "bun_et_al_debiased",
    # "algorithm_1_ours",
    # "our_private_synopsis",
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
# maximum error over all length-ell strings. None chooses the available lengths
# nearest K/4 and K/2, plus K. When Sparse private synopsis (ours) is plotted,
# the nearest lengths are selected from the lengths it processes.
EVALUATE_TIME_VARIABILITY = True
TIME_VARIABILITY_ELL_VALUES = None

# Plot the distribution of absolute per-pattern count errors divided by the
# original n for every mechanism, regardless of RAW_BASELINE_ESTIMAND.
# First take max_{K<=t<=T} |e[r,d,t,s]|/n separately for every pattern s.
# For each error interval, count patterns whose worst-time error lies in it,
# then average over trials (and datasets in multi-dataset mode).
# All patterns count equally, including
# those absent from the data. Heights sum to 2**ell for binary data or d**ell
# for a categorical alphabet of size d. None chooses distinct available
# lengths near K/4 and K/2, plus K; ell=1 is used only when K=1. Provide a
# list to create one separate figure for each requested ell.
EVALUATE_PATTERN_ERROR_DISTRIBUTION = True
PATTERN_ERROR_DISTRIBUTION_ELL_VALUES = None
# Positive number of equal-width intervals. Edges and linear x-limits cover
# all errors and are shared by the mechanisms within each comparison figure.
# The upper limit is rounded upward to two significant digits (e.g. 438->440);
# an all-zero distribution uses a width of 1/n. Tick labels use automatic
# spacing, without forcing a tick at error 1 or a minimum error range of 1.
PATTERN_ERROR_DISTRIBUTION_BINS = 100

# Two string lengths compared using across-trial mean curves on one time axis.
# None chooses approximately K/2 and K (using processed lengths when Sparse
# private synopsis is selected). Set an explicit two-value list to override.
COMBINED_TIME_VARIABILITY_ELL_VALUES = None

# Scale used only by the combined across-trial mean figure. The default log
# scale uses decimal 1-2-5 ticks and tight data-driven limits.
COMBINED_TIME_Y_SCALE = "linear"  # Valid: linear or log.

# ---------------------------------------------------------------------------
# Results are grouped by dataset and actual experiment parameters. main.py
# resolves OUTPUT_DIR after loading the data and resolving the k sweep, e.g.
# outputs/categorical_demo/k=8_T=30_n=2000/. These derived aliases are updated
# together before any snapshots, CSVs, or figures are saved.
# ---------------------------------------------------------------------------
# OUTPUT_ROOT = ROOT / "outputs"
OUTPUT_ROOT = ROOT / "outputs_paper_v2"
DATASET_OUTPUT_DIR = OUTPUT_ROOT / normalize_dataset_identifier(DATASET_MODE)
EVALUATION_OUTPUT_DIR = (
    DATASET_OUTPUT_DIR / "multi_dataset"
    if MULTI_DATASET_MODE
    else DATASET_OUTPUT_DIR
)
T_SCALING_OUTPUT_DIR = EVALUATION_OUTPUT_DIR / "T_scaling"
OUTPUT_DIR = EVALUATION_OUTPUT_DIR
CSV_OUTPUT_DIR = OUTPUT_DIR / "csv"
DATASET_SNAPSHOT_OUTPUT_DIR = OUTPUT_DIR / "datasets"
# Backward-compatible alias for existing scripts.
DEMO_DATASET_OUTPUT_DIR = DATASET_SNAPSHOT_OUTPUT_DIR
PRIVATE_SYNOPSIS_OUTPUT_DIR = OUTPUT_DIR / "L_inf_private_synopsis"
PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR = OUTPUT_DIR / "L_inf"

# Both error norms share the same parameter run; plot families have distinct
# sibling directories, created only when a figure is actually saved.
L1_DATASET_OUTPUT_DIR = DATASET_OUTPUT_DIR
L1_EVALUATION_OUTPUT_DIR = EVALUATION_OUTPUT_DIR
L1_OUTPUT_DIR = OUTPUT_DIR
L1_PRIVATE_SYNOPSIS_OUTPUT_DIR = OUTPUT_DIR / "L_1_private_synopsis"
L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR = OUTPUT_DIR / "L_1"
K_SWEEP_ERROR_FIGURE = "error_average_trials_rest_max_vs_k.png"
AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE = (
    "error_average_trials_rest_max_vs_string_length.png"
)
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
TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE_TEMPLATE = (
    "error_max_string_trial_violin_ell_{ell}_vs_time.png"
)
COMBINED_TIME_MAX_STRING_MEAN_FIGURE = (
    "error_average_trials_max_string_combined_vs_time.png"
)
L1_K_SWEEP_ERROR_FIGURE = "error_average_trials_max_time_l1_vs_k.png"
L1_AVERAGE_TRIALS_MAX_TIME_ERROR_FIGURE = (
    "error_average_trials_max_time_l1_vs_string_length.png"
)
L1_MAX_TIME_TRIAL_STRIP_FIGURE = (
    "error_max_time_l1_trial_strip_vs_string_length.png"
)
L1_MAX_TIME_TRIAL_VIOLIN_FIGURE = (
    "error_max_time_l1_trial_violin_vs_string_length.png"
)
L1_AVERAGE_TIME_TRIAL_STRIP_FIGURE = (
    "error_average_time_l1_trial_strip_vs_string_length.png"
)
L1_AVERAGE_TIME_TRIAL_VIOLIN_FIGURE = (
    "error_average_time_l1_trial_violin_vs_string_length.png"
)
L1_TIME_TRIAL_VIOLIN_FIGURE_TEMPLATE = (
    "error_l1_trial_violin_ell_{ell}_vs_time.png"
)
L1_COMBINED_TIME_MEAN_FIGURE = (
    "error_average_trials_l1_combined_vs_time.png"
)
PATTERN_ERROR_DISTRIBUTION_FIGURE_TEMPLATE = (
    "error_pattern_distribution_ell_{ell}.png"
)
SAVE_CSV_RESULTS = True
FIGURE_DPI = 300  # Resolution of saved PNG figures.

# Paper figures: captions supply formulas and experiment parameters.
# A compact canvas and larger tick labels remain legible in a three-panel row.
PAPER_PLOT_STYLE = True
PLOT_SHOW_TITLES = False
PLOT_SHOW_PARAMETERS = False
PLOT_SHOW_LEGEND_TITLES = False
PLOT_SHOW_AXIS_LABELS = False
PLOT_FIGURE_SIZE = (6.4, 4.4)
PLOT_TICK_LABEL_SIZE = 18
PLOT_AXIS_LABEL_SIZE = 16
PLOT_LEGEND_LABEL_SIZE = 16
PLOT_MAX_X_TICK_LABELS = 6
PLOT_MAX_Y_TICK_LABELS = 6
