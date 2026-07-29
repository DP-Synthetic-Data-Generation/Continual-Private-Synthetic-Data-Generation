"""Edit this file, then run main.py in VS Code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# "sipp"   : US Census SIPP household-poverty dataset (12 time steps).
# "matrix" : A preprocessed binary .npy, .npz, or CSV matrix (users x time).
# "demo"   : A generated binary Markov dataset for a quick smoke test.
DATASET_MODE = "sipp"
DATASET_PATH = ROOT / "pu2021.csv"
AUTO_DOWNLOAD_SIPP = False

# Number of SIPP rows read at a time. Lower this if the loader still uses too
# much memory; raise it if you have extra RAM and want faster preprocessing.
SIPP_CHUNK_ROWS = 250_000

# Set to an integer for faster development runs; use None for the full dataset.
MAX_USERS = None

# Demo-only settings.
DEMO_N_USERS = 2000
# Markov-model probabilities for demo data: the chance a user starts in state 1,
# transitions from 0 to 1, and remains in state 1 at the next time step.
DEMO_INITIAL_ONE_PROBABILITY = 0.10
DEMO_ZERO_TO_ONE_PROBABILITY = 0.02
DEMO_ONE_TO_ONE_PROBABILITY = 0.95

# ---------------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------------
# Number of time steps. Demo mode generates exactly this many; matrix mode uses
# this many leading columns. SIPP supports only values from 1 through 12.
# None uses the full input horizon in matrix/SIPP mode and is invalid for demo.
HORIZON = 12

# An 11-month rolling window leaves two end-of-year release times and gives the
# clearest reproducible SIPP advantage for the current-month (ell=1) query.
K = 3

# Query string lengths ell. None means every ell in {1, ..., K}.
# The actual SIPP crossover is narrow: ours is clearly better at ell=1 and
# approximately tied at ell=2; Bun remains better for ell >= 3.
ELL_VALUES = None

RHO = 0.05       # zCDP budget
BETA = 0.05       # failure probability used by the padding bound
DELTA = 1e-6      # only used to report the equivalent (epsilon, delta)-DP value
N_TRIALS = 50     # use 1000 to match the repetition count in Bun et al.
RANDOM_SEED = 2025

# Padding rule for Algorithm 2:
#   "corrected"    -> bound from the correction section of your paper
#   "bun-original" -> form stated in Bun et al., recalibrated here for the
#                     paper's replace-one adjacency and the configured rho
#   "fixed"        -> use FIXED_PADDING_PER_BIN
PADDING_RULE = "corrected"
FIXED_PADDING_PER_BIN = None

# Values of k used in the Padding Size vs. k plot.
PADDING_K_VALUES = list(range(1, 13))

# Compare against the public debiasing correction. The raw padded curve answers
# a different question and compresses the debiased curves on the y-axis.
INCLUDE_RAW_BASELINE = False

# Error definitions. Disable any definition to skip its evaluation and figure.
# All definitions use the common comparison times t in {K, ..., horizon}.
EVALUATE_ALL_MAX = True
EVALUATE_AVERAGE_TRIALS_REST_MAX = True
EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS = True
EVALUATE_ALL_AVERAGE = True
EVALUATE_WORST_CASE_OVER_TIME = True

# ---------------------------------------------------------------------------
# Outputs (saved beside the source files by default). Each dataset mode gets a
# separate subdirectory so runs on different datasets cannot overwrite one
# another.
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
SAVE_CSV_RESULTS = True
FIGURE_DPI = 300
