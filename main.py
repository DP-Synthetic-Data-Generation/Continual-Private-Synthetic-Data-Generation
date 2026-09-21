"""Run this file after editing config.py."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from decimal import Decimal, ROUND_CEILING
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

import config
from algorithms import (
    bun_blackbox_categorical,
    private_synopsis_processed_lengths,
    run_algorithm_1,
    run_algorithm_2,
    run_our_private_synopsis,
    suffix_histograms,
)
from categorical_algorithms import (
    categorical_suffix_histograms,
    run_bun_direct_categorical,
    run_categorical_algorithm,
)
from data_loader import (
    CATEGORICAL_DATA_KIND,
    DatasetLoaderSpec,
    configured_dataset_loader,
    load_with_dataset_loader,
    normalize_dataset_identifier,
    resolve_categorical_alphabet,
)
from metrics import (
    AVERAGE_TRIALS_REST_L1,
    AVERAGE_TRIALS_REST_MAX,
    PATTERN_ERROR_DISTRIBUTION,
    TIME_VARIABILITY,
    TRIAL_VARIABILITY,
    average_error_rows_across_datasets,
    categorical_padding_per_bin,
    categorical_privacy_table,
    evaluate_categorical_error_metrics,
    evaluate_error_metrics,
    padding_per_bin,
    privacy_table,
    summarize_error_by_length,
    summarize_l1_error_by_length,
    summarize_pattern_error_distribution,
    summarize_trial_variability,
    tracking_record,
)

from output_paths import family_directory, run_directory
from plot_labels import algorithm_label

OUR_COLOR = "tab:orange"
OUR_PRIVATE_SYNOPSIS_COLOR = "tab:green"
BUN_COLOR = "tab:blue"
BUN_RAW_COLOR = "tab:cyan"
BUN_DIRECT_CATEGORICAL_COLOR = "#1f4e8c"
COMBINED_METHOD_COLORS = {
    "ours": OUR_COLOR,
    "bun": BUN_RAW_COLOR,
    "bun-direct": BUN_DIRECT_CATEGORICAL_COLOR,
    "bun-debiased": BUN_COLOR,
    "synopsis": OUR_PRIVATE_SYNOPSIS_COLOR,
}
COMBINED_LENGTH_LINESTYLES = ("--", "-")
COMBINED_METHOD_MARKERS = {
    "ours": "o",
    "bun": "s",
    "bun-direct": "D",
    "bun-debiased": "D",
    "synopsis": "^",
}
COMBINED_METHOD_ZORDERS = {
    "ours": 2.0,
    "bun": 3.0,
    "bun-direct": 3.25,
    "bun-debiased": 3.5,
    "synopsis": 2.5,
}
ERROR_PLOT_TITLE_PAD = 16
# Forty horizontal integer labels are still crowded on the 9-inch time plots,
# especially once t has three or more digits.  Twenty keeps them readable.
MAX_TIME_X_TICKS = 20
MAX_COMBINED_TIME_X_TICKS = 10
RAW_BASELINE_MODES = {
    "normalized-count": "bun-raw",
    "paper-proportion": "bun-raw-proportion",
}
PRIVATE_SYNOPSIS_OPTION_MODES = {
    "bun_et_al_debiased": "bun-debiased",
    "algorithm_1_ours": "ours",
    "our_private_synopsis": "our-private-synopsis",
}
SYNTHETIC_DATASET_OPTION_MODES = {
    "bun_et_al_padding_included": "bun-padding-included",
    "bun_et_al_debiased": "bun-debiased",
    "algorithm_1_ours": "ours",
}
CATEGORICAL_EVALUATION_MODE = "categorical"
BUN_BLACKBOX_CATEGORICAL_MODE = "bun_blackbox_categorical"
BUN_DIRECT_CATEGORICAL_MODE = "bun_direct_categorical"
CATEGORICAL_EVALUATION_MODES = (
    CATEGORICAL_EVALUATION_MODE,
    BUN_BLACKBOX_CATEGORICAL_MODE,
    BUN_DIRECT_CATEGORICAL_MODE,
)
CATEGORICAL_COMPARISON_KEY = "categorical_private_synthetic_data"

# The normalized-count padding-inclusive baseline shares the left axis with
# ours. Only the optional paper-proportion estimand needs a separate scale.
RAW_ERROR_MODES = frozenset({"bun-raw-proportion"})
DATASET_SEED_NAMESPACE = 0xD47A5E7
K_SWEEP_SEED_NAMESPACE = 0x4B535750
FIXED_K_MODE = "fixed_k"
K_SWEEP_MODE = "k_sweep"
T_SCALING_MODE = "t_scaling"
VALID_EXPERIMENT_MODES = frozenset({FIXED_K_MODE, K_SWEEP_MODE, T_SCALING_MODE})
DEFAULT_K_SWEEP_POINT_COUNT = 10
_ACTIVE_CATEGORICAL_ALPHABET: tuple[object, ...] | None = None


def configured_experiment_mode() -> str:
    """Return the validated, normalized experiment mode."""

    run_t_scaling = config.RUN_T_SCALING
    if not isinstance(run_t_scaling, (bool, np.bool_)):
        raise ValueError("RUN_T_SCALING must be boolean")
    if run_t_scaling:
        return T_SCALING_MODE
    value = config.EXPERIMENT_MODE
    if not isinstance(value, str):
        raise ValueError(
            "EXPERIMENT_MODE must be 'fixed_k', 'k_sweep', or 't_scaling'"
        )
    mode = value.strip().lower()
    if mode not in VALID_EXPERIMENT_MODES:
        raise ValueError(
            "EXPERIMENT_MODE must be 'fixed_k', 'k_sweep', or 't_scaling'"
        )
    return mode


def _normalize_k_sweep_values(
    values: list[object] | tuple[object, ...],
    *,
    setting: str,
    horizon: int | None = None,
) -> tuple[int, ...]:
    """Validate sweep points once and return increasing integer values."""

    if not values:
        raise ValueError(f"{setting} must be nonempty")
    k_values: list[int] = []
    for value in values:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value <= 0
        ):
            raise ValueError(f"{setting} must contain only positive integers")
        k_values.append(int(value))
    if len(k_values) != len(set(k_values)):
        raise ValueError(f"{setting} must not contain duplicates")

    ordered = tuple(sorted(k_values))
    if horizon is not None and ordered[-1] > horizon:
        raise ValueError(f"{setting} must be contained in {{1, ..., {horizon}}}")
    return ordered


def automatic_k_sweep_values(
    horizon: int,
    n_users: int,
    bits_per_category: int = 1,
) -> tuple[int, ...]:
    """Choose up to ten values spanning the encoded log2(n) boundary."""

    for name, value in (("horizon", horizon), ("n_users", n_users)):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
            or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer")
    if (
        isinstance(bits_per_category, (bool, np.bool_))
        or not isinstance(bits_per_category, Integral)
        or bits_per_category <= 0
    ):
        raise ValueError("bits_per_category must be a positive integer")

    # For positive integer n, (n - 1).bit_length() is ceil(log2(n)).
    log2_n_ceiling = (int(n_users) - 1).bit_length()
    encoded_boundary = log2_n_ceiling + 1
    bit_width = int(bits_per_category)
    last_k = min(
        int(horizon),
        max(1, (encoded_boundary + bit_width - 1) // bit_width),
    )
    first_k = max(1, last_k - DEFAULT_K_SWEEP_POINT_COUNT + 1)
    return tuple(range(first_k, last_k + 1))


def configured_k_sweep_values(
    horizon: int | None = None,
    n_users: int | None = None,
    bits_per_category: int = 1,
) -> tuple[int, ...] | None:
    """Resolve configured or automatic sweep values in plotting order."""

    values = config.K_SWEEP_VALUES
    if values is None:
        if horizon is None and n_users is None:
            return None
        if horizon is None or n_users is None:
            raise ValueError(
                "Automatic K_SWEEP_VALUES requires horizon and n_users"
            )
        return automatic_k_sweep_values(
            horizon,
            n_users,
            bits_per_category,
        )
    if not isinstance(values, list) or not values:
        raise ValueError("K_SWEEP_VALUES must be None or a nonempty list")
    return _normalize_k_sweep_values(
        values,
        setting="K_SWEEP_VALUES",
        horizon=horizon,
    )


def configured_dataset_count() -> int:
    """Return the number of datasets averaged within each logical trial."""

    return config.N_DATASETS if config.MULTI_DATASET_MODE else 1


def get_dataset_loader() -> DatasetLoaderSpec:
    """Return the configured dataset translation boundary."""

    return configured_dataset_loader(config)


def configured_data_kind() -> str:
    """Return the explicit data domain declared by the configured loader."""

    return get_dataset_loader().data_kind


def is_categorical_experiment() -> bool:
    """Return whether orchestration should use categorical mechanisms."""

    return configured_data_kind() == CATEGORICAL_DATA_KIND


def categorical_bits_per_category(
    datasets: list[np.ndarray] | np.ndarray,
) -> int:
    """Return the bit width used by the configured categorical reduction."""

    alphabet = resolve_experiment_alphabet(datasets)
    return (len(alphabet) - 1).bit_length()


def resolve_experiment_alphabet(
    datasets: list[np.ndarray] | np.ndarray,
) -> tuple[object, ...]:
    """Resolve and retain categorical metadata for this process's run."""

    global _ACTIVE_CATEGORICAL_ALPHABET
    collection = [datasets] if isinstance(datasets, np.ndarray) else datasets
    alphabet = tuple(
        resolve_categorical_alphabet(get_dataset_loader(), collection)
    )
    _ACTIVE_CATEGORICAL_ALPHABET = alphabet
    return alphabet


def active_categorical_alphabet() -> tuple[object, ...] | None:
    """Return exact runtime metadata, falling back to a declared alphabet."""

    if not is_categorical_experiment():
        return None
    alphabet = get_dataset_loader().alphabet
    if alphabet is not None:
        return tuple(alphabet)
    return _ACTIVE_CATEGORICAL_ALPHABET


def dataset_generation_seeds(
    random_seed: int, dataset_count: int
) -> tuple[int, ...]:
    """Return reproducible, independent seeds for generated datasets."""

    if dataset_count == 1:
        return (int(random_seed),)
    root = np.random.SeedSequence([int(random_seed), DATASET_SEED_NAMESPACE])
    return tuple(
        int(child.generate_state(1, dtype=np.uint64)[0])
        for child in root.spawn(dataset_count)
    )


def mechanism_seed_grid(
    random_seed: int, n_trials: int, dataset_count: int
) -> list[list[tuple[np.random.SeedSequence, ...]]]:
    """Return one independent RNG seed per mechanism, trial, and dataset.

    The indexing extends the original single-dataset layout, so M=1 is
    bit-for-bit compatible with the previous mechanism random streams.
    """

    root = np.random.SeedSequence(random_seed)
    return _mechanism_seed_grid_from_root(root, n_trials, dataset_count)


def k_sweep_mechanism_seed_grid(
    random_seed: int,
    k: int,
    n_trials: int,
    dataset_count: int,
) -> list[list[tuple[np.random.SeedSequence, ...]]]:
    """Return independent, order-invariant mechanism seeds for one sweep k."""

    root = np.random.SeedSequence(
        [int(random_seed), K_SWEEP_SEED_NAMESPACE, int(k)]
    )
    return _mechanism_seed_grid_from_root(root, n_trials, dataset_count)


def _mechanism_seed_grid_from_root(
    root: np.random.SeedSequence,
    n_trials: int,
    dataset_count: int,
) -> list[list[tuple[np.random.SeedSequence, ...]]]:
    """Lay out three mechanism streams for every dataset and trial."""

    child_seeds = root.spawn(3 * n_trials * dataset_count)
    synopsis_offset = 2 * n_trials * dataset_count
    return [
        [
            (
                child_seeds[2 * (trial * dataset_count + dataset)],
                child_seeds[2 * (trial * dataset_count + dataset) + 1],
                child_seeds[
                    synopsis_offset + trial * dataset_count + dataset
                ],
            )
            for trial in range(n_trials)
        ]
        for dataset in range(dataset_count)
    ]


DATASET_AVERAGE_FORMULA = (
    r"\text{avg}_{d\in\text{datasets}}\,"
    if config.MULTI_DATASET_MODE
    else ""
)
ERROR_FORMULA_SUBSCRIPT = (
    "r,d,s" if config.MULTI_DATASET_MODE else "r,s"
)
# The paper's signed error e=C-p is a count. Metrics divide its absolute
# value by the original population n before any norm or averaging.
AVERAGE_TRIALS_REST_MAX_FORMULA = (
    "$"
    + r"\operatorname{avg}_{r\in\mathrm{trials}}\left["
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\max_{s,\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|\right]$"
)
K_SWEEP_ERROR_FORMULA = (
    r"$\text{avg}_{r\in\text{trials}}\,"
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\max_{s,\,|s|=k}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
MAX_TIME_MAX_STRING_FORMULA = (
    r"$M_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\max_{s,\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
AVERAGE_TIME_MAX_STRING_FORMULA = (
    r"$A_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\text{avg}_{k\leq t\leq T}\,"
    + r"\max_{s,\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
AVERAGE_TRIALS_MAX_TIME_L1_FORMULA = (
    "$"
    + r"\operatorname{avg}_{r\in\mathrm{trials}}\left["
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\sum_{s:\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|\right]$"
)
K_SWEEP_L1_ERROR_FORMULA = (
    r"$\text{avg}_{r\in\text{trials}}\,"
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\sum_{s:\,|s|=k}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
MAX_TIME_L1_FORMULA = (
    r"$L^{\max}_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\sum_{s:\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
AVERAGE_TIME_L1_FORMULA = (
    r"$L^{\mathrm{avg}}_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\text{avg}_{k\leq t\leq T}\,"
    + r"\sum_{s:\,|s|=\ell}"
    + rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)


@dataclass(frozen=True)
class ExperimentModes:
    ell_values: list[int]
    time_variability_ell_values: list[int]
    enabled_definitions: dict[str, bool]
    compute_max_time_max_string: bool
    compute_average_time_max_string: bool
    combined_time_variability_ell_values: list[int] | None = None
    pattern_error_ell_values: list[int] | None = None

    @property
    def metric_options(self) -> dict[str, bool]:
        return {
            "compute_max_time_max_string": self.compute_max_time_max_string,
            "compute_average_time_max_string": (
                self.compute_average_time_max_string
            ),
        }

    @property
    def evaluated_time_ell_values(self) -> list[int]:
        """Return every length needed by individual or combined time plots."""

        return sorted(
            set(self.time_variability_ell_values)
            | set(self.combined_time_variability_ell_values or [])
        )

    @property
    def evaluated_length_ell_values(self) -> list[int]:
        """Return lengths needed by an enabled length-based statistic."""

        if (
            self.compute_max_time_max_string
            or self.compute_average_time_max_string
        ):
            return self.ell_values
        return []


@dataclass(frozen=True)
class ErrorExperimentResult:
    error_by_length_trials: pd.DataFrame
    error_by_time_trials: pd.DataFrame
    error_by_length_summary: pd.DataFrame
    trial_variability_summary: pd.DataFrame
    tracking: pd.DataFrame
    privacy: pd.DataFrame
    pattern_error_distribution: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )
    l1_error_by_length_trials: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )
    l1_error_by_time_trials: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )
    l1_error_by_length_summary: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )


@dataclass(frozen=True)
class KSweepResult:
    error_by_k_trials: pd.DataFrame
    error_by_k_summary: pd.DataFrame
    tracking: pd.DataFrame
    privacy: pd.DataFrame
    l1_error_by_k_trials: pd.DataFrame = field(default_factory=pd.DataFrame)
    l1_error_by_k_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


@dataclass(frozen=True)
class TrialPlotSpec:
    value_column: str
    y_label: str
    strip_title: str
    violin_title: str
    strip_filename: str
    violin_filename: str


@dataclass(frozen=True)
class PairwiseComparison:
    """One configurable mechanism family used by every error plot."""

    key: str
    modes: tuple[str, ...]
    caption: str
    use_log_scale: bool


def algorithm_color(label: str, mode: str | None = None) -> str:
    """Return a stable color for each mechanism across all figures."""
    if mode in {"ours", CATEGORICAL_EVALUATION_MODE}:
        return OUR_COLOR
    if mode == BUN_BLACKBOX_CATEGORICAL_MODE:
        return BUN_RAW_COLOR
    if mode == BUN_DIRECT_CATEGORICAL_MODE:
        return BUN_DIRECT_CATEGORICAL_COLOR
    if label.startswith(("Algorithm 1", "Categorical continual mechanism")):
        return OUR_COLOR
    if label == "Direct categorical extension of Bun et al.":
        return BUN_DIRECT_CATEGORICAL_COLOR
    if label == "Bun et al. through binary reduction":
        return BUN_RAW_COLOR
    if label == "Sparse private synopsis (ours)":
        return OUR_PRIVATE_SYNOPSIS_COLOR
    if "padding included" in label or "raw proportion" in label:
        return BUN_RAW_COLOR
    return BUN_COLOR


def algorithm_marker(mode: str) -> str:
    """Return a stable point marker for each mechanism mode."""

    if mode == BUN_BLACKBOX_CATEGORICAL_MODE:
        return "s"
    if mode == BUN_DIRECT_CATEGORICAL_MODE:
        return "D"
    return "o"


def uses_raw_error_axis(mode: str) -> bool:
    """Return whether a mode belongs on the separate raw-error scale."""
    return mode in RAW_ERROR_MODES


def raw_error_axis_label(mode: str) -> str:
    """Return the right-axis label for the selected raw estimand."""
    if mode == "bun-raw-proportion":
        return "raw proportion error"
    return "normalized error (padding included)"


def _configured_modes(
    options: list[str], option_modes: dict[str, str]
) -> tuple[str, ...]:
    """Translate user-facing algorithm identifiers to metric modes."""

    modes = []
    for option in options:
        mode = option_modes[option]
        if mode == "bun-padding-included":
            mode = RAW_BASELINE_MODES[config.RAW_BASELINE_ESTIMAND]
        modes.append(mode)
    return tuple(modes)


def pairwise_comparisons() -> tuple[PairwiseComparison, ...]:
    """Return the configured private-output figure families."""
    if is_categorical_experiment():
        return (
            PairwiseComparison(
                key=CATEGORICAL_COMPARISON_KEY,
                modes=CATEGORICAL_EVALUATION_MODES,
                caption="Categorical private synthetic dataset comparison",
                use_log_scale=config.CATEGORICAL_PLOTS_USE_LOG_SCALE,
            ),
        )

    raw_mode = RAW_BASELINE_MODES[config.RAW_BASELINE_ESTIMAND]
    synthetic_caption = (
        "Private synthetic dataset comparison"
        if raw_mode == "bun-raw"
        else "Private synthetic dataset comparison (raw proportions)"
    )
    comparisons = []
    synopsis_modes = _configured_modes(
        config.private_synopsis_plot_options,
        PRIVATE_SYNOPSIS_OPTION_MODES,
    )
    if synopsis_modes:
        comparisons.append(
            PairwiseComparison(
                key="ours_vs_private_synopsis",
                modes=synopsis_modes,
                caption="Private synopsis comparison",
                use_log_scale=(
                    config.PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE
                ),
            )
        )
    synthetic_modes = _configured_modes(
        config.synthetic_dataset_plot_options,
        SYNTHETIC_DATASET_OPTION_MODES,
    )
    if synthetic_modes:
        comparisons.append(
            PairwiseComparison(
                key="ours_vs_private_synthetic_data",
                modes=synthetic_modes,
                caption=synthetic_caption,
                use_log_scale=(
                    config.PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE
                ),
            )
        )
    return tuple(comparisons)


def selected_k_sweep_modes() -> tuple[str, ...]:
    """Return the deduplicated union selected by both sweep plot families."""

    return tuple(
        dict.fromkeys(
            mode
            for comparison in pairwise_comparisons()
            for mode in comparison.modes
        )
    )


def pairwise_comparison_frames(
    frame: pd.DataFrame,
) -> list[tuple[PairwiseComparison, pd.DataFrame]]:
    """Split metric data into the configured comparison families."""
    if "mode" not in frame.columns:
        raise ValueError("Pairwise comparison data is missing column: mode")

    available_modes = set(frame["mode"].astype(str))
    result: list[tuple[PairwiseComparison, pd.DataFrame]] = []
    for comparison in pairwise_comparisons():
        missing = set(comparison.modes).difference(available_modes)
        if missing:
            raise ValueError(
                f"Cannot plot {comparison.caption}: missing mode(s) "
                + ", ".join(sorted(missing))
            )
        selected = pd.concat(
            [
                frame.loc[frame["mode"] == mode]
                for mode in comparison.modes
            ],
            ignore_index=True,
        )
        result.append((comparison, selected))
    return result


def time_max_string_formula(ell: int) -> str:
    """Return the exact per-trial error formula for a fixed length."""
    return (
        rf"$B_{{r,t,\ell}}={DATASET_AVERAGE_FORMULA}"
        rf"\max_{{s,\,|s|=\ell}}"
        rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|,\quad \ell={ell}$"
    )


def combined_time_max_string_formula(ell_values: list[int]) -> str:
    """Return the across-trial mean formula for the combined time plot."""

    values = ",".join(str(ell) for ell in ell_values)
    return (
        r"$\overline{B}_{t,\ell}="
        r"\operatorname{avg}_{r\in\mathrm{trials}}\left["
        rf"{DATASET_AVERAGE_FORMULA}"
        rf"\max_{{s,\,|s|=\ell}}"
        rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|\right],\quad "
        rf"\ell\in\{{{values}\}}$"
    )


def time_l1_formula(ell: int) -> str:
    """Return the exact per-trial L1 error formula for a fixed length."""

    return (
        rf"$L_{{r,t,\ell}}={DATASET_AVERAGE_FORMULA}"
        rf"\sum_{{s:\,|s|=\ell}}"
        rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|,\quad \ell={ell}$"
    )


def combined_time_l1_formula(ell_values: list[int]) -> str:
    """Return the across-trial mean L1 formula for the combined plot."""

    values = ",".join(str(ell) for ell in ell_values)
    return (
        r"$\overline{L}_{t,\ell}="
        r"\operatorname{avg}_{r\in\mathrm{trials}}\left["
        rf"{DATASET_AVERAGE_FORMULA}"
        rf"\sum_{{s:\,|s|=\ell}}"
        rf"\frac{{1}}{{n}}|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|\right],\quad "
        rf"\ell\in\{{{values}\}}$"
    )


def pattern_error_formula(time_aggregation: str = "max") -> str:
    """Count patterns by their worst-time error; allow explicit legacy replots."""

    if time_aggregation not in {"max", "mean"}:
        raise ValueError("time_aggregation must be 'max' or 'mean'")

    error_subscript = "r,d,s" if config.MULTI_DATASET_MODE else "r,s"
    dataset_average = (
        r"\operatorname{avg}_{d\in\mathrm{datasets}}\,"
        if config.MULTI_DATASET_MODE
        else ""
    )
    time_average = (
        r"\operatorname{avg}_{k\leq t\leq T}\," if time_aggregation == "mean" else ""
    )
    time_maximum = r"\max_{k\leq t\leq T}" if time_aggregation == "max" else ""
    return (
        r"$\operatorname{avg}_{\mathrm{trials}}\,"
        rf"{dataset_average}"
        rf"{time_average}"
        r"\left|\left\{s,\ |s|=\ell:\ "
        rf"{time_maximum}"
        rf"\frac{{1}}{{n}}|e_{{{error_subscript}}}^{{t}}|\in I_j"
        r"\right\}\right|$"
    )


def comparison_filename(
    filename: str, comparison: PairwiseComparison
) -> str:
    """Give each comparison figure a stable, collision-free filename."""
    path = Path(filename)
    return str(
        path.with_name(f"{path.stem}_{comparison.key}{path.suffix}")
    )


def configure_run_output_paths(
    k_values: tuple[int, ...], horizon: int, n_users: int
) -> Path:
    """Resolve every output alias from the loaded experiment dimensions."""

    dataset_root = (
        Path(config.OUTPUT_ROOT)
        / normalize_dataset_identifier(config.DATASET_MODE)
    )
    evaluation_root = (
        dataset_root / "multi_dataset"
        if config.MULTI_DATASET_MODE
        else dataset_root
    )
    run_root = run_directory(evaluation_root, k_values, (horizon,), n_users)
    config.DATASET_OUTPUT_DIR = dataset_root
    config.EVALUATION_OUTPUT_DIR = evaluation_root
    config.OUTPUT_DIR = run_root
    config.CSV_OUTPUT_DIR = run_root / "csv"
    config.DATASET_SNAPSHOT_OUTPUT_DIR = run_root / "datasets"
    config.DEMO_DATASET_OUTPUT_DIR = config.DATASET_SNAPSHOT_OUTPUT_DIR
    config.PRIVATE_SYNOPSIS_OUTPUT_DIR = family_directory(
        run_root, private_synopsis=True
    )
    config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR = family_directory(run_root)
    config.L1_DATASET_OUTPUT_DIR = dataset_root
    config.L1_EVALUATION_OUTPUT_DIR = evaluation_root
    config.L1_OUTPUT_DIR = run_root
    config.L1_PRIVATE_SYNOPSIS_OUTPUT_DIR = family_directory(
        run_root, private_synopsis=True, l1=True
    )
    config.L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR = family_directory(
        run_root, l1=True
    )
    return run_root


def comparison_output_dir(
    comparison: PairwiseComparison,
    *,
    output_root: Path | None = None,
    l1: bool = False,
) -> Path:
    """Return one norm/family directory without creating an empty folder."""

    if comparison.key == "ours_vs_private_synopsis":
        private_synopsis = True
    elif comparison.key in {
        "ours_vs_private_synthetic_data", CATEGORICAL_COMPARISON_KEY
    }:
        private_synopsis = False
    else:
        raise ValueError(f"Unknown comparison key: {comparison.key}")
    if output_root is not None:
        return family_directory(
            output_root, private_synopsis=private_synopsis, l1=l1
        )
    if l1:
        return (
            config.L1_PRIVATE_SYNOPSIS_OUTPUT_DIR
            if private_synopsis
            else config.L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR
        )
    return (
        config.PRIVATE_SYNOPSIS_OUTPUT_DIR
        if private_synopsis
        else config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR
    )


def clear_csv_outputs() -> None:
    """Invalidate fixed/k-sweep tables in the active parameter directory.

    A rerun may disable exports or stop before producing replacements. Remove
    all managed tables so none can be mistaken for results of the new run.
    Use exact filenames to preserve unrelated CSVs and other parameter runs.
    """

    output_dir = config.CSV_OUTPUT_DIR
    for filename in (
        "error_by_length_trials.csv",
        "error_by_length_summary.csv",
        "error_trial_variability_summary.csv",
        "error_max_string_by_time_trials.csv",
        "error_pattern_distribution.csv",
        "error_by_k_trials.csv",
        "error_by_k_summary.csv",
        "error_l1_by_length_trials.csv",
        "error_l1_by_length_summary.csv",
        "error_l1_by_time_trials.csv",
        "error_l1_by_k_trials.csv",
        "error_l1_by_k_summary.csv",
        "mechanism_tracking.csv",
        "privacy_summary.csv",
    ):
        output = output_dir / filename
        if output.is_file():
            output.unlink()
    if output_dir.is_dir() and not any(output_dir.iterdir()):
        output_dir.rmdir()


def clear_error_figure_outputs() -> None:
    """Remove error figures managed by the current parameter run.

    Filenames can depend on configured query lengths, so overwriting only the
    figures generated by the next run would leave obsolete images behind.
    Restrict cleanup to ``error_*.png`` in the active L-infinity and L1 figure
    folders; CSV results and unrelated files are preserved.
    """

    for output_dir in (
        config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
        config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
        config.L1_PRIVATE_SYNOPSIS_OUTPUT_DIR,
        config.L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
    ):
        for output in output_dir.glob("error_*.png"):
            if output.is_file():
                output.unlink()
        if output_dir.is_dir() and not any(output_dir.iterdir()):
            output_dir.rmdir()


def save_dataset_snapshots(
    datasets: list[np.ndarray],
) -> tuple[Path, ...]:
    """Replace CSV snapshots when requested by the configured adapter."""

    if not get_dataset_loader().snapshot_loaded_data:
        return ()

    output_dir = config.DATASET_SNAPSHOT_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    for output in output_dir.glob("dataset_*.csv"):
        if output.is_file():
            output.unlink()

    saved_outputs: list[Path] = []
    for dataset_number, data in enumerate(datasets, start=1):
        output = output_dir / f"dataset_{dataset_number}.csv"
        columns = [
            f"time_{time}" for time in range(1, data.shape[1] + 1)
        ]
        pd.DataFrame(data, columns=columns).to_csv(output, index=False)
        saved_outputs.append(output)
        print(f"Saved {output}")

    return tuple(saved_outputs)


def save_demo_datasets(
    datasets: list[np.ndarray],
) -> tuple[Path, ...]:
    """Backward-compatible name for :func:`save_dataset_snapshots`."""

    return save_dataset_snapshots(datasets)


def comparison_trial_plot_spec(
    spec: TrialPlotSpec, comparison: PairwiseComparison
) -> TrialPlotSpec:
    """Apply a canonical comparison caption and suffix to a trial plot."""
    return TrialPlotSpec(
        value_column=spec.value_column,
        y_label=spec.y_label,
        strip_title=spec.strip_title,
        violin_title=spec.violin_title,
        strip_filename=comparison_filename(
            spec.strip_filename, comparison
        ),
        violin_filename=comparison_filename(
            spec.violin_filename, comparison
        ),
    )


def comparison_axis_scale(
    values: np.ndarray, comparison: PairwiseComparison
) -> str:
    """Choose the vertical scale configured for one comparison family."""
    if not comparison.use_log_scale:
        return "linear"
    return "log" if np.all(values > 0) else "symlog"


def axis_scale_note(scale: str) -> str:
    """Describe only nondefault vertical scales in an axis label."""
    if scale == "log":
        return " (log scale)"
    if scale == "symlog":
        return " (symmetric log scale)"
    return ""


def apply_comparison_axis_scale(
    ax: plt.Axes,
    values: np.ndarray,
    comparison: PairwiseComparison,
) -> str:
    """Apply a comparison's linear/log policy to a standard plot axis."""
    scale = comparison_axis_scale(values, comparison)
    if scale == "log":
        ax.set_yscale("log")
    elif scale == "symlog":
        positive = values[values > 0]
        linthresh = float(positive.min() / 10) if positive.size else 1e-6
        ax.set_yscale("symlog", linthresh=linthresh)
    else:
        ax.set_ylim(bottom=0.0)
    return scale


def combined_time_scale_settings() -> str:
    """Validate and return the scale used only by the combined time figure."""

    configured_scale = config.COMBINED_TIME_Y_SCALE
    if not isinstance(configured_scale, str):
        raise ValueError("COMBINED_TIME_Y_SCALE must be a string")
    scale = configured_scale.strip().lower()
    if scale not in {"linear", "log"}:
        raise ValueError("COMBINED_TIME_Y_SCALE must be 'linear' or 'log'")
    return scale


def combined_time_log_axis_spec(
    values: np.ndarray,
) -> tuple[tuple[float, float], list[float], list[str]]:
    """Return tight limits and decimal 1-2-5 ticks for a positive log axis."""

    values = np.asarray(values, dtype=float)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    log_minimum = math.log10(minimum)
    log_maximum = math.log10(maximum)
    log_span = log_maximum - log_minimum
    padding = max(0.03, 0.04 * log_span)
    lower_log = log_minimum - padding
    upper_log = log_maximum + padding

    def canonical_ticks(start: float, stop: float) -> list[float]:
        first_exponent = math.floor(start) - 1
        last_exponent = math.ceil(stop) + 1
        candidates: list[float] = []
        for exponent in range(first_exponent, last_exponent + 1):
            decade = 10.0**exponent
            candidates.extend(
                mantissa * decade for mantissa in (1.0, 2.0, 5.0)
            )
        return [
            tick
            for tick in candidates
            if np.isfinite(tick) and tick > 0
        ]

    candidates = canonical_ticks(lower_log, upper_log)
    ticks = [
        tick
        for tick in candidates
        if lower_log <= math.log10(tick) <= upper_log
    ]

    # Very narrow ranges can lie between two canonical log ticks. Widen only
    # enough to show two neighboring 1-2-5 ticks instead of an unreadable axis
    # with zero or one labeled position.
    if len(ticks) < 2:
        below = [tick for tick in candidates if math.log10(tick) < lower_log]
        above = [tick for tick in candidates if math.log10(tick) > upper_log]
        if not ticks:
            ticks = [max(below), min(above)]
        else:
            lower_neighbor = max(below)
            upper_neighbor = min(above)
            lower_expansion = lower_log - math.log10(lower_neighbor)
            upper_expansion = math.log10(upper_neighbor) - upper_log
            ticks.append(
                lower_neighbor
                if lower_expansion <= upper_expansion
                else upper_neighbor
            )
            ticks.sort()

        edge_margin = 0.015
        lower_log = min(lower_log, math.log10(ticks[0]) - edge_margin)
        upper_log = max(upper_log, math.log10(ticks[-1]) + edge_margin)
        ticks = [
            tick
            for tick in candidates
            if lower_log <= math.log10(tick) <= upper_log
        ]

    limits = (10.0**lower_log, 10.0**upper_log)
    labels = [
        np.format_float_positional(tick, unique=True, trim="-")
        for tick in ticks
    ]
    return limits, ticks, labels


def apply_combined_time_axis_scale(
    ax: plt.Axes, values: np.ndarray
) -> str:
    """Apply the combined figure's independent linear/log policy."""

    values = np.asarray(values, dtype=float)
    if (
        values.size == 0
        or not np.all(np.isfinite(values))
        or np.any(values < 0)
    ):
        raise ValueError("Combined time errors must be finite and nonnegative")
    scale = combined_time_scale_settings()
    if scale == "linear":
        ax.set_ylim(bottom=0.0)
    else:
        if np.any(values <= 0):
            raise ValueError(
                "COMBINED_TIME_Y_SCALE='log' requires strictly positive "
                "errors; use 'linear' when an error is zero"
            )
        limits, ticks, labels = combined_time_log_axis_spec(values)
        ax.set_yscale("log", base=10)
        ax.set_yticks(ticks, labels=labels)
        ax.minorticks_off()
        # Matplotlib may expand the view when fixed ticks are installed, so
        # restore the deliberately tight data-driven limits afterwards.
        ax.set_ylim(*limits)
    return scale


def comparison_error_formula(
    formula: str, comparison: PairwiseComparison | None
) -> str:
    """Describe count and optional proportion errors without renormalizing e.

    Here p is the selected count estimate, including padding subtraction for
    a debiased synopsis. The optional raw-proportion metric has a different
    denominator for synthetic counts, so it cannot be denoted by e/n.
    Pattern histograms always use count errors and bypass this adaptation.
    """

    if comparison is None or "bun-raw-proportion" not in comparison.modes:
        return formula
    adapted = formula.replace(r"\frac{1}{n}|e_", r"|\delta_")
    if adapted == formula:
        return formula
    return (
        adapted
        + "\n"
        + r"$\delta=e/n$; Bun raw proportions: $\delta=C/n-p/n^\star$"
        + "\n"
        + r"$n^\star$: synthetic population"
    )


def set_error_plot_title(
    ax: plt.Axes, title: str, comparison: PairwiseComparison | None = None
) -> None:
    """Set a formula title with consistent separation from the axes."""
    ax.set_title(
        comparison_error_formula(title, comparison), pad=ERROR_PLOT_TITLE_PAD
    )


def configured_legend_handles(
    frame: pd.DataFrame,
    *axes: plt.Axes,
) -> tuple[list[object], list[str]]:
    """Collect line handles in the algorithm order selected in config."""

    handles_by_label = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        handles_by_label.update(zip(labels, handles))
    modes = frame["mode"] if "mode" in frame else [""] * len(frame)
    ordered_labels = list(dict.fromkeys(
        algorithm_label(str(mode), algorithm)
        for mode, algorithm in zip(modes, frame["algorithm"])
    ))
    ordered_labels = [
        label for label in ordered_labels if label in handles_by_label
    ]
    return (
        [handles_by_label[label] for label in ordered_labels],
        ordered_labels,
    )


def parameter_text(k: int, horizon: int, n_users: int) -> str:
    """Return the core experiment parameters in a compact, reusable form."""
    dataset_text = (
        f", datasets/trial={configured_dataset_count()}"
        if config.MULTI_DATASET_MODE
        else ""
    )
    if is_categorical_experiment():
        alphabet = active_categorical_alphabet()
        alphabet_text = (
            f", d={len(alphabet)}" if alphabet is not None else ", d=inferred"
        )
        return (
            f"k={k}, T={horizon}, n={n_users}, trials={config.N_TRIALS}, "
            f"rho={config.RHO:g}, beta={config.BETA:g}"
            f"{alphabet_text}{dataset_text}"
        )
    return (
        f"k={k}, T={horizon}, n={n_users}, trials={config.N_TRIALS}, "
        f"rho={config.RHO:g}, beta={config.BETA:g}{dataset_text}"
    )


def k_sweep_parameter_text(
    k_values: tuple[int, ...], horizon: int, n_users: int
) -> str:
    """Return compact metadata for a plot whose x-axis is k."""

    dataset_text = (
        f", datasets/trial={configured_dataset_count()}"
        if config.MULTI_DATASET_MODE
        else ""
    )
    values_text = ",".join(str(k) for k in k_values)
    if is_categorical_experiment():
        alphabet = active_categorical_alphabet()
        alphabet_text = (
            f", d={len(alphabet)}" if alphabet is not None else ", d=inferred"
        )
        return (
            f"k values={values_text}, T={horizon}, n={n_users}, "
            f"trials={config.N_TRIALS}, rho per run={config.RHO:g}, "
            f"beta={config.BETA:g}"
            f"{alphabet_text}{dataset_text}"
        )
    return (
        f"k values={values_text}, T={horizon}, n={n_users}, "
        f"trials={config.N_TRIALS}, rho per run={config.RHO:g}, "
        f"beta={config.BETA:g}{dataset_text}"
    )


def add_parameters(
    frame: pd.DataFrame, k: int, horizon: int, n_users: int
) -> pd.DataFrame:
    """Add the core experiment parameters to a tabular output."""
    result = frame.copy()
    result["k_config"] = k
    result["T"] = horizon
    result["n"] = n_users
    result["rho"] = config.RHO
    result["beta"] = config.BETA
    result["data_kind"] = configured_data_kind()
    alphabet = active_categorical_alphabet()
    if alphabet is not None:
        result["alphabet_size"] = len(alphabet)
        result["bits_per_category"] = (len(alphabet) - 1).bit_length()
    result["multi_dataset_mode"] = config.MULTI_DATASET_MODE
    result["datasets_per_trial"] = configured_dataset_count()
    return result


def add_k_sweep_parameters(
    frame: pd.DataFrame, horizon: int, n_users: int
) -> pd.DataFrame:
    """Add parameters shared by every point of a k-sweep output."""

    result = frame.copy()
    result["T"] = horizon
    result["n"] = n_users
    result["rho_per_mechanism_run"] = config.RHO
    result["beta"] = config.BETA
    result["data_kind"] = configured_data_kind()
    alphabet = active_categorical_alphabet()
    if alphabet is not None:
        result["alphabet_size"] = len(alphabet)
        result["bits_per_category"] = (len(alphabet) - 1).bit_length()
    result["multi_dataset_mode"] = config.MULTI_DATASET_MODE
    result["datasets_per_trial"] = configured_dataset_count()
    return result


def plot_error_by_length(
    summary: pd.DataFrame,
    k: int,
    definition: str,
    title: str,
    filename: str,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
    *,
    output_root: Path | None = None,
    l1: bool = False,
    primary_y_label: str = "Normalized error",
    raw_y_label: str | None = None,
) -> None:
    _plot_error_curve(
        summary,
        definition,
        title,
        filename,
        comparison,
        x_column="ell",
        x_label=r"String length $\ell$",
        footer=parameter_text(k, horizon, n_users),
        vertical_reference=k,
        output_root=output_root,
        l1=l1,
        primary_y_label=primary_y_label,
        raw_y_label=raw_y_label,
    )


def plot_error_by_k(
    summary: pd.DataFrame,
    k_values: tuple[int, ...],
    definition: str,
    title: str,
    filename: str,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
    *,
    output_root: Path | None = None,
    l1: bool = False,
    primary_y_label: str = "Normalized error",
    raw_y_label: str | None = None,
) -> None:
    """Plot the requested worst-case error against independently run k."""

    _plot_error_curve(
        summary,
        definition,
        title,
        filename,
        comparison,
        x_column="k",
        x_label=r"Window and pattern length $k$",
        footer=k_sweep_parameter_text(k_values, horizon, n_users),
        output_root=output_root,
        l1=l1,
        primary_y_label=primary_y_label,
        raw_y_label=raw_y_label,
    )


def _plot_error_curve(
    summary: pd.DataFrame,
    definition: str,
    title: str,
    filename: str,
    comparison: PairwiseComparison,
    *,
    x_column: str,
    x_label: str,
    footer: str,
    vertical_reference: int | None = None,
    output_root: Path | None = None,
    l1: bool = False,
    primary_y_label: str = "Normalized error",
    raw_y_label: str | None = None,
) -> None:
    """Plot one comparison family against a configured integer axis."""

    selected = summary.loc[summary["definition"] == definition]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    raw_ax = None
    raw_mode = None
    left_errors = []
    raw_errors = []
    selected_modes = set(selected["mode"].astype(str))
    split_raw_axis = bool(selected_modes & RAW_ERROR_MODES) and bool(
        selected_modes.difference(RAW_ERROR_MODES)
    )
    for algorithm, group in selected.groupby("algorithm", sort=False):
        group = group.sort_values(x_column)
        x = group[x_column].to_numpy(dtype=float)
        error = group["normalized_error"].to_numpy(dtype=float)
        mode = str(group["mode"].iloc[0])
        plot_ax = ax
        if uses_raw_error_axis(mode) and split_raw_axis:
            if raw_ax is None:
                raw_ax = ax.twinx()
            plot_ax = raw_ax
            raw_mode = mode
            raw_errors.append(error)
        else:
            left_errors.append(error)
        plot_ax.plot(
            x,
            error,
            marker=algorithm_marker(mode),
            linewidth=2,
            linestyle="--" if uses_raw_error_axis(mode) else "-",
            color=algorithm_color(algorithm, mode),
            label=algorithm_label(mode, algorithm),
        )

    if vertical_reference is not None:
        ax.axvline(vertical_reference, linestyle="--", linewidth=1)
    ax.set_xticks(sorted(selected[x_column].unique()))
    ax.set_xlabel(x_label)
    left_scale = apply_comparison_axis_scale(
        ax, np.concatenate(left_errors), comparison
    )
    primary_raw_mode = next(
        (
            mode
            for mode in selected_modes
            if uses_raw_error_axis(mode)
        ),
        None,
    )
    primary_label = (
        (raw_y_label or raw_error_axis_label(primary_raw_mode))
        if primary_raw_mode is not None and not split_raw_axis
        else primary_y_label
    )
    ax.set_ylabel(f"{primary_label}{axis_scale_note(left_scale)}")
    if raw_ax is not None and raw_mode is not None:
        raw_scale = apply_comparison_axis_scale(
            raw_ax, np.concatenate(raw_errors), comparison
        )
        raw_ax.set_ylabel(
            f"{raw_y_label or raw_error_axis_label(raw_mode)}"
            f"{axis_scale_note(raw_scale)}",
            color=BUN_RAW_COLOR,
        )
        raw_ax.tick_params(axis="y", colors=BUN_RAW_COLOR)
        raw_ax.spines["right"].set_color(BUN_RAW_COLOR)
    set_error_plot_title(ax, title, comparison)
    fig.text(
        0.5,
        0.01,
        footer,
        ha="center",
        fontsize=9,
    )
    ax.grid(True, linewidth=0.5, alpha=0.35)
    legend_axes = (ax,) if raw_ax is None else (ax, raw_ax)
    handles, labels = configured_legend_handles(selected, *legend_axes)
    ax.legend(handles, labels, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = comparison_output_dir(
        comparison, output_root=output_root, l1=l1
    ) / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def bin_pattern_error_distribution(
    frequency: pd.DataFrame,
    bin_count: int,
    *,
    zero_range_width: float = 1.0,
    upper_edge: float | None = None,
) -> pd.DataFrame:
    """Bin per-pattern worst-time errors on a shared interval grid.

    Each pattern contributes once per dataset/trial. Counts are averaged
    over dataset/trial runs, never over the evaluated release times.
    """

    if (
        isinstance(bin_count, (bool, np.bool_))
        or not isinstance(bin_count, Integral)
        or bin_count <= 0
    ):
        raise ValueError("bin_count must be a positive integer")
    if (
        isinstance(zero_range_width, (bool, np.bool_))
        or not isinstance(zero_range_width, Real)
        or not np.isfinite(zero_range_width)
        or zero_range_width <= 0
    ):
        raise ValueError("zero_range_width must be positive and finite")
    identity_columns = ["algorithm", "mode", "estimator", "ell"]
    if "mechanism" in frequency.columns:
        identity_columns.insert(2, "mechanism")
    metadata_columns = [
        "evaluated_dataset_trials", "evaluated_releases",
        "patterns_per_dataset", "population_size",
        "successful_trials", "datasets_per_trial",
    ]
    required = {
        *identity_columns, *metadata_columns, "error", "time_aggregation",
        "pattern_observations", "mean_patterns_per_dataset",
    }
    missing = required.difference(frequency.columns)
    if missing:
        raise ValueError(
            "Worst-time pattern-error distribution is missing columns: "
            + ", ".join(sorted(missing))
            + ". Legacy release-average CSVs require recomputation."
        )
    if frequency.empty:
        raise ValueError("Pattern-error distribution has no observations")
    if not frequency["time_aggregation"].eq("max").all():
        raise ValueError("Pattern-error binning requires time_aggregation='max'")
    if frequency["ell"].nunique() != 1:
        raise ValueError("Pattern-error binning requires exactly one string length")

    errors = pd.to_numeric(frequency["error"], errors="raise").to_numpy(dtype=float)
    if not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("Pattern errors must be finite and nonnegative")
    maximum_error = float(errors.max())
    if upper_edge is None:
        resolved_upper_edge = (
            maximum_error if maximum_error > 0 else float(zero_range_width)
        )
    else:
        if (
            isinstance(upper_edge, (bool, np.bool_))
            or not isinstance(upper_edge, Real)
            or not np.isfinite(upper_edge)
            or upper_edge <= 0
        ):
            raise ValueError("upper_edge must be positive and finite")
        resolved_upper_edge = float(upper_edge)
        if resolved_upper_edge < maximum_error:
            raise ValueError("upper_edge must cover every pattern error")
    edges = np.linspace(0.0, resolved_upper_edge, int(bin_count) + 1)
    if not np.all(np.diff(edges) > 0):
        raise ValueError("Error-bin edges must be strictly increasing")

    rows: list[dict[str, object]] = []
    for group_key, group in frequency.groupby(
        identity_columns, sort=False, dropna=False
    ):
        identity = dict(zip(identity_columns, group_key))
        metadata: dict[str, int] = {}
        for column in metadata_columns:
            values = pd.to_numeric(group[column], errors="raise").unique()
            if len(values) != 1 or not np.isfinite(values[0]):
                raise ValueError(f"{column} must be constant within each mechanism")
            value = float(values[0])
            if value <= 0 or value != math.floor(value):
                raise ValueError(f"{column} must be a positive integer")
            metadata[column] = int(value)
        runs = metadata["evaluated_dataset_trials"]
        if runs != metadata["successful_trials"] * metadata["datasets_per_trial"]:
            raise ValueError("Evaluated dataset trials must cover every complete trial")
        if metadata["evaluated_releases"] < runs:
            raise ValueError("Each dataset trial must evaluate at least one release")
        observations = pd.to_numeric(
            group["pattern_observations"], errors="raise"
        ).to_numpy(dtype=float)
        if (
            not np.all(np.isfinite(observations))
            or np.any(observations < 0)
            or not np.all(observations == np.floor(observations))
        ):
            raise ValueError("Pattern observation counts must be nonnegative integers")
        means = pd.to_numeric(
            group["mean_patterns_per_dataset"], errors="raise"
        ).to_numpy(dtype=float)
        if not np.all(np.isfinite(means)) or np.any(means < 0):
            raise ValueError("Mean pattern frequencies must be finite and nonnegative")
        if not np.allclose(observations / runs, means):
            raise ValueError(
                "Mean pattern frequencies must equal observations divided by "
                "evaluated dataset trials"
            )
        patterns = metadata["patterns_per_dataset"]
        if int(observations.sum()) != runs * patterns:
            raise ValueError("Pattern frequencies must cover every pattern once per run")
        # Bin integer observations, then normalize once. This preserves mass
        # and does not weight longer runs more heavily.
        binned_observations, _ = np.histogram(
            pd.to_numeric(group["error"], errors="raise").to_numpy(dtype=float),
            bins=edges, weights=observations.astype(np.int64),
        )
        if int(binned_observations.sum()) != runs * patterns:
            raise RuntimeError("Error binning did not preserve pattern-frequency mass")
        for index, observation_count in enumerate(binned_observations):
            mean_count = float(observation_count / runs)
            left, right = float(edges[index]), float(edges[index + 1])
            right_inclusive = index == len(binned_observations) - 1
            closing = "]" if right_inclusive else ")"
            rows.append({
                **identity, **metadata, "time_aggregation": "max",
                "bin_index": index,
                "error_interval_left": left, "error_interval_right": right,
                "right_edge_inclusive": right_inclusive,
                "error_interval": f"[{left:.8g}, {right:.8g}{closing}",
                "pattern_observations": int(observation_count),
                "mean_patterns_per_dataset": mean_count,
                "observation_fraction": mean_count / patterns,
            })
    return pd.DataFrame(rows)


def rounded_pattern_error_upper_edge(maximum_error: float) -> float:
    """Round an error-axis ceiling upward to two significant digits."""

    if (
        isinstance(maximum_error, (bool, np.bool_))
        or not isinstance(maximum_error, Real)
        or not np.isfinite(maximum_error)
        or maximum_error < 0
    ):
        raise ValueError("maximum_error must be finite and nonnegative")
    if maximum_error == 0:
        return 0.0
    decimal_value = Decimal(str(float(maximum_error)))
    quantum = Decimal(1).scaleb(decimal_value.adjusted() - 1)
    rounded = (
        (decimal_value / quantum).to_integral_value(rounding=ROUND_CEILING)
        * quantum
    )
    return float(rounded)


def prepare_pattern_error_distribution_bins(
    frequency: pd.DataFrame,
    ell_values: list[int],
    n_users: int,
) -> list[tuple[PairwiseComparison, pd.DataFrame]]:
    """Share a full-range error grid among the mechanisms in each figure."""

    if not ell_values:
        return []
    if (
        isinstance(n_users, (bool, np.bool_))
        or not isinstance(n_users, Integral)
        or n_users <= 0
    ):
        raise ValueError("n_users must be a positive integer")
    if frequency.empty:
        raise ValueError("Pattern-error distribution has no successful trials")
    comparison_frames = pairwise_comparison_frames(frequency)
    if not comparison_frames:
        raise ValueError("No pattern-error comparison is configured")
    outputs: list[tuple[PairwiseComparison, pd.DataFrame]] = []
    for comparison, comparison_frequency in comparison_frames:
        # The optional proportion mode selects which mechanism runs, but this
        # histogram always uses original-n count errors and labels them as such.
        if "bun-raw-proportion" in comparison.modes:
            comparison = replace(
                comparison,
                caption=comparison.caption.removesuffix(" (raw proportions)"),
            )
        for ell in ell_values:
            selected = comparison_frequency.loc[
                comparison_frequency["ell"] == ell
            ]
            available_modes = set(selected["mode"].astype(str))
            missing_modes = set(comparison.modes).difference(available_modes)
            if missing_modes:
                raise ValueError(
                    f"Cannot plot {comparison.caption} at ell={ell}: "
                    "missing mode(s) " + ", ".join(sorted(missing_modes))
                )
            populations = pd.to_numeric(
                selected["population_size"], errors="raise"
            ).unique()
            if len(populations) != 1 or float(populations[0]) != n_users:
                raise ValueError(
                    "Pattern-error population metadata must equal n_users"
                )
            errors = pd.to_numeric(
                selected["error"], errors="raise"
            ).to_numpy(dtype=float)
            if (
                errors.size == 0
                or not np.all(np.isfinite(errors))
                or np.any(errors < 0)
            ):
                raise ValueError(
                    f"Pattern errors for ell={ell} must be finite, "
                    "nonnegative, and nonempty"
                )
            upper_edge = rounded_pattern_error_upper_edge(float(errors.max()))
            # All-zero data still needs a nondegenerate interval. One count
            # divided by n supplies its width without changing any error.
            if upper_edge == 0:
                upper_edge = 1.0 / n_users
            binned = bin_pattern_error_distribution(
                selected,
                int(config.PATTERN_ERROR_DISTRIBUTION_BINS),
                upper_edge=upper_edge,
            )
            binned.insert(0, "comparison", comparison.key)
            binned.insert(1, "comparison_caption", comparison.caption)
            outputs.append((comparison, binned))
    return outputs


def plot_pattern_error_distribution(
    binned: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
    *,
    time_aggregation: str = "max",
) -> None:
    """Plot pattern counts by worst-time error, or explicitly replot legacy data."""

    if time_aggregation not in {"max", "mean"}:
        raise ValueError("time_aggregation must be 'max' or 'mean'")
    count_column = (
        "mean_patterns_per_dataset" if time_aggregation == "max"
        else "mean_patterns_per_release"
    )
    pattern_column = (
        "patterns_per_dataset" if time_aggregation == "max" else "patterns_per_release"
    )
    population_column = (
        "population_size" if time_aggregation == "max" else "population_per_release"
    )

    required = {
        "algorithm",
        "mode",
        "ell",
        "bin_index",
        "error_interval_left",
        "error_interval_right",
        count_column,
        pattern_column,
        population_column,
    }
    if time_aggregation == "max":
        required.add("time_aggregation")
    missing = required.difference(binned.columns)
    if missing:
        raise ValueError(
            "Binned pattern-error data is missing columns: "
            + ", ".join(sorted(missing))
        )
    if binned.empty:
        raise ValueError("Binned pattern-error data has no observations")
    if (
        "time_aggregation" in binned
        and not binned["time_aggregation"].eq(time_aggregation).all()
    ):
        raise ValueError("Binned data and plotted time aggregation must agree")
    ell_values = binned["ell"].unique()
    if len(ell_values) != 1:
        raise ValueError(
            "Pattern-error plotting requires exactly one string length"
        )
    ell = int(ell_values[0])

    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    reference_edges: np.ndarray | None = None
    for algorithm, group in binned.groupby("algorithm", sort=False):
        group = group.sort_values("bin_index")
        left_edges = group["error_interval_left"].to_numpy(dtype=float)
        right_edges = group["error_interval_right"].to_numpy(dtype=float)
        edges = np.concatenate((left_edges, right_edges[-1:]))
        if reference_edges is None:
            reference_edges = edges
        elif not np.array_equal(edges, reference_edges):
            raise ValueError(
                "Compared mechanisms must use identical error-bin edges"
            )
        mode = str(group["mode"].iloc[0])
        ax.stairs(
            group[count_column].to_numpy(dtype=float),
            edges,
            color=algorithm_color(str(algorithm), mode),
            linestyle="-",
            linewidth=2.2,
            label=algorithm_label(mode, algorithm),
        )

    assert reference_edges is not None
    shared_upper_edge = float(reference_edges[-1])
    ax.set_xlim(0.0, shared_upper_edge)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8))
    ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    plotted_counts = binned[count_column].to_numpy(
        dtype=float
    )
    pattern_counts = pd.to_numeric(
        binned[pattern_column], errors="raise"
    ).to_numpy(dtype=float)
    populations = pd.to_numeric(
        binned[population_column], errors="raise"
    ).to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(plotted_counts))
        or np.any(plotted_counts < 0)
        or not np.all(np.isfinite(pattern_counts))
        or np.any(pattern_counts <= 0)
        or np.any(plotted_counts > pattern_counts + 1e-9)
    ):
        raise ValueError(
            "Binned pattern counts must lie between zero and the pattern domain size"
        )
    if np.any(populations != n_users):
        raise ValueError(
            "Binned pattern-error populations must equal n_users"
        )
    ax.set_yscale("linear")
    # Leave room for long mechanism labels above the tallest histogram bin.
    ax.set_ylim(0.0, 1.3 * float(plotted_counts.max()))
    ax.set_xlabel(
        r"Worst-time normalized count error intervals $I_j$"
        if time_aggregation == "max" else r"Normalized count error intervals $I_j$"
    )
    ax.set_ylabel(
        r"Mean number of patterns $s$"
        if time_aggregation == "max" else r"Mean number of patterns $s$ per release"
    )
    set_error_plot_title(
        ax,
        rf"Error Distribution, $\ell={ell}$" + "\n" + pattern_error_formula(time_aggregation),
    )
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users)
        + f", bins={len(reference_edges) - 1}",
        ha="center",
        fontsize=9,
    )
    ax.grid(True, linewidth=0.5, alpha=0.35)
    handles, labels = configured_legend_handles(binned, ax)
    ax.legend(handles, labels, loc="upper right", frameon=False)
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    filename = config.PATTERN_ERROR_DISTRIBUTION_FIGURE_TEMPLATE.format(
        ell=ell
    )
    output = comparison_output_dir(comparison) / comparison_filename(
        filename, comparison
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def trial_plot_specs() -> tuple[TrialPlotSpec, ...]:
    """Return the two per-trial statistics rendered as strip/violin pairs."""
    return (
        TrialPlotSpec(
            value_column="max_time_max_string_error",
            y_label="Worst-case error per trial",
            strip_title=MAX_TIME_MAX_STRING_FORMULA,
            violin_title=MAX_TIME_MAX_STRING_FORMULA,
            strip_filename=config.MAX_TIME_MAX_STRING_TRIAL_STRIP_FIGURE,
            violin_filename=config.MAX_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE,
        ),
        TrialPlotSpec(
            value_column="average_time_max_string_error",
            y_label="Time-averaged worst-string error per trial",
            strip_title=AVERAGE_TIME_MAX_STRING_FORMULA,
            violin_title=AVERAGE_TIME_MAX_STRING_FORMULA,
            strip_filename=(
                config.AVERAGE_TIME_MAX_STRING_TRIAL_STRIP_FIGURE
            ),
            violin_filename=(
                config.AVERAGE_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE
            ),
        ),
    )


def time_variability_available_lengths(k: int) -> tuple[list[int], bool]:
    """Return lengths available to every configured time-plot mechanism."""

    synopsis_is_plotted = (
        not is_categorical_experiment()
        and "our_private_synopsis" in config.private_synopsis_plot_options
    )
    available = (
        list(private_synopsis_processed_lengths(k))
        if synopsis_is_plotted
        else list(range(1, k + 1))
    )
    return available, synopsis_is_plotted


def l1_trial_plot_specs() -> tuple[TrialPlotSpec, ...]:
    """Return the two per-trial L1 statistics rendered as plot pairs."""

    return (
        TrialPlotSpec(
            value_column="max_time_l1_error",
            y_label=r"Maximum-over-time $L_1$ error per trial",
            strip_title=MAX_TIME_L1_FORMULA,
            violin_title=MAX_TIME_L1_FORMULA,
            strip_filename=config.L1_MAX_TIME_TRIAL_STRIP_FIGURE,
            violin_filename=config.L1_MAX_TIME_TRIAL_VIOLIN_FIGURE,
        ),
        TrialPlotSpec(
            value_column="average_time_l1_error",
            y_label=r"Time-averaged $L_1$ error per trial",
            strip_title=AVERAGE_TIME_L1_FORMULA,
            violin_title=AVERAGE_TIME_L1_FORMULA,
            strip_filename=config.L1_AVERAGE_TIME_TRIAL_STRIP_FIGURE,
            violin_filename=config.L1_AVERAGE_TIME_TRIAL_VIOLIN_FIGURE,
        ),
    )


def time_variability_ell_values(k: int) -> list[int]:
    """Return configured or representative lengths for time violin plots."""

    configured = config.TIME_VARIABILITY_ELL_VALUES
    available, synopsis_is_plotted = time_variability_available_lengths(k)
    if configured is None:
        if k <= 3:
            return available
        interior = [value for value in available if value != k]
        quarter = min(
            interior,
            key=lambda value: (abs(value - k / 4), value),
        )
        half_candidates = [
            value for value in interior if value != quarter
        ]
        midpoint = min(
            half_candidates,
            key=lambda value: (abs(value - k / 2), value),
        )
        return sorted({quarter, midpoint, k})

    ell_values = sorted({int(value) for value in configured})
    if not ell_values or ell_values[0] < 1 or ell_values[-1] > k:
        raise ValueError(
            "TIME_VARIABILITY_ELL_VALUES must be contained in {1, ..., K}"
        )
    if synopsis_is_plotted:
        unprocessed = sorted(set(ell_values).difference(available))
        if unprocessed:
            raise ValueError(
                "TIME_VARIABILITY_ELL_VALUES contains lengths not processed "
                "by Sparse private synopsis (ours): "
                + ", ".join(str(value) for value in unprocessed)
            )
    return ell_values


def combined_time_variability_ell_values(k: int) -> list[int]:
    """Return the two lengths shown in the combined time-variability plot."""

    configured = config.COMBINED_TIME_VARIABILITY_ELL_VALUES
    available, synopsis_is_plotted = time_variability_available_lengths(k)
    if configured is None:
        if k == 1:
            return []
        half_k = k / 2
        midpoint_candidates = [value for value in available if value != k]
        midpoint = min(
            midpoint_candidates,
            key=lambda value: (abs(value - half_k), value),
        )
        return [midpoint, k]

    if not isinstance(configured, list) or len(configured) != 2:
        raise ValueError(
            "COMBINED_TIME_VARIABILITY_ELL_VALUES must be None or a "
            "two-value list"
        )
    ell_values: list[int] = []
    for value in configured:
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Integral)
        ):
            raise ValueError(
                "COMBINED_TIME_VARIABILITY_ELL_VALUES must contain "
                "integers"
            )
        ell_values.append(int(value))
    if len(set(ell_values)) != 2:
        raise ValueError(
            "COMBINED_TIME_VARIABILITY_ELL_VALUES must contain two "
            "distinct lengths"
        )
    if min(ell_values) < 1 or max(ell_values) > k:
        raise ValueError(
            "COMBINED_TIME_VARIABILITY_ELL_VALUES must be contained in "
            "{1, ..., K}"
        )
    if synopsis_is_plotted:
        unprocessed = sorted(set(ell_values).difference(available))
        if unprocessed:
            raise ValueError(
                "COMBINED_TIME_VARIABILITY_ELL_VALUES contains lengths "
                "not processed by Sparse private synopsis (ours): "
                + ", ".join(str(value) for value in unprocessed)
            )
    return ell_values


def pattern_error_distribution_ell_values(k: int) -> list[int]:
    """Return the lengths used by the per-pattern error histograms."""

    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")
    k = int(k)
    configured = config.PATTERN_ERROR_DISTRIBUTION_ELL_VALUES
    available, synopsis_is_plotted = time_variability_available_lengths(k)
    if configured is None:
        non_unit_lengths = [value for value in available if value != 1]
        if not non_unit_lengths:
            return available
        if len(non_unit_lengths) <= 2:
            return non_unit_lengths
        interior = [value for value in non_unit_lengths if value != k]
        quarter = min(
            interior,
            key=lambda value: (abs(value - k / 4), value),
        )
        half_candidates = [
            value for value in interior if value != quarter
        ]
        midpoint = min(
            half_candidates,
            key=lambda value: (abs(value - k / 2), value),
        )
        ell_values = sorted({quarter, midpoint, k})
    else:
        if not isinstance(configured, list) or not configured:
            raise ValueError(
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES must be None or a "
                "nonempty list"
            )
        ell_values = []
        for value in configured:
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, Integral)
            ):
                raise ValueError(
                    "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES must contain "
                    "integers"
                )
            ell_values.append(int(value))
        if len(ell_values) != len(set(ell_values)):
            raise ValueError(
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES must not contain "
                "duplicates"
            )
        ell_values.sort()

    if ell_values[0] < 1 or ell_values[-1] > k:
        raise ValueError(
            "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES must be contained in "
            "{1, ..., K}"
        )
    if synopsis_is_plotted:
        unprocessed = sorted(set(ell_values).difference(available))
        if unprocessed:
            raise ValueError(
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES contains lengths "
                "not processed by Sparse private synopsis (ours): "
                + ", ".join(str(value) for value in unprocessed)
            )
    return ell_values


def ordered_trial_mechanisms(
    trials: pd.DataFrame,
    plot_name: str,
    value_column: str,
    x_column: str,
) -> list[tuple[tuple[object, object], pd.DataFrame]]:
    """Validate trial data and return mechanisms in a stable order."""
    required = {
        "trial",
        "algorithm",
        "mode",
        x_column,
        value_column,
    }
    missing = required.difference(trials.columns)
    if missing:
        raise ValueError(
            f"{plot_name} is missing columns: "
            + ", ".join(sorted(missing))
        )

    if trials.empty:
        raise ValueError(f"{plot_name} has no trial data")

    mechanisms = list(
        trials.groupby(["algorithm", "mode"], sort=False)
    )
    return mechanisms


def plot_trial_strip_chart(
    trials: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
    spec: TrialPlotSpec,
    comparison: PairwiseComparison,
    *,
    output_root: Path | None = None,
    l1: bool = False,
) -> None:
    """Plot every trial as a point around its exact integer length."""

    mechanisms = ordered_trial_mechanisms(
        trials, "Trial strip chart", spec.value_column, "ell"
    )
    all_ell_values = sorted(trials["ell"].astype(int).unique())
    all_values = trials[spec.value_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(all_values)) or np.any(all_values < 0):
        raise ValueError("Normalized errors must be finite and nonnegative")

    offsets = trial_plot_mechanism_offsets("ell", len(mechanisms))
    jitter_rng = np.random.default_rng(271828)
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    algorithm_handles = []

    for offset, ((algorithm, mode), group) in zip(offsets, mechanisms):
        mode = str(mode)
        color = algorithm_color(str(algorithm), mode)
        marker = algorithm_marker(mode)
        ell = group["ell"].to_numpy(dtype=float)
        error = group[spec.value_column].to_numpy(dtype=float)
        x = ell + offset + jitter_rng.uniform(-0.055, 0.055, len(group))
        ax.scatter(
            x,
            error,
            s=11,
            color=color,
            marker=marker,
            alpha=0.32,
            linewidths=0,
            zorder=2,
        )

        means = group.groupby("ell", sort=True)[spec.value_column].mean()
        mean_x = means.index.to_numpy(dtype=float) + offset
        ax.hlines(
            means.to_numpy(dtype=float),
            mean_x - 0.065,
            mean_x + 0.065,
            color=color,
            linewidth=2.6,
            zorder=4,
        )
        ax.plot(
            mean_x,
            means.to_numpy(dtype=float),
            color=color,
            linewidth=2.2,
            zorder=3,
        )
        algorithm_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                marker=marker,
                linewidth=2.2,
                markersize=5,
                label=algorithm_label(mode, algorithm),
            )
        )

    scale = apply_comparison_axis_scale(ax, all_values, comparison)
    scale_note = axis_scale_note(scale)

    ax.set_xticks(all_ell_values)
    ax.set_xlim(min(all_ell_values) - 0.6, max(all_ell_values) + 0.6)
    ax.set_xlabel(r"String length $\ell$")
    ax.set_ylabel(f"{spec.y_label}{scale_note}")
    set_error_plot_title(ax, spec.strip_title, comparison)
    ax.legend(handles=algorithm_handles, loc="best", frameon=False)
    ax.grid(True, which="both", linewidth=0.5, alpha=0.30)
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = comparison_output_dir(
        comparison, output_root=output_root, l1=l1
    ) / spec.strip_filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def trial_plot_mechanism_offsets(
    x_column: str, mechanism_count: int
) -> np.ndarray:
    """Keep all mechanisms centered at the actual time or pattern length."""

    return np.zeros(mechanism_count, dtype=float)


def limited_x_tick_values(
    values: list[int], max_ticks: int
) -> list[int]:
    """Select at most ``max_ticks`` values, retaining endpoints when possible."""

    if (
        isinstance(max_ticks, (bool, np.bool_))
        or not isinstance(max_ticks, Integral)
        or max_ticks <= 0
    ):
        raise ValueError("max_ticks must be a positive integer")
    if len(values) <= max_ticks:
        return list(values)
    if max_ticks == 1:
        return [values[0]]

    indices = np.linspace(
        0,
        len(values) - 1,
        num=int(max_ticks),
        dtype=int,
    )
    return [values[index] for index in indices]


def draw_trial_violin_axis(
    ax: plt.Axes,
    trials: pd.DataFrame,
    *,
    x_column: str,
    value_column: str,
    x_label: str,
    y_label: str,
    comparison: PairwiseComparison,
    scale_values: np.ndarray | None = None,
    max_x_ticks: int | None = None,
) -> tuple[list[Line2D], str]:
    """Draw trial violins on one axis and return legend handles and scale."""

    mechanisms = ordered_trial_mechanisms(
        trials, "Trial violin plot", value_column, x_column
    )
    all_x_values = sorted(trials[x_column].astype(int).unique())
    all_values = trials[value_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(all_values)) or np.any(all_values < 0):
        raise ValueError("Normalized errors must be finite and nonnegative")
    reference_values = (
        all_values
        if scale_values is None
        else np.asarray(scale_values, dtype=float)
    )
    if (
        reference_values.size == 0
        or not np.all(np.isfinite(reference_values))
        or np.any(reference_values < 0)
    ):
        raise ValueError("Scale values must be finite and nonnegative")

    scale = comparison_axis_scale(reference_values, comparison)
    use_log = scale == "log"
    plotted_reference_values = (
        np.log10(reference_values) if use_log else reference_values
    )
    offsets = trial_plot_mechanism_offsets(x_column, len(mechanisms))
    algorithm_handles: list[Line2D] = []

    for offset, ((algorithm, mode), group) in zip(offsets, mechanisms):
        mode = str(mode)
        color = algorithm_color(str(algorithm), mode)
        marker = algorithm_marker(mode)
        mean_positions = []
        plotted_means = []
        for x_value, x_group in group.groupby(x_column, sort=True):
            values = x_group[value_column].to_numpy(dtype=float)
            plotted_values = np.log10(values) if use_log else values
            position = float(x_value) + offset
            if np.unique(plotted_values).size >= 2:
                parts = ax.violinplot(
                    [plotted_values],
                    positions=[position],
                    widths=0.20,
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                    bw_method="scott",
                )
                for body in parts["bodies"]:
                    body.set_facecolor(color)
                    body.set_edgecolor(color)
                    body.set_alpha(0.38)
                    body.set_linewidth(0.9)
                    body.set_zorder(2)
            else:
                ax.hlines(
                    plotted_values[0],
                    position - 0.10,
                    position + 0.10,
                    color=color,
                    linewidth=1.2,
                    zorder=2,
                )

            mean = float(values.mean())
            plotted_mean = np.log10(mean) if use_log else mean
            mean_positions.append(position)
            plotted_means.append(plotted_mean)
            ax.hlines(
                plotted_mean,
                position - 0.075,
                position + 0.075,
                color=color,
                linewidth=2.4,
                zorder=4,
            )

        ax.plot(
            mean_positions,
            plotted_means,
            color=color,
            linewidth=2.2,
            zorder=3,
        )

        algorithm_handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=5,
                alpha=0.55,
                marker=marker,
                markersize=5,
                label=algorithm_label(mode, algorithm),
            )
        )

    if scale == "log":
        min_exponent = int(np.floor(plotted_reference_values.min()))
        max_exponent = int(np.ceil(plotted_reference_values.max()))
        exponents = np.arange(min_exponent, max_exponent + 1)
        ax.set_yticks(
            exponents,
            labels=[rf"$10^{{{value}}}$" for value in exponents],
        )
        ax.set_ylim(
            plotted_reference_values.min() - 0.12,
            plotted_reference_values.max() + 0.12,
        )
        scale_note = axis_scale_note(scale)
    elif scale == "symlog":
        positive = reference_values[reference_values > 0]
        linthresh = float(positive.min() / 10) if positive.size else 1e-6
        ax.set_yscale("symlog", linthresh=linthresh)
        if scale_values is not None:
            upper = float(reference_values.max())
            ax.set_ylim(0.0, 1.05 * upper if upper > 0 else 1.0)
        scale_note = axis_scale_note(scale)
    else:
        if scale_values is None:
            ax.set_ylim(bottom=0.0)
        else:
            upper = float(reference_values.max())
            ax.set_ylim(0.0, 1.05 * upper if upper > 0 else 1.0)
        scale_note = ""

    tick_values = (
        all_x_values
        if max_x_ticks is None
        else limited_x_tick_values(all_x_values, max_x_ticks)
    )
    ax.set_xticks(tick_values)
    ax.set_xlim(min(all_x_values) - 0.6, max(all_x_values) + 0.6)
    ax.set_xlabel(x_label)
    ax.set_ylabel(f"{y_label}{scale_note}" if y_label else "")
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.30)
    return algorithm_handles, scale_note


def plot_trial_violin(
    trials: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
    *,
    x_column: str,
    value_column: str,
    x_label: str,
    y_label: str,
    title: str,
    filename: str,
    comparison: PairwiseComparison,
    max_x_ticks: int | None = None,
    output_root: Path | None = None,
    l1: bool = False,
) -> None:
    """Plot trial densities over a chosen x variable."""

    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    algorithm_handles, _ = draw_trial_violin_axis(
        ax,
        trials,
        x_column=x_column,
        value_column=value_column,
        x_label=x_label,
        y_label=y_label,
        comparison=comparison,
        max_x_ticks=max_x_ticks,
    )
    set_error_plot_title(ax, title, comparison)
    ax.legend(handles=algorithm_handles, loc="best", frameon=False)
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = comparison_output_dir(
        comparison, output_root=output_root, l1=l1
    ) / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_time_max_string_violin(
    trials: pd.DataFrame,
    ell: int,
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
) -> None:
    """Plot trial distributions of worst-string error at each time."""
    selected = trials.loc[trials["ell"] == ell]
    filename = (
        config.TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE_TEMPLATE.format(
            ell=ell
        )
    )
    plot_trial_violin(
        selected,
        k,
        horizon,
        n_users,
        x_column="time",
        value_column="max_string_error",
        x_label=r"Time $t$",
        y_label="Worst-string error per trial",
        title=time_max_string_formula(ell),
        filename=comparison_filename(filename, comparison),
        comparison=comparison,
        max_x_ticks=MAX_TIME_X_TICKS,
    )


def plot_time_l1_violin(
    trials: pd.DataFrame,
    ell: int,
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
) -> None:
    """Plot trial distributions of L1 error at each release time."""

    selected = trials.loc[trials["ell"] == ell]
    filename = config.L1_TIME_TRIAL_VIOLIN_FIGURE_TEMPLATE.format(ell=ell)
    plot_trial_violin(
        selected,
        k,
        horizon,
        n_users,
        x_column="time",
        value_column="l1_error",
        x_label=r"Time $t$",
        y_label=r"$L_1$ error per trial",
        title=time_l1_formula(ell),
        filename=comparison_filename(filename, comparison),
        comparison=comparison,
        max_x_ticks=MAX_TIME_X_TICKS,
        output_root=config.L1_OUTPUT_DIR,
        l1=True,
    )


def validate_combined_time_plot_coverage(
    trials: pd.DataFrame,
    ell_values: list[int],
    k: int,
    horizon: int,
    comparison: PairwiseComparison,
    *,
    value_column: str = "max_string_error",
) -> pd.DataFrame:
    """Return complete two-length data or raise an actionable error."""

    if len(ell_values) != 2 or len(set(ell_values)) != 2:
        raise ValueError("Combined time plot requires two distinct lengths")
    required_columns = {"ell", "mode", "time", value_column}
    missing_columns = required_columns.difference(trials.columns)
    if missing_columns:
        raise ValueError(
            "Combined time plot is missing columns: "
            + ", ".join(sorted(missing_columns))
        )

    selected = trials.loc[trials["ell"].isin(ell_values)].copy()
    expected_times = set(range(k, horizon + 1))
    missing_groups: list[str] = []
    for ell in ell_values:
        for mode in comparison.modes:
            group = selected.loc[
                (selected["ell"] == ell) & (selected["mode"] == mode)
            ]
            observed_times = set(group["time"].astype(int))
            if observed_times != expected_times:
                missing_groups.append(f"ell={ell}, mode={mode}")
    if missing_groups:
        raise ValueError(
            "Combined time plot lacks complete time coverage for "
            + "; ".join(missing_groups)
        )
    return selected


def combined_time_method_kind(mode: str) -> str:
    """Map a metric mode to its stable combined-plot visual identity."""

    if mode in {"ours", CATEGORICAL_EVALUATION_MODE}:
        return "ours"
    if mode in {
        "bun-raw",
        "bun-raw-proportion",
        BUN_BLACKBOX_CATEGORICAL_MODE,
    }:
        return "bun"
    if mode == BUN_DIRECT_CATEGORICAL_MODE:
        return "bun-direct"
    if mode == "bun-debiased":
        return "bun-debiased"
    if mode == "our-private-synopsis":
        return "synopsis"
    raise ValueError(f"Unsupported combined-time plot mode: {mode}")


def combined_time_curve_style(
    ell_index: int, mode: str
) -> tuple[str, str, str, float]:
    """Encode mechanism by color/marker and sorted length by line style."""

    if not 0 <= ell_index < len(COMBINED_LENGTH_LINESTYLES):
        raise ValueError("Combined-time plot supports exactly two lengths")
    method_kind = combined_time_method_kind(mode)
    return (
        COMBINED_METHOD_COLORS[method_kind],
        COMBINED_LENGTH_LINESTYLES[ell_index],
        COMBINED_METHOD_MARKERS[method_kind],
        COMBINED_METHOD_ZORDERS[method_kind],
    )


def plot_combined_time_max_string_means(
    trials: pd.DataFrame,
    ell_values: list[int],
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
    *,
    value_column: str = "max_string_error",
    y_label: str = "Mean worst-string error",
    title: str | None = None,
    filename: str | None = None,
    output_root: Path | None = None,
    l1: bool = False,
) -> None:
    """Plot the across-trial mean for every mechanism-length experiment."""

    selected = validate_combined_time_plot_coverage(
        trials,
        ell_values,
        k,
        horizon,
        comparison,
        value_column=value_column,
    )
    mechanisms = ordered_trial_mechanisms(
        selected,
        "Combined time mean plot",
        value_column,
        "time",
    )
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    experiment_handles: list[Line2D] = []
    plotted_means: list[np.ndarray] = []
    sorted_ell_values = sorted(ell_values)
    curve_count = len(sorted_ell_values) * len(mechanisms)
    for ell_index, ell in enumerate(sorted_ell_values):
        for mechanism_index, ((algorithm, mode), group) in enumerate(
            mechanisms
        ):
            length_group = group.loc[group["ell"] == ell]
            means = length_group.groupby("time", sort=True)[
                value_column
            ].mean()
            color, linestyle, marker, zorder = combined_time_curve_style(
                ell_index, str(mode)
            )
            mark_every = max(
                curve_count, int(np.ceil(len(means) / 10))
            )
            curve_index = ell_index * len(mechanisms) + mechanism_index
            marker_offset = min(
                len(means) - 1,
                curve_index * mark_every // curve_count,
            )
            (handle,) = ax.plot(
                means.index.to_numpy(dtype=int),
                means.to_numpy(dtype=float),
                color=color,
                linestyle=linestyle,
                linewidth=2.4,
                marker=marker,
                markersize=5,
                markerfacecolor="white",
                markeredgewidth=1.3,
                zorder=zorder,
                markevery=(marker_offset, mark_every),
                label=f"{algorithm_label(str(mode), algorithm)}, " + rf"$\ell={ell}$",
            )
            experiment_handles.append(handle)
            plotted_means.append(means.to_numpy(dtype=float))

    mean_values = np.concatenate(plotted_means)
    scale = apply_combined_time_axis_scale(ax, mean_values)
    all_times = sorted(selected["time"].astype(int).unique())
    tick_times = limited_x_tick_values(
        all_times, MAX_COMBINED_TIME_X_TICKS
    )
    ax.set_xticks(tick_times)
    ax.set_xlim(min(all_times) - 0.4, max(all_times) + 0.4)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(f"{y_label}{axis_scale_note(scale)}")
    ax.grid(True, which="major", linewidth=0.5, alpha=0.30)

    fig.suptitle(
        comparison_error_formula(
            title or combined_time_max_string_formula(ell_values), comparison
        ),
        y=0.99,
    )
    fig.legend(
        handles=experiment_handles,
        labels=[handle.get_label() for handle in experiment_handles],
        loc="upper center",
        bbox_to_anchor=(
            0.5, 0.83 if "bun-raw-proportion" in comparison.modes else 0.94
        ),
        ncol=min(len(mechanisms), len(experiment_handles)),
        handlelength=4.0,
        numpoints=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    figure_top = 0.73 if "bun-raw-proportion" in comparison.modes else 0.84
    fig.tight_layout(rect=(0, 0.055, 1, figure_top))
    output_filename = comparison_filename(
        filename or config.COMBINED_TIME_MAX_STRING_MEAN_FIGURE,
        comparison,
    )
    output = comparison_output_dir(
        comparison, output_root=output_root, l1=l1
    ) / output_filename
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_combined_time_l1_means(
    trials: pd.DataFrame,
    ell_values: list[int],
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
) -> None:
    """Plot across-trial mean L1 error for each mechanism and length."""

    plot_combined_time_max_string_means(
        trials,
        ell_values,
        k,
        horizon,
        n_users,
        comparison,
        value_column="l1_error",
        y_label=r"Mean $L_1$ error",
        title=combined_time_l1_formula(ell_values),
        filename=config.L1_COMBINED_TIME_MEAN_FIGURE,
        output_root=config.L1_OUTPUT_DIR,
        l1=True,
    )


def plot_time_variability_outputs(
    error_by_time_trials: pd.DataFrame,
    modes: ExperimentModes,
    k: int,
    horizon: int,
    n_users: int,
) -> None:
    """Render standalone and combined fixed-k time-variability figures."""

    for comparison, comparison_trials in pairwise_comparison_frames(
        error_by_time_trials
    ):
        for ell in modes.time_variability_ell_values:
            plot_time_max_string_violin(
                comparison_trials,
                ell,
                k,
                horizon,
                n_users,
                comparison,
            )
        if modes.combined_time_variability_ell_values:
            plot_combined_time_max_string_means(
                comparison_trials,
                modes.combined_time_variability_ell_values,
                k,
                horizon,
                n_users,
                comparison,
            )


def plot_l1_time_variability_outputs(
    l1_error_by_time_trials: pd.DataFrame,
    modes: ExperimentModes,
    k: int,
    horizon: int,
    n_users: int,
) -> None:
    """Render standalone and combined fixed-k L1 time figures."""

    for comparison, comparison_trials in pairwise_comparison_frames(
        l1_error_by_time_trials
    ):
        for ell in modes.time_variability_ell_values:
            plot_time_l1_violin(
                comparison_trials,
                ell,
                k,
                horizon,
                n_users,
                comparison,
            )
        if modes.combined_time_variability_ell_values:
            plot_combined_time_l1_means(
                comparison_trials,
                modes.combined_time_variability_ell_values,
                k,
                horizon,
                n_users,
                comparison,
            )


def _validate_plot_options(
    setting: str,
    valid_options: set[str],
) -> None:
    """Validate one exact, duplicate-free list of algorithm identifiers."""

    options = getattr(config, setting)
    if not isinstance(options, list):
        raise ValueError(f"{setting} must be a list")
    invalid = [
        option
        for option in options
        if not isinstance(option, str) or option not in valid_options
    ]
    if invalid:
        raise ValueError(
            f"{setting} contains invalid option(s): "
            + ", ".join(repr(option) for option in invalid)
        )
    if len(options) != len(set(options)):
        raise ValueError(f"{setting} must not contain duplicates")


def validate_config() -> None:
    experiment_mode = configured_experiment_mode()
    if experiment_mode == T_SCALING_MODE:
        from t_scaling import validate_settings

        validate_settings(config)
        return
    dataset_loader = get_dataset_loader()
    categorical = dataset_loader.data_kind == CATEGORICAL_DATA_KIND
    if experiment_mode == K_SWEEP_MODE:
        configured_k_sweep_values()
    if categorical:
        scale_settings = ("CATEGORICAL_PLOTS_USE_LOG_SCALE",)
    else:
        _validate_plot_options(
            "private_synopsis_plot_options",
            set(PRIVATE_SYNOPSIS_OPTION_MODES),
        )
        _validate_plot_options(
            "synthetic_dataset_plot_options",
            set(SYNTHETIC_DATASET_OPTION_MODES),
        )
        if not (
            config.private_synopsis_plot_options
            or config.synthetic_dataset_plot_options
        ):
            raise ValueError("Enable at least one algorithm plot option")
        scale_settings = (
            "PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE",
            "PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE",
        )
    for scale_setting in scale_settings:
        if not isinstance(getattr(config, scale_setting), (bool, np.bool_)):
            raise ValueError(f"{scale_setting} must be boolean")
    if not isinstance(
        config.EVALUATE_PATTERN_ERROR_DISTRIBUTION, (bool, np.bool_)
    ):
        raise ValueError(
            "EVALUATE_PATTERN_ERROR_DISTRIBUTION must be boolean"
        )
    if (
        experiment_mode == FIXED_K_MODE
        and config.EVALUATE_PATTERN_ERROR_DISTRIBUTION
    ):
        distribution_bins = config.PATTERN_ERROR_DISTRIBUTION_BINS
        if (
            isinstance(distribution_bins, (bool, np.bool_))
            or not isinstance(distribution_bins, Integral)
            or int(distribution_bins) <= 0
        ):
            raise ValueError(
                "PATTERN_ERROR_DISTRIBUTION_BINS must be a positive integer"
            )
        pattern_error_distribution_ell_values(config.K)
    if (
        experiment_mode == FIXED_K_MODE
        and config.EVALUATE_TIME_VARIABILITY
    ):
        combined_time_scale_settings()
    if not isinstance(config.MULTI_DATASET_MODE, (bool, np.bool_)):
        raise ValueError("MULTI_DATASET_MODE must be boolean")
    if (
        isinstance(config.N_DATASETS, (bool, np.bool_))
        or not isinstance(config.N_DATASETS, Integral)
        or config.N_DATASETS <= 0
    ):
        raise ValueError("N_DATASETS must be a positive integer")
    if (
        config.MULTI_DATASET_MODE
        and not dataset_loader.supports_independent_draws
    ):
        raise ValueError(
            "MULTI_DATASET_MODE requires a dataset loader that supports "
            "independent draws"
        )
    if (
        isinstance(config.N_TRIALS, (bool, np.bool_))
        or not isinstance(config.N_TRIALS, Integral)
        or config.N_TRIALS <= 0
    ):
        raise ValueError("N_TRIALS must be a positive integer")
    if not np.isfinite(config.RHO) or config.RHO <= 0:
        raise ValueError("RHO must be positive and finite")
    if not np.isfinite(config.BETA) or not 0 < config.BETA < 1:
        raise ValueError("BETA must lie in (0, 1)")
    if (
        not np.isfinite(config.DELTA)
        or not 0 < config.DELTA < 1
    ):
        raise ValueError("DELTA must lie in (0, 1)")
    if (
        not categorical
        and (
            not isinstance(config.RAW_BASELINE_ESTIMAND, str)
            or config.RAW_BASELINE_ESTIMAND not in RAW_BASELINE_MODES
        )
    ):
        raise ValueError(
            "RAW_BASELINE_ESTIMAND must be 'normalized-count' or "
            "'paper-proportion'"
        )


def _assemble_error_experiment_result(
    dataset_length_rows: list[dict[str, object]],
    dataset_time_rows: list[dict[str, object]],
    tracking_rows: list[dict[str, object]],
    dataset_pattern_error_rows: list[dict[str, object]] | None = None,
    *,
    dataset_l1_length_rows: list[dict[str, object]] | None = None,
    dataset_l1_time_rows: list[dict[str, object]] | None = None,
    dataset_count: int,
    n_users: int,
    modes: ExperimentModes,
    privacy: pd.DataFrame,
    failed_mode_trials: set[tuple[str, int]] | None = None,
) -> ErrorExperimentResult:
    """Apply shared dataset/trial aggregation to mechanism-level rows."""

    error_by_length_rows = average_error_rows_across_datasets(
        dataset_length_rows,
        dataset_count,
        excluded_mode_trials=failed_mode_trials,
    )
    error_by_time_rows = average_error_rows_across_datasets(
        dataset_time_rows,
        dataset_count,
        excluded_mode_trials=failed_mode_trials,
    )
    error_by_length_trials = pd.DataFrame(error_by_length_rows)
    error_by_time_trials = pd.DataFrame(error_by_time_rows)
    l1_error_by_length_trials = pd.DataFrame(
        average_error_rows_across_datasets(
            dataset_l1_length_rows or [],
            dataset_count,
            excluded_mode_trials=failed_mode_trials,
        )
    )
    l1_error_by_time_trials = pd.DataFrame(
        average_error_rows_across_datasets(
            dataset_l1_time_rows or [],
            dataset_count,
            excluded_mode_trials=failed_mode_trials,
        )
    )
    pattern_error_distribution = pd.DataFrame(
        summarize_pattern_error_distribution(
            dataset_pattern_error_rows or [],
            dataset_count,
            excluded_mode_trials=failed_mode_trials,
        )
    )
    summarize_max_error = bool(
        modes.enabled_definitions.get(AVERAGE_TRIALS_REST_MAX, False)
    )
    summarize_variability = bool(
        modes.enabled_definitions.get(TRIAL_VARIABILITY, False)
    )
    error_by_length_summary = (
        summarize_error_by_length(
            error_by_length_trials,
            n_users,
            summarize_max_error,
        )
        if not error_by_length_trials.empty
        else pd.DataFrame()
    )
    l1_error_by_length_summary = (
        summarize_l1_error_by_length(
            l1_error_by_length_trials,
            n_users,
            summarize_max_error,
        )
        if not l1_error_by_length_trials.empty
        else pd.DataFrame()
    )
    trial_variability_summary = (
        summarize_trial_variability(error_by_length_trials)
        if summarize_variability
        else pd.DataFrame()
    )

    tracking = pd.DataFrame(tracking_rows)
    if not tracking.empty:
        tracking_groups = tracking.groupby(
            ["algorithm", "trial"], sort=False
        )["succeeded"]
        execution_counts = tracking_groups.transform("size")
        if not bool((execution_counts == dataset_count).all()):
            raise RuntimeError(
                "Mechanism tracking is missing a dataset execution"
            )
        tracking["logical_trial_succeeded"] = (
            tracking_groups.transform("all").astype(bool)
        )
        if "algorithm" in privacy.columns:
            executed_algorithms = set(tracking["algorithm"].astype(str))
            privacy = privacy.loc[
                privacy["algorithm"].isin(executed_algorithms)
            ].reset_index(drop=True)

    return ErrorExperimentResult(
        error_by_length_trials=error_by_length_trials,
        error_by_time_trials=error_by_time_trials,
        error_by_length_summary=error_by_length_summary,
        trial_variability_summary=trial_variability_summary,
        tracking=tracking,
        privacy=privacy,
        pattern_error_distribution=pattern_error_distribution,
        l1_error_by_length_trials=l1_error_by_length_trials,
        l1_error_by_time_trials=l1_error_by_time_trials,
        l1_error_by_length_summary=l1_error_by_length_summary,
    )


def _optional_evaluated_rows(
    evaluated: object,
    attribute: str,
) -> list[dict[str, object]] | tuple[dict[str, object], ...]:
    """Return an optional evaluator row collection, tolerating legacy mocks."""

    rows = getattr(evaluated, attribute, ())
    return rows if isinstance(rows, (list, tuple)) else ()


def _present_fixed_error_experiment_result(
    result: ErrorExperimentResult,
    modes: ExperimentModes,
    *,
    k: int,
    horizon: int,
    n_users: int,
) -> None:
    """Persist and plot the common fixed-k result schema."""

    length_plot_settings = [
        (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX_FORMULA,
            config.AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE,
        ),
    ]
    # Save diagnostics before plotting so an empty successful-trial set remains
    # inspectable when plot coverage validation raises an actionable error.
    csv_error_experiment_results(
        n_users,
        horizon,
        result.error_by_length_trials,
        result.error_by_time_trials,
        result.error_by_length_summary,
        result.trial_variability_summary,
        result.tracking,
        result.privacy,
        l1_error_by_length_trials=result.l1_error_by_length_trials,
        l1_error_by_time_trials=result.l1_error_by_time_trials,
        l1_error_by_length_summary=result.l1_error_by_length_summary,
    )
    pattern_distribution_outputs = prepare_pattern_error_distribution_bins(
        result.pattern_error_distribution,
        modes.pattern_error_ell_values or [],
        n_users,
    )
    if pattern_distribution_outputs:
        csv_pattern_error_distribution(
            pd.concat(
                [frame for _, frame in pattern_distribution_outputs],
                ignore_index=True,
            ),
            n_users,
            horizon,
        )
    if any(enabled for enabled, *_ in length_plot_settings):
        for comparison, comparison_summary in pairwise_comparison_frames(
            result.error_by_length_summary
        ):
            for enabled, definition, title, filename in length_plot_settings:
                if enabled:
                    plot_error_by_length(
                        comparison_summary,
                        k,
                        definition,
                        title,
                        comparison_filename(filename, comparison),
                        horizon,
                        n_users,
                        comparison,
                    )
    if config.EVALUATE_TRIAL_VARIABILITY:
        for comparison, comparison_trials in pairwise_comparison_frames(
            result.error_by_length_trials
        ):
            for spec in trial_plot_specs():
                pair_spec = comparison_trial_plot_spec(spec, comparison)
                plot_trial_strip_chart(
                    comparison_trials,
                    k,
                    horizon,
                    n_users,
                    pair_spec,
                    comparison,
                )
                plot_trial_violin(
                    comparison_trials,
                    k,
                    horizon,
                    n_users,
                    x_column="ell",
                    value_column=spec.value_column,
                    x_label=r"String length $\ell$",
                    y_label=spec.y_label,
                    title=pair_spec.violin_title,
                    filename=pair_spec.violin_filename,
                    comparison=comparison,
                )
    if config.EVALUATE_TIME_VARIABILITY:
        plot_time_variability_outputs(
            result.error_by_time_trials,
            modes,
            k,
            horizon,
            n_users,
        )
    for comparison, binned in pattern_distribution_outputs:
        plot_pattern_error_distribution(
            binned,
            k,
            horizon,
            n_users,
            comparison,
        )
    _present_fixed_l1_error_plots(
        result,
        modes,
        k=k,
        horizon=horizon,
        n_users=n_users,
    )
    print_error_experiment_results(
        result.error_by_length_summary,
        result.privacy,
        length_plot_settings,
    )


def _present_fixed_l1_error_plots(
    result: ErrorExperimentResult,
    modes: ExperimentModes,
    *,
    k: int,
    horizon: int,
    n_users: int,
) -> None:
    """Render only norm-dependent L1 plots from the shared trial releases."""

    if (
        config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        and not result.l1_error_by_length_summary.empty
    ):
        for comparison, comparison_summary in pairwise_comparison_frames(
            result.l1_error_by_length_summary
        ):
            plot_error_by_length(
                comparison_summary,
                k,
                AVERAGE_TRIALS_REST_L1,
                AVERAGE_TRIALS_MAX_TIME_L1_FORMULA,
                comparison_filename(
                    config.L1_AVERAGE_TRIALS_MAX_TIME_ERROR_FIGURE,
                    comparison,
                ),
                horizon,
                n_users,
                comparison,
                output_root=config.L1_OUTPUT_DIR,
                l1=True,
                primary_y_label=r"$L_1$ error",
                raw_y_label=r"Raw-proportion $L_1$ error",
            )

    if (
        config.EVALUATE_TRIAL_VARIABILITY
        and not result.l1_error_by_length_trials.empty
    ):
        for comparison, comparison_trials in pairwise_comparison_frames(
            result.l1_error_by_length_trials
        ):
            for spec in l1_trial_plot_specs():
                pair_spec = comparison_trial_plot_spec(spec, comparison)
                plot_trial_strip_chart(
                    comparison_trials,
                    k,
                    horizon,
                    n_users,
                    pair_spec,
                    comparison,
                    output_root=config.L1_OUTPUT_DIR,
                    l1=True,
                )
                plot_trial_violin(
                    comparison_trials,
                    k,
                    horizon,
                    n_users,
                    x_column="ell",
                    value_column=spec.value_column,
                    x_label=r"String length $\ell$",
                    y_label=spec.y_label,
                    title=pair_spec.violin_title,
                    filename=pair_spec.violin_filename,
                    comparison=comparison,
                    output_root=config.L1_OUTPUT_DIR,
                    l1=True,
                )

    if (
        config.EVALUATE_TIME_VARIABILITY
        and not result.l1_error_by_time_trials.empty
    ):
        plot_l1_time_variability_outputs(
            result.l1_error_by_time_trials,
            modes,
            k,
            horizon,
            n_users,
        )


def _validated_dataset_collection(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
) -> list[np.ndarray]:
    """Normalize one experiment's panels and enforce their shared shape."""

    dataset_collection = (
        [datasets] if isinstance(datasets, np.ndarray) else list(datasets)
    )
    if not dataset_collection:
        raise ValueError("At least one dataset is required")
    configured_count = configured_dataset_count()
    if len(dataset_collection) != configured_count:
        raise ValueError(
            f"Expected {configured_count} configured dataset(s), received "
            f"{len(dataset_collection)}"
        )
    expected_shape = (n_users, horizon)
    for dataset, data in enumerate(dataset_collection):
        if data.shape != expected_shape:
            raise ValueError(
                f"Dataset {dataset} has shape {data.shape}; expected "
                f"{expected_shape}"
            )
    return dataset_collection


def _run_categorical_error_experiment_for_k(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
    modes: ExperimentModes,
    *,
    k: int,
    seed_grid: list[list[tuple[np.random.SeedSequence, ...]]],
    evaluation_modes: tuple[str, ...],
    present_fixed_outputs: bool,
) -> ErrorExperimentResult:
    """Run the categorical reduction and native categorical metrics."""

    dataset_collection = _validated_dataset_collection(
        datasets, n_users, horizon
    )
    if not 1 <= k <= horizon:
        raise ValueError(f"k={k} must lie in [1, {horizon}]")
    selected_modes = tuple(dict.fromkeys(evaluation_modes))
    invalid_modes = set(selected_modes).difference(CATEGORICAL_EVALUATION_MODES)
    if not selected_modes or invalid_modes:
        raise ValueError(
            "Categorical evaluation_modes must contain supported categorical "
            "mechanisms"
        )
    run_categorical_ours = CATEGORICAL_EVALUATION_MODE in selected_modes
    run_categorical_blackbox_bun = (
        BUN_BLACKBOX_CATEGORICAL_MODE in selected_modes
    )
    run_categorical_direct_bun = (
        BUN_DIRECT_CATEGORICAL_MODE in selected_modes
    )
    pattern_error_modes = (
        {
            mode
            for comparison in pairwise_comparisons()
            for mode in comparison.modes
        }
        if modes.pattern_error_ell_values
        else set()
    )

    alphabet = resolve_experiment_alphabet(dataset_collection)
    bits_per_category = (len(alphabet) - 1).bit_length()
    binary_window_length = bits_per_category * k
    binary_horizon = bits_per_category * horizon
    blackbox_n_pad = 0
    if run_categorical_blackbox_bun:
        blackbox_n_pad = padding_per_bin(
            binary_window_length,
            binary_horizon,
            config.RHO,
            config.BETA,
            config.PADDING_RULE,
            config.FIXED_PADDING_PER_BIN,
        )
        print(
            f"k={k}: categorical Bun reduction uses binary K="
            f"{binary_window_length}, H={binary_horizon}, padding="
            f"{blackbox_n_pad:,} per binary window bin"
        )
    direct_n_pad = 0
    if run_categorical_direct_bun:
        direct_n_pad = categorical_padding_per_bin(
            k,
            horizon,
            config.RHO,
            config.BETA,
            len(alphabet),
            rule=config.PADDING_RULE,
            fixed_padding=config.FIXED_PADDING_PER_BIN,
        )
        print(
            f"k={k}: direct categorical Bun extension uses "
            f"{len(alphabet) ** k:,} native categorical window bins, "
            f"padding={direct_n_pad:,} per bin"
        )
    metric_options = modes.metric_options
    dataset_length_rows: list[dict[str, object]] = []
    dataset_time_rows: list[dict[str, object]] = []
    dataset_l1_length_rows: list[dict[str, object]] = []
    dataset_l1_time_rows: list[dict[str, object]] = []
    dataset_pattern_error_rows: list[dict[str, object]] = []
    tracking_rows: list[dict[str, object]] = []
    failed_mode_trials: set[tuple[str, int]] = set()
    dataset_count = len(dataset_collection)

    for dataset, data in enumerate(dataset_collection):
        true_counts = categorical_suffix_histograms(
            data,
            alphabet=alphabet,
            max_length=k,
        )
        for trial in range(config.N_TRIALS):
            categorical_seed, blackbox_bun_seed, direct_bun_seed = (
                seed_grid[dataset][trial]
            )

            if run_categorical_ours:
                started = perf_counter()
                categorical_result = run_categorical_algorithm(
                    data,
                    alphabet,
                    k,
                    config.RHO,
                    np.random.default_rng(categorical_seed),
                )
                categorical_result["runtime_seconds"] = (
                    perf_counter() - started
                )
                errors = evaluate_categorical_error_metrics(
                    categorical_result,
                    true_counts,
                    n_users,
                    k,
                    modes.evaluated_length_ell_values,
                    trial,
                    mode=CATEGORICAL_EVALUATION_MODE,
                    time_ell_values=modes.evaluated_time_ell_values,
                    pattern_error_ell_values=(
                        modes.pattern_error_ell_values or []
                    )
                    if CATEGORICAL_EVALUATION_MODE in pattern_error_modes
                    else [],
                    **metric_options,
                )
                dataset_length_rows.extend(
                    {**row, "dataset": dataset} for row in errors.by_length
                )
                dataset_time_rows.extend(
                    {**row, "dataset": dataset} for row in errors.by_time
                )
                dataset_l1_length_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(
                        errors, "l1_by_length"
                    )
                )
                dataset_l1_time_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(errors, "l1_by_time")
                )
                if modes.pattern_error_ell_values:
                    dataset_pattern_error_rows.extend(
                        {**row, "dataset": dataset}
                        for row in errors.by_pattern_error
                    )
                tracking_rows.append(
                    {
                        **tracking_record(categorical_result, trial),
                        "dataset": dataset,
                    }
                )
                del categorical_result

            if run_categorical_blackbox_bun:
                try:
                    started = perf_counter()
                    bun_result = bun_blackbox_categorical(
                        data,
                        alphabet,
                        k,
                        config.RHO,
                        blackbox_n_pad,
                        np.random.default_rng(blackbox_bun_seed),
                    )
                    bun_result["runtime_seconds"] = perf_counter() - started
                    errors = evaluate_categorical_error_metrics(
                        bun_result,
                        true_counts,
                        n_users,
                        k,
                        modes.evaluated_length_ell_values,
                        trial,
                        mode=BUN_BLACKBOX_CATEGORICAL_MODE,
                        time_ell_values=modes.evaluated_time_ell_values,
                        pattern_error_ell_values=(
                            modes.pattern_error_ell_values or []
                        )
                        if BUN_BLACKBOX_CATEGORICAL_MODE
                        in pattern_error_modes
                        else [],
                        **metric_options,
                    )
                    dataset_length_rows.extend(
                        {**row, "dataset": dataset}
                        for row in errors.by_length
                    )
                    dataset_time_rows.extend(
                        {**row, "dataset": dataset} for row in errors.by_time
                    )
                    dataset_l1_length_rows.extend(
                        {**row, "dataset": dataset}
                        for row in _optional_evaluated_rows(
                            errors, "l1_by_length"
                        )
                    )
                    dataset_l1_time_rows.extend(
                        {**row, "dataset": dataset}
                        for row in _optional_evaluated_rows(
                            errors, "l1_by_time"
                        )
                    )
                    if modes.pattern_error_ell_values:
                        dataset_pattern_error_rows.extend(
                            {**row, "dataset": dataset}
                            for row in errors.by_pattern_error
                        )
                    tracking_rows.append(
                        {
                            **tracking_record(bun_result, trial),
                            "dataset": dataset,
                        }
                    )
                    del bun_result
                except RuntimeError as error:
                    failed_mode_trials.add(
                        (BUN_BLACKBOX_CATEGORICAL_MODE, trial)
                    )
                    prefix = (
                        f"Dataset {dataset + 1}/{dataset_count}, "
                        if dataset_count > 1
                        else ""
                    )
                    print(
                        f"{prefix}k={k}, trial {trial + 1}: categorical Bun "
                        f"reduction failed: {error}"
                    )
                    tracking_rows.append(
                        {
                            **tracking_record(
                                {
                                    "name": (
                                        "Bun et al. through binary reduction"
                                    ),
                                    "mechanism": (
                                        BUN_BLACKBOX_CATEGORICAL_MODE
                                    ),
                                },
                                trial,
                                succeeded=False,
                                error=str(error),
                            ),
                            "dataset": dataset,
                        }
                    )

            if run_categorical_direct_bun:
                try:
                    started = perf_counter()
                    direct_bun_result = run_bun_direct_categorical(
                        data,
                        alphabet,
                        k,
                        config.RHO,
                        direct_n_pad,
                        np.random.default_rng(direct_bun_seed),
                        true_counts=true_counts,
                    )
                    direct_bun_result["runtime_seconds"] = (
                        perf_counter() - started
                    )
                    errors = evaluate_categorical_error_metrics(
                        direct_bun_result,
                        true_counts,
                        n_users,
                        k,
                        modes.evaluated_length_ell_values,
                        trial,
                        mode=BUN_DIRECT_CATEGORICAL_MODE,
                        time_ell_values=modes.evaluated_time_ell_values,
                        pattern_error_ell_values=(
                            modes.pattern_error_ell_values or []
                        )
                        if BUN_DIRECT_CATEGORICAL_MODE
                        in pattern_error_modes
                        else [],
                        **metric_options,
                    )
                    dataset_length_rows.extend(
                        {**row, "dataset": dataset}
                        for row in errors.by_length
                    )
                    dataset_time_rows.extend(
                        {**row, "dataset": dataset}
                        for row in errors.by_time
                    )
                    dataset_l1_length_rows.extend(
                        {**row, "dataset": dataset}
                        for row in _optional_evaluated_rows(
                            errors, "l1_by_length"
                        )
                    )
                    dataset_l1_time_rows.extend(
                        {**row, "dataset": dataset}
                        for row in _optional_evaluated_rows(
                            errors, "l1_by_time"
                        )
                    )
                    if modes.pattern_error_ell_values:
                        dataset_pattern_error_rows.extend(
                            {**row, "dataset": dataset}
                            for row in errors.by_pattern_error
                        )
                    tracking_rows.append(
                        {
                            **tracking_record(direct_bun_result, trial),
                            "dataset": dataset,
                        }
                    )
                    del direct_bun_result
                except RuntimeError as error:
                    failed_mode_trials.add(
                        (BUN_DIRECT_CATEGORICAL_MODE, trial)
                    )
                    prefix = (
                        f"Dataset {dataset + 1}/{dataset_count}, "
                        if dataset_count > 1
                        else ""
                    )
                    print(
                        f"{prefix}k={k}, trial {trial + 1}: direct "
                        f"categorical Bun extension failed: {error}"
                    )
                    tracking_rows.append(
                        {
                            **tracking_record(
                                {
                                    "name": (
                                        "Direct categorical extension of "
                                        "Bun et al."
                                    ),
                                    "mechanism": (
                                        BUN_DIRECT_CATEGORICAL_MODE
                                    ),
                                },
                                trial,
                                succeeded=False,
                                error=str(error),
                            ),
                            "dataset": dataset,
                        }
                    )

            if dataset_count == 1:
                print(f"Completed trial {trial + 1}/{config.N_TRIALS}")
            else:
                print(
                    f"Completed dataset {dataset + 1}/{dataset_count}, "
                    f"trial {trial + 1}/{config.N_TRIALS}"
                )

    privacy = categorical_privacy_table(
        k,
        horizon,
        config.RHO,
        config.DELTA,
        len(alphabet),
    )
    result = _assemble_error_experiment_result(
        dataset_length_rows,
        dataset_time_rows,
        tracking_rows,
        dataset_pattern_error_rows,
        dataset_l1_length_rows=dataset_l1_length_rows,
        dataset_l1_time_rows=dataset_l1_time_rows,
        dataset_count=dataset_count,
        n_users=n_users,
        modes=modes,
        privacy=privacy,
        failed_mode_trials=failed_mode_trials,
    )
    if present_fixed_outputs:
        _present_fixed_error_experiment_result(
            result,
            modes,
            k=k,
            horizon=horizon,
            n_users=n_users,
        )
    return result


def _run_error_experiment_for_k(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
    modes: ExperimentModes,
    *,
    k: int,
    seed_grid: list[list[tuple[np.random.SeedSequence, ...]]],
    evaluation_modes: tuple[str, ...],
    present_fixed_outputs: bool,
) -> ErrorExperimentResult:
    """Run fresh mechanism trials for one explicit k."""

    if is_categorical_experiment():
        return _run_categorical_error_experiment_for_k(
            datasets,
            n_users,
            horizon,
            modes,
            k=k,
            seed_grid=seed_grid,
            evaluation_modes=evaluation_modes,
            present_fixed_outputs=present_fixed_outputs,
        )

    dataset_collection = _validated_dataset_collection(
        datasets, n_users, horizon
    )
    if not 1 <= k <= horizon:
        raise ValueError(f"k={k} must lie in [1, {horizon}]")

    raw_mode = RAW_BASELINE_MODES[config.RAW_BASELINE_ESTIMAND]
    allowed_modes = {
        "ours",
        "our-private-synopsis",
        "bun-debiased",
        raw_mode,
    }
    selected_modes = tuple(dict.fromkeys(evaluation_modes))
    invalid_modes = set(selected_modes).difference(allowed_modes)
    if not selected_modes or invalid_modes:
        raise ValueError(
            "evaluation_modes must contain supported configured modes"
        )
    run_ours = "ours" in selected_modes
    run_synopsis = "our-private-synopsis" in selected_modes
    bun_modes = tuple(
        mode
        for mode in ("bun-debiased", raw_mode)
        if mode in selected_modes
    )
    pattern_error_modes = (
        {
            mode
            for comparison in pairwise_comparisons()
            for mode in comparison.modes
        }
        if modes.pattern_error_ell_values
        else set()
    )

    dataset_count = len(dataset_collection)
    n_pad = 0
    if bun_modes:
        n_pad = padding_per_bin(
            k,
            horizon,
            config.RHO,
            config.BETA,
            config.PADDING_RULE,
            config.FIXED_PADDING_PER_BIN,
        )
        print(
            f"k={k}: Bun fixed-window padding: {n_pad:,} per bin, "
            f"{(1 << k) * n_pad:,} planned records in total"
        )

    metric_options = modes.metric_options
    dataset_length_rows: list[dict[str, object]] = []
    dataset_time_rows: list[dict[str, object]] = []
    dataset_l1_length_rows: list[dict[str, object]] = []
    dataset_l1_time_rows: list[dict[str, object]] = []
    dataset_pattern_error_rows: list[dict[str, object]] = []
    tracking_rows: list[dict[str, object]] = []
    failed_mode_trials: set[tuple[str, int]] = set()

    for dataset, data in enumerate(dataset_collection):
        true_counts = suffix_histograms(data, k)
        for trial in range(config.N_TRIALS):
            ours_seed, bun_seed, synopsis_seed = seed_grid[dataset][trial]
            ours_rng = np.random.default_rng(ours_seed)
            bun_rng = np.random.default_rng(bun_seed)
            synopsis_rng = np.random.default_rng(synopsis_seed)

            if run_ours:
                ours = run_algorithm_1(
                    data,
                    k,
                    config.RHO,
                    ours_rng,
                    true_counts=true_counts,
                )
                ours_errors = evaluate_error_metrics(
                    ours,
                    true_counts,
                    n_users,
                    k,
                    modes.evaluated_length_ell_values,
                    trial,
                    "ours",
                    time_ell_values=modes.evaluated_time_ell_values,
                    pattern_error_ell_values=(
                        modes.pattern_error_ell_values or []
                    )
                    if "ours" in pattern_error_modes
                    else [],
                    **metric_options,
                )
                dataset_length_rows.extend(
                    {**row, "dataset": dataset}
                    for row in ours_errors.by_length
                )
                dataset_time_rows.extend(
                    {**row, "dataset": dataset}
                    for row in ours_errors.by_time
                )
                dataset_l1_length_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(
                        ours_errors, "l1_by_length"
                    )
                )
                dataset_l1_time_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(
                        ours_errors, "l1_by_time"
                    )
                )
                if modes.pattern_error_ell_values:
                    dataset_pattern_error_rows.extend(
                        {**row, "dataset": dataset}
                        for row in ours_errors.by_pattern_error
                    )
                tracking_rows.append(
                    {**tracking_record(ours, trial), "dataset": dataset}
                )
                del ours

            if run_synopsis:
                synopsis = run_our_private_synopsis(
                    data,
                    k,
                    config.RHO,
                    config.BETA,
                    synopsis_rng,
                    true_counts=true_counts,
                )
                processed_lengths = set(synopsis["processed_lengths"])
                synopsis_errors = evaluate_error_metrics(
                    synopsis,
                    true_counts,
                    n_users,
                    k,
                    [
                        ell
                        for ell in modes.evaluated_length_ell_values
                        if ell in processed_lengths
                    ],
                    trial,
                    "our-private-synopsis",
                    time_ell_values=[
                        ell
                        for ell in modes.evaluated_time_ell_values
                        if ell in processed_lengths
                    ],
                    pattern_error_ell_values=[
                        ell
                        for ell in (modes.pattern_error_ell_values or [])
                        if ell in processed_lengths
                    ]
                    if "our-private-synopsis" in pattern_error_modes
                    else [],
                    **metric_options,
                )
                dataset_length_rows.extend(
                    {**row, "dataset": dataset}
                    for row in synopsis_errors.by_length
                )
                dataset_time_rows.extend(
                    {**row, "dataset": dataset}
                    for row in synopsis_errors.by_time
                )
                dataset_l1_length_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(
                        synopsis_errors, "l1_by_length"
                    )
                )
                dataset_l1_time_rows.extend(
                    {**row, "dataset": dataset}
                    for row in _optional_evaluated_rows(
                        synopsis_errors, "l1_by_time"
                    )
                )
                if modes.pattern_error_ell_values:
                    dataset_pattern_error_rows.extend(
                        {**row, "dataset": dataset}
                        for row in synopsis_errors.by_pattern_error
                    )
                tracking_rows.append(
                    {**tracking_record(synopsis, trial), "dataset": dataset}
                )
                del synopsis

            if bun_modes:
                try:
                    bun = run_algorithm_2(
                        data,
                        k,
                        config.RHO,
                        n_pad,
                        bun_rng,
                        true_counts=true_counts,
                    )
                    for evaluation_mode in bun_modes:
                        bun_errors = evaluate_error_metrics(
                            bun,
                            true_counts,
                            n_users,
                            k,
                            modes.evaluated_length_ell_values,
                            trial,
                            evaluation_mode,
                            time_ell_values=modes.evaluated_time_ell_values,
                            pattern_error_ell_values=(
                                modes.pattern_error_ell_values or []
                            )
                            if evaluation_mode in pattern_error_modes
                            else [],
                            **metric_options,
                        )
                        dataset_length_rows.extend(
                            {**row, "dataset": dataset}
                            for row in bun_errors.by_length
                        )
                        dataset_time_rows.extend(
                            {**row, "dataset": dataset}
                            for row in bun_errors.by_time
                        )
                        dataset_l1_length_rows.extend(
                            {**row, "dataset": dataset}
                            for row in _optional_evaluated_rows(
                                bun_errors, "l1_by_length"
                            )
                        )
                        dataset_l1_time_rows.extend(
                            {**row, "dataset": dataset}
                            for row in _optional_evaluated_rows(
                                bun_errors, "l1_by_time"
                            )
                        )
                        if modes.pattern_error_ell_values:
                            dataset_pattern_error_rows.extend(
                                {**row, "dataset": dataset}
                                for row in bun_errors.by_pattern_error
                            )
                    tracking_rows.append(
                        {**tracking_record(bun, trial), "dataset": dataset}
                    )
                    del bun
                except RuntimeError as error:
                    failed_mode_trials.update(
                        (evaluation_mode, trial)
                        for evaluation_mode in bun_modes
                    )
                    prefix = (
                        f"Dataset {dataset + 1}/{dataset_count}, "
                        if dataset_count > 1
                        else ""
                    )
                    print(
                        f"{prefix}k={k}, trial {trial + 1}: Bun "
                        f"fixed-window mechanism failed: {error}"
                    )
                    tracking_rows.append(
                        {
                            **tracking_record(
                                {
                                    "name": (
                                        "Bun et al. fixed-window mechanism"
                                    )
                                },
                                trial,
                                succeeded=False,
                                error=str(error),
                            ),
                            "dataset": dataset,
                        }
                    )

            if dataset_count == 1:
                print(f"Completed trial {trial + 1}/{config.N_TRIALS}")
            else:
                print(
                    f"Completed dataset {dataset + 1}/{dataset_count}, "
                    f"trial {trial + 1}/{config.N_TRIALS}"
                )
        del true_counts

    privacy = privacy_table(k, horizon, config.RHO, config.DELTA)
    result = _assemble_error_experiment_result(
        dataset_length_rows,
        dataset_time_rows,
        tracking_rows,
        dataset_pattern_error_rows,
        dataset_l1_length_rows=dataset_l1_length_rows,
        dataset_l1_time_rows=dataset_l1_time_rows,
        dataset_count=dataset_count,
        n_users=n_users,
        modes=modes,
        privacy=privacy,
        failed_mode_trials=failed_mode_trials,
    )
    if not present_fixed_outputs:
        return result
    _present_fixed_error_experiment_result(
        result,
        modes,
        k=k,
        horizon=horizon,
        n_users=n_users,
    )
    return result


def run_error_experiment(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
    modes: ExperimentModes,
) -> ErrorExperimentResult:
    """Run and present the configured fixed-k mechanism family."""

    if is_categorical_experiment():
        evaluation_modes = CATEGORICAL_EVALUATION_MODES
    else:
        raw_mode = RAW_BASELINE_MODES[config.RAW_BASELINE_ESTIMAND]
        evaluation_modes = (
            "ours",
            "our-private-synopsis",
            "bun-debiased",
            raw_mode,
        )
    return _run_error_experiment_for_k(
        datasets,
        n_users,
        horizon,
        modes,
        k=config.K,
        seed_grid=mechanism_seed_grid(
            config.RANDOM_SEED,
            config.N_TRIALS,
            configured_dataset_count(),
        ),
        evaluation_modes=evaluation_modes,
        present_fixed_outputs=True,
    )


def print_error_experiment_results(
    error_by_length_summary,
    privacy,
    length_plot_settings,
):
    for enabled, definition, _, _ in length_plot_settings:
        if not enabled:
            continue
        selected = error_by_length_summary.loc[
            error_by_length_summary["definition"] == definition
        ]
        if not selected.empty:
            print(f"\n{definition.replace('_', ' ').title()}:")
            print(
                selected[
                    [
                        "algorithm",
                        "estimator",
                        "ell",
                        "normalized_error",
                        "n_scaled_error",
                    ]
                ].to_string(index=False)
            )
    print("\nPrivacy accounting:")
    print(privacy.to_string(index=False))


def csv_error_experiment_results(
    n_users,
    horizon,
    error_by_length_trials,
    error_by_time_trials,
    error_by_length_summary,
    trial_variability_summary,
    tracking,
    privacy,
    *,
    l1_error_by_length_trials=None,
    l1_error_by_time_trials=None,
    l1_error_by_length_summary=None,
):
    # Also replace the complete table set when called without main(). Pattern
    # distributions are written separately after these scalar tables.
    clear_csv_outputs()
    if config.SAVE_CSV_RESULTS:
        config.CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if not error_by_length_trials.empty:
            add_parameters(
                error_by_length_trials, config.K, horizon, n_users
            ).to_csv(
                config.CSV_OUTPUT_DIR / "error_by_length_trials.csv",
                index=False,
            )
            add_parameters(
                error_by_length_summary, config.K, horizon, n_users
            ).to_csv(
                config.CSV_OUTPUT_DIR / "error_by_length_summary.csv",
                index=False,
            )
        if config.EVALUATE_TRIAL_VARIABILITY:
            add_parameters(
                trial_variability_summary,
                config.K,
                horizon,
                n_users,
            ).to_csv(
                config.CSV_OUTPUT_DIR
                / "error_trial_variability_summary.csv",
                index=False,
            )
        if config.EVALUATE_TIME_VARIABILITY:
            add_parameters(
                error_by_time_trials, config.K, horizon, n_users
            ).to_csv(
                config.CSV_OUTPUT_DIR
                / "error_max_string_by_time_trials.csv",
                index=False,
            )
        # Retain the same per-trial values used by the L1 figures, including
        # time averages and per-release errors needed to rebuild violins.
        for filename, frame in (
            ("error_l1_by_length_trials.csv", l1_error_by_length_trials),
            ("error_l1_by_length_summary.csv", l1_error_by_length_summary),
            ("error_l1_by_time_trials.csv", l1_error_by_time_trials),
        ):
            if frame is not None and not frame.empty:
                add_parameters(frame, config.K, horizon, n_users).to_csv(
                    config.CSV_OUTPUT_DIR / filename, index=False
                )
        add_parameters(tracking, config.K, horizon, n_users).to_csv(
            config.CSV_OUTPUT_DIR / "mechanism_tracking.csv", index=False
        )
        add_parameters(privacy, config.K, horizon, n_users).to_csv(
            config.CSV_OUTPUT_DIR / "privacy_summary.csv", index=False
        )


def csv_pattern_error_distribution(
    binned: pd.DataFrame,
    n_users: int,
    horizon: int,
) -> None:
    """Save the numeric bins underlying all pattern-error figures."""

    destination = config.CSV_OUTPUT_DIR / "error_pattern_distribution.csv"
    if destination.is_file():
        destination.unlink()
    if config.SAVE_CSV_RESULTS and not binned.empty:
        config.CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        add_parameters(binned, config.K, horizon, n_users).to_csv(
            destination,
            index=False,
        )


def k_sweep_experiment_modes(k: int) -> ExperimentModes:
    """Return the one required metric configuration for a sweep point."""

    return ExperimentModes(
        ell_values=[k],
        time_variability_ell_values=[],
        enabled_definitions={
            AVERAGE_TRIALS_REST_MAX: True,
            TRIAL_VARIABILITY: False,
            TIME_VARIABILITY: False,
        },
        compute_max_time_max_string=True,
        compute_average_time_max_string=False,
    )


def _frame_with_k(frame: pd.DataFrame, k: int) -> pd.DataFrame:
    """Attach the independently configured k to one point's rows."""

    result = frame.copy()
    result["k"] = k
    return result


def _concatenate_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate per-k outputs without retaining mechanism state."""

    return (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame()
    )


def csv_k_sweep_results(
    result: KSweepResult,
    horizon: int,
    n_users: int,
) -> None:
    """Persist the scalar results of all independently run sweep points."""

    clear_csv_outputs()
    if not config.SAVE_CSV_RESULTS:
        return
    config.CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    add_k_sweep_parameters(
        result.error_by_k_trials, horizon, n_users
    ).to_csv(
        config.CSV_OUTPUT_DIR / "error_by_k_trials.csv", index=False
    )
    add_k_sweep_parameters(
        result.error_by_k_summary, horizon, n_users
    ).to_csv(
        config.CSV_OUTPUT_DIR / "error_by_k_summary.csv", index=False
    )
    for filename, frame in (
        ("error_l1_by_k_trials.csv", result.l1_error_by_k_trials),
        ("error_l1_by_k_summary.csv", result.l1_error_by_k_summary),
    ):
        if not frame.empty:
            add_k_sweep_parameters(frame, horizon, n_users).to_csv(
                config.CSV_OUTPUT_DIR / filename, index=False
            )
    add_k_sweep_parameters(result.tracking, horizon, n_users).to_csv(
        config.CSV_OUTPUT_DIR / "mechanism_tracking.csv", index=False
    )
    add_k_sweep_parameters(result.privacy, horizon, n_users).to_csv(
        config.CSV_OUTPUT_DIR / "privacy_summary.csv", index=False
    )


def validate_k_sweep_coverage(
    summary: pd.DataFrame,
    k_values: tuple[int, ...],
) -> None:
    """Require a plotted result for every configured mode at every k."""

    required = {
        (k, mode)
        for k in k_values
        for mode in selected_k_sweep_modes()
    }
    if {"k", "mode"}.issubset(summary.columns):
        observed = {
            (int(k), str(mode))
            for k, mode in zip(summary["k"], summary["mode"])
        }
    else:
        observed = set()
    missing = sorted(required.difference(observed))
    if missing:
        details = ", ".join(
            f"k={k}: {mode}" for k, mode in missing
        )
        raise ValueError(
            "Cannot plot the k-sweep because no successful trials remain "
            "for " + details
        )


def run_k_sweep_experiment(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
    k_values: list[int] | tuple[int, ...] | None = None,
) -> KSweepResult:
    """Run every selected mechanism from scratch for each configured k."""

    if k_values is None:
        if is_categorical_experiment():
            k_values = configured_k_sweep_values(
                horizon,
                n_users,
                categorical_bits_per_category(datasets),
            )
        else:
            k_values = configured_k_sweep_values(horizon, n_users)
        assert k_values is not None
    else:
        if not isinstance(k_values, (list, tuple)):
            raise ValueError("k values must be a nonempty list or tuple")
        k_values = _normalize_k_sweep_values(
            k_values,
            setting="k values",
            horizon=horizon,
        )

    evaluation_modes = selected_k_sweep_modes()
    if not evaluation_modes:
        raise ValueError("Select at least one mechanism for the k-sweep")

    trial_frames: list[pd.DataFrame] = []
    summary_frames: list[pd.DataFrame] = []
    l1_trial_frames: list[pd.DataFrame] = []
    l1_summary_frames: list[pd.DataFrame] = []
    tracking_frames: list[pd.DataFrame] = []
    privacy_frames: list[pd.DataFrame] = []
    dataset_count = configured_dataset_count()

    for k in k_values:
        print(f"\nStarting k-sweep point k={k} with horizon T={horizon}")
        point = _run_error_experiment_for_k(
            datasets,
            n_users,
            horizon,
            k_sweep_experiment_modes(k),
            k=k,
            seed_grid=k_sweep_mechanism_seed_grid(
                config.RANDOM_SEED,
                k,
                config.N_TRIALS,
                dataset_count,
            ),
            evaluation_modes=evaluation_modes,
            present_fixed_outputs=False,
        )
        trial_frames.append(_frame_with_k(point.error_by_length_trials, k))
        summary_frames.append(
            _frame_with_k(point.error_by_length_summary, k)
        )
        if not point.l1_error_by_length_trials.empty:
            l1_trial_frames.append(
                _frame_with_k(point.l1_error_by_length_trials, k)
            )
        if not point.l1_error_by_length_summary.empty:
            l1_summary_frames.append(
                _frame_with_k(point.l1_error_by_length_summary, k)
            )
        tracking_frames.append(_frame_with_k(point.tracking, k))
        privacy_frames.append(_frame_with_k(point.privacy, k))

    result = KSweepResult(
        error_by_k_trials=_concatenate_frames(trial_frames),
        error_by_k_summary=_concatenate_frames(summary_frames),
        tracking=_concatenate_frames(tracking_frames),
        privacy=_concatenate_frames(privacy_frames),
        l1_error_by_k_trials=_concatenate_frames(l1_trial_frames),
        l1_error_by_k_summary=_concatenate_frames(l1_summary_frames),
    )
    csv_k_sweep_results(result, horizon, n_users)
    validate_k_sweep_coverage(result.error_by_k_summary, k_values)

    for comparison, comparison_summary in pairwise_comparison_frames(
        result.error_by_k_summary
    ):
        plot_error_by_k(
            comparison_summary,
            k_values,
            AVERAGE_TRIALS_REST_MAX,
            K_SWEEP_ERROR_FORMULA,
            comparison_filename(config.K_SWEEP_ERROR_FIGURE, comparison),
            horizon,
            n_users,
            comparison,
        )

    if not result.l1_error_by_k_summary.empty:
        validate_k_sweep_coverage(result.l1_error_by_k_summary, k_values)
        for comparison, comparison_summary in pairwise_comparison_frames(
            result.l1_error_by_k_summary
        ):
            plot_error_by_k(
                comparison_summary,
                k_values,
                AVERAGE_TRIALS_REST_L1,
                K_SWEEP_L1_ERROR_FORMULA,
                comparison_filename(
                    config.L1_K_SWEEP_ERROR_FIGURE, comparison
                ),
                horizon,
                n_users,
                comparison,
                output_root=config.L1_OUTPUT_DIR,
                l1=True,
                primary_y_label=r"$L_1$ error",
                raw_y_label=r"Raw-proportion $L_1$ error",
            )

    print("\nK-sweep average-trials worst-case error:")
    print(
        result.error_by_k_summary[
            [
                "algorithm",
                "estimator",
                "k",
                "normalized_error",
                "n_scaled_error",
                "successful_trials",
            ]
        ].to_string(index=False)
    )
    print("\nPer-k privacy accounting:")
    print(result.privacy.to_string(index=False))
    return result


def get_experiment_modes() -> ExperimentModes:
    ell_values = (
        list(range(1, config.K + 1))
        if config.ELL_VALUES is None
        else sorted({int(value) for value in config.ELL_VALUES})
    )
    if not ell_values or ell_values[0] < 1 or ell_values[-1] > config.K:
        raise ValueError("ELL_VALUES must be contained in {1, ..., K}")
    length_metrics_enabled = any(
        (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            config.EVALUATE_TRIAL_VARIABILITY,
        )
    )
    if (
        length_metrics_enabled
        and not is_categorical_experiment()
        and "our_private_synopsis" in config.private_synopsis_plot_options
    ):
        processed = set(private_synopsis_processed_lengths(config.K))
        if not processed.intersection(ell_values):
            raise ValueError(
                "ELL_VALUES must include at least one length processed by "
                "Sparse private synopsis (ours): "
                + ", ".join(str(value) for value in sorted(processed))
            )
    selected_time_ell_values = (
        time_variability_ell_values(config.K)
        if config.EVALUATE_TIME_VARIABILITY
        else []
    )
    selected_combined_time_ell_values = (
        combined_time_variability_ell_values(config.K)
        if config.EVALUATE_TIME_VARIABILITY
        else []
    )
    selected_pattern_error_ell_values = (
        pattern_error_distribution_ell_values(config.K)
        if config.EVALUATE_PATTERN_ERROR_DISTRIBUTION
        else []
    )

    enabled_definitions = {
        AVERAGE_TRIALS_REST_MAX: (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        ),
        TRIAL_VARIABILITY: config.EVALUATE_TRIAL_VARIABILITY,
        TIME_VARIABILITY: config.EVALUATE_TIME_VARIABILITY,
        PATTERN_ERROR_DISTRIBUTION: (
            config.EVALUATE_PATTERN_ERROR_DISTRIBUTION
        ),
    }
    if not any(enabled_definitions.values()):
        raise ValueError("Enable at least one EVALUATE_* error definition")

    compute_max_time_max_string = (
        config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        or config.EVALUATE_TRIAL_VARIABILITY
    )
    return ExperimentModes(
        ell_values=ell_values,
        time_variability_ell_values=selected_time_ell_values,
        enabled_definitions=enabled_definitions,
        compute_max_time_max_string=compute_max_time_max_string,
        compute_average_time_max_string=config.EVALUATE_TRIAL_VARIABILITY,
        combined_time_variability_ell_values=(
            selected_combined_time_ell_values
        ),
        pattern_error_ell_values=selected_pattern_error_ell_values,
    )


def get_data(*, seed: int | None = None):
    """Load or generate one configured dataset."""

    if seed is None:
        seed = config.RANDOM_SEED
    data = load_with_dataset_loader(
        get_dataset_loader(),
        seed=seed,
        horizon=config.HORIZON,
        max_users=config.MAX_USERS,
    )
    n_users, horizon = data.shape
    if (
        configured_experiment_mode() == FIXED_K_MODE
        and not 1 <= config.K <= horizon
    ):
        raise ValueError(f"K={config.K} must lie in [1, {horizon}]")
    return data, n_users, horizon


def get_datasets() -> tuple[list[np.ndarray], int, int]:
    """Load the fixed dataset collection used by every algorithm trial."""

    global _ACTIVE_CATEGORICAL_ALPHABET
    _ACTIVE_CATEGORICAL_ALPHABET = None
    dataset_count = configured_dataset_count()
    seeds = dataset_generation_seeds(config.RANDOM_SEED, dataset_count)
    datasets: list[np.ndarray] = []
    expected_shape: tuple[int, int] | None = None
    for dataset, seed in enumerate(seeds):
        data, n_users, horizon = get_data(seed=seed)
        if expected_shape is None:
            expected_shape = (n_users, horizon)
        elif (n_users, horizon) != expected_shape:
            raise ValueError(
                "All generated datasets must have the same user count and "
                f"horizon; dataset 0 has {expected_shape}, dataset {dataset} "
                f"has {(n_users, horizon)}"
            )
        datasets.append(data)

    if expected_shape is None:
        raise RuntimeError("No datasets were generated")
    if is_categorical_experiment():
        # Resolve once across the complete collection so inferred alphabets are
        # stable even when independently generated panels omit a category.
        resolve_experiment_alphabet(datasets)
    return datasets, expected_shape[0], expected_shape[1]


def main() -> None:
    validate_config()
    experiment_mode = configured_experiment_mode()

    if experiment_mode == T_SCALING_MODE:
        from t_scaling import run_t_scaling_experiment

        run_t_scaling_experiment(config)
        print("\nDone.")
        return

    datasets, n_users, horizon = get_datasets()

    if experiment_mode == FIXED_K_MODE:
        modes = get_experiment_modes()
        k_values: tuple[int, ...] = ()
    else:
        modes = None
        if is_categorical_experiment():
            resolved_k_values = configured_k_sweep_values(
                horizon,
                n_users,
                categorical_bits_per_category(datasets),
            )
        else:
            resolved_k_values = configured_k_sweep_values(horizon, n_users)
        assert resolved_k_values is not None
        k_values = resolved_k_values
    configure_run_output_paths(
        (config.K,) if experiment_mode == FIXED_K_MODE else k_values,
        horizon,
        n_users,
    )
    clear_csv_outputs()
    save_dataset_snapshots(datasets)
    clear_error_figure_outputs()

    print(
        f"Dataset collection: {len(datasets)} x "
        f"({n_users:,} users x {horizon} time steps)"
    )
    if is_categorical_experiment():
        alphabet = resolve_experiment_alphabet(datasets)
        print(f"Categorical alphabet ({len(alphabet)}): {alphabet}")
    if experiment_mode == FIXED_K_MODE:
        assert modes is not None
        enabled = [
            name
            for name, is_enabled in modes.enabled_definitions.items()
            if is_enabled
        ]
        print("Enabled error definitions: " + ", ".join(enabled))
        print(
            f"k={config.K}, ell={modes.ell_values}, rho={config.RHO}, "
            f"trials={config.N_TRIALS}, datasets/trial={len(datasets)}"
        )
        if modes.pattern_error_ell_values:
            print(
                "Pattern-error distributions: ell="
                + str(modes.pattern_error_ell_values)
            )
        run_error_experiment(datasets, n_users, horizon, modes)
    else:
        print(
            f"k sweep={list(k_values)}, ell=k, "
            f"rho per run={config.RHO}, "
            f"trials={config.N_TRIALS}, datasets/trial={len(datasets)}"
        )
        run_k_sweep_experiment(
            datasets, n_users, horizon, k_values=k_values
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
