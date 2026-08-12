"""Run this file after editing config.py."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config
from algorithms import (
    private_synopsis_processed_lengths,
    run_algorithm_1,
    run_algorithm_2,
    run_our_private_synopsis,
    suffix_histograms,
)
from data_loader import load_dataset
from metrics import (
    ALL_AVERAGE,
    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
    AVERAGE_TRIALS_REST_MAX,
    TIME_VARIABILITY,
    TRIAL_VARIABILITY,
    average_error_rows_across_datasets,
    evaluate_error_metrics,
    padding_per_bin,
    padding_table,
    privacy_table,
    summarize_error_by_length,
    summarize_trial_variability,
    tracking_record,
)

OUR_COLOR = "tab:orange"
OUR_PRIVATE_SYNOPSIS_COLOR = "tab:green"
BUN_COLOR = "tab:blue"
BUN_RAW_COLOR = "tab:cyan"
ERROR_PLOT_TITLE_PAD = 16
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

# The normalized-count padding-inclusive baseline shares the left axis with
# ours. Only the optional paper-proportion estimand needs a separate scale.
RAW_ERROR_MODES = frozenset({"bun-raw-proportion"})
DATASET_SEED_NAMESPACE = 0xD47A5E7


def configured_dataset_count() -> int:
    """Return the number of datasets averaged within each logical trial."""

    return config.N_DATASETS if config.MULTI_DATASET_MODE else 1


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
AVERAGE_TRIALS_REST_MAX_FORMULA = (
    r"$\text{avg}_{r\in\text{trials}}\,"
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\max_{s,\,|s|=\ell}"
    + rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_FORMULA = (
    r"$\text{avg}_{r\in\text{trials}}\,"
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\,\text{avg}_{s,\,|s|=\ell}"
    + rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
ALL_AVERAGE_FORMULA = (
    r"$\text{avg}_{r\in\text{trials}}\,"
    + DATASET_AVERAGE_FORMULA
    + r"\text{avg}_{k\leq t\leq T}\,"
    + r"\text{avg}_{s,\,|s|=\ell}"
    + rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
MAX_TIME_MAX_STRING_FORMULA = (
    r"$M_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\max_{k\leq t\leq T}\max_{s,\,|s|=\ell}"
    + rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)
AVERAGE_TIME_MAX_STRING_FORMULA = (
    r"$A_{r,\ell}="
    + DATASET_AVERAGE_FORMULA
    + r"\text{avg}_{k\leq t\leq T}\,"
    + r"\max_{s,\,|s|=\ell}"
    + rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|$"
)


@dataclass(frozen=True)
class ExperimentModes:
    ell_values: list[int]
    time_variability_ell_values: list[int]
    enabled_definitions: dict[str, bool]
    compute_max_time_max_string: bool
    compute_average_time_max_string: bool
    compute_max_time_average_strings: bool
    compute_all_average: bool

    @property
    def metric_options(self) -> dict[str, bool]:
        return {
            "compute_max_time_max_string": self.compute_max_time_max_string,
            "compute_average_time_max_string": (
                self.compute_average_time_max_string
            ),
            "compute_max_time_average_strings": (
                self.compute_max_time_average_strings
            ),
            "compute_all_average": self.compute_all_average,
        }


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


def algorithm_color(label: str) -> str:
    """Return a stable color for each mechanism across all figures."""
    if label.startswith("Algorithm 1"):
        return OUR_COLOR
    if label == "Our Private Synopsis":
        return OUR_PRIVATE_SYNOPSIS_COLOR
    if "padding included" in label or "raw proportion" in label:
        return BUN_RAW_COLOR
    return BUN_COLOR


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


def pairwise_comparison_frames(
    frame: pd.DataFrame,
) -> list[tuple[PairwiseComparison, pd.DataFrame]]:
    """Split metric data into the two canonical comparison pairs."""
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


def time_average_string_formula(ell: int) -> str:
    """Return the exact per-trial error formula for a fixed length."""
    return (
        rf"$B_{{r,t,\ell}}={DATASET_AVERAGE_FORMULA}"
        rf"\text{{avg}}_{{s,\,|s|=\ell}}"
        rf"|e_{{{ERROR_FORMULA_SUBSCRIPT}}}^{{t}}|,\quad \ell={ell}$"
    )


def comparison_filename(
    filename: str, comparison: PairwiseComparison
) -> str:
    """Give each pairwise figure a stable, collision-free filename."""
    path = Path(filename)
    return str(
        path.with_name(f"{path.stem}_{comparison.key}{path.suffix}")
    )


def comparison_output_dir(comparison: PairwiseComparison) -> Path:
    """Return the dedicated image directory for one plot family."""

    if comparison.key == "ours_vs_private_synopsis":
        return config.PRIVATE_SYNOPSIS_OUTPUT_DIR
    if comparison.key == "ours_vs_private_synthetic_data":
        return config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR
    raise ValueError(f"Unknown comparison key: {comparison.key}")


def clear_error_figure_outputs() -> None:
    """Remove error figures managed by the current dataset-mode run.

    Filenames can depend on configured query lengths, so overwriting only the
    figures generated by the next run would leave obsolete images behind.
    Restrict cleanup to ``error_*.png`` in the two dedicated figure folders;
    padding figures, CSV results, and unrelated files are preserved.
    """

    for output_dir in (
        config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
        config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
    ):
        for output in output_dir.glob("error_*.png"):
            if output.is_file():
                output.unlink()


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


def set_error_plot_title(ax: plt.Axes, title: str) -> None:
    """Set a formula title with consistent separation from the axes."""
    ax.set_title(title, pad=ERROR_PLOT_TITLE_PAD)


def configured_legend_handles(
    frame: pd.DataFrame,
    *axes: plt.Axes,
) -> tuple[list[object], list[str]]:
    """Collect line handles in the algorithm order selected in config."""

    handles_by_label = {}
    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        handles_by_label.update(zip(labels, handles))
    ordered_labels = list(dict.fromkeys(frame["algorithm"].astype(str)))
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
    return (
        f"k={k}, T={horizon}, n={n_users}, trials={config.N_TRIALS}, "
        f"rho={config.RHO:g}, beta={config.BETA:g}{dataset_text}"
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
    result["multi_dataset_mode"] = config.MULTI_DATASET_MODE
    result["datasets_per_trial"] = configured_dataset_count()
    return result


def plot_padding(frame: pd.DataFrame, k: int, horizon: int, n_users: int) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for algorithm, group in frame.groupby("algorithm", sort=False):
        ax.plot(
            group["k"],
            group["total_padding"],
            marker="o",
            color=algorithm_color(algorithm),
            label=algorithm,
        )
    ax.set_yscale("symlog", linthresh=1)
    ax.set_xlabel(r"Window size $k$")
    ax.set_ylabel("Total artificial padding records")
    ax.set_title(
        "Artificial Records Required by the Bun Fixed-Window Mechanism\n"
        r"Total padding across $2^k$ bins as window size $k$ increases"
    )
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    ax.grid(True, which="both", linewidth=0.5, alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = config.OUTPUT_DIR / config.PADDING_FIGURE
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_error_by_length(
    summary: pd.DataFrame,
    k: int,
    definition: str,
    title: str,
    filename: str,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
) -> None:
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
        group = group.sort_values("ell")
        x = group["ell"].to_numpy(dtype=float)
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
            marker="o",
            linewidth=2,
            linestyle="--" if uses_raw_error_axis(mode) else "-",
            color=algorithm_color(algorithm),
            label=algorithm,
        )

    ax.axvline(k, linestyle="--", linewidth=1)
    ax.set_xticks(sorted(selected["ell"].unique()))
    ax.set_xlabel(r"String length $\ell$")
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
        raw_error_axis_label(primary_raw_mode)
        if primary_raw_mode is not None and not split_raw_axis
        else "Normalized error"
    )
    ax.set_ylabel(f"{primary_label}{axis_scale_note(left_scale)}")
    if raw_ax is not None and raw_mode is not None:
        raw_scale = apply_comparison_axis_scale(
            raw_ax, np.concatenate(raw_errors), comparison
        )
        raw_ax.set_ylabel(
            f"{raw_error_axis_label(raw_mode)}"
            f"{axis_scale_note(raw_scale)}",
            color=BUN_RAW_COLOR,
        )
        raw_ax.tick_params(axis="y", colors=BUN_RAW_COLOR)
        raw_ax.spines["right"].set_color(BUN_RAW_COLOR)
    set_error_plot_title(ax, title)
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    ax.grid(True, linewidth=0.5, alpha=0.35)
    legend_axes = (ax,) if raw_ax is None else (ax, raw_ax)
    handles, labels = configured_legend_handles(selected, *legend_axes)
    ax.legend(handles, labels, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = comparison_output_dir(comparison) / filename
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


def time_variability_ell_values(k: int) -> list[int]:
    """Return configured or representative lengths for time violin plots."""
    configured = config.TIME_VARIABILITY_ELL_VALUES
    synopsis_is_plotted = (
        "our_private_synopsis" in config.private_synopsis_plot_options
    )
    available = (
        list(private_synopsis_processed_lengths(k))
        if synopsis_is_plotted
        else list(range(1, k + 1))
    )
    if configured is None:
        if k <= 3:
            return available
        if not synopsis_is_plotted:
            return sorted(
                {max(1, k // 5), max(1, k // 2), k - 1}
            )
        return sorted(
            {
                available[0],
                available[len(available) // 2],
                available[-1],
            }
        )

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
                "by Our Private Synopsis: "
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
        color = algorithm_color(str(algorithm))
        ell = group["ell"].to_numpy(dtype=float)
        error = group[spec.value_column].to_numpy(dtype=float)
        x = ell + offset + jitter_rng.uniform(-0.055, 0.055, len(group))
        ax.scatter(
            x,
            error,
            s=11,
            color=color,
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
                marker="o",
                linewidth=2.2,
                markersize=5,
                label=str(algorithm),
            )
        )

    scale = apply_comparison_axis_scale(ax, all_values, comparison)
    scale_note = axis_scale_note(scale)

    algorithm_handles.append(
        Line2D(
            [0],
            [0],
            color="0.25",
            linewidth=2.6,
            label="Mean across trials",
        )
    )
    ax.set_xticks(all_ell_values)
    ax.set_xlim(min(all_ell_values) - 0.6, max(all_ell_values) + 0.6)
    ax.set_xlabel(r"String length $\ell$")
    ax.set_ylabel(f"{spec.y_label}{scale_note}")
    set_error_plot_title(ax, spec.strip_title)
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
    output = comparison_output_dir(comparison) / spec.strip_filename
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def trial_plot_mechanism_offsets(
    x_column: str, mechanism_count: int
) -> np.ndarray:
    """Return horizontal positions for overlaid or dodged trial plots."""

    if x_column == "ell" or mechanism_count == 1:
        return np.zeros(mechanism_count, dtype=float)
    return np.linspace(-0.24, 0.24, mechanism_count)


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
) -> None:
    """Plot trial densities over a chosen x variable."""

    mechanisms = ordered_trial_mechanisms(
        trials, "Trial violin plot", value_column, x_column
    )
    all_x_values = sorted(trials[x_column].astype(int).unique())
    all_values = trials[value_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(all_values)) or np.any(all_values < 0):
        raise ValueError("Normalized errors must be finite and nonnegative")

    scale = comparison_axis_scale(all_values, comparison)
    use_log = scale == "log"
    plotted_all_values = np.log10(all_values) if use_log else all_values
    offsets = trial_plot_mechanism_offsets(x_column, len(mechanisms))
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    algorithm_handles = []

    for offset, ((algorithm, mode), group) in zip(offsets, mechanisms):
        color = algorithm_color(str(algorithm))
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
                label=str(algorithm),
            )
        )

    if scale == "log":
        min_exponent = int(np.floor(plotted_all_values.min()))
        max_exponent = int(np.ceil(plotted_all_values.max()))
        exponents = np.arange(min_exponent, max_exponent + 1)
        ax.set_yticks(
            exponents,
            labels=[rf"$10^{{{value}}}$" for value in exponents],
        )
        ax.set_ylim(
            plotted_all_values.min() - 0.12,
            plotted_all_values.max() + 0.12,
        )
        scale_note = axis_scale_note(scale)
    elif scale == "symlog":
        positive = all_values[all_values > 0]
        linthresh = float(positive.min() / 10) if positive.size else 1e-6
        ax.set_yscale("symlog", linthresh=linthresh)
        scale_note = axis_scale_note(scale)
    else:
        ax.set_ylim(bottom=0.0)
        scale_note = ""

    algorithm_handles.append(
        Line2D(
            [0],
            [0],
            color="0.25",
            linewidth=2.4,
            label="Mean across trials",
        )
    )
    ax.set_xticks(all_x_values)
    ax.set_xlim(min(all_x_values) - 0.6, max(all_x_values) + 0.6)
    ax.set_xlabel(x_label)
    ax.set_ylabel(f"{y_label}{scale_note}")
    set_error_plot_title(ax, title)
    ax.legend(handles=algorithm_handles, loc="best", frameon=False)
    ax.grid(True, axis="y", linewidth=0.5, alpha=0.30)
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = comparison_output_dir(comparison) / filename
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_time_average_string_violin(
    trials: pd.DataFrame,
    ell: int,
    k: int,
    horizon: int,
    n_users: int,
    comparison: PairwiseComparison,
) -> None:
    """Plot trial distributions of mean string error at each time."""
    selected = trials.loc[trials["ell"] == ell]
    filename = (
        config.TIME_AVERAGE_STRING_TRIAL_VIOLIN_FIGURE_TEMPLATE.format(
            ell=ell
        )
    )
    plot_trial_violin(
        selected,
        k,
        horizon,
        n_users,
        x_column="time",
        value_column="average_string_error",
        x_label=r"Time $t$",
        y_label="Mean string error per trial",
        title=time_average_string_formula(ell),
        filename=comparison_filename(filename, comparison),
        comparison=comparison,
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


def validate_config():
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
    for scale_setting in (
        "PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE",
        "PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE",
    ):
        if not isinstance(getattr(config, scale_setting), (bool, np.bool_)):
            raise ValueError(f"{scale_setting} must be boolean")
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
        and str(config.DATASET_MODE).strip().lower() != "demo"
    ):
        raise ValueError(
            "MULTI_DATASET_MODE currently requires DATASET_MODE = 'demo'; "
            "fixed SIPP/matrix inputs need an explicit resampling policy"
        )
    if (
        isinstance(config.N_TRIALS, (bool, np.bool_))
        or not isinstance(config.N_TRIALS, Integral)
        or config.N_TRIALS <= 0
    ):
        raise ValueError("N_TRIALS must be a positive integer")
    if not np.isfinite(config.RHO) or config.RHO <= 0:
        raise ValueError("RHO must be positive and finite")
    if (
        not np.isfinite(config.BETA)
        or not 0 < config.BETA < 1
    ):
        raise ValueError("BETA must lie in (0, 1)")
    if (
        not np.isfinite(config.DELTA)
        or not 0 < config.DELTA < 1
    ):
        raise ValueError("DELTA must lie in (0, 1)")
    if (
        not isinstance(config.RAW_BASELINE_ESTIMAND, str)
        or config.RAW_BASELINE_ESTIMAND not in RAW_BASELINE_MODES
    ):
        raise ValueError(
            "RAW_BASELINE_ESTIMAND must be 'normalized-count' or "
            "'paper-proportion'"
        )


def run_error_experiment(
    datasets: list[np.ndarray] | np.ndarray,
    n_users: int,
    horizon: int,
    modes: ExperimentModes,
) -> None:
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

    dataset_count = len(dataset_collection)
    n_pad = padding_per_bin(
        config.K,
        horizon,
        config.RHO,
        config.BETA,
        config.PADDING_RULE,
        config.FIXED_PADDING_PER_BIN,
    )
    print(
        f"Bun fixed-window padding: {n_pad:,} per bin, "
        f"{(1 << config.K) * n_pad:,} planned records in total"
    )

    raw_mode = RAW_BASELINE_MODES[config.RAW_BASELINE_ESTIMAND]
    seed_grid = mechanism_seed_grid(
        config.RANDOM_SEED, config.N_TRIALS, dataset_count
    )
    metric_options = modes.metric_options
    dataset_length_rows: list[dict[str, object]] = []
    dataset_time_rows: list[dict[str, object]] = []
    tracking_rows: list[dict[str, object]] = []
    failed_mode_trials: set[tuple[str, int]] = set()

    for dataset, data in enumerate(dataset_collection):
        true_counts = suffix_histograms(data, config.K)
        for trial in range(config.N_TRIALS):
            ours_seed, bun_seed, synopsis_seed = seed_grid[dataset][trial]
            ours_rng = np.random.default_rng(ours_seed)
            bun_rng = np.random.default_rng(bun_seed)
            synopsis_rng = np.random.default_rng(synopsis_seed)

            ours = run_algorithm_1(
                data,
                config.K,
                config.RHO,
                ours_rng,
                true_counts=true_counts,
            )
            ours_errors = evaluate_error_metrics(
                ours,
                true_counts,
                n_users,
                config.K,
                modes.ell_values,
                trial,
                "ours",
                time_ell_values=modes.time_variability_ell_values,
                **metric_options,
            )
            dataset_length_rows.extend(
                {**row, "dataset": dataset}
                for row in ours_errors.by_length
            )
            dataset_time_rows.extend(
                {**row, "dataset": dataset} for row in ours_errors.by_time
            )
            tracking_rows.append(
                {**tracking_record(ours, trial), "dataset": dataset}
            )
            del ours

            synopsis = run_our_private_synopsis(
                data,
                config.K,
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
                config.K,
                [
                    ell
                    for ell in modes.ell_values
                    if ell in processed_lengths
                ],
                trial,
                "our-private-synopsis",
                time_ell_values=[
                    ell
                    for ell in modes.time_variability_ell_values
                    if ell in processed_lengths
                ],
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
            tracking_rows.append(
                {**tracking_record(synopsis, trial), "dataset": dataset}
            )
            del synopsis

            try:
                bun = run_algorithm_2(
                    data,
                    config.K,
                    config.RHO,
                    n_pad,
                    bun_rng,
                    true_counts=true_counts,
                )
                for evaluation_mode in ("bun-debiased", raw_mode):
                    bun_errors = evaluate_error_metrics(
                        bun,
                        true_counts,
                        n_users,
                        config.K,
                        modes.ell_values,
                        trial,
                        evaluation_mode,
                        time_ell_values=modes.time_variability_ell_values,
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
                tracking_rows.append(
                    {**tracking_record(bun, trial), "dataset": dataset}
                )
                del bun
            except RuntimeError as error:
                failed_mode_trials.update(
                    (evaluation_mode, trial)
                    for evaluation_mode in ("bun-debiased", raw_mode)
                )
                prefix = (
                    f"Dataset {dataset + 1}/{dataset_count}, "
                    if dataset_count > 1
                    else ""
                )
                print(
                    f"{prefix}trial {trial + 1}: Bun fixed-window "
                    f"mechanism failed: {error}"
                )
                tracking_rows.append(
                    {
                        **tracking_record(
                            {"name": "Bun et al. fixed-window mechanism"},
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
    error_by_length_summary = (
        summarize_error_by_length(
            error_by_length_trials,
            n_users,
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            config.EVALUATE_ALL_AVERAGE,
        )
        if not error_by_length_trials.empty
        else pd.DataFrame()
    )
    trial_variability_summary = (
        summarize_trial_variability(error_by_length_trials)
        if config.EVALUATE_TRIAL_VARIABILITY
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
    privacy = privacy_table(config.K, horizon, config.RHO, config.DELTA)

    length_plot_settings = [
        (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX_FORMULA,
            config.AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_FORMULA,
            config.AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_ALL_AVERAGE,
            ALL_AVERAGE,
            ALL_AVERAGE_FORMULA,
            config.ALL_AVERAGE_ERROR_FIGURE,
        ),
    ]
    # Persist trial/failure diagnostics even if a requested plotting mode has
    # no successful runs and plotting must stop with an actionable error.
    csv_error_experiment_results(
        n_users,
        horizon,
        error_by_length_trials,
        error_by_time_trials,
        error_by_length_summary,
        trial_variability_summary,
        tracking,
        privacy,
    )
    if any(enabled for enabled, *_ in length_plot_settings):
        for comparison, comparison_summary in pairwise_comparison_frames(
            error_by_length_summary
        ):
            for enabled, definition, title, filename in length_plot_settings:
                if enabled:
                    plot_error_by_length(
                        comparison_summary,
                        config.K,
                        definition,
                        title,
                        comparison_filename(filename, comparison),
                        horizon,
                        n_users,
                        comparison,
                    )
    if config.EVALUATE_TRIAL_VARIABILITY:
        for comparison, comparison_trials in pairwise_comparison_frames(
            error_by_length_trials
        ):
            for spec in trial_plot_specs():
                pair_spec = comparison_trial_plot_spec(spec, comparison)
                plot_trial_strip_chart(
                    comparison_trials,
                    config.K,
                    horizon,
                    n_users,
                    pair_spec,
                    comparison,
                )
                plot_trial_violin(
                    comparison_trials,
                    config.K,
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
        for comparison, comparison_trials in pairwise_comparison_frames(
            error_by_time_trials
        ):
            for ell in modes.time_variability_ell_values:
                plot_time_average_string_violin(
                    comparison_trials,
                    ell,
                    config.K,
                    horizon,
                    n_users,
                    comparison,
                )
    print_error_experiment_results(
        error_by_length_summary, privacy, length_plot_settings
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
):
    if config.SAVE_CSV_RESULTS:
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
                / "error_average_string_by_time_trials.csv",
                index=False,
            )
        add_parameters(tracking, config.K, horizon, n_users).to_csv(
            config.CSV_OUTPUT_DIR / "mechanism_tracking.csv", index=False
        )
        add_parameters(privacy, config.K, horizon, n_users).to_csv(
            config.CSV_OUTPUT_DIR / "privacy_summary.csv", index=False
        )


def run_padding_experiment(n_users, horizon):
    padding_ks = [k for k in config.PADDING_K_VALUES if 1 <= k <= horizon]
    if not padding_ks:
        raise ValueError(
            f"PADDING_K_VALUES must contain a value in [1, {horizon}]"
        )
    padding_frame = padding_table(
        padding_ks,
        horizon,
        config.RHO,
        config.BETA,
        n_users,
        config.PADDING_RULE,
        config.FIXED_PADDING_PER_BIN,
    )
    plot_padding(padding_frame, config.K, horizon, n_users)

    if config.SAVE_CSV_RESULTS:
        add_parameters(padding_frame, config.K, horizon, n_users).to_csv(
            config.CSV_OUTPUT_DIR / "padding_results.csv", index=False
        )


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
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            config.EVALUATE_ALL_AVERAGE,
            config.EVALUATE_TRIAL_VARIABILITY,
        )
    )
    if (
        length_metrics_enabled
        and "our_private_synopsis" in config.private_synopsis_plot_options
    ):
        processed = set(private_synopsis_processed_lengths(config.K))
        if not processed.intersection(ell_values):
            raise ValueError(
                "ELL_VALUES must include at least one length processed by "
                "Our Private Synopsis: "
                + ", ".join(str(value) for value in sorted(processed))
            )
    selected_time_ell_values = (
        time_variability_ell_values(config.K)
        if config.EVALUATE_TIME_VARIABILITY
        else []
    )

    enabled_definitions = {
        AVERAGE_TRIALS_REST_MAX: (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        ),
        AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS: (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS
        ),
        ALL_AVERAGE: config.EVALUATE_ALL_AVERAGE,
        TRIAL_VARIABILITY: config.EVALUATE_TRIAL_VARIABILITY,
        TIME_VARIABILITY: config.EVALUATE_TIME_VARIABILITY,
    }
    if not any(enabled_definitions.values()):
        raise ValueError("Enable at least one EVALUATE_* error definition")

    compute_max_time_max_string = (
        config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        or config.EVALUATE_TRIAL_VARIABILITY
    )
    compute_max_time_average_strings = (
        config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS
    )
    return ExperimentModes(
        ell_values=ell_values,
        time_variability_ell_values=selected_time_ell_values,
        enabled_definitions=enabled_definitions,
        compute_max_time_max_string=compute_max_time_max_string,
        compute_average_time_max_string=config.EVALUATE_TRIAL_VARIABILITY,
        compute_max_time_average_strings=compute_max_time_average_strings,
        compute_all_average=config.EVALUATE_ALL_AVERAGE,
    )


def get_data(*, seed: int | None = None):
    """Load or generate one configured dataset."""

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.PRIVATE_SYNOPSIS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )
    if config.SAVE_CSV_RESULTS:
        config.CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if seed is None:
        seed = config.RANDOM_SEED
    data = load_dataset(
        mode=config.DATASET_MODE,
        path=config.DATASET_PATH,
        auto_download_sipp=config.AUTO_DOWNLOAD_SIPP,
        sipp_chunk_rows=config.SIPP_CHUNK_ROWS,
        max_users=config.MAX_USERS,
        seed=seed,
        demo_n_users=config.DEMO_N_USERS,
        demo_initial_one_probability=config.DEMO_INITIAL_ONE_PROBABILITY,
        demo_zero_to_one_probability=config.DEMO_ZERO_TO_ONE_PROBABILITY,
        demo_one_to_one_probability=config.DEMO_ONE_TO_ONE_PROBABILITY,
        horizon=config.HORIZON,
    )
    n_users, horizon = data.shape
    if not 1 <= config.K <= horizon:
        raise ValueError(f"K={config.K} must lie in [1, {horizon}]")
    return data, n_users, horizon


def get_datasets() -> tuple[list[np.ndarray], int, int]:
    """Load the fixed dataset collection used by every algorithm trial."""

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
    return datasets, expected_shape[0], expected_shape[1]


def main() -> None:
    validate_config()

    datasets, n_users, horizon = get_datasets()

    modes = get_experiment_modes()
    clear_error_figure_outputs()

    enabled = [
        name
        for name, is_enabled in modes.enabled_definitions.items()
        if is_enabled
    ]
    print("Enabled error definitions: " + ", ".join(enabled))
    print(
        f"Dataset collection: {len(datasets)} x "
        f"({n_users:,} users x {horizon} time steps)"
    )
    print(
        f"k={config.K}, ell={modes.ell_values}, rho={config.RHO}, "
        f"trials={config.N_TRIALS}, datasets/trial={len(datasets)}"
    )

    run_padding_experiment(n_users, horizon)

    run_error_experiment(datasets, n_users, horizon, modes)

    print("\nDone.")


if __name__ == "__main__":
    main()
