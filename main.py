"""Run this file after editing config.py."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import config
from algorithms import run_algorithm_1, run_algorithm_2, suffix_histograms
from data_loader import load_dataset
from metrics import (
    ALL_AVERAGE,
    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
    AVERAGE_TRIALS_REST_MAX,
    TRIAL_VARIABILITY,
    evaluate_error_metrics,
    padding_per_bin,
    padding_table,
    privacy_table,
    summarize_error_by_length,
    summarize_trial_variability,
    tracking_record,
)

OUR_COLOR = "tab:orange"
BUN_COLOR = "tab:blue"
BUN_RAW_COLOR = "tab:cyan"
RAW_BASELINE_MODES = {
    "normalized-count": "bun-raw",
    "paper-proportion": "bun-raw-proportion",
}
RAW_ERROR_MODES = frozenset(RAW_BASELINE_MODES.values())


@dataclass(frozen=True)
class ExperimentModes:
    ell_values: list[int]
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


def algorithm_color(label: str) -> str:
    """Return a stable color for each mechanism across all figures."""
    if label.startswith("Algorithm 1"):
        return OUR_COLOR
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


def parameter_text(k: int, horizon: int, n_users: int) -> str:
    """Return the core experiment parameters in a compact, reusable form."""
    return (
        f"k={k}, T={horizon}, n={n_users}, trials={config.N_TRIALS}, "
        f"rho={config.RHO:g}, beta={config.BETA:g}"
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
) -> None:
    selected = summary.loc[summary["definition"] == definition]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    raw_ax = None
    raw_mode = None
    for algorithm, group in selected.groupby("algorithm", sort=False):
        group = group.sort_values("ell")
        x = group["ell"].to_numpy(dtype=float)
        error = group["normalized_error"].to_numpy(dtype=float)
        mode = str(group["mode"].iloc[0])
        plot_ax = ax
        if uses_raw_error_axis(mode):
            if raw_ax is None:
                raw_ax = ax.twinx()
            plot_ax = raw_ax
            raw_mode = mode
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
    ax.set_ylabel("Normalized error (ours and debiased)")
    if raw_ax is not None and raw_mode is not None:
        raw_ax.set_ylabel(
            raw_error_axis_label(raw_mode),
            color=BUN_RAW_COLOR,
        )
        raw_ax.tick_params(axis="y", colors=BUN_RAW_COLOR)
        raw_ax.spines["right"].set_color(BUN_RAW_COLOR)
        raw_ax.set_ylim(bottom=0.0)
    ax.set_title(title)
    fig.text(
        0.5,
        0.01,
        parameter_text(k, horizon, n_users),
        ha="center",
        fontsize=9,
    )
    ax.grid(True, linewidth=0.5, alpha=0.35)
    handles, labels = ax.get_legend_handles_labels()
    if raw_ax is not None:
        raw_handles, raw_labels = raw_ax.get_legend_handles_labels()
        handles += raw_handles
        labels += raw_labels
    ax.legend(handles, labels, frameon=False)
    ax.set_ylim(bottom=0.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    output = config.OUTPUT_DIR / filename
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def trial_plot_specs() -> tuple[TrialPlotSpec, ...]:
    """Return the two per-trial statistics rendered as strip/violin pairs."""
    return (
        TrialPlotSpec(
            value_column="max_time_max_string_error",
            y_label=(
                r"Per-trial $\max_t\max_{|s|=\ell}|e_{r,t,s}|$"
            ),
            strip_title=(
                "Per-Trial Maximum Error over Time and Strings\n"
                "Each point is one trial; lines connect means across trials"
            ),
            violin_title=(
                "Trial Distribution of Maximum Error over Time and Strings\n"
                r"Within each trial: max over $t=k,\ldots,T$ and $|s|=\ell$"
            ),
            strip_filename=config.MAX_TIME_MAX_STRING_TRIAL_STRIP_FIGURE,
            violin_filename=config.MAX_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE,
        ),
        TrialPlotSpec(
            value_column="average_time_max_string_error",
            y_label=(
                r"Per-trial $\mathrm{avg}_t\max_{|s|=\ell}|e_{r,t,s}|$"
            ),
            strip_title=(
                "Per-Trial Time-Average of Maximum String Error\n"
                r"Each point averages $t=k,\ldots,T$ after max over $|s|=\ell$"
            ),
            violin_title=(
                "Trial Distribution of Time-Averaged Maximum String Error\n"
                r"Within each trial: avg over $t=k,\ldots,T$ after max over "
                r"$|s|=\ell$"
            ),
            strip_filename=(
                config.AVERAGE_TIME_MAX_STRING_TRIAL_STRIP_FIGURE
            ),
            violin_filename=(
                config.AVERAGE_TIME_MAX_STRING_TRIAL_VIOLIN_FIGURE
            ),
        ),
    )


def ordered_trial_mechanisms(
    trials: pd.DataFrame,
    plot_name: str,
    value_column: str,
) -> list[tuple[tuple[object, object], pd.DataFrame]]:
    """Validate trial data and return mechanisms in a stable order."""
    required = {
        "trial",
        "algorithm",
        "mode",
        "ell",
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

    mode_order = {
        "ours": 0,
        "bun-debiased": 1,
        "bun-raw": 2,
        "bun-raw-proportion": 2,
    }
    mechanisms = list(
        trials.groupby(["algorithm", "mode"], sort=False)
    )
    mechanisms.sort(
        key=lambda item: mode_order.get(str(item[0][1]), 99)
    )
    return mechanisms


def plot_trial_strip_chart(
    trials: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
    spec: TrialPlotSpec,
) -> None:
    """Plot every trial as a point, dodged by mechanism at each length."""

    mechanisms = ordered_trial_mechanisms(
        trials, "Trial strip chart", spec.value_column
    )
    all_ell_values = sorted(trials["ell"].astype(int).unique())
    all_values = trials[spec.value_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(all_values)) or np.any(all_values < 0):
        raise ValueError("Normalized errors must be finite and nonnegative")

    offsets = (
        np.linspace(-0.24, 0.24, len(mechanisms))
        if len(mechanisms) > 1
        else np.array([0.0])
    )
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

    if np.all(all_values > 0):
        ax.set_yscale("log")
        scale_note = " (log scale)"
    else:
        positive = all_values[all_values > 0]
        linthresh = float(positive.min() / 10) if positive.size else 1e-6
        ax.set_yscale("symlog", linthresh=linthresh)
        scale_note = " (symmetric log scale)"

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
    ax.set_title(spec.strip_title)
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
    output = config.OUTPUT_DIR / spec.strip_filename
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_trial_violin(
    trials: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
    spec: TrialPlotSpec,
) -> None:
    """Plot trial densities as dodged violins on a shared error scale."""

    mechanisms = ordered_trial_mechanisms(
        trials, "Trial violin plot", spec.value_column
    )
    all_ell_values = sorted(trials["ell"].astype(int).unique())
    all_values = trials[spec.value_column].to_numpy(dtype=float)
    if not np.all(np.isfinite(all_values)) or np.any(all_values < 0):
        raise ValueError("Normalized errors must be finite and nonnegative")

    use_log = bool(np.all(all_values > 0))
    plotted_all_values = np.log10(all_values) if use_log else all_values
    offsets = (
        np.linspace(-0.24, 0.24, len(mechanisms))
        if len(mechanisms) > 1
        else np.array([0.0])
    )
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    algorithm_handles = []

    for offset, ((algorithm, mode), group) in zip(offsets, mechanisms):
        color = algorithm_color(str(algorithm))
        mean_positions = []
        plotted_means = []
        for ell, ell_group in group.groupby("ell", sort=True):
            values = ell_group[spec.value_column].to_numpy(dtype=float)
            plotted_values = np.log10(values) if use_log else values
            position = float(ell) + offset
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

    if use_log:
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
        scale_note = " (log scale)"
    else:
        positive = all_values[all_values > 0]
        linthresh = float(positive.min() / 10) if positive.size else 1e-6
        ax.set_yscale("symlog", linthresh=linthresh)
        scale_note = " (symmetric log scale)"

    algorithm_handles.append(
        Line2D(
            [0],
            [0],
            color="0.25",
            linewidth=2.4,
            label="Mean across trials",
        )
    )
    ax.set_xticks(all_ell_values)
    ax.set_xlim(min(all_ell_values) - 0.6, max(all_ell_values) + 0.6)
    ax.set_xlabel(r"String length $\ell$")
    ax.set_ylabel(f"{spec.y_label}{scale_note}")
    ax.set_title(spec.violin_title)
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
    output = config.OUTPUT_DIR / spec.violin_filename
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def validate_config():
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
    data: np.ndarray,
    n_users: int,
    horizon: int,
    modes: ExperimentModes,
) -> None:
    true_counts = suffix_histograms(data, config.K)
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

    seed_sequence = np.random.SeedSequence(config.RANDOM_SEED)
    child_seeds = seed_sequence.spawn(2 * config.N_TRIALS)
    metric_options = modes.metric_options
    error_by_length_rows: list[dict[str, object]] = []
    tracking_rows: list[dict[str, object]] = []

    for trial in range(config.N_TRIALS):
        ours_rng = np.random.default_rng(child_seeds[2 * trial])
        bun_rng = np.random.default_rng(child_seeds[2 * trial + 1])

        ours = run_algorithm_1(
            data, config.K, config.RHO, ours_rng, true_counts=true_counts
        )
        ours_length_rows = evaluate_error_metrics(
            ours,
            true_counts,
            n_users,
            config.K,
            modes.ell_values,
            trial,
            "ours",
            **metric_options,
        )
        error_by_length_rows.extend(ours_length_rows)
        tracking_rows.append(tracking_record(ours, trial))
        del ours

        try:
            bun = run_algorithm_2(
                data,
                config.K,
                config.RHO,
                n_pad,
                bun_rng,
                true_counts=true_counts,
            )
            bun_length_rows = evaluate_error_metrics(
                bun,
                true_counts,
                n_users,
                config.K,
                modes.ell_values,
                trial,
                "bun-debiased",
                **metric_options,
            )
            error_by_length_rows.extend(bun_length_rows)
            if config.INCLUDE_RAW_BASELINE:
                raw_mode = RAW_BASELINE_MODES[
                    config.RAW_BASELINE_ESTIMAND
                ]
                raw_length_rows = evaluate_error_metrics(
                    bun,
                    true_counts,
                    n_users,
                    config.K,
                    modes.ell_values,
                    trial,
                    raw_mode,
                    **metric_options,
                )
                error_by_length_rows.extend(raw_length_rows)
            tracking_rows.append(tracking_record(bun, trial))
            del bun
        except RuntimeError as error:
            print(
                f"Trial {trial + 1}: Bun fixed-window mechanism failed: "
                f"{error}"
            )
            tracking_rows.append(
                tracking_record(
                    {"name": "Bun et al. fixed-window mechanism"},
                    trial,
                    succeeded=False,
                    error=str(error),
                )
            )

        print(f"Completed trial {trial + 1}/{config.N_TRIALS}")

    error_by_length_trials = pd.DataFrame(error_by_length_rows)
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
    privacy = privacy_table(config.K, horizon, config.RHO, config.DELTA)

    length_plot_settings = [
        (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX,
            "Mean Across Trials of Each Trial's Worst-Case Error\n"
            r"Within each trial: max over release times $t$ and strings $s$",
            config.AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            "Mean Across Trials of Each Trial's Maximum Over Time\n"
            r"At each time $t$, error is averaged across strings $s$ of length $\ell$",
            config.AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_ALL_AVERAGE,
            ALL_AVERAGE,
            "Mean Absolute Error Across Trials, Times, and Strings\n"
            r"Shown separately for each string length $\ell$",
            config.ALL_AVERAGE_ERROR_FIGURE,
        ),
    ]
    for enabled, definition, title, filename in length_plot_settings:
        if enabled:
            plot_error_by_length(
                error_by_length_summary,
                config.K,
                definition,
                title,
                filename,
                horizon,
                n_users,
            )
    if config.EVALUATE_TRIAL_VARIABILITY:
        for spec in trial_plot_specs():
            plot_trial_strip_chart(
                error_by_length_trials,
                config.K,
                horizon,
                n_users,
                spec,
            )
            plot_trial_violin(
                error_by_length_trials,
                config.K,
                horizon,
                n_users,
                spec,
            )
    csv_error_experiment_results(
        n_users,
        horizon,
        error_by_length_trials,
        error_by_length_summary,
        trial_variability_summary,
        tracking,
        privacy,
    )
    print_error_experiment_results(
        error_by_length_summary, privacy, length_plot_settings
    )


def print_error_experiment_results(
    error_by_length_summary,
    privacy,
    length_plot_settings,
):
    for enabled, definition, title, _ in length_plot_settings:
        if not enabled:
            continue
        selected = error_by_length_summary.loc[
            error_by_length_summary["definition"] == definition
        ]
        if not selected.empty:
            print(f"\n{title.replace(chr(10), ' ')}:")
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

    enabled_definitions = {
        AVERAGE_TRIALS_REST_MAX: (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        ),
        AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS: (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS
        ),
        ALL_AVERAGE: config.EVALUATE_ALL_AVERAGE,
        TRIAL_VARIABILITY: config.EVALUATE_TRIAL_VARIABILITY,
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
        enabled_definitions=enabled_definitions,
        compute_max_time_max_string=compute_max_time_max_string,
        compute_average_time_max_string=config.EVALUATE_TRIAL_VARIABILITY,
        compute_max_time_average_strings=compute_max_time_average_strings,
        compute_all_average=config.EVALUATE_ALL_AVERAGE,
    )


def get_data():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if config.SAVE_CSV_RESULTS:
        config.CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = load_dataset(
        mode=config.DATASET_MODE,
        path=config.DATASET_PATH,
        auto_download_sipp=config.AUTO_DOWNLOAD_SIPP,
        sipp_chunk_rows=config.SIPP_CHUNK_ROWS,
        max_users=config.MAX_USERS,
        seed=config.RANDOM_SEED,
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


def main() -> None:
    validate_config()

    data, n_users, horizon = get_data()

    modes = get_experiment_modes()

    enabled = [
        name
        for name, is_enabled in modes.enabled_definitions.items()
        if is_enabled
    ]
    print("Enabled error definitions: " + ", ".join(enabled))
    print(f"Dataset shape: {n_users:,} users x {horizon} time steps")
    print(
        f"k={config.K}, ell={modes.ell_values}, rho={config.RHO}, "
        f"trials={config.N_TRIALS}"
    )

    run_padding_experiment(n_users, horizon)

    run_error_experiment(data, n_users, horizon, modes)

    print("\nDone.")


if __name__ == "__main__":
    main()
