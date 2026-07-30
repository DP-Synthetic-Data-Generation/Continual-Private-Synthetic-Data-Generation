"""Run this file after editing config.py."""

from __future__ import annotations

from numbers import Integral

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import config
from algorithms import run_algorithm_1, run_algorithm_2, suffix_histograms
from data_loader import load_dataset
from metrics import (
    ALL_AVERAGE,
    ALL_MAX,
    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
    AVERAGE_TRIALS_REST_MAX,
    TRIAL_VARIABILITY,
    WORST_CASE_OVER_TIME,
    evaluate_error_metrics,
    padding_per_bin,
    padding_table,
    privacy_table,
    summarize_error_by_length,
    summarize_trial_variability,
    summarize_worst_case_over_time,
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


def raw_error_axis_label(mode: str, maximum: bool = False) -> str:
    """Return the right-axis label for the selected raw estimand."""
    prefix = "Maximum " if maximum else ""
    if mode == "bun-raw-proportion":
        return f"{prefix}raw proportion error"
    return f"{prefix}normalized error (padding included)"


def parameter_text(k: int, horizon: int, n_users: int) -> str:
    """Return the core experiment parameters in a compact, reusable form."""
    return (
        f"k={k}, T={horizon}, n={n_users}, "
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
    ax.set_title(r"Padding Size vs. $k$ ($2^k$ Bun baseline bins)")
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


def plot_trial_variability(
    summary: pd.DataFrame,
    k: int,
    horizon: int,
    n_users: int,
) -> None:
    """Plot mean per-trial worst-case error with a one-SD band."""

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    raw_ax = None
    raw_mode = None
    for algorithm, group in summary.groupby("algorithm", sort=False):
        group = group.sort_values("ell")
        mode = str(group["mode"].iloc[0])
        plot_ax = ax
        if uses_raw_error_axis(mode):
            if raw_ax is None:
                raw_ax = ax.twinx()
            plot_ax = raw_ax
            raw_mode = mode

        x = group["ell"].to_numpy(dtype=float)
        mean = group["mean_normalized_error"].to_numpy(dtype=float)
        lower = group["band_lower"].to_numpy(dtype=float)
        upper = group["band_upper"].to_numpy(dtype=float)
        color = algorithm_color(algorithm)
        plot_ax.fill_between(
            x,
            lower,
            upper,
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        plot_ax.plot(
            x,
            mean,
            marker="o",
            linewidth=2.5,
            linestyle="-",
            color=color,
            label=algorithm,
        )

    ax.axvline(k, linestyle="--", linewidth=1)
    ax.set_xticks(sorted(summary["ell"].unique()))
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
    ax.set_title(
        "Trial Variability of Worst-Case Error\n"
        r"Mean $\pm$ one SD across trials after max over $t$ and strings $s$"
    )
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
    output = config.OUTPUT_DIR / config.TRIAL_VARIABILITY_ERROR_FIGURE
    fig.savefig(output, dpi=config.FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def plot_worst_case_over_time(
    summary: pd.DataFrame, k: int, horizon: int, n_users: int
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    raw_ax = None
    raw_mode = None
    for algorithm, group in summary.groupby("algorithm", sort=False):
        group = group.sort_values("time")
        mode = str(group["mode"].iloc[0])
        plot_ax = ax
        if uses_raw_error_axis(mode):
            if raw_ax is None:
                raw_ax = ax.twinx()
            plot_ax = raw_ax
            raw_mode = mode
        plot_ax.plot(
            group["time"].to_numpy(dtype=int),
            group["normalized_error"].to_numpy(dtype=float),
            linewidth=2,
            linestyle="--" if uses_raw_error_axis(mode) else "-",
            color=algorithm_color(algorithm),
            label=algorithm,
        )
    ax.set_xlabel(r"Time $t$")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Maximum normalized error (ours and debiased)")
    if raw_ax is not None and raw_mode is not None:
        raw_ax.set_ylabel(
            raw_error_axis_label(raw_mode, maximum=True),
            color=BUN_RAW_COLOR,
        )
        raw_ax.tick_params(axis="y", colors=BUN_RAW_COLOR)
        raw_ax.spines["right"].set_color(BUN_RAW_COLOR)
        raw_ax.set_ylim(bottom=0.0)
    ax.set_title(
        "Worst-Case Error over Time\n"
        r"Max over trials, lengths $\ell$, and strings"
    )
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
    output = config.OUTPUT_DIR / config.WORST_CASE_OVER_TIME_ERROR_FIGURE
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


def run_error_experiment(data, n_users, horizon, ell_values, compute_trial_max, compute_max_time_average_strings, compute_all_average):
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
    error_by_length_rows: list[dict[str, object]] = []
    error_by_time_rows: list[dict[str, object]] = []
    tracking_rows: list[dict[str, object]] = []

    for trial in range(config.N_TRIALS):
        ours_rng = np.random.default_rng(child_seeds[2 * trial])
        bun_rng = np.random.default_rng(child_seeds[2 * trial + 1])

        ours = run_algorithm_1(
            data, config.K, config.RHO, ours_rng, true_counts=true_counts
        )
        ours_length_rows, ours_time_rows = evaluate_error_metrics(
            ours,
            true_counts,
            n_users,
            config.K,
            ell_values,
            trial,
            "ours",
            compute_trial_max,
            compute_max_time_average_strings,
            compute_all_average,
            config.EVALUATE_WORST_CASE_OVER_TIME,
        )
        error_by_length_rows.extend(ours_length_rows)
        error_by_time_rows.extend(ours_time_rows)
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
            bun_length_rows, bun_time_rows = evaluate_error_metrics(
                bun,
                true_counts,
                n_users,
                config.K,
                ell_values,
                trial,
                "bun-debiased",
                compute_trial_max,
                compute_max_time_average_strings,
                compute_all_average,
                config.EVALUATE_WORST_CASE_OVER_TIME,
            )
            error_by_length_rows.extend(bun_length_rows)
            error_by_time_rows.extend(bun_time_rows)
            if config.INCLUDE_RAW_BASELINE:
                raw_mode = RAW_BASELINE_MODES[
                    config.RAW_BASELINE_ESTIMAND
                ]
                raw_length_rows, raw_time_rows = evaluate_error_metrics(
                    bun,
                    true_counts,
                    n_users,
                    config.K,
                    ell_values,
                    trial,
                    raw_mode,
                    compute_trial_max,
                    compute_max_time_average_strings,
                    compute_all_average,
                    config.EVALUATE_WORST_CASE_OVER_TIME,
                )
                error_by_length_rows.extend(raw_length_rows)
                error_by_time_rows.extend(raw_time_rows)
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
    error_by_time_trials = pd.DataFrame(error_by_time_rows)
    error_by_length_summary = (
        summarize_error_by_length(
            error_by_length_trials,
            n_users,
            config.EVALUATE_ALL_MAX,
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            config.EVALUATE_ALL_AVERAGE,
        )
        if not error_by_length_trials.empty
        else pd.DataFrame()
    )
    error_by_time_summary = (
        summarize_worst_case_over_time(error_by_time_trials, n_users)
        if config.EVALUATE_WORST_CASE_OVER_TIME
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
            config.EVALUATE_ALL_MAX,
            ALL_MAX,
            r"All-Max Error vs. String Length $\ell$",
            config.ALL_MAX_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX,
            AVERAGE_TRIALS_REST_MAX,
            r"Average over Trials of Max Error vs. String Length $\ell$",
            config.AVERAGE_TRIALS_REST_MAX_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
            "Average over Trials of Max-Time, Average-String Error\n"
            r"vs. String Length $\ell$",
            config.AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_ERROR_FIGURE,
        ),
        (
            config.EVALUATE_ALL_AVERAGE,
            ALL_AVERAGE,
            r"All-Average Error vs. String Length $\ell$",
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
        plot_trial_variability(
            trial_variability_summary,
            config.K,
            horizon,
            n_users,
        )
    if config.EVALUATE_WORST_CASE_OVER_TIME:
        plot_worst_case_over_time(
            error_by_time_summary, config.K, horizon, n_users
        )

    csv_error_experiment_results(
        n_users,
        horizon,
        error_by_length_trials,
        error_by_time_trials,
        error_by_length_summary,
        error_by_time_summary,
        trial_variability_summary,
        tracking,
        privacy,
    )
    print_error_experiment_results(error_by_length_summary, error_by_time_summary, privacy, length_plot_settings)
    

def print_error_experiment_results(error_by_length_summary, error_by_time_summary, privacy, length_plot_settings):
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
    if config.EVALUATE_WORST_CASE_OVER_TIME:
        print("\nWorst-case error over time:")
        print(
            error_by_time_summary[
                [
                    "algorithm",
                    "estimator",
                    "time",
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
    error_by_time_summary,
    trial_variability_summary,
    tracking,
    privacy,
):
    if config.SAVE_CSV_RESULTS:
        if not error_by_length_trials.empty:
            add_parameters(
                error_by_length_trials, config.K, horizon, n_users
            ).to_csv(
                config.OUTPUT_DIR / "error_by_length_trials.csv",
                index=False,
            )
            add_parameters(
                error_by_length_summary, config.K, horizon, n_users
            ).to_csv(
                config.OUTPUT_DIR / "error_by_length_summary.csv",
                index=False,
            )
        if config.EVALUATE_TRIAL_VARIABILITY:
            add_parameters(
                trial_variability_summary,
                config.K,
                horizon,
                n_users,
            ).to_csv(
                config.OUTPUT_DIR
                / "error_trial_variability_summary.csv",
                index=False,
            )
        if config.EVALUATE_WORST_CASE_OVER_TIME:
            add_parameters(
                error_by_time_trials, config.K, horizon, n_users
            ).to_csv(
                config.OUTPUT_DIR / "worst_case_error_over_time_trials.csv",
                index=False,
            )
            add_parameters(
                error_by_time_summary, config.K, horizon, n_users
            ).to_csv(
                config.OUTPUT_DIR / "worst_case_error_over_time_summary.csv",
                index=False,
            )
        add_parameters(tracking, config.K, horizon, n_users).to_csv(
            config.OUTPUT_DIR / "mechanism_tracking.csv", index=False
        )
        add_parameters(privacy, config.K, horizon, n_users).to_csv(
            config.OUTPUT_DIR / "privacy_summary.csv", index=False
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
            config.OUTPUT_DIR / "padding_results.csv", index=False
        )


def get_experiment_modes():
    ell_values = (
        list(range(1, config.K + 1))
        if config.ELL_VALUES is None
        else sorted({int(value) for value in config.ELL_VALUES})
    )
    if not ell_values or ell_values[0] < 1 or ell_values[-1] > config.K:
        raise ValueError("ELL_VALUES must be contained in {1, ..., K}")

    enabled_definitions = {
        ALL_MAX: config.EVALUATE_ALL_MAX,
        AVERAGE_TRIALS_REST_MAX: (
            config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        ),
        AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS: (
            config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS
        ),
        ALL_AVERAGE: config.EVALUATE_ALL_AVERAGE,
        WORST_CASE_OVER_TIME: config.EVALUATE_WORST_CASE_OVER_TIME,
        TRIAL_VARIABILITY: config.EVALUATE_TRIAL_VARIABILITY,
    }
    if not any(enabled_definitions.values()):
        raise ValueError("Enable at least one EVALUATE_* error definition")

    compute_trial_max = (
        config.EVALUATE_ALL_MAX
        or config.EVALUATE_AVERAGE_TRIALS_REST_MAX
        or config.EVALUATE_TRIAL_VARIABILITY
    )
    compute_max_time_average_strings = (
        config.EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS
    )
    compute_all_average = config.EVALUATE_ALL_AVERAGE

    
    return ell_values,enabled_definitions,compute_trial_max,compute_max_time_average_strings,compute_all_average

def get_data():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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
    return data,n_users,horizon


def main() -> None:
    validate_config()

    data, n_users, horizon = get_data()

    ell_values, enabled_definitions, compute_trial_max, compute_max_time_average_strings, compute_all_average = get_experiment_modes()

    print("Enabled error definitions: "+ ", ".join(name for name, enabled in enabled_definitions.items() if enabled))
    print(f"Dataset shape: {n_users:,} users x {horizon} time steps")
    print(f"k={config.K}, ell={ell_values}, rho={config.RHO}, trials={config.N_TRIALS}")
    

    run_padding_experiment(n_users, horizon)

    run_error_experiment(data, n_users, horizon, ell_values, compute_trial_max, compute_max_time_average_strings, compute_all_average)

    print("\nDone.")


if __name__ == "__main__":
    main()
