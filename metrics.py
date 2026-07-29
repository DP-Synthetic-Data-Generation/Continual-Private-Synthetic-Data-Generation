"""Padding, configurable error, privacy, and mechanism-tracking metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
import pandas as pd


def padding_per_bin(
    k: int,
    horizon: int,
    rho: float,
    beta: float,
    rule: str = "corrected",
    fixed_padding: int | None = None,
) -> int:
    """Return the integer padding added to each of the 2^k baseline bins."""

    if not 1 <= k <= horizon:
        raise ValueError("Require 1 <= k <= horizon")
    if (
        not math.isfinite(rho)
        or rho <= 0
        or not math.isfinite(beta)
        or not 0 < beta < 1
    ):
        raise ValueError(
            "rho must be positive and finite, and beta must lie in (0,1)"
        )

    if rule == "corrected":
        # Corrected high-probability error bound, with the discrete Gaussian
        # calibrated for replace-one adjacency (squared l2-sensitivity 2).
        value = 2.0 * math.sqrt(
            (2.0 * horizon / rho + 9.0)
            * (k + math.log(horizon) + math.log(4.0 / beta))
        )
    elif rule == "bun-original":
        rounds = horizon - k + 1
        value = (
            math.sqrt(2.0 * rounds / rho) + 1.0 / math.sqrt(2.0)
        ) * math.sqrt(math.log((2**k * rounds) / beta))
    elif rule == "fixed":
        if fixed_padding is None or fixed_padding < 0:
            raise ValueError("FIXED_PADDING_PER_BIN must be a nonnegative integer")
        value = float(fixed_padding)
    else:
        raise ValueError("PADDING_RULE must be 'corrected', 'bun-original', or 'fixed'")
    return int(math.ceil(value))


def padding_table(
    k_values: Iterable[int],
    horizon: int,
    rho: float,
    beta: float,
    n_users: int,
    rule: str,
    fixed_padding: int | None,
) -> pd.DataFrame:
    """Compute total padding; Algorithm 2 uses 2^k padded bins."""

    rows: list[dict[str, float | int | str]] = []
    for k in k_values:
        k = int(k)
        n_pad = padding_per_bin(k, horizon, rho, beta, rule, fixed_padding)
        total = (1 << k) * n_pad
        rows.extend(
            [
                {
                    "algorithm": "Algorithm 1 (ours)",
                    "k": k,
                    "padding_per_bin": 0,
                    "number_of_bins": 1 << k,
                    "total_padding": 0,
                    "padding_ratio": 0.0,
                },
                {
                    "algorithm": "Algorithm 2 (Bun et al.)",
                    "k": k,
                    "padding_per_bin": n_pad,
                    "number_of_bins": 1 << k,
                    "total_padding": total,
                    "padding_ratio": total / n_users,
                },
            ]
        )
    return pd.DataFrame(rows)


ALL_MAX = "all_max"
AVERAGE_TRIALS_REST_MAX = "average_trials_rest_max"
AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS = (
    "average_trials_max_time_average_strings"
)
ALL_AVERAGE = "all_average"
WORST_CASE_OVER_TIME = "worst_case_over_time"


def evaluate_error_metrics(
    result: dict[str, object],
    true_counts: dict[int, np.ndarray],
    n_users: int,
    k: int,
    ell_values: Iterable[int],
    trial: int,
    mode: str,
    compute_trial_max: bool,
    compute_max_time_average_strings: bool,
    compute_all_average: bool,
    compute_worst_case_over_time: bool,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Compute only the per-trial statistics needed by enabled definitions.

    Every statistic uses the common comparison range t = k,...,T. The
    per-length rows are later aggregated over trials. The per-time rows have
    already been maximized over all evaluated lengths and strings.
    """

    counts = result["counts"]
    if not isinstance(counts, dict):
        raise TypeError("result['counts'] must be a dictionary")

    if mode == "ours":
        label = "Algorithm 1 (ours)"
    elif mode == "bun-raw":
        label = "Algorithm 2 (raw padded)"
    elif mode == "bun-debiased":
        label = "Algorithm 2 (debiased)"
    else:
        raise ValueError(f"Unknown evaluation mode: {mode}")

    length_rows: list[dict[str, object]] = []
    worst_by_time: np.ndarray | None = None

    for ell in ell_values:
        ell = int(ell)
        estimated = np.asarray(counts[ell][k - 1 :])
        truth = np.asarray(true_counts[ell][k - 1 :])

        if mode == "ours":
            error = estimated.astype(float)
            error -= truth
            error /= n_users
        elif mode == "bun-raw":
            error = estimated.astype(float)
            error /= int(result["population_size"])
            error -= truth / n_users
        else:
            padding_removed = (
                (1 << (k - ell)) * int(result["padding_per_bin"])
            )
            error = estimated.astype(float)
            error -= padding_removed
            error -= truth
            error /= n_users

        absolute = np.abs(error, out=error)
        if (
            compute_trial_max
            or compute_max_time_average_strings
            or compute_all_average
        ):
            row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "ell": ell,
            }
            if compute_trial_max:
                row["max_time_max_string_error"] = float(absolute.max())
            if compute_max_time_average_strings:
                row["max_time_average_string_error"] = float(
                    absolute.mean(axis=1).max()
                )
            if compute_all_average:
                row["average_time_average_string_error"] = float(
                    absolute.mean()
                )
            length_rows.append(row)

        if compute_worst_case_over_time:
            ell_worst_by_time = absolute.max(axis=1)
            if worst_by_time is None:
                worst_by_time = ell_worst_by_time
            else:
                np.maximum(
                    worst_by_time, ell_worst_by_time, out=worst_by_time
                )

    time_rows: list[dict[str, object]] = []
    if worst_by_time is not None:
        time_rows = [
            {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "time": time,
                "max_length_max_string_error": float(value),
            }
            for time, value in enumerate(worst_by_time, start=k)
        ]
    return length_rows, time_rows


def summarize_error_by_length(
    frame: pd.DataFrame,
    n_users: int,
    enable_all_max: bool,
    enable_average_trials_rest_max: bool,
    enable_average_trials_max_time_average_strings: bool,
    enable_all_average: bool,
) -> pd.DataFrame:
    """Aggregate enabled error definitions over trials."""

    rows: list[dict[str, object]] = []
    for (algorithm, mode, ell), group in frame.groupby(
        ["algorithm", "mode", "ell"], sort=False
    ):
        definitions: list[tuple[str, str, str]] = []
        if enable_all_max:
            definitions.append(
                (ALL_MAX, "max_time_max_string_error", "max")
            )
        if enable_average_trials_rest_max:
            definitions.append(
                (
                    AVERAGE_TRIALS_REST_MAX,
                    "max_time_max_string_error",
                    "mean",
                )
            )
        if enable_average_trials_max_time_average_strings:
            definitions.append(
                (
                    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
                    "max_time_average_string_error",
                    "mean",
                )
            )
        if enable_all_average:
            definitions.append(
                (
                    ALL_AVERAGE,
                    "average_time_average_string_error",
                    "mean",
                )
            )

        for definition, column, trial_aggregation in definitions:
            values = group[column].astype(float)
            if trial_aggregation == "max":
                frequency_error = float(values.max())
            else:
                frequency_error = float(values.mean())
            rows.append(
                {
                    "definition": definition,
                    "algorithm": algorithm,
                    "mode": mode,
                    "ell": int(ell),
                    "successful_trials": int(group["trial"].nunique()),
                    "absolute_frequency_error": frequency_error,
                    "absolute_count_error": frequency_error * n_users,
                }
            )

    columns = [
        "definition",
        "algorithm",
        "mode",
        "ell",
        "successful_trials",
        "absolute_frequency_error",
        "absolute_count_error",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["definition", "mode", "ell"])
        .reset_index(drop=True)
    )


def summarize_worst_case_over_time(
    frame: pd.DataFrame, n_users: int
) -> pd.DataFrame:
    """For each time, maximize absolute error over trials, lengths, and strings."""

    rows: list[dict[str, object]] = []
    for (algorithm, mode, time), group in frame.groupby(
        ["algorithm", "mode", "time"], sort=False
    ):
        frequency_error = float(
            group["max_length_max_string_error"].astype(float).max()
        )
        rows.append(
            {
                "definition": WORST_CASE_OVER_TIME,
                "algorithm": algorithm,
                "mode": mode,
                "time": int(time),
                "successful_trials": int(group["trial"].nunique()),
                "absolute_frequency_error": frequency_error,
                "absolute_count_error": frequency_error * n_users,
            }
        )

    columns = [
        "definition",
        "algorithm",
        "mode",
        "time",
        "successful_trials",
        "absolute_frequency_error",
        "absolute_count_error",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["mode", "time"])
        .reset_index(drop=True)
    )


def tracking_record(
    result: dict[str, object], trial: int, succeeded: bool = True, error: str = ""
) -> dict[str, object]:
    """Flatten the principal runtime and mechanism counters for a CSV row."""

    return {
        "trial": trial,
        "algorithm": result.get("name", "Algorithm 2 (Bun et al.)"),
        "succeeded": succeeded,
        "error": error,
        "runtime_seconds": result.get("runtime_seconds", np.nan),
        "population_size": result.get("population_size", np.nan),
        "planned_padding": result.get("planned_padding", np.nan),
        "realized_population_overhead": result.get(
            "realized_population_overhead", np.nan
        ),
        "em_calls": result.get("em_calls", np.nan),
        "candidate_evaluations": result.get("candidate_evaluations", np.nan),
        "noise_draws": result.get("noise_draws", np.nan),
        "rounding_events": result.get("rounding_events", np.nan),
    }


def privacy_table(k: int, horizon: int, rho: float, delta: float) -> pd.DataFrame:
    """Analytical privacy accounting under replace-one user adjacency."""

    if not 1 <= k <= horizon:
        raise ValueError("Require 1 <= k <= horizon")
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive and finite")
    if not math.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must lie in (0, 1)")

    epsilon_delta = rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))
    epsilon0 = math.sqrt(rho / (k * horizon))
    rounds = horizon - k + 1
    sigma_squared = rounds / rho
    return pd.DataFrame(
        [
            {
                "algorithm": "Algorithm 1 (ours)",
                "zCDP_rho": rho,
                "epsilon_at_delta": epsilon_delta,
                "delta": delta,
                "per_call_epsilon": epsilon0,
                "max_privacy_relevant_calls": 2 * k * horizon,
                "discrete_gaussian_sigma_squared": np.nan,
            },
            {
                "algorithm": "Algorithm 2 (Bun et al.)",
                "zCDP_rho": rho,
                "epsilon_at_delta": epsilon_delta,
                "delta": delta,
                "per_call_epsilon": np.nan,
                "max_privacy_relevant_calls": rounds,
                "discrete_gaussian_sigma_squared": sigma_squared,
            },
        ]
    )
