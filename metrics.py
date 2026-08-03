"""Padding, configurable error, privacy, and mechanism-tracking metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Integral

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
        if (
            isinstance(fixed_padding, (bool, np.bool_))
            or not isinstance(fixed_padding, Integral)
            or fixed_padding < 0
        ):
            raise ValueError("FIXED_PADDING_PER_BIN must be a nonnegative integer")
        value = float(int(fixed_padding))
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
    """Compute total padding; the Bun baseline uses 2^k padded bins."""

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
                    "algorithm": "Bun et al. fixed-window mechanism",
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
TRIAL_VARIABILITY = "trial_variability"


ESTIMATOR_DEFINITIONS = {
    "ours": "estimated_count / n",
    "bun-raw": "released_padded_count / n",
    "bun-raw-proportion": "released_padded_count / n_star",
    "bun-debiased": "(released_padded_count - padding_count) / n",
}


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

    if (
        isinstance(n_users, (bool, np.bool_))
        or not isinstance(n_users, (int, np.integer))
        or n_users <= 0
    ):
        raise ValueError("n_users must be a positive integer")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")

    counts = result["counts"]
    if not isinstance(counts, dict):
        raise TypeError("result['counts'] must be a dictionary")

    if mode == "ours":
        label = "Algorithm 1 (ours)"
        released_population = n_users
    elif mode == "bun-raw":
        label = "Bun fixed-window (padding included)"
        population_value = result["population_size"]
        if (
            isinstance(population_value, (bool, np.bool_))
            or not isinstance(population_value, (int, np.integer))
        ):
            raise ValueError("population_size must be an integer")
        released_population = int(population_value)
    elif mode == "bun-raw-proportion":
        label = "Bun fixed-window (paper raw proportion)"
        population_value = result["population_size"]
        if (
            isinstance(population_value, (bool, np.bool_))
            or not isinstance(population_value, (int, np.integer))
        ):
            raise ValueError("population_size must be an integer")
        released_population = int(population_value)
    elif mode == "bun-debiased":
        label = "Bun fixed-window (debiased)"
        population_value = result["population_size"]
        if (
            isinstance(population_value, (bool, np.bool_))
            or not isinstance(population_value, (int, np.integer))
        ):
            raise ValueError("population_size must be an integer")
        released_population = int(population_value)
    else:
        raise ValueError(f"Unknown evaluation mode: {mode}")
    if released_population <= 0:
        raise ValueError("released population must be positive")
    estimator = ESTIMATOR_DEFINITIONS[mode]

    length_rows: list[dict[str, object]] = []
    worst_by_time: np.ndarray | None = None

    for ell in ell_values:
        ell = int(ell)
        if not 1 <= ell <= k:
            raise ValueError("ell values must lie in [1, k]")
        if ell not in counts or ell not in true_counts:
            raise KeyError(f"Missing length-{ell} histogram")
        estimated = np.asarray(counts[ell][k - 1 :])
        truth = np.asarray(true_counts[ell][k - 1 :])
        if estimated.ndim != 2 or truth.ndim != 2:
            raise ValueError("Estimated and true histograms must be matrices")
        expected_shape = (estimated.shape[0], 1 << ell)
        if truth.shape != estimated.shape or estimated.shape != expected_shape:
            raise ValueError(
                f"Length-{ell} estimated and true histograms must have "
                f"matching shape (time, {1 << ell})"
            )
        if estimated.shape[0] == 0:
            raise ValueError("No common evaluation times t = k,...,T")
        if np.any(estimated < 0) or np.any(truth < 0):
            raise ValueError("Released and true histograms must be nonnegative")
        if not np.all(truth.sum(axis=1) == n_users):
            raise ValueError("True histograms must sum to n_users")
        if not np.all(estimated.sum(axis=1) == released_population):
            raise ValueError(
                "Released histograms must sum to the released population"
            )

        if mode == "ours":
            error = estimated.astype(float)
            error -= truth
            error /= n_users
        elif mode == "bun-raw":
            error = estimated.astype(float)
            error -= truth
            error /= n_users
        elif mode == "bun-raw-proportion":
            error = estimated.astype(float)
            error /= int(result["population_size"])
            error -= truth / n_users
        else:
            padding_value = result["padding_per_bin"]
            if (
                isinstance(padding_value, (bool, np.bool_))
                or not isinstance(padding_value, (int, np.integer))
                or padding_value < 0
            ):
                raise ValueError("padding_per_bin must be a nonnegative integer")
            padding_removed = (
                (1 << (k - ell)) * int(padding_value)
            )
            error = estimated.astype(float)
            error -= padding_removed
            error -= truth
            error /= n_users

        absolute = np.abs(error, out=error)
        if (
            mode == "bun-raw-proportion"
            and np.any(absolute > 1.0 + 1e-12)
        ):
            raise AssertionError(
                "Paper raw proportion error must lie in [0, 1]"
            )
        if (
            compute_trial_max
            or compute_max_time_average_strings
            or compute_all_average
        ):
            row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "estimator": estimator,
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
                "estimator": estimator,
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
        estimators = group["estimator"].drop_duplicates()
        if len(estimators) != 1:
            raise ValueError("Each mode must use exactly one estimator")
        estimator = str(estimators.iloc[0])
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
                normalized_error = float(values.max())
            else:
                normalized_error = float(values.mean())
            rows.append(
                {
                    "definition": definition,
                    "algorithm": algorithm,
                    "mode": mode,
                    "estimator": estimator,
                    "ell": int(ell),
                    "successful_trials": int(group["trial"].nunique()),
                    "normalized_error": normalized_error,
                    "n_scaled_error": normalized_error * n_users,
                }
            )

    columns = [
        "definition",
        "algorithm",
        "mode",
        "estimator",
        "ell",
        "successful_trials",
        "normalized_error",
        "n_scaled_error",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["definition", "mode", "ell"])
        .reset_index(drop=True)
    )


def summarize_trial_variability(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize moments and quantiles of per-trial worst-case error."""

    columns = [
        "definition",
        "algorithm",
        "mode",
        "estimator",
        "ell",
        "successful_trials",
        "mean_normalized_error",
        "trial_variance",
        "trial_standard_deviation",
        "minimum_normalized_error",
        "q05_normalized_error",
        "q25_normalized_error",
        "median_normalized_error",
        "q75_normalized_error",
        "q95_normalized_error",
        "maximum_normalized_error",
    ]
    if frame.empty:
        return pd.DataFrame(columns=columns)
    if "max_time_max_string_error" not in frame:
        raise ValueError(
            "Trial variability requires max_time_max_string_error"
        )

    rows: list[dict[str, object]] = []
    for (algorithm, mode, ell), group in frame.groupby(
        ["algorithm", "mode", "ell"], sort=False
    ):
        estimators = group["estimator"].drop_duplicates()
        if len(estimators) != 1:
            raise ValueError("Each mode must use exactly one estimator")
        values = group["max_time_max_string_error"].to_numpy(dtype=float)
        mean = float(values.mean())
        variance = float(values.var(ddof=0))
        standard_deviation = math.sqrt(variance)
        quantiles = np.quantile(
            values,
            [0.05, 0.25, 0.50, 0.75, 0.95],
        )
        rows.append(
            {
                "definition": TRIAL_VARIABILITY,
                "algorithm": algorithm,
                "mode": mode,
                "estimator": str(estimators.iloc[0]),
                "ell": int(ell),
                "successful_trials": int(group["trial"].nunique()),
                "mean_normalized_error": mean,
                "trial_variance": variance,
                "trial_standard_deviation": standard_deviation,
                "minimum_normalized_error": float(values.min()),
                "q05_normalized_error": float(quantiles[0]),
                "q25_normalized_error": float(quantiles[1]),
                "median_normalized_error": float(quantiles[2]),
                "q75_normalized_error": float(quantiles[3]),
                "q95_normalized_error": float(quantiles[4]),
                "maximum_normalized_error": float(values.max()),
            }
        )

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["mode", "ell"])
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
        estimators = group["estimator"].drop_duplicates()
        if len(estimators) != 1:
            raise ValueError("Each mode must use exactly one estimator")
        estimator = str(estimators.iloc[0])
        normalized_error = float(
            group["max_length_max_string_error"].astype(float).max()
        )
        rows.append(
            {
                "definition": WORST_CASE_OVER_TIME,
                "algorithm": algorithm,
                "mode": mode,
                "estimator": estimator,
                "time": int(time),
                "successful_trials": int(group["trial"].nunique()),
                "normalized_error": normalized_error,
                "n_scaled_error": normalized_error * n_users,
            }
        )

    columns = [
        "definition",
        "algorithm",
        "mode",
        "estimator",
        "time",
        "successful_trials",
        "normalized_error",
        "n_scaled_error",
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
        "algorithm": result.get(
            "name", "Bun et al. fixed-window mechanism"
        ),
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
                "algorithm": "Bun et al. fixed-window mechanism",
                "zCDP_rho": rho,
                "epsilon_at_delta": epsilon_delta,
                "delta": delta,
                "per_call_epsilon": np.nan,
                "max_privacy_relevant_calls": rounds,
                "discrete_gaussian_sigma_squared": sigma_squared,
            },
        ]
    )
