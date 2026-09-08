"""Padding, configurable error, privacy, and mechanism-tracking metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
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


def categorical_padding_per_bin(
    k: int,
    horizon: int,
    rho: float,
    beta: float,
    alphabet_size: int,
    rule: str = "corrected",
    fixed_padding: int | None = None,
) -> int:
    """Return per-bin padding for the direct categorical Bun extension.

    The paper does not prove a padding bound for the direct ``d``-ary
    extension.  The non-fixed rules below are therefore experimental native
    domain extrapolations of the corresponding binary rules: the number of
    length-``k`` cells is ``d**k``, whose natural-log contribution is
    ``k * log(d)``.  ``fixed`` retains the configured padding unchanged.
    """

    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or not 1 <= k <= horizon
    ):
        raise ValueError("Require integer parameters 1 <= k <= horizon")
    if (
        isinstance(alphabet_size, (bool, np.bool_))
        or not isinstance(alphabet_size, Integral)
        or alphabet_size < 2
    ):
        raise ValueError("alphabet_size must be an integer at least 2")
    if (
        not math.isfinite(rho)
        or rho <= 0
        or not math.isfinite(beta)
        or not 0 < beta < 1
    ):
        raise ValueError(
            "rho must be positive and finite, and beta must lie in (0,1)"
        )

    k = int(k)
    horizon = int(horizon)
    alphabet_size = int(alphabet_size)
    log_domain_size = k * math.log(alphabet_size)
    if rule == "corrected":
        value = 2.0 * math.sqrt(
            (2.0 * horizon / rho + 9.0)
            * (
                log_domain_size
                + math.log(horizon)
                + math.log(4.0 / beta)
            )
        )
    elif rule == "bun-original":
        rounds = horizon - k + 1
        value = (
            math.sqrt(2.0 * rounds / rho) + 1.0 / math.sqrt(2.0)
        ) * math.sqrt(
            log_domain_size + math.log(rounds) - math.log(beta)
        )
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


AVERAGE_TRIALS_REST_MAX = "average_trials_rest_max"
AVERAGE_TRIALS_REST_L1 = "average_trials_rest_l1"
TRIAL_VARIABILITY = "trial_variability"
TIME_VARIABILITY = "time_variability"
PATTERN_ERROR_DISTRIBUTION = "pattern_error_distribution"


ESTIMATOR_DEFINITIONS = {
    "ours": "estimated_count / n",
    "our-private-synopsis": "thresholded_clipped_count / n",
    "bun-raw": "released_padded_count / n",
    "bun-raw-proportion": "released_padded_count / n_star",
    "bun-debiased": "(released_padded_count - padding_count) / n",
    "categorical": "synthetic_count / n",
    "bun_blackbox_categorical": "synthetic_count / n",
    "bun_direct_categorical": "synthetic_count / n",
}


@dataclass(frozen=True)
class EvaluatedErrors:
    by_length: list[dict[str, object]]
    by_time: list[dict[str, object]]
    by_pattern_error: list[dict[str, object]] = field(default_factory=list)
    l1_by_length: list[dict[str, object]] = field(default_factory=list)
    l1_by_time: list[dict[str, object]] = field(default_factory=list)


def _compressed_error_frequencies(
    absolute: np.ndarray,
    truth: np.ndarray,
) -> list[tuple[float, int, int]]:
    """Compress errors and their true population mass one release at a time."""

    if absolute.shape != truth.shape or absolute.ndim != 2:
        raise ValueError(
            "Absolute errors and true counts must be matching matrices"
        )

    frequencies: dict[float, tuple[int, int]] = {}
    for release_errors, release_truth in zip(absolute, truth):
        values, inverse, counts = np.unique(
            release_errors,
            return_inverse=True,
            return_counts=True,
        )
        true_masses = np.zeros(len(values), dtype=np.int64)
        np.add.at(
            true_masses,
            inverse,
            np.asarray(release_truth, dtype=np.int64),
        )
        for value, count, true_mass in zip(values, counts, true_masses):
            key = float(value)
            old_count, old_mass = frequencies.get(key, (0, 0))
            frequencies[key] = (
                old_count + int(count),
                old_mass + int(true_mass),
            )
    return [
        (error, pattern_count, true_mass)
        for error, (pattern_count, true_mass) in sorted(frequencies.items())
    ]


def evaluate_error_metrics(
    result: dict[str, object],
    true_counts: dict[int, np.ndarray],
    n_users: int,
    k: int,
    ell_values: Iterable[int],
    trial: int,
    mode: str,
    *,
    time_ell_values: Iterable[int] = (),
    compute_max_time_max_string: bool,
    compute_average_time_max_string: bool,
    pattern_error_ell_values: Iterable[int] = (),
) -> EvaluatedErrors:
    """Compute only the per-trial statistics needed by enabled definitions.

    Every statistic uses the common comparison range t = k,...,T. Returned
    rows contain per-trial values used by length summaries and time-indexed
    trial-distribution plots. The existing worst-pattern statistics and their
    L1 analogues are computed from the same absolute-error matrix and returned
    separately so existing consumers retain their original schemas.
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
    elif mode == "our-private-synopsis":
        label = "Sparse private synopsis (ours)"
        released_population = n_users
    elif mode == "bun-raw":
        label = (
            "Bun fixed-window private synthetic dataset "
            "(padding included)"
        )
        population_value = result["population_size"]
        if (
            isinstance(population_value, (bool, np.bool_))
            or not isinstance(population_value, (int, np.integer))
        ):
            raise ValueError("population_size must be an integer")
        released_population = int(population_value)
    elif mode == "bun-raw-proportion":
        label = (
            "Bun fixed-window private synthetic dataset "
            "(paper raw proportion)"
        )
        population_value = result["population_size"]
        if (
            isinstance(population_value, (bool, np.bool_))
            or not isinstance(population_value, (int, np.integer))
        ):
            raise ValueError("population_size must be an integer")
        released_population = int(population_value)
    elif mode == "bun-debiased":
        label = (
            "Bun fixed-window private synopsis "
            "(potentially negative)"
        )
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

    length_ell_values = {int(ell) for ell in ell_values}
    time_ell_values = {int(ell) for ell in time_ell_values}
    pattern_error_ell_values = {
        int(ell) for ell in pattern_error_ell_values
    }
    requested_ell_values = sorted(
        length_ell_values | time_ell_values | pattern_error_ell_values
    )
    length_rows: list[dict[str, object]] = []
    time_rows: list[dict[str, object]] = []
    pattern_error_rows: list[dict[str, object]] = []
    l1_length_rows: list[dict[str, object]] = []
    l1_time_rows: list[dict[str, object]] = []
    for ell in requested_ell_values:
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
        if (
            mode != "our-private-synopsis"
            and not np.all(estimated.sum(axis=1) == released_population)
        ):
            raise ValueError(
                "Released histograms must sum to the released population"
            )

        if mode in {"ours", "our-private-synopsis"}:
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
        l1_error = absolute.sum(axis=1, dtype=float)
        if (
            mode == "bun-raw-proportion"
            and np.any(absolute > 1.0 + 1e-12)
        ):
            raise AssertionError(
                "Paper raw proportion error must lie in [0, 1]"
            )
        if ell in pattern_error_ell_values:
            pattern_error_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "error": float(error_value),
                    "pattern_time_count": int(frequency),
                    "true_count_time_observations": int(true_count_mass),
                    "release_count": int(absolute.shape[0]),
                    "patterns_per_release": int(absolute.shape[1]),
                    "population_per_release": int(n_users),
                }
                for (
                    error_value,
                    frequency,
                    true_count_mass,
                ) in _compressed_error_frequencies(
                    absolute,
                    truth,
                )
            )
        if (
            ell in length_ell_values
            and (
                compute_max_time_max_string
                or compute_average_time_max_string
            )
        ):
            row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "estimator": estimator,
                "ell": ell,
            }
            if compute_max_time_max_string:
                row["max_time_max_string_error"] = float(absolute.max())
            if compute_average_time_max_string:
                row["average_time_max_string_error"] = float(
                    absolute.max(axis=1).mean()
                )
            length_rows.append(row)

            l1_row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "estimator": estimator,
                "ell": ell,
            }
            if compute_max_time_max_string:
                l1_row["max_time_l1_error"] = float(l1_error.max())
            if compute_average_time_max_string:
                l1_row["average_time_l1_error"] = float(l1_error.mean())
            l1_length_rows.append(l1_row)
        if ell in time_ell_values:
            max_string_error = absolute.max(axis=1)
            time_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "time": time,
                    "max_string_error": float(value),
                }
                for time, value in enumerate(max_string_error, start=k)
            )
            l1_time_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "time": time,
                    "l1_error": float(value),
                }
                for time, value in enumerate(l1_error, start=k)
            )
    return EvaluatedErrors(
        by_length=length_rows,
        by_time=time_rows,
        by_pattern_error=pattern_error_rows,
        l1_by_length=l1_length_rows,
        l1_by_time=l1_time_rows,
    )


def evaluate_categorical_error_metrics(
    result: Mapping[str, object],
    true_counts: Mapping[int, np.ndarray],
    n_users: int,
    k: int,
    ell_values: Iterable[int],
    trial: int,
    *,
    mode: str | None = None,
    time_ell_values: Iterable[int] = (),
    compute_max_time_max_string: bool,
    compute_average_time_max_string: bool,
    pattern_error_ell_values: Iterable[int] = (),
) -> EvaluatedErrors:
    """Evaluate a categorical synthetic panel with the binary-flow metrics.

    ``result`` is the public mapping returned by
    :func:`categorical_algorithms.run_categorical_algorithm`.  Its synthetic
    rows are converted to categorical suffix histograms using the result's
    ordered alphabet.  For every requested length and release time, the error
    is ``abs(synthetic_count - true_count) / n_users``.  The black-box Bun
    reduction and direct categorical Bun extension may release a padded
    population ``n_star``; their histograms must sum to that released
    population, while errors retain the original ``n_users`` denominator.
    The returned rows use the same schema and aggregation definitions as
    :func:`evaluate_error_metrics`. Worst-pattern and L1-over-pattern results
    are returned separately so existing consumers retain their schemas.
    """

    if not isinstance(result, Mapping):
        raise TypeError("result must be a mapping")
    if not isinstance(true_counts, Mapping):
        raise TypeError("true_counts must be a mapping")
    truth_alphabet = getattr(true_counts, "alphabet", None)
    if truth_alphabet is None:
        raise ValueError(
            "true_counts must carry the ordered categorical alphabet"
        )
    try:
        result_alphabet = tuple(result.get("alphabet"))
        truth_alphabet = tuple(truth_alphabet)
    except TypeError as error:
        raise ValueError("Categorical alphabet metadata must be ordered") from error
    if result_alphabet != truth_alphabet:
        raise ValueError(
            "Synthetic and true categorical alphabets must have the same order"
        )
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

    if mode is None:
        mode_value = result.get("mechanism", result.get("mode", "categorical"))
        if not isinstance(mode_value, str):
            raise ValueError("Categorical mechanism metadata must be a string")
        mode = mode_value
    if mode == "categorical":
        label = "Categorical continual mechanism"
    elif mode == "bun_blackbox_categorical":
        label = "Bun et al. through binary reduction"
    elif mode == "bun_direct_categorical":
        label = "Direct categorical extension of Bun et al."
    else:
        raise ValueError(f"Unknown categorical evaluation mode: {mode}")

    synthetic_data = np.asarray(result.get("synthetic_data"))
    if synthetic_data.ndim != 2 or synthetic_data.shape[0] == 0 or synthetic_data.shape[1] == 0:
        raise ValueError(
            "result['synthetic_data'] must be a nonempty users-by-time matrix"
        )
    horizon = synthetic_data.shape[1]
    if k > horizon:
        raise ValueError("k must lie in [1, synthetic horizon]")

    population_value = result.get("population_size")
    if (
        isinstance(population_value, (bool, np.bool_))
        or not isinstance(population_value, (int, np.integer))
        or int(population_value) <= 0
        or int(population_value) != synthetic_data.shape[0]
    ):
        raise ValueError(
            "result population_size must equal the number of synthetic rows"
        )
    released_population = int(population_value)
    if mode == "categorical" and released_population != int(n_users):
        raise ValueError("Categorical synthetic data must preserve n_users")

    length_ell_values = {int(ell) for ell in ell_values}
    time_ell_values = {int(ell) for ell in time_ell_values}
    pattern_error_ell_values = {
        int(ell) for ell in pattern_error_ell_values
    }
    requested_ell_values = sorted(
        length_ell_values | time_ell_values | pattern_error_ell_values
    )
    if any(not 1 <= ell <= k for ell in requested_ell_values):
        raise ValueError("ell values must lie in [1, k]")
    if not requested_ell_values:
        return EvaluatedErrors(by_length=[], by_time=[], by_pattern_error=[])

    # Import locally to keep the general metrics module independent at import
    # time while still accepting the categorical mechanisms' public results.
    from categorical_algorithms import categorical_suffix_histograms

    estimated_counts = categorical_suffix_histograms(
        synthetic_data,
        result_alphabet,
        max(requested_ell_values),
    )
    alphabet_size = estimated_counts[1].shape[1]
    estimator = ESTIMATOR_DEFINITIONS[mode]
    length_rows: list[dict[str, object]] = []
    time_rows: list[dict[str, object]] = []
    pattern_error_rows: list[dict[str, object]] = []
    l1_length_rows: list[dict[str, object]] = []
    l1_time_rows: list[dict[str, object]] = []

    for ell in requested_ell_values:
        if ell not in true_counts:
            raise KeyError(f"Missing true length-{ell} histogram")
        estimated = np.asarray(estimated_counts[ell])
        truth = np.asarray(true_counts[ell])
        expected_shape = (horizon, alphabet_size**ell)
        if estimated.shape != expected_shape or truth.shape != expected_shape:
            raise ValueError(
                f"Length-{ell} estimated and true histograms must have "
                f"matching shape {expected_shape}"
            )
        if not np.issubdtype(truth.dtype, np.integer):
            raise ValueError("True categorical histograms must contain integers")
        if np.any(truth < 0):
            raise ValueError("True categorical histograms must be nonnegative")

        estimated = estimated[k - 1 :]
        truth = truth[k - 1 :]
        if estimated.shape[0] == 0:
            raise ValueError("No common evaluation times t = k,...,T")
        if not np.all(truth.sum(axis=1, dtype=np.int64) == n_users):
            raise ValueError("True histograms must sum to n_users")
        if not np.all(
            estimated.sum(axis=1, dtype=np.int64) == released_population
        ):
            raise ValueError(
                "Categorical synthetic histograms must sum to the released "
                "population"
            )

        error = estimated.astype(float)
        error -= truth
        error /= n_users
        absolute = np.abs(error, out=error)
        l1_error = absolute.sum(axis=1, dtype=float)

        if ell in pattern_error_ell_values:
            pattern_error_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "mechanism": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "error": float(error_value),
                    "pattern_time_count": int(frequency),
                    "true_count_time_observations": int(true_count_mass),
                    "release_count": int(absolute.shape[0]),
                    "patterns_per_release": int(absolute.shape[1]),
                    "population_per_release": int(n_users),
                }
                for (
                    error_value,
                    frequency,
                    true_count_mass,
                ) in _compressed_error_frequencies(
                    absolute,
                    truth,
                )
            )

        if (
            ell in length_ell_values
            and (
                compute_max_time_max_string
                or compute_average_time_max_string
            )
        ):
            row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "mechanism": mode,
                "estimator": estimator,
                "ell": ell,
            }
            if compute_max_time_max_string:
                row["max_time_max_string_error"] = float(absolute.max())
            if compute_average_time_max_string:
                row["average_time_max_string_error"] = float(
                    absolute.max(axis=1).mean()
                )
            length_rows.append(row)

            l1_row: dict[str, object] = {
                "trial": trial,
                "algorithm": label,
                "mode": mode,
                "mechanism": mode,
                "estimator": estimator,
                "ell": ell,
            }
            if compute_max_time_max_string:
                l1_row["max_time_l1_error"] = float(l1_error.max())
            if compute_average_time_max_string:
                l1_row["average_time_l1_error"] = float(l1_error.mean())
            l1_length_rows.append(l1_row)

        if ell in time_ell_values:
            max_string_error = absolute.max(axis=1)
            time_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "mechanism": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "time": time,
                    "max_string_error": float(value),
                }
                for time, value in enumerate(max_string_error, start=k)
            )
            l1_time_rows.extend(
                {
                    "trial": trial,
                    "algorithm": label,
                    "mode": mode,
                    "mechanism": mode,
                    "estimator": estimator,
                    "ell": ell,
                    "time": time,
                    "l1_error": float(value),
                }
                for time, value in enumerate(l1_error, start=k)
            )

    return EvaluatedErrors(
        by_length=length_rows,
        by_time=time_rows,
        by_pattern_error=pattern_error_rows,
        l1_by_length=l1_length_rows,
        l1_by_time=l1_time_rows,
    )


def average_error_rows_across_datasets(
    rows: list[dict[str, object]],
    dataset_count: int,
    excluded_mode_trials: set[tuple[str, int]] | None = None,
) -> list[dict[str, object]]:
    """Average dataset-level metrics into one value per algorithm trial.

    Expected mechanism failures may exclude complete ``(mode, trial)`` pairs.
    Every remaining metric group must contain exactly one row from every
    configured dataset; otherwise the rows are internally inconsistent.
    """

    if (
        isinstance(dataset_count, (bool, np.bool_))
        or not isinstance(dataset_count, Integral)
        or dataset_count <= 0
    ):
        raise ValueError("dataset_count must be a positive integer")
    if not rows:
        return []

    frame = pd.DataFrame(rows)
    identity_columns = [
        "trial",
        "algorithm",
        "mode",
        "estimator",
        "ell",
    ]
    if "mechanism" in frame.columns:
        identity_columns.insert(3, "mechanism")
    if "time" in frame.columns:
        identity_columns.append("time")
    required = {"dataset", *identity_columns}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Dataset-level error rows are missing columns: "
            + ", ".join(sorted(missing))
        )

    excluded = excluded_mode_trials or set()
    if excluded:
        keep = [
            (str(mode), int(trial)) not in excluded
            for mode, trial in zip(frame["mode"], frame["trial"])
        ]
        frame = frame.loc[keep]
        if frame.empty:
            return []

    value_columns = [
        column
        for column in frame.columns
        if column not in required
    ]
    if not value_columns:
        raise ValueError("Dataset-level error rows contain no metric values")

    expected_datasets = set(range(int(dataset_count)))
    averaged_rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(
        identity_columns, sort=False, dropna=False
    ):
        dataset_values = [int(value) for value in group["dataset"]]
        observed_datasets = set(dataset_values)
        if len(dataset_values) != len(observed_datasets):
            raise ValueError(
                "Each metric group must contain at most one row per dataset"
            )
        if not observed_datasets.issubset(expected_datasets):
            raise ValueError(
                "Dataset indices must lie in {0, ..., dataset_count - 1}"
            )
        if observed_datasets != expected_datasets:
            missing_datasets = sorted(
                expected_datasets.difference(observed_datasets)
            )
            raise ValueError(
                "Every retained metric group must contain all configured "
                "datasets; missing dataset indices: "
                + ", ".join(str(value) for value in missing_datasets)
            )

        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        averaged: dict[str, object] = dict(
            zip(identity_columns, group_key)
        )
        for column in value_columns:
            values = pd.to_numeric(group[column], errors="raise").to_numpy(
                dtype=float
            )
            if not np.all(np.isfinite(values)):
                raise ValueError("Dataset-level metric values must be finite")
            averaged[column] = float(values.mean())
        averaged["datasets_averaged"] = int(dataset_count)
        averaged_rows.append(averaged)
    return averaged_rows


def summarize_pattern_error_distribution(
    rows: list[dict[str, object]],
    dataset_count: int,
    excluded_mode_trials: set[tuple[str, int]] | None = None,
) -> list[dict[str, object]]:
    """Average compressed pattern-error frequencies over all releases.

    Evaluators contribute one row per distinct error within a single
    mechanism/dataset/trial/length run.  This function keeps only complete
    logical trials, pools equal error values, and divides by the number of
    evaluated releases.  The plotted weight is the true count attached to
    each pattern, so the resulting bin heights sum to the original population
    ``n`` rather than growing with the horizon, dataset count, or trials.
    Distinct-pattern frequencies are retained as supporting diagnostics.
    """

    if (
        isinstance(dataset_count, (bool, np.bool_))
        or not isinstance(dataset_count, Integral)
        or dataset_count <= 0
    ):
        raise ValueError("dataset_count must be a positive integer")
    if not rows:
        return []

    frame = pd.DataFrame(rows)
    identity_columns = ["algorithm", "mode", "estimator", "ell"]
    if "mechanism" in frame.columns:
        identity_columns.insert(2, "mechanism")
    required = {
        "trial",
        "dataset",
        *identity_columns,
        "error",
        "pattern_time_count",
        "true_count_time_observations",
        "release_count",
        "patterns_per_release",
        "population_per_release",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Pattern-error rows are missing columns: "
            + ", ".join(sorted(missing))
        )

    excluded = excluded_mode_trials or set()
    if excluded:
        keep = [
            (str(mode), int(trial)) not in excluded
            for mode, trial in zip(frame["mode"], frame["trial"])
        ]
        frame = frame.loc[keep].copy()
        if frame.empty:
            return []

    errors = pd.to_numeric(frame["error"], errors="raise").to_numpy(
        dtype=float
    )
    if not np.all(np.isfinite(errors)) or np.any(errors < 0):
        raise ValueError("Pattern errors must be finite and nonnegative")
    frame["error"] = errors

    integer_columns = (
        "trial",
        "dataset",
        "ell",
        "pattern_time_count",
        "true_count_time_observations",
        "release_count",
        "patterns_per_release",
        "population_per_release",
    )
    for column in integer_columns:
        numeric = pd.to_numeric(frame[column], errors="raise").to_numpy(
            dtype=float
        )
        if (
            not np.all(np.isfinite(numeric))
            or not np.all(numeric == np.floor(numeric))
        ):
            raise ValueError(f"{column} must contain finite integers")
        frame[column] = numeric.astype(np.int64)
    if np.any(frame["pattern_time_count"] <= 0):
        raise ValueError("pattern_time_count must be positive")
    if np.any(frame["true_count_time_observations"] < 0):
        raise ValueError("true_count_time_observations must be nonnegative")
    if np.any(frame["release_count"] <= 0):
        raise ValueError("release_count must be positive")
    if np.any(frame["patterns_per_release"] <= 0):
        raise ValueError("patterns_per_release must be positive")
    if np.any(frame["population_per_release"] <= 0):
        raise ValueError("population_per_release must be positive")
    if np.any(frame["ell"] <= 0):
        raise ValueError("ell must be positive")

    expected_datasets = set(range(int(dataset_count)))
    observed_datasets = set(frame["dataset"].astype(int))
    if not observed_datasets.issubset(expected_datasets):
        raise ValueError(
            "Dataset indices must lie in {0, ..., dataset_count - 1}"
        )

    logical_identity = ["trial", *identity_columns]
    for _, group in frame.groupby(logical_identity, sort=False, dropna=False):
        datasets = set(group["dataset"].astype(int))
        if datasets != expected_datasets:
            missing_datasets = sorted(expected_datasets.difference(datasets))
            raise ValueError(
                "Every retained pattern-error trial must contain all "
                "configured datasets; missing dataset indices: "
                + ", ".join(str(value) for value in missing_datasets)
            )

    run_identity = ["trial", "dataset", *identity_columns]
    run_rows: list[dict[str, object]] = []
    for group_key, group in frame.groupby(
        run_identity, sort=False, dropna=False
    ):
        if group["error"].duplicated().any():
            raise ValueError(
                "Each pattern-error run must contain unique error values"
            )
        release_values = group["release_count"].unique()
        pattern_values = group["patterns_per_release"].unique()
        population_values = group["population_per_release"].unique()
        if (
            len(release_values) != 1
            or len(pattern_values) != 1
            or len(population_values) != 1
        ):
            raise ValueError(
                "Pattern-error run metadata must be internally consistent"
            )
        releases = int(release_values[0])
        patterns = int(pattern_values[0])
        population = int(population_values[0])
        observed_count = int(group["pattern_time_count"].sum())
        if observed_count != releases * patterns:
            raise ValueError(
                "Pattern-error frequencies must cover every pattern in "
                "every release"
            )
        observed_true_count = int(
            group["true_count_time_observations"].sum()
        )
        if observed_true_count != releases * population:
            raise ValueError(
                "True-count frequencies must sum to the original population "
                "in every release"
            )
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        run_rows.append(
            {
                **dict(zip(run_identity, group_key)),
                "release_count": releases,
                "patterns_per_release": patterns,
                "population_per_release": population,
            }
        )
    run_frame = pd.DataFrame(run_rows)

    summary_rows: list[dict[str, object]] = []
    for summary_key, group in frame.groupby(
        identity_columns, sort=False, dropna=False
    ):
        if not isinstance(summary_key, tuple):
            summary_key = (summary_key,)
        identity = dict(zip(identity_columns, summary_key))
        matching_runs = run_frame
        for column, value in identity.items():
            matching_runs = matching_runs.loc[matching_runs[column] == value]
        pattern_values = matching_runs["patterns_per_release"].unique()
        population_values = matching_runs["population_per_release"].unique()
        if len(pattern_values) != 1:
            raise ValueError(
                "patterns_per_release must agree across retained runs"
            )
        if len(population_values) != 1:
            raise ValueError(
                "population_per_release must agree across retained runs"
            )
        patterns = int(pattern_values[0])
        population = int(population_values[0])
        evaluated_releases = int(matching_runs["release_count"].sum())
        successful_trials = int(matching_runs["trial"].nunique())

        for error_value, error_group in group.groupby("error", sort=True):
            observation_count = int(
                error_group["pattern_time_count"].sum()
            )
            true_count_observations = int(
                error_group["true_count_time_observations"].sum()
            )
            mean_count = observation_count / evaluated_releases
            mean_true_count = true_count_observations / evaluated_releases
            summary_rows.append(
                {
                    **identity,
                    "error": float(error_value),
                    "pattern_time_observations": observation_count,
                    "true_count_time_observations": (
                        true_count_observations
                    ),
                    "evaluated_releases": evaluated_releases,
                    "mean_patterns_per_release": float(mean_count),
                    "observation_fraction": float(mean_count / patterns),
                    "patterns_per_release": patterns,
                    "mean_true_count_per_release": float(mean_true_count),
                    "true_count_fraction": float(
                        mean_true_count / population
                    ),
                    "population_per_release": population,
                    "successful_trials": successful_trials,
                    "datasets_per_trial": int(dataset_count),
                }
            )

    return summary_rows


def summarize_error_by_length(
    frame: pd.DataFrame,
    n_users: int,
    enable_average_trials_rest_max: bool,
) -> pd.DataFrame:
    """Aggregate enabled error definitions over trials."""

    return _summarize_error_by_length_column(
        frame,
        n_users,
        enabled=enable_average_trials_rest_max,
        definition=AVERAGE_TRIALS_REST_MAX,
        value_column="max_time_max_string_error",
    )


def summarize_l1_error_by_length(
    frame: pd.DataFrame,
    n_users: int,
    enable_average_trials_rest_l1: bool,
) -> pd.DataFrame:
    """Average each trial's worst-time L1 pattern error over trials."""

    return _summarize_error_by_length_column(
        frame,
        n_users,
        enabled=enable_average_trials_rest_l1,
        definition=AVERAGE_TRIALS_REST_L1,
        value_column="max_time_l1_error",
    )


def _summarize_error_by_length_column(
    frame: pd.DataFrame,
    n_users: int,
    *,
    enabled: bool,
    definition: str,
    value_column: str,
) -> pd.DataFrame:
    """Build the common per-length summary for one per-trial column."""

    rows: list[dict[str, object]] = []
    group_columns = ["algorithm", "mode"]
    if "mechanism" in frame.columns:
        group_columns.append("mechanism")
    group_columns.append("ell")
    for group_key, group in frame.groupby(group_columns, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        identity = dict(zip(group_columns, group_key))
        estimators = group["estimator"].drop_duplicates()
        if len(estimators) != 1:
            raise ValueError("Each mode must use exactly one estimator")
        estimator = str(estimators.iloc[0])
        if enabled:
            normalized_error = float(
                group[value_column].astype(float).mean()
            )
            rows.append(
                {
                    "definition": definition,
                    "algorithm": identity["algorithm"],
                    "mode": identity["mode"],
                    **(
                        {"mechanism": identity["mechanism"]}
                        if "mechanism" in identity
                        else {}
                    ),
                    "estimator": estimator,
                    "ell": int(identity["ell"]),
                    "successful_trials": int(group["trial"].nunique()),
                    "normalized_error": normalized_error,
                    "n_scaled_error": normalized_error * n_users,
                }
            )

    columns = [
        "definition",
        "algorithm",
        "mode",
    ]
    if "mechanism" in frame.columns:
        columns.append("mechanism")
    columns.extend([
        "estimator",
        "ell",
        "successful_trials",
        "normalized_error",
        "n_scaled_error",
    ])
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
    """Summarize both per-trial error statistics shown as distributions."""

    columns = [
        "definition",
        "statistic",
        "algorithm",
        "mode",
    ]
    if "mechanism" in frame.columns:
        columns.append("mechanism")
    columns.extend([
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
    ])
    if frame.empty:
        return pd.DataFrame(columns=columns)
    statistics = {
        "max_time_max_string": "max_time_max_string_error",
        "average_time_max_string": "average_time_max_string_error",
    }
    missing = set(statistics.values()).difference(frame.columns)
    if missing:
        raise ValueError(
            "Trial variability requires columns: "
            + ", ".join(sorted(missing))
        )

    rows: list[dict[str, object]] = []
    group_columns = ["algorithm", "mode"]
    if "mechanism" in frame.columns:
        group_columns.append("mechanism")
    group_columns.append("ell")
    for group_key, group in frame.groupby(group_columns, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        identity = dict(zip(group_columns, group_key))
        estimators = group["estimator"].drop_duplicates()
        if len(estimators) != 1:
            raise ValueError("Each mode must use exactly one estimator")
        for statistic, value_column in statistics.items():
            values = group[value_column].to_numpy(dtype=float)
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
                    "statistic": statistic,
                    "algorithm": identity["algorithm"],
                    "mode": identity["mode"],
                    **(
                        {"mechanism": identity["mechanism"]}
                        if "mechanism" in identity
                        else {}
                    ),
                    "estimator": str(estimators.iloc[0]),
                    "ell": int(identity["ell"]),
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
                }
            )

    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values(["mode", "statistic", "ell"])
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
        "mechanism": result.get("mechanism", np.nan),
        "succeeded": succeeded,
        "error": error,
        "runtime_seconds": result.get("runtime_seconds", np.nan),
        "population_size": result.get("population_size", np.nan),
        "padding_per_bin": result.get("padding_per_bin", np.nan),
        "planned_padding": result.get("planned_padding", np.nan),
        "realized_population_overhead": result.get(
            "realized_population_overhead", np.nan
        ),
        "em_calls": result.get("em_calls", np.nan),
        "candidate_evaluations": result.get("candidate_evaluations", np.nan),
        "noisy_vectors": result.get("noisy_vectors", np.nan),
        "noise_draws": result.get("noise_draws", np.nan),
        "sigma_squared": result.get("sigma_squared", np.nan),
        "published_bins": result.get("published_bins", np.nan),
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
    m = int(k).bit_length()
    rounds = horizon - k + 1
    sigma_squared = rounds / rho
    synopsis_sigma_squared = (m + 1) * horizon / rho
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
                "algorithm": "Sparse private synopsis (ours)",
                "zCDP_rho": rho,
                "epsilon_at_delta": epsilon_delta,
                "delta": delta,
                "per_call_epsilon": np.nan,
                "max_privacy_relevant_calls": (m + 1) * horizon,
                "discrete_gaussian_sigma_squared": (
                    synopsis_sigma_squared
                ),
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


def categorical_privacy_table(
    k: int,
    horizon: int,
    rho: float,
    delta: float,
    alphabet_size: int,
) -> pd.DataFrame:
    """Account for the three categorical mechanisms under replace-one adjacency.

    An alphabet of size ``d`` uses ``b = ceil(log2(d))`` bits per category.
    Each binary reduction invokes its binary mechanism once with window length
    ``b * k`` and horizon ``b * horizon`` while passing the global ``rho``
    budget through unchanged.  The direct Bun extension instead works in the
    native categorical domain for ``horizon - k + 1`` releases and uses
    discrete-Gaussian variance ``(horizon - k + 1) / rho``.  Binary-codec
    columns are inapplicable to that row and therefore contain ``NaN``.
    """

    if (
        isinstance(alphabet_size, (bool, np.bool_))
        or not isinstance(alphabet_size, Integral)
        or alphabet_size < 2
    ):
        raise ValueError("alphabet_size must be an integer at least 2")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or not 1 <= k <= horizon
    ):
        raise ValueError("Require integer parameters 1 <= k <= horizon")

    k = int(k)
    horizon = int(horizon)
    alphabet_size = int(alphabet_size)
    bits_per_category = (alphabet_size - 1).bit_length()
    binary_window_length = bits_per_category * k
    binary_horizon = bits_per_category * horizon
    binary_accounting = privacy_table(
        binary_window_length,
        binary_horizon,
        rho,
        delta,
    )
    selected = binary_accounting.loc[
        binary_accounting["algorithm"].isin(
            [
                "Algorithm 1 (ours)",
                "Bun et al. fixed-window mechanism",
            ]
        )
    ].copy()
    if len(selected) != 2:
        raise RuntimeError("Categorical binary privacy accounting rows are missing")

    selected.insert(1, "binary_algorithm", selected["algorithm"].copy())
    selected.insert(
        1,
        "mechanism",
        ["categorical", "bun_blackbox_categorical"],
    )
    selected.loc[:, "algorithm"] = [
        "Categorical continual mechanism",
        "Bun et al. through binary reduction",
    ]
    selected.insert(2, "categorical_window_length", k)
    selected.insert(3, "categorical_horizon", horizon)
    selected.insert(4, "alphabet_size", alphabet_size)
    selected.insert(5, "bits_per_category", bits_per_category)
    selected.insert(6, "binary_window_length", binary_window_length)
    selected.insert(7, "binary_horizon", binary_horizon)
    selected.insert(6, "native_pattern_count", alphabet_size**k)

    direct = privacy_table(k, horizon, rho, delta).loc[
        lambda frame: frame["algorithm"]
        == "Bun et al. fixed-window mechanism"
    ].copy()
    if len(direct) != 1:
        raise RuntimeError("Direct categorical privacy accounting row is missing")
    direct.insert(1, "binary_algorithm", np.nan)
    direct.insert(1, "mechanism", "bun_direct_categorical")
    direct.loc[:, "algorithm"] = "Direct categorical extension of Bun et al."
    direct.insert(2, "categorical_window_length", k)
    direct.insert(3, "categorical_horizon", horizon)
    direct.insert(4, "alphabet_size", alphabet_size)
    direct.insert(5, "bits_per_category", np.nan)
    direct.insert(6, "binary_window_length", np.nan)
    direct.insert(7, "binary_horizon", np.nan)
    direct.insert(6, "native_pattern_count", alphabet_size**k)

    return pd.concat([selected, direct], ignore_index=True)
