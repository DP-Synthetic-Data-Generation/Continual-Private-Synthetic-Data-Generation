"""Count-space implementations of our method and Bun et al.'s baseline."""

from __future__ import annotations

import math
import time
from numbers import Integral

import numpy as np


def validate_binary_matrix(data: np.ndarray) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("data must be a nonempty users-by-time matrix")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("data must contain only 0 and 1")
    return matrix.astype(np.uint8, copy=False)


def suffix_histograms(data: np.ndarray, max_length: int) -> dict[int, np.ndarray]:
    """Return true suffix counts for every length 1,...,max_length and time."""

    data = validate_binary_matrix(data)
    n_users, horizon = data.shape
    if not 1 <= max_length <= horizon:
        raise ValueError("max_length must lie in [1, horizon]")

    histograms: dict[int, np.ndarray] = {}
    for ell in range(1, max_length + 1):
        values = np.zeros((horizon, 1 << ell), dtype=np.int64)
        weights = (1 << np.arange(ell - 1, -1, -1)).astype(np.int64)
        for t in range(ell - 1, horizon):
            codes = data[:, t - ell + 1 : t + 1].astype(np.int64) @ weights
            values[t] = np.bincount(codes, minlength=1 << ell)
        histograms[ell] = values
    return histograms


def _sample_exponential(
    candidates: np.ndarray,
    scores: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """Sample with probability proportional to exp(epsilon * score / 2)."""

    log_weights = 0.5 * epsilon * scores.astype(float)
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    probabilities = weights / weights.sum()
    return int(candidates[rng.choice(candidates.size, p=probabilities)])


def _sample_discrete_laplace(
    scale: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    ratio = math.exp(-1.0 / scale)
    probability = 1.0 - ratio
    left = rng.geometric(probability, size=size).astype(np.int64) - 1
    right = rng.geometric(probability, size=size).astype(np.int64) - 1
    return left - right


def _sample_discrete_gaussian(
    sigma_squared: float, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact rejection sampler for N_Z(0, sigma_squared)."""

    if sigma_squared < 0:
        raise ValueError("sigma_squared must be nonnegative")
    if sigma_squared == 0:
        return np.zeros(size, dtype=np.int64)

    sigma = math.sqrt(sigma_squared)
    proposal_scale = math.floor(sigma) + 1
    center = sigma_squared / proposal_scale
    output = np.empty(size, dtype=np.int64)
    filled = 0

    while filled < size:
        remaining = size - filled
        batch_size = max(32, int(math.ceil(1.4 * remaining)))
        proposals = _sample_discrete_laplace(proposal_scale, batch_size, rng)
        log_acceptance = -(
            (np.abs(proposals).astype(float) - center) ** 2
        ) / (2.0 * sigma_squared)
        uniforms = np.maximum(rng.random(batch_size), np.finfo(float).tiny)
        accepted = proposals[np.log(uniforms) <= log_acceptance]
        take = min(remaining, accepted.size)
        if take:
            output[filled : filled + take] = accepted[:take]
            filled += take
    return output


def _aggregate_k_histogram(
    k_counts: np.ndarray, k: int, ell: int
) -> np.ndarray:
    """Aggregate length-k bins into length-ell suffix bins."""

    if ell == k:
        return k_counts.copy()
    shape = (*k_counts.shape[:-1], 1 << (k - ell), 1 << ell)
    return k_counts.reshape(shape).sum(axis=-2, dtype=np.int64)


def run_algorithm_1(
    data: np.ndarray,
    k: int,
    rho: float,
    rng: np.random.Generator,
    true_counts: dict[int, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run our method: the continual recursive exponential mechanism."""

    data = validate_binary_matrix(data)
    n_users, horizon = data.shape
    if not 1 <= k <= horizon:
        raise ValueError("k must lie in [1, horizon]")
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive and finite")
    if true_counts is None:
        true_counts = suffix_histograms(data, k)

    epsilon0 = math.sqrt(rho / (k * horizon))
    releases = {
        ell: np.zeros((horizon, 1 << ell), dtype=np.int64)
        for ell in range(1, k + 1)
    }
    em_calls = 0
    deterministic_blocks = 0
    skipped_zero_blocks = 0
    candidate_evaluations = 0
    start = time.perf_counter()

    level_one_domain = np.arange(n_users + 1, dtype=np.int64)

    for t in range(horizon):
        # Level 1 of Algorithm 1.
        true_zero, true_one = (int(value) for value in true_counts[1][t])
        scores = -np.maximum(
            np.maximum(true_zero - level_one_domain, 0),
            np.maximum(true_one - (n_users - level_one_domain), 0),
        )
        u = _sample_exponential(level_one_domain, scores, epsilon0, rng)
        releases[1][t] = (u, n_users - u)
        em_calls += 1
        candidate_evaluations += level_one_domain.size

        # Recursive levels 2,...,min(k,t+1).
        for ell in range(2, min(k, t + 1) + 1):
            current = releases[ell][t]
            previous_margin = releases[ell - 1][t - 1]
            current_margin = releases[ell - 1][t]
            truth = true_counts[ell][t]
            middle_count = 1 << (ell - 2)
            high_bit = 1 << (ell - 1)

            for z in range(middle_count):
                r0 = int(previous_margin[z])             # p_{0z}^{t-1}
                r1 = int(previous_margin[middle_count + z])  # p_{1z}^{t-1}
                c0 = int(current_margin[2 * z])          # p_{z0}^{t}
                c1 = int(current_margin[2 * z + 1])      # p_{z1}^{t}
                if r0 + r1 != c0 + c1:
                    raise AssertionError("Inconsistent margins in Algorithm 1")

                code_0z0 = 2 * z
                code_0z1 = 2 * z + 1
                code_1z0 = high_bit + 2 * z
                code_1z1 = high_bit + 2 * z + 1

                if r0 + r1 == 0:
                    skipped_zero_blocks += 1
                    continue

                lower = max(0, c0 - r1)
                upper = min(r0, c0)
                if lower > upper:
                    raise AssertionError("Algorithm 1 produced an empty feasible set")

                if lower == upper:
                    chosen = lower
                    deterministic_blocks += 1
                else:
                    domain = np.arange(lower, upper + 1, dtype=np.int64)
                    p_0z0 = domain
                    p_0z1 = r0 - domain
                    p_1z0 = c0 - domain
                    p_1z1 = r1 - c0 + domain
                    deficits = np.maximum.reduce(
                        [
                            np.maximum(int(truth[code_0z0]) - p_0z0, 0),
                            np.maximum(int(truth[code_0z1]) - p_0z1, 0),
                            np.maximum(int(truth[code_1z0]) - p_1z0, 0),
                            np.maximum(int(truth[code_1z1]) - p_1z1, 0),
                        ]
                    )
                    chosen = _sample_exponential(domain, -deficits, epsilon0, rng)
                    em_calls += 1
                    candidate_evaluations += domain.size

                current[code_0z0] = chosen
                current[code_0z1] = r0 - chosen
                current[code_1z0] = c0 - chosen
                current[code_1z1] = r1 - c0 + chosen

    runtime = time.perf_counter() - start
    return {
        "name": "Algorithm 1 (ours)",
        "counts": releases,
        "population_size": n_users,
        "runtime_seconds": runtime,
        "epsilon0": epsilon0,
        "em_calls": em_calls,
        "deterministic_blocks": deterministic_blocks,
        "skipped_zero_blocks": skipped_zero_blocks,
        "candidate_evaluations": int(candidate_evaluations),
        "padding_per_bin": 0,
        "planned_padding": 0,
    }


def run_algorithm_2(
    data: np.ndarray,
    k: int,
    rho: float,
    n_pad: int,
    rng: np.random.Generator,
    true_counts: dict[int, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run Bun et al.'s fixed-window padded-histogram mechanism.

    The noise is calibrated for the replace-one user adjacency used in our
    paper. A length-k histogram then has squared l2-sensitivity 2.
    """

    data = validate_binary_matrix(data)
    n_users, horizon = data.shape
    if not 1 <= k <= horizon:
        raise ValueError("k must lie in [1, horizon]")
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be positive and finite")
    if (
        isinstance(n_pad, (bool, np.bool_))
        or not isinstance(n_pad, Integral)
        or n_pad < 0
    ):
        raise ValueError("n_pad must be a nonnegative integer")
    n_pad = int(n_pad)
    if true_counts is None:
        true_counts = suffix_histograms(data, k)

    rounds = horizon - k + 1
    # Under replace-one adjacency, one user can move between two histogram
    # bins, so Delta_2^2 = 2. Across `rounds` releases, sigma^2 = rounds/rho
    # gives rounds * Delta_2^2 / (2*sigma^2) = rho zCDP.
    sigma_squared = rounds / rho
    bin_count = 1 << k
    half = 1 << (k - 1)
    k_releases = np.zeros((horizon, bin_count), dtype=np.int64)
    synthetic_size: int | None = None
    rounding_events = 0
    start = time.perf_counter()

    for t in range(k - 1, horizon):
        noise = _sample_discrete_gaussian(sigma_squared, bin_count, rng)
        noisy = true_counts[k][t] + n_pad + noise

        if t == k - 1:
            current = noisy.astype(np.int64, copy=True)
        else:
            previous = k_releases[t - 1]
            current = np.zeros(bin_count, dtype=np.int64)
            for z in range(half):
                available = int(previous[z] + previous[half + z])
                h0 = int(noisy[2 * z])
                h1 = int(noisy[2 * z + 1])
                difference = available - h0 - h1

                if difference % 2 == 0:
                    adjustment = difference // 2
                    p0 = h0 + adjustment
                    p1 = h1 + adjustment
                else:
                    sign = 1 if rng.integers(0, 2) else -1
                    p0 = h0 + (difference + sign) // 2
                    p1 = h1 + (difference - sign) // 2
                    rounding_events += 1
                current[2 * z] = p0
                current[2 * z + 1] = p1

        if np.any(current < 0):
            raise RuntimeError(
                f"Bun fixed-window mechanism produced a negative count "
                f"at time {t + 1}; "
                "increase padding or use the corrected padding rule."
            )

        if t == k - 1:
            synthetic_size = int(current.sum())
            if synthetic_size <= 0:
                raise RuntimeError(
                    "Bun fixed-window mechanism produced a nonpositive population"
                )
        elif int(current.sum()) != synthetic_size:
            raise AssertionError(
                "Bun fixed-window mechanism did not preserve population size"
            )

        k_releases[t] = current

    runtime = time.perf_counter() - start
    assert synthetic_size is not None
    releases = {
        ell: np.zeros((horizon, 1 << ell), dtype=np.int64)
        for ell in range(1, k + 1)
    }
    for ell in range(1, k + 1):
        releases[ell][k - 1 :] = _aggregate_k_histogram(
            k_releases[k - 1 :], k, ell
        )

    return {
        "name": "Bun et al. fixed-window mechanism",
        "counts": releases,
        "population_size": synthetic_size,
        "runtime_seconds": runtime,
        "sigma_squared": sigma_squared,
        "noise_draws": rounds * bin_count,
        "rounding_events": rounding_events,
        "padding_per_bin": int(n_pad),
        "planned_padding": int(bin_count * n_pad),
        "realized_population_overhead": int(synthetic_size - n_users),
    }
