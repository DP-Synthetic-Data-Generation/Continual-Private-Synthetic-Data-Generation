"""Private mechanism implementations and categorical reduction adapters."""

from __future__ import annotations

import math
import time
from collections.abc import Hashable, Mapping, Sequence
from numbers import Integral
from typing import Callable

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


def _concatenate_candidates(
    left: np.ndarray,
    right: np.ndarray,
    half_length: int,
) -> np.ndarray:
    """Concatenate every code in two sorted active-pattern sets."""

    if left.size == 0 or right.size == 0:
        return np.empty(0, dtype=np.int64)

    candidates = np.empty(left.size * right.size, dtype=np.int64)
    for index, prefix in enumerate(left):
        start = index * right.size
        candidates[start : start + right.size] = (
            int(prefix) << half_length
        ) | right
    return candidates


def _overlapping_block_candidates(
    prefixes: np.ndarray,
    suffixes: np.ndarray,
    block_length: int,
    total_length: int,
) -> np.ndarray:
    """Join two active blocks whose overlap must agree bit-for-bit.

    ``prefixes`` and ``suffixes`` encode the first and last ``block_length``
    bits of a ``total_length`` pattern. The implementation joins on the
    overlapping bits rather than forming their full Cartesian product.
    """

    if not block_length < total_length < 2 * block_length:
        raise ValueError(
            "Require block_length < total_length < 2 * block_length"
        )

    prefixes = np.unique(np.asarray(prefixes, dtype=np.int64))
    suffixes = np.unique(np.asarray(suffixes, dtype=np.int64))
    if prefixes.size == 0 or suffixes.size == 0:
        return np.empty(0, dtype=np.int64)

    appended_length = total_length - block_length
    overlap_length = 2 * block_length - total_length
    overlap_mask = (1 << overlap_length) - 1
    appended_mask = (1 << appended_length) - 1
    suffix_keys = suffixes >> appended_length

    match_ranges: list[tuple[int, int, int]] = []
    candidate_count = 0
    for prefix in prefixes:
        key = int(prefix) & overlap_mask
        lower = int(np.searchsorted(suffix_keys, key, side="left"))
        upper = int(np.searchsorted(suffix_keys, key, side="right"))
        if lower < upper:
            match_ranges.append((int(prefix), lower, upper))
            candidate_count += upper - lower

    candidates = np.empty(candidate_count, dtype=np.int64)
    position = 0
    for prefix, lower, upper in match_ranges:
        count = upper - lower
        candidates[position : position + count] = (
            prefix << appended_length
        ) | (suffixes[lower:upper] & appended_mask)
        position += count
    return candidates


def private_synopsis_processed_lengths(k: int) -> tuple[int, ...]:
    """Return powers of two through ``L`` and append ``k`` when needed."""

    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")
    k = int(k)
    m = k.bit_length()
    power_lengths = tuple(1 << exponent for exponent in range(m))
    return power_lengths if power_lengths[-1] == k else (*power_lengths, k)


def run_our_private_synopsis(
    data: np.ndarray,
    k: int,
    rho: float,
    beta: float,
    rng: np.random.Generator,
    true_counts: dict[int, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run the sparse private suffix synopsis from our paper.

    The synopsis directly releases only powers-of-two lengths through the
    largest power of two ``L <= k``, together with length ``k`` when ``k`` is
    not itself a power of two. Within those lengths, unpublished patterns have
    implicit count zero. The released bins are independently thresholded and
    clipped, so they are a synopsis rather than a consistent histogram and
    need not sum to the source population. Candidate and active sets remain
    sparse in ``sparse_counts``; ``counts`` uses dense arrays only as an adapter
    for the repository's existing exhaustive error metrics and plots.
    """

    data = validate_binary_matrix(data)
    n_users, horizon = data.shape
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or not 1 <= k <= horizon
    ):
        raise ValueError("k must be an integer in [1, horizon]")
    k = int(k)
    if (
        isinstance(rho, (bool, np.bool_))
        or not math.isfinite(rho)
        or rho <= 0
    ):
        raise ValueError("rho must be positive and finite")
    if (
        isinstance(beta, (bool, np.bool_))
        or not math.isfinite(beta)
        or not 0 < beta < 1
    ):
        raise ValueError("beta must lie in (0, 1)")

    m = k.bit_length()
    largest_power_of_two = 1 << (m - 1)
    power_lengths = tuple(1 << exponent for exponent in range(m))
    processed_lengths = private_synopsis_processed_lengths(k)

    if true_counts is None:
        true_counts = suffix_histograms(data, k)
    processed_true_counts: dict[int, np.ndarray] = {}
    for ell in processed_lengths:
        if ell not in true_counts:
            raise KeyError(f"Missing true length-{ell} histogram")
        histogram = np.asarray(true_counts[ell])
        expected_shape = (horizon, 1 << ell)
        if histogram.shape != expected_shape:
            raise ValueError(
                f"True length-{ell} histogram must have shape "
                f"{expected_shape}"
            )
        if not np.issubdtype(histogram.dtype, np.integer):
            raise ValueError("True histograms must contain integer counts")
        if np.any(histogram < 0):
            raise ValueError("True histograms must be nonnegative")
        if not np.all(
            histogram[ell - 1 :].sum(axis=1, dtype=np.int64) == n_users
        ):
            raise ValueError(
                "True histograms must sum to n_users at valid times"
            )
        processed_true_counts[ell] = histogram

    sigma_squared = (m + 1) * horizon / rho
    thresholds: dict[int, float] = {}
    for ell in processed_lengths:
        domain_bound = max(2, min(n_users * n_users, 1 << ell))
        log_argument = (
            math.log(2.0)
            + math.log(m + 1)
            + math.log(horizon)
            + math.log(domain_bound)
            - math.log(beta)
        )
        thresholds[ell] = math.sqrt(
            2.0 * sigma_squared * log_argument
        )

    releases = {
        ell: np.zeros((horizon, 1 << ell), dtype=np.int64)
        for ell in processed_lengths
    }
    active_patterns = {
        ell: [np.empty(0, dtype=np.int64) for _ in range(horizon)]
        for ell in processed_lengths
    }
    sparse_releases: dict[int, list[dict[int, int]]] = {
        ell: [{} for _ in range(horizon)] for ell in processed_lengths
    }
    noise_draws = 0
    noisy_vectors = 0
    published_bins = 0
    start = time.perf_counter()

    def evaluate_candidates(
        ell: int,
        time_index: int,
        candidates: np.ndarray,
    ) -> None:
        nonlocal noise_draws, noisy_vectors, published_bins

        candidates = np.asarray(candidates, dtype=np.int64)
        noisy_vectors += 1
        if candidates.size == 0:
            return

        noise = _sample_discrete_gaussian(
            sigma_squared, candidates.size, rng
        )
        noisy = (
            processed_true_counts[ell][time_index, candidates]
            .astype(np.int64, copy=False)
            + noise
        )
        active_mask = noisy > thresholds[ell]
        active = candidates[active_mask]
        active_patterns[ell][time_index] = active
        if active.size:
            published = np.clip(
                noisy[active_mask], 0, n_users
            )
            releases[ell][time_index, active] = published
            sparse_releases[ell][time_index] = {
                int(code): int(value)
                for code, value in zip(active, published)
            }
        noise_draws += candidates.size
        published_bins += active.size

    for time_index in range(horizon):
        evaluate_candidates(
            1,
            time_index,
            np.array([0, 1], dtype=np.int64),
        )

        for ell in power_lengths[1:]:
            if time_index < ell - 1:
                continue
            half_length = ell // 2
            candidates = _concatenate_candidates(
                active_patterns[half_length][time_index - half_length],
                active_patterns[half_length][time_index],
                half_length,
            )
            evaluate_candidates(ell, time_index, candidates)

        if k > largest_power_of_two and time_index >= k - 1:
            candidates = _overlapping_block_candidates(
                active_patterns[largest_power_of_two][
                    time_index - k + largest_power_of_two
                ],
                active_patterns[largest_power_of_two][time_index],
                largest_power_of_two,
                k,
            )
            evaluate_candidates(k, time_index, candidates)

    runtime = time.perf_counter() - start
    return {
        "name": "Sparse private synopsis (ours)",
        "counts": releases,
        "active_patterns": {
            ell: tuple(by_time)
            for ell, by_time in active_patterns.items()
        },
        "sparse_counts": {
            ell: tuple(by_time)
            for ell, by_time in sparse_releases.items()
        },
        "processed_lengths": processed_lengths,
        "population_size": n_users,
        "runtime_seconds": runtime,
        "m": m,
        "largest_power_of_two": largest_power_of_two,
        "sigma_squared": sigma_squared,
        "thresholds": thresholds,
        "noisy_vectors": noisy_vectors,
        "noise_draws": int(noise_draws),
        "candidate_evaluations": int(noise_draws),
        "published_bins": int(published_bins),
        "padding_per_bin": 0,
        "planned_padding": 0,
    }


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


def _materialize_fixed_window_data(
    counts: object,
    *,
    population_size: int,
    k: int,
    horizon: int,
) -> np.ndarray:
    """Deterministically realize rows from coherent fixed-window counts.

    Bun et al.'s mechanism starts at time ``k`` and returns coherent length-k
    histograms rather than row-level trajectories.  The first histogram fixes
    the initial windows.  At every later time, stable row order is used to
    assign the required zero extensions within each length-``k - 1`` suffix
    group.  This post-processing consumes neither privacy budget nor
    randomness.
    """

    if (
        isinstance(population_size, (bool, np.bool_))
        or not isinstance(population_size, Integral)
        or population_size <= 0
    ):
        raise ValueError("population_size must be a positive integer")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or k <= 0
    ):
        raise ValueError("k must be a positive integer")
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or not k <= horizon
    ):
        raise ValueError("horizon must be an integer at least k")
    if not isinstance(counts, Mapping) or k not in counts:
        raise ValueError("Bun result must contain length-k counts")

    population_size = int(population_size)
    k = int(k)
    horizon = int(horizon)
    fixed_window_counts = np.asarray(counts[k])
    expected_shape = (horizon, 1 << k)
    if fixed_window_counts.shape != expected_shape:
        raise ValueError(
            f"length-k counts must have shape {expected_shape}"
        )
    if not np.issubdtype(fixed_window_counts.dtype, np.integer):
        raise ValueError("Bun counts must contain integers")
    if np.any(fixed_window_counts < 0):
        raise ValueError("Bun counts must be nonnegative")
    if np.any(fixed_window_counts[: k - 1]):
        raise ValueError(
            "Bun length-k counts must be zero before their first release"
        )
    released_counts = fixed_window_counts[k - 1 :]
    if not np.all(
        released_counts.sum(axis=1, dtype=np.int64) == population_size
    ):
        raise ValueError(
            "Bun length-k counts must sum to population_size at release times"
        )

    half = 1 << (k - 1)
    for time_index in range(k, horizon):
        previous_suffix_margin = fixed_window_counts[
            time_index - 1
        ].reshape(2, half).sum(axis=0, dtype=np.int64)
        current_prefix_margin = fixed_window_counts[time_index].reshape(
            half, 2
        ).sum(axis=1, dtype=np.int64)
        if not np.array_equal(
            previous_suffix_margin, current_prefix_margin
        ):
            raise ValueError(
                "Bun length-k counts have inconsistent cross-time margins"
            )

    initial_codes = np.repeat(
        np.arange(1 << k, dtype=np.int64),
        fixed_window_counts[k - 1].astype(np.int64, copy=False),
    )
    if initial_codes.size != population_size:
        raise ValueError("Bun counts cannot initialize the synthetic rows")
    shifts = np.arange(k - 1, -1, -1, dtype=np.int64)
    synthetic = np.zeros((population_size, horizon), dtype=np.uint8)
    synthetic[:, :k] = (
        (initial_codes[:, np.newaxis] >> shifts) & 1
    ).astype(np.uint8, copy=False)

    for time_index in range(k, horizon):
        prefix_codes = np.zeros(population_size, dtype=np.int64)
        for column in range(time_index - k + 1, time_index):
            prefix_codes = (prefix_codes << 1) | synthetic[:, column]

        order = np.argsort(prefix_codes, kind="stable")
        observed = np.bincount(prefix_codes, minlength=half)
        current = fixed_window_counts[time_index]
        expected = current.reshape(half, 2).sum(axis=1, dtype=np.int64)
        if not np.array_equal(observed, expected):
            raise ValueError("Bun counts cannot extend the synthetic rows")

        offset = 0
        for prefix, group_size_value in enumerate(observed):
            group_size = int(group_size_value)
            rows = order[offset : offset + group_size]
            zero_count = int(current[2 * prefix])
            synthetic[rows[zero_count:], time_index] = 1
            offset += group_size

    return synthetic


def bun_blackbox_categorical(
    data: np.ndarray,
    alphabet: Sequence[Hashable],
    k: int,
    rho: float,
    n_pad: int,
    rng: np.random.Generator,
    *,
    binary_algorithm: Callable[..., Mapping[str, object]] | None = None,
    binary_algorithm_kwargs: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run Bun et al. once through the categorical-to-binary reduction.

    For an ordered alphabet of size ``d``, this uses the existing categorical
    codec to emit ``b = ceil(log2(d))`` least-significant-bit-first binary time
    steps per categorical time step.  One Bun fixed-window mechanism is then
    run on that stream with ``K = b * k``, ``H = b * T``, and the unchanged
    total privacy budget ``rho``.  Its padded coherent histograms are
    deterministically materialized into exactly ``n_star`` binary rows and
    decoded with every invalid codeword mapped to the first category.

    The returned full decoded panel is an adapter for categorical metrics.
    Public continual releases are identified by the one-based categorical
    ``release_times`` and begin at time ``k``; binary intermediate times and
    binary synthetic data are not exposed.
    """

    # Imported lazily because categorical_algorithms imports Algorithm 1 from
    # this module.  Reusing these functions guarantees that both categorical
    # mechanisms share alphabet ordering, LSB-first encoding, and decoding.
    from categorical_algorithms import (
        _decode_binary_data,
        _encode_codes,
        _validate_alphabet,
        _validate_categorical_matrix,
    )

    categories, category_to_code = _validate_alphabet(alphabet)
    _, codes = _validate_categorical_matrix(data, category_to_code)
    _, categorical_horizon = codes.shape
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or not 1 <= k <= categorical_horizon
    ):
        raise ValueError("k must be an integer in [1, horizon]")
    if (
        isinstance(rho, (bool, np.bool_))
        or not math.isfinite(rho)
        or rho <= 0
    ):
        raise ValueError("rho must be positive and finite")
    if (
        isinstance(n_pad, (bool, np.bool_))
        or not isinstance(n_pad, Integral)
        or n_pad < 0
    ):
        raise ValueError("n_pad must be a nonnegative integer")

    fallback_category = categories[0]
    fallback_code = category_to_code[fallback_category]

    if binary_algorithm is None:
        binary_algorithm = run_algorithm_2
    elif not callable(binary_algorithm):
        raise ValueError("binary_algorithm must be callable")

    if binary_algorithm_kwargs is None:
        binary_kwargs: dict[str, object] = {}
    elif isinstance(binary_algorithm_kwargs, Mapping):
        binary_kwargs = dict(binary_algorithm_kwargs)
    else:
        raise ValueError("binary_algorithm_kwargs must be a mapping")
    reserved_arguments = {"data", "k", "rho", "n_pad", "rng"}
    reserved = reserved_arguments.intersection(binary_kwargs)
    if reserved:
        names = ", ".join(sorted(reserved))
        raise ValueError(
            "binary_algorithm_kwargs cannot override reserved arguments: "
            f"{names}"
        )

    bits_per_category = (len(categories) - 1).bit_length()
    binary_window_length = bits_per_category * int(k)
    binary_horizon = bits_per_category * categorical_horizon
    encoded = _encode_codes(codes, bits_per_category)

    binary_result = binary_algorithm(
        data=encoded,
        k=binary_window_length,
        rho=float(rho),
        n_pad=int(n_pad),
        rng=rng,
        **binary_kwargs,
    )
    if not isinstance(binary_result, Mapping):
        raise ValueError("Bun binary algorithm must return a result mapping")
    population_size = binary_result.get("population_size")
    if (
        isinstance(population_size, (bool, np.bool_))
        or not isinstance(population_size, Integral)
        or population_size <= 0
    ):
        raise ValueError(
            "Bun result must contain a positive integer population_size"
        )
    population_size = int(population_size)

    binary_synthetic = _materialize_fixed_window_data(
        binary_result.get("counts"),
        population_size=population_size,
        k=binary_window_length,
        horizon=binary_horizon,
    )
    categorical_synthetic = _decode_binary_data(
        binary_synthetic,
        categories=categories,
        fallback_code=fallback_code,
        bits_per_category=bits_per_category,
    )

    result: dict[str, object] = {
        "name": "Bun et al. through binary reduction",
        "mechanism": "bun_blackbox_categorical",
        "synthetic_data": categorical_synthetic,
        "population_size": population_size,
        "alphabet": categories,
        "fallback_category": fallback_category,
        "bits_per_category": bits_per_category,
        "binary_window_length": binary_window_length,
        "binary_horizon": binary_horizon,
        "release_times": tuple(range(int(k), categorical_horizon + 1)),
    }
    for key in (
        "runtime_seconds",
        "sigma_squared",
        "noise_draws",
        "rounding_events",
        "padding_per_bin",
        "planned_padding",
        "realized_population_overhead",
    ):
        if key in binary_result:
            result[key] = binary_result[key]
    return result
