"""Categorical continual synthetic-data mechanisms.

This module contains the categorical-to-binary reduction and the direct
``d``-ary extension of Bun et al.'s fixed-window mechanism.  Public mechanisms
are batch-shaped to match this repository's experiment code while retaining
coherent, row-aligned categorical trajectories.
"""

from __future__ import annotations

import math
import time
from collections.abc import Hashable, Mapping, Sequence
from numbers import Integral
from typing import Protocol

import numpy as np

from algorithms import _sample_discrete_gaussian, run_algorithm_1


class BinarySyntheticAlgorithm(Protocol):
    """Normalized black-box interface used by the categorical reduction."""

    def __call__(
        self,
        *,
        data: np.ndarray,
        k: int,
        rho: float,
        rng: np.random.Generator,
        **kwargs: object,
    ) -> np.ndarray:
        """Return a coherent synthetic users-by-time binary matrix."""


_DEFAULT_FALLBACK = object()
_RESERVED_BINARY_ARGUMENTS = frozenset({"data", "k", "rho", "rng"})


class CategoricalHistograms(dict[int, np.ndarray]):
    """Suffix histograms carrying the category order used for their bins."""

    def __init__(self, alphabet: tuple[Hashable, ...]) -> None:
        super().__init__()
        self.alphabet = alphabet


def _validate_alphabet(
    alphabet: Sequence[Hashable],
) -> tuple[tuple[Hashable, ...], dict[Hashable, int]]:
    if isinstance(alphabet, (set, frozenset, dict)):
        raise ValueError("alphabet must be an ordered sequence")
    try:
        categories = tuple(alphabet)
    except TypeError as error:
        raise ValueError("alphabet must be an ordered sequence") from error

    if len(categories) < 2:
        raise ValueError("alphabet must contain at least two categories")

    category_to_code: dict[Hashable, int] = {}
    for code, category in enumerate(categories):
        try:
            if category in category_to_code:
                raise ValueError("alphabet categories must be unique")
            category_to_code[category] = code
        except TypeError as error:
            raise ValueError("alphabet categories must be hashable") from error
    return categories, category_to_code


def _validate_categorical_matrix(
    data: np.ndarray,
    category_to_code: Mapping[Hashable, int],
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("data must be a nonempty users-by-time matrix")

    codes = np.empty(matrix.shape, dtype=np.int64)
    for index, category in np.ndenumerate(matrix):
        try:
            codes[index] = category_to_code[category]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"data contains a category outside the alphabet at {index}"
            ) from error
    return matrix, codes


def categorical_suffix_histograms(
    data: np.ndarray,
    alphabet: Sequence[Hashable],
    max_length: int,
) -> CategoricalHistograms:
    """Return categorical suffix counts in stable base-``d`` bin order.

    The position of a category in the ordered ``alphabet`` is its base-``d``
    digit.  Consequently, a suffix with category codes
    ``(c_1, ..., c_ell)`` is stored in bin
    ``c_1 * d**(ell - 1) + ... + c_ell``.  This is the lexicographic order of
    :func:`itertools.product` over ``alphabet`` and gives every length-``ell``
    histogram exactly ``d**ell`` bins, including bins with zero observations.
    Rows before a suffix's first valid release are all zero, matching the
    binary :func:`algorithms.suffix_histograms` convention.
    """

    categories, category_to_code = _validate_alphabet(alphabet)
    _, codes = _validate_categorical_matrix(data, category_to_code)
    _, horizon = codes.shape
    if (
        isinstance(max_length, (bool, np.bool_))
        or not isinstance(max_length, Integral)
        or not 1 <= max_length <= horizon
    ):
        raise ValueError("max_length must be an integer in [1, horizon]")

    max_length = int(max_length)
    alphabet_size = len(categories)
    histograms = CategoricalHistograms(categories)
    for ell in range(1, max_length + 1):
        number_of_bins = alphabet_size**ell
        values = np.zeros((horizon, number_of_bins), dtype=np.int64)
        for time_index in range(ell - 1, horizon):
            suffix_codes = np.zeros(codes.shape[0], dtype=np.int64)
            for column in range(time_index - ell + 1, time_index + 1):
                suffix_codes *= alphabet_size
                suffix_codes += codes[:, column]
            values[time_index] = np.bincount(
                suffix_codes,
                minlength=number_of_bins,
            )
        histograms[ell] = values
    return histograms


def _require_addressable_array(
    shape: tuple[int, ...],
    dtype: np.dtype[object] | type[object],
    *,
    description: str,
) -> None:
    """Reject arrays whose byte size cannot be represented by ``np.intp``."""

    elements = math.prod(shape)
    itemsize = np.dtype(dtype).itemsize
    if elements > int(np.iinfo(np.intp).max) // itemsize:
        raise RuntimeError(
            f"Direct categorical Bun mechanism cannot materialize the "
            f"{description}: its shape {shape} exceeds the platform address "
            "space. Reduce the alphabet size, k, padding, or horizon."
        )


def _validate_direct_categorical_true_counts(
    true_counts: object,
    *,
    categories: tuple[Hashable, ...],
    population_size: int,
    k: int,
    horizon: int,
    domain_size: int,
) -> np.ndarray:
    """Validate an optional native categorical length-``k`` count table."""

    if not isinstance(true_counts, Mapping) or k not in true_counts:
        raise ValueError(
            "true_counts must contain native categorical length-k counts"
        )

    count_alphabet = getattr(true_counts, "alphabet", None)
    if count_alphabet is not None:
        supplied_categories, _ = _validate_alphabet(count_alphabet)
        if supplied_categories != categories:
            raise ValueError(
                "true_counts alphabet must match alphabet in the same order"
            )

    values = np.asarray(true_counts[k])
    expected_shape = (horizon, domain_size)
    if values.shape != expected_shape:
        raise ValueError(
            f"native categorical length-{k} counts must have shape "
            f"{expected_shape}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("true_counts must contain integers")
    if np.any(values < 0):
        raise ValueError("true_counts must be nonnegative")
    int64_max = int(np.iinfo(np.int64).max)
    if np.issubdtype(values.dtype, np.unsignedinteger) and np.any(
        values > int64_max
    ):
        raise ValueError("true_counts exceed the supported int64 range")

    values = values.astype(np.int64, copy=False)
    if np.any(values[: k - 1]):
        raise ValueError(
            "length-k true_counts must be zero before their first release"
        )
    for time_index in range(k - 1, horizon):
        if sum(int(value) for value in values[time_index]) != population_size:
            raise ValueError(
                "length-k true_counts must sum to the input population at "
                "every release time"
            )
    return values


def _direct_categorical_window_codes(
    codes: np.ndarray,
    *,
    k: int,
    alphabet_size: int,
) -> np.ndarray:
    """Encode the first categorical length-``k`` window in base ``d``."""

    window_codes = np.zeros(codes.shape[0], dtype=np.int64)
    for column in range(k):
        window_codes *= alphabet_size
        window_codes += codes[:, column]
    return window_codes


def run_bun_direct_categorical(
    data: np.ndarray,
    alphabet: Sequence[Hashable],
    k: int,
    rho: float,
    n_pad: int,
    rng: np.random.Generator,
    true_counts: Mapping[int, np.ndarray] | None = None,
) -> dict[str, object]:
    """Run the direct ``d``-ary extension of Bun et al.'s mechanism.

    Every release privatizes all ``d**k`` native categorical patterns.  For
    each length-``k - 1`` overlap, balanced random rounding projects the new
    noisy child counts onto the number of synthetic rows available from the
    preceding release.  The subset used for rounding is uniform, while the
    corresponding rows are partitioned deterministically in stable row order.

    The noise uses replace-one user adjacency, consistently with
    :func:`algorithms.run_algorithm_2`: with ``R = T - k + 1`` releases and
    squared l2 sensitivity 2, ``sigma_squared = R / rho`` spends ``rho``-zCDP.
    Padding is included in the returned synthetic population.  If it is too
    small to keep every reconciled count nonnegative, the whole trial fails.

    The implementation streams one native histogram per release rather than
    storing a ``T`` by ``d**k`` table.  It must still enumerate all ``d**k``
    cells and materialize the final padded users-by-time panel.
    """

    categories, category_to_code = _validate_alphabet(alphabet)
    _, codes = _validate_categorical_matrix(data, category_to_code)
    n_users, horizon = codes.shape
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or not 1 <= k <= horizon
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

    k = int(k)
    rho = float(rho)
    n_pad = int(n_pad)
    alphabet_size = len(categories)
    domain_size = alphabet_size**k
    prefix_count = alphabet_size ** (k - 1)
    int64_max = int(np.iinfo(np.int64).max)
    if domain_size > int64_max:
        raise RuntimeError(
            "Direct categorical Bun mechanism requires d**k pattern codes "
            "that exceed the supported int64 range; reduce the alphabet "
            "size or k."
        )
    if n_pad > int64_max - n_users:
        raise ValueError(
            "n_pad is too large to represent a padded per-pattern count"
        )
    _require_addressable_array(
        (domain_size,),
        np.int64,
        description="native d**k histogram",
    )

    native_true_counts: np.ndarray | None = None
    if true_counts is not None:
        native_true_counts = _validate_direct_categorical_true_counts(
            true_counts,
            categories=categories,
            population_size=n_users,
            k=k,
            horizon=horizon,
            domain_size=domain_size,
        )

    rounds = horizon - k + 1
    sigma_squared = rounds / rho
    if not math.isfinite(sigma_squared):
        raise ValueError("rho is too small to represent the noise variance")
    planned_padding = domain_size * n_pad
    category_values = np.empty(alphabet_size, dtype=object)
    for index, category in enumerate(categories):
        category_values[index] = category

    window_codes: np.ndarray | None = None
    if native_true_counts is None:
        window_codes = _direct_categorical_window_codes(
            codes,
            k=k,
            alphabet_size=alphabet_size,
        )

    previous = np.empty(0, dtype=np.int64)
    synthetic: np.ndarray | None = None
    row_suffix_codes: np.ndarray | None = None
    synthetic_size: int | None = None
    rounding_events = 0
    start = time.perf_counter()

    try:
        for time_index in range(k - 1, horizon):
            if native_true_counts is None:
                assert window_codes is not None
                if time_index > k - 1:
                    window_codes %= prefix_count
                    window_codes *= alphabet_size
                    window_codes += codes[:, time_index]
                truth = np.bincount(
                    window_codes,
                    minlength=domain_size,
                ).astype(np.int64, copy=False)
            else:
                truth = native_true_counts[time_index]

            noise = _sample_discrete_gaussian(
                sigma_squared,
                domain_size,
                rng,
            )
            base = truth + n_pad
            positive_noise = noise > 0
            if np.any(
                base[positive_noise]
                > int64_max - noise[positive_noise]
            ):
                raise RuntimeError(
                    "Direct categorical Bun mechanism produced a count "
                    "outside the supported int64 range"
                )
            negative_noise = noise < 0
            if np.any(
                noise[negative_noise]
                < np.iinfo(np.int64).min + base[negative_noise]
            ):
                raise RuntimeError(
                    "Direct categorical Bun mechanism produced a count "
                    "outside the supported int64 range"
                )
            noisy = base + noise

            if time_index == k - 1:
                current = noisy.astype(np.int64, copy=True)
            else:
                available_by_overlap = previous.reshape(
                    alphabet_size,
                    prefix_count,
                ).sum(axis=0, dtype=np.int64)
                current = np.empty(domain_size, dtype=np.int64)
                for overlap in range(prefix_count):
                    offset = overlap * alphabet_size
                    desired = noisy[offset : offset + alphabet_size]
                    available = int(available_by_overlap[overlap])
                    discrepancy = available - sum(
                        int(value) for value in desired
                    )
                    quotient, remainder = divmod(
                        discrepancy,
                        alphabet_size,
                    )
                    rounded_up: set[int] = set()
                    if remainder:
                        rounded_up = {
                            int(value)
                            for value in rng.choice(
                                alphabet_size,
                                size=remainder,
                                replace=False,
                            )
                        }
                        rounding_events += 1

                    adjusted: list[int] = []
                    for child in range(alphabet_size):
                        count = (
                            int(desired[child])
                            + quotient
                            + int(child in rounded_up)
                        )
                        if count < 0:
                            raise RuntimeError(
                                "Direct categorical Bun mechanism produced "
                                f"a negative count at time {time_index + 1}; "
                                "increase padding or use a more conservative "
                                "padding rule."
                            )
                        if count > int64_max:
                            raise RuntimeError(
                                "Direct categorical Bun mechanism produced a "
                                "count outside the supported int64 range"
                            )
                        adjusted.append(count)
                    current[offset : offset + alphabet_size] = adjusted

            if np.any(current < 0):
                raise RuntimeError(
                    "Direct categorical Bun mechanism produced a negative "
                    f"count at time {time_index + 1}; increase padding or "
                    "use a more conservative padding rule."
                )

            if time_index == k - 1:
                synthetic_size = sum(int(value) for value in current)
                if synthetic_size <= 0:
                    raise RuntimeError(
                        "Direct categorical Bun mechanism produced a "
                        "nonpositive initial population"
                    )
                if synthetic_size > int(np.iinfo(np.intp).max):
                    raise RuntimeError(
                        "Direct categorical Bun mechanism produced a padded "
                        "population that exceeds the platform index range"
                    )
                _require_addressable_array(
                    (synthetic_size, horizon),
                    object,
                    description="padded synthetic users-by-time panel",
                )
                _require_addressable_array(
                    (synthetic_size,),
                    np.int64,
                    description="padded synthetic row index",
                )

                initial_codes = np.repeat(
                    np.arange(domain_size, dtype=np.int64),
                    current,
                )
                if initial_codes.size != synthetic_size:
                    raise AssertionError(
                        "Direct categorical Bun mechanism could not "
                        "initialize its synthetic rows"
                    )
                row_suffix_codes = initial_codes % prefix_count
                synthetic = np.empty(
                    (synthetic_size, horizon),
                    dtype=object,
                )
                working_codes = initial_codes
                for column in range(k - 1, -1, -1):
                    digits = working_codes % alphabet_size
                    synthetic[:, column] = category_values[digits]
                    working_codes //= alphabet_size
            else:
                assert synthetic_size is not None
                assert synthetic is not None
                assert row_suffix_codes is not None
                if int(current.sum(dtype=np.int64)) != synthetic_size:
                    raise AssertionError(
                        "Direct categorical Bun mechanism did not preserve "
                        "population size"
                    )

                order = np.argsort(row_suffix_codes, kind="stable")
                observed = np.bincount(
                    row_suffix_codes,
                    minlength=prefix_count,
                )
                expected = current.reshape(
                    prefix_count,
                    alphabet_size,
                ).sum(axis=1, dtype=np.int64)
                if not np.array_equal(observed, expected):
                    raise AssertionError(
                        "Direct categorical Bun counts cannot extend the "
                        "materialized synthetic rows"
                    )

                next_suffix_codes = np.empty_like(row_suffix_codes)
                group_offset = 0
                for overlap, group_size_value in enumerate(observed):
                    group_size = int(group_size_value)
                    rows = order[group_offset : group_offset + group_size]
                    child_offset = 0
                    count_offset = overlap * alphabet_size
                    for child in range(alphabet_size):
                        child_size = int(current[count_offset + child])
                        child_rows = rows[
                            child_offset : child_offset + child_size
                        ]
                        synthetic[child_rows, time_index] = category_values[
                            child
                        ]
                        next_suffix_codes[child_rows] = (
                            overlap * alphabet_size + child
                        ) % prefix_count
                        child_offset += child_size
                    if child_offset != group_size:
                        raise AssertionError(
                            "Direct categorical Bun row partition did not "
                            "preserve an overlap group"
                        )
                    group_offset += group_size
                row_suffix_codes = next_suffix_codes

            previous = current
    except MemoryError as error:
        raise RuntimeError(
            "Direct categorical Bun mechanism could not allocate its native "
            "d**k histogram or padded synthetic population. Reduce the "
            "alphabet size, k, padding, or horizon."
        ) from error

    runtime = time.perf_counter() - start
    assert synthetic is not None
    assert synthetic_size is not None
    return {
        "name": "Direct categorical extension of Bun et al.",
        "mechanism": "bun_direct_categorical",
        "synthetic_data": synthetic,
        "population_size": synthetic_size,
        "alphabet": categories,
        "release_times": tuple(range(k, horizon + 1)),
        "runtime_seconds": runtime,
        "sigma_squared": sigma_squared,
        "noise_draws": rounds * domain_size,
        "rounding_events": rounding_events,
        "padding_per_bin": n_pad,
        "planned_padding": planned_padding,
        "realized_population_overhead": synthetic_size - n_users,
        "alphabet_size": alphabet_size,
        "window_domain_size": domain_size,
    }


def _encode_codes(codes: np.ndarray, bits_per_category: int) -> np.ndarray:
    shifts = np.arange(bits_per_category, dtype=np.int64)
    encoded = (codes[..., np.newaxis] >> shifts) & 1
    return encoded.reshape(codes.shape[0], -1).astype(np.uint8, copy=False)


def _validate_count_array(
    counts: object,
    *,
    ell: int,
    horizon: int,
) -> np.ndarray:
    values = np.asarray(counts)
    expected_shape = (horizon, 1 << ell)
    if values.shape != expected_shape:
        raise ValueError(
            f"length-{ell} counts must have shape {expected_shape}"
        )
    if not np.issubdtype(values.dtype, np.integer):
        raise ValueError("Algorithm 1 counts must contain integers")
    if np.any(values < 0):
        raise ValueError("Algorithm 1 counts must be nonnegative")
    return values.astype(np.int64, copy=False)


def _validated_algorithm_1_counts(
    counts: object,
    *,
    population_size: int,
    k: int,
    horizon: int,
) -> dict[int, np.ndarray]:
    if not isinstance(counts, Mapping):
        raise ValueError("Algorithm 1 result must contain a counts mapping")

    levels: dict[int, np.ndarray] = {}
    for ell in range(1, k + 1):
        if ell not in counts:
            raise ValueError(f"Algorithm 1 counts are missing length {ell}")
        values = _validate_count_array(
            counts[ell], ell=ell, horizon=horizon
        )
        if ell > 1 and np.any(values[: ell - 1]):
            raise ValueError(
                f"length-{ell} counts must be zero before their first release"
            )
        valid = values[ell - 1 :]
        if not np.all(valid.sum(axis=1, dtype=np.int64) == population_size):
            raise ValueError(
                "Algorithm 1 counts must sum to population_size at valid times"
            )
        levels[ell] = values

    for ell in range(2, k + 1):
        for time_index in range(ell - 1, horizon):
            current = levels[ell][time_index]
            current_suffix_margin = current.reshape(2, -1).sum(
                axis=0, dtype=np.int64
            )
            if not np.array_equal(
                current_suffix_margin, levels[ell - 1][time_index]
            ):
                raise ValueError(
                    "Algorithm 1 counts have inconsistent within-time margins"
                )

            previous_prefix_margin = current.reshape(-1, 2).sum(
                axis=1, dtype=np.int64
            )
            if not np.array_equal(
                previous_prefix_margin, levels[ell - 1][time_index - 1]
            ):
                raise ValueError(
                    "Algorithm 1 counts have inconsistent cross-time margins"
                )
    return levels


def _suffix_codes(data: np.ndarray, start: int, stop: int) -> np.ndarray:
    codes = np.zeros(data.shape[0], dtype=np.int64)
    for column in range(start, stop):
        codes = (codes << 1) | data[:, column]
    return codes


def materialize_algorithm_1_data(
    counts: Mapping[int, np.ndarray],
    *,
    population_size: int,
    k: int,
    horizon: int,
) -> np.ndarray:
    """Deterministically realize coherent rows from Algorithm 1's counts.

    At each time, rows are grouped by their longest required existing suffix.
    Within a group, ascending row indices receive zero extensions first.  This
    is one deterministic choice for the arbitrary append operation in the
    paper and consumes no privacy budget or randomness.
    """

    if (
        isinstance(population_size, (bool, np.bool_))
        or not isinstance(population_size, Integral)
        or population_size <= 0
    ):
        raise ValueError("population_size must be a positive integer")
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError("horizon must be a positive integer")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or not 1 <= k <= horizon
    ):
        raise ValueError("k must be an integer in [1, horizon]")

    population_size = int(population_size)
    k = int(k)
    horizon = int(horizon)
    levels = _validated_algorithm_1_counts(
        counts,
        population_size=population_size,
        k=k,
        horizon=horizon,
    )

    synthetic = np.zeros((population_size, horizon), dtype=np.uint8)
    for time_index in range(horizon):
        ell = min(k, time_index + 1)
        current = levels[ell][time_index]
        prefix_length = ell - 1
        prefix_codes = _suffix_codes(
            synthetic,
            time_index - prefix_length,
            time_index,
        )
        prefix_count = 1 << prefix_length
        order = np.argsort(prefix_codes, kind="stable")
        observed = np.bincount(prefix_codes, minlength=prefix_count)
        expected = current.reshape(-1, 2).sum(axis=1, dtype=np.int64)
        if not np.array_equal(observed, expected):
            raise ValueError(
                "Algorithm 1 counts cannot extend the materialized rows"
            )

        offset = 0
        for prefix, group_size_value in enumerate(observed):
            group_size = int(group_size_value)
            rows = order[offset : offset + group_size]
            zero_count = int(current[2 * prefix])
            synthetic[rows[zero_count:], time_index] = 1
            offset += group_size
    return synthetic


def run_algorithm_1_adapter(
    *,
    data: np.ndarray,
    k: int,
    rho: float,
    rng: np.random.Generator,
    **kwargs: object,
) -> np.ndarray:
    """Adapt the repository's count-space Algorithm 1 to row-level output."""

    result = run_algorithm_1(
        data=data,
        k=k,
        rho=rho,
        rng=rng,
        **kwargs,
    )
    if not isinstance(result, Mapping):
        raise ValueError("Algorithm 1 must return a result mapping")

    population_size = result.get("population_size")
    if (
        isinstance(population_size, (bool, np.bool_))
        or not isinstance(population_size, Integral)
    ):
        raise ValueError(
            "Algorithm 1 result must contain an integer population_size"
        )
    if int(population_size) != data.shape[0]:
        raise ValueError("Algorithm 1 must preserve the input population size")

    return materialize_algorithm_1_data(
        result.get("counts"),
        population_size=int(population_size),
        k=k,
        horizon=data.shape[1],
    )


def _validate_binary_output(
    data: object,
    *,
    population_size: int,
    horizon: int,
) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError(
            "binary algorithm must return a nonempty users-by-time matrix"
        )
    if matrix.shape[0] != population_size:
        raise ValueError(
            "binary algorithm must preserve the input population size"
        )
    if matrix.shape[1] != horizon:
        raise ValueError(
            f"binary algorithm output must have {horizon} time columns"
        )
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("binary algorithm output must contain only 0 and 1")
    return matrix.astype(np.uint8, copy=False)


def _decode_binary_data(
    data: np.ndarray,
    *,
    categories: tuple[Hashable, ...],
    fallback_code: int,
    bits_per_category: int,
) -> np.ndarray:
    blocks = data.reshape(data.shape[0], -1, bits_per_category)
    weights = 1 << np.arange(bits_per_category, dtype=np.int64)
    values = blocks.astype(np.int64, copy=False) @ weights
    decoded_codes = np.where(
        values < len(categories), values, fallback_code
    )

    category_values = np.empty(len(categories), dtype=object)
    for index, category in enumerate(categories):
        category_values[index] = category
    return category_values[decoded_codes]


def run_categorical_algorithm(
    data: np.ndarray,
    alphabet: Sequence[Hashable],
    k: int,
    rho: float,
    rng: np.random.Generator,
    binary_algorithm: BinarySyntheticAlgorithm = run_algorithm_1_adapter,
    *,
    fallback_category: Hashable | object = _DEFAULT_FALLBACK,
    binary_algorithm_kwargs: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Run the categorical continual mechanism through a binary black box.

    The ordered ``alphabet`` defines category codes ``0, ..., d-1``.  Each
    code is emitted least-significant bit first.  ``binary_algorithm`` is
    invoked exactly once on the expanded stream with window length ``b * k``
    and the unchanged global ``rho`` budget.  It must return one coherent
    synthetic binary matrix; count-space mechanisms need a row adapter such as
    :func:`run_algorithm_1_adapter`.

    This function simulates all continual releases in one batch.  A custom
    binary black box is responsible for prefix causality and stable row
    alignment, and it must preserve the input population size.  A padded
    mechanism therefore needs a separate adapter and an explicit population
    policy before it can implement this interface.
    """

    categories, category_to_code = _validate_alphabet(alphabet)
    _, codes = _validate_categorical_matrix(data, category_to_code)
    _, horizon = codes.shape

    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, Integral)
        or not 1 <= k <= horizon
    ):
        raise ValueError("k must be an integer in [1, horizon]")
    if (
        isinstance(rho, (bool, np.bool_))
        or not math.isfinite(rho)
        or rho <= 0
    ):
        raise ValueError("rho must be positive and finite")
    if not callable(binary_algorithm):
        raise ValueError("binary_algorithm must be callable")

    if fallback_category is _DEFAULT_FALLBACK:
        fallback_category = categories[0]
    try:
        fallback_code = category_to_code[fallback_category]
    except (KeyError, TypeError) as error:
        raise ValueError("fallback_category must belong to the alphabet") from error

    if binary_algorithm_kwargs is None:
        binary_kwargs: dict[str, object] = {}
    elif isinstance(binary_algorithm_kwargs, Mapping):
        binary_kwargs = dict(binary_algorithm_kwargs)
    else:
        raise ValueError("binary_algorithm_kwargs must be a mapping")
    reserved = _RESERVED_BINARY_ARGUMENTS.intersection(binary_kwargs)
    if reserved:
        names = ", ".join(sorted(reserved))
        raise ValueError(
            f"binary_algorithm_kwargs cannot override reserved arguments: {names}"
        )

    bits_per_category = (len(categories) - 1).bit_length()
    binary_window_length = bits_per_category * int(k)
    binary_horizon = bits_per_category * horizon
    encoded = _encode_codes(codes, bits_per_category)

    binary_synthetic = binary_algorithm(
        data=encoded,
        k=binary_window_length,
        rho=float(rho),
        rng=rng,
        **binary_kwargs,
    )
    binary_synthetic = _validate_binary_output(
        binary_synthetic,
        population_size=codes.shape[0],
        horizon=binary_horizon,
    )
    categorical_synthetic = _decode_binary_data(
        binary_synthetic,
        categories=categories,
        fallback_code=fallback_code,
        bits_per_category=bits_per_category,
    )

    return {
        "name": "Categorical continual mechanism",
        "mechanism": "categorical",
        "synthetic_data": categorical_synthetic,
        "population_size": int(categorical_synthetic.shape[0]),
        "alphabet": categories,
        "fallback_category": fallback_category,
        "bits_per_category": bits_per_category,
        "binary_window_length": binary_window_length,
        "binary_horizon": binary_horizon,
    }
