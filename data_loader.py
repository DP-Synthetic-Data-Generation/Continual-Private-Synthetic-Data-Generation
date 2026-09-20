"""Translate configured data sources into canonical longitudinal panels."""

from __future__ import annotations

import gzip
import re
import urllib.request
import warnings
import zipfile
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Iterable, Protocol

import numpy as np
import pandas as pd

SIPP_2021_URL = (
    "https://www2.census.gov/programs-surveys/sipp/data/datasets/2021/"
    "pu2021_csv.zip"
)
PAPER_REPORTED_HOUSEHOLDS = 23_374
PAPER_REPORTED_HORIZON = 12
DEFAULT_SIPP_CHUNK_ROWS = 250_000
SIPP_REFERENCE_PERSON_CODES = frozenset({1, 2})
BINARY_DATA_KIND = "binary"
CATEGORICAL_DATA_KIND = "categorical"
_VALID_DATA_KINDS = frozenset({BINARY_DATA_KIND, CATEGORICAL_DATA_KIND})
# Fixed domain separator for post-translation user subsampling.
DATASET_SUBSAMPLE_NAMESPACE = 0x53554253
_DATASET_IDENTIFIER_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")
_WINDOWS_RESERVED_IDENTIFIERS = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{index}" for index in range(1, 10)}
    | {f"lpt{index}" for index in range(1, 10)}
)


class DatasetLoadFunction(Protocol):
    """Translation function implemented by every dataset-specific adapter."""

    def __call__(
        self,
        *,
        seed: int,
        horizon: int | None,
    ) -> np.ndarray:
        """Return a users-by-time panel before common post-processing."""


@dataclass(frozen=True)
class DatasetLoaderSpec:
    """A dataset translator and the capabilities needed by orchestration.

    A future dataset can provide one of these from a separate translation
    module and assign it to ``config.DATASET_LOADER``.  The rest of the code
    only depends on the canonical matrix returned by ``load`` and the declared
    data kind.  Categorical translators may provide an ordered alphabet.  When
    it is omitted, orchestration resolves one from the complete fixed dataset
    collection before running any mechanisms.
    """

    load: DatasetLoadFunction
    supports_independent_draws: bool = False
    snapshot_loaded_data: bool = False
    data_kind: str = BINARY_DATA_KIND
    alphabet: Sequence[Hashable] | None = None


def normalize_dataset_identifier(value: object) -> str:
    """Return a normalized, filesystem-safe dataset output identifier."""

    if not isinstance(value, str):
        raise ValueError("DATASET_MODE must be a string")
    identifier = value.strip().lower()
    if (
        _DATASET_IDENTIFIER_PATTERN.fullmatch(identifier) is None
        or identifier in _WINDOWS_RESERVED_IDENTIFIERS
    ):
        raise ValueError(
            "DATASET_MODE must be a nonempty filesystem-safe identifier "
            "containing only letters, numbers, underscores, or hyphens, "
            "and it must start with a letter or number"
        )
    return identifier


def _validate_binary_matrix(data: np.ndarray) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The dataset must be a nonempty 2-D users-by-time matrix.")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("The dataset must contain only 0/1 values.")
    return matrix.astype(np.uint8, copy=False)


def validate_categorical_alphabet(
    alphabet: Sequence[Hashable],
) -> tuple[Hashable, ...]:
    """Return one validated, immutable categorical alphabet.

    Alphabet order defines the codes consumed by the categorical mechanism,
    so unordered containers are rejected instead of being silently sorted.
    """

    if isinstance(alphabet, (str, bytes, set, frozenset, dict)):
        raise ValueError("alphabet must be an ordered sequence of categories")
    try:
        categories = tuple(alphabet)
    except TypeError as error:
        raise ValueError(
            "alphabet must be an ordered sequence of categories"
        ) from error
    if len(categories) < 2:
        raise ValueError("alphabet must contain at least two categories")

    observed: dict[Hashable, int] = {}
    for category in categories:
        try:
            missing = pd.isna(category)
        except (TypeError, ValueError):
            missing = False
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            raise ValueError("alphabet categories must not be missing values")
        try:
            if category in observed:
                raise ValueError("alphabet categories must be unique")
            observed[category] = len(observed)
        except TypeError as error:
            raise ValueError("alphabet categories must be hashable") from error
    return categories


def _validate_categorical_matrix(
    data: np.ndarray,
    alphabet: Sequence[Hashable] | None = None,
) -> np.ndarray:
    """Validate a categorical users-by-time panel without changing labels."""

    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The dataset must be a nonempty 2-D users-by-time matrix.")

    category_to_code = None
    if alphabet is not None:
        categories = validate_categorical_alphabet(alphabet)
        category_to_code = {category: code for code, category in enumerate(categories)}

    for index, category in np.ndenumerate(matrix):
        try:
            missing = pd.isna(category)
        except (TypeError, ValueError):
            missing = False
        if isinstance(missing, (bool, np.bool_)) and bool(missing):
            raise ValueError(
                f"The categorical dataset contains a missing value at {index}."
            )
        try:
            hash(category)
        except TypeError as error:
            raise ValueError(
                f"The categorical dataset contains an unhashable value at {index}."
            ) from error
        if category_to_code is not None and category not in category_to_code:
            raise ValueError(
                "The categorical dataset contains a category outside the "
                f"configured alphabet at {index}."
            )
    return matrix


def _infer_categorical_alphabet(
    datasets: Iterable[np.ndarray],
) -> tuple[Hashable, ...]:
    categories: list[Hashable] = []
    observed: dict[Hashable, int] = {}
    found_dataset = False
    for data in datasets:
        found_dataset = True
        matrix = _validate_categorical_matrix(data)
        for category in matrix.flat:
            if category not in observed:
                observed[category] = len(categories)
                categories.append(category)
    if not found_dataset:
        raise ValueError("At least one categorical dataset is required.")
    if len(categories) < 2:
        raise ValueError(
            "Categorical datasets must collectively contain at least two "
            "categories when no alphabet is configured."
        )
    return tuple(categories)


def _normalize_optional_positive_integer(
    value: object,
    name: str,
) -> int | None:
    if value is None:
        return None
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value <= 0
    ):
        raise ValueError(f"{name} must be None or a positive integer.")
    return int(value)


def _normalize_seed(value: object) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value < 0
    ):
        raise ValueError("seed must be a nonnegative integer.")
    return int(value)


def _normalize_probability(value: object, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{name} must be a finite probability in [0, 1].")
    return float(value)


def _normalize_data_kind(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError(
            "DatasetLoaderSpec.data_kind must be 'binary' or 'categorical'"
        )
    data_kind = value.strip().lower()
    if data_kind not in _VALID_DATA_KINDS:
        raise ValueError(
            "DatasetLoaderSpec.data_kind must be 'binary' or 'categorical'"
        )
    return data_kind


def _postprocess_loaded_data(
    data: np.ndarray,
    *,
    seed: int,
    horizon: int | None,
    max_users: int | None,
    data_kind: str = BINARY_DATA_KIND,
    alphabet: Sequence[Hashable] | None = None,
) -> np.ndarray:
    """Enforce the canonical matrix contract after source translation."""

    data_kind = _normalize_data_kind(data_kind)
    if data_kind == BINARY_DATA_KIND:
        if alphabet is not None:
            raise ValueError("Binary dataset loaders must not declare an alphabet.")
        matrix = _validate_binary_matrix(data)
    else:
        matrix = _validate_categorical_matrix(data, alphabet)
    if horizon is not None:
        if horizon > matrix.shape[1]:
            raise ValueError(
                f"Requested horizon {horizon} exceeds the dataset's "
                f"{matrix.shape[1]} time steps."
            )
        matrix = matrix[:, :horizon]

    if max_users is not None and max_users < matrix.shape[0]:
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, DATASET_SUBSAMPLE_NAMESPACE])
        )
        indices = np.sort(
            rng.choice(matrix.shape[0], size=max_users, replace=False)
        )
        matrix = matrix[indices]
    return matrix


def download_sipp(destination: str | Path) -> Path:
    """Download the public 2021 SIPP archive named in Bun et al."""

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading SIPP data to {destination} ...")
    urllib.request.urlretrieve(SIPP_2021_URL, temporary)
    temporary.replace(destination)
    return destination


def _zip_member(path: Path) -> str:
    with zipfile.ZipFile(path) as archive:
        candidates = [
            info for info in archive.infolist()
            if not info.is_dir() and info.filename.lower().endswith((".csv", ".txt"))
        ]
        if not candidates:
            raise ValueError(f"No CSV/TXT data file was found inside {path}.")
        return max(candidates, key=lambda info: info.file_size).filename


def _sample_bytes(path: Path, size: int = 65_536) -> bytes:
    suffix = path.suffix.lower()
    if suffix == ".zip":
        member = _zip_member(path)
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            return handle.read(size)
    if suffix == ".gz":
        with gzip.open(path, "rb") as handle:
            return handle.read(size)
    with path.open("rb") as handle:
        return handle.read(size)


def _separator(path: Path) -> str:
    first_line = _sample_bytes(path).decode("utf-8", errors="replace").splitlines()[0]
    return "|" if first_line.count("|") > first_line.count(",") else ","


def _read_table(path: Path, **kwargs: object) -> pd.DataFrame:
    sep = _separator(path)
    if path.suffix.lower() == ".zip":
        member = _zip_member(path)
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            return pd.read_csv(handle, sep=sep, **kwargs)
    return pd.read_csv(path, sep=sep, compression="infer", **kwargs)


def _read_table_chunks(path: Path, chunksize: int, **kwargs: object) -> Iterable[pd.DataFrame]:
    sep = _separator(path)
    if path.suffix.lower() == ".zip":
        member = _zip_member(path)
        with zipfile.ZipFile(path) as archive, archive.open(member) as handle:
            yield from pd.read_csv(handle, sep=sep, chunksize=chunksize, **kwargs)
    else:
        yield from pd.read_csv(
            path,
            sep=sep,
            compression="infer",
            chunksize=chunksize,
            **kwargs,
        )


def preprocess_sipp_2021(
    path: str | Path,
    chunk_rows: int = DEFAULT_SIPP_CHUNK_ROWS,
    horizon: int = PAPER_REPORTED_HORIZON,
) -> np.ndarray:
    """Create a leading-month household poverty matrix from the 2021 SIPP.

    Households are identified by SSUID and SHHADID.  The Census-designated
    household reference person supplies one longitudinal series per household;
    reduced extracts without ERELRPE fall back to the lowest PNUM.  The loader
    then encodes THINCPOVT2 < 1 as poverty (1) and removes a household if any
    of its selected monthly values is missing.
    """

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    normalized_chunk_rows = _normalize_optional_positive_integer(
        chunk_rows,
        "chunk_rows",
    )
    assert normalized_chunk_rows is not None
    chunk_rows = normalized_chunk_rows
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or not 1 <= horizon <= PAPER_REPORTED_HORIZON
    ):
        raise ValueError(
            f"SIPP horizon must be an integer in [1, {PAPER_REPORTED_HORIZON}]."
        )
    horizon = int(horizon)

    header = _read_table(path, nrows=0)
    available = {str(column).upper(): str(column) for column in header.columns}

    required = ["SSUID", "SHHADID", "PNUM", "MONTHCODE", "THINCPOVT2"]
    missing = [name for name in required if name not in available]
    if missing:
        raise ValueError(
            f"The SIPP file is missing required columns {missing}. "
            f"First columns found: {list(header.columns[:15])}"
        )

    household_keys = ("SSUID", "SHHADID")
    person_column = "PNUM"
    month_column = "MONTHCODE"
    value_column = "THINCPOVT2"
    relation_column = "ERELRPE"
    use_reference_person = relation_column in available

    requested = [available[key] for key in household_keys]
    requested += [
        available[person_column],
        available[month_column],
        available[value_column],
    ]
    if use_reference_person:
        requested.append(available[relation_column])
    else:
        warnings.warn(
            "The SIPP extract has no ERELRPE column; selecting the lowest PNUM "
            "as the representative person for each household.",
            RuntimeWarning,
            stacklevel=2,
        )

    household_months: dict[tuple[object, ...], tuple[float, np.ndarray]] = {}
    for chunk_number, frame in enumerate(
        _read_table_chunks(
            path,
            chunk_rows,
            usecols=requested,
            low_memory=False,
        ),
        start=1,
    ):
        frame.columns = [str(column).upper() for column in frame.columns]
        frame[person_column] = pd.to_numeric(
            frame[person_column], errors="coerce"
        )
        frame[month_column] = pd.to_numeric(frame[month_column], errors="coerce")
        frame[value_column] = pd.to_numeric(frame[value_column], errors="coerce")
        if use_reference_person:
            frame[relation_column] = pd.to_numeric(
                frame[relation_column], errors="coerce"
            )
            frame = frame.loc[
                frame[relation_column].isin(SIPP_REFERENCE_PERSON_CODES)
            ]

        # Negative SIPP codes denote missing/inapplicable responses, not poverty.
        frame.loc[frame[value_column] < 0, value_column] = np.nan
        frame = frame.loc[
            frame[month_column].between(1, horizon)
        ].dropna(subset=[*household_keys, person_column, month_column])
        if frame.empty:
            continue
        frame[month_column] = frame[month_column].astype(np.int8)

        # Collapse exact duplicate person-month records inside a chunk before
        # merging. Keeping PNUM here is important: the representative series is
        # chosen before complete-case filtering, as in the paper's procedure.
        monthly = (
            frame.groupby(
                [*household_keys, person_column, month_column],
                sort=False,
                observed=True,
                dropna=False,
            )[value_column]
            .first()
            .reset_index()
        )
        for row in monthly.itertuples(index=False, name=None):
            key = tuple(row[: len(household_keys)])
            person = float(row[len(household_keys)])
            month = int(row[len(household_keys) + 1])
            value = row[len(household_keys) + 2]
            selected = household_months.get(key)
            if selected is None or person < selected[0]:
                values = np.full(horizon, np.nan, dtype=np.float32)
                household_months[key] = (person, values)
            elif person == selected[0]:
                values = selected[1]
            else:
                continue
            if np.isnan(values[month - 1]) and pd.notna(value):
                values[month - 1] = float(value)
        print(
            f"Processed SIPP chunk {chunk_number:,}; "
            f"retained {len(household_months):,} households"
        )

    complete = [
        values
        for _, values in household_months.values()
        if not np.isnan(values).any()
    ]
    if not complete:
        raise ValueError(
            f"No complete {horizon}-month SIPP households were found."
        )

    panel = np.vstack(complete)
    matrix = (panel < 1.0).astype(np.uint8)
    matrix = _validate_binary_matrix(matrix)

    if (
        horizon == PAPER_REPORTED_HORIZON
        and matrix.shape[0] != PAPER_REPORTED_HOUSEHOLDS
    ):
        warnings.warn(
            f"The processed archive contains {matrix.shape[0]:,} complete households; "
            f"Bun et al. report {PAPER_REPORTED_HOUSEHOLDS:,}. The public archive "
            "may have been revised, or its household identifier may differ from the "
            "snapshot used in the paper.",
            RuntimeWarning,
            stacklevel=2,
        )
    return matrix


def _load_matrix_file(
    path: str | Path,
    *,
    preserve_text_labels: bool = False,
) -> np.ndarray:
    """Load one supported matrix file without imposing a value domain."""

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        matrix = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as archive:
            if not archive.files:
                raise ValueError("The NPZ matrix archive contains no arrays.")
            key = "data" if "data" in archive else archive.files[0]
            matrix = archive[key]
    elif suffix in {".csv", ".txt", ".tsv"}:
        # Delimiter sniffing can mistake a single-column CSV header for a
        # separator. CSV and TSV delimiters are known; infer only for TXT.
        sep = {".csv": ",", ".tsv": "\t"}.get(suffix)
        text_options = (
            {
                "dtype": str,
                "keep_default_na": False,
                "na_values": [""],
            }
            if preserve_text_labels
            else {}
        )
        matrix = pd.read_csv(
            path,
            sep=sep,
            engine="python",
            **text_options,
        ).to_numpy()
    else:
        raise ValueError("Matrix files must be .npy, .npz, .csv, .txt, or .tsv.")
    return np.asarray(matrix)


def load_binary_matrix(path: str | Path) -> np.ndarray:
    """Load a preprocessed users-by-time binary matrix."""

    matrix = _load_matrix_file(path)
    return _validate_binary_matrix(matrix)


def load_categorical_matrix(
    path: str | Path,
    alphabet: Sequence[Hashable] | None = None,
) -> np.ndarray:
    """Load a preprocessed users-by-time categorical matrix.

    The supported file formats and header conventions match
    :func:`load_binary_matrix`. Text cells are preserved as literal strings;
    NumPy inputs retain their dtype. When an ordered alphabet is supplied,
    every loaded label is checked against it.
    """

    matrix = _load_matrix_file(path, preserve_text_labels=True)
    return _validate_categorical_matrix(matrix, alphabet)


def generate_demo_data(
    n_users: int,
    horizon: int,
    seed: int,
    initial_one_probability: float,
    zero_to_one_probability: float,
    one_to_one_probability: float,
) -> np.ndarray:
    """Generate a reproducible binary Markov panel for a quick local run."""

    normalized_n_users = _normalize_optional_positive_integer(
        n_users,
        "n_users",
    )
    normalized_horizon = _normalize_optional_positive_integer(
        horizon,
        "horizon",
    )
    assert normalized_n_users is not None
    assert normalized_horizon is not None
    n_users = normalized_n_users
    horizon = normalized_horizon
    seed = _normalize_seed(seed)
    initial_one_probability = _normalize_probability(
        initial_one_probability,
        "initial_one_probability",
    )
    zero_to_one_probability = _normalize_probability(
        zero_to_one_probability,
        "zero_to_one_probability",
    )
    one_to_one_probability = _normalize_probability(
        one_to_one_probability,
        "one_to_one_probability",
    )

    rng = np.random.default_rng(seed)
    data = np.empty((n_users, horizon), dtype=np.uint8)
    data[:, 0] = rng.random(n_users) < initial_one_probability
    for t in range(1, horizon):
        probability = np.where(
            data[:, t - 1] == 1,
            one_to_one_probability,
            zero_to_one_probability,
        )
        data[:, t] = rng.random(n_users) < probability
    return data


def generate_categorical_demo_data(
    n_users: int,
    horizon: int,
    seed: int,
    alphabet_size: int,
    stay_probability: float,
) -> np.ndarray:
    """Generate a reproducible categorical sticky-Markov panel.

    Initial categories are uniform on ``range(alphabet_size)``.  At every
    later time a user retains the previous category with ``stay_probability``;
    otherwise one of the other categories is chosen uniformly.
    """

    normalized_n_users = _normalize_optional_positive_integer(
        n_users,
        "n_users",
    )
    normalized_horizon = _normalize_optional_positive_integer(
        horizon,
        "horizon",
    )
    normalized_alphabet_size = _normalize_optional_positive_integer(
        alphabet_size,
        "alphabet_size",
    )
    if normalized_n_users is None:
        raise ValueError("n_users must be a positive integer.")
    if normalized_horizon is None:
        raise ValueError("horizon must be a positive integer.")
    if normalized_alphabet_size is None:
        raise ValueError("alphabet_size must be an integer of at least 2.")
    if normalized_alphabet_size < 2:
        raise ValueError("alphabet_size must be an integer of at least 2.")

    n_users = normalized_n_users
    horizon = normalized_horizon
    alphabet_size = normalized_alphabet_size
    seed = _normalize_seed(seed)
    stay_probability = _normalize_probability(
        stay_probability,
        "stay_probability",
    )

    rng = np.random.default_rng(seed)
    data = np.empty((n_users, horizon), dtype=np.int64)
    data[:, 0] = rng.integers(alphabet_size, size=n_users)
    for time in range(1, horizon):
        previous = data[:, time - 1]
        stays = rng.random(n_users) < stay_probability
        alternatives = rng.integers(alphabet_size - 1, size=n_users)
        alternatives += alternatives >= previous
        data[:, time] = np.where(stays, previous, alternatives)
    return data


def _load_sipp_source(
    path: str | Path,
    auto_download_sipp: bool,
    sipp_chunk_rows: int,
    horizon: int | None,
) -> np.ndarray:
    """Load and translate the built-in SIPP source."""

    if not isinstance(auto_download_sipp, (bool, np.bool_)):
        raise ValueError("AUTO_DOWNLOAD_SIPP must be boolean.")
    normalized_chunk_rows = _normalize_optional_positive_integer(
        sipp_chunk_rows,
        "sipp_chunk_rows",
    )
    assert normalized_chunk_rows is not None
    path = Path(path)
    if not path.exists():
        if not auto_download_sipp:
            raise FileNotFoundError(
                f"{path} does not exist. Download the SIPP archive or set "
                "AUTO_DOWNLOAD_SIPP = True in config.py."
            )
        download_sipp(path)
    sipp_horizon = PAPER_REPORTED_HORIZON if horizon is None else horizon
    return preprocess_sipp_2021(path, normalized_chunk_rows, sipp_horizon)


def _load_demo_source(
    n_users: int,
    horizon: int | None,
    seed: int,
    initial_one_probability: float,
    zero_to_one_probability: float,
    one_to_one_probability: float,
) -> np.ndarray:
    """Generate the built-in demo source."""

    if horizon is None:
        raise ValueError("HORIZON must be a positive integer in demo mode.")
    return generate_demo_data(
        n_users,
        horizon,
        seed,
        initial_one_probability,
        zero_to_one_probability,
        one_to_one_probability,
    )


def _load_categorical_demo_source(
    n_users: int,
    horizon: int | None,
    seed: int,
    alphabet_size: int,
    stay_probability: float,
) -> np.ndarray:
    """Generate the built-in categorical demo source."""

    if horizon is None:
        raise ValueError(
            "HORIZON must be a positive integer in categorical_demo mode."
        )
    return generate_categorical_demo_data(
        n_users,
        horizon,
        seed,
        alphabet_size,
        stay_probability,
    )


def load_dataset(
    mode: str,
    path: str | Path,
    auto_download_sipp: bool,
    max_users: int | None,
    seed: int,
    demo_n_users: int,
    demo_initial_one_probability: float,
    demo_zero_to_one_probability: float,
    demo_one_to_one_probability: float,
    sipp_chunk_rows: int = DEFAULT_SIPP_CHUNK_ROWS,
    horizon: int | None = None,
    categorical_demo_n_users: int | None = None,
    categorical_alphabet_size: int | None = None,
    categorical_demo_stay_probability: float | None = None,
    categorical_alphabet: Sequence[Hashable] | None = None,
) -> np.ndarray:
    """Load a built-in dataset and optionally take a reproducible subsample.

    This compatibility API predates :class:`DatasetLoaderSpec`; new
    orchestration should prefer :func:`configured_dataset_loader` and
    :func:`load_with_dataset_loader` so the data kind and alphabet travel with
    the translator.
    """

    horizon = _normalize_optional_positive_integer(horizon, "horizon")
    max_users = _normalize_optional_positive_integer(max_users, "max_users")
    seed = _normalize_seed(seed)

    if not isinstance(mode, str):
        raise ValueError("mode must be a string")
    mode = mode.strip().lower()
    data_kind = BINARY_DATA_KIND
    alphabet: Sequence[Hashable] | None = None
    if mode == "sipp":
        data = _load_sipp_source(
            path,
            auto_download_sipp,
            sipp_chunk_rows,
            horizon,
        )
    elif mode == "matrix":
        data = load_binary_matrix(path)
    elif mode == "demo":
        data = _load_demo_source(
            demo_n_users,
            horizon,
            seed,
            demo_initial_one_probability,
            demo_zero_to_one_probability,
            demo_one_to_one_probability,
        )
    elif mode == "categorical_matrix":
        data_kind = CATEGORICAL_DATA_KIND
        alphabet = (
            None
            if categorical_alphabet is None
            else validate_categorical_alphabet(categorical_alphabet)
        )
        data = load_categorical_matrix(path, alphabet)
    elif mode == "categorical_demo":
        data_kind = CATEGORICAL_DATA_KIND
        categorical_n_users = _normalize_optional_positive_integer(
            categorical_demo_n_users,
            "categorical_demo_n_users",
        )
        if categorical_n_users is None:
            raise ValueError(
                "categorical_demo_n_users must be a positive integer."
            )
        alphabet_size = _normalize_optional_positive_integer(
            categorical_alphabet_size,
            "categorical_alphabet_size",
        )
        if alphabet_size is None or alphabet_size < 2:
            raise ValueError(
                "categorical_alphabet_size must be an integer of at least 2."
            )
        alphabet = tuple(range(alphabet_size))
        data = _load_categorical_demo_source(
            categorical_n_users,
            horizon,
            seed,
            alphabet_size,
            categorical_demo_stay_probability,
        )
    else:
        raise ValueError(
            "DATASET_MODE must be 'sipp', 'matrix', 'demo', "
            "'categorical_matrix', or 'categorical_demo'."
        )

    return _postprocess_loaded_data(
        data,
        seed=seed,
        horizon=horizon,
        max_users=max_users,
        data_kind=data_kind,
        alphabet=alphabet,
    )


def _validate_dataset_loader(loader: object) -> DatasetLoaderSpec:
    if not isinstance(loader, DatasetLoaderSpec):
        if callable(loader):
            loader = DatasetLoaderSpec(load=loader)
        else:
            raise ValueError(
                "DATASET_LOADER must be None, callable, or DatasetLoaderSpec"
            )
    if not callable(loader.load):
        raise ValueError("DatasetLoaderSpec.load must be callable")
    for field_name in (
        "supports_independent_draws",
        "snapshot_loaded_data",
    ):
        if not isinstance(getattr(loader, field_name), (bool, np.bool_)):
            raise ValueError(f"DatasetLoaderSpec.{field_name} must be boolean")
    data_kind = _normalize_data_kind(loader.data_kind)
    if data_kind == BINARY_DATA_KIND:
        if loader.alphabet is not None:
            raise ValueError("Binary dataset loaders must not declare an alphabet.")
        alphabet = None
    else:
        alphabet = (
            None
            if loader.alphabet is None
            else validate_categorical_alphabet(loader.alphabet)
        )
    if data_kind != loader.data_kind or alphabet is not loader.alphabet:
        loader = replace(loader, data_kind=data_kind, alphabet=alphabet)
    return loader


def resolve_categorical_alphabet(
    loader: DatasetLoaderSpec,
    datasets: Iterable[np.ndarray] | np.ndarray,
) -> tuple[Hashable, ...]:
    """Resolve one ordered alphabet valid for every categorical dataset.

    A loader-declared alphabet is authoritative and may include categories not
    observed in a particular panel.  Otherwise categories are inferred in
    deterministic first-occurrence order across datasets and rows.
    """

    loader = _validate_dataset_loader(loader)
    if loader.data_kind != CATEGORICAL_DATA_KIND:
        raise ValueError(
            "resolve_categorical_alphabet requires a categorical dataset loader"
        )
    dataset_collection = (
        [datasets] if isinstance(datasets, np.ndarray) else list(datasets)
    )
    if not dataset_collection:
        raise ValueError("At least one categorical dataset is required.")

    if loader.alphabet is None:
        return _infer_categorical_alphabet(dataset_collection)

    alphabet = validate_categorical_alphabet(loader.alphabet)
    for data in dataset_collection:
        _validate_categorical_matrix(data, alphabet)
    return alphabet


def configured_dataset_loader(settings: object) -> DatasetLoaderSpec:
    """Resolve a custom adapter or one of the built-in loaders.

    Source-specific configuration is intentionally contained here.  Callers
    such as ``main.py`` do not need to know about SIPP columns, matrix file
    formats, demo transition probabilities, or future source-specific knobs.
    """

    configured_mode = getattr(settings, "DATASET_MODE", None)
    mode = normalize_dataset_identifier(configured_mode)

    override = getattr(settings, "DATASET_LOADER", None)
    if override is not None:
        return _validate_dataset_loader(override)

    if mode not in {
        "sipp",
        "london_smartmeter_binary",
        "london_smartmeter_categorical",
        "assistments_2009_2010_binary",
        "sec_insider_2025_binary",
        "matrix",
        "demo",
        "categorical_demo",
        "categorical_matrix",
    }:
        raise ValueError(
            f"Unknown built-in dataset mode {configured_mode!r}; set "
            "DATASET_LOADER to a translation callable or DatasetLoaderSpec"
        )

    data_kind = BINARY_DATA_KIND
    alphabet: tuple[Hashable, ...] | None = None
    if mode == "sipp":
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return _load_sipp_source(
                getattr(settings, "DATASET_PATH"),
                getattr(settings, "AUTO_DOWNLOAD_SIPP"),
                getattr(settings, "SIPP_CHUNK_ROWS"),
                horizon,
            )
    elif mode == "assistments_2009_2010_binary":
        from assistments_2009 import load_assistments_2009_binary

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return load_assistments_2009_binary(
                getattr(settings, "ASSISTMENTS_PATH"),
                horizon=horizon,
                original_only=getattr(settings, "ASSISTMENTS_ORIGINAL_ONLY", True),
            )
    elif mode == "sec_insider_2025_binary":
        from sec_insider import load_sec_insider_binary

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return load_sec_insider_binary(
                getattr(settings, "SEC_INSIDER_DATA_DIR"),
                horizon=horizon,
                year=getattr(settings, "SEC_INSIDER_YEAR", 2025),
            )
    elif mode == "london_smartmeter_binary":
        from london_smartmeter import load_london_smartmeter_binary

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return load_london_smartmeter_binary(
                data_dir=getattr(settings, "LONDON_SMARTMETER_DATA_DIR"),
                file_pattern=getattr(
                    settings,
                    "LONDON_SMARTMETER_FILE_PATTERN",
                ),
                calibration_start=getattr(
                    settings,
                    "LONDON_SMARTMETER_CALIBRATION_START",
                ),
                calibration_end=getattr(
                    settings,
                    "LONDON_SMARTMETER_CALIBRATION_END",
                ),
                evaluation_start=getattr(
                    settings,
                    "LONDON_SMARTMETER_EVALUATION_START",
                ),
                evaluation_end=getattr(
                    settings,
                    "LONDON_SMARTMETER_EVALUATION_END",
                ),
                horizon=horizon,
                tariff=getattr(settings, "LONDON_SMARTMETER_TARIFF"),
                chunk_rows=getattr(
                    settings,
                    "LONDON_SMARTMETER_CHUNK_ROWS",
                ),
            )
    elif mode == "london_smartmeter_categorical":
        from london_smartmeter import (
            DEFAULT_CATEGORICAL_ALPHABET_SIZE,
            load_london_smartmeter_categorical,
        )

        data_kind = CATEGORICAL_DATA_KIND
        alphabet_size = getattr(
            settings,
            "LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE",
            DEFAULT_CATEGORICAL_ALPHABET_SIZE,
        )
        if (
            isinstance(alphabet_size, (bool, np.bool_))
            or not isinstance(alphabet_size, Integral)
            or alphabet_size < 2
        ):
            raise ValueError(
                "LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE must be an "
                "integer of at least 2."
            )
        alphabet_size = int(alphabet_size)
        alphabet = tuple(range(alphabet_size))

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return load_london_smartmeter_categorical(
                data_dir=getattr(settings, "LONDON_SMARTMETER_DATA_DIR"),
                alphabet_size=alphabet_size,
                file_pattern=getattr(
                    settings,
                    "LONDON_SMARTMETER_FILE_PATTERN",
                ),
                calibration_start=getattr(
                    settings,
                    "LONDON_SMARTMETER_CALIBRATION_START",
                ),
                calibration_end=getattr(
                    settings,
                    "LONDON_SMARTMETER_CALIBRATION_END",
                ),
                evaluation_start=getattr(
                    settings,
                    "LONDON_SMARTMETER_EVALUATION_START",
                ),
                evaluation_end=getattr(
                    settings,
                    "LONDON_SMARTMETER_EVALUATION_END",
                ),
                horizon=horizon,
                tariff=getattr(settings, "LONDON_SMARTMETER_TARIFF"),
                chunk_rows=getattr(
                    settings,
                    "LONDON_SMARTMETER_CHUNK_ROWS",
                ),
            )
    elif mode == "matrix":
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed, horizon
            return load_binary_matrix(getattr(settings, "DATASET_PATH"))
    elif mode == "demo":
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            return _load_demo_source(
                getattr(settings, "DEMO_N_USERS"),
                horizon,
                seed,
                getattr(settings, "DEMO_INITIAL_ONE_PROBABILITY"),
                getattr(settings, "DEMO_ZERO_TO_ONE_PROBABILITY"),
                getattr(settings, "DEMO_ONE_TO_ONE_PROBABILITY"),
            )
    elif mode == "categorical_matrix":
        data_kind = CATEGORICAL_DATA_KIND
        configured_alphabet = getattr(settings, "CATEGORICAL_ALPHABET", None)
        alphabet = (
            None
            if configured_alphabet is None
            else validate_categorical_alphabet(configured_alphabet)
        )

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed, horizon
            return load_categorical_matrix(
                getattr(settings, "DATASET_PATH"),
                alphabet,
            )
    else:
        data_kind = CATEGORICAL_DATA_KIND
        alphabet_size = _normalize_optional_positive_integer(
            getattr(settings, "CATEGORICAL_ALPHABET_SIZE"),
            "CATEGORICAL_ALPHABET_SIZE",
        )
        if alphabet_size is None or alphabet_size < 2:
            raise ValueError(
                "CATEGORICAL_ALPHABET_SIZE must be an integer of at least 2."
            )
        alphabet = tuple(range(alphabet_size))

        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            return _load_categorical_demo_source(
                getattr(settings, "CATEGORICAL_DEMO_N_USERS"),
                horizon,
                seed,
                alphabet_size,
                getattr(settings, "CATEGORICAL_DEMO_STAY_PROBABILITY"),
            )

    is_generated = mode in {"demo", "categorical_demo"}
    return DatasetLoaderSpec(
        load=load_builtin,
        supports_independent_draws=is_generated,
        snapshot_loaded_data=is_generated,
        data_kind=data_kind,
        alphabet=alphabet,
    )


def load_with_dataset_loader(
    loader: DatasetLoaderSpec,
    *,
    seed: int,
    horizon: int | None,
    max_users: int | None,
) -> np.ndarray:
    """Load through one adapter and enforce its declared panel contract."""

    loader = _validate_dataset_loader(loader)
    horizon = _normalize_optional_positive_integer(horizon, "horizon")
    max_users = _normalize_optional_positive_integer(max_users, "max_users")
    seed = _normalize_seed(seed)
    data = loader.load(seed=seed, horizon=horizon)
    return _postprocess_loaded_data(
        data,
        seed=seed,
        horizon=horizon,
        max_users=max_users,
        data_kind=loader.data_kind,
        alphabet=loader.alphabet,
    )
