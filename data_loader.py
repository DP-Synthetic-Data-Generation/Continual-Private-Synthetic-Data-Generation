"""Translate configured data sources into canonical binary panel matrices."""

from __future__ import annotations

import gzip
import re
import urllib.request
import warnings
import zipfile
from dataclasses import dataclass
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
        """Return a binary users-by-time panel before common post-processing."""


@dataclass(frozen=True)
class DatasetLoaderSpec:
    """A dataset translator and the capabilities needed by orchestration.

    A future dataset can provide one of these from a separate translation
    module and assign it to ``config.DATASET_LOADER``.  The rest of the code
    only depends on the canonical binary matrix returned by ``load``.
    """

    load: DatasetLoadFunction
    supports_independent_draws: bool = False
    snapshot_loaded_data: bool = False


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


def _postprocess_loaded_data(
    data: np.ndarray,
    *,
    seed: int,
    horizon: int | None,
    max_users: int | None,
) -> np.ndarray:
    """Enforce the canonical matrix contract after source translation."""

    matrix = _validate_binary_matrix(data)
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


def load_binary_matrix(path: str | Path) -> np.ndarray:
    """Load a preprocessed users-by-time binary matrix."""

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
        sep = "\t" if suffix == ".tsv" else None
        matrix = pd.read_csv(path, sep=sep, engine="python").to_numpy()
    else:
        raise ValueError("Matrix files must be .npy, .npz, .csv, .txt, or .tsv.")
    return _validate_binary_matrix(matrix)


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
) -> np.ndarray:
    """Load the configured dataset and optionally take a reproducible subsample."""

    horizon = _normalize_optional_positive_integer(horizon, "horizon")
    max_users = _normalize_optional_positive_integer(max_users, "max_users")
    seed = _normalize_seed(seed)

    if not isinstance(mode, str):
        raise ValueError("mode must be a string")
    mode = mode.strip().lower()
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
    else:
        raise ValueError("DATASET_MODE must be 'sipp', 'matrix', or 'demo'.")

    return _postprocess_loaded_data(
        data,
        seed=seed,
        horizon=horizon,
        max_users=max_users,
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
    return loader


def configured_dataset_loader(settings: object) -> DatasetLoaderSpec:
    """Resolve a custom adapter or one of the three legacy built-in loaders.

    Source-specific configuration is intentionally contained here.  Callers
    such as ``main.py`` do not need to know about SIPP columns, matrix file
    formats, demo transition probabilities, or future source-specific knobs.
    """

    configured_mode = getattr(settings, "DATASET_MODE", None)
    mode = normalize_dataset_identifier(configured_mode)

    override = getattr(settings, "DATASET_LOADER", None)
    if override is not None:
        return _validate_dataset_loader(override)

    if mode not in {"sipp", "matrix", "demo"}:
        raise ValueError(
            f"Unknown built-in dataset mode {configured_mode!r}; set "
            "DATASET_LOADER to a translation callable or DatasetLoaderSpec"
        )

    if mode == "sipp":
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed
            return _load_sipp_source(
                getattr(settings, "DATASET_PATH"),
                getattr(settings, "AUTO_DOWNLOAD_SIPP"),
                getattr(settings, "SIPP_CHUNK_ROWS"),
                horizon,
            )
    elif mode == "matrix":
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            del seed, horizon
            return load_binary_matrix(getattr(settings, "DATASET_PATH"))
    else:
        def load_builtin(*, seed: int, horizon: int | None) -> np.ndarray:
            return _load_demo_source(
                getattr(settings, "DEMO_N_USERS"),
                horizon,
                seed,
                getattr(settings, "DEMO_INITIAL_ONE_PROBABILITY"),
                getattr(settings, "DEMO_ZERO_TO_ONE_PROBABILITY"),
                getattr(settings, "DEMO_ONE_TO_ONE_PROBABILITY"),
            )

    is_generated = mode == "demo"
    return DatasetLoaderSpec(
        load=load_builtin,
        supports_independent_draws=is_generated,
        snapshot_loaded_data=is_generated,
    )


def load_with_dataset_loader(
    loader: DatasetLoaderSpec,
    *,
    seed: int,
    horizon: int | None,
    max_users: int | None,
) -> np.ndarray:
    """Load through one adapter and enforce the shared dataset contract."""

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
    )
