"""Load the SIPP data used by Bun et al. or a preprocessed binary matrix."""

from __future__ import annotations

import gzip
import urllib.request
import warnings
import zipfile
from numbers import Integral
from pathlib import Path
from typing import Iterable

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


def _validate_binary_matrix(data: np.ndarray) -> np.ndarray:
    matrix = np.asarray(data)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The dataset must be a nonempty 2-D users-by-time matrix.")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError("The dataset must contain only 0/1 values.")
    return matrix.astype(np.uint8, copy=False)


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
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be a positive integer.")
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
            key = "data" if "data" in archive else archive.files[0]
            matrix = archive[key]
    elif suffix in {".csv", ".txt", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else None
        header = pd.read_csv(path, sep=sep, engine="python", nrows=0)
        normalized_columns = {
            str(column).strip().upper() for column in header.columns
        }
        raw_sipp_columns = {
            "SSUID",
            "SHHADID",
            "MONTHCODE",
            "THINCPOVT2",
        }
        if raw_sipp_columns.issubset(normalized_columns):
            raise ValueError(
                f"{path} is a raw SIPP person-month file, not a preprocessed "
                "binary users-by-time matrix. Set DATASET_MODE = 'sipp' to "
                "use this file, or point DATASET_PATH at a binary matrix."
            )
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

    if (
        horizon is not None
        and (
            isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, Integral)
            or horizon <= 0
        )
    ):
        raise ValueError("horizon must be None or a positive integer.")
    if horizon is not None:
        horizon = int(horizon)

    mode = mode.strip().lower()
    path = Path(path)
    if mode == "sipp":
        if not path.exists():
            if not auto_download_sipp:
                raise FileNotFoundError(
                    f"{path} does not exist. Download the SIPP archive or set "
                    "AUTO_DOWNLOAD_SIPP = True in config.py."
                )
            download_sipp(path)
        sipp_horizon = (
            PAPER_REPORTED_HORIZON if horizon is None else horizon
        )
        data = preprocess_sipp_2021(path, sipp_chunk_rows, sipp_horizon)
    elif mode == "matrix":
        data = load_binary_matrix(path)
    elif mode == "demo":
        if horizon is None:
            raise ValueError(
                "HORIZON must be a positive integer in demo mode."
            )
        data = generate_demo_data(
            demo_n_users,
            horizon,
            seed,
            demo_initial_one_probability,
            demo_zero_to_one_probability,
            demo_one_to_one_probability,
        )
    else:
        raise ValueError("DATASET_MODE must be 'sipp', 'matrix', or 'demo'.")

    if horizon is not None:
        if horizon > data.shape[1]:
            raise ValueError(
                f"Requested horizon {horizon} exceeds the dataset's "
                f"{data.shape[1]} time steps."
            )
        data = data[:, :horizon]

    if max_users is not None and max_users < data.shape[0]:
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(data.shape[0], size=max_users, replace=False))
        data = data[indices]
    return _validate_binary_matrix(data)
