"""Preprocess Low Carbon London smart-meter partitions.

The raw Low Carbon London files contain one interval-ending electricity
reading per household and half hour.  This module translates one or more CSV
partitions into users-by-evaluation-half-hour binary or categorical panels
consumed by the project's shared experiment pipeline.  It deliberately owns
only the dataset-specific translation; privacy mechanisms, metrics, and
plotting stay outside this module.

Raw timestamps are interpreted as the end of the preceding half hour.  Thus,
the 48 readings assigned to a calendar day run from 00:30 on that day through
00:00 on the following day.  A household is retained only when every expected
calibration slot and selected leading evaluation slot has one finite numeric
reading.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


DEFAULT_FILE_PATTERN = "LCL-June2015v2_*.csv"
DEFAULT_CALIBRATION_START = "2013-01-01"
DEFAULT_CALIBRATION_END = "2013-01-31"
DEFAULT_EVALUATION_START = "2013-02-01"
DEFAULT_EVALUATION_END = "2013-03-02"
DEFAULT_TARIFF = "Std"
DEFAULT_CHUNK_ROWS = 250_000
DEFAULT_CATEGORICAL_ALPHABET_SIZE = 4
HALF_HOUR = pd.Timedelta(minutes=30)


@dataclass(frozen=True)
class LondonSmartMeterColumns:
    """Actual column labels resolved from one raw partition's header."""

    household: str
    tariff: str
    timestamp: str
    energy: str


@dataclass(frozen=True)
class LondonSmartMeterResult:
    """A translated panel together with stable row IDs and source metadata."""

    matrix: np.ndarray
    household_ids: tuple[str, ...]
    metadata: dict[str, object]


_EXACT_COLUMN_ALIASES = {
    "household": frozenset(
        {
            "lclid",
            "household",
            "householdid",
            "householdidentifier",
            "meterid",
            "userid",
        }
    ),
    "tariff": frozenset(
        {
            "stdortou",
            "tariff",
            "tariffgroup",
            "tarifftype",
            "pricinggroup",
        }
    ),
    "timestamp": frozenset(
        {
            "datetime",
            "timestamp",
            "readingdatetime",
            "readingtimestamp",
            "readingtime",
            "dateandtime",
        }
    ),
    "energy": frozenset(
        {
            "kwhhhperhalfhour",
            "kwhperhalfhour",
            "halfhourlyenergyconsumption",
            "halfhourenergyconsumption",
            "halfhourlyconsumption",
            "energyconsumption",
            "consumptionkwh",
        }
    ),
}


def _normalize_column_name(value: object) -> str:
    text = str(value).lstrip("\ufeff").strip().casefold()
    return re.sub(r"[^a-z0-9]+", "", text)


def _column_score(field: str, normalized: str) -> int:
    """Score a normalized raw label as one semantic field."""

    if normalized in _EXACT_COLUMN_ALIASES[field]:
        return 100
    if field == "household":
        if "lcl" in normalized and "id" in normalized:
            return 90
        if "household" in normalized and (
            "id" in normalized or "identifier" in normalized
        ):
            return 85
        if "meter" in normalized and "id" in normalized:
            return 80
    elif field == "tariff":
        if "tariff" in normalized:
            return 90
        if "std" in normalized and "tou" in normalized:
            return 85
    elif field == "timestamp":
        if "timestamp" in normalized or "datetime" in normalized:
            return 90
        if "date" in normalized and "time" in normalized:
            return 80
    elif field == "energy":
        if "kwh" in normalized and (
            "halfhour" in normalized or "hh" in normalized
        ):
            return 90
        if "energy" in normalized and "consumption" in normalized:
            return 80
    return 0


def resolve_london_columns(
    columns: Iterable[object],
) -> LondonSmartMeterColumns:
    """Resolve required fields from an inspected CSV header.

    Matching ignores case, surrounding whitespace, punctuation, and common
    spelling variants.  Ambiguous headers fail explicitly instead of silently
    choosing a potentially incorrect consumption or identifier column.
    """

    labels = [str(column) for column in columns]
    normalized = [_normalize_column_name(column) for column in labels]
    resolved: dict[str, str] = {}

    for field in ("household", "tariff", "timestamp", "energy"):
        candidates = [
            (score, label)
            for label, name in zip(labels, normalized)
            if (score := _column_score(field, name)) > 0
        ]
        if not candidates:
            raise ValueError(
                f"Could not identify the London smart-meter {field} column. "
                f"Columns found: {labels[:15]}"
            )
        best_score = max(score for score, _ in candidates)
        best = [label for score, label in candidates if score == best_score]
        if len(best) != 1:
            raise ValueError(
                f"The London smart-meter {field} column is ambiguous: {best}."
            )
        resolved[field] = best[0]

    selected = list(resolved.values())
    if len(set(selected)) != len(selected):
        raise ValueError(
            "One raw column matched more than one required London "
            f"smart-meter field: {resolved}."
        )
    return LondonSmartMeterColumns(**resolved)


def inspect_london_columns(path: str | Path) -> LondonSmartMeterColumns:
    """Read one partition header and return its resolved field labels."""

    partition = Path(path)
    if not partition.is_file():
        raise FileNotFoundError(partition)
    header = pd.read_csv(partition, nrows=0, encoding="utf-8-sig")
    return resolve_london_columns(header.columns)


def discover_london_partitions(
    data_dir: str | Path,
    file_pattern: str = DEFAULT_FILE_PATTERN,
) -> tuple[Path, ...]:
    """Return a deterministic, nonrecursive collection of CSV partitions.

    ``data_dir`` may also name one CSV directly, which is convenient for a
    first single-partition experiment.  When it is a directory,
    ``file_pattern`` must be a filename-only glob such as ``part_*.csv``;
    nested and recursive patterns are intentionally rejected.
    """

    location = Path(data_dir)
    if location.is_file():
        if location.suffix.casefold() != ".csv":
            raise ValueError(f"London smart-meter partitions must be CSV: {location}")
        return (location,)
    if not location.exists():
        raise FileNotFoundError(location)
    if not location.is_dir():
        raise ValueError(f"London smart-meter data path is not a directory: {location}")
    if not isinstance(file_pattern, str) or not file_pattern.strip():
        raise ValueError("file_pattern must be a nonempty filename glob")
    if (
        "**" in file_pattern
        or "/" in file_pattern
        or "\\" in file_pattern
        or Path(file_pattern).is_absolute()
        or file_pattern in {".", ".."}
    ):
        raise ValueError(
            "file_pattern must be a nonrecursive filename-only glob"
        )

    partitions = tuple(
        sorted(
            (
                path
                for path in location.glob(file_pattern)
                if path.is_file() and path.suffix.casefold() == ".csv"
            ),
            key=lambda path: (path.name.casefold(), path.name),
        )
    )
    if not partitions:
        raise FileNotFoundError(
            f"No London smart-meter CSV files in {location} match "
            f"{file_pattern!r}."
        )
    return partitions


def _date(value: object, name: str) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a valid calendar date") from error
    if pd.isna(parsed) or parsed.tzinfo is not None or parsed != parsed.normalize():
        raise ValueError(f"{name} must be a timezone-naive calendar date")
    return parsed


def _period_slots(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    # The raw values are interval-ending: 00:30 is the first slot assigned to
    # a day and the following 00:00 is its final slot.
    return pd.date_range(
        start=start + HALF_HOUR,
        end=end + pd.Timedelta(days=1),
        freq=HALF_HOUR,
    )


def _parse_timestamps(values: pd.Series) -> pd.Series:
    # ``format="mixed"`` accepts the seven fractional-second digits present in
    # the released files as well as simpler ISO timestamps used in extracts.
    return pd.to_datetime(
        values.astype("string").str.strip(),
        errors="coerce",
        format="mixed",
        cache=True,
    )


def _normalized_tariff(values: pd.Series) -> pd.Series:
    normalized = values.astype("string").str.strip().str.casefold()
    # Accept the unabbreviated spelling when a hand-created extract uses it.
    return normalized.replace({"standard": "std"})


def _preprocess_london_smartmeter(
    data_dir: str | Path,
    *,
    file_pattern: str = DEFAULT_FILE_PATTERN,
    calibration_start: object = DEFAULT_CALIBRATION_START,
    calibration_end: object = DEFAULT_CALIBRATION_END,
    evaluation_start: object = DEFAULT_EVALUATION_START,
    evaluation_end: object = DEFAULT_EVALUATION_END,
    horizon: int | None = None,
    tariff: str = DEFAULT_TARIFF,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    alphabet_size: int,
) -> LondonSmartMeterResult:
    """Build a complete-case household-relative half-hourly panel.

    All matching partitions are combined before duplicate and completeness
    checks, so a household may have readings split across files.  ``horizon``
    selects leading evaluation half-hours; ``None`` selects the complete
    configured evaluation period. Exact duplicate household/timestamp numeric
    values are collapsed.  A household
    is excluded if an expected slot contains a nonnumeric/nonfinite value or
    conflicting numeric duplicates, or if any expected slot remains absent.
    No value is imputed.

    All of a household's calibration-period half-hour readings define quantile
    thresholds at j / alphabet_size for j = 1, ..., alphabet_size - 1. Each
    evaluation half-hour reading is categorized independently against those
    thresholds, so every output column represents one half-hour slot. An
    evaluation value equal to a threshold remains in the lower category. For
    two categories this is a strict-above-calibration-median translation.
    """

    cal_start = _date(calibration_start, "calibration_start")
    cal_end = _date(calibration_end, "calibration_end")
    eval_start = _date(evaluation_start, "evaluation_start")
    eval_end = _date(evaluation_end, "evaluation_end")
    if cal_end < cal_start:
        raise ValueError("calibration_end must not precede calibration_start")
    if eval_end < eval_start:
        raise ValueError("evaluation_end must not precede evaluation_start")
    if eval_start <= cal_end:
        raise ValueError("The evaluation period must follow the calibration period")
    if not isinstance(tariff, str) or not tariff.strip():
        raise ValueError("tariff must be a nonempty string")
    if (
        isinstance(chunk_rows, (bool, np.bool_))
        or not isinstance(chunk_rows, Integral)
        or chunk_rows <= 0
    ):
        raise ValueError("chunk_rows must be a positive integer")
    chunk_rows = int(chunk_rows)
    if (
        isinstance(alphabet_size, (bool, np.bool_))
        or not isinstance(alphabet_size, Integral)
        or alphabet_size < 2
    ):
        raise ValueError("alphabet_size must be an integer of at least 2")
    alphabet_size = int(alphabet_size)

    calibration_slots = _period_slots(cal_start, cal_end)
    configured_evaluation_slots = _period_slots(eval_start, eval_end)
    if horizon is not None:
        if (
            isinstance(horizon, (bool, np.bool_))
            or not isinstance(horizon, Integral)
            or horizon <= 0
        ):
            raise ValueError("horizon must be None or a positive integer")
        horizon = int(horizon)
        if horizon > len(configured_evaluation_slots):
            raise ValueError(
                f"Requested horizon {horizon} exceeds the configured London "
                f"evaluation period's {len(configured_evaluation_slots)} "
                "half-hour time steps; extend evaluation_end."
            )
        evaluation_slots = configured_evaluation_slots[:horizon]
    else:
        evaluation_slots = configured_evaluation_slots

    partitions = discover_london_partitions(data_dir, file_pattern)
    expected_slots = calibration_slots.append(evaluation_slots)
    expected_count = len(expected_slots)
    target_tariff = tariff.strip().casefold()
    if target_tariff == "standard":
        target_tariff = "std"

    # Only the calibration slots and selected evaluation prefix are
    # materialized. This keeps memory tied to the target panel size rather than
    # to the total number of raw rows/files.
    observations: dict[str, np.ndarray] = {}
    invalid_households: set[str] = set()
    distinct_households: set[str] = set()
    rows_read = 0
    minimum_timestamp: pd.Timestamp | None = None
    maximum_timestamp: pd.Timestamp | None = None

    for partition in partitions:
        columns = inspect_london_columns(partition)
        requested = [
            columns.household,
            columns.tariff,
            columns.timestamp,
            columns.energy,
        ]
        for frame in pd.read_csv(
            partition,
            usecols=requested,
            chunksize=chunk_rows,
            dtype=str,
            low_memory=False,
            encoding="utf-8-sig",
        ):
            rows_read += len(frame)
            identifiers = frame[columns.household].astype("string").str.strip()
            present_identifiers = identifiers[
                identifiers.notna() & identifiers.ne("")
            ]
            distinct_households.update(present_identifiers.tolist())

            timestamps = _parse_timestamps(frame[columns.timestamp])
            parseable = timestamps[timestamps.notna()]
            if not parseable.empty:
                chunk_minimum = pd.Timestamp(parseable.min())
                chunk_maximum = pd.Timestamp(parseable.max())
                if minimum_timestamp is None or chunk_minimum < minimum_timestamp:
                    minimum_timestamp = chunk_minimum
                if maximum_timestamp is None or chunk_maximum > maximum_timestamp:
                    maximum_timestamp = chunk_maximum

            tariff_values = _normalized_tariff(frame[columns.tariff])
            candidates = (
                tariff_values.eq(target_tariff)
                & identifiers.notna()
                & identifiers.ne("")
                & timestamps.notna()
            )
            candidate_mask = candidates.fillna(False).to_numpy(dtype=bool)
            candidate_rows = np.flatnonzero(candidate_mask)
            if candidate_rows.size == 0:
                continue

            positions = expected_slots.get_indexer(
                pd.DatetimeIndex(timestamps.iloc[candidate_rows])
            )
            on_expected_grid = positions >= 0
            selected_rows = candidate_rows[on_expected_grid]
            positions = positions[on_expected_grid]
            if selected_rows.size == 0:
                continue

            selected_ids = identifiers.iloc[selected_rows].to_numpy(dtype=object)
            energies = pd.to_numeric(
                frame[columns.energy].iloc[selected_rows],
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            for household, position, energy in zip(
                selected_ids,
                positions,
                energies,
            ):
                household = str(household)
                values = observations.get(household)
                if values is None:
                    values = np.full(expected_count, np.nan, dtype=np.float64)
                    observations[household] = values
                if household in invalid_households:
                    continue
                if not np.isfinite(energy):
                    invalid_households.add(household)
                    continue
                previous = values[position]
                if np.isnan(previous):
                    values[position] = energy
                elif previous != energy:
                    invalid_households.add(household)

    retained_ids = tuple(
        sorted(
            household
            for household, values in observations.items()
            if household not in invalid_households and not np.isnan(values).any()
        )
    )
    if not retained_ids:
        raise ValueError(
            "No households in the requested tariff group have complete finite "
            "readings for the calibration period and selected evaluation "
            "half-hours."
        )

    complete = np.stack([observations[household] for household in retained_ids])
    calibration_half_hours = len(calibration_slots)
    calibration_readings = complete[:, :calibration_half_hours]
    evaluation_readings = complete[:, calibration_half_hours:]
    quantile_probabilities = np.arange(1, alphabet_size) / alphabet_size
    thresholds = np.quantile(
        calibration_readings,
        quantile_probabilities,
        axis=1,
    ).T
    # Counting thresholds that are strictly below the observation assigns an
    # exact-threshold value to the lower bin. With d=2 this is the elementwise
    # evaluation_reading > household_calibration_median rule.
    matrix = np.sum(
        evaluation_readings[:, :, np.newaxis] > thresholds[:, np.newaxis, :],
        axis=2,
        dtype=np.int64,
    )
    if alphabet_size == 2:
        matrix = matrix.astype(np.uint8, copy=False)

    metadata: dict[str, object] = {
        "partition_files": tuple(str(path) for path in partitions),
        "file_count": len(partitions),
        "rows_read": rows_read,
        "distinct_households": len(distinct_households),
        "retained_households": len(retained_ids),
        "min_timestamp": minimum_timestamp,
        "max_timestamp": maximum_timestamp,
        "calibration_start": cal_start.date().isoformat(),
        "calibration_end": cal_end.date().isoformat(),
        "evaluation_start": eval_start.date().isoformat(),
        "evaluation_end": eval_end.date().isoformat(),
        "tariff": tariff.strip(),
        "time_step": "half_hour",
        "time_step_minutes": 30,
        "calibration_time_steps": len(calibration_slots),
        "evaluation_time_steps": len(evaluation_slots),
        "configured_evaluation_time_steps": len(configured_evaluation_slots),
        "selected_evaluation_first_timestamp": evaluation_slots[0],
        "selected_evaluation_last_timestamp": evaluation_slots[-1],
    }
    if alphabet_size == 2:
        # Binary panels use the compact historical summary rather than
        # categorical alphabet metadata.
        metadata["fraction_ones"] = float(matrix.mean())
    else:
        metadata["alphabet_size"] = alphabet_size
        metadata["alphabet"] = tuple(range(alphabet_size))
        metadata["calibration_quantile_probabilities"] = tuple(
            float(value) for value in quantile_probabilities
        )
        metadata["category_fractions"] = tuple(
            float(np.mean(matrix == category))
            for category in range(alphabet_size)
        )
    return LondonSmartMeterResult(
        matrix=matrix,
        household_ids=retained_ids,
        metadata=metadata,
    )


def preprocess_london_smartmeter(
    data_dir: str | Path,
    *,
    file_pattern: str = DEFAULT_FILE_PATTERN,
    calibration_start: object = DEFAULT_CALIBRATION_START,
    calibration_end: object = DEFAULT_CALIBRATION_END,
    evaluation_start: object = DEFAULT_EVALUATION_START,
    evaluation_end: object = DEFAULT_EVALUATION_END,
    horizon: int | None = None,
    tariff: str = DEFAULT_TARIFF,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> LondonSmartMeterResult:
    """Build the strict-above-calibration-median half-hourly London panel."""

    return _preprocess_london_smartmeter(
        data_dir,
        file_pattern=file_pattern,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        horizon=horizon,
        tariff=tariff,
        chunk_rows=chunk_rows,
        alphabet_size=2,
    )


def preprocess_london_smartmeter_categorical(
    data_dir: str | Path,
    *,
    alphabet_size: int = DEFAULT_CATEGORICAL_ALPHABET_SIZE,
    file_pattern: str = DEFAULT_FILE_PATTERN,
    calibration_start: object = DEFAULT_CALIBRATION_START,
    calibration_end: object = DEFAULT_CALIBRATION_END,
    evaluation_start: object = DEFAULT_EVALUATION_START,
    evaluation_end: object = DEFAULT_EVALUATION_END,
    horizon: int | None = None,
    tariff: str = DEFAULT_TARIFF,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> LondonSmartMeterResult:
    """Build a household-relative quantile-binned categorical London panel.

    The ordered alphabet is (0, ..., alphabet_size - 1). Thresholds are
    estimated independently per household from all calibration-period
    half-hour readings. Every evaluation half-hour is categorized separately.
    """

    return _preprocess_london_smartmeter(
        data_dir,
        file_pattern=file_pattern,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        horizon=horizon,
        tariff=tariff,
        chunk_rows=chunk_rows,
        alphabet_size=alphabet_size,
    )


def load_london_smartmeter_binary(
    data_dir: str | Path,
    *,
    file_pattern: str = DEFAULT_FILE_PATTERN,
    calibration_start: object = DEFAULT_CALIBRATION_START,
    calibration_end: object = DEFAULT_CALIBRATION_END,
    evaluation_start: object = DEFAULT_EVALUATION_START,
    evaluation_end: object = DEFAULT_EVALUATION_END,
    horizon: int | None = None,
    tariff: str = DEFAULT_TARIFF,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> np.ndarray:
    """Return the users-by-evaluation-half-hour binary matrix."""

    return preprocess_london_smartmeter(
        data_dir,
        file_pattern=file_pattern,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        horizon=horizon,
        tariff=tariff,
        chunk_rows=chunk_rows,
    ).matrix


def load_london_smartmeter_categorical(
    data_dir: str | Path,
    *,
    alphabet_size: int = DEFAULT_CATEGORICAL_ALPHABET_SIZE,
    file_pattern: str = DEFAULT_FILE_PATTERN,
    calibration_start: object = DEFAULT_CALIBRATION_START,
    calibration_end: object = DEFAULT_CALIBRATION_END,
    evaluation_start: object = DEFAULT_EVALUATION_START,
    evaluation_end: object = DEFAULT_EVALUATION_END,
    horizon: int | None = None,
    tariff: str = DEFAULT_TARIFF,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> np.ndarray:
    """Return the categorical users-by-evaluation-half-hour London matrix."""

    return preprocess_london_smartmeter_categorical(
        data_dir,
        alphabet_size=alphabet_size,
        file_pattern=file_pattern,
        calibration_start=calibration_start,
        calibration_end=calibration_end,
        evaluation_start=evaluation_start,
        evaluation_end=evaluation_end,
        horizon=horizon,
        tariff=tariff,
        chunk_rows=chunk_rows,
    ).matrix


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess Low Carbon London CSV partitions and report the "
            "resulting binary-panel metadata (no cache is written)."
        )
    )
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--file-pattern", default=DEFAULT_FILE_PATTERN)
    parser.add_argument("--calibration-start", default=DEFAULT_CALIBRATION_START)
    parser.add_argument("--calibration-end", default=DEFAULT_CALIBRATION_END)
    parser.add_argument("--evaluation-start", default=DEFAULT_EVALUATION_START)
    parser.add_argument("--evaluation-end", default=DEFAULT_EVALUATION_END)
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Leading evaluation half-hours to use; default: entire period",
    )
    parser.add_argument("--tariff", default=DEFAULT_TARIFF)
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run preprocessing once and print source/result metadata."""

    arguments = _argument_parser().parse_args(argv)
    result = preprocess_london_smartmeter(
        arguments.data_dir,
        file_pattern=arguments.file_pattern,
        calibration_start=arguments.calibration_start,
        calibration_end=arguments.calibration_end,
        evaluation_start=arguments.evaluation_start,
        evaluation_end=arguments.evaluation_end,
        horizon=arguments.horizon,
        tariff=arguments.tariff,
        chunk_rows=arguments.chunk_rows,
    )
    metadata = result.metadata
    print(f"Partition files: {metadata['file_count']:,}")
    print(f"Rows read: {metadata['rows_read']:,}")
    print(f"Distinct households: {metadata['distinct_households']:,}")
    print(f"Retained households: {metadata['retained_households']:,}")
    print(f"Minimum timestamp: {metadata['min_timestamp']}")
    print(f"Maximum timestamp: {metadata['max_timestamp']}")
    print(f"Matrix shape: {result.matrix.shape[0]:,} x {result.matrix.shape[1]:,}")
    print(f"Fraction of ones: {metadata['fraction_ones']:.10f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
