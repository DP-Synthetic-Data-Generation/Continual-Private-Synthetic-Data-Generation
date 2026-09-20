"""Translate ASSISTments 2009–10 interactions into binary student panels.

Each row represents one student and each column the next eligible interaction,
ordered by numeric ``order_id``. By default only original (main) problems count.
Students need at least the requested horizon; their first T responses are kept.
Skills are ignored, short sequences are excluded, and no padding is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


PREPROCESSING_VERSION = "assistments-2009-binary-v1"
DEFAULT_PATH = (
    Path(__file__).resolve().parent
    / "data"
    / "assistments_2009_2010"
    / "skill_builder_data_corrected_collapsed.csv"
)
DEFAULT_AUDIT_HORIZONS = (10, 20, 25, 50, 100, 200, 500, 750, 1000)
REQUIRED_COLUMNS = ("user_id", "order_id", "problem_id", "original", "correct")


@dataclass(frozen=True)
class AssistmentsResult:
    """A student-by-interaction panel and its local preprocessing provenance."""

    matrix: np.ndarray
    student_ids: tuple[int, ...]
    metadata: dict[str, object]


def _validate_original_only(original_only: bool) -> bool:
    if not isinstance(original_only, (bool, np.bool_)):
        raise ValueError("original_only must be boolean.")
    return bool(original_only)


def _validate_horizon(horizon: object) -> int:
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError(
            "ASSISTments horizon must be an explicit positive integer; "
            "use the audit command to choose T from the sequence lengths."
        )
    return int(horizon)


def assistments_source_metadata(
    path: str | Path,
    *,
    original_only: bool = True,
) -> dict[str, object]:
    """Hash the unchanged source and describe the policy without parsing CSV."""

    original_only = _validate_original_only(original_only)
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "source_path": str(source.resolve()),
        "source_sha256": digest.hexdigest(),
        "preprocessing_version": PREPROCESSING_VERSION,
        "original_only": original_only,
        "policy": {
            "privacy_unit": "student",
            "time_unit": "eligible interaction index within student",
            "value": "correct (0 or 1)",
            "ordering": "numeric user_id, then numeric order_id",
            "event_identity": "order_id",
            "duplicate_policy": (
                "collapse equal required fields; reject conflicting events"
            ),
            "interaction_filter": "original == 1" if original_only else "all",
            "skills": "ignored, including missing skill labels",
            "cohort": "students with at least T eligible interactions",
            "selection": "first T eligible interactions per student",
            "padding": "none",
            "invalid_required_values": "error",
        },
    }


def _read_required_columns(path: Path) -> tuple[pd.DataFrame, str]:
    # The official corrected collapsed CSV contains Windows-1252 text in
    # unused columns. Decode strictly: never silently replace or skip bytes.
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            columns = pd.read_csv(path, nrows=0, encoding=encoding).columns
            missing = sorted(set(REQUIRED_COLUMNS) - set(columns))
            if missing:
                raise ValueError(
                    "ASSISTments CSV is missing required columns: "
                    + ", ".join(missing)
                )
            frame = pd.read_csv(
                path,
                usecols=list(REQUIRED_COLUMNS),
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
            )
            return frame, encoding
        except UnicodeDecodeError:
            if encoding == "cp1252":
                raise ValueError(
                    "ASSISTments CSV cannot be decoded as UTF-8 or Windows-1252."
                ) from None
    raise AssertionError("CSV decoding did not choose an encoding")


def _integer_column(values: pd.Series, name: str) -> pd.Series:
    # Parsing distinct strings as Decimal avoids rounding large order IDs
    # through floating point and permits equivalent values such as 1 and 1.0.
    conversions: dict[str, int] = {}
    lower, upper = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    for value in values.unique():
        try:
            number = Decimal(value.strip())
            valid = (
                number.is_finite()
                and lower <= number <= upper
                and number == number.to_integral_value()
            )
        except (InvalidOperation, ValueError):
            valid = False
        if not valid:
            record = int(values.index[values == value][0]) + 1
            raise ValueError(
                f"ASSISTments column {name!r} requires nonmissing integer "
                f"values in the int64 range; invalid value {value!r} "
                f"at data record {record}."
            )
        integer = int(number)
        if name in {"original", "correct"} and integer not in {0, 1}:
            record = int(values.index[values == value][0]) + 1
            raise ValueError(
                f"ASSISTments column {name!r} must contain only binary 0/1 "
                f"values; found {value!r} at data record {record}."
            )
        conversions[value] = integer
    return values.map(conversions).astype(np.int64)


def _load_events(
    path: str | Path,
    *,
    original_only: bool,
) -> tuple[pd.DataFrame, dict[str, object]]:
    metadata = assistments_source_metadata(path, original_only=original_only)
    frame, encoding = _read_required_columns(Path(path))
    if frame.empty:
        raise ValueError("ASSISTments CSV contains no interaction rows or students.")
    for name in REQUIRED_COLUMNS:
        frame[name] = _integer_column(frame[name], name)

    rows_read = len(frame)
    source_students = int(frame["user_id"].nunique())
    unique = frame.drop_duplicates(subset=list(REQUIRED_COLUMNS))
    conflicts = unique["order_id"].duplicated(keep=False)
    if conflicts.any():
        examples = unique.loc[conflicts, "order_id"].unique()[:5].tolist()
        raise ValueError(
            "ASSISTments has conflicting duplicate order_id events: "
            f"{examples}. A shared order_id must agree on user_id, problem_id, "
            "original, and correct."
        )

    scaffold_count = int((unique["original"] == 0).sum())
    included = unique.loc[unique["original"] == 1] if original_only else unique
    included = included.sort_values(["user_id", "order_id"], kind="stable")
    lengths = included.groupby("user_id", sort=True).size()
    metadata.update({
        "source_encoding": encoding,
        "rows_read": rows_read,
        "duplicate_rows_removed": rows_read - len(unique),
        "unique_events": len(unique),
        "source_students": source_students,
        "scaffolding_events": scaffold_count,
        "excluded_scaffolding_events": scaffold_count if original_only else 0,
        "eligible_events": len(included),
        "eligible_students": len(lengths),
        "students_without_eligible_events": source_students - len(lengths),
        "sequence_length_min": int(lengths.min()) if len(lengths) else 0,
        "sequence_length_max": int(lengths.max()) if len(lengths) else 0,
        "sequence_length_quantiles": {
            str(quantile): float(lengths.quantile(quantile))
            for quantile in (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        } if len(lengths) else {},
        "fraction_correct": (
            float(included["correct"].mean()) if len(included) else None
        ),
    })
    return included, metadata


def _retention(lengths: pd.Series, horizon: int) -> dict[str, object]:
    retained = int((lengths >= horizon).sum())
    return {
        "horizon": horizon,
        "retained_students": retained,
        "excluded_short_students": len(lengths) - retained,
        "retained_fraction_of_eligible_students": (
            retained / len(lengths) if len(lengths) else 0.0
        ),
    }


def _audit_events(
    events: pd.DataFrame,
    metadata: dict[str, object],
    horizons: Sequence[int],
) -> dict[str, object]:
    requested = tuple(_validate_horizon(horizon) for horizon in horizons)
    if not requested:
        raise ValueError("At least one positive audit horizon must be supplied.")
    lengths = events.groupby("user_id", sort=True).size()
    return {
        **metadata,
        "retention": [_retention(lengths, horizon) for horizon in requested],
    }


def audit_assistments_2009(
    path: str | Path,
    *,
    original_only: bool = True,
    horizons: Sequence[int] = DEFAULT_AUDIT_HORIZONS,
) -> dict[str, object]:
    """Describe source cleaning and cohort retention without constructing a panel."""

    events, metadata = _load_events(path, original_only=original_only)
    return _audit_events(events, metadata, horizons)


def _build_panel(
    events: pd.DataFrame,
    metadata: dict[str, object],
    horizon: int,
) -> AssistmentsResult:
    lengths = events.groupby("user_id", sort=True).size()
    selected_lengths = lengths[lengths >= horizon]
    if selected_lengths.empty:
        raise ValueError(
            f"No ASSISTments students have at least horizon={horizon} eligible "
            f"interactions; maximum sequence length is {metadata['sequence_length_max']}."
        )
    student_ids = tuple(int(student) for student in selected_lengths.index)
    selected = events.loc[events["user_id"].isin(student_ids)]
    leading = selected.groupby("user_id", sort=False).head(horizon)
    matrix = leading["correct"].to_numpy(dtype=np.uint8).reshape(
        len(student_ids), horizon,
    )
    panel_metadata = {
        **metadata,
        **_retention(lengths, horizon),
        "discarded_tail_events": int(selected_lengths.sum()) - matrix.size,
        "excluded_short_student_events": int(lengths[lengths < horizon].sum()),
        "matrix_shape": list(matrix.shape),
        "fraction_ones": float(matrix.mean()),
    }
    return AssistmentsResult(matrix, student_ids, panel_metadata)


def preprocess_assistments_2009(
    path: str | Path,
    *,
    horizon: int | None,
    original_only: bool = True,
) -> AssistmentsResult:
    """Keep first T eligible events for students with at least T interactions."""

    validated_horizon = _validate_horizon(horizon)
    events, metadata = _load_events(path, original_only=original_only)
    return _build_panel(events, metadata, validated_horizon)


def load_assistments_2009_binary(
    path: str | Path,
    *,
    horizon: int | None,
    original_only: bool = True,
) -> np.ndarray:
    """Return the binary matrix consumed by the shared dataset-loader wrapper."""

    return preprocess_assistments_2009(
        path, horizon=horizon, original_only=original_only,
    ).matrix


def main(argv: Sequence[str] | None = None) -> int:
    """Audit the CSV and optionally validate a horizon without changing raw data."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument(
        "--horizon", type=int,
        help="Also construct and validate a first-T binary panel (no matrix is saved).",
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=DEFAULT_AUDIT_HORIZONS,
        help="Candidate horizons for the retention report.",
    )
    parser.add_argument(
        "--include-scaffolding", action="store_true",
        help=(
            "Count scaffolding and original problems; "
            "default keeps original problems only."
        ),
    )
    parser.add_argument("--report", type=Path, help="Also save the JSON audit to this path.")
    arguments = parser.parse_args(argv)
    try:
        if arguments.report is not None:
            same_path = arguments.report.resolve() == arguments.path.resolve()
            same_file = (
                arguments.report.exists()
                and arguments.path.exists()
                and arguments.report.samefile(arguments.path)
            )
            if same_path or same_file:
                raise ValueError("The report path must differ from the raw source path.")
        horizon = (
            None if arguments.horizon is None else _validate_horizon(arguments.horizon)
        )
        events, metadata = _load_events(
            arguments.path, original_only=not arguments.include_scaffolding,
        )
        report = _audit_events(events, metadata, arguments.horizons)
        if horizon is not None:
            report["panel"] = _build_panel(events, metadata, horizon).metadata
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if arguments.report is not None:
            arguments.report.parent.mkdir(parents=True, exist_ok=True)
            arguments.report.write_text(output, encoding="utf-8")
        print(output, end="")
    except (OSError, ValueError, pd.errors.ParserError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
