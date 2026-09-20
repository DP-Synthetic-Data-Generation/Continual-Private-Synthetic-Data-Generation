"""Build binary reporting-owner histories from SEC quarterly Form 3/4/5 ZIPs.

One event is a non-derivative purchase (1) or sale (0) reported in an original
Form 4 with one reporting owner. Rows are owners, including organizations,
across issuers. Columns count transactions within each owner's history, not
calendar days. Only owners with at least T events are kept; no padding is used.
The source year identifies quarterly filing releases, not transaction dates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from numbers import Integral
from pathlib import Path
from typing import Sequence
from zipfile import BadZipFile, ZipFile

import numpy as np
import pandas as pd


PREPROCESSING_VERSION = "sec-insider-binary-v1"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "sec_insider_transactions_2025"
DEFAULT_AUDIT_HORIZONS = (1, 5, 10, 16, 20, 25, 26, 50, 84, 100, 200, 500)
REQUIRED_COLUMNS = {
    "SUBMISSION": ("ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE"),
    "REPORTINGOWNER": ("ACCESSION_NUMBER", "RPTOWNERCIK"),
    "NONDERIV_TRANS": (
        "ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
    ),
}


@dataclass(frozen=True)
class SecInsiderResult:
    """An owner-by-transaction panel and its preprocessing provenance."""

    matrix: np.ndarray
    owner_ids: tuple[int, ...]
    metadata: dict[str, object]


def _validate_year(year: object) -> int:
    if (
        isinstance(year, (bool, np.bool_))
        or not isinstance(year, Integral)
        or not 1000 <= year <= 9999
    ):
        raise ValueError("SEC insider year must be a four-digit integer.")
    return int(year)


def _validate_horizon(horizon: object) -> int:
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError(
            "SEC insider horizon must be an explicit positive integer; "
            "use the audit command to choose T from the sequence lengths."
        )
    return int(horizon)


def _source_paths(data_dir: str | Path, year: int) -> tuple[Path, ...]:
    directory = Path(data_dir)
    paths = tuple(directory / f"{year}q{quarter}_form345.zip" for quarter in range(1, 5))
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "SEC insider data requires all four quarterly ZIP files; missing: "
            + ", ".join(missing)
        )
    return paths


def sec_insider_source_metadata(
    data_dir: str | Path,
    *,
    year: int = 2025,
) -> dict[str, object]:
    """Hash the unchanged quarterly archives and describe the selection policy."""

    year = _validate_year(year)
    sources = []
    for path in _source_paths(data_dir, year):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        sources.append({
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        })
    return {
        "source_directory": str(Path(data_dir).resolve()),
        "source_files": sources,
        "year": year,
        "preprocessing_version": PREPROCESSING_VERSION,
        "policy": {
            "privacy_unit": "reporting owner CIK, across issuers",
            "owner_types": "individuals and organizations",
            "source_period": "four quarterly filing releases for the requested year",
            "transaction_date_filter": "none; transactions may precede the source year",
            "valid_dates": "preserve reported calendar dates; no repairs or cutoff",
            "filings": "original Form 4 (DOCUMENT_TYPE == 4), one distinct owner CIK",
            "transactions": "NONDERIV_TRANS rows with TRANS_CODE P or S",
            "value": "P (purchase) = 1; S (sale) = 0",
            "time_unit": "eligible transaction index within reporting owner",
            "ordering": (
                "numeric owner CIK, transaction date, filing date, "
                "accession number, numeric NONDERIV_TRANS_SK"
            ),
            "same_day_order": "deterministic tie rule; actual intraday order is unknown",
            "event_identity": "(ACCESSION_NUMBER, NONDERIV_TRANS_SK)",
            "duplicate_policy": "collapse equal required fields; reject conflicting keys",
            "amendments": "excluded; original filings are not reconciled against amendments",
            "cohort": "owners with at least T eligible transactions",
            "selection": "first T eligible transactions per owner",
            "padding": "none",
            "invalid_required_values": "error; dates validated only for eligible events",
        },
    }


def _read_tables(paths: Sequence[Path]) -> dict[str, pd.DataFrame]:
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in REQUIRED_COLUMNS}
    for path in paths:
        with ZipFile(path) as archive:
            for name, columns in REQUIRED_COLUMNS.items():
                member = name + ".tsv"
                matches = [entry for entry in archive.namelist() if entry == member]
                if len(matches) != 1:
                    raise ValueError(f"SEC archive {path.name} must contain one {member}.")
                with archive.open(member) as handle:
                    header = pd.read_csv(handle, sep="\t", nrows=0, encoding="utf-8-sig")
                missing = sorted(set(columns) - set(header.columns))
                if missing:
                    raise ValueError(
                        f"SEC {path.name}/{member} is missing required columns: "
                        + ", ".join(missing)
                    )
                with archive.open(member) as handle:
                    frame = pd.read_csv(
                        handle, sep="\t", usecols=list(columns), dtype=str,
                        keep_default_na=False, encoding="utf-8-sig",
                    )
                for column in columns:
                    frame[column] = frame[column].str.strip()
                parts[name].append(frame)
    return {name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()}


def _positive_integer_column(values: pd.Series, name: str) -> pd.Series:
    # SEC identifiers may exceed float precision. Python integers also avoid
    # imposing an int64 limit on the NUMBER(38) transaction surrogate keys.
    conversions: dict[str, int] = {}
    for value in values.unique():
        try:
            number = Decimal(value)
            valid = number.is_finite() and number > 0 and number == number.to_integral_value()
        except (InvalidOperation, ValueError):
            valid = False
        if not valid:
            raise ValueError(
                f"SEC column {name!r} requires nonmissing positive integer values; "
                f"found {value!r}."
            )
        conversions[value] = int(number)
    return values.map(conversions).astype(object)


def _deduplicate(frame: pd.DataFrame, name: str, keys: Sequence[str]) -> pd.DataFrame:
    unique = frame.drop_duplicates()
    conflict = unique.duplicated(subset=list(keys), keep=False)
    if conflict.any():
        examples = unique.loc[conflict, list(keys)].head(5).to_dict("records")
        raise ValueError(
            f"SEC {name} has conflicting duplicate keys: {examples}. "
            "Repeated keys must agree on all required fields."
        )
    return unique


def _dates(values: pd.Series, name: str) -> pd.Series:
    months = {
        month: index for index, month in enumerate(
            ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"),
            start=1,
        )
    }
    conversions = {}
    for value in values.unique():
        try:
            day, month, year = value.split("-")
            if not (1 <= len(day) <= 2 and day.isdigit() and len(year) == 4 and year.isdigit()):
                raise ValueError("Unexpected date format")
            # Python dates preserve as-reported early years (including 0025)
            # on both pandas 2 and 3. Month names do not depend on host locale.
            conversions[value] = date(int(year), months[month.upper()], int(day))
        except (ValueError, KeyError):
            raise ValueError(
                f"SEC column {name!r} requires a valid date in DD-MON-YYYY format "
                f"for each eligible transaction; found {value!r}."
            ) from None
    return values.map(conversions)


def _date_span(values: pd.Series) -> dict[str, str] | None:
    if values.empty:
        return None
    return {"min": values.min().isoformat(), "max": values.max().isoformat()}


def _load_events(
    data_dir: str | Path,
    *,
    year: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    metadata = sec_insider_source_metadata(data_dir, year=year)
    tables = _read_tables(_source_paths(data_dir, year))
    rows_read = {name: len(frame) for name, frame in tables.items()}
    for name, frame in tables.items():
        if frame["ACCESSION_NUMBER"].eq("").any():
            raise ValueError(f"SEC {name} contains a missing ACCESSION_NUMBER.")
    tables["REPORTINGOWNER"]["RPTOWNERCIK"] = _positive_integer_column(
        tables["REPORTINGOWNER"]["RPTOWNERCIK"], "RPTOWNERCIK",
    )
    tables["NONDERIV_TRANS"]["NONDERIV_TRANS_SK"] = _positive_integer_column(
        tables["NONDERIV_TRANS"]["NONDERIV_TRANS_SK"], "NONDERIV_TRANS_SK",
    )
    keys = {
        "SUBMISSION": ("ACCESSION_NUMBER",),
        "REPORTINGOWNER": ("ACCESSION_NUMBER", "RPTOWNERCIK"),
        "NONDERIV_TRANS": ("ACCESSION_NUMBER", "NONDERIV_TRANS_SK"),
    }
    unique = {name: _deduplicate(frame, name, keys[name]) for name, frame in tables.items()}
    submissions = unique["SUBMISSION"]
    owners = unique["REPORTINGOWNER"]
    transactions = unique["NONDERIV_TRANS"]
    submission_ids = set(submissions["ACCESSION_NUMBER"])
    for name in ("REPORTINGOWNER", "NONDERIV_TRANS"):
        orphaned = unique[name].loc[~unique[name]["ACCESSION_NUMBER"].isin(submission_ids)]
        if not orphaned.empty:
            raise ValueError(
                f"SEC {name} contains accession numbers absent from SUBMISSION: "
                f"{orphaned['ACCESSION_NUMBER'].unique()[:5].tolist()}."
            )

    owner_counts = owners.groupby("ACCESSION_NUMBER", sort=False).size()
    original = submissions.loc[submissions["DOCUMENT_TYPE"] == "4"].copy()
    original["owner_count"] = original["ACCESSION_NUMBER"].map(owner_counts).fillna(0)
    single = original.loc[original["owner_count"] == 1].drop(columns="owner_count")
    single_owners = owners.loc[owners["ACCESSION_NUMBER"].isin(single["ACCESSION_NUMBER"])]
    single = single.merge(single_owners, on="ACCESSION_NUMBER", how="left", validate="one_to_one")
    form4_transactions = transactions.loc[transactions["ACCESSION_NUMBER"].isin(original["ACCESSION_NUMBER"])]
    single_transactions = form4_transactions.loc[
        form4_transactions["ACCESSION_NUMBER"].isin(single["ACCESSION_NUMBER"])
    ]
    eligible = single_transactions.loc[single_transactions["TRANS_CODE"].isin(["P", "S"])]
    events = eligible.merge(single, on="ACCESSION_NUMBER", how="left", validate="many_to_one")
    events["TRANS_DATE"] = _dates(events["TRANS_DATE"], "TRANS_DATE")
    events["FILING_DATE"] = _dates(events["FILING_DATE"], "FILING_DATE")
    events["value"] = events["TRANS_CODE"].map({"P": 1, "S": 0}).astype(np.uint8)
    events = events.sort_values(
        ["RPTOWNERCIK", "TRANS_DATE", "FILING_DATE", "ACCESSION_NUMBER", "NONDERIV_TRANS_SK"],
        kind="stable",
    )
    lengths = events.groupby("RPTOWNERCIK", sort=True).size()
    owner_days = events.groupby(["RPTOWNERCIK", "TRANS_DATE"], sort=False)
    day_lengths = owner_days.size()
    directions = owner_days["TRANS_CODE"].nunique()
    source_owners = int(owners["RPTOWNERCIK"].nunique())
    metadata.update({
        "source_encoding": "utf-8-sig",
        "rows_read": rows_read,
        "duplicate_rows_removed": {name: rows_read[name] - len(frame) for name, frame in unique.items()},
        "unique_submissions": len(submissions),
        "original_form4_filings": len(original),
        "excluded_form4_amendment_filings": int(submissions["DOCUMENT_TYPE"].eq("4/A").sum()),
        "excluded_other_form_filings": int((~submissions["DOCUMENT_TYPE"].isin(["4", "4/A"])).sum()),
        "single_owner_form4_filings": len(single),
        "excluded_multi_owner_form4_filings": int((original["owner_count"] > 1).sum()),
        "excluded_no_owner_form4_filings": int((original["owner_count"] == 0).sum()),
        "unique_nonderivative_transactions": len(transactions),
        "excluded_nonoriginal_form4_transactions": len(transactions) - len(form4_transactions),
        "excluded_non_single_owner_transactions": len(form4_transactions) - len(single_transactions),
        "excluded_other_transaction_codes": len(single_transactions) - len(eligible),
        "source_owners": source_owners,
        "eligible_events": len(events),
        "eligible_owners": len(lengths),
        "owners_without_eligible_events": source_owners - len(lengths),
        "purchases": int(events["value"].sum()),
        "sales": int(len(events) - events["value"].sum()),
        "fraction_purchases": float(events["value"].mean()) if len(events) else None,
        "sequence_length_min": int(lengths.min()) if len(lengths) else 0,
        "sequence_length_max": int(lengths.max()) if len(lengths) else 0,
        "sequence_length_quantiles": {
            str(quantile): float(lengths.quantile(quantile))
            for quantile in (0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
        } if len(lengths) else {},
        "transaction_date_span": _date_span(events["TRANS_DATE"]),
        "filing_date_span": _date_span(events["FILING_DATE"]),
        "transactions_before_source_year": int(events["TRANS_DATE"].map(lambda date: date.year < year).sum()),
        "transactions_after_source_year": int(events["TRANS_DATE"].map(lambda date: date.year > year).sum()),
        "transaction_year_counts": {
            str(year): int(count)
            for year, count in events["TRANS_DATE"].map(lambda date: date.year).value_counts().sort_index().items()
        },
        "transactions_before_2000": int(events["TRANS_DATE"].map(lambda date: date.year < 2000).sum()),
        "same_day_owner_groups": int((day_lengths > 1).sum()),
        "events_in_same_day_owner_groups": int(day_lengths[day_lengths > 1].sum()),
        "same_day_mixed_direction_owner_groups": int((directions > 1).sum()),
    })
    return events, metadata


def _retention(lengths: pd.Series, horizon: int) -> dict[str, object]:
    retained = int((lengths >= horizon).sum())
    return {
        "horizon": horizon,
        "retained_owners": retained,
        "excluded_short_owners": len(lengths) - retained,
        "retained_fraction_of_eligible_owners": retained / len(lengths) if len(lengths) else 0.0,
    }


def _audit_events(
    events: pd.DataFrame,
    metadata: dict[str, object],
    horizons: Sequence[int],
) -> dict[str, object]:
    requested = tuple(_validate_horizon(horizon) for horizon in horizons)
    if not requested:
        raise ValueError("At least one positive audit horizon must be supplied.")
    lengths = events.groupby("RPTOWNERCIK", sort=True).size()
    return {**metadata, "retention": [_retention(lengths, horizon) for horizon in requested]}


def audit_sec_insider(
    data_dir: str | Path,
    *,
    year: int = 2025,
    horizons: Sequence[int] = DEFAULT_AUDIT_HORIZONS,
) -> dict[str, object]:
    """Report filtering, history lengths and retention without building a panel."""

    events, metadata = _load_events(data_dir, year=_validate_year(year))
    return _audit_events(events, metadata, horizons)


def _build_panel(
    events: pd.DataFrame,
    metadata: dict[str, object],
    horizon: int,
) -> SecInsiderResult:
    lengths = events.groupby("RPTOWNERCIK", sort=True).size()
    selected_lengths = lengths[lengths >= horizon]
    if selected_lengths.empty:
        raise ValueError(
            f"No SEC reporting owners have at least horizon={horizon} eligible transactions; "
            f"maximum sequence length is {metadata['sequence_length_max']}."
        )
    owner_ids = tuple(int(owner) for owner in selected_lengths.index)
    selected = events.loc[events["RPTOWNERCIK"].isin(owner_ids)]
    leading = selected.groupby("RPTOWNERCIK", sort=False).head(horizon)
    matrix = leading["value"].to_numpy(dtype=np.uint8).reshape(len(owner_ids), horizon)
    all_purchase_owners = int(np.all(matrix == 1, axis=1).sum())
    all_sale_owners = int(np.all(matrix == 0, axis=1).sum())
    panel_metadata = {
        **metadata,
        **_retention(lengths, horizon),
        "discarded_tail_events": int(selected_lengths.sum()) - matrix.size,
        "excluded_short_owner_events": int(lengths[lengths < horizon].sum()),
        "matrix_shape": list(matrix.shape),
        "fraction_ones": float(matrix.mean()),
        "all_purchase_owners": all_purchase_owners,
        "all_sale_owners": all_sale_owners,
        "mixed_direction_owners": len(owner_ids) - all_purchase_owners - all_sale_owners,
    }
    return SecInsiderResult(matrix, owner_ids, panel_metadata)


def preprocess_sec_insider(
    data_dir: str | Path,
    *,
    horizon: int | None,
    year: int = 2025,
) -> SecInsiderResult:
    """Keep the first T events for each owner with at least T eligible events."""

    horizon = _validate_horizon(horizon)
    events, metadata = _load_events(data_dir, year=_validate_year(year))
    return _build_panel(events, metadata, horizon)


def load_sec_insider_binary(
    data_dir: str | Path,
    *,
    horizon: int | None,
    year: int = 2025,
) -> np.ndarray:
    """Return the matrix consumed by the shared dataset-loader wrapper."""

    return preprocess_sec_insider(data_dir, horizon=horizon, year=year).matrix


def main(argv: Sequence[str] | None = None) -> int:
    """Audit quarterly ZIPs and optionally validate a horizon without editing data."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument(
        "--horizon", type=int,
        help="Also construct and validate a first-T binary panel (no matrix is saved).",
    )
    parser.add_argument(
        "--horizons", type=int, nargs="+", default=DEFAULT_AUDIT_HORIZONS,
        help="Candidate horizons for the retention report.",
    )
    parser.add_argument("--report", type=Path, help="Also save the JSON audit to this path.")
    arguments = parser.parse_args(argv)
    try:
        year = _validate_year(arguments.year)
        paths = _source_paths(arguments.data_dir, year)
        if arguments.report is not None:
            for path in paths:
                same_path = arguments.report.resolve() == path.resolve()
                same_file = arguments.report.exists() and arguments.report.samefile(path)
                if same_path or same_file:
                    raise ValueError("The report path must differ from every raw source path.")
        horizon = None if arguments.horizon is None else _validate_horizon(arguments.horizon)
        events, metadata = _load_events(arguments.data_dir, year=year)
        report = _audit_events(events, metadata, arguments.horizons)
        if horizon is not None:
            report["panel"] = _build_panel(events, metadata, horizon).metadata
        output = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if arguments.report is not None:
            arguments.report.parent.mkdir(parents=True, exist_ok=True)
            arguments.report.write_text(output, encoding="utf-8")
        print(output, end="")
    except (OSError, ValueError, BadZipFile, pd.errors.ParserError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
