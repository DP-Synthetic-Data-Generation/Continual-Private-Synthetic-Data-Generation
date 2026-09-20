"""Contracts for translating SEC Form 4 transaction lines into owner panels."""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import config
from data_loader import configured_dataset_loader, load_with_dataset_loader
from sec_insider import (
    audit_sec_insider,
    load_sec_insider_binary,
    main as sec_insider_main,
    preprocess_sec_insider,
    sec_insider_source_metadata,
)
import t_scaling


class SecInsiderPreprocessingTests(unittest.TestCase):
    TABLE_COLUMNS = {
        "SUBMISSION.tsv": [
            "ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERCIK",
        ],
        "REPORTINGOWNER.tsv": ["ACCESSION_NUMBER", "RPTOWNERCIK"],
        "NONDERIV_TRANS.tsv": [
            "ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
        ],
    }

    def setUp(self):
        temporary = TemporaryDirectory(prefix="test_sec_insider_")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    @staticmethod
    def event(
        owner, accession, key, code, *, date="01-JAN-2025",
        filing_date="03-JAN-2025", form="4", issuer="100",
    ):
        return {
            "owner": owner, "accession": accession, "key": key, "code": code,
            "date": date, "filing_date": filing_date, "form": form,
            "issuer": issuer,
        }

    def tables(self, events):
        tables = {name: [] for name in self.TABLE_COLUMNS}
        for event in events:
            accession = event["accession"]
            submission = dict(
                ACCESSION_NUMBER=accession, FILING_DATE=event["filing_date"],
                DOCUMENT_TYPE=event["form"], ISSUERCIK=event["issuer"],
            )
            owner = dict(ACCESSION_NUMBER=accession, RPTOWNERCIK=event["owner"])
            if submission not in tables["SUBMISSION.tsv"]:
                tables["SUBMISSION.tsv"].append(submission)
            if owner not in tables["REPORTINGOWNER.tsv"]:
                tables["REPORTINGOWNER.tsv"].append(owner)
            tables["NONDERIV_TRANS.tsv"].append(dict(
                ACCESSION_NUMBER=accession, NONDERIV_TRANS_SK=event["key"],
                TRANS_DATE=event["date"], TRANS_CODE=event["code"],
            ))
        return tables

    def write_archives(self, tables, *, extra_quarters=None, columns=None, year=2025):
        columns = self.TABLE_COLUMNS if columns is None else columns
        quarterly_tables = {1: tables, **(extra_quarters or {})}
        for quarter in range(1, 5):
            path = self.directory / f"{year}q{quarter}_form345.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for name, fields in columns.items():
                    stream = io.StringIO(newline="")
                    writer = csv.DictWriter(
                        stream, fieldnames=fields, delimiter="\t", extrasaction="ignore",
                    )
                    writer.writeheader()
                    writer.writerows(quarterly_tables.get(quarter, {}).get(name, []))
                    archive.writestr(name, stream.getvalue())
        return self.directory

    def write_events(self, events, **kwargs):
        return self.write_archives(self.tables(events), **kwargs)

    def test_owner_rows_first_horizon_and_no_short_history_padding(self):
        path = self.write_events([
            self.event(10, "ten", 3, "P", date="05-JAN-2025"),
            self.event(3, "short", 1, "P"),
            self.event(2, "two", 2, "S", date="04-JAN-2025"),
            self.event(10, "ten", 2, "P", date="03-JAN-2025"),
            self.event(10, "ten", 1, "S"),
            self.event(2, "two", 1, "P"),
        ])

        result = preprocess_sec_insider(path, horizon=2)

        self.assertEqual(result.owner_ids, (2, 10))
        self.assertEqual(result.matrix.dtype, np.uint8)
        np.testing.assert_array_equal(result.matrix, [[1, 0], [0, 1]])
        self.assertEqual(result.metadata["retained_owners"], 2)
        self.assertEqual(result.metadata["excluded_short_owners"], 1)
        np.testing.assert_array_equal(
            load_sec_insider_binary(path, horizon=2), result.matrix,
        )

    def test_original_form4_single_owner_and_purchase_sale_filters(self):
        events = [
            self.event(1, "accepted", 1, "P"),
            self.event(1, "accepted", 2, "S", date="02-JAN-2025"),
            self.event(1, "amended", 1, "S", form="4/A"),
            self.event(1, "initial", 1, "S", form="3"),
            self.event(1, "annual", 1, "S", form="5"),
            self.event(1, "joint", 1, "S"),
            self.event(1, "award", 1, "A"),
            self.event(1, "gift", 1, "G"),
            self.event(1, "other", 1, "J"),
        ]
        tables = self.tables(events)
        tables["REPORTINGOWNER.tsv"].append(dict(
            ACCESSION_NUMBER="joint", RPTOWNERCIK="2",
        ))

        result = preprocess_sec_insider(self.write_archives(tables), horizon=2)

        self.assertEqual(result.owner_ids, (1,))
        np.testing.assert_array_equal(result.matrix, [[1, 0]])
        self.assertEqual(result.metadata["eligible_events"], 2)

    def test_owner_identity_spans_issuers_and_zero_padded_ciks(self):
        path = self.write_events([
            self.event("0000000010", "one", 1, "P", issuer="100"),
            self.event("10", "two", 1, "S", issuer="200", date="02-JAN-2025"),
        ])

        result = preprocess_sec_insider(path, horizon=2)

        self.assertEqual(result.owner_ids, (10,))
        np.testing.assert_array_equal(result.matrix, [[1, 0]])

    def test_transaction_dates_outside_release_year_are_preserved_without_gaps(self):
        path = self.write_events([
            self.event(1, "first", 1, "P", date="31-DEC-2024"),
            self.event(1, "last", 1, "S", date="03-MAR-2025"),
            self.event(1, "ancient", 1, "S", date="25-JUL-0025"),
        ])

        result = preprocess_sec_insider(path, horizon=3)

        np.testing.assert_array_equal(result.matrix, [[0, 1, 0]])

    def test_orphan_transaction_or_owner_accessions_are_rejected(self):
        for table in ("NONDERIV_TRANS.tsv", "REPORTINGOWNER.tsv"):
            with self.subTest(table=table):
                tables = self.tables([self.event(1, "one", 1, "P")])
                tables[table][0]["ACCESSION_NUMBER"] = "absent"
                with self.assertRaisesRegex(ValueError, "(?i)(orphan|submission|accession)"):
                    preprocess_sec_insider(self.write_archives(tables), horizon=1)

    def test_form4_without_owner_is_excluded_before_history_selection(self):
        tables = self.tables([
            self.event(1, "one", 1, "P"),
            self.event(2, "ownerless", 1, "S"),
        ])
        tables["REPORTINGOWNER.tsv"] = [tables["REPORTINGOWNER.tsv"][0]]

        result = preprocess_sec_insider(self.write_archives(tables), horizon=1)

        self.assertEqual(result.owner_ids, (1,))
        np.testing.assert_array_equal(result.matrix, [[1]])

    def test_ties_use_filing_date_then_accession_then_numeric_transaction_key(self):
        path = self.write_events([
            self.event(1, "a", 10, "P", filing_date="05-JAN-2025"),
            self.event(1, "b", 1, "S", filing_date="05-JAN-2025"),
            self.event(1, "a", 2, "S", filing_date="05-JAN-2025"),
            self.event(1, "z", 1, "P", filing_date="04-JAN-2025"),
            # Transaction date takes precedence over all of the tie fields.
            self.event(1, "early", 1, "S", date="31-DEC-2024", filing_date="06-JAN-2025"),
        ])

        result = preprocess_sec_insider(path, horizon=5)

        np.testing.assert_array_equal(result.matrix, [[0, 1, 0, 1, 0]])

    def test_distinct_same_day_lines_are_not_collapsed(self):
        path = self.write_events([
            self.event(1, "same", 1, "P"),
            self.event(1, "same", 2, "P"),
            self.event(1, "same", 3, "S"),
        ])

        np.testing.assert_array_equal(
            preprocess_sec_insider(path, horizon=3).matrix, [[1, 1, 0]],
        )

    def test_adjacent_38_digit_transaction_keys_keep_precision_and_numeric_order(self):
        first_key = 10**37
        tables = self.tables([
            self.event(1, "one", str(first_key + 1), "S"),
            self.event(1, "one", str(first_key), "P"),
        ])
        path = self.write_archives(tables, extra_quarters={2: tables})

        result = preprocess_sec_insider(path, horizon=2)

        self.assertEqual(result.metadata["eligible_events"], 2)
        np.testing.assert_array_equal(result.matrix, [[1, 0]])
        with self.assertRaisesRegex(ValueError, "(?i)(owner|horizon)"):
            preprocess_sec_insider(path, horizon=3)

    def test_equal_duplicate_keys_across_quarters_do_not_expand_history(self):
        tables = self.tables([
            self.event(1, "one", 1, "P"),
            self.event(1, "one", 2, "S"),
        ])
        tables["REPORTINGOWNER.tsv"].append(dict(
            ACCESSION_NUMBER="one", RPTOWNERCIK="0000000001",
        ))
        path = self.write_archives(tables, extra_quarters={2: tables})

        result = preprocess_sec_insider(path, horizon=2)

        self.assertEqual(result.owner_ids, (1,))
        self.assertEqual(result.metadata["eligible_events"], 2)
        np.testing.assert_array_equal(result.matrix, [[1, 0]])
        with self.assertRaisesRegex(ValueError, "(?i)(owner|horizon)"):
            preprocess_sec_insider(path, horizon=3)

    def test_conflicting_transaction_keys_are_rejected(self):
        for changed in ({"TRANS_CODE": "S"}, {"TRANS_DATE": "02-JAN-2025"}):
            with self.subTest(changed=changed):
                tables = self.tables([self.event(1, "one", 1, "P")])
                original = tables["NONDERIV_TRANS.tsv"][0]
                tables["NONDERIV_TRANS.tsv"].append({**original, **changed})
                with self.assertRaisesRegex(ValueError, "(?i)(conflict|duplicate)"):
                    preprocess_sec_insider(self.write_archives(tables), horizon=1)

    def test_conflicting_submission_keys_are_rejected(self):
        for changed in ({"DOCUMENT_TYPE": "4/A"}, {"FILING_DATE": "04-JAN-2025"}):
            with self.subTest(changed=changed):
                tables = self.tables([self.event(1, "one", 1, "P")])
                original = tables["SUBMISSION.tsv"][0]
                tables["SUBMISSION.tsv"].append({**original, **changed})
                with self.assertRaisesRegex(ValueError, "(?i)(conflict|duplicate)"):
                    preprocess_sec_insider(self.write_archives(tables), horizon=1)

    def test_archive_and_table_order_do_not_change_panel(self):
        events = [
            self.event(10, "z", 10, "P"), self.event(2, "a", 1, "P"),
            self.event(10, "z", 2, "S"), self.event(2, "b", 1, "S"),
        ]
        first = preprocess_sec_insider(self.write_events(events), horizon=2)
        second = preprocess_sec_insider(
            self.write_archives(
                self.tables(list(reversed(events[2:]))),
                extra_quarters={4: self.tables(list(reversed(events[:2])))},
            ),
            horizon=2,
        )

        self.assertEqual(first.owner_ids, second.owner_ids)
        np.testing.assert_array_equal(first.matrix, second.matrix)

    def test_irrelevant_invalid_dates_do_not_prevent_loading_retained_events(self):
        path = self.write_events([
            self.event(1, "valid", 1, "P"),
            self.event(1, "not4", 1, "S", form="3", date="bad", filing_date="bad"),
            self.event(1, "notps", 1, "G", date="bad", filing_date="bad"),
            self.event(2, "joint", 1, "P", date="bad", filing_date="bad"),
            self.event(3, "joint", 1, "P", date="bad", filing_date="bad"),
        ])

        np.testing.assert_array_equal(
            preprocess_sec_insider(path, horizon=1).matrix, [[1]],
        )

    def test_invalid_relevant_dates_are_rejected(self):
        for field in ("date", "filing_date"):
            for value in ("", "not-a-date", "31-FEB-2025"):
                with self.subTest(field=field, value=value):
                    event = self.event(1, "one", 1, "P", **{field: value})
                    with self.assertRaisesRegex(ValueError, "(?i)date"):
                        preprocess_sec_insider(self.write_events([event]), horizon=1)

    def test_missing_required_columns_are_rejected(self):
        required = {
            "SUBMISSION.tsv": ["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE"],
            "REPORTINGOWNER.tsv": ["ACCESSION_NUMBER", "RPTOWNERCIK"],
            "NONDERIV_TRANS.tsv": [
                "ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "TRANS_DATE", "TRANS_CODE",
            ],
        }
        tables = self.tables([self.event(1, "one", 1, "P")])
        for table, fields in required.items():
            for field in fields:
                with self.subTest(table=table, field=field):
                    columns = {name: list(values) for name, values in self.TABLE_COLUMNS.items()}
                    columns[table].remove(field)
                    path = self.write_archives(tables, columns=columns)
                    with self.assertRaisesRegex(ValueError, field):
                        preprocess_sec_insider(path, horizon=1)

    def test_invalid_primary_identifiers_are_rejected(self):
        for field, invalid in (
            ("owner", ("", "unknown", "1.5", "0", "-1")),
            ("key", ("", "unknown", "1.5", "0", "-1")),
            ("accession", ("",)),
        ):
            for value in invalid:
                with self.subTest(field=field, value=value):
                    event = {**self.event(1, "one", 1, "P"), field: value}
                    with self.assertRaises(ValueError):
                        preprocess_sec_insider(self.write_events([event]), horizon=1)

    def test_all_four_quarter_archives_are_required(self):
        path = self.write_events([self.event(1, "one", 1, "P")])
        (path / "2025q3_form345.zip").unlink()

        with self.assertRaisesRegex(FileNotFoundError, "2025q3_form345.zip"):
            preprocess_sec_insider(path, horizon=1)

    def test_horizon_must_be_an_explicit_positive_integer(self):
        path = self.write_events([self.event(1, "one", 1, "P")])
        for horizon in (None, 0, -1, True, 1.5, "2"):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(ValueError, "(?i)horizon"):
                    preprocess_sec_insider(path, horizon=horizon)

    def test_no_eligible_owner_reports_useful_error(self):
        path = self.write_events([self.event(1, "one", 1, "P")])
        with self.assertRaisesRegex(ValueError, "(?i)(owner|horizon)"):
            preprocess_sec_insider(path, horizon=2)

        path = self.write_events([self.event(1, "one", 1, "G")])
        with self.assertRaisesRegex(ValueError, "(?i)(owner|horizon)"):
            preprocess_sec_insider(path, horizon=1)

    def test_audit_retention_is_after_event_filtering_and_deduplication(self):
        duplicated = self.event(2, "two", 1, "S")
        path = self.write_events([
            self.event(1, "one", 1, "P"), duplicated, duplicated.copy(),
            self.event(2, "two", 2, "P"),
            self.event(3, "three", 1, "P"), self.event(3, "three", 2, "S"),
            self.event(3, "three", 3, "P"), self.event(4, "four", 1, "G"),
        ])

        audit = audit_sec_insider(path, horizons=(1, 2, 3, 4))

        self.assertEqual(audit["eligible_events"], 6)
        self.assertEqual(audit["eligible_owners"], 3)
        self.assertEqual(audit["sequence_length_min"], 1)
        self.assertEqual(audit["sequence_length_max"], 3)
        self.assertAlmostEqual(audit["fraction_purchases"], 4 / 6)
        by_horizon = {item["horizon"]: item for item in audit["retention"]}
        for horizon, retained in ((1, 3), (2, 2), (3, 1), (4, 0)):
            self.assertEqual(by_horizon[horizon]["retained_owners"], retained)
            self.assertEqual(by_horizon[horizon]["excluded_short_owners"], 3 - retained)

    def test_audit_can_describe_no_eligible_transactions(self):
        path = self.write_events([self.event(1, "one", 1, "G")])

        audit = audit_sec_insider(path, horizons=(1, 2))

        self.assertEqual(audit["eligible_owners"], 0)
        self.assertEqual(audit["eligible_events"], 0)
        self.assertEqual([point["retained_owners"] for point in audit["retention"]], [0, 0])

    def test_provenance_hashes_four_sources_without_changing_archives(self):
        path = self.write_events([self.event(1, "one", 1, "P")])
        expected = {
            archive.name: sha256(archive.read_bytes()).hexdigest()
            for archive in path.glob("*.zip")
        }

        metadata = sec_insider_source_metadata(path)
        preprocess_sec_insider(path, horizon=1)

        self.assertEqual(metadata["year"], 2025)
        self.assertTrue(metadata["preprocessing_version"])
        actual = {Path(item["path"]).name: item["sha256"] for item in metadata["source_files"]}
        self.assertEqual(actual, expected)
        self.assertEqual(
            {archive.name: sha256(archive.read_bytes()).hexdigest() for archive in path.glob("*.zip")},
            expected,
        )

    def test_cli_report_cannot_overwrite_raw_archive_or_its_file_aliases(self):
        path = self.write_events([self.event(1, "one", 1, "P")])
        source = path / "2025q1_form345.zip"
        symlink = path / "source-symlink.json"
        symlink.symlink_to(source)
        hardlink = path / "source-hardlink.json"
        hardlink.hardlink_to(source)
        sources = [path / f"2025q{quarter}_form345.zip" for quarter in range(1, 5)]
        original_hashes = [sha256(archive.read_bytes()).hexdigest() for archive in sources]

        for report in (source, symlink, hardlink):
            with self.subTest(report=report.name):
                with (
                    patch("sys.stdout", new_callable=io.StringIO),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                    self.assertRaises(SystemExit) as failure,
                ):
                    sec_insider_main(["--data-dir", str(path), "--report", str(report)])
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("report path must differ", stderr.getvalue())
                self.assertEqual(
                    [sha256(archive.read_bytes()).hexdigest() for archive in sources],
                    original_hashes,
                )

    def test_cli_writes_audit_report_and_validated_panel_counts(self):
        path = self.write_events([
            self.event(1, "one", 1, "P"), self.event(1, "one", 2, "S"),
            self.event(2, "two", 1, "P"),
        ])
        report_path = path / "reports" / "audit.json"

        with patch("sys.stdout", new_callable=io.StringIO) as stdout:
            exit_code = sec_insider_main([
                "--data-dir", str(path), "--report", str(report_path),
                "--horizon", "2", "--horizons", "1", "2", "3",
            ])

        self.assertEqual(exit_code, 0)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(json.loads(stdout.getvalue()), report)
        self.assertEqual([point["retained_owners"] for point in report["retention"]], [2, 1, 0])
        self.assertEqual(report["panel"]["matrix_shape"], [1, 2])
        self.assertEqual(report["panel"]["retained_owners"], 1)
        self.assertEqual(report["panel"]["fraction_ones"], 0.5)

    def settings(self, **overrides):
        values = {
            name: value for name, value in vars(config).items()
            if not name.startswith("__")
        }
        values.update(
            DATASET_MODE="sec_insider_2025_binary", DATASET_LOADER=None,
            SEC_INSIDER_DATA_DIR=self.directory, SEC_INSIDER_YEAR=2025,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_configured_adapter_is_binary_and_samples_owners_reproducibly(self):
        self.write_events([
            self.event(owner, str(owner), key + 1, "P" if (owner >> key) & 1 else "S")
            for owner in range(1, 9) for key in range(4)
        ])
        loader = configured_dataset_loader(self.settings(
            DATASET_PATH=self.directory / "unrelated.csv",
        ))

        self.assertEqual(loader.data_kind, "binary")
        self.assertIsNone(loader.alphabet)
        self.assertFalse(loader.supports_independent_draws)
        first = load_with_dataset_loader(loader, seed=123, horizon=4, max_users=3)
        repeated = load_with_dataset_loader(loader, seed=123, horizon=4, max_users=3)
        full = load_with_dataset_loader(loader, seed=123, horizon=4, max_users=None)

        self.assertEqual(first.shape, (3, 4))
        self.assertEqual(full.shape, (8, 4))
        np.testing.assert_array_equal(first, repeated)
        self.assertTrue(set(map(tuple, first)).issubset(set(map(tuple, full))))

    def test_t_scaling_keeps_maximum_horizon_cohort_and_source_provenance(self):
        self.write_events([
            # This owner qualifies at T=2, but must not enter the sweep.
            self.event(1, "one", 1, "P"), self.event(1, "one", 2, "P"),
            self.event(2, "two", 1, "S"), self.event(2, "two", 2, "S"),
            self.event(2, "two", 3, "P"), self.event(3, "three", 1, "P"),
            self.event(3, "three", 2, "S"), self.event(3, "three", 3, "S"),
        ])
        settings = self.settings(
            T_SCALING_T_VALUES=[2, 3], T_SCALING_K_VALUES=[1],
            T_SCALING_N_VALUES=[2], T_SCALING_N_TRIALS=1,
            T_SCALING_OUTPUT_DIR=self.directory / "outputs",
            T_SCALING_Y_SCALE="linear", RANDOM_SEED=37, RHO=10.0,
            MULTI_DATASET_MODE=False, SAVE_CSV_RESULTS=False,
            private_synopsis_plot_options=[],
            synthetic_dataset_plot_options=["algorithm_1_ours"],
            HORIZON=1, MAX_USERS=1,
        )
        observed = {}

        def record_panel(data, k, rho, rng, true_counts=None):
            observed[data.shape[1]] = data.copy()
            return {
                "name": "Algorithm 1 (ours)",
                "counts": {ell: values.copy() for ell, values in true_counts.items()},
                "population_size": data.shape[0],
                "runtime_seconds": 0.0,
            }

        with (
            patch.object(t_scaling, "run_algorithm_1", side_effect=record_panel),
            patch.object(t_scaling, "_plot_pair"),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        self.assertEqual(set(observed), {2, 3})
        self.assertEqual(set(map(tuple, observed[3])), {(0, 0, 1), (1, 0, 0)})
        np.testing.assert_array_equal(observed[2], observed[3][:, :2])
        self.assertEqual(len(result.trials), 2)
        metadata_paths = list(settings.T_SCALING_OUTPUT_DIR.rglob("*_t_scaling_config.json"))
        self.assertEqual(len(metadata_paths), 1)
        metadata = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
        self.assertEqual(metadata["SEC_INSIDER_YEAR"], 2025)
        provenance = metadata["source_provenance"]
        self.assertTrue(provenance["preprocessing_version"])
        self.assertEqual(len(provenance["source_files"]), 4)


if __name__ == "__main__":
    unittest.main()
