"""Contracts for converting ASSISTments events into fixed student panels."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from assistments_2009 import (
    audit_assistments_2009,
    load_assistments_2009_binary,
    preprocess_assistments_2009,
)
import config
from data_loader import configured_dataset_loader, load_with_dataset_loader
import t_scaling


class AssistmentsPreprocessingTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="test_assistments_")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    @staticmethod
    def event(user, order, correct, *, problem=100, original=1, **extra):
        return dict(
            user_id=user, order_id=order, problem_id=problem,
            original=original, correct=correct, **extra,
        )

    def write_events(self, rows, *, name="events.csv", columns=None):
        path = self.directory / name
        if columns is None:
            columns = ["user_id", "order_id", "problem_id", "original", "correct"]
            columns += sorted(set().union(*(row.keys() for row in rows)) - set(columns))
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_numeric_ordering_student_rows_and_first_horizon_without_padding(self):
        path = self.write_events([
            self.event(10, 10, 1),
            self.event(3, 30, 1),
            self.event(2, 21, 0),
            self.event(10, 11, 1),
            self.event(10, 2, 0),
            self.event(2, 20, 1),
        ])

        result = preprocess_assistments_2009(path, horizon=2)

        self.assertEqual(result.student_ids, (2, 10))
        self.assertEqual(result.matrix.dtype, np.uint8)
        np.testing.assert_array_equal(result.matrix, [[1, 0], [0, 1]])
        self.assertEqual(result.metadata["retained_students"], 2)
        self.assertEqual(result.metadata["excluded_short_students"], 1)
        self.assertEqual(result.metadata["discarded_tail_events"], 1)
        np.testing.assert_array_equal(
            load_assistments_2009_binary(path, horizon=2), result.matrix,
        )

    def test_original_filter_precedes_student_eligibility_and_truncation(self):
        path = self.write_events([
            self.event(1, 1, 0, original=0),
            self.event(1, 2, 1),
            self.event(1, 3, 0),
            self.event(2, 4, 1),
            self.event(2, 5, 0, original=0),
        ])

        originals = preprocess_assistments_2009(path, horizon=2)
        all_events = preprocess_assistments_2009(
            path, horizon=2, original_only=False,
        )

        self.assertEqual(originals.student_ids, (1,))
        np.testing.assert_array_equal(originals.matrix, [[1, 0]])
        self.assertEqual(originals.metadata["excluded_scaffolding_events"], 2)
        self.assertEqual(all_events.student_ids, (1, 2))
        np.testing.assert_array_equal(all_events.matrix, [[0, 1], [1, 0]])

    def test_duplicate_event_does_not_increase_sequence_length(self):
        duplicate = self.event(1, 2, 0)
        path = self.write_events([
            duplicate, self.event(2, 20, 1), duplicate.copy(),
            self.event(1, 10, 1), self.event(2, 21, 0),
            self.event(2, 22, 1),
        ])

        result = preprocess_assistments_2009(path, horizon=3)

        self.assertEqual(result.student_ids, (2,))
        np.testing.assert_array_equal(result.matrix, [[1, 0, 1]])
        self.assertEqual(result.metadata["duplicate_rows_removed"], 1)

    def test_conflicting_duplicate_event_is_rejected(self):
        for field, value in (
            ("correct", 0), ("user_id", 2), ("problem_id", 200), ("original", 0),
        ):
            with self.subTest(field=field):
                first = self.event(1, 10, 1)
                second = {**first, field: value}
                path = self.write_events([first, second])
                with self.assertRaisesRegex(ValueError, "(?i)(conflict|duplicate)"):
                    preprocess_assistments_2009(path, horizon=1)

    def test_distinct_events_on_same_problem_are_retained(self):
        path = self.write_events([
            self.event(1, 10, 0, problem=100),
            self.event(1, 20, 1, problem=100),
        ])

        result = preprocess_assistments_2009(path, horizon=2)

        np.testing.assert_array_equal(result.matrix, [[0, 1]])
        self.assertEqual(result.metadata["unique_events"], 2)

    def test_missing_or_multivalued_skills_do_not_filter_binary_outcomes(self):
        path = self.write_events([
            self.event(1, 1, 0, skill_id="", skill_name=""),
            self.event(1, 2, 1, skill_id="10_20", skill_name="two skills"),
            self.event(2, 3, 1, skill_id="NA", skill_name=""),
            self.event(2, 4, 0, skill_id="20", skill_name="one skill"),
        ])

        result = preprocess_assistments_2009(path, horizon=2)

        self.assertEqual(result.student_ids, (1, 2))
        np.testing.assert_array_equal(result.matrix, [[0, 1], [1, 0]])

    def test_windows_1252_text_in_unused_columns_is_supported(self):
        path = self.write_events([
            self.event(1, 1, 0, skill_name="student's \u201canswer\u201d"),
            self.event(1, 2, 1, skill_name="caf\u00e9"),
        ])
        path.write_bytes(path.read_text(encoding="utf-8").encode("cp1252"))
        source_digest = sha256(path.read_bytes()).hexdigest()

        result = preprocess_assistments_2009(path, horizon=2)

        np.testing.assert_array_equal(result.matrix, [[0, 1]])
        self.assertEqual(result.metadata["source_encoding"], "cp1252")
        self.assertEqual(result.metadata["source_sha256"], source_digest)
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), source_digest)

    def test_missing_required_columns_are_rejected(self):
        for field in ("user_id", "order_id", "problem_id", "original", "correct"):
            with self.subTest(field=field):
                row = self.event(1, 1, 1)
                del row[field]
                path = self.write_events([row], columns=list(row))
                with self.assertRaisesRegex(ValueError, field):
                    preprocess_assistments_2009(path, horizon=1)

    def test_invalid_ids_and_binary_values_are_rejected(self):
        invalid_by_field = {
            "user_id": ("", "student", "1.5", "inf"),
            "order_id": ("", "event", "2.5", "nan"),
            "problem_id": ("", "problem", "3.5", "inf"),
            "correct": ("", "yes", "0.5", "2", "-1", "nan"),
            "original": ("", "yes", "0.5", "2", "-1"),
        }
        for field, values in invalid_by_field.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    row = {**self.event(1, 1, 1), field: value}
                    path = self.write_events([row])
                    with self.assertRaisesRegex(ValueError, field):
                        preprocess_assistments_2009(path, horizon=1)

    def test_horizon_must_be_an_explicit_positive_integer(self):
        path = self.write_events([self.event(1, 1, 1)])
        for horizon in (None, 0, -1, True, 1.5, "2"):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(ValueError, "(?i)horizon"):
                    preprocess_assistments_2009(path, horizon=horizon)

    def test_no_eligible_students_reports_a_useful_error(self):
        path = self.write_events([self.event(1, 1, 1)])
        with self.assertRaisesRegex(ValueError, "(?i)(student|horizon)"):
            preprocess_assistments_2009(path, horizon=2)

        path = self.write_events([self.event(1, 1, 1, original=0)])
        with self.assertRaisesRegex(ValueError, "(?i)(student|horizon)"):
            preprocess_assistments_2009(path, horizon=1)

    def test_csv_row_order_does_not_change_panel_or_student_order(self):
        rows = [
            self.event(10, 10, 1), self.event(2, 3, 0),
            self.event(10, 2, 0), self.event(2, 20, 1),
        ]
        first = preprocess_assistments_2009(
            self.write_events(rows, name="forward.csv"), horizon=2,
        )
        second = preprocess_assistments_2009(
            self.write_events(list(reversed(rows)), name="reverse.csv"), horizon=2,
        )

        self.assertEqual(first.student_ids, second.student_ids)
        np.testing.assert_array_equal(first.matrix, second.matrix)

    def test_audit_counts_retention_after_filtering_and_deduplication(self):
        duplicated = self.event(2, 2, 0)
        path = self.write_events([
            self.event(1, 1, 1), duplicated, duplicated.copy(),
            self.event(2, 3, 1), self.event(3, 4, 1),
            self.event(3, 5, 0), self.event(3, 6, 1),
            self.event(4, 7, 0, original=0),
        ])

        audit = audit_assistments_2009(path, horizons=(1, 2, 3, 4))

        self.assertEqual(audit["rows_read"], 8)
        self.assertEqual(audit["duplicate_rows_removed"], 1)
        self.assertEqual(audit["unique_events"], 7)
        self.assertEqual(audit["source_students"], 4)
        self.assertEqual(audit["eligible_events"], 6)
        self.assertEqual(audit["eligible_students"], 3)
        self.assertEqual(audit["students_without_eligible_events"], 1)
        self.assertEqual(audit["sequence_length_min"], 1)
        self.assertEqual(audit["sequence_length_max"], 3)
        self.assertAlmostEqual(audit["fraction_correct"], 4 / 6)
        by_horizon = {item["horizon"]: item for item in audit["retention"]}
        for horizon, retained in ((1, 3), (2, 2), (3, 1), (4, 0)):
            with self.subTest(horizon=horizon):
                self.assertEqual(by_horizon[horizon]["retained_students"], retained)
                self.assertEqual(by_horizon[horizon]["excluded_short_students"], 3 - retained)
                self.assertAlmostEqual(
                    by_horizon[horizon]["retained_fraction_of_eligible_students"],
                    retained / 3,
                )

    def test_audit_can_describe_no_eligible_original_events(self):
        path = self.write_events([self.event(1, 1, 0, original=0)])

        audit = audit_assistments_2009(path, horizons=(1, 2))

        self.assertEqual(audit["source_students"], 1)
        self.assertEqual(audit["eligible_students"], 0)
        self.assertEqual(audit["eligible_events"], 0)
        self.assertEqual([point["retained_students"] for point in audit["retention"]], [0, 0])

    def settings(self, path, **overrides):
        values = {
            name: value for name, value in vars(config).items()
            if not name.startswith("__")
        }
        values.update(
            DATASET_MODE="assistments_2009_2010_binary",
            DATASET_LOADER=None,
            ASSISTMENTS_PATH=path,
            ASSISTMENTS_ORIGINAL_ONLY=True,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_configured_adapter_uses_assistments_path_and_original_policy(self):
        path = self.write_events([
            self.event(1, 1, 0, original=0),
            self.event(1, 2, 1), self.event(1, 3, 0),
        ])
        for original_only, expected in ((True, [[1, 0]]), (False, [[0, 1]])):
            with self.subTest(original_only=original_only):
                loader = configured_dataset_loader(self.settings(
                    path, ASSISTMENTS_ORIGINAL_ONLY=original_only,
                    DATASET_PATH=self.directory / "unrelated.csv",
                ))
                self.assertEqual(loader.data_kind, "binary")
                self.assertIsNone(loader.alphabet)
                self.assertFalse(loader.supports_independent_draws)
                panel = load_with_dataset_loader(
                    loader, seed=123, horizon=2, max_users=None,
                )
                np.testing.assert_array_equal(panel, expected)

    def test_t_scaling_keeps_maximum_horizon_cohort_at_shorter_horizons(self):
        path = self.write_events([
            # This student would qualify at T=2, but must not enter the sweep.
            self.event(1, 1, 1), self.event(1, 2, 1),
            self.event(2, 3, 0), self.event(2, 4, 0), self.event(2, 5, 1),
            self.event(3, 6, 1), self.event(3, 7, 0), self.event(3, 8, 0),
        ])
        settings = self.settings(
            path, T_SCALING_T_VALUES=[2, 3], T_SCALING_K_VALUES=[1],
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
        self.assertEqual(observed[3].shape, (2, 3))
        self.assertEqual(set(map(tuple, observed[3])), {(0, 0, 1), (1, 0, 0)})
        np.testing.assert_array_equal(observed[2], observed[3][:, :2])
        self.assertEqual(len(result.trials), 2)
        self.assertTrue((result.trials["max_time_max_string_error"] == 0).all())
        metadata_paths = list(settings.T_SCALING_OUTPUT_DIR.rglob("*_t_scaling_config.json"))
        self.assertEqual(len(metadata_paths), 1)
        metadata = json.loads(metadata_paths[0].read_text(encoding="utf-8"))
        self.assertTrue(metadata["ASSISTMENTS_ORIGINAL_ONLY"])
        provenance = metadata["source_provenance"]
        self.assertEqual(provenance["source_sha256"], sha256(path.read_bytes()).hexdigest())
        self.assertTrue(provenance["preprocessing_version"])
        self.assertEqual(provenance["policy"]["privacy_unit"], "student")


if __name__ == "__main__":
    unittest.main()
