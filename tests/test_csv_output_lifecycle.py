"""Regression checks for stale tables when a parameter directory is reused."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
import main


class CSVOutputLifecycleTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="csv_output_lifecycle_")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.csv = self.root / "csv"
        settings = patch.multiple(
            config, OUTPUT_ROOT=self.root, CSV_OUTPUT_DIR=self.csv,
            DATASET_MODE="demo", DATASET_LOADER=None,
            RUN_T_SCALING=False, EXPERIMENT_MODE="fixed_k", K=1,
            MULTI_DATASET_MODE=False, SAVE_CSV_RESULTS=True,
            EVALUATE_TRIAL_VARIABILITY=False,
            EVALUATE_TIME_VARIABILITY=False,
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.row = pd.DataFrame([{
            "algorithm": "Algorithm 1 (ours)", "mode": "ours",
            "trial": 0, "ell": 1, "k": 1,
            "max_time_max_string_error": 0.2,
        }])
        self.empty = pd.DataFrame()

    def write_fixed(self, *, length=True, times=None):
        main.csv_error_experiment_results(
            2, 3, self.row if length else self.empty,
            self.empty if times is None else times,
            self.row if length else self.empty,
            self.empty, self.row, self.row,
        )

    def test_time_only_rerun_removes_old_length_and_pattern_tables(self):
        with patch.object(config, "RHO", 0.1):
            self.write_fixed()
            main.csv_pattern_error_distribution(self.row, 2, 3)
        notes = self.csv / "notes.csv"
        notes.write_text("keep me\n")
        other_run = self.root / "another_run" / "error_by_length_trials.csv"
        other_run.parent.mkdir()
        other_run.write_text("other run\n")

        with patch.multiple(config, RHO=0.5, EVALUATE_TIME_VARIABILITY=True):
            self.write_fixed(length=False, times=self.row)

        self.assertEqual({file.name for file in self.csv.iterdir()}, {
            "notes.csv", "error_max_string_by_time_trials.csv",
            "mechanism_tracking.csv", "privacy_summary.csv",
        })
        for name in ("error_max_string_by_time_trials.csv", "mechanism_tracking.csv", "privacy_summary.csv"):
            self.assertEqual(pd.read_csv(self.csv / name).rho.tolist(), [0.5])
        self.assertEqual(notes.read_text(), "keep me\n")
        self.assertEqual(other_run.read_text(), "other run\n")

    def test_switching_between_fixed_and_single_point_sweep_replaces_tables(self):
        self.write_fixed()
        main.csv_pattern_error_distribution(self.row, 2, 3)
        result = main.KSweepResult(self.row, self.row, self.row, self.row)
        main.csv_k_sweep_results(result, 3, 2)
        self.assertEqual({file.name for file in self.csv.iterdir()}, {
            "error_by_k_trials.csv", "error_by_k_summary.csv",
            "mechanism_tracking.csv", "privacy_summary.csv",
        })
        self.write_fixed()
        self.assertEqual({file.name for file in self.csv.iterdir()}, {
            "error_by_length_trials.csv", "error_by_length_summary.csv",
            "mechanism_tracking.csv", "privacy_summary.csv",
        })

    def test_disabling_csv_exports_removes_previous_managed_tables(self):
        for mode in ("fixed_k", "k_sweep"):
            with self.subTest(mode=mode):
                self.write_fixed()
                with patch.object(config, "SAVE_CSV_RESULTS", False):
                    if mode == "fixed_k":
                        self.write_fixed()
                    else:
                        main.csv_k_sweep_results(
                            main.KSweepResult(self.row, self.row, self.row, self.row), 3, 2,
                        )
                self.assertFalse(self.csv.exists())

    def test_empty_pattern_export_removes_previous_distribution(self):
        self.write_fixed()
        main.csv_pattern_error_distribution(self.row, 2, 3)
        main.csv_pattern_error_distribution(self.empty, 2, 3)
        self.assertFalse((self.csv / "error_pattern_distribution.csv").exists())
        self.assertTrue((self.csv / "mechanism_tracking.csv").is_file())

    def test_starting_run_invalidates_old_tables_before_mechanism_failure(self):
        # Keep any output aliases changed by main() local to this test.
        aliases = {name: getattr(config, name) for name in (
            "DATASET_OUTPUT_DIR", "EVALUATION_OUTPUT_DIR", "OUTPUT_DIR",
            "DATASET_SNAPSHOT_OUTPUT_DIR", "DEMO_DATASET_OUTPUT_DIR",
            "PRIVATE_SYNOPSIS_OUTPUT_DIR", "PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
            "L1_DATASET_OUTPUT_DIR", "L1_EVALUATION_OUTPUT_DIR", "L1_OUTPUT_DIR",
            "L1_PRIVATE_SYNOPSIS_OUTPUT_DIR", "L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
        )}
        modes = main.ExperimentModes([1], [], {}, True, False)
        for mode in ("fixed_k", "k_sweep"):
            for save_csv in (True, False):
                with self.subTest(mode=mode, save_csv=save_csv):
                    csv = self.root / "demo" / "k=1_T=3_n=2" / "csv"
                    csv.mkdir(parents=True, exist_ok=True)
                    old = csv / "error_by_length_trials.csv"
                    old.write_text("old results\n")
                    notes = csv / "notes.csv"
                    notes.write_text("preserve\n")

                    def fail(*args, **kwargs):
                        self.assertFalse(old.exists())
                        self.assertEqual(notes.read_text(), "preserve\n")
                        raise RuntimeError("test mechanism failed")

                    with (
                        patch.multiple(config, **aliases, EXPERIMENT_MODE=mode, SAVE_CSV_RESULTS=save_csv),
                        patch.object(main, "validate_config"),
                        patch.object(main, "get_datasets", return_value=([np.zeros((2, 3), dtype=np.uint8)], 2, 3)),
                        patch.object(main, "get_experiment_modes", return_value=modes),
                        patch.object(main, "configured_k_sweep_values", return_value=(1,)),
                        patch.object(main, "save_dataset_snapshots"),
                        patch.object(main, "run_error_experiment", side_effect=fail),
                        patch.object(main, "run_k_sweep_experiment", side_effect=fail),
                        patch("builtins.print"),
                    ):
                        with self.assertRaisesRegex(RuntimeError, "test mechanism failed"):
                            main.main()


if __name__ == "__main__":
    unittest.main()
