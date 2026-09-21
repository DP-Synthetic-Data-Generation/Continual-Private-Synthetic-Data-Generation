"""L1 plot data survive CSV export without rerunning the mechanisms."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
import main
from categorical_algorithms import categorical_suffix_histograms
from metrics import evaluate_categorical_error_metrics, evaluate_error_metrics


class L1CSVExportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="l1_csv_exports_")
        self.addCleanup(temporary.cleanup)
        self.csv = Path(temporary.name) / "csv"
        settings = patch.multiple(
            config, CSV_OUTPUT_DIR=self.csv, DATASET_MODE="demo",
            DATASET_LOADER=None, RUN_T_SCALING=False,
            EXPERIMENT_MODE="fixed_k", K=1, N_TRIALS=2,
            MULTI_DATASET_MODE=False, SAVE_CSV_RESULTS=True,
            RHO=0.1, BETA=0.05, EVALUATE_AVERAGE_TRIALS_REST_MAX=True,
            EVALUATE_TRIAL_VARIABILITY=False, EVALUATE_TIME_VARIABILITY=True,
        )
        settings.start()
        self.addCleanup(settings.stop)
        self.modes = main.ExperimentModes(
            ell_values=[1], time_variability_ell_values=[1],
            enabled_definitions={main.AVERAGE_TRIALS_REST_MAX: True},
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        )

    def evaluated_result(self, *, categorical=False):
        length, times, l1_length, l1_times = [], [], [], []
        for trial in range(2):
            if categorical:
                alphabet = (0, 1, 2)
                source = np.array([[0, 0], [0, 0], [1, 1], [2, 2]])
                synthetic = (
                    np.array([[0, 1], [1, 1], [1, 2], [2, 2]])
                    if trial == 0 else source.copy()
                )
                evaluated = evaluate_categorical_error_metrics(
                    {"synthetic_data": synthetic, "alphabet": alphabet,
                     "population_size": 4, "mechanism": "categorical"},
                    categorical_suffix_histograms(source, alphabet, 1),
                    4, 1, [1], trial, mode="categorical", time_ell_values=[1],
                    compute_max_time_max_string=True,
                    compute_average_time_max_string=True,
                )
            else:
                truth = {1: np.array([[2, 2], [2, 2]])}
                released = {1: np.array([[4, 0], [3, 1]])} if trial == 0 else truth
                evaluated = evaluate_error_metrics(
                    {"counts": released}, truth, 4, 1, [1], trial,
                    mode="ours", time_ell_values=[1],
                    compute_max_time_max_string=True,
                    compute_average_time_max_string=True,
                )
            for destination, rows in (
                (length, evaluated.by_length), (times, evaluated.by_time),
                (l1_length, evaluated.l1_by_length),
                (l1_times, evaluated.l1_by_time),
            ):
                destination.extend({**row, "dataset": 0} for row in rows)
        return main._assemble_error_experiment_result(
            length, times, [], dataset_l1_length_rows=l1_length,
            dataset_l1_time_rows=l1_times, dataset_count=1, n_users=4,
            modes=self.modes, privacy=pd.DataFrame(),
        )

    def present(self, result):
        # Keep the real presenter/export path, omitting only rendering/printing.
        with (
            patch.object(main, "pairwise_comparison_frames", return_value=[]),
            patch.object(main, "plot_time_variability_outputs"),
            patch.object(main, "_present_fixed_l1_error_plots"),
            patch.object(main, "print_error_experiment_results"),
        ):
            main._present_fixed_error_experiment_result(
                result, self.modes, k=1, horizon=2, n_users=4,
            )

    def test_binary_and_categorical_presenters_export_recoverable_l1_data(self):
        for categorical in (False, True):
            with (
                self.subTest(categorical=categorical),
                patch.multiple(
                    config,
                    DATASET_MODE="categorical_demo" if categorical else "demo",
                    CATEGORICAL_ALPHABET=(0, 1, 2),
                    CATEGORICAL_ALPHABET_SIZE=3,
                ),
            ):
                result = self.evaluated_result(categorical=categorical)
                self.present(result)
                trials = pd.read_csv(self.csv / "error_l1_by_length_trials.csv")
                times = pd.read_csv(self.csv / "error_l1_by_time_trials.csv")
                summary = pd.read_csv(self.csv / "error_l1_by_length_summary.csv")
                linf = pd.read_csv(self.csv / "error_by_length_trials.csv")
                np.testing.assert_allclose(trials.max_time_l1_error, [1.0, 0.0])
                np.testing.assert_allclose(trials.average_time_l1_error, [0.75, 0.0])
                np.testing.assert_allclose(linf.max_time_max_string_error, [0.5, 0.0])
                expected_times = [0.5, 1.0, 0.0, 0.0] if categorical else [1.0, 0.5, 0.0, 0.0]
                np.testing.assert_allclose(times.l1_error, expected_times)
                self.assertEqual(times.time.tolist(), [1, 2, 1, 2])
                self.assertEqual(summary.definition.tolist(), [main.AVERAGE_TRIALS_REST_L1])
                self.assertEqual(summary.successful_trials.tolist(), [2])
                np.testing.assert_allclose(summary.normalized_error, [0.5])
                np.testing.assert_allclose(summary.n_scaled_error, [2.0])
                # Both maximum-time and average-time distributions can be
                # reconstructed from the exported per-release observations.
                recovered = times.groupby("trial").l1_error.agg(["max", "mean"])
                np.testing.assert_allclose(recovered["max"], trials.max_time_l1_error)
                np.testing.assert_allclose(recovered["mean"], trials.average_time_l1_error)
                for frame in (trials, times, summary):
                    for name, expected in {
                        "k_config": 1, "T": 2, "n": 4, "rho": 0.1,
                        "beta": 0.05, "datasets_per_trial": 1,
                        "multi_dataset_mode": False,
                        "data_kind": "categorical" if categorical else "binary",
                    }.items():
                        self.assertTrue((frame[name] == expected).all(), name)
                    self.assertTrue(frame.estimator.str.len().gt(0).all())
                    if categorical:
                        self.assertTrue((frame.alphabet_size == 3).all())
                        self.assertTrue((frame.bits_per_category == 2).all())

    def test_k_sweep_exports_each_points_l1_values_and_parameters(self):
        def deterministic_release(data, k, rho, rng, true_counts=None):
            counts = {ell: values.copy() for ell, values in true_counts.items()}
            counts[k][k - 1:, 0] -= k
            counts[k][k - 1:, 1] += k
            return {"name": "Algorithm 1 (ours)", "counts": counts,
                    "population_size": len(data), "runtime_seconds": 0.0}

        with (
            patch.object(main, "selected_k_sweep_modes", return_value=("ours",)),
            patch.object(main, "run_algorithm_1", side_effect=deterministic_release) as run,
            patch.object(main, "pairwise_comparison_frames", return_value=[]),
            patch("builtins.print"),
        ):
            main.run_k_sweep_experiment(
                [np.zeros((4, 3), dtype=np.uint8)], 4, 3, k_values=(1, 2),
            )
        self.assertEqual(run.call_count, 4)
        trials = pd.read_csv(self.csv / "error_l1_by_k_trials.csv")
        summary = pd.read_csv(self.csv / "error_l1_by_k_summary.csv")
        np.testing.assert_allclose(trials.max_time_l1_error, [0.5, 0.5, 1.0, 1.0])
        np.testing.assert_allclose(summary.normalized_error, [0.5, 1.0])
        self.assertEqual(trials.k.tolist(), [1, 1, 2, 2])
        self.assertEqual(summary.k.tolist(), [1, 2])
        for frame in (trials, summary):
            self.assertTrue((frame.ell == frame.k).all())
            self.assertTrue((frame["T"] == 3).all())
            self.assertTrue((frame.n == 4).all())
            self.assertTrue((frame.rho_per_mechanism_run == 0.1).all())
            self.assertTrue((frame.datasets_per_trial == 1).all())
            self.assertNotIn("k_config", frame)
        self.assertFalse((self.csv / "error_l1_by_length_trials.csv").exists())

    def test_empty_fixed_rerun_removes_stale_l1_tables_and_preserves_custom_files(self):
        self.present(self.evaluated_result())
        # A reused directory might contain tables from either experiment mode.
        for name in ("error_l1_by_k_trials.csv", "error_l1_by_k_summary.csv"):
            (self.csv / name).write_text("old sweep\n", encoding="utf-8")
        notes = self.csv / "notes.csv"
        notes.write_text("keep me\n", encoding="utf-8")
        empty = pd.DataFrame()
        main.csv_error_experiment_results(4, 2, empty, empty, empty, empty, empty, empty)
        self.assertFalse(list(self.csv.glob("error_l1_*.csv")))
        self.assertEqual(notes.read_text(), "keep me\n")

    def test_disabled_fixed_or_sweep_exports_remove_stale_l1_tables_only(self):
        for sweep in (False, True):
            with self.subTest(sweep=sweep):
                self.present(self.evaluated_result())
                for name in ("error_l1_by_k_trials.csv", "error_l1_by_k_summary.csv"):
                    (self.csv / name).write_text("old sweep\n", encoding="utf-8")
                notes = self.csv / "notes.csv"
                notes.write_text("keep me\n", encoding="utf-8")
                empty = pd.DataFrame()
                with patch.object(config, "SAVE_CSV_RESULTS", False):
                    if sweep:
                        main.csv_k_sweep_results(main.KSweepResult(empty, empty, empty, empty), 2, 4)
                    else:
                        main.csv_error_experiment_results(4, 2, empty, empty, empty, empty, empty, empty)
                self.assertEqual({path.name for path in self.csv.iterdir()}, {"notes.csv"})
                self.assertEqual(notes.read_text(), "keep me\n")


if __name__ == "__main__":
    unittest.main()
