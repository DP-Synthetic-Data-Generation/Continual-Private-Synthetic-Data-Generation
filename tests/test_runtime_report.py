"""Runtime reports use actual executions and expose missing/failed runs."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from matplotlib.collections import PolyCollection

import runtime_report


class RuntimeReportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix="test_runtime_report_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def save(self, rows, *, scaling=True, metadata=None):
        run = self.root / "demo" / ("T_scaling" if scaling else "fixed") / "k=2_T=4_n=6"
        destination = run / "csv" / ("demo_t_scaling_tracking.csv" if scaling else "mechanism_tracking.csv")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if metadata:
            (run / "demo_t_scaling_config.json").write_text(json.dumps(metadata))
        return destination

    @staticmethod
    def row(**overrides):
        return {
            "trial": "0", "algorithm": "Bun et al. fixed-window mechanism", "mechanism": "bun",
            "succeeded": "True", "runtime_seconds": "2", "dataset_mode": "demo", "n": "6",
            "k": "2", "T": "4", "dataset": "0", **overrides,
        }

    def test_failed_missing_and_unlogged_executions_do_not_bias_mean(self):
        path = self.save([
            self.row(runtime_seconds="2"),
            self.row(trial="1", runtime_seconds="4"),
            self.row(trial="2", runtime_seconds="100", succeeded="False"),
            self.row(trial="3", runtime_seconds=""),
        ], metadata={
            "T_SCALING_N_TRIALS": 5, "dataset_count": 1, "T_SCALING_T_VALUES": [4, 6],
            "comparison_families": {"synthetic": ["bun-raw", "ours"]}, "RHO": 0.05, "BETA": 0.05,
        })
        rows, source = runtime_report.read_source(path)
        summary = runtime_report.summarize(rows, [source])
        item = next(row for row in summary if row["T"] == 4 and row["mode"] == "bun-raw")
        self.assertEqual(item["mean_seconds"], 3)
        self.assertAlmostEqual(item["std_seconds"], 2**0.5)
        self.assertEqual(item["timed_successful_executions"], 2)
        self.assertEqual(item["failed_executions"], 1)
        self.assertEqual(item["successful_executions_without_duration"], 1)
        self.assertEqual(item["unlogged_executions"], 1)
        self.assertEqual(source["missing_horizons"], [6])
        missing = [row for row in summary if row["T"] == 6 or row["mode"] == "ours"]
        self.assertEqual(len(missing), 3)
        self.assertTrue(all(row["mean_seconds"] is None for row in missing))
        self.assertTrue(all(row["unlogged_executions"] == 5 for row in missing))

    def test_estimator_views_share_one_execution_and_conflicts_fail(self):
        path = self.save([self.row(mechanism="bun-raw"), self.row(mechanism="bun-debiased")])
        rows, source = runtime_report.read_source(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(source["duplicate_estimator_views_removed"], 1)
        path = self.save([self.row(mechanism="bun-raw"), self.row(mechanism="bun-debiased", runtime_seconds="3")])
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            runtime_report.read_source(path)

    def test_modes_and_archives_stay_separate(self):
        path = self.save([
            self.row(), self.row(algorithm="Sparse private synopsis (ours)", mechanism="our-private-synopsis"),
        ])
        archive = path.parent / "previous_runs" / "old" / path.name
        archive.parent.mkdir(parents=True)
        archive.write_bytes(path.read_bytes())
        self.assertEqual(runtime_report.tracking_files(self.root), [path])
        rows, source = runtime_report.read_source(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(source["excluded_algorithms"], ["Sparse private synopsis (ours)"])
        self.assertEqual(rows[0]["algorithm"], "BGNZ-Bin")

    def test_multiple_datasets_are_executions_not_duplicate_trials(self):
        path = self.save([self.row(runtime_seconds="2"), self.row(dataset="1", runtime_seconds="6")],
                         metadata={"T_SCALING_N_TRIALS": 1, "dataset_count": 2})
        rows, source = runtime_report.read_source(path)
        summary = runtime_report.summarize(rows, [source])
        self.assertEqual(summary[0]["mean_seconds"], 4)
        self.assertEqual(summary[0]["timed_successful_executions"], 2)
        self.assertEqual(summary[0]["unlogged_executions"], 0)

    def test_k_sweep_table_keeps_configurations_and_dataset_wrapper(self):
        rows = [self.row(k="2"), self.row(k="3", runtime_seconds="9")]
        for row in rows:
            row.pop("dataset_mode")
            row["rho_per_mechanism_run"] = "0.05"
        path = self.save(rows, scaling=False)
        destination = self.root / "demo" / "multi_dataset" / "k=2,3_T=4_n=6" / "csv" / path.name
        destination.parent.mkdir(parents=True)
        path.replace(destination)
        records, source = runtime_report.read_source(destination)
        self.assertEqual({row["dataset_mode"] for row in records}, {"demo"})
        self.assertEqual({row["rho"] for row in records}, {"0.05"})
        summary = runtime_report.summarize(records, [source])
        runtime_report.write_fixed_table(summary, self.root)
        with (self.root / "fixed_runtime_table.csv").open() as handle:
            table = list(csv.DictReader(handle))
        self.assertEqual(len(table), 2)
        self.assertEqual({row["k"]: row["BGNZ-Bin"] for row in table}, {"2": "2.0", "3": "9.0"})

    def test_generate_report_preserves_sources_and_writes_provenance(self):
        path = self.save([self.row(), self.row(trial="1", runtime_seconds="4")])
        original = path.read_bytes()
        output = self.root / "report"
        with patch.object(runtime_report.plt.Figure, "savefig", lambda figure, name, **kwargs: Path(name).write_bytes(b"figure")):
            report = runtime_report.generate_report(self.root, output)
        self.assertEqual(report["plots"], 1)
        self.assertEqual(path.read_bytes(), original)
        sources = json.loads((output / "sources.json").read_text())
        self.assertEqual(sources["sources"][0]["source_file"], str(path))
        self.assertEqual(len(sources["sources"][0]["sha256"]), 64)
        self.assertTrue((output / "runtime_summary.csv").is_file())

    def test_violins_show_trial_durations_at_actual_horizons_and_leave_gaps(self):
        path = self.save([
            self.row(T="50", runtime_seconds="2"),
            self.row(T="50", trial="1", runtime_seconds="4"),
            self.row(T="50", mechanism="ours", runtime_seconds="1"),
            self.row(T="50", mechanism="ours", trial="1", runtime_seconds="3"),
            self.row(T="100", runtime_seconds="1000", succeeded="False"),
            self.row(T="100", trial="1", runtime_seconds=""),
            self.row(T="150", mechanism="ours", runtime_seconds="5"),
        ], metadata={"T_SCALING_T_VALUES": [50, 100, 150], "T_SCALING_N_TRIALS": 2})
        rows, source = runtime_report.read_source(path)
        summary = runtime_report.summarize(rows, [source])
        figure, axis = runtime_report.plt.subplots()
        self.addCleanup(runtime_report.plt.close, figure)
        runtime_report.draw_runtime_violin_axis(axis, rows, summary)
        bodies = [body for body in axis.collections if isinstance(body, PolyCollection)]
        self.assertEqual(len(bodies), 2)
        extents = []
        for body in bodies:
            vertices = body.get_paths()[0].vertices
            self.assertAlmostEqual((vertices[:, 0].min() + vertices[:, 0].max()) / 2, 50)
            extents.append((vertices[:, 1].min(), vertices[:, 1].max()))
        self.assertCountEqual(extents, [(1, 3), (2, 4)])
        np.testing.assert_allclose(axis.lines[0].get_xdata(), [50, 100, 150])
        np.testing.assert_allclose(axis.lines[0].get_ydata(), [2, np.nan, 5], equal_nan=True)
        np.testing.assert_allclose(axis.lines[1].get_ydata(), [3, np.nan, np.nan], equal_nan=True)
        self.assertEqual(axis.get_ylabel(), "Duration per trial (seconds)")
        self.assertEqual(axis.get_yscale(), "linear")

    def test_runtime_figure_has_only_saved_parameters_in_footer(self):
        path = self.save([self.row(), self.row(trial="1", runtime_seconds="4")], metadata={
            "T_SCALING_T_VALUES": [4, 6], "T_SCALING_N_TRIALS": 10,
            "RHO": 0.05, "BETA": 0.05, "resolved_alphabet": [0, 1, 2, 3],
        })
        rows, source = runtime_report.read_source(path)
        summary = runtime_report.summarize(rows, [source])
        captured = []
        with patch.object(runtime_report.plt.Figure, "savefig", lambda figure, *args, **kwargs: captured.append(figure)):
            runtime_report.plot_horizons(summary, rows, [source], self.root)
        figure = captured[0]
        self.assertEqual(len(figure.texts), 1)
        footer = figure.texts[0].get_text()
        for expected in ["k=2", "T values=4-6", "n=6", "trials=10", "rho=0.05", "beta=0.05", "d=4"]:
            self.assertIn(expected, footer)
        self.assertNotIn("Mean", footer)
        self.assertNotIn("successful", footer)
        self.assertNotIn("n=", figure.axes[0].get_title())


if __name__ == "__main__":
    unittest.main()
