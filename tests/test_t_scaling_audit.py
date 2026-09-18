"""Regression checks for run isolation, checkpointing, and dataset provenance."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
from data_loader import DatasetLoaderSpec
from output_paths import run_directory
import t_scaling


class TScalingArtifactAuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="t_scaling_artifact_audit_")
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        rendering = patch.object(
            t_scaling.plt.Figure, "savefig",
            lambda figure, filename, **kwargs: Path(filename).write_bytes(b"test figure"),
        )
        rendering.start()
        self.addCleanup(rendering.stop)
        printing = patch("builtins.print")
        printing.start()
        self.addCleanup(printing.stop)

    def settings(self, **overrides):
        settings = dict(vars(config))
        settings.update(
            DATASET_MODE="demo", DATASET_LOADER=None,
            T_SCALING_T_VALUES=[2, 3], T_SCALING_K_VALUES=[1],
            T_SCALING_N_VALUES=[4], T_SCALING_N_TRIALS=1,
            T_SCALING_Y_SCALE="linear", T_SCALING_OUTPUT_DIR=self.output,
            MULTI_DATASET_MODE=False, RHO=10.0, RANDOM_SEED=64,
            private_synopsis_plot_options=[],
            synthetic_dataset_plot_options=["algorithm_1_ours"],
            SAVE_CSV_RESULTS=True,
        )
        settings.update(overrides)
        return SimpleNamespace(**settings)

    def run_root(self, *, k=1, horizons=(2, 3), n=4):
        return run_directory(self.output, [k], horizons, n)

    def test_failed_rerun_keeps_previous_metadata_with_its_results(self):
        t_scaling.run_t_scaling_experiment(self.settings())
        root = self.run_root()
        old_config = root / "demo_t_scaling_config.json"
        old_summary = root / "csv" / "demo_t_scaling_summary.csv"
        old_figure = root / "L_inf" / "demo_n4_k1_synthetic_error_vs_T.png"
        old_data = root / "datasets" / "dataset_1.csv"
        originals = {path.relative_to(root): path.read_bytes() for path in (old_config, old_summary, old_figure, old_data)}
        unrelated = (root / "csv" / "notes.csv", root / "L_inf" / "notes.png", root / "notes.txt")
        for path in unrelated:
            path.write_text("preserve", encoding="utf-8")

        with patch.object(t_scaling, "run_algorithm_1", side_effect=MemoryError("test allocation failure")):
            with self.assertRaises(MemoryError):
                t_scaling.run_t_scaling_experiment(self.settings(RHO=20.0))

        archives = list((root / "previous_runs").iterdir())
        self.assertEqual(len(archives), 1)
        for relative, content in originals.items():
            self.assertEqual((archives[0] / relative).read_bytes(), content)
        self.assertFalse(old_summary.exists())
        self.assertFalse(old_figure.exists())
        self.assertEqual(json.loads(old_config.read_text())["RHO"], 20.0)
        for path in unrelated:
            self.assertEqual(path.read_text(), "preserve")

    def test_different_parameter_runs_preserve_existing_results(self):
        first = self.settings(
            T_SCALING_K_VALUES=[1, 2],
            private_synopsis_plot_options=["algorithm_1_ours"],
        )
        t_scaling.run_t_scaling_experiment(first)
        old_files = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        self.assertEqual(len(list(self.output.rglob("*.png"))), 4)

        result = t_scaling.run_t_scaling_experiment(self.settings(T_SCALING_T_VALUES=[2], T_SCALING_N_VALUES=[2]))
        for path, content in old_files.items():
            self.assertEqual(path.read_bytes(), content)
        current = self.run_root(horizons=[2], n=2)
        self.assertEqual({p.name for p in current.rglob("*.png")}, {"demo_n2_k1_synthetic_error_vs_T.png"})
        self.assertFalse(list(self.output.rglob("previous_runs")))
        self.assertFalse((current / "L_inf_private_synopsis").exists())
        self.assertFalse((current / "L_1").exists())
        self.assertEqual(set(result.summary["n"]), {2})
        self.assertEqual(set(result.summary["T"]), {2})

    def test_disabling_synopsis_removes_only_empty_current_managed_folder(self):
        t_scaling.run_t_scaling_experiment(self.settings(private_synopsis_plot_options=["algorithm_1_ours"]))
        root = self.run_root()
        self.assertTrue((root / "L_inf_private_synopsis").is_dir())
        t_scaling.run_t_scaling_experiment(self.settings())
        self.assertFalse((root / "L_inf_private_synopsis").exists())
        self.assertEqual(len(list((root / "previous_runs").rglob("*private_synopsis*.png"))), 1)
        self.assertTrue((root / "L_inf").is_dir())

    def test_invalid_input_does_not_move_existing_results(self):
        t_scaling.run_t_scaling_experiment(self.settings())
        before = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        source = DatasetLoaderSpec(load=lambda *, seed, horizon: np.zeros((2, 3), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "requests n=4"):
            t_scaling.run_t_scaling_experiment(self.settings(DATASET_LOADER=source))
        after = {path: path.read_bytes() for path in self.output.rglob("*") if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(list(self.output.rglob("previous_runs")))

    def test_each_parameter_folder_has_only_its_tables_and_nested_snapshot(self):
        settings = self.settings(T_SCALING_N_VALUES=[2, 4], T_SCALING_K_VALUES=[1, 2])
        result = t_scaling.run_t_scaling_experiment(settings)
        snapshots = {}
        for n in (2, 4):
            for k in (1, 2):
                root = self.run_root(n=n, k=k)
                for suffix in ("trials", "summary", "tracking", "dataset_trials"):
                    frame = pd.read_csv(root / "csv" / f"demo_t_scaling_{suffix}.csv")
                    self.assertEqual(set(frame.n), {n})
                    self.assertEqual(set(frame.k), {k})
                    self.assertEqual(set(frame["T"]), {2, 3})
                snapshot = pd.read_csv(root / "datasets" / "dataset_1.csv").to_numpy()
                self.assertEqual(snapshot.shape, (n, 3))
                snapshots[n, k] = snapshot
        np.testing.assert_array_equal(snapshots[2, 1], snapshots[4, 1][:2])
        np.testing.assert_array_equal(snapshots[4, 1], snapshots[4, 2])
        self.assertEqual(len(result.summary), 8)

    def test_metadata_records_source_selection_and_effective_panel_size(self):
        settings = self.settings(
            LONDON_SMARTMETER_DATA_DIR=Path("/example/source"),
            LONDON_SMARTMETER_FILE_PATTERN="partition_*.csv",
            LONDON_SMARTMETER_CALIBRATION_START="2012-01-01",
            LONDON_SMARTMETER_EVALUATION_START="2013-06-01",
            LONDON_SMARTMETER_TARIFF="Std", HORIZON=999, DEMO_N_USERS=999,
        )
        t_scaling.run_t_scaling_experiment(settings)
        metadata = json.loads((self.run_root() / "demo_t_scaling_config.json").read_text())
        for name in vars(settings):
            if name.startswith("LONDON_SMARTMETER_"):
                expected = getattr(settings, name)
                self.assertEqual(metadata[name], str(expected) if isinstance(expected, Path) else expected)
        self.assertEqual(metadata["master_horizon"], 3)
        self.assertEqual(metadata["master_population"], 4)
        self.assertEqual(metadata["dataset_count"], 1)
        self.assertNotIn("confidence_interval", metadata)
        self.assertEqual(settings.HORIZON, 999)
        self.assertEqual(settings.DEMO_N_USERS, 999)

    def test_interrupted_sweep_keeps_figures_even_when_csv_output_is_disabled(self):
        for dataset_mode in ("demo", "categorical_demo"):
            with self.subTest(dataset_mode=dataset_mode):
                settings = self.settings(
                    DATASET_MODE=dataset_mode,
                    CATEGORICAL_ALPHABET_SIZE=3,
                    SAVE_CSV_RESULTS=False,
                )
                categorical = dataset_mode == "categorical_demo"
                family = "categorical" if categorical else "synthetic"
                destination = (
                    self.run_root() / "L_inf"
                    / f"{dataset_mode}_n4_k1_{family}_error_vs_T.png"
                )
                point_rows = t_scaling._point_rows

                def interrupt_next_horizon(*args, **kwargs):
                    if args[5] == 3:
                        self.assertEqual(destination.read_bytes(), b"test figure")
                        raise KeyboardInterrupt("stop after first checkpoint")
                    return point_rows(*args, **kwargs)

                with patch.object(t_scaling, "_point_rows", side_effect=interrupt_next_horizon):
                    with self.assertRaises(KeyboardInterrupt):
                        t_scaling.run_t_scaling_experiment(settings)
                self.assertEqual(destination.read_bytes(), b"test figure")
                self.assertFalse((self.run_root() / "csv").exists())

    def test_failed_image_update_preserves_previous_png(self):
        settings = self.settings()
        result = t_scaling.run_t_scaling_experiment(settings)
        root = self.run_root()
        destination = root / "L_inf" / "demo_n4_k1_synthetic_error_vs_T.png"
        previous = destination.read_bytes()

        def interrupted_write(figure, filename, **kwargs):
            Path(filename).write_bytes(b"incomplete image")
            raise OSError("interrupted image write")

        with patch.object(t_scaling.plt.Figure, "savefig", interrupted_write):
            with self.assertRaisesRegex(OSError, "interrupted image write"):
                t_scaling._plot_pair(
                    result, settings, root, "demo", 4, 1, {"synthetic": ("ours",)},
                )
        self.assertEqual(destination.read_bytes(), previous)
        self.assertFalse(list(root.rglob("*.png.tmp")))


if __name__ == "__main__":
    unittest.main()
