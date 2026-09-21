"""Small contract checks for the independent horizon-scaling experiment."""

from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import config
from data_loader import DatasetLoaderSpec
import main
from output_paths import run_directory
import t_scaling


class TScalingTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = TemporaryDirectory(prefix="test_t_scaling_")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def settings(self, **overrides):
        values = {
            name: value
            for name, value in vars(config).items()
            if not name.startswith("__")
        }
        values.update(
            DATASET_MODE="demo",
            DATASET_LOADER=None,
            T_SCALING_T_VALUES=[3, 4],
            T_SCALING_K_VALUES=[2],
            T_SCALING_N_VALUES=[6],
            T_SCALING_N_TRIALS=2,
            T_SCALING_OUTPUT_DIR=self.output,
            T_SCALING_Y_SCALE="linear",
            RHO=10.0,
            RANDOM_SEED=37,
            MULTI_DATASET_MODE=False,
            PADDING_RULE="fixed",
            FIXED_PADDING_PER_BIN=20,
            private_synopsis_plot_options=[],
            synthetic_dataset_plot_options=["algorithm_1_ours"],
            SAVE_CSV_RESULTS=True,
            FIGURE_DPI=30,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    @staticmethod
    def loader(data, *, categorical=False, alphabet=None):
        return DatasetLoaderSpec(
            load=lambda *, seed, horizon: data.copy(),
            data_kind="categorical" if categorical else "binary",
            alphabet=alphabet,
        )

    @staticmethod
    def binary_result(data, k, rho, rng, true_counts=None, *, offset=0):
        del rho, rng
        if true_counts is None:
            true_counts = t_scaling.suffix_histograms(data, k)
        counts = {ell: values.copy() for ell, values in true_counts.items()}
        counts[k][k - 1 :] += offset
        return {
            "name": "Algorithm 1 (ours)",
            "counts": counts,
            "population_size": data.shape[0],
            "runtime_seconds": 0.0,
        }

    @contextmanager
    def no_render(self):
        with patch.object(
            t_scaling.plt.Figure, "savefig",
            lambda figure, filename, **kwargs: Path(filename).write_bytes(b"test figure"),
        ):
            yield

    def test_custom_grid_is_valid_and_invalid_settings_fail_early(self):
        t_scaling.validate_settings(self.settings())
        invalid = (
            {"T_SCALING_T_VALUES": []},
            {"T_SCALING_T_VALUES": [2.5]},
            {"T_SCALING_N_VALUES": [0]},
            {"T_SCALING_K_VALUES": [4]},
            {"T_SCALING_N_TRIALS": 0},
            {"T_SCALING_Y_SCALE": "loglog"},
        )
        for override in invalid:
            with self.subTest(override=override):
                with self.assertRaises(ValueError):
                    t_scaling.validate_settings(self.settings(**override))

    def test_grid_reruns_actual_horizons_on_nested_reproducible_panels(self):
        source = np.array(
            [[(row >> bit) & 1 for bit in range(5)] for row in range(8)],
            dtype=np.uint8,
        )
        settings = self.settings(
            DATASET_MODE="custom_binary",
            DATASET_LOADER=self.loader(source),
            T_SCALING_T_VALUES=[3, 5],
            T_SCALING_K_VALUES=[1, 2],
            T_SCALING_N_VALUES=[2, 4],
            # The sweep must not inherit the other experiments' limits.
            HORIZON=1,
            MAX_USERS=1,
            N_TRIALS=0,
        )
        observed = []

        def record(data, k, rho, rng, true_counts=None):
            observed.append((data.copy(), k, rho))
            return self.binary_result(data, k, rho, rng, true_counts)

        with (
            self.no_render(),
            patch.object(t_scaling, "run_algorithm_1", side_effect=record) as ours,
            patch.object(t_scaling, "run_algorithm_2") as bun,
            patch.object(t_scaling, "run_our_private_synopsis") as sparse,
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)
            first_panels = [data.copy() for data, _, _ in observed]
            observed.clear()
            repeated = t_scaling.run_t_scaling_experiment(settings)

        self.assertEqual(ours.call_count, 32)
        bun.assert_not_called()
        sparse.assert_not_called()
        self.assertEqual(len(result.trials), 16)
        self.assertEqual(len(result.summary), 8)
        self.assertTrue((result.trials["ell"] == result.trials["k"]).all())
        self.assertTrue((result.trials["max_time_max_string_error"] == 0).all())
        self.assertEqual(set(result.summary["T"]), {3, 5})
        self.assertEqual(set(result.summary["n"]), {2, 4})
        self.assertTrue(all(rho == settings.RHO for _, _, rho in observed))
        by_shape = {data.shape: data for data, _, _ in observed}
        np.testing.assert_array_equal(by_shape[(2, 3)], by_shape[(4, 5)][:2, :3])
        np.testing.assert_array_equal(by_shape[(4, 3)], by_shape[(4, 5)][:, :3])
        np.testing.assert_array_equal(by_shape[(2, 5)], by_shape[(4, 5)][:2])
        for first, (second, _, _) in zip(first_panels, observed):
            np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(
            result.trials["max_time_max_string_error"],
            repeated.trials["max_time_max_string_error"],
        )

    def test_only_full_window_max_time_error_and_original_n_normalization(self):
        settings = self.settings(
            DATASET_MODE="custom_binary",
            DATASET_LOADER=self.loader(np.zeros((4, 4), dtype=np.uint8)),
            T_SCALING_T_VALUES=[4],
            T_SCALING_N_VALUES=[4],
            T_SCALING_N_TRIALS=1,
            FIXED_PADDING_PER_BIN=3,
            RAW_BASELINE_ESTIMAND="paper-proportion",
            private_synopsis_plot_options=["bun_et_al_debiased"],
            synthetic_dataset_plot_options=[
                "bun_et_al_padding_included", "algorithm_1_ours"
            ],
        )

        def ours_result(data, k, rho, rng, true_counts=None):
            result = self.binary_result(data, k, rho, rng, true_counts)
            # Large errors in earlier releases and shorter queries must be ignored.
            result["counts"][1][:] += 100
            result["counts"][k][: k - 1] += 100
            result["counts"][k][k - 1 :, 0] -= [1, 3, 2]
            result["counts"][k][k - 1 :, 1] += [1, 3, 2]
            return result

        def bun_result(data, k, rho, n_pad, rng, true_counts=None):
            result = self.binary_result(
                data, k, rho, rng, true_counts, offset=n_pad
            )
            result["counts"][k][k - 1 :, 0] -= [1, 3, 2]
            result["counts"][k][k - 1 :, 1] += [1, 3, 2]
            result.update(
                padding_per_bin=n_pad,
                population_size=data.shape[0] + (1 << k) * n_pad,
                sigma_squared=(data.shape[1] - k + 1) / rho,
            )
            return result

        with (
            self.no_render(),
            patch.object(t_scaling, "run_algorithm_1", side_effect=ours_result),
            patch.object(t_scaling, "run_algorithm_2", side_effect=bun_result) as bun,
            patch.object(t_scaling, "run_our_private_synopsis") as sparse,
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        bun.assert_called_once()
        sparse.assert_not_called()
        errors = result.trials.set_index("mode")["max_time_max_string_error"]
        self.assertAlmostEqual(errors["ours"], 3 / 4)
        self.assertAlmostEqual(errors["bun-debiased"], 3 / 4)
        self.assertAlmostEqual(errors["bun-raw"], (3 + 3) / 4)
        l1_errors = result.trials.set_index("mode")["max_time_l1_error"]
        self.assertAlmostEqual(l1_errors["ours"], 6 / 4)
        self.assertAlmostEqual(l1_errors["bun-debiased"], 6 / 4)
        self.assertAlmostEqual(l1_errors["bun-raw"], 4 * 3 / 4)
        self.assertEqual(set(result.trials["ell"]), {2})
        self.assertFalse(any("average_time" in col for col in result.trials))
        self.assertFalse(any("average_time" in col for col in result.summary))

    def test_categorical_alphabet_stays_fixed_across_population_and_time_prefixes(self):
        source = np.array(
            [["a", "b", "a", "a"], ["b", "a", "b", "a"],
             ["a", "b", "b", "c"], ["b", "a", "a", "c"]],
            dtype=object,
        )
        settings = self.settings(
            DATASET_MODE="custom_categorical",
            DATASET_LOADER=self.loader(source, categorical=True),
            T_SCALING_T_VALUES=[2, 4],
            T_SCALING_K_VALUES=[1],
            T_SCALING_N_VALUES=[2, 4],
            T_SCALING_N_TRIALS=1,
        )
        alphabets = []

        def identity(data, alphabet, k, rho, *args, **kwargs):
            del k, rho, args, kwargs
            alphabets.append(tuple(alphabet))
            return {
                "name": "Categorical identity",
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        with (
            self.no_render(),
            patch.object(t_scaling, "run_categorical_algorithm", side_effect=identity),
            patch.object(t_scaling, "bun_blackbox_categorical", side_effect=identity),
            patch.object(t_scaling, "run_bun_direct_categorical", side_effect=identity),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        self.assertEqual(len(alphabets), 12)
        self.assertTrue(all(alphabet == alphabets[0] for alphabet in alphabets))
        self.assertEqual(set(alphabets[0]), {"a", "b", "c"})
        self.assertEqual(len(result.trials), 12)
        self.assertTrue((result.trials["max_time_max_string_error"] == 0).all())

    def test_insufficient_fixed_population_or_horizon_is_reported(self):
        for shape, message in [((2, 4), "users|population|n="),
                               ((8, 2), "horizon|time|columns")]:
            with self.subTest(shape=shape):
                settings = self.settings(
                    DATASET_MODE="custom_binary",
                    DATASET_LOADER=self.loader(np.zeros(shape, dtype=np.uint8)),
                )
                with (
                    patch.object(t_scaling, "run_algorithm_1") as mechanism,
                    self.assertRaisesRegex(ValueError, message),
                ):
                    t_scaling.run_t_scaling_experiment(settings)
                mechanism.assert_not_called()

    def test_multi_dataset_metric_averages_separate_dataset_maxima(self):
        draws = []

        def load(*, seed, horizon):
            del seed
            draws.append(len(draws))
            return np.full((4, horizon), draws[-1] % 2, dtype=np.uint8)

        settings = self.settings(
            DATASET_MODE="independent_panels",
            DATASET_LOADER=DatasetLoaderSpec(load, supports_independent_draws=True),
            T_SCALING_T_VALUES=[3],
            T_SCALING_N_VALUES=[4],
            MULTI_DATASET_MODE=True,
            N_DATASETS=2,
        )

        def result_for_panel(data, k, rho, rng, true_counts=None):
            result = self.binary_result(data, k, rho, rng, true_counts)
            value = int(data[0, 0])
            source_bin = (1 << k) - 1 if value else 0
            target_bin = 0 if value else (1 << k) - 1
            amount = 1 + 2 * value
            result["counts"][k][k - 1 :, source_bin] -= amount
            result["counts"][k][k - 1 :, target_bin] += amount
            return result

        with (
            self.no_render(),
            patch.object(t_scaling, "run_algorithm_1", side_effect=result_for_panel),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        self.assertEqual(len(draws), 2)
        self.assertEqual(len(result.dataset_trials), 4)
        self.assertEqual(len(result.trials), 2)
        np.testing.assert_allclose(result.trials["max_time_max_string_error"], 0.5)
        np.testing.assert_allclose(result.summary["mean_error"], 0.5)
        np.testing.assert_allclose(result.trials["max_time_l1_error"], 1.0)
        np.testing.assert_allclose(result.summary["mean_l1_error"], 1.0)

    def test_failed_bun_panel_excludes_the_whole_logical_trial(self):
        loader = DatasetLoaderSpec(
            lambda *, seed, horizon: np.zeros((4, horizon), dtype=np.uint8),
            supports_independent_draws=True,
        )
        settings = self.settings(
            DATASET_MODE="independent_panels",
            DATASET_LOADER=loader,
            T_SCALING_T_VALUES=[3],
            T_SCALING_N_VALUES=[4],
            T_SCALING_N_TRIALS=3,
            MULTI_DATASET_MODE=True,
            N_DATASETS=2,
            private_synopsis_plot_options=["bun_et_al_debiased"],
            synthetic_dataset_plot_options=["bun_et_al_padding_included"],
        )
        calls = []

        def bun_result(data, k, rho, n_pad, rng, true_counts=None):
            calls.append(len(calls))
            if len(calls) == 2:
                raise RuntimeError("negative padded count")
            result = self.binary_result(
                data, k, rho, rng, true_counts, offset=n_pad
            )
            result.update(
                padding_per_bin=n_pad,
                population_size=data.shape[0] + (1 << k) * n_pad,
            )
            return result

        with (
            self.no_render(),
            patch.object(t_scaling, "run_algorithm_2", side_effect=bun_result),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        self.assertEqual(len(calls), 6)
        self.assertEqual(len(result.trials), 6)
        self.assertEqual(len(result.dataset_trials), 12)
        failed = result.trials.loc[~result.trials.succeeded]
        self.assertEqual(len(failed), 2)
        self.assertTrue(failed["max_time_max_string_error"].isna().all())
        self.assertTrue(failed["max_time_l1_error"].isna().all())
        self.assertTrue(result.dataset_trials.loc[~result.dataset_trials.succeeded, "max_time_l1_error"].isna().all())
        self.assertTrue(failed["failure_reason"].str.contains("negative padded count").all())
        self.assertEqual((~result.tracking.succeeded).sum(), 1)
        self.assertTrue((result.summary.successful_trials == 2).all())
        self.assertTrue((result.summary.failed_trials == 1).all())
        self.assertTrue((result.summary.requested_trials == 3).all())
        errors = result.summary.set_index("mode")["mean_error"]
        self.assertEqual(errors["bun-raw"], 5.0)
        self.assertEqual(errors["bun-debiased"], 0.0)
        l1_errors = result.summary.set_index("mode")["mean_l1_error"]
        self.assertEqual(l1_errors["bun-raw"], 20.0)
        self.assertEqual(l1_errors["bun-debiased"], 0.0)

    def test_memory_failure_stops_sweep_and_preserves_completed_horizons(self):
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                settings = self.settings(
                    T_SCALING_T_VALUES=[3, 4, 5],
                    synthetic_dataset_plot_options=["bun_et_al_padding_included"],
                )
                calls = []

                def bun_result(data, k, rho, n_pad, rng, true_counts=None):
                    calls.append(data.shape[1])
                    if data.shape[1] == 4:
                        figure = (
                            run_directory(self.output, [2], [3, 4, 5], 6)
                            / "L_inf" / "demo_n6_k2_synthetic_error_vs_T.png"
                        )
                        # The prior horizon must already have a real PNG
                        # before this later horizon can fail.
                        self.assertTrue(figure.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
                        if wrapped:
                            try:
                                raise MemoryError("allocation failed")
                            except MemoryError as error:
                                raise RuntimeError("allocation failed") from error
                        raise MemoryError("allocation failed")
                    result = self.binary_result(
                        data, k, rho, rng, true_counts, offset=n_pad
                    )
                    result.update(
                        padding_per_bin=n_pad,
                        population_size=data.shape[0] + (1 << k) * n_pad,
                    )
                    return result

                expected = RuntimeError if wrapped else MemoryError
                with (
                    patch.object(t_scaling, "run_algorithm_2", side_effect=bun_result),
                    patch("builtins.print"),
                    self.assertRaisesRegex(expected, "allocation failed"),
                ):
                    t_scaling.run_t_scaling_experiment(settings)
                self.assertEqual(calls, [3, 3, 4])
                saved = t_scaling.pd.read_csv(
                    run_directory(self.output, settings.T_SCALING_K_VALUES, settings.T_SCALING_T_VALUES, 6)
                    / "csv" / "demo_t_scaling_summary.csv"
                )
                self.assertEqual(set(saved["T"]), {3})
                self.assertEqual(saved.successful_trials.tolist(), [2])
                self.assertEqual(saved.mean_l1_error.tolist(), [4 * 20 / 6])

    def test_binary_real_mechanisms_render_separate_linear_figures_and_save_results(self):
        sentinel = self.output / "existing_other_experiment.txt"
        sentinel.write_text("preserve me", encoding="utf-8")
        settings = self.settings(
            private_synopsis_plot_options=["bun_et_al_debiased"],
            synthetic_dataset_plot_options=[
                "algorithm_1_ours", "bun_et_al_padding_included"
            ],
        )
        original_settings = vars(settings).copy()
        original_config = vars(config).copy()
        figures = []
        original_savefig = t_scaling.plt.Figure.savefig

        def inspect_and_save(figure, *args, **kwargs):
            figures.append(figure)
            return original_savefig(figure, *args, **kwargs)

        with (
            patch.object(t_scaling.plt.Figure, "savefig", inspect_and_save),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)

        self.assertTrue(result.trials["succeeded"].all())
        self.assertEqual(len(result.trials), 12)
        self.assertEqual(set(result.trials["mode"]), {"ours", "bun-raw", "bun-debiased"})
        self.assertTrue(np.isfinite(result.summary["mean_error"]).all())
        self.assertTrue(figures)
        self.assertEqual(len(figures), 4)
        for index, figure in enumerate(figures):
            self.assertEqual(len(figure.axes), 1)
            axis = figure.axes[0]
            self.assertEqual(axis.get_xscale(), "linear")
            self.assertEqual(axis.get_yscale(), "linear")
            self.assertLessEqual(len(axis.lines), 2)
            self.assertEqual(axis.get_ylabel(), "Normalized error")
            self.assertIn("Error across horizons", axis.get_title())
            self.assertIn(r"\operatorname{avg}_{\mathrm{trials}}", axis.get_title())
            self.assertIn(r"\max_{s,\,|s|=k}", axis.get_title())
            self.assertEqual(len(axis.collections), 0)
            self.assertFalse(any("successful" in text.get_text() for text in axis.texts))
            self.assertFalse(any("ci95" in column for column in result.summary))
            for line in axis.lines:
                np.testing.assert_array_equal(line.get_xdata(), [3, 4][:index // 2 + 1])
        self.assertTrue(list(self.output.rglob("*.png")))
        self.assertTrue(list(self.output.rglob("*.csv")))
        metadata = json.loads(
            (run_directory(self.output, [2], [3, 4], 6) / "demo_t_scaling_config.json").read_text(encoding="utf-8")
        )
        self.assertEqual(metadata["RHO"], settings.RHO)
        self.assertEqual(metadata["RANDOM_SEED"], settings.RANDOM_SEED)
        self.assertEqual(metadata["T_SCALING_T_VALUES"], [3, 4])
        self.assertEqual(metadata["T_SCALING_N_TRIALS"], 2)
        self.assertEqual(metadata["metric_columns"]["L_1"], {
            "trials": "max_time_l1_error", "mean": "mean_l1_error", "std": "std_l1_error",
        })
        csv_output = run_directory(self.output, [2], [3, 4], 6) / "csv"
        saved_trials = t_scaling.pd.read_csv(csv_output / "demo_t_scaling_trials.csv")
        saved_summary = t_scaling.pd.read_csv(csv_output / "demo_t_scaling_summary.csv")
        saved_dataset_trials = t_scaling.pd.read_csv(csv_output / "demo_t_scaling_dataset_trials.csv")
        # Plot means and variability can be recovered using only saved trials.
        recovered = saved_trials.loc[saved_trials.succeeded].groupby(["n", "k", "T", "mode"])["max_time_l1_error"].agg(["mean", "std"])
        summary = saved_summary.set_index(["n", "k", "T", "mode"])
        np.testing.assert_allclose(summary.loc[recovered.index, "mean_l1_error"], recovered["mean"])
        np.testing.assert_allclose(summary.loc[recovered.index, "std_l1_error"], recovered["std"], atol=1e-14)
        np.testing.assert_allclose(saved_dataset_trials["max_time_l1_error"], result.dataset_trials["max_time_l1_error"])
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve me")
        self.assertEqual(vars(settings), original_settings)
        self.assertEqual(vars(config), original_config)

    def test_categorical_real_mechanisms_complete_tiny_run(self):
        settings = self.settings(
            DATASET_MODE="categorical_demo",
            CATEGORICAL_ALPHABET_SIZE=3,
            T_SCALING_T_VALUES=[2, 3],
            T_SCALING_K_VALUES=[1],
            T_SCALING_N_VALUES=[4],
            T_SCALING_N_TRIALS=1,
        )
        with self.no_render(), patch("builtins.print"):
            result = t_scaling.run_t_scaling_experiment(settings)
        self.assertEqual(len(result.trials), 6)
        self.assertEqual(result.trials["mode"].nunique(), 3)
        self.assertTrue(result.trials["succeeded"].all())
        self.assertTrue(np.isfinite(result.summary["mean_error"]).all())


class TScalingDispatchTests(unittest.TestCase):
    def test_opt_in_switch_overrides_old_mode_and_off_restores_it(self):
        for existing_mode in ("fixed_k", "k_sweep"):
            with self.subTest(mode=existing_mode):
                with (
                    patch.object(config, "EXPERIMENT_MODE", existing_mode),
                    patch.object(config, "RUN_T_SCALING", True),
                ):
                    self.assertEqual(main.configured_experiment_mode(), "t_scaling")
                with (
                    patch.object(config, "EXPERIMENT_MODE", existing_mode),
                    patch.object(config, "RUN_T_SCALING", False),
                ):
                    self.assertEqual(main.configured_experiment_mode(), existing_mode)

    def test_explicit_mode_is_supported_and_switch_requires_a_boolean(self):
        with (
            patch.object(config, "EXPERIMENT_MODE", " t_scaling "),
            patch.object(config, "RUN_T_SCALING", False),
        ):
            self.assertEqual(main.configured_experiment_mode(), "t_scaling")
        with patch.object(config, "RUN_T_SCALING", "False"):
            with self.assertRaisesRegex(ValueError, "RUN_T_SCALING"):
                main.configured_experiment_mode()

    def test_t_scaling_dispatch_does_not_load_or_clear_legacy_outputs(self):
        with (
            patch.object(config, "RUN_T_SCALING", True),
            patch.object(t_scaling, "validate_settings") as validate,
            patch.object(t_scaling, "run_t_scaling_experiment") as run,
            patch.object(main, "get_datasets") as load_legacy,
            patch.object(main, "clear_error_figure_outputs") as clear_legacy,
            patch.object(main, "save_dataset_snapshots") as save_legacy,
            patch.object(main, "run_error_experiment") as fixed,
            patch.object(main, "run_k_sweep_experiment") as k_sweep,
            patch("builtins.print"),
        ):
            main.main()
        validate.assert_called_once_with(config)
        run.assert_called_once_with(config)
        load_legacy.assert_not_called()
        clear_legacy.assert_not_called()
        save_legacy.assert_not_called()
        fixed.assert_not_called()
        k_sweep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
