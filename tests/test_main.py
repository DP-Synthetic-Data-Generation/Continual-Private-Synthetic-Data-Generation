import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import config
import main


class OutputConfigurationTests(unittest.TestCase):
    def test_output_directory_is_scoped_by_dataset_mode(self) -> None:
        self.assertEqual(
            config.DATASET_OUTPUT_DIR,
            config.OUTPUT_ROOT / config.DATASET_MODE.strip().lower(),
        )
        expected_output = (
            config.DATASET_OUTPUT_DIR / "multi_dataset"
            if config.MULTI_DATASET_MODE
            else config.DATASET_OUTPUT_DIR
        )
        self.assertEqual(config.OUTPUT_DIR, expected_output)
        self.assertEqual(
            config.CSV_OUTPUT_DIR,
            config.OUTPUT_DIR / "csv",
        )
        self.assertEqual(
            config.DEMO_DATASET_OUTPUT_DIR,
            config.DATASET_OUTPUT_DIR / "datasets",
        )
        self.assertEqual(
            config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
            config.OUTPUT_DIR / "private_synopsis",
        )
        self.assertEqual(
            config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
            config.OUTPUT_DIR / "private_synthetic_data",
        )

    def test_comparison_figures_use_separate_output_directories(self) -> None:
        synopsis, synthetic_data = main.pairwise_comparisons()

        self.assertEqual(
            main.comparison_output_dir(synopsis),
            config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
        )
        self.assertEqual(
            main.comparison_output_dir(synthetic_data),
            config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
        )

    def test_algorithm_colors_are_stable_across_figures(self) -> None:
        self.assertEqual(
            main.algorithm_color("Algorithm 1 (ours)"),
            "tab:orange",
        )
        self.assertEqual(
            main.algorithm_color(
                "Bun fixed-window private synopsis (potentially negative)"
            ),
            "tab:blue",
        )
        self.assertEqual(
            main.algorithm_color(
                "Bun fixed-window private synthetic dataset "
                "(padding included)"
            ),
            "tab:cyan",
        )
        self.assertEqual(
            main.algorithm_color("Sparse private synopsis (ours)"),
            "tab:green",
        )
        self.assertFalse(main.uses_raw_error_axis("bun-raw"))
        self.assertTrue(
            main.uses_raw_error_axis("bun-raw-proportion")
        )
        self.assertFalse(main.uses_raw_error_axis("bun-debiased"))
        self.assertEqual(
            main.raw_error_axis_label("bun-raw"),
            "normalized error (padding included)",
        )
        self.assertEqual(
            main.raw_error_axis_label("bun-raw-proportion"),
            "raw proportion error",
        )

    def test_figure_footer_includes_number_of_trials(self) -> None:
        with patch.object(main.config, "N_TRIALS", 17):
            footer = main.parameter_text(k=4, horizon=12, n_users=2000)

        self.assertIn("k=4", footer)
        self.assertIn("T=12", footer)
        self.assertIn("n=2000", footer)
        self.assertIn("trials=17", footer)

    def test_multi_dataset_footer_and_csv_metadata_are_explicit(self) -> None:
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "N_DATASETS", 3),
        ):
            footer = main.parameter_text(k=4, horizon=12, n_users=2000)
            frame = main.add_parameters(
                main.pd.DataFrame({"value": [1.0]}),
                k=4,
                horizon=12,
                n_users=2000,
            )

        self.assertIn("datasets/trial=3", footer)
        self.assertTrue(frame.iloc[0]["multi_dataset_mode"])
        self.assertEqual(frame.iloc[0]["datasets_per_trial"], 3)

    def test_each_comparison_has_an_independent_scale_setting(self) -> None:
        positive = main.np.array([0.1, 0.2])
        includes_zero = main.np.array([0.0, 0.2])

        with (
            patch.object(
                main.config,
                "PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE",
                False,
            ),
            patch.object(
                main.config,
                "PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE",
                True,
            ),
        ):
            synopsis, synthetic_data = main.pairwise_comparisons()

        self.assertEqual(
            main.comparison_axis_scale(positive, synopsis), "linear"
        )
        self.assertEqual(
            main.comparison_axis_scale(positive, synthetic_data), "log"
        )
        self.assertEqual(
            main.comparison_axis_scale(includes_zero, synthetic_data),
            "symlog",
        )
        self.assertEqual(main.axis_scale_note("linear"), "")
        self.assertEqual(main.axis_scale_note("log"), " (log scale)")

    def test_scale_settings_can_be_reversed_independently(self) -> None:
        with (
            patch.object(
                main.config,
                "PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE",
                True,
            ),
            patch.object(
                main.config,
                "PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE",
                False,
            ),
        ):
            synopsis, synthetic_data = main.pairwise_comparisons()

        self.assertTrue(synopsis.use_log_scale)
        self.assertFalse(synthetic_data.use_log_scale)

    def test_every_metric_is_split_into_two_pairwise_comparisons(self) -> None:
        frame = main.pd.DataFrame(
            {
                "mode": ["ours", "bun-debiased", "bun-raw"],
                "value": [1.0, 2.0, 3.0],
            }
        )
        with (
            patch.object(
                main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours", "bun_et_al_debiased"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["algorithm_1_ours", "bun_et_al_padding_included"],
            ),
        ):
            pairs = main.pairwise_comparison_frames(frame)

        self.assertEqual(
            [comparison.key for comparison, _ in pairs],
            [
                "ours_vs_private_synopsis",
                "ours_vs_private_synthetic_data",
            ],
        )
        self.assertEqual(
            [set(pair["mode"]) for _, pair in pairs],
            [
                {"ours", "bun-debiased"},
                {"ours", "bun-raw"},
            ],
        )
        self.assertEqual(
            main.comparison_filename("metric.png", pairs[0][0]),
            "metric_ours_vs_private_synopsis.png",
        )

    def test_plot_options_select_three_synopsis_algorithms_in_order(self) -> None:
        frame = main.pd.DataFrame(
            {
                "mode": [
                    "ours",
                    "bun-debiased",
                    "our-private-synopsis",
                    "bun-raw",
                ],
                "ell": [2, 2, 2, 2],
                "value": [1.0, 2.0, 3.0, 4.0],
            }
        )
        with (
            patch.object(main.config, "K", 3),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                [
                    "bun_et_al_debiased",
                    "algorithm_1_ours",
                    "our_private_synopsis",
                ],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["bun_et_al_padding_included"],
            ),
            patch.object(
                main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"
            ),
        ):
            synopsis, synthetic = main.pairwise_comparison_frames(frame)

        self.assertEqual(
            list(synopsis[1]["mode"]),
            ["bun-debiased", "ours", "our-private-synopsis"],
        )
        self.assertEqual(list(synthetic[1]["mode"]), ["bun-raw"])

    def test_synopsis_comparison_keeps_each_mechanisms_available_lengths(
        self,
    ) -> None:
        all_lengths = list(range(1, 17))
        processed_lengths = [1, 2, 4, 8, 16]
        frame = main.pd.DataFrame(
            [
                {"mode": mode, "ell": ell, "value": float(ell)}
                for mode in ("bun-debiased", "ours")
                for ell in all_lengths
            ]
            + [
                {
                    "mode": "our-private-synopsis",
                    "ell": ell,
                    "value": float(ell),
                }
                for ell in processed_lengths
            ]
        )
        with (
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                [
                    "bun_et_al_debiased",
                    "algorithm_1_ours",
                    "our_private_synopsis",
                ],
            ),
            patch.object(main.config, "synthetic_dataset_plot_options", []),
        ):
            [(comparison, selected)] = main.pairwise_comparison_frames(frame)

        self.assertEqual(comparison.key, "ours_vs_private_synopsis")
        for mode in ("bun-debiased", "ours"):
            self.assertEqual(
                list(selected.loc[selected["mode"] == mode, "ell"]),
                all_lengths,
            )
        self.assertEqual(
            list(
                selected.loc[
                    selected["mode"] == "our-private-synopsis", "ell"
                ]
            ),
            processed_lengths,
        )

    def test_error_figure_cleanup_is_scoped_to_managed_outputs(self) -> None:
        root = Path(__file__).resolve().parents[1] / "tmp"
        synopsis_dir = root / "test_private_synopsis_cleanup"
        synthetic_dir = root / "test_private_synthetic_cleanup"
        synopsis_dir.mkdir(parents=True, exist_ok=True)
        synthetic_dir.mkdir(parents=True, exist_ok=True)

        def remove_test_directories() -> None:
            for directory in (synopsis_dir, synthetic_dir):
                for output in directory.iterdir():
                    output.unlink()
                directory.rmdir()

        self.addCleanup(remove_test_directories)
        managed_outputs = [
            synopsis_dir / "error_old.png",
            synthetic_dir / "error_old.png",
        ]
        preserved_outputs = [
            synopsis_dir / "notes.png",
            synthetic_dir / "results.csv",
        ]
        for output in managed_outputs + preserved_outputs:
            output.write_bytes(b"test")

        with (
            patch.object(
                main.config,
                "PRIVATE_SYNOPSIS_OUTPUT_DIR",
                synopsis_dir,
            ),
            patch.object(
                main.config,
                "PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
                synthetic_dir,
            ),
        ):
            main.clear_error_figure_outputs()

        self.assertTrue(
            all(not output.exists() for output in managed_outputs)
        )
        self.assertTrue(all(output.exists() for output in preserved_outputs))

    def test_mixed_axis_legend_keeps_configured_algorithm_order(self) -> None:
        raw_handle = object()
        debiased_handle = object()
        ours_handle = object()
        frame = main.pd.DataFrame(
            {
                "algorithm": ["raw", "debiased", "ours"],
            }
        )
        primary_axis = Mock()
        primary_axis.get_legend_handles_labels.return_value = (
            [debiased_handle, ours_handle],
            ["debiased", "ours"],
        )
        raw_axis = Mock()
        raw_axis.get_legend_handles_labels.return_value = (
            [raw_handle],
            ["raw"],
        )

        handles, labels = main.configured_legend_handles(
            frame, primary_axis, raw_axis
        )

        self.assertEqual(handles, [raw_handle, debiased_handle, ours_handle])
        self.assertEqual(labels, ["raw", "debiased", "ours"])

    def test_trial_plot_legends_only_include_algorithm_handles(self) -> None:
        algorithm = "Sparse private synopsis (ours)"
        trials = main.pd.DataFrame(
            {
                "trial": [0],
                "algorithm": [algorithm],
                "mode": ["our-private-synopsis"],
                "ell": [1],
                "max_time_max_string_error": [0.25],
            }
        )
        comparison = main.PairwiseComparison(
            key="ours_vs_private_synopsis",
            modes=("our-private-synopsis",),
            caption="Private synopsis comparison",
            use_log_scale=False,
        )
        spec = main.TrialPlotSpec(
            value_column="max_time_max_string_error",
            y_label="Worst-case error per trial",
            strip_title="formula",
            violin_title="formula",
            strip_filename="strip.png",
            violin_filename="violin.png",
        )

        for plot_kind in ("strip", "violin"):
            with self.subTest(plot_kind=plot_kind):
                figure = Mock()
                axis = Mock()
                with (
                    patch.object(
                        main.plt, "subplots", return_value=(figure, axis)
                    ),
                    patch.object(main.plt, "close"),
                ):
                    if plot_kind == "strip":
                        main.plot_trial_strip_chart(
                            trials,
                            k=1,
                            horizon=1,
                            n_users=1,
                            spec=spec,
                            comparison=comparison,
                        )
                    else:
                        main.plot_trial_violin(
                            trials,
                            k=1,
                            horizon=1,
                            n_users=1,
                            x_column="ell",
                            value_column="max_time_max_string_error",
                            x_label="String length",
                            y_label="Worst-case error per trial",
                            title="formula",
                            filename="violin.png",
                            comparison=comparison,
                        )

                handles = axis.legend.call_args.kwargs["handles"]
                labels = [handle.get_label() for handle in handles]
                self.assertEqual(labels, [algorithm])
                self.assertNotIn("Mean across trials", labels)


class MainValidationTests(unittest.TestCase):
    def test_demo_dataset_csvs_replace_the_previous_collection(self) -> None:
        output_dir = (
            Path(__file__).resolve().parents[1]
            / "tmp"
            / "test_demo_dataset_csv_export"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        def remove_test_directory() -> None:
            for output in output_dir.iterdir():
                output.unlink()
            output_dir.rmdir()

        self.addCleanup(remove_test_directory)
        stale_output = output_dir / "dataset_99.csv"
        unrelated_output = output_dir / "notes.csv"
        stale_output.write_text("stale\n", encoding="utf-8")
        unrelated_output.write_text("keep\n", encoding="utf-8")
        datasets = [
            main.np.array([[0, 1], [1, 0]], dtype=main.np.uint8),
            main.np.array([[1, 1], [0, 1]], dtype=main.np.uint8),
        ]

        with (
            patch.object(main.config, "DATASET_MODE", "demo"),
            patch.object(main.config, "DEMO_DATASET_OUTPUT_DIR", output_dir),
        ):
            saved = main.save_demo_datasets(datasets)

            self.assertEqual(
                saved,
                (
                    output_dir / "dataset_1.csv",
                    output_dir / "dataset_2.csv",
                ),
            )
            self.assertFalse(stale_output.exists())
            self.assertTrue(unrelated_output.exists())
            for output, expected in zip(saved, datasets):
                frame = main.pd.read_csv(output)
                self.assertEqual(list(frame.columns), ["time_1", "time_2"])
                main.np.testing.assert_array_equal(
                    frame.to_numpy(), expected
                )

            replacement = [main.np.array([[1, 0]], dtype=main.np.uint8)]
            main.save_demo_datasets(replacement)

        self.assertEqual(
            sorted(
                output.name
                for output in output_dir.glob("dataset_*.csv")
            ),
            ["dataset_1.csv"],
        )
        main.np.testing.assert_array_equal(
            main.pd.read_csv(output_dir / "dataset_1.csv").to_numpy(),
            replacement[0],
        )
        self.assertTrue(unrelated_output.exists())

    def test_non_demo_mode_does_not_touch_demo_dataset_csvs(self) -> None:
        output_dir = (
            Path(__file__).resolve().parents[1]
            / "tmp"
            / "test_non_demo_dataset_csv_export"
        )
        output_dir.mkdir(parents=True, exist_ok=True)

        def remove_test_directory() -> None:
            for output in output_dir.iterdir():
                output.unlink()
            output_dir.rmdir()

        self.addCleanup(remove_test_directory)
        existing = output_dir / "dataset_1.csv"
        existing.write_text("original\n", encoding="utf-8")

        with (
            patch.object(main.config, "DATASET_MODE", "matrix"),
            patch.object(main.config, "DEMO_DATASET_OUTPUT_DIR", output_dir),
        ):
            saved = main.save_demo_datasets(
                [main.np.ones((1, 1), dtype=main.np.uint8)]
            )

        self.assertEqual(saved, ())
        self.assertEqual(existing.read_text(encoding="utf-8"), "original\n")

    def test_main_exports_the_loaded_demo_collection(self) -> None:
        datasets = [main.np.zeros((2, 3), dtype=main.np.uint8)]
        modes = Mock(enabled_definitions={}, ell_values=[1])
        with (
            patch.object(main, "validate_config"),
            patch.object(
                main, "get_datasets", return_value=(datasets, 2, 3)
            ),
            patch.object(main, "get_experiment_modes", return_value=modes),
            patch.object(main, "save_demo_datasets") as save_datasets,
            patch.object(main, "clear_error_figure_outputs"),
            patch.object(main, "run_padding_experiment"),
            patch.object(main, "run_error_experiment"),
        ):
            main.main()

        save_datasets.assert_called_once_with(datasets)

    def test_get_data_creates_both_figure_directories(self) -> None:
        output_dir = Mock()
        synopsis_dir = Mock()
        synthetic_dir = Mock()
        csv_dir = Mock()
        with (
            patch.object(main.config, "OUTPUT_DIR", output_dir),
            patch.object(
                main.config,
                "PRIVATE_SYNOPSIS_OUTPUT_DIR",
                synopsis_dir,
            ),
            patch.object(
                main.config,
                "PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
                synthetic_dir,
            ),
            patch.object(main.config, "CSV_OUTPUT_DIR", csv_dir),
            patch.object(main.config, "SAVE_CSV_RESULTS", True),
            patch.object(main.config, "K", 1),
            patch.object(main.config, "HORIZON", 1),
            patch.object(
                main,
                "load_dataset",
                return_value=main.np.zeros((2, 1), dtype=main.np.uint8),
            ),
        ):
            main.get_data()

        output_dir.mkdir.assert_called_once_with(parents=True, exist_ok=True)
        synopsis_dir.mkdir.assert_called_once_with(
            parents=True, exist_ok=True
        )
        synthetic_dir.mkdir.assert_called_once_with(
            parents=True, exist_ok=True
        )
        csv_dir.mkdir.assert_called_once_with(parents=True, exist_ok=True)

    def test_multi_dataset_collection_is_generated_once_per_seed(self) -> None:
        datasets = [
            main.np.full((2, 3), value, dtype=main.np.uint8)
            for value in (0, 1, 0)
        ]
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "N_DATASETS", 3),
            patch.object(
                main,
                "get_data",
                side_effect=[(data, 2, 3) for data in datasets],
            ) as get_data,
        ):
            loaded, n_users, horizon = main.get_datasets()

        self.assertEqual(len(loaded), 3)
        for actual, expected in zip(loaded, datasets):
            main.np.testing.assert_array_equal(actual, expected)
        self.assertEqual((n_users, horizon), (2, 3))
        seeds = [call.kwargs["seed"] for call in get_data.call_args_list]
        self.assertEqual(len(set(seeds)), 3)
        self.assertEqual(
            tuple(seeds), main.dataset_generation_seeds(config.RANDOM_SEED, 3)
        )

    def test_single_dataset_seed_layout_is_backward_compatible(self) -> None:
        n_trials = 3
        [grid] = main.mechanism_seed_grid(2025, n_trials, 1)
        legacy = main.np.random.SeedSequence(2025).spawn(3 * n_trials)
        expected = [
            (
                legacy[2 * trial],
                legacy[2 * trial + 1],
                legacy[2 * n_trials + trial],
            )
            for trial in range(n_trials)
        ]

        for actual_trial, expected_trial in zip(grid, expected):
            for actual, legacy_seed in zip(actual_trial, expected_trial):
                main.np.testing.assert_array_equal(
                    actual.generate_state(4), legacy_seed.generate_state(4)
                )
        self.assertEqual(main.dataset_generation_seeds(2025, 1), (2025,))

    def test_multi_dataset_mechanism_seeds_are_unique_and_reproducible(
        self,
    ) -> None:
        def states(seed: int) -> list[tuple[int, ...]]:
            grid = main.mechanism_seed_grid(seed, 3, 2)
            return [
                tuple(int(value) for value in mechanism.generate_state(4))
                for dataset in grid
                for trial in dataset
                for mechanism in trial
            ]

        first = states(2025)
        self.assertEqual(first, states(2025))
        self.assertEqual(len(first), 3 * 3 * 2)
        self.assertEqual(len(set(first)), len(first))
        self.assertNotEqual(first, states(2026))

    def test_multi_dataset_collection_requires_matching_shapes(self) -> None:
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "N_DATASETS", 2),
            patch.object(
                main,
                "get_data",
                side_effect=[
                    (main.np.zeros((2, 3), dtype=main.np.uint8), 2, 3),
                    (main.np.zeros((4, 3), dtype=main.np.uint8), 4, 3),
                ],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "same user count"):
                main.get_datasets()

    def test_error_runner_requires_the_configured_dataset_count(self) -> None:
        datasets = [
            main.np.zeros((2, 3), dtype=main.np.uint8),
            main.np.ones((2, 3), dtype=main.np.uint8),
        ]
        with patch.object(main.config, "MULTI_DATASET_MODE", False):
            with self.assertRaisesRegex(
                ValueError, "Expected 1 configured dataset"
            ):
                main.run_error_experiment(
                    datasets,
                    n_users=2,
                    horizon=3,
                    modes=Mock(),
                )

    def test_multi_dataset_runner_averages_trials_and_drops_full_failure(
        self,
    ) -> None:
        datasets = [
            main.np.zeros((2, 1), dtype=main.np.uint8),
            main.np.ones((2, 1), dtype=main.np.uint8),
        ]
        labels = {
            "ours": "Algorithm 1 (ours)",
            "our-private-synopsis": "Sparse private synopsis (ours)",
            "bun-debiased": (
                "Bun fixed-window private synopsis (potentially negative)"
            ),
            "bun-raw": "Bun padding included",
        }
        mode_bases = {
            "ours": 0.0,
            "our-private-synopsis": 10.0,
            "bun-debiased": 20.0,
            "bun-raw": 30.0,
        }

        def mechanism_result(data, name, *, synopsis=False):
            result = {"dataset": int(data[0, 0]), "name": name}
            if synopsis:
                result["processed_lengths"] = [1]
            return result

        bun_dataset_calls = {0: 0, 1: 0}

        def bun_result(data, *args, **kwargs):
            dataset = int(data[0, 0])
            trial = bun_dataset_calls[dataset]
            bun_dataset_calls[dataset] += 1
            if dataset == 1 and trial == 0:
                raise RuntimeError("expected test failure")
            return mechanism_result(
                data, "Bun et al. fixed-window mechanism"
            )

        def evaluated(result, true_counts, n_users, k, ell_values, trial, mode,
                      **kwargs):
            value = mode_bases[mode] + trial + 2 * result["dataset"]
            identity = {
                "trial": trial,
                "algorithm": labels[mode],
                "mode": mode,
                "estimator": mode,
                "ell": 1,
            }
            return Mock(
                by_length=[
                    {
                        **identity,
                        "max_time_max_string_error": value,
                        "average_time_max_string_error": value,
                    }
                ],
                by_time=[
                    {
                        **identity,
                        "time": 1,
                        "max_string_error": value,
                    }
                ],
            )

        modes = main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[1],
            enabled_definitions={},
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        )
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "N_DATASETS", 2),
            patch.object(main.config, "N_TRIALS", 2),
            patch.object(main.config, "K", 1),
            patch.object(main.config, "EVALUATE_AVERAGE_TRIALS_REST_MAX", False),
            patch.object(main.config, "EVALUATE_TRIAL_VARIABILITY", False),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", False),
            patch.object(main, "padding_per_bin", return_value=0),
            patch.object(main, "suffix_histograms", return_value={}),
            patch.object(
                main,
                "run_algorithm_1",
                side_effect=lambda data, *args, **kwargs: mechanism_result(
                    data, "Algorithm 1"
                ),
            ) as ours,
            patch.object(
                main,
                "run_our_private_synopsis",
                side_effect=lambda data, *args, **kwargs: mechanism_result(
                    data, "Synopsis", synopsis=True
                ),
            ) as synopsis,
            patch.object(main, "run_algorithm_2", side_effect=bun_result) as bun,
            patch.object(main, "evaluate_error_metrics", side_effect=evaluated),
            patch.object(main, "privacy_table", return_value=main.pd.DataFrame()),
            patch.object(main, "csv_error_experiment_results") as save_results,
        ):
            main.run_error_experiment(datasets, 2, 1, modes)

        self.assertEqual(ours.call_count, 4)
        self.assertEqual(synopsis.call_count, 4)
        self.assertEqual(bun.call_count, 4)
        trial_rows = save_results.call_args.args[2]
        time_rows = save_results.call_args.args[3]
        tracking = save_results.call_args.args[6]
        self.assertEqual(
            trial_rows.groupby("mode").size().to_dict(),
            {
                "ours": 2,
                "our-private-synopsis": 2,
                "bun-debiased": 1,
                "bun-raw": 1,
            },
        )
        self.assertEqual(len(time_rows), len(trial_rows))
        self.assertTrue((trial_rows["datasets_averaged"] == 2).all())
        ours_values = trial_rows.loc[
            trial_rows["mode"] == "ours",
            "max_time_max_string_error",
        ].to_list()
        self.assertEqual(ours_values, [1.0, 2.0])
        failed_bun = tracking.loc[
            (tracking["algorithm"] == "Bun et al. fixed-window mechanism")
            & (tracking["trial"] == 0)
        ]
        self.assertEqual(len(failed_bun), 2)
        self.assertEqual(failed_bun["succeeded"].to_list(), [True, False])
        self.assertFalse(failed_bun["logical_trial_succeeded"].any())

    def test_rejects_invalid_multi_dataset_configuration(self) -> None:
        with patch.object(main.config, "MULTI_DATASET_MODE", "yes"):
            with self.assertRaisesRegex(ValueError, "must be boolean"):
                main.validate_config()

        for invalid_count in (True, 0, -1, 1.5):
            with self.subTest(invalid_count=invalid_count):
                with patch.object(main.config, "N_DATASETS", invalid_count):
                    with self.assertRaisesRegex(
                        ValueError, "positive integer"
                    ):
                        main.validate_config()

        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "DATASET_MODE", "matrix"),
        ):
            with self.assertRaisesRegex(ValueError, "requires.*demo"):
                main.validate_config()

    def test_rejects_nonboolean_pairwise_scale_settings(self) -> None:
        for setting in (
            "PRIVATE_SYNOPSIS_PLOTS_USE_LOG_SCALE",
            "PRIVATE_SYNTHETIC_DATA_PLOTS_USE_LOG_SCALE",
        ):
            with self.subTest(setting=setting):
                with patch.object(main.config, setting, "linear"):
                    with self.assertRaisesRegex(
                        ValueError, f"{setting} must be boolean"
                    ):
                        main.validate_config()

    def test_trial_variability_enables_per_trial_worst_case(self) -> None:
        with (
            patch.object(
                main.config,
                "EVALUATE_AVERAGE_TRIALS_REST_MAX",
                False,
            ),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", False),
            patch.object(
                main.config,
                "EVALUATE_TRIAL_VARIABILITY",
                True,
            ),
        ):
            modes = main.get_experiment_modes()

        self.assertTrue(modes.enabled_definitions[main.TRIAL_VARIABILITY])
        self.assertTrue(modes.compute_max_time_max_string)
        self.assertTrue(modes.compute_average_time_max_string)

    def test_variability_uses_only_strip_and_violin_plot_specs(self) -> None:
        specs = main.trial_plot_specs()

        self.assertEqual(
            [spec.value_column for spec in specs],
            [
                "max_time_max_string_error",
                "average_time_max_string_error",
            ],
        )
        self.assertTrue(all(spec.strip_filename for spec in specs))
        self.assertTrue(all(spec.violin_filename for spec in specs))
        self.assertTrue(all("$" not in spec.y_label for spec in specs))
        self.assertTrue(
            all(spec.strip_title == spec.violin_title for spec in specs)
        )
        self.assertTrue(
            all(spec.strip_title.startswith("$") for spec in specs)
        )

    def test_error_plot_titles_are_exact_formulas(self) -> None:
        length_formulas = (main.AVERAGE_TRIALS_REST_MAX_FORMULA,)

        self.assertTrue(
            all(
                formula.startswith("$") and formula.endswith("$")
                for formula in length_formulas
            )
        )
        self.assertNotIn(
            r"\text{avg}_{r\in\text{trials}}",
            main.AVERAGE_TRIALS_REST_MAX_FORMULA,
        )
        self.assertIn(
            r"\max_{s,\,|s|=\ell}",
            main.AVERAGE_TRIALS_REST_MAX_FORMULA,
        )
        if config.MULTI_DATASET_MODE:
            expected_time_formula = (
                r"$B_{r,t,\ell}=\text{avg}_{d\in\text{datasets}}\,"
                r"\max_{s,\,|s|=\ell}|e_{r,d,s}^{t}|,"
                r"\quad \ell=8$"
            )
            self.assertIn(
                r"\text{avg}_{d\in\text{datasets}}",
                main.AVERAGE_TRIALS_REST_MAX_FORMULA,
            )
        else:
            expected_time_formula = (
                r"$B_{r,t,\ell}=\max_{s,\,|s|=\ell}"
                r"|e_{r,s}^{t}|,\quad \ell=8$"
            )
        self.assertEqual(
            main.time_max_string_formula(8), expected_time_formula
        )

    def test_error_formula_titles_have_extra_vertical_padding(self) -> None:
        axis = Mock()

        main.set_error_plot_title(axis, "formula")

        axis.set_title.assert_called_once_with(
            "formula", pad=main.ERROR_PLOT_TITLE_PAD
        )
        self.assertGreater(main.ERROR_PLOT_TITLE_PAD, 6)

    def test_default_time_variability_lengths_cover_k_range(self) -> None:
        with (
            patch.object(main.config, "TIME_VARIABILITY_ELL_VALUES", None),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            ell_values = main.time_variability_ell_values(16)

        self.assertEqual(ell_values, [1, 4, 16])

    def test_time_variability_lengths_can_be_configured(self) -> None:
        with (
            patch.object(
                main.config, "TIME_VARIABILITY_ELL_VALUES", [2, 6, 11]
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            ell_values = main.time_variability_ell_values(12)

        self.assertEqual(ell_values, [2, 6, 11])

    def test_rejects_unprocessed_private_synopsis_time_length(self) -> None:
        with (
            patch.object(main.config, "TIME_VARIABILITY_ELL_VALUES", [3]),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "not processed"):
                main.time_variability_ell_values(5)

    def test_time_only_mode_does_not_require_processed_ell_values(self) -> None:
        with (
            patch.object(main.config, "K", 5),
            patch.object(main.config, "ELL_VALUES", [3]),
            patch.object(main.config, "TIME_VARIABILITY_ELL_VALUES", [1]),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
            patch.object(
                main.config, "EVALUATE_AVERAGE_TRIALS_REST_MAX", False
            ),
            patch.object(main.config, "EVALUATE_TRIAL_VARIABILITY", False),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", True),
        ):
            modes = main.get_experiment_modes()

        self.assertEqual(modes.ell_values, [3])
        self.assertEqual(modes.time_variability_ell_values, [1])

    def test_rejects_invalid_or_duplicate_algorithm_plot_options(self) -> None:
        with patch.object(
            main.config, "private_synopsis_plot_options", "algorithm_1_ours"
        ):
            with self.assertRaisesRegex(ValueError, "must be a list"):
                main.validate_config()

        with patch.object(
            main.config,
            "private_synopsis_plot_options",
            ["algorithm_1_ours", "algorithm_1_ours"],
        ):
            with self.assertRaisesRegex(ValueError, "duplicates"):
                main.validate_config()

        with patch.object(
            main.config,
            "synthetic_dataset_plot_options",
            ["our_private_synopsis"],
        ):
            with self.assertRaisesRegex(ValueError, "invalid option"):
                main.validate_config()

    def test_empty_list_disables_one_plot_family(self) -> None:
        with (
            patch.object(main.config, "private_synopsis_plot_options", []),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            main.validate_config()
            comparisons = main.pairwise_comparisons()

        self.assertEqual(len(comparisons), 1)
        self.assertEqual(
            comparisons[0].key, "ours_vs_private_synthetic_data"
        )

    def test_rejects_disabling_both_plot_families(self) -> None:
        with (
            patch.object(main.config, "private_synopsis_plot_options", []),
            patch.object(main.config, "synthetic_dataset_plot_options", []),
        ):
            with self.assertRaisesRegex(ValueError, "at least one"):
                main.validate_config()

    def test_rejects_nonpositive_trial_count_before_loading_data(self) -> None:
        with (
            patch.object(main.config, "N_TRIALS", 0),
            patch.object(main, "load_dataset") as load_dataset,
        ):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                main.main()
            load_dataset.assert_not_called()

    def test_rejects_invalid_delta_before_loading_data(self) -> None:
        with (
            patch.object(main.config, "DELTA", 1.0),
            patch.object(main, "load_dataset") as load_dataset,
        ):
            with self.assertRaisesRegex(ValueError, r"DELTA.*\(0, 1\)"):
                main.main()
            load_dataset.assert_not_called()

    def test_rejects_unknown_raw_baseline_estimand_before_loading_data(
        self,
    ) -> None:
        with (
            patch.object(
                main.config,
                "RAW_BASELINE_ESTIMAND",
                "ambiguous",
            ),
            patch.object(main, "load_dataset") as load_dataset,
        ):
            with self.assertRaisesRegex(
                ValueError, "RAW_BASELINE_ESTIMAND"
            ):
                main.main()
            load_dataset.assert_not_called()


if __name__ == "__main__":
    unittest.main()
