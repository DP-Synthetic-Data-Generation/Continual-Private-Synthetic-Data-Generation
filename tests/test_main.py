import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import Mock, patch

from matplotlib.ticker import MaxNLocator, ScalarFormatter

import config
import main


OUTPUT_ALIASES = (
    "DATASET_OUTPUT_DIR", "EVALUATION_OUTPUT_DIR", "OUTPUT_DIR",
    "CSV_OUTPUT_DIR", "DATASET_SNAPSHOT_OUTPUT_DIR", "DEMO_DATASET_OUTPUT_DIR",
    "PRIVATE_SYNOPSIS_OUTPUT_DIR", "PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
    "L1_DATASET_OUTPUT_DIR", "L1_EVALUATION_OUTPUT_DIR", "L1_OUTPUT_DIR",
    "L1_PRIVATE_SYNOPSIS_OUTPUT_DIR", "L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
)


def isolate_legacy_mode(test):
    settings = patch.multiple(
        main.config, RUN_T_SCALING=False, EXPERIMENT_MODE="fixed_k"
    )
    settings.start()
    test.addCleanup(settings.stop)


def isolate_output_paths(test):
    directory = TemporaryDirectory(prefix="legacy_output_layout_")
    test.addCleanup(directory.cleanup)
    settings = patch.multiple(
        main.config,
        **{name: getattr(main.config, name) for name in OUTPUT_ALIASES},
        OUTPUT_ROOT=Path(directory.name),
        DATASET_MODE="demo",
        MULTI_DATASET_MODE=False,
    )
    settings.start()
    test.addCleanup(settings.stop)
    test.output_root = Path(directory.name)
    main.configure_run_output_paths((8,), 30, 2000)


class OutputConfigurationTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate_legacy_mode(self)
        isolate_output_paths(self)
        # These legacy figure-contract tests exercise the binary plot families
        # regardless of the dataset selected for an actual local run.
        binary_mode = patch.object(
            main,
            "is_categorical_experiment",
            return_value=False,
        )
        binary_mode.start()
        self.addCleanup(binary_mode.stop)

    def test_output_directory_is_scoped_by_dataset_mode(self) -> None:
        self.assertEqual(
            config.DATASET_OUTPUT_DIR,
            config.OUTPUT_ROOT / config.DATASET_MODE.strip().lower(),
        )
        expected_evaluation_output = (
            config.DATASET_OUTPUT_DIR / "multi_dataset"
            if config.MULTI_DATASET_MODE
            else config.DATASET_OUTPUT_DIR
        )
        expected_output = expected_evaluation_output / "k=8_T=30_n=2000"
        self.assertEqual(
            config.EVALUATION_OUTPUT_DIR, expected_evaluation_output
        )
        self.assertEqual(config.OUTPUT_DIR, expected_output)
        self.assertEqual(
            config.CSV_OUTPUT_DIR,
            config.OUTPUT_DIR / "csv",
        )
        self.assertEqual(
            config.DATASET_SNAPSHOT_OUTPUT_DIR,
            config.OUTPUT_DIR / "datasets",
        )
        self.assertEqual(
            config.DEMO_DATASET_OUTPUT_DIR,
            config.DATASET_SNAPSHOT_OUTPUT_DIR,
        )
        self.assertEqual(
            config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
            config.OUTPUT_DIR / "L_inf_private_synopsis",
        )
        self.assertEqual(
            config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
            config.OUTPUT_DIR / "L_inf",
        )

    def test_pattern_error_bins_are_shared_and_preserve_mass(self) -> None:
        common = {
            "estimator": "estimated_count / n",
            "ell": 2,
            "evaluated_releases": 1,
            "evaluated_dataset_trials": 1,
            "patterns_per_dataset": 4,
            "time_aggregation": "max",
            "population_size": 5,
            "successful_trials": 1,
            "datasets_per_trial": 1,
        }
        frequency = main.pd.DataFrame(
            [
                {
                    **common,
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "error": 0.0,
                    "pattern_observations": 3,
                    "mean_patterns_per_dataset": 3.0,
                },
                {
                    **common,
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "error": 0.5,
                    "pattern_observations": 1,
                    "mean_patterns_per_dataset": 1.0,
                },
                {
                    **common,
                    "algorithm": "Bun padding included",
                    "mode": "bun-raw",
                    "error": 0.5,
                    "pattern_observations": 1,
                    "mean_patterns_per_dataset": 1.0,
                },
                {
                    **common,
                    "algorithm": "Bun padding included",
                    "mode": "bun-raw",
                    "error": 1.0,
                    "pattern_observations": 3,
                    "mean_patterns_per_dataset": 3.0,
                },
            ]
        )

        binned = main.bin_pattern_error_distribution(frequency, 4)
        ours = binned.loc[binned["mode"] == "ours"].sort_values(
            "bin_index"
        )
        bun = binned.loc[binned["mode"] == "bun-raw"].sort_values(
            "bin_index"
        )

        main.np.testing.assert_array_equal(
            ours["error_interval_left"], bun["error_interval_left"]
        )
        main.np.testing.assert_allclose(
            ours["mean_patterns_per_dataset"], [3.0, 0.0, 1.0, 0.0]
        )
        main.np.testing.assert_allclose(
            bun["mean_patterns_per_dataset"], [0.0, 0.0, 1.0, 3.0]
        )
        self.assertAlmostEqual(ours["mean_patterns_per_dataset"].sum(), 4.0)
        self.assertAlmostEqual(bun["mean_patterns_per_dataset"].sum(), 4.0)
        self.assertTrue(bool(bun.iloc[-1]["right_edge_inclusive"]))

    def test_pattern_error_bins_average_dataset_trials_not_releases(self) -> None:
        common = {
            "algorithm": "Algorithm 1 (ours)", "mode": "ours",
            "estimator": "estimated_count / n", "ell": 2,
            "evaluated_releases": 17, "evaluated_dataset_trials": 2,
            "patterns_per_dataset": 4, "population_size": 10,
            "successful_trials": 2, "datasets_per_trial": 1,
            "time_aggregation": "max",
        }
        frequency = main.pd.DataFrame([
            {**common, "error": 0.0, "pattern_observations": 3,
             "mean_patterns_per_dataset": 1.5},
            {**common, "error": 0.8, "pattern_observations": 5,
             "mean_patterns_per_dataset": 2.5},
        ])
        binned = main.bin_pattern_error_distribution(frequency, 2)
        main.np.testing.assert_allclose(
            binned["mean_patterns_per_dataset"], [1.5, 2.5]
        )
        self.assertEqual(binned["pattern_observations"].sum(), 8)
        self.assertTrue(binned["time_aggregation"].eq("max").all())
        with self.assertRaisesRegex(ValueError, "time_aggregation"):
            main.bin_pattern_error_distribution(
                frequency.assign(time_aggregation="mean"), 2
            )
        with self.assertRaisesRegex(ValueError, "Legacy.*recomputation"):
            main.bin_pattern_error_distribution(
                frequency.drop(columns="time_aggregation"), 2
            )

    def test_pattern_error_bins_use_each_comparisons_observed_range(self) -> None:
        rows = []
        specifications = (
            (1, 2, "Algorithm 1 (ours)", "ours", 0.1),
            (1, 2, "Bun padding included", "bun-raw", 0.2),
            (2, 4, "Algorithm 1 (ours)", "ours", 0.4),
            (2, 4, "Bun padding included", "bun-raw", 1.6),
        )
        for ell, patterns, algorithm, mode, error in specifications:
            rows.append(
                {
                    "algorithm": algorithm,
                    "mode": mode,
                    "estimator": "estimated_count / n",
                    "ell": ell,
                    "error": error,
                    "pattern_observations": patterns,
                    "evaluated_releases": 1,
                    "evaluated_dataset_trials": 1,
                    "mean_patterns_per_dataset": float(patterns),
                    "patterns_per_dataset": patterns,
                    "time_aggregation": "max",
                    "population_size": 5,
                    "successful_trials": 1,
                    "datasets_per_trial": 1,
                }
            )
        frequency = main.pd.DataFrame(rows)

        def edges(frame):
            first_mode = frame["mode"].iloc[0]
            group = frame.loc[frame["mode"] == first_mode].sort_values(
                "bin_index"
            )
            return main.np.concatenate(
                (
                    group["error_interval_left"].to_numpy(dtype=float),
                    group["error_interval_right"].to_numpy(dtype=float)[-1:],
                )
            )

        with (
            patch.object(main.config, "private_synopsis_plot_options", []),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["bun_et_al_padding_included", "algorithm_1_ours"],
            ),
            patch.object(main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"),
            patch.object(main.config, "PATTERN_ERROR_DISTRIBUTION_BINS", 4),
        ):
            outputs = main.prepare_pattern_error_distribution_bins(
                frequency, [1, 2], 5
            )
            below_one_outputs = main.prepare_pattern_error_distribution_bins(
                frequency.assign(error=frequency["error"] / 10), [1, 2], 5
            )
        with (
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["bun_et_al_padding_included"],
            ),
            patch.object(
                main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"
            ),
            patch.object(main.config, "PATTERN_ERROR_DISTRIBUTION_BINS", 4),
        ):
            cross_comparison_outputs = (
                main.prepare_pattern_error_distribution_bins(
                    frequency, [1, 2], 5
                )
            )

        self.assertEqual(len(outputs), 2)
        self.assertEqual(edges(outputs[0][1])[-1], 0.2)
        self.assertEqual(edges(outputs[1][1])[-1], 1.6)
        self.assertFalse(
            main.np.array_equal(edges(outputs[0][1]), edges(outputs[1][1]))
        )
        for _, frame in outputs:
            totals = frame.groupby("mode")["mean_patterns_per_dataset"].sum()
            main.np.testing.assert_allclose(totals, 2 ** int(frame["ell"].iloc[0]))

        self.assertEqual(len(below_one_outputs), 2)
        self.assertAlmostEqual(edges(below_one_outputs[0][1])[-1], 0.02)
        self.assertAlmostEqual(edges(below_one_outputs[1][1])[-1], 0.16)
        self.assertEqual(len(cross_comparison_outputs), 4)
        edges_by_comparison_and_length = {
            (comparison.key, int(frame["ell"].iloc[0])): edges(frame)
            for comparison, frame in cross_comparison_outputs
        }
        comparison_keys = list(
            dict.fromkeys(
                comparison.key
                for comparison, _ in cross_comparison_outputs
            )
        )
        self.assertEqual(len(comparison_keys), 2)
        expected_upper_edges = {
            (comparison_keys[0], 1): 0.1,
            (comparison_keys[0], 2): 0.4,
            (comparison_keys[1], 1): 0.2,
            (comparison_keys[1], 2): 1.6,
        }
        for identity, expected_upper in expected_upper_edges.items():
            self.assertEqual(
                edges_by_comparison_and_length[identity][-1], expected_upper
            )
        self.assertFalse(
            main.np.array_equal(
                edges_by_comparison_and_length[(comparison_keys[0], 1)],
                edges_by_comparison_and_length[(comparison_keys[0], 2)],
            )
        )

    def test_pattern_error_upper_edge_rounds_up_cleanly(self) -> None:
        expected = {
            0.0: 0.0,
            0.00901: 0.0091,
            0.9: 0.9,
            1.0: 1.0,
            1.01: 1.1,
            1.6: 1.6,
            143.042: 150.0,
            438.0: 440.0,
        }
        for maximum_error, rounded in expected.items():
            with self.subTest(maximum_error=maximum_error):
                self.assertEqual(
                    main.rounded_pattern_error_upper_edge(maximum_error),
                    rounded,
                )

        for invalid in (True, -0.1, float("inf"), float("nan")):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(
                    ValueError, "finite and nonnegative"
                ):
                    main.rounded_pattern_error_upper_edge(invalid)

    def test_all_zero_pattern_errors_have_a_finite_histogram_range(self) -> None:
        frequency = main.pd.DataFrame(
            [
                {
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "estimator": "estimated_count / n",
                    "ell": 2,
                    "error": 0.0,
                    "pattern_observations": 4,
                    "evaluated_releases": 2,
                    "evaluated_dataset_trials": 1,
                    "mean_patterns_per_dataset": 4.0,
                    "patterns_per_dataset": 4,
                    "time_aggregation": "max",
                    "population_size": 7,
                    "successful_trials": 1,
                    "datasets_per_trial": 1,
                }
            ]
        )

        binned = main.bin_pattern_error_distribution(
            frequency, 4, zero_range_width=0.1
        )

        main.np.testing.assert_allclose(
            binned["mean_patterns_per_dataset"], [4.0, 0.0, 0.0, 0.0]
        )
        self.assertTrue(
            main.np.isfinite(binned["error_interval_right"]).all()
        )
        self.assertEqual(binned.iloc[-1]["error_interval_right"], 0.1)

        with (
            patch.object(main.config, "private_synopsis_plot_options", []),
            patch.object(
                main.config, "synthetic_dataset_plot_options", ["algorithm_1_ours"]
            ),
            patch.object(main.config, "PATTERN_ERROR_DISTRIBUTION_BINS", 4),
        ):
            outputs = main.prepare_pattern_error_distribution_bins(
                frequency, [2], n_users=7
            )
        self.assertEqual(len(outputs), 1)
        prepared = outputs[0][1]
        self.assertEqual(prepared["error_interval_right"].max(), 1 / 7)
        main.np.testing.assert_allclose(
            prepared["mean_patterns_per_dataset"], [4.0, 0.0, 0.0, 0.0]
        )

    def test_pattern_error_plot_counts_patterns_and_states_averages(self) -> None:
        binned = main.pd.DataFrame(
            [
                {
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "ell": 5,
                    "bin_index": 0,
                    "error_interval_left": 0.0,
                    "error_interval_right": 0.1,
                    "mean_patterns_per_dataset": 32.0,
                    "patterns_per_dataset": 32,
                    "time_aggregation": "max",
                    "population_size": 5,
                    "successful_trials": 50,
                }
            ]
        )
        comparison = main.PairwiseComparison(
            key="test",
            modes=("ours",),
            caption="test",
            use_log_scale=True,
        )

        with (
            patch.object(
                main, "comparison_output_dir", return_value=self.output_root / "unused"
            ),
            patch.object(main.plt.Figure, "savefig"),
            patch.object(main.plt, "close"),
        ):
            main.plot_pattern_error_distribution(
                binned,
                k=5,
                horizon=6,
                n_users=5,
                comparison=comparison,
            )
            figure = main.plt.gcf()
            axis = figure.axes[0]
            self.assertEqual(axis.get_ylim()[0], 0.0)
            self.assertGreaterEqual(axis.get_ylim()[1], 32.0)
            self.assertEqual(axis.get_yscale(), "linear")
            self.assertEqual(axis.get_xlim(), (0.0, 0.1))
            self.assertEqual(
                axis.get_xlabel(), r"Worst-time normalized count error intervals $I_j$"
            )
            self.assertEqual(
                axis.get_ylabel(), r"Mean number of patterns $s$"
            )
            self.assertIn(r"Error Distribution, $\ell=5$", axis.get_title())
            self.assertIn(main.pattern_error_formula(), axis.get_title())
            self.assertNotIn(r"\widehat f", axis.get_title())
            self.assertNotIn("successful", axis.get_title())
            main.np.testing.assert_allclose(
                axis.patches[0].get_data().values, [32.0]
            )
            self.assertIsInstance(axis.xaxis.get_major_locator(), MaxNLocator)
            self.assertIsInstance(axis.xaxis.get_major_formatter(), ScalarFormatter)
            self.assertFalse(axis.xaxis.get_major_formatter().get_useOffset())
            self.assertEqual(
                [text.get_text() for text in axis.get_legend().get_texts()],
                ["Ours-Bin"],
            )

        main.plt.close(figure)

    def test_pattern_error_large_range_preserves_extremes_without_forced_one_tick(self) -> None:
        rows = []
        for algorithm, mode, occupied_bin in (
            ("Algorithm 1 (ours)", "ours", 0),
            ("Bun padding included", "bun-raw", 99),
        ):
            for index in range(100):
                rows.append(
                    {
                        "algorithm": algorithm,
                        "mode": mode,
                        "ell": 4,
                        "bin_index": index,
                        "error_interval_left": index * 390.0,
                        "error_interval_right": (index + 1) * 390.0,
                        "mean_patterns_per_dataset": 16.0 if index == occupied_bin else 0.0,
                        "patterns_per_dataset": 16,
                        "time_aggregation": "max",
                        "population_size": 155,
                    }
                )
        comparison = main.PairwiseComparison(
            key="test", modes=("ours", "bun-raw"), caption="test",
            use_log_scale=True,
        )
        with (
            patch.object(main, "comparison_output_dir", return_value=self.output_root / "unused"),
            patch.object(main.plt.Figure, "savefig"),
            patch.object(main.plt, "close"),
        ):
            main.plot_pattern_error_distribution(
                main.pd.DataFrame(rows), k=16, horizon=500,
                n_users=155, comparison=comparison,
            )
            figure = main.plt.gcf()
            axis = figure.axes[0]
            figure.canvas.draw()
            self.assertEqual(axis.get_xscale(), "linear")
            self.assertEqual(axis.get_xlim(), (0.0, 39000.0))
            self.assertFalse(main.np.isclose(axis.get_xticks(), 1.0).any())
            self.assertTrue(main.np.isclose(axis.get_xticks(), 0.0).any())
            self.assertIsInstance(axis.xaxis.get_major_formatter(), ScalarFormatter)
            self.assertFalse(axis.xaxis.get_major_formatter().get_useOffset())
            self.assertEqual(len(axis.patches), 2)
            for artist in axis.patches:
                self.assertAlmostEqual(artist.get_data().values.sum(), 16.0)
                self.assertEqual(artist.get_data().edges[0], 0.0)
                self.assertEqual(artist.get_data().edges[-1], 39000.0)
        main.plt.close(figure)

    def test_comparison_figures_use_separate_output_directories(self) -> None:
        with (
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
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
        self.assertEqual(
            main.algorithm_color(
                "Bun et al. through binary reduction",
                main.BUN_BLACKBOX_CATEGORICAL_MODE,
            ),
            main.BUN_RAW_COLOR,
        )
        self.assertEqual(
            main.algorithm_color(
                "Direct categorical extension of Bun et al.",
                main.BUN_DIRECT_CATEGORICAL_MODE,
            ),
            main.BUN_DIRECT_CATEGORICAL_COLOR,
        )
        self.assertEqual(
            main.algorithm_marker(main.BUN_BLACKBOX_CATEGORICAL_MODE),
            "s",
        )
        self.assertEqual(
            main.algorithm_marker(main.BUN_DIRECT_CATEGORICAL_MODE),
            "D",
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
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["algorithm_1_ours"],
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
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["algorithm_1_ours"],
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
        l1_synopsis_dir = root / "test_l1_private_synopsis_cleanup"
        l1_synthetic_dir = root / "test_l1_private_synthetic_cleanup"
        output_dirs = (
            synopsis_dir,
            synthetic_dir,
            l1_synopsis_dir,
            l1_synthetic_dir,
        )
        for directory in output_dirs:
            directory.mkdir(parents=True, exist_ok=True)

        def remove_test_directories() -> None:
            for directory in output_dirs:
                if not directory.exists():
                    continue
                for output in directory.iterdir():
                    output.unlink()
                directory.rmdir()

        self.addCleanup(remove_test_directories)
        managed_outputs = [
            synopsis_dir / "error_old.png",
            synthetic_dir / "error_old.png",
            l1_synopsis_dir / "error_old.png",
            l1_synthetic_dir / "error_old.png",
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
            patch.object(
                main.config,
                "L1_PRIVATE_SYNOPSIS_OUTPUT_DIR",
                l1_synopsis_dir,
            ),
            patch.object(
                main.config,
                "L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
                l1_synthetic_dir,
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

    def test_time_violin_caps_tick_labels_and_keeps_endpoints(self) -> None:
        times = list(range(16, 117))
        trials = main.pd.DataFrame(
            {
                "trial": [0] * len(times),
                "algorithm": ["Algorithm 1 (ours)"] * len(times),
                "mode": ["ours"] * len(times),
                "ell": [4] * len(times),
                "time": times,
                "max_string_error": [0.25] * len(times),
            }
        )
        comparison = main.PairwiseComparison(
            key="ours_only",
            modes=("ours",),
            caption="Ours",
            use_log_scale=False,
        )
        figure = Mock()
        axis = Mock()

        with (
            patch.object(main.plt, "subplots", return_value=(figure, axis)),
            patch.object(
                main,
                "comparison_output_dir",
                return_value=self.output_root / "time-test-output",
            ),
            patch.object(main.plt, "close"),
        ):
            main.plot_time_max_string_violin(
                trials,
                ell=4,
                k=16,
                horizon=116,
                n_users=100,
                comparison=comparison,
            )

        tick_values = axis.set_xticks.call_args.args[0]
        self.assertEqual(len(tick_values), main.MAX_TIME_X_TICKS)
        self.assertLessEqual(len(tick_values), 40)
        self.assertEqual(tick_values[0], times[0])
        self.assertEqual(tick_values[-1], times[-1])

    def test_limited_x_ticks_leave_short_and_sparse_axes_unchanged(self) -> None:
        values = [3, 8, 21, 55]

        self.assertEqual(main.limited_x_tick_values(values, 20), values)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            main.limited_x_tick_values(values, 0)

    def test_combined_time_plot_uses_four_distinct_trial_mean_curves(
        self,
    ) -> None:
        experiments = (
            ("Algorithm 1 (ours)", "ours"),
            ("Bun padding included", "bun-raw"),
        )
        trials = main.pd.DataFrame(
            [
                {
                    "trial": trial,
                    "algorithm": algorithm,
                    "mode": mode,
                    "ell": ell,
                    "time": time,
                    "max_string_error": (
                        100 * ell + 10 * mechanism + time + trial / 10
                    ),
                }
                for ell in (1, 2)
                for mechanism, (algorithm, mode) in enumerate(experiments)
                for time in (2, 3, 4, 5)
                for trial in (0, 1)
            ]
        )
        comparison = main.PairwiseComparison(
            key="ours_vs_private_synthetic_data",
            modes=("ours", "bun-raw"),
            caption="Private synthetic dataset comparison",
            use_log_scale=False,
        )
        figure = Mock()
        axis = Mock()
        handles = [
            main.Line2D([0], [0], label=f"experiment {index}")
            for index in range(4)
        ]
        axis.plot.side_effect = [[handle] for handle in handles]
        with (
            patch.object(
                main.plt, "subplots", return_value=(figure, axis)
            ) as subplots,
            patch.object(
                main,
                "comparison_output_dir",
                return_value=self.output_root / "combined-test-output",
            ),
            patch.object(main.config, "COMBINED_TIME_Y_SCALE", "log"),
            patch.object(main.plt, "close"),
        ):
            main.plot_combined_time_max_string_means(
                trials,
                [2, 1],
                k=2,
                horizon=5,
                n_users=10,
                comparison=comparison,
            )

        subplots.assert_called_once_with(figsize=(10.8, 6.2))
        self.assertEqual(axis.plot.call_count, 4)
        axis.violinplot.assert_not_called()
        plot_calls = axis.plot.call_args_list
        expected_means = (
            [102.05, 103.05, 104.05, 105.05],
            [112.05, 113.05, 114.05, 115.05],
            [202.05, 203.05, 204.05, 205.05],
            [212.05, 213.05, 214.05, 215.05],
        )
        for call, expected in zip(plot_calls, expected_means):
            main.np.testing.assert_allclose(call.args[1], expected)
        self.assertEqual(plot_calls[0].kwargs["color"], main.OUR_COLOR)
        self.assertEqual(plot_calls[1].kwargs["color"], main.BUN_RAW_COLOR)
        self.assertEqual(plot_calls[2].kwargs["color"], main.OUR_COLOR)
        self.assertEqual(plot_calls[3].kwargs["color"], main.BUN_RAW_COLOR)
        self.assertEqual(plot_calls[0].kwargs["linestyle"], "--")
        self.assertEqual(plot_calls[1].kwargs["linestyle"], "--")
        self.assertEqual(plot_calls[2].kwargs["linestyle"], "-")
        self.assertEqual(plot_calls[3].kwargs["linestyle"], "-")
        self.assertEqual(plot_calls[0].kwargs["marker"], "o")
        self.assertEqual(plot_calls[1].kwargs["marker"], "s")
        self.assertEqual(plot_calls[2].kwargs["marker"], "o")
        self.assertEqual(plot_calls[3].kwargs["marker"], "s")
        self.assertGreater(
            plot_calls[1].kwargs["zorder"],
            plot_calls[0].kwargs["zorder"],
        )
        self.assertNotEqual(
            plot_calls[0].kwargs["markevery"],
            plot_calls[1].kwargs["markevery"],
        )
        self.assertNotEqual(
            plot_calls[2].kwargs["markevery"],
            plot_calls[3].kwargs["markevery"],
        )
        self.assertEqual(
            len({call.kwargs["markevery"] for call in plot_calls}), 4
        )
        self.assertEqual(len({call.kwargs["label"] for call in plot_calls}), 4)
        self.assertEqual(
            [call.kwargs["label"] for call in plot_calls],
            [
                r"Ours-Bin, $\ell=1$", r"BGNZ-Bin, $\ell=1$",
                r"Ours-Bin, $\ell=2$", r"BGNZ-Bin, $\ell=2$",
            ],
        )
        self.assertTrue(
            all(
                "solid" not in call.kwargs["label"]
                and "dashed" not in call.kwargs["label"]
                for call in plot_calls
            )
        )
        axis.set_yscale.assert_called_once_with("log", base=10)
        axis.set_ylabel.assert_called_once_with(
            "Mean worst-string error (log scale)"
        )
        y_ticks = axis.set_yticks.call_args.args[0]
        main.np.testing.assert_allclose(y_ticks, [100.0, 200.0])
        self.assertEqual(
            axis.set_yticks.call_args.kwargs["labels"], ["100", "200"]
        )
        axis.minorticks_off.assert_called_once_with()
        lower, upper = axis.set_ylim.call_args.args
        self.assertLess(lower, expected_means[0][0])
        self.assertGreater(upper, expected_means[-1][-1])
        axis.grid.assert_called_once_with(
            True, which="major", linewidth=0.5, alpha=0.30
        )
        axis.annotate.assert_not_called()
        figure.legend.assert_called_once()
        legend_options = figure.legend.call_args.kwargs
        self.assertEqual(legend_options["handlelength"], 4.0)
        self.assertEqual(legend_options["numpoints"], 2)
        figure.savefig.assert_called_once()

    def test_combined_time_styles_are_stable_for_every_supported_mode(
        self,
    ) -> None:
        for ell_index in (0, 1):
            styles = {
                mode: main.combined_time_curve_style(ell_index, mode)
                for mode in (
                    "ours",
                    "bun-raw",
                    "bun-debiased",
                    "our-private-synopsis",
                )
            }
            self.assertEqual(len(set(styles.values())), 4)
            expected_line = "--" if ell_index == 0 else "-"
            self.assertEqual(
                styles["ours"],
                (main.OUR_COLOR, expected_line, "o", 2.0),
            )
            self.assertEqual(
                styles["bun-raw"],
                (main.BUN_RAW_COLOR, expected_line, "s", 3.0),
            )
            self.assertEqual(
                styles["bun-debiased"],
                (main.BUN_COLOR, expected_line, "D", 3.5),
            )
            self.assertEqual(
                styles["our-private-synopsis"],
                (
                    main.OUR_PRIVATE_SYNOPSIS_COLOR,
                    expected_line,
                    "^",
                    2.5,
                ),
            )

        self.assertEqual(
            main.combined_time_curve_style(0, "categorical"),
            main.combined_time_curve_style(0, "ours"),
        )
        self.assertEqual(
            main.combined_time_curve_style(
                1, main.BUN_BLACKBOX_CATEGORICAL_MODE
            ),
            main.combined_time_curve_style(1, "bun-raw"),
        )
        self.assertEqual(
            main.combined_time_curve_style(
                1,
                main.BUN_DIRECT_CATEGORICAL_MODE,
            ),
            (
                main.BUN_DIRECT_CATEGORICAL_COLOR,
                "-",
                "D",
                3.25,
            ),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            main.combined_time_curve_style(0, "unknown")
        with self.assertRaisesRegex(ValueError, "exactly two lengths"):
            main.combined_time_curve_style(2, "ours")

    def test_combined_time_plot_rejects_incomplete_mode_coverage(self) -> None:
        trials = main.pd.DataFrame(
            [
                {
                    "ell": ell,
                    "mode": mode,
                    "time": time,
                    "max_string_error": 0.1,
                }
                for ell in (1, 2)
                for mode in ("ours", "bun-debiased")
                for time in (2, 3)
                if not (ell == 2 and mode == "bun-debiased" and time == 3)
            ]
        )
        comparison = main.PairwiseComparison(
            key="ours_vs_private_synopsis",
            modes=("ours", "bun-debiased"),
            caption="Private synopsis comparison",
            use_log_scale=False,
        )

        with self.assertRaisesRegex(
            ValueError, "ell=2, mode=bun-debiased"
        ):
            main.validate_combined_time_plot_coverage(
                trials,
                [1, 2],
                k=2,
                horizon=3,
                comparison=comparison,
            )

    def test_time_plot_orchestration_adds_one_combined_figure_per_family(
        self,
    ) -> None:
        frame = main.pd.DataFrame({"mode": ["ours"]})
        comparisons = [
            main.PairwiseComparison(
                key=key,
                modes=("ours",),
                caption=key,
                use_log_scale=False,
            )
            for key in ("synopsis", "synthetic")
        ]
        modes = main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[1, 4, 16],
            enabled_definitions={main.TIME_VARIABILITY: True},
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
            combined_time_variability_ell_values=[8, 16],
        )
        with (
            patch.object(
                main,
                "pairwise_comparison_frames",
                return_value=[
                    (comparison, frame) for comparison in comparisons
                ],
            ),
            patch.object(main, "plot_time_max_string_violin") as single,
            patch.object(
                main, "plot_combined_time_max_string_means"
            ) as combined,
        ):
            main.plot_time_variability_outputs(
                frame,
                modes,
                k=16,
                horizon=30,
                n_users=2000,
            )

        self.assertEqual(single.call_count, 6)
        self.assertEqual(
            [call.args[1] for call in single.call_args_list],
            [1, 4, 16, 1, 4, 16],
        )
        self.assertEqual(combined.call_count, 2)
        self.assertTrue(
            all(call.args[1] == [8, 16] for call in combined.call_args_list)
        )


class ParameterRunOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate_legacy_mode(self)
        isolate_output_paths(self)

    def test_paths_use_loaded_dimensions_without_creating_folders(self) -> None:
        with patch.multiple(main.config, K=99, HORIZON=999, MAX_USERS=9999):
            run_root = main.configure_run_output_paths((4,), 7, 11)
            self.assertEqual((config.K, config.HORIZON, config.MAX_USERS), (99, 999, 9999))
        self.assertEqual(run_root, self.output_root / "demo" / "k=4_T=7_n=11")
        self.assertFalse(run_root.exists())
        self.assertEqual(config.CSV_OUTPUT_DIR, run_root / "csv")
        self.assertEqual(config.DATASET_SNAPSHOT_OUTPUT_DIR, run_root / "datasets")
        self.assertEqual(config.L1_OUTPUT_DIR, run_root)

    def test_sweep_parameters_and_multi_dataset_grouping_are_preserved(self) -> None:
        with patch.object(main.config, "MULTI_DATASET_MODE", True):
            run_root = main.configure_run_output_paths((4, 8, 16), 200, 2000)
        self.assertEqual(
            run_root,
            self.output_root / "demo" / "multi_dataset" / "k=4,8,16_T=200_n=2000",
        )
        self.assertFalse(run_root.exists())

    def test_cleanup_removes_empty_families_only_in_current_run(self) -> None:
        previous_run = main.configure_run_output_paths((4,), 30, 2000)
        previous_figure = previous_run / "L_inf_private_synopsis" / "error_previous.png"
        previous_figure.parent.mkdir(parents=True)
        previous_figure.write_bytes(b"previous")
        active_run = main.configure_run_output_paths((8,), 30, 2000)
        for family in ("L_inf", "L_1", "L_inf_private_synopsis", "L_1_private_synopsis"):
            (active_run / family).mkdir(parents=True)
        (active_run / "L_inf_private_synopsis" / "error_obsolete.png").write_bytes(b"old")
        notes = active_run / "L_1" / "notes.txt"
        notes.write_text("preserve", encoding="utf-8")
        main.clear_error_figure_outputs()
        self.assertEqual({path.name for path in active_run.iterdir()}, {"L_1"})
        self.assertEqual(notes.read_text(encoding="utf-8"), "preserve")
        self.assertEqual(previous_figure.read_bytes(), b"previous")

    def test_fixed_and_k_sweep_keep_snapshots_in_actual_parameter_run(self) -> None:
        data = main.np.zeros((2, 3), dtype=main.np.uint8)
        loader = main.DatasetLoaderSpec(load=Mock(), snapshot_loaded_data=True)
        modes = main.ExperimentModes(
            ell_values=[1], time_variability_ell_values=[], enabled_definitions={},
            compute_max_time_max_string=True, compute_average_time_max_string=False,
        )
        for mode, k_values, run_name in (
            ("fixed_k", (1,), "k=1_T=3_n=2"),
            ("k_sweep", (1, 2), "k=1,2_T=3_n=2"),
        ):
            with (
                self.subTest(mode=mode),
                patch.multiple(config, EXPERIMENT_MODE=mode, K=1, HORIZON=300, MAX_USERS=2000),
                patch.object(main, "validate_config"),
                patch.object(main, "get_datasets", return_value=([data], 2, 3)),
                patch.object(main, "get_dataset_loader", return_value=loader),
                patch.object(main, "get_experiment_modes", return_value=modes),
                patch.object(main, "configured_k_sweep_values", return_value=k_values),
                patch.object(main, "is_categorical_experiment", return_value=False),
                patch.object(main, "run_error_experiment") as run_fixed,
                patch.object(main, "run_k_sweep_experiment") as run_sweep,
                patch("builtins.print"),
            ):
                main.main()
                run_root = self.output_root / "demo" / run_name
                self.assertEqual(config.OUTPUT_DIR, run_root)
                self.assertEqual({path.name for path in run_root.iterdir()}, {"datasets"})
                main.np.testing.assert_array_equal(
                    main.pd.read_csv(run_root / "datasets" / "dataset_1.csv").to_numpy(), data,
                )
                if mode == "fixed_k":
                    run_fixed.assert_called_once_with([data], 2, 3, modes)
                    run_sweep.assert_not_called()
                else:
                    run_sweep.assert_called_once_with([data], 2, 3, k_values=k_values)
                    run_fixed.assert_not_called()


class MainValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate_legacy_mode(self)
        # Runtime config is intentionally user-editable. Keep binary validation
        # tests independent from a locally selected categorical dataset.
        binary_config = patch.multiple(
            main.config,
            DATASET_MODE="demo",
            DATASET_LOADER=None,
        )
        binary_config.start()
        self.addCleanup(binary_config.stop)

    def test_legacy_demo_snapshot_helper_delegates(self) -> None:
        datasets = [main.np.zeros((1, 1), dtype=main.np.uint8)]
        expected = (Path("dataset_1.csv"),)
        with patch.object(
            main,
            "save_dataset_snapshots",
            return_value=expected,
        ) as save_snapshots:
            result = main.save_demo_datasets(datasets)

        self.assertEqual(result, expected)
        save_snapshots.assert_called_once_with(datasets)

    def test_snapshot_capability_replaces_the_previous_collection(self) -> None:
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

        loader = main.DatasetLoaderSpec(
            load=Mock(),
            snapshot_loaded_data=True,
        )
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(
                main.config, "DATASET_SNAPSHOT_OUTPUT_DIR", output_dir
            ),
        ):
            saved = main.save_dataset_snapshots(datasets)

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
            main.save_dataset_snapshots(replacement)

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

    def test_loader_without_snapshot_capability_leaves_files_untouched(
        self,
    ) -> None:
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

        loader = main.DatasetLoaderSpec(
            load=Mock(),
            snapshot_loaded_data=False,
        )
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(
                main.config, "DATASET_SNAPSHOT_OUTPUT_DIR", output_dir
            ),
        ):
            saved = main.save_dataset_snapshots(
                [main.np.ones((1, 1), dtype=main.np.uint8)]
            )

        self.assertEqual(saved, ())
        self.assertEqual(existing.read_text(encoding="utf-8"), "original\n")

    def test_main_exports_the_loaded_collection_when_configured(self) -> None:
        datasets = [main.np.zeros((2, 3), dtype=main.np.uint8)]
        modes = Mock(enabled_definitions={}, ell_values=[1])
        with (
            patch.object(main, "validate_config"),
            patch.object(
                main, "configured_experiment_mode", return_value="fixed_k"
            ),
            patch.object(
                main, "get_datasets", return_value=(datasets, 2, 3)
            ),
            patch.object(main, "get_experiment_modes", return_value=modes),
            patch.object(main, "save_dataset_snapshots") as save_datasets,
            patch.object(main, "clear_error_figure_outputs"),
            patch.object(main, "configure_run_output_paths"),
            patch.object(main, "run_error_experiment"),
        ):
            main.main()

        save_datasets.assert_called_once_with(datasets)

    def test_get_data_does_not_create_output_directories(self) -> None:
        output_dir = Mock()
        synopsis_dir = Mock()
        synthetic_dir = Mock()
        l1_output_dir = Mock()
        l1_synopsis_dir = Mock()
        l1_synthetic_dir = Mock()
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
            patch.object(main.config, "L1_OUTPUT_DIR", l1_output_dir),
            patch.object(
                main.config,
                "L1_PRIVATE_SYNOPSIS_OUTPUT_DIR",
                l1_synopsis_dir,
            ),
            patch.object(
                main.config,
                "L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
                l1_synthetic_dir,
            ),
            patch.object(main.config, "CSV_OUTPUT_DIR", csv_dir),
            patch.object(main.config, "SAVE_CSV_RESULTS", True),
            patch.object(main.config, "K", 1),
            patch.object(main.config, "HORIZON", 1),
            patch.object(
                main,
                "load_with_dataset_loader",
                return_value=main.np.zeros((2, 1), dtype=main.np.uint8),
            ),
        ):
            main.get_data()

        for directory in (
            output_dir, synopsis_dir, synthetic_dir, l1_output_dir,
            l1_synopsis_dir, l1_synthetic_dir, csv_dir,
        ):
            directory.mkdir.assert_not_called()

    def test_get_data_accepts_a_custom_translation_layer(self) -> None:
        calls: list[tuple[int, int | None]] = []

        def translate(*, seed: int, horizon: int | None):
            calls.append((seed, horizon))
            return main.np.array(
                [[0, 1, 0], [1, 0, 1]], dtype=main.np.uint8
            )

        loader = main.DatasetLoaderSpec(load=translate)
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main.config, "HORIZON", 2),
            patch.object(main.config, "MAX_USERS", None),
            patch.object(main.config, "K", 1),
            patch.object(main.config, "SAVE_CSV_RESULTS", False),
            patch.object(main.config, "OUTPUT_DIR", Mock()),
            patch.object(main.config, "PRIVATE_SYNOPSIS_OUTPUT_DIR", Mock()),
            patch.object(
                main.config, "PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR", Mock()
            ),
            patch.object(main.config, "L1_OUTPUT_DIR", Mock()),
            patch.object(
                main.config, "L1_PRIVATE_SYNOPSIS_OUTPUT_DIR", Mock()
            ),
            patch.object(
                main.config,
                "L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR",
                Mock(),
            ),
        ):
            data, n_users, horizon = main.get_data(seed=29)

        main.np.testing.assert_array_equal(
            data,
            main.np.array([[0, 1], [1, 0]], dtype=main.np.uint8),
        )
        self.assertEqual((n_users, horizon), (2, 2))
        self.assertEqual(calls, [(29, 2)])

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

        unsupported = main.DatasetLoaderSpec(
            load=lambda *, seed, horizon: main.np.zeros((2, 2)),
            supports_independent_draws=False,
        )
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", unsupported),
        ):
            with self.assertRaisesRegex(ValueError, "independent draws"):
                main.validate_config()

        supported = main.DatasetLoaderSpec(
            load=lambda *, seed, horizon: main.np.zeros((2, 2)),
            supports_independent_draws=True,
        )
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", True),
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", supported),
        ):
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
        self.assertIn(
            r"\operatorname{avg}_{r\in\mathrm{trials}}",
            main.AVERAGE_TRIALS_REST_MAX_FORMULA,
        )
        self.assertLess(
            main.AVERAGE_TRIALS_REST_MAX_FORMULA.index(
                r"\operatorname{avg}_{r\in\mathrm{trials}}"
            ),
            main.AVERAGE_TRIALS_REST_MAX_FORMULA.index(
                r"\max_{k\leq t\leq T}"
            ),
        )
        self.assertIn(
            r"\max_{s,\,|s|=\ell}",
            main.AVERAGE_TRIALS_REST_MAX_FORMULA,
        )
        if config.MULTI_DATASET_MODE:
            expected_time_formula = (
                r"$B_{r,t,\ell}=\text{avg}_{d\in\text{datasets}}\,"
                r"\max_{s,\,|s|=\ell}\frac{1}{n}|e_{r,d,s}^{t}|,"
                r"\quad \ell=8$"
            )
            self.assertIn(
                r"\text{avg}_{d\in\text{datasets}}",
                main.AVERAGE_TRIALS_REST_MAX_FORMULA,
            )
        else:
            expected_time_formula = (
                r"$B_{r,t,\ell}=\max_{s,\,|s|=\ell}"
                r"\frac{1}{n}|e_{r,s}^{t}|,\quad \ell=8$"
            )
        self.assertEqual(
            main.time_max_string_formula(8), expected_time_formula
        )
        for multiple_datasets in (False, True):
            with self.subTest(multiple_datasets=multiple_datasets):
                with patch.object(main.config, "MULTI_DATASET_MODE", multiple_datasets):
                    formula = main.pattern_error_formula()
                self.assertIn(r"\operatorname{avg}_{\mathrm{trials}}", formula)
                self.assertIn(r"\max_{k\leq t\leq T}", formula)
                self.assertNotIn(r"\operatorname{avg}_{k\leq t\leq T}", formula)
                self.assertIn(r"|s|=\ell", formula)
                self.assertIn(r"\in I_j", formula)
                self.assertIn(r"\left\{", formula)
                self.assertIn(r"\right\}", formula)
                subscript = "r,d,s" if multiple_datasets else "r,s"
                self.assertIn(
                    rf"\frac{{1}}{{n}}|e_{{{subscript}}}^{{t}}|\in I_j", formula
                )
                self.assertEqual(formula.count(r"\frac{1}{n}"), 1)
                self.assertNotIn(r"\widehat f", formula)
                self.assertNotIn("successful", formula)
                if multiple_datasets:
                    self.assertIn("datasets", formula)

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

        self.assertEqual(ell_values, [4, 8, 16])

    def test_default_time_variability_lengths_use_quarter_half_and_k(
        self,
    ) -> None:
        with (
            patch.object(main.config, "TIME_VARIABILITY_ELL_VALUES", None),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            ell_values = main.time_variability_ell_values(10)

        self.assertEqual(ell_values, [2, 5, 10])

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

    def test_combined_time_lengths_default_to_half_k_and_k(self) -> None:
        with (
            patch.object(
                main.config,
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            self.assertEqual(
                main.combined_time_variability_ell_values(16), [8, 16]
            )
            self.assertEqual(
                main.combined_time_variability_ell_values(5), [2, 5]
            )
            self.assertEqual(
                main.combined_time_variability_ell_values(1), []
            )

        with (
            patch.object(
                main.config,
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            self.assertEqual(
                main.combined_time_variability_ell_values(12), [4, 12]
            )

    def test_combined_time_lengths_are_strictly_configurable(self) -> None:
        with (
            patch.object(
                main.config,
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                [12, 3],
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            self.assertEqual(
                main.combined_time_variability_ell_values(12), [12, 3]
            )

        invalid_cases = (
            ([], "two-value list"),
            ([1], "two-value list"),
            ([1, 2, 3], "two-value list"),
            ([2, 2], "distinct"),
            ([True, 2], "integers"),
            ([1.5, 2], "integers"),
            (["1", 2], "integers"),
            ([0, 2], "contained"),
            ([1, 13], "contained"),
        )
        for values, message in invalid_cases:
            with self.subTest(values=values):
                with (
                    patch.object(
                        main.config,
                        "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                        values,
                    ),
                    patch.object(
                        main.config,
                        "private_synopsis_plot_options",
                        ["algorithm_1_ours"],
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        main.combined_time_variability_ell_values(12)

        with (
            patch.object(
                main.config,
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                [3, 5],
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "not processed"):
                main.combined_time_variability_ell_values(5)

    def test_combined_lengths_extend_metrics_without_extra_single_plots(
        self,
    ) -> None:
        modes = main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[1, 4, 16],
            enabled_definitions={main.TIME_VARIABILITY: True},
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
            combined_time_variability_ell_values=[8, 16],
        )

        self.assertEqual(modes.time_variability_ell_values, [1, 4, 16])
        self.assertEqual(
            modes.combined_time_variability_ell_values, [8, 16]
        )
        self.assertEqual(modes.evaluated_time_ell_values, [1, 4, 8, 16])

    def test_combined_time_scale_settings_are_strict(self) -> None:
        with patch.object(main.config, "COMBINED_TIME_Y_SCALE", " LOG "):
            self.assertEqual(main.combined_time_scale_settings(), "log")

        invalid_cases = (
            ("COMBINED_TIME_Y_SCALE", None, "must be a string"),
            ("COMBINED_TIME_Y_SCALE", "sqrt", "linear.*log"),
            ("COMBINED_TIME_Y_SCALE", "symlog", "linear.*log"),
        )
        for setting, value, message in invalid_cases:
            with self.subTest(setting=setting, value=value):
                with patch.object(main.config, setting, value):
                    with self.assertRaisesRegex(ValueError, message):
                        main.combined_time_scale_settings()

    def test_combined_time_log_axis_uses_decimal_125_ticks(self) -> None:
        limits, ticks, labels = main.combined_time_log_axis_spec(
            main.np.array([0.17, 143.0])
        )

        expected_ticks = [
            0.2,
            0.5,
            1.0,
            2.0,
            5.0,
            10.0,
            20.0,
            50.0,
            100.0,
        ]
        main.np.testing.assert_allclose(ticks, expected_ticks)
        self.assertEqual(
            labels,
            ["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100"],
        )
        self.assertGreater(0.17, limits[0])
        self.assertLess(143.0, limits[1])
        self.assertGreater(limits[0], 0.1)
        self.assertLess(limits[1], 200.0)

        _, subunit_ticks, subunit_labels = (
            main.combined_time_log_axis_spec(
                main.np.array([0.0017, 0.007])
            )
        )
        main.np.testing.assert_allclose(subunit_ticks, [0.002, 0.005])
        self.assertEqual(subunit_labels, ["0.002", "0.005"])

    def test_combined_time_log_axis_widens_only_narrow_ranges(self) -> None:
        for values in ([0.25, 0.25], [0.21, 0.24]):
            with self.subTest(values=values):
                limits, ticks, labels = main.combined_time_log_axis_spec(
                    main.np.array(values)
                )
                self.assertGreaterEqual(len(ticks), 2)
                self.assertEqual(len(ticks), len(labels))
                self.assertGreater(min(values), limits[0])
                self.assertLess(max(values), limits[1])

    def test_combined_time_log_axis_rejects_zero_without_shifting_it(self) -> None:
        with patch.object(main.config, "COMBINED_TIME_Y_SCALE", "log"):
            with self.assertRaisesRegex(
                ValueError, "strictly positive.*use 'linear'"
            ):
                main.apply_combined_time_axis_scale(
                    Mock(), main.np.array([0.0, 1.0])
                )

    def test_pattern_error_distribution_lengths_are_strict(self) -> None:
        for invalid_k in (True, 0, 1.5):
            with self.subTest(k=invalid_k):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    main.pattern_error_distribution_ell_values(invalid_k)

        with (
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            self.assertEqual(
                main.pattern_error_distribution_ell_values(12), [3, 6, 12]
            )
            self.assertEqual(
                main.pattern_error_distribution_ell_values(10), [2, 5, 10]
            )
            self.assertEqual(
                main.pattern_error_distribution_ell_values(16), [4, 8, 16]
            )

        with (
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            self.assertEqual(
                main.pattern_error_distribution_ell_values(12), [2, 4, 12]
            )

        with (
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            self.assertEqual(
                main.pattern_error_distribution_ell_values(1), [1]
            )
            self.assertEqual(
                main.pattern_error_distribution_ell_values(2), [2]
            )
            self.assertEqual(
                main.pattern_error_distribution_ell_values(3), [2, 3]
            )

        with (
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                [8, 2],
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            self.assertEqual(
                main.pattern_error_distribution_ell_values(12), [2, 8]
            )

        invalid_cases = (
            ([], "nonempty list"),
            ([2, 2], "duplicates"),
            ([True], "integers"),
            ([1.5], "integers"),
            ([0], "contained"),
            ([13], "contained"),
        )
        for values, message in invalid_cases:
            with self.subTest(values=values):
                with (
                    patch.object(
                        main.config,
                        "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                        values,
                    ),
                    patch.object(
                        main.config,
                        "private_synopsis_plot_options",
                        ["algorithm_1_ours"],
                    ),
                ):
                    with self.assertRaisesRegex(ValueError, message):
                        main.pattern_error_distribution_ell_values(12)

        with (
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                [3],
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["our_private_synopsis"],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "not processed"):
                main.pattern_error_distribution_ell_values(5)

    def test_pattern_error_distribution_bin_count_must_be_positive_integer(self) -> None:
        for value in (True, 0, -1, 2.5):
            with self.subTest(value=value):
                with patch.object(
                    main.config, "PATTERN_ERROR_DISTRIBUTION_BINS", value
                ):
                    with self.assertRaisesRegex(ValueError, "positive integer"):
                        main.validate_config()

        with patch.object(main.config, "PATTERN_ERROR_DISTRIBUTION_BINS", 501):
            main.validate_config()

    def test_pattern_error_distribution_can_be_the_only_metric(self) -> None:
        with (
            patch.object(main.config, "K", 5),
            patch.object(main.config, "ELL_VALUES", [1]),
            patch.object(
                main.config, "EVALUATE_AVERAGE_TRIALS_REST_MAX", False
            ),
            patch.object(main.config, "EVALUATE_TRIAL_VARIABILITY", False),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", False),
            patch.object(
                main.config, "EVALUATE_PATTERN_ERROR_DISTRIBUTION", True
            ),
            patch.object(
                main.config,
                "PATTERN_ERROR_DISTRIBUTION_ELL_VALUES",
                None,
            ),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours"],
            ),
        ):
            modes = main.get_experiment_modes()

        self.assertEqual(modes.pattern_error_ell_values, [2, 3, 5])
        self.assertEqual(modes.evaluated_length_ell_values, [])
        self.assertFalse(modes.compute_max_time_max_string)
        self.assertFalse(modes.compute_average_time_max_string)
        self.assertTrue(
            modes.enabled_definitions[main.PATTERN_ERROR_DISTRIBUTION]
        )

    def test_fixed_k_core_evaluates_union_of_time_plot_lengths(self) -> None:
        data = main.np.zeros((2, 3), dtype=main.np.uint8)
        modes = main.ExperimentModes(
            ell_values=[],
            time_variability_ell_values=[1],
            enabled_definitions={main.TIME_VARIABILITY: True},
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
            combined_time_variability_ell_values=[2, 3],
        )
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(main.config, "N_TRIALS", 1),
            patch.object(main, "suffix_histograms", return_value={}),
            patch.object(
                main,
                "run_algorithm_1",
                return_value={"name": "Algorithm 1 (ours)"},
            ),
            patch.object(
                main,
                "evaluate_error_metrics",
                return_value=Mock(by_length=[], by_time=[]),
            ) as evaluate,
            patch.object(main, "privacy_table", return_value=main.pd.DataFrame()),
            patch("builtins.print"),
        ):
            main._run_error_experiment_for_k(
                [data],
                n_users=2,
                horizon=3,
                modes=modes,
                k=3,
                seed_grid=main.k_sweep_mechanism_seed_grid(7, 3, 1, 1),
                evaluation_modes=("ours",),
                present_fixed_outputs=False,
            )

        self.assertEqual(
            evaluate.call_args.kwargs["time_ell_values"], [1, 2, 3]
        )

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
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                None,
            ),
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
        self.assertEqual(
            modes.combined_time_variability_ell_values, [2, 5]
        )
        self.assertEqual(modes.evaluated_time_ell_values, [1, 2, 5])

    def test_disabled_time_variability_ignores_combined_configuration(
        self,
    ) -> None:
        with (
            patch.object(main.config, "K", 4),
            patch.object(main.config, "ELL_VALUES", [1]),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", False),
            patch.object(
                main.config,
                "EVALUATE_AVERAGE_TRIALS_REST_MAX",
                True,
            ),
            patch.object(
                main.config,
                "COMBINED_TIME_VARIABILITY_ELL_VALUES",
                "invalid but disabled",
            ),
        ):
            modes = main.get_experiment_modes()

        self.assertEqual(modes.time_variability_ell_values, [])
        self.assertEqual(modes.combined_time_variability_ell_values, [])
        self.assertEqual(modes.evaluated_time_ell_values, [])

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
            patch.object(main, "load_with_dataset_loader") as load_dataset,
        ):
            with self.assertRaisesRegex(ValueError, "positive integer"):
                main.main()
            load_dataset.assert_not_called()

    def test_rejects_invalid_delta_before_loading_data(self) -> None:
        with (
            patch.object(main.config, "DELTA", 1.0),
            patch.object(main, "load_with_dataset_loader") as load_dataset,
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
            patch.object(main, "load_with_dataset_loader") as load_dataset,
        ):
            with self.assertRaisesRegex(
                ValueError, "RAW_BASELINE_ESTIMAND"
            ):
                main.main()
            load_dataset.assert_not_called()


class KSweepTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate_legacy_mode(self)
        # K-sweep tests in this class cover the binary orchestration path; the
        # categorical path has its own explicit test class below.
        binary_config = patch.multiple(
            main.config,
            DATASET_MODE="demo",
            DATASET_LOADER=None,
        )
        binary_config.start()
        self.addCleanup(binary_config.stop)

    @staticmethod
    def seed_grid_states(seed_grid) -> tuple[tuple[int, ...], ...]:
        """Return a compact, comparable fingerprint for a seed grid."""

        return tuple(
            tuple(int(value) for value in seed.generate_state(4))
            for dataset in seed_grid
            for trial in dataset
            for seed in trial
        )

    @staticmethod
    def point_result(k: int, modes: tuple[str, ...]):
        algorithms = {
            "ours": "Algorithm 1 (ours)",
            "bun-debiased": (
                "Bun fixed-window private synopsis (potentially negative)"
            ),
            "bun-raw": (
                "Bun fixed-window private synthetic dataset "
                "(padding included)"
            ),
            "our-private-synopsis": "Sparse private synopsis (ours)",
        }
        estimators = {
            "ours": "released count",
            "bun-debiased": "padding-subtracted count",
            "bun-raw": "released padded count",
            "our-private-synopsis": "released count",
        }
        rows = [
            {
                "algorithm": algorithms[mode],
                "estimator": estimators[mode],
                "mode": mode,
                "definition": main.AVERAGE_TRIALS_REST_MAX,
                "ell": k,
                "normalized_error": float(k) / 100,
                "n_scaled_error": float(k),
                "successful_trials": 2,
            }
            for mode in modes
        ]
        return main.ErrorExperimentResult(
            error_by_length_trials=main.pd.DataFrame(rows),
            error_by_time_trials=main.pd.DataFrame(),
            error_by_length_summary=main.pd.DataFrame(rows),
            trial_variability_summary=main.pd.DataFrame(),
            tracking=main.pd.DataFrame(
                {
                    "algorithm": ["fresh mechanism"],
                    "trial": [0],
                    "succeeded": [True],
                }
            ),
            privacy=main.pd.DataFrame(
                {"algorithm": ["fresh mechanism"], "rho": [0.05]}
            ),
        )

    def test_experiment_mode_is_normalized_and_validated(self) -> None:
        for value, expected in (
            ("fixed_k", main.FIXED_K_MODE),
            (" K_SwEeP ", main.K_SWEEP_MODE),
        ):
            with self.subTest(value=value):
                with patch.object(main.config, "EXPERIMENT_MODE", value):
                    self.assertEqual(
                        main.configured_experiment_mode(), expected
                    )

        for invalid in (None, True, 2, "range", ""):
            with self.subTest(invalid=invalid):
                with patch.object(
                    main.config, "EXPERIMENT_MODE", invalid
                ):
                    with self.assertRaisesRegex(
                        ValueError, "fixed_k.*k_sweep"
                    ):
                        main.configured_experiment_mode()

    def test_k_sweep_values_require_a_nonempty_unique_integer_list(
        self,
    ) -> None:
        invalid_cases = (
            ([], "nonempty list"),
            ((1, 2), "nonempty list"),
            ([2, 2], "duplicates"),
            ([True], "positive integers"),
            ([main.np.bool_(False)], "positive integers"),
            ([1.5], "positive integers"),
            (["2"], "positive integers"),
            ([0], "positive integers"),
            ([-1], "positive integers"),
        )
        for values, message in invalid_cases:
            with self.subTest(values=values):
                with patch.object(main.config, "K_SWEEP_VALUES", values):
                    with self.assertRaisesRegex(ValueError, message):
                        main.configured_k_sweep_values()

    def test_k_sweep_values_are_sorted_and_bounded_by_horizon(self) -> None:
        values = [5, 1, 3]
        with patch.object(main.config, "K_SWEEP_VALUES", values):
            self.assertEqual(
                main.configured_k_sweep_values(horizon=5), (1, 3, 5)
            )
            with self.assertRaisesRegex(ValueError, r"1, \.\.\., 4"):
                main.configured_k_sweep_values(horizon=4)

        self.assertEqual(values, [5, 1, 3])

    def test_none_k_sweep_values_select_ten_around_log2_n(self) -> None:
        with patch.object(main.config, "K_SWEEP_VALUES", None):
            self.assertIsNone(main.configured_k_sweep_values())
            self.assertEqual(
                main.configured_k_sweep_values(
                    horizon=50,
                    n_users=2000,
                ),
                tuple(range(3, 13)),
            )
            self.assertEqual(
                main.configured_k_sweep_values(
                    horizon=5,
                    n_users=2000,
                ),
                tuple(range(1, 6)),
            )

    def test_sweep_values_are_validated_only_in_sweep_mode(self) -> None:
        with (
            patch.object(main.config, "EXPERIMENT_MODE", "fixed_k"),
            patch.object(main.config, "K_SWEEP_VALUES", []),
        ):
            main.validate_config()

        with (
            patch.object(main.config, "EXPERIMENT_MODE", "k_sweep"),
            patch.object(main.config, "K_SWEEP_VALUES", []),
        ):
            with self.assertRaisesRegex(ValueError, "nonempty list"):
                main.validate_config()

    def test_k_sweep_seed_grids_are_reproducible_distinct_and_order_free(
        self,
    ) -> None:
        k_values = (2, 5, 3)

        def fingerprints(order):
            return {
                k: self.seed_grid_states(
                    main.k_sweep_mechanism_seed_grid(2025, k, 2, 2)
                )
                for k in order
            }

        forward = fingerprints(k_values)
        reverse = fingerprints(reversed(k_values))

        self.assertEqual(forward, reverse)
        all_streams = [
            stream
            for k in k_values
            for stream in forward[k]
        ]
        self.assertEqual(len(all_streams), 3 * 2 * 2 * len(k_values))
        self.assertEqual(len(set(all_streams)), len(all_streams))
        self.assertNotEqual(forward[2], forward[3])

    def test_fixed_k_seed_layout_remains_backward_compatible(self) -> None:
        [grid] = main.mechanism_seed_grid(2025, n_trials=2, dataset_count=1)
        legacy = main.np.random.SeedSequence(2025).spawn(6)
        expected = [
            (legacy[0], legacy[1], legacy[4]),
            (legacy[2], legacy[3], legacy[5]),
        ]

        self.assertEqual(
            self.seed_grid_states([expected]),
            self.seed_grid_states([grid]),
        )

    def test_selected_sweep_modes_union_is_deduplicated_without_merging_families(
        self,
    ) -> None:
        with (
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                [
                    "algorithm_1_ours",
                    "bun_et_al_debiased",
                    "our_private_synopsis",
                ],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["bun_et_al_padding_included", "algorithm_1_ours"],
            ),
            patch.object(
                main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"
            ),
        ):
            comparisons = main.pairwise_comparisons()
            selected = main.selected_k_sweep_modes()

        self.assertEqual(
            [comparison.key for comparison in comparisons],
            [
                "ours_vs_private_synopsis",
                "ours_vs_private_synthetic_data",
            ],
        )
        self.assertEqual(
            comparisons[0].modes,
            ("ours", "bun-debiased", "our-private-synopsis"),
        )
        self.assertEqual(comparisons[1].modes, ("bun-raw", "ours"))
        self.assertEqual(
            selected,
            ("ours", "bun-debiased", "our-private-synopsis", "bun-raw"),
        )

    def test_run_k_sweep_restarts_each_sorted_point_and_aggregates_outputs(
        self,
    ) -> None:
        datasets = [main.np.zeros((3, 6), dtype=main.np.uint8)]
        selected_modes = ("ours", "bun-debiased", "bun-raw")

        def run_point(*args, **kwargs):
            return self.point_result(kwargs["k"], selected_modes)

        with (
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(main.config, "N_TRIALS", 2),
            patch.object(main.config, "RANDOM_SEED", 31415),
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours", "bun_et_al_debiased"],
            ),
            patch.object(
                main.config,
                "synthetic_dataset_plot_options",
                ["bun_et_al_padding_included", "algorithm_1_ours"],
            ),
            patch.object(
                main, "_run_error_experiment_for_k", side_effect=run_point
            ) as run_error,
            patch.object(main, "csv_k_sweep_results") as save_csv,
            patch.object(main, "plot_error_by_k") as plot_error,
            patch("builtins.print"),
        ):
            result = main.run_k_sweep_experiment(
                datasets,
                n_users=3,
                horizon=6,
                k_values=(4, 2),
            )

        self.assertEqual(run_error.call_count, 2)
        self.assertEqual(
            [call.kwargs["k"] for call in run_error.call_args_list], [2, 4]
        )
        sweep_modes = []
        seed_fingerprints = []
        for call, k in zip(run_error.call_args_list, (2, 4)):
            self.assertIs(call.args[0], datasets)
            self.assertEqual(call.args[1:3], (3, 6))
            modes = call.args[3]
            sweep_modes.append(modes)
            self.assertEqual(modes.ell_values, [k])
            self.assertEqual(modes.time_variability_ell_values, [])
            self.assertFalse(modes.combined_time_variability_ell_values)
            self.assertEqual(modes.evaluated_time_ell_values, [])
            self.assertEqual(
                modes.enabled_definitions,
                {
                    main.AVERAGE_TRIALS_REST_MAX: True,
                    main.TRIAL_VARIABILITY: False,
                    main.TIME_VARIABILITY: False,
                },
            )
            self.assertTrue(modes.compute_max_time_max_string)
            self.assertFalse(modes.compute_average_time_max_string)
            self.assertEqual(call.kwargs["evaluation_modes"], selected_modes)
            self.assertFalse(call.kwargs["present_fixed_outputs"])
            actual_seeds = self.seed_grid_states(call.kwargs["seed_grid"])
            expected_seeds = self.seed_grid_states(
                main.k_sweep_mechanism_seed_grid(31415, k, 2, 1)
            )
            self.assertEqual(actual_seeds, expected_seeds)
            seed_fingerprints.append(actual_seeds)

        self.assertIsNot(sweep_modes[0], sweep_modes[1])
        self.assertNotEqual(seed_fingerprints[0], seed_fingerprints[1])
        for frame in (
            result.error_by_k_trials,
            result.error_by_k_summary,
        ):
            self.assertEqual(frame["k"].to_list(), [2, 2, 2, 4, 4, 4])
            self.assertEqual(set(frame["ell"]), {2, 4})
        self.assertEqual(result.tracking["k"].to_list(), [2, 4])
        self.assertEqual(result.privacy["k"].to_list(), [2, 4])
        save_csv.assert_called_once_with(result, 6, 3)
        self.assertEqual(plot_error.call_count, 2)
        plotted_mode_sets = [
            set(call.args[0]["mode"])
            for call in plot_error.call_args_list
        ]
        self.assertEqual(
            plotted_mode_sets,
            [
                {"ours", "bun-debiased"},
                {"ours", "bun-raw"},
            ],
        )
        self.assertTrue(
            all(call.args[1] == (2, 4) for call in plot_error.call_args_list)
        )

    def test_explicit_sweep_values_use_the_same_strict_validation(self) -> None:
        invalid_cases = (
            ((), "nonempty"),
            ((2, 2), "duplicates"),
            ((True,), "positive integers"),
            ((1.5,), "positive integers"),
            ((0,), "positive integers"),
            ((5,), r"1, \.\.\., 4"),
        )
        datasets = [main.np.zeros((2, 4), dtype=main.np.uint8)]
        for values, message in invalid_cases:
            with self.subTest(values=values):
                with self.assertRaisesRegex(ValueError, message):
                    main.run_k_sweep_experiment(
                        datasets, 2, 4, k_values=values
                    )

    def test_single_k_core_does_not_run_unselected_mechanisms(self) -> None:
        data = main.np.array([[0, 1], [1, 0]], dtype=main.np.uint8)
        with (
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(main.config, "N_TRIALS", 1),
            patch.object(main, "run_algorithm_2") as run_bun,
            patch.object(
                main, "run_our_private_synopsis"
            ) as run_synopsis,
            patch("builtins.print"),
        ):
            result = main._run_error_experiment_for_k(
                [data],
                n_users=2,
                horizon=2,
                modes=main.k_sweep_experiment_modes(1),
                k=1,
                seed_grid=main.k_sweep_mechanism_seed_grid(7, 1, 1, 1),
                evaluation_modes=("ours",),
                present_fixed_outputs=False,
            )

        run_bun.assert_not_called()
        run_synopsis.assert_not_called()
        self.assertEqual(set(result.error_by_length_trials["mode"]), {"ours"})
        self.assertEqual(set(result.error_by_length_trials["ell"]), {1})
        self.assertEqual(set(result.error_by_length_summary["ell"]), {1})

    def test_k_sweep_coverage_identifies_a_failed_mode_at_one_point(
        self,
    ) -> None:
        incomplete = main.pd.DataFrame(
            {
                "k": [2, 2, 4],
                "mode": ["ours", "bun-debiased", "ours"],
            }
        )
        complete = main.pd.concat(
            [
                incomplete,
                main.pd.DataFrame({"k": [4], "mode": ["bun-debiased"]}),
            ],
            ignore_index=True,
        )
        with (
            patch.object(
                main.config,
                "private_synopsis_plot_options",
                ["algorithm_1_ours", "bun_et_al_debiased"],
            ),
            patch.object(main.config, "synthetic_dataset_plot_options", []),
        ):
            with self.assertRaisesRegex(
                ValueError, "k=4: bun-debiased"
            ):
                main.validate_k_sweep_coverage(incomplete, (2, 4))
            main.validate_k_sweep_coverage(complete, (2, 4))

    def test_failed_sweep_point_is_saved_before_plotting_is_rejected(
        self,
    ) -> None:
        datasets = [main.np.zeros((2, 4), dtype=main.np.uint8)]

        def ours_only(k: int):
            return self.point_result(k, ("ours",))

        with (
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(
                main, "selected_k_sweep_modes", return_value=(
                    "ours",
                    "bun-debiased",
                )
            ),
            patch.object(
                main,
                "_run_error_experiment_for_k",
                side_effect=lambda *args, **kwargs: ours_only(kwargs["k"]),
            ),
            patch.object(main, "csv_k_sweep_results") as save_csv,
            patch.object(main, "plot_error_by_k") as plot_error,
            patch("builtins.print"),
        ):
            with self.assertRaisesRegex(
                ValueError, "k=2: bun-debiased"
            ):
                main.run_k_sweep_experiment(
                    datasets, 2, 4, k_values=(2,)
                )

        save_csv.assert_called_once()
        plot_error.assert_not_called()

    def test_main_routes_fixed_k_mode_only_to_fixed_experiments(self) -> None:
        datasets = [main.np.zeros((2, 3), dtype=main.np.uint8)]
        modes = main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[],
            enabled_definitions={main.AVERAGE_TRIALS_REST_MAX: True},
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
        )
        with (
            patch.object(main, "validate_config"),
            patch.object(
                main, "configured_experiment_mode", return_value="fixed_k"
            ),
            patch.object(
                main, "get_datasets", return_value=(datasets, 2, 3)
            ),
            patch.object(main, "get_experiment_modes", return_value=modes),
            patch.object(main, "save_dataset_snapshots"),
            patch.object(main, "clear_error_figure_outputs"),
            patch.object(main, "configure_run_output_paths") as configure_paths,
            patch.object(main, "run_error_experiment") as run_error,
            patch.object(main, "run_k_sweep_experiment") as run_sweep,
            patch("builtins.print"),
        ):
            main.main()

        configure_paths.assert_called_once_with((config.K,), 3, 2)
        run_error.assert_called_once_with(datasets, 2, 3, modes)
        run_sweep.assert_not_called()

    def test_main_routes_k_sweep_without_constructing_fixed_modes(self) -> None:
        datasets = [main.np.zeros((2, 5), dtype=main.np.uint8)]
        with (
            patch.object(main, "validate_config"),
            patch.object(
                main, "configured_experiment_mode", return_value="k_sweep"
            ),
            patch.object(
                main, "get_datasets", return_value=(datasets, 2, 5)
            ),
            patch.object(
                main, "configured_k_sweep_values", return_value=(2, 4)
            ) as configured_values,
            patch.object(main, "get_experiment_modes") as fixed_modes,
            patch.object(main, "save_dataset_snapshots"),
            patch.object(main, "clear_error_figure_outputs"),
            patch.object(main, "configure_run_output_paths") as configure_paths,
            patch.object(main, "run_error_experiment") as run_error,
            patch.object(main, "run_k_sweep_experiment") as run_sweep,
            patch("builtins.print"),
        ):
            main.main()

        configured_values.assert_called_once_with(5, 2)
        fixed_modes.assert_not_called()
        configure_paths.assert_called_once_with((2, 4), 5, 2)
        run_error.assert_not_called()
        run_sweep.assert_called_once_with(
            datasets, 2, 5, k_values=(2, 4)
        )


class CategoricalFlowTests(unittest.TestCase):
    def setUp(self) -> None:
        isolate_legacy_mode(self)

    @staticmethod
    def loader(data):
        return main.DatasetLoaderSpec(
            load=lambda *, seed, horizon: data.copy(),
            data_kind=main.CATEGORICAL_DATA_KIND,
            alphabet=("a", "b", "c"),
        )

    @staticmethod
    def modes() -> main.ExperimentModes:
        return main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[],
            enabled_definitions={
                main.AVERAGE_TRIALS_REST_MAX: True,
                main.TRIAL_VARIABILITY: False,
                main.TIME_VARIABILITY: False,
            },
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
            pattern_error_ell_values=[1],
        )

    def test_categorical_configuration_has_one_plot_family(self) -> None:
        data = main.np.array([["a", "b"], ["c", "a"]], dtype=object)
        loader = self.loader(data)
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main.config, "private_synopsis_plot_options", "ignored"),
            patch.object(main.config, "synthetic_dataset_plot_options", []),
            patch.object(main.config, "RAW_BASELINE_ESTIMAND", "ignored"),
            patch.object(main.config, "BETA", 0.05),
        ):
            main.validate_config()
            comparisons = main.pairwise_comparisons()

        self.assertEqual(len(comparisons), 1)
        self.assertEqual(comparisons[0].key, main.CATEGORICAL_COMPARISON_KEY)
        self.assertEqual(
            comparisons[0].modes, main.CATEGORICAL_EVALUATION_MODES
        )

    def test_categorical_footers_report_padding_and_alphabet_parameters(
        self,
    ) -> None:
        data = main.np.array([["a", "b"], ["c", "a"]], dtype=object)
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", self.loader(data)),
            patch.object(main.config, "BETA", 0.07),
            patch.object(
                main,
                "_ACTIVE_CATEGORICAL_ALPHABET",
                ("a", "b", "c"),
            ),
        ):
            fixed = main.parameter_text(1, 2, 2)
            sweep = main.k_sweep_parameter_text((1, 2), 2, 2)

        for footer in (fixed, sweep):
            self.assertIn("beta=0.07", footer)
            self.assertIn("d=3", footer)

    def test_categorical_plot_data_keeps_all_three_mechanisms(self) -> None:
        data = main.np.array([["a", "b"], ["c", "a"]], dtype=object)
        loader = self.loader(data)
        frame = main.pd.DataFrame(
            [
                {
                    "algorithm": "Categorical continual mechanism",
                    "mode": main.CATEGORICAL_EVALUATION_MODE,
                },
                {
                    "algorithm": "Bun et al. through binary reduction",
                    "mode": main.BUN_BLACKBOX_CATEGORICAL_MODE,
                },
                {
                    "algorithm": "Direct categorical extension of Bun et al.",
                    "mode": main.BUN_DIRECT_CATEGORICAL_MODE,
                },
            ]
        )

        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
        ):
            [(comparison, selected)] = main.pairwise_comparison_frames(frame)

        self.assertEqual(comparison.modes, main.CATEGORICAL_EVALUATION_MODES)
        self.assertEqual(
            tuple(selected["mode"]), main.CATEGORICAL_EVALUATION_MODES
        )
        self.assertEqual(
            set(selected["algorithm"]),
            {
                "Categorical continual mechanism",
                "Bun et al. through binary reduction",
                "Direct categorical extension of Bun et al.",
            },
        )

    def test_categorical_core_runs_all_three_categorical_mechanisms(self) -> None:
        data = main.np.array(
            [["a", "b"], ["b", "b"], ["c", "a"]],
            dtype=object,
        )
        loader = self.loader(data)

        def identity_result(data, alphabet, k, rho, rng):
            del k, rho, rng
            return {
                "name": "Categorical continual mechanism",
                "mechanism": main.CATEGORICAL_EVALUATION_MODE,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        def bun_identity_result(data, alphabet, k, rho, n_pad, rng):
            del k, rho, n_pad, rng
            return {
                "name": "Bun et al. through binary reduction",
                "mechanism": main.BUN_BLACKBOX_CATEGORICAL_MODE,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        def direct_bun_identity_result(
            data,
            alphabet,
            k,
            rho,
            n_pad,
            rng,
            *,
            true_counts,
        ):
            del k, rho, n_pad, rng, true_counts
            return {
                "name": "Direct categorical extension of Bun et al.",
                "mechanism": main.BUN_DIRECT_CATEGORICAL_MODE,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        seed_grid = main.mechanism_seed_grid(8, 2, 1)

        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main.config, "N_TRIALS", 2),
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(
                main,
                "run_categorical_algorithm",
                side_effect=identity_result,
            ) as categorical,
            patch.object(
                main,
                "bun_blackbox_categorical",
                side_effect=bun_identity_result,
            ) as categorical_bun,
            patch.object(
                main,
                "run_bun_direct_categorical",
                side_effect=direct_bun_identity_result,
            ) as direct_categorical_bun,
            patch.object(main, "run_algorithm_1") as binary_ours,
            patch.object(main, "run_algorithm_2") as bun,
            patch.object(main, "run_our_private_synopsis") as synopsis,
        ):
            result = main._run_error_experiment_for_k(
                data,
                n_users=3,
                horizon=2,
                modes=self.modes(),
                k=1,
                seed_grid=seed_grid,
                evaluation_modes=main.CATEGORICAL_EVALUATION_MODES,
                present_fixed_outputs=False,
            )

        self.assertEqual(categorical.call_count, 2)
        self.assertEqual(categorical_bun.call_count, 2)
        self.assertEqual(direct_categorical_bun.call_count, 2)
        binary_ours.assert_not_called()
        bun.assert_not_called()
        synopsis.assert_not_called()
        self.assertEqual(
            set(result.error_by_length_trials["mode"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        self.assertEqual(
            set(result.error_by_length_trials["mechanism"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        self.assertTrue(
            (result.error_by_length_trials["max_time_max_string_error"] == 0).all()
        )
        self.assertEqual(
            set(result.pattern_error_distribution["mode"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        pattern_totals = result.pattern_error_distribution.groupby("mode")[
            "mean_patterns_per_dataset"
        ].sum()
        main.np.testing.assert_allclose(pattern_totals, [3.0, 3.0, 3.0])
        self.assertTrue(
            (result.pattern_error_distribution["error"] == 0).all()
        )
        self.assertEqual(len(result.tracking), 6)
        self.assertEqual(
            set(result.tracking["algorithm"]),
            {
                "Categorical continual mechanism",
                "Bun et al. through binary reduction",
                "Direct categorical extension of Bun et al.",
            },
        )
        self.assertEqual(
            set(result.tracking["mechanism"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        self.assertEqual(len(result.privacy), 3)
        self.assertTrue((result.privacy["alphabet_size"] == 3).all())

        for trial, (ours_call, bun_call, direct_call) in enumerate(
            zip(
                categorical.call_args_list,
                categorical_bun.call_args_list,
                direct_categorical_bun.call_args_list,
            )
        ):
            self.assertIs(ours_call.args[0], data)
            self.assertIs(bun_call.args[0], data)
            self.assertIs(direct_call.args[0], data)
            self.assertEqual(tuple(ours_call.args[1]), ("a", "b", "c"))
            self.assertEqual(tuple(bun_call.args[1]), ("a", "b", "c"))
            self.assertEqual(tuple(direct_call.args[1]), ("a", "b", "c"))
            self.assertEqual(ours_call.args[2:4], (1, main.config.RHO))
            self.assertEqual(bun_call.args[2:4], (1, main.config.RHO))
            self.assertEqual(direct_call.args[2:4], (1, main.config.RHO))
            self.assertEqual(
                bun_call.args[4],
                main.padding_per_bin(
                    2,
                    4,
                    main.config.RHO,
                    main.config.BETA,
                    main.config.PADDING_RULE,
                    main.config.FIXED_PADDING_PER_BIN,
                ),
            )
            self.assertEqual(
                direct_call.args[4],
                main.categorical_padding_per_bin(
                    1,
                    2,
                    main.config.RHO,
                    main.config.BETA,
                    3,
                    rule=main.config.PADDING_RULE,
                    fixed_padding=main.config.FIXED_PADDING_PER_BIN,
                ),
            )
            self.assertIn("true_counts", direct_call.kwargs)

            actual_ours = ours_call.args[4].integers(0, 2**31, size=4)
            actual_bun = bun_call.args[5].integers(0, 2**31, size=4)
            actual_direct = direct_call.args[5].integers(0, 2**31, size=4)
            expected_ours = main.np.random.default_rng(
                seed_grid[0][trial][0]
            ).integers(0, 2**31, size=4)
            expected_bun = main.np.random.default_rng(
                seed_grid[0][trial][1]
            ).integers(0, 2**31, size=4)
            expected_direct = main.np.random.default_rng(
                seed_grid[0][trial][2]
            ).integers(0, 2**31, size=4)
            main.np.testing.assert_array_equal(actual_ours, expected_ours)
            main.np.testing.assert_array_equal(actual_bun, expected_bun)
            main.np.testing.assert_array_equal(actual_direct, expected_direct)
            self.assertFalse(main.np.array_equal(actual_ours, actual_bun))
            self.assertFalse(main.np.array_equal(actual_bun, actual_direct))

    def test_main_runs_categorical_fixed_k(self) -> None:
        data = main.np.array([["a", "b"], ["c", "a"]], dtype=object)
        datasets = [data]
        loader = self.loader(data)
        modes = self.modes()
        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main, "validate_config"),
            patch.object(main, "configured_experiment_mode", return_value="fixed_k"),
            patch.object(main, "get_datasets", return_value=(datasets, 2, 2)),
            patch.object(main, "get_experiment_modes", return_value=modes),
            patch.object(main, "save_dataset_snapshots"),
            patch.object(main, "clear_error_figure_outputs"),
            patch.object(main, "configure_run_output_paths"),
            patch.object(main, "run_error_experiment") as run_error,
            patch("builtins.print"),
        ):
            main.main()

        run_error.assert_called_once_with(datasets, 2, 2, modes)

    def test_direct_categorical_failure_excludes_only_its_logical_trial(
        self,
    ) -> None:
        data = main.np.array(
            [["a", "b"], ["b", "c"], ["c", "a"]],
            dtype=object,
        )
        loader = self.loader(data)

        def result_for(data, alphabet, name, mechanism):
            return {
                "name": name,
                "mechanism": mechanism,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        direct_call = 0

        def direct_result(
            data,
            alphabet,
            k,
            rho,
            n_pad,
            rng,
            *,
            true_counts,
        ):
            nonlocal direct_call
            del k, rho, n_pad, rng, true_counts
            direct_call += 1
            if direct_call == 1:
                raise RuntimeError("expected direct failure")
            return result_for(
                data,
                alphabet,
                "Direct categorical extension of Bun et al.",
                main.BUN_DIRECT_CATEGORICAL_MODE,
            )

        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main.config, "N_TRIALS", 2),
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(
                main,
                "run_categorical_algorithm",
                side_effect=lambda data, alphabet, *args: result_for(
                    data,
                    alphabet,
                    "Categorical continual mechanism",
                    main.CATEGORICAL_EVALUATION_MODE,
                ),
            ),
            patch.object(
                main,
                "bun_blackbox_categorical",
                side_effect=lambda data, alphabet, *args: result_for(
                    data,
                    alphabet,
                    "Bun et al. through binary reduction",
                    main.BUN_BLACKBOX_CATEGORICAL_MODE,
                ),
            ),
            patch.object(
                main,
                "run_bun_direct_categorical",
                side_effect=direct_result,
            ),
            patch("builtins.print"),
        ):
            result = main._run_error_experiment_for_k(
                data,
                n_users=3,
                horizon=2,
                modes=self.modes(),
                k=1,
                seed_grid=main.mechanism_seed_grid(19, 2, 1),
                evaluation_modes=main.CATEGORICAL_EVALUATION_MODES,
                present_fixed_outputs=False,
            )

        successful = result.error_by_length_summary.set_index("mode")[
            "successful_trials"
        ]
        self.assertEqual(successful[main.CATEGORICAL_EVALUATION_MODE], 2)
        self.assertEqual(successful[main.BUN_BLACKBOX_CATEGORICAL_MODE], 2)
        self.assertEqual(successful[main.BUN_DIRECT_CATEGORICAL_MODE], 1)
        direct_tracking = result.tracking.loc[
            result.tracking["mechanism"]
            == main.BUN_DIRECT_CATEGORICAL_MODE
        ].sort_values("trial")
        self.assertEqual(list(direct_tracking["succeeded"]), [False, True])
        self.assertIn(
            "expected direct failure",
            str(direct_tracking.iloc[0]["error"]),
        )

    def test_london_categorical_mode_selects_all_three_mechanisms(self) -> None:
        data = main.np.array([[0, 1], [2, 3]], dtype=object)
        modes = self.modes()
        sentinel = object()

        with (
            patch.object(
                main.config,
                "DATASET_MODE",
                "london_smartmeter_categorical",
            ),
            patch.object(main.config, "DATASET_LOADER", None),
            patch.object(main.config, "K", 1),
            patch.object(main.config, "N_TRIALS", 1),
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(
                main,
                "_run_error_experiment_for_k",
                return_value=sentinel,
            ) as core,
        ):
            self.assertTrue(main.is_categorical_experiment())
            result = main.run_error_experiment(data, 2, 2, modes)

        self.assertIs(result, sentinel)
        self.assertEqual(
            core.call_args.kwargs["evaluation_modes"],
            main.CATEGORICAL_EVALUATION_MODES,
        )

    def test_categorical_automatic_sweep_accounts_for_bit_width(self) -> None:
        self.assertEqual(
            main.automatic_k_sweep_values(50, 2000, bits_per_category=2),
            tuple(range(1, 7)),
        )
        self.assertEqual(
            main.automatic_k_sweep_values(50, 1024, bits_per_category=3),
            (1, 2, 3, 4),
        )

    def test_categorical_k_sweep_runs_each_point(self) -> None:
        data = main.np.array(
            [["a", "b"], ["b", "c"], ["c", "a"]],
            dtype=object,
        )
        loader = self.loader(data)

        def identity_result(data, alphabet, k, rho, rng):
            del k, rho, rng
            return {
                "name": "Categorical continual mechanism",
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        def bun_identity_result(data, alphabet, k, rho, n_pad, rng):
            del k, rho, n_pad, rng
            return {
                "name": "Bun et al. through binary reduction",
                "mechanism": main.BUN_BLACKBOX_CATEGORICAL_MODE,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        def direct_bun_identity_result(
            data,
            alphabet,
            k,
            rho,
            n_pad,
            rng,
            *,
            true_counts,
        ):
            del k, rho, n_pad, rng, true_counts
            return {
                "name": "Direct categorical extension of Bun et al.",
                "mechanism": main.BUN_DIRECT_CATEGORICAL_MODE,
                "synthetic_data": data.copy(),
                "population_size": data.shape[0],
                "alphabet": tuple(alphabet),
            }

        with (
            patch.object(main.config, "DATASET_MODE", "future_source"),
            patch.object(main.config, "DATASET_LOADER", loader),
            patch.object(main.config, "N_TRIALS", 1),
            patch.object(main.config, "MULTI_DATASET_MODE", False),
            patch.object(
                main,
                "run_categorical_algorithm",
                side_effect=identity_result,
            ) as categorical,
            patch.object(
                main,
                "bun_blackbox_categorical",
                side_effect=bun_identity_result,
            ) as categorical_bun,
            patch.object(
                main,
                "run_bun_direct_categorical",
                side_effect=direct_bun_identity_result,
            ) as direct_categorical_bun,
            patch.object(main, "csv_k_sweep_results"),
            patch.object(main, "plot_error_by_k") as plot_error,
        ):
            result = main.run_k_sweep_experiment(
                data,
                n_users=3,
                horizon=2,
                k_values=(1, 2),
            )

        self.assertEqual(categorical.call_count, 2)
        self.assertEqual(categorical_bun.call_count, 2)
        self.assertEqual(direct_categorical_bun.call_count, 2)
        self.assertEqual(
            set(result.error_by_k_summary["mode"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        self.assertEqual(set(result.error_by_k_summary["k"]), {1, 2})
        self.assertTrue((result.error_by_k_summary["normalized_error"] == 0).all())
        self.assertEqual(
            set(result.l1_error_by_k_summary["mode"]),
            set(main.CATEGORICAL_EVALUATION_MODES),
        )
        self.assertEqual(set(result.l1_error_by_k_summary["k"]), {1, 2})
        self.assertTrue(
            (result.l1_error_by_k_summary["normalized_error"] == 0).all()
        )
        self.assertEqual(plot_error.call_count, 2)
        self.assertNotIn("output_root", plot_error.call_args_list[0].kwargs)
        self.assertEqual(
            plot_error.call_args_list[1].kwargs["output_root"],
            config.L1_OUTPUT_DIR,
        )


if __name__ == "__main__":
    unittest.main()
