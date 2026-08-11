import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import config
import main


class OutputConfigurationTests(unittest.TestCase):
    def test_output_directory_is_scoped_by_dataset_mode(self) -> None:
        self.assertEqual(
            config.OUTPUT_DIR,
            config.OUTPUT_ROOT / config.DATASET_MODE.strip().lower(),
        )
        self.assertEqual(
            config.CSV_OUTPUT_DIR,
            config.OUTPUT_DIR / "csv",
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
                "Bun fixed-window private synopsis (debiased)"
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
            main.algorithm_color("Our Private Synopsis"),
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


class MainValidationTests(unittest.TestCase):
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
            patch.object(
                main.config,
                "EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS",
                False,
            ),
            patch.object(main.config, "EVALUATE_ALL_AVERAGE", False),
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
        length_formulas = (
            main.AVERAGE_TRIALS_REST_MAX_FORMULA,
            main.AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS_FORMULA,
            main.ALL_AVERAGE_FORMULA,
        )

        self.assertTrue(
            all(
                formula.startswith("$") and formula.endswith("$")
                for formula in length_formulas
            )
        )
        self.assertIn(
            r"\text{avg}_{r\in\text{trials}}",
            main.ALL_AVERAGE_FORMULA,
        )
        self.assertNotIn(r"\sum", main.ALL_AVERAGE_FORMULA)
        self.assertNotIn(r"\frac", main.ALL_AVERAGE_FORMULA)
        self.assertEqual(
            main.time_average_string_formula(8),
            r"$B_{r,t,\ell}=\text{avg}_{s,\,|s|=\ell}"
            r"|e_{r,s}^{t}|,\quad \ell=8$",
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
            patch.object(
                main.config,
                "EVALUATE_AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS",
                False,
            ),
            patch.object(main.config, "EVALUATE_ALL_AVERAGE", False),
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
