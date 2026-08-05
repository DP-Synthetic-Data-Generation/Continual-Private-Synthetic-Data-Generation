import unittest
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
        with patch.object(
            main.config, "RAW_BASELINE_ESTIMAND", "normalized-count"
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


class MainValidationTests(unittest.TestCase):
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
        with patch.object(
            main.config, "TIME_VARIABILITY_ELL_VALUES", None
        ):
            ell_values = main.time_variability_ell_values(16)

        self.assertEqual(ell_values, [3, 8, 15])

    def test_time_variability_lengths_can_be_configured(self) -> None:
        with patch.object(
            main.config, "TIME_VARIABILITY_ELL_VALUES", [2, 6, 11]
        ):
            ell_values = main.time_variability_ell_values(12)

        self.assertEqual(ell_values, [2, 6, 11])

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
