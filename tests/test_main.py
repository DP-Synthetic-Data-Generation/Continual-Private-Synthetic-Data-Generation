import unittest
from unittest.mock import patch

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
            main.algorithm_color("Bun fixed-window (debiased)"),
            "tab:blue",
        )
        self.assertEqual(
            main.algorithm_color("Bun fixed-window (padding included)"),
            "tab:cyan",
        )
        self.assertTrue(main.uses_raw_error_axis("bun-raw"))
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


class MainValidationTests(unittest.TestCase):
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
