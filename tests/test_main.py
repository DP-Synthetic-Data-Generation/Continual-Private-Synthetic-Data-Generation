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
            main.raw_error_axis_label(
                "bun-raw-proportion",
                maximum=True,
            ),
            "Maximum raw proportion error",
        )


class MainValidationTests(unittest.TestCase):
    def test_trial_variability_enables_per_trial_worst_case(self) -> None:
        with (
            patch.object(main.config, "EVALUATE_ALL_MAX", False),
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
                "EVALUATE_WORST_CASE_OVER_TIME",
                False,
            ),
            patch.object(
                main.config,
                "EVALUATE_TRIAL_VARIABILITY",
                True,
            ),
        ):
            _, enabled, compute_trial_max, _, _ = (
                main.get_experiment_modes()
            )

        self.assertTrue(enabled[main.TRIAL_VARIABILITY])
        self.assertTrue(compute_trial_max)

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
