import unittest

import numpy as np
import pandas as pd

from metrics import (
    ALL_AVERAGE,
    ALL_MAX,
    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
    AVERAGE_TRIALS_REST_MAX,
    TRIAL_VARIABILITY,
    evaluate_error_metrics,
    summarize_error_by_length,
    summarize_trial_variability,
    summarize_worst_case_over_time,
)


class ErrorDefinitionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.n_users = 10
        self.k = 2
        self.truth = {
            1: np.array([[5, 5], [5, 5], [5, 5]]),
            2: np.array(
                [[0, 0, 0, 0], [3, 2, 2, 3], [3, 2, 2, 3]]
            ),
        }
        first_differences = {
            1: np.array([[0, 0], [1, -1], [2, -2]]),
            2: np.array(
                [[0, 0, 0, 0], [3, -1, -2, 0], [4, -2, -2, 0]]
            ),
        }
        second_differences = {
            ell: (values / 2).astype(int)
            for ell, values in first_differences.items()
        }
        self.results = [
            {
                "counts": {
                    ell: self.truth[ell] + differences[ell]
                    for ell in self.truth
                }
            }
            for differences in (first_differences, second_differences)
        ]

    def test_error_definitions_and_trial_variability(self) -> None:
        length_rows: list[dict[str, object]] = []
        time_rows: list[dict[str, object]] = []
        for trial, result in enumerate(self.results):
            trial_lengths, trial_times = evaluate_error_metrics(
                result,
                self.truth,
                self.n_users,
                self.k,
                [1, 2],
                trial,
                "ours",
                True,
                True,
                True,
                True,
            )
            length_rows.extend(trial_lengths)
            time_rows.extend(trial_times)

        summary = summarize_error_by_length(
            pd.DataFrame(length_rows),
            self.n_users,
            True,
            True,
            True,
            True,
        )
        time_summary = summarize_worst_case_over_time(
            pd.DataFrame(time_rows), self.n_users
        )
        variability = summarize_trial_variability(
            pd.DataFrame(length_rows)
        )

        def value(definition: str, ell: int) -> float:
            selected = summary.loc[
                (summary["definition"] == definition)
                & (summary["ell"] == ell),
                "normalized_error",
            ]
            return float(selected.iloc[0])

        self.assertAlmostEqual(value(ALL_MAX, 1), 0.2)
        self.assertAlmostEqual(
            value(AVERAGE_TRIALS_REST_MAX, 1), 0.15
        )
        self.assertAlmostEqual(
            value(AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS, 1), 0.15
        )
        self.assertAlmostEqual(value(ALL_AVERAGE, 1), 0.1)
        np.testing.assert_allclose(
            time_summary["normalized_error"], [0.3, 0.4]
        )
        ell_one_variability = variability.loc[
            variability["ell"] == 1
        ].iloc[0]
        self.assertEqual(
            ell_one_variability["definition"],
            TRIAL_VARIABILITY,
        )
        self.assertAlmostEqual(
            ell_one_variability["mean_normalized_error"], 0.15
        )
        self.assertAlmostEqual(
            ell_one_variability["trial_variance"], 0.0025
        )
        self.assertAlmostEqual(
            ell_one_variability["trial_standard_deviation"], 0.05
        )
        self.assertAlmostEqual(
            ell_one_variability["minimum_normalized_error"], 0.10
        )
        self.assertAlmostEqual(
            ell_one_variability["q05_normalized_error"], 0.105
        )
        self.assertAlmostEqual(
            ell_one_variability["q25_normalized_error"], 0.125
        )
        self.assertAlmostEqual(
            ell_one_variability["median_normalized_error"], 0.15
        )
        self.assertAlmostEqual(
            ell_one_variability["q75_normalized_error"], 0.175
        )
        self.assertAlmostEqual(
            ell_one_variability["q95_normalized_error"], 0.195
        )
        self.assertAlmostEqual(
            ell_one_variability["maximum_normalized_error"], 0.20
        )
        self.assertEqual(
            ell_one_variability["successful_trials"], 2
        )
        self.assertIn("estimator", summary.columns)
        self.assertIn("n_scaled_error", summary.columns)
        self.assertNotIn("absolute_count_error", summary.columns)

    def test_disabled_definitions_are_not_computed(self) -> None:
        length_rows, time_rows = evaluate_error_metrics(
            self.results[0],
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "ours",
            False,
            False,
            True,
            False,
        )

        self.assertFalse(time_rows)
        self.assertEqual(len(length_rows), 2)
        self.assertIn(
            "average_time_average_string_error", length_rows[0]
        )
        self.assertNotIn("max_time_max_string_error", length_rows[0])
        self.assertNotIn(
            "max_time_average_string_error", length_rows[0]
        )

    def test_trial_variability_requires_per_trial_worst_case(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "trial": 0,
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "estimator": "estimated_count / n",
                    "ell": 1,
                }
            ]
        )

        with self.assertRaisesRegex(
            ValueError, "max_time_max_string_error"
        ):
            summarize_trial_variability(frame)

    def test_bun_postprocessing_removes_padding_after_release(self) -> None:
        n_pad = 3
        raw_counts = {
            ell: values + (1 << (self.k - ell)) * n_pad
            for ell, values in self.truth.items()
        }
        unchanged = {
            ell: values.copy() for ell, values in raw_counts.items()
        }
        result = {
            "counts": raw_counts,
            "padding_per_bin": n_pad,
            "population_size": self.n_users + (1 << self.k) * n_pad,
        }

        length_rows, time_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-debiased",
            True,
            True,
            True,
            True,
        )

        for row in length_rows:
            self.assertEqual(row["max_time_max_string_error"], 0.0)
            self.assertEqual(
                row["max_time_average_string_error"], 0.0
            )
            self.assertEqual(
                row["average_time_average_string_error"], 0.0
            )
        self.assertTrue(
            all(row["max_length_max_string_error"] == 0.0 for row in time_rows)
        )
        for ell in raw_counts:
            np.testing.assert_array_equal(raw_counts[ell], unchanged[ell])

    def test_raw_padded_mode_uses_shared_original_population_scale(self) -> None:
        n_pad = 6
        raw_counts = {
            ell: values + (1 << (self.k - ell)) * n_pad
            for ell, values in self.truth.items()
        }
        result = {
            "counts": raw_counts,
            "padding_per_bin": n_pad,
            "population_size": self.n_users + (1 << self.k) * n_pad,
        }

        length_rows, time_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-raw",
            True,
            True,
            True,
            True,
        )

        self.assertEqual(
            length_rows[0]["estimator"],
            "released_padded_count / n",
        )
        self.assertAlmostEqual(
            length_rows[0]["max_time_max_string_error"], 12 / 10
        )
        self.assertAlmostEqual(
            length_rows[1]["max_time_max_string_error"], 6 / 10
        )
        for row in time_rows:
            self.assertAlmostEqual(
                row["max_length_max_string_error"], 12 / 10
            )

    def test_paper_raw_proportion_is_available_as_a_separate_mode(self) -> None:
        n_pad = 3
        raw_counts = {
            ell: values + (1 << (self.k - ell)) * n_pad
            for ell, values in self.truth.items()
        }
        result = {
            "counts": raw_counts,
            "padding_per_bin": n_pad,
            "population_size": self.n_users + (1 << self.k) * n_pad,
        }

        length_rows, time_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-raw-proportion",
            True,
            True,
            True,
            True,
        )

        self.assertEqual(
            length_rows[0]["estimator"],
            "released_padded_count / n_star",
        )
        self.assertEqual(
            length_rows[0]["max_time_max_string_error"], 0.0
        )
        self.assertAlmostEqual(
            length_rows[1]["max_time_max_string_error"],
            3 / 110,
        )
        self.assertTrue(
            all(
                0.0 <= row["max_length_max_string_error"] <= 1.0
                for row in time_rows
            )
        )

    def test_debiased_total_may_differ_from_n(self) -> None:
        n_pad = 3
        raw_counts = self.truth[2] + n_pad
        raw_counts = raw_counts.copy()
        raw_counts[self.k - 1 :] += np.array([1, 0, 0, 0])
        result = {
            "counts": {2: raw_counts},
            "padding_per_bin": n_pad,
            "population_size": self.n_users + (1 << self.k) * n_pad + 1,
        }

        length_rows, _ = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [2],
            0,
            "bun-debiased",
            True,
            False,
            False,
            False,
        )

        self.assertEqual(
            length_rows[0]["estimator"],
            "(released_padded_count - padding_count) / n",
        )
        self.assertEqual(length_rows[0]["max_time_max_string_error"], 0.1)

    def test_rejects_inconsistent_released_population(self) -> None:
        n_pad = 3
        result = {
            "counts": {
                ell: values + (1 << (self.k - ell)) * n_pad
                for ell, values in self.truth.items()
            },
            "padding_per_bin": n_pad,
            "population_size": self.n_users + (1 << self.k) * n_pad + 1,
        }

        with self.assertRaisesRegex(
            ValueError, "sum to the released population"
        ):
            evaluate_error_metrics(
                result,
                self.truth,
                self.n_users,
                self.k,
                [1, 2],
                0,
                "bun-raw",
                True,
                False,
                False,
                False,
            )


if __name__ == "__main__":
    unittest.main()
