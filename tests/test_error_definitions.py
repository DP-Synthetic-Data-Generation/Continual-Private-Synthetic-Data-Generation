import unittest

import numpy as np
import pandas as pd

from metrics import (
    ALL_AVERAGE,
    ALL_MAX,
    AVERAGE_TRIALS_MAX_TIME_AVERAGE_STRINGS,
    AVERAGE_TRIALS_REST_MAX,
    evaluate_error_metrics,
    summarize_error_by_length,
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
                [[0, 0, 0, 0], [3, -3, 0, 0], [4, -4, 0, 0]]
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

    def test_all_five_definitions(self) -> None:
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

        def value(definition: str, ell: int) -> float:
            selected = summary.loc[
                (summary["definition"] == definition)
                & (summary["ell"] == ell),
                "absolute_frequency_error",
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
            time_summary["absolute_frequency_error"], [0.3, 0.4]
        )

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


if __name__ == "__main__":
    unittest.main()
