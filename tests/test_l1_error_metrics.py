import unittest

import numpy as np

from categorical_algorithms import categorical_suffix_histograms
from metrics import evaluate_categorical_error_metrics, evaluate_error_metrics


class L1ErrorMetricTests(unittest.TestCase):
    def test_binary_l1_sums_absolute_pattern_errors_before_reducing_time(
        self,
    ) -> None:
        true_counts = {
            1: np.array(
                [
                    [5, 5],
                    [5, 5],
                ],
                dtype=np.int64,
            )
        }
        released_counts = {
            1: np.array(
                [
                    [7, 3],
                    [6, 4],
                ],
                dtype=np.int64,
            )
        }

        evaluated = evaluate_error_metrics(
            {"counts": released_counts},
            true_counts,
            n_users=10,
            k=1,
            ell_values=[1],
            trial=0,
            mode="ours",
            time_ell_values=[1],
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        )

        # The signed discrepancies cancel at both releases.  L1 must take
        # absolute values first, producing 0.4 and 0.2 rather than zero.
        np.testing.assert_array_equal(
            released_counts[1].sum(axis=1),
            true_counts[1].sum(axis=1),
        )
        [l1_length_row] = evaluated.l1_by_length
        self.assertAlmostEqual(l1_length_row["max_time_l1_error"], 0.4)
        self.assertAlmostEqual(
            l1_length_row["average_time_l1_error"], 0.3
        )
        np.testing.assert_allclose(
            [row["l1_error"] for row in evaluated.l1_by_time],
            [0.4, 0.2],
        )

        # Computing L1 alongside the established metric must not alter the
        # existing L-infinity results.
        [length_row] = evaluated.by_length
        self.assertNotIn("max_time_l1_error", length_row)
        self.assertNotIn("average_time_l1_error", length_row)
        self.assertAlmostEqual(
            length_row["max_time_max_string_error"], 0.2
        )
        self.assertAlmostEqual(
            length_row["average_time_max_string_error"], 0.15
        )
        np.testing.assert_allclose(
            [row["max_string_error"] for row in evaluated.by_time],
            [0.2, 0.1],
        )
        self.assertTrue(
            all("l1_error" not in row for row in evaluated.by_time)
        )

    def test_categorical_l1_includes_every_native_category_pattern(
        self,
    ) -> None:
        alphabet = (0, 1, 2)
        source = np.array(
            [
                [0, 0],
                [0, 0],
                [1, 1],
                [2, 2],
            ],
            dtype=np.int64,
        )
        synthetic = np.array(
            [
                [0, 1],
                [1, 1],
                [1, 2],
                [2, 2],
            ],
            dtype=np.int64,
        )
        true_counts = categorical_suffix_histograms(source, alphabet, 1)

        evaluated = evaluate_categorical_error_metrics(
            {
                "synthetic_data": synthetic,
                "population_size": 4,
                "alphabet": alphabet,
                "mechanism": "categorical",
            },
            true_counts,
            n_users=4,
            k=1,
            ell_values=[1],
            trial=0,
            mode="categorical",
            time_ell_values=[1],
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        )

        [l1_length_row] = evaluated.l1_by_length
        self.assertAlmostEqual(l1_length_row["max_time_l1_error"], 1.0)
        self.assertAlmostEqual(
            l1_length_row["average_time_l1_error"], 0.75
        )
        np.testing.assert_allclose(
            [row["l1_error"] for row in evaluated.l1_by_time],
            [0.5, 1.0],
        )

        [length_row] = evaluated.by_length
        self.assertNotIn("max_time_l1_error", length_row)
        self.assertNotIn("average_time_l1_error", length_row)
        self.assertAlmostEqual(
            length_row["max_time_max_string_error"], 0.5
        )
        self.assertAlmostEqual(
            length_row["average_time_max_string_error"], 0.375
        )
        np.testing.assert_allclose(
            [row["max_string_error"] for row in evaluated.by_time],
            [0.25, 0.5],
        )
        self.assertTrue(
            all("l1_error" not in row for row in evaluated.by_time)
        )


if __name__ == "__main__":
    unittest.main()
