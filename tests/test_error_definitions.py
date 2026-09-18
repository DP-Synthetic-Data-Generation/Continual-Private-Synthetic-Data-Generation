import math
import unittest

import numpy as np
import pandas as pd

from categorical_algorithms import categorical_suffix_histograms
from metrics import (
    AVERAGE_TRIALS_REST_MAX,
    TRIAL_VARIABILITY,
    average_error_rows_across_datasets,
    categorical_privacy_table,
    evaluate_categorical_error_metrics,
    evaluate_error_metrics,
    privacy_table,
    summarize_error_by_length,
    summarize_pattern_error_distribution,
    summarize_trial_variability,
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

    def test_dataset_metrics_are_averaged_within_each_trial(self) -> None:
        rows = []
        for trial, values in enumerate(((0.2, 0.6), (0.1, 0.3))):
            for dataset, value in enumerate(values):
                rows.append(
                    {
                        "dataset": dataset,
                        "trial": trial,
                        "algorithm": "Algorithm 1 (ours)",
                        "mode": "ours",
                        "estimator": "estimated_count / n",
                        "ell": 1,
                        "max_time_max_string_error": value,
                        "average_time_max_string_error": value,
                    }
                )
        # An incomplete trial must not become an average over only one dataset.
        rows.append({**rows[0], "trial": 2, "dataset": 0})

        with self.assertRaisesRegex(ValueError, "all configured datasets"):
            average_error_rows_across_datasets(rows, 2)
        averaged = average_error_rows_across_datasets(
            rows,
            2,
            excluded_mode_trials={("ours", 2)},
        )

        self.assertEqual(len(averaged), 2)
        np.testing.assert_allclose(
            [row["max_time_max_string_error"] for row in averaged],
            [0.4, 0.2],
        )
        self.assertEqual(
            [row["datasets_averaged"] for row in averaged], [2, 2]
        )
        frame = pd.DataFrame(averaged)
        summary = summarize_error_by_length(
            frame,
            self.n_users,
            True,
        )
        variability = summarize_trial_variability(frame)
        self.assertAlmostEqual(summary.iloc[0]["normalized_error"], 0.3)
        selected = variability.loc[
            variability["statistic"] == "max_time_max_string"
        ].iloc[0]
        self.assertEqual(selected["successful_trials"], 2)
        self.assertAlmostEqual(selected["trial_variance"], 0.01)

        time_rows = [
            {
                "dataset": dataset,
                "trial": 0,
                "algorithm": "Algorithm 1 (ours)",
                "mode": "ours",
                "estimator": "estimated_count / n",
                "ell": 1,
                "time": time,
                "max_string_error": value,
            }
            for dataset, dataset_values in enumerate(
                ((0.2, 0.4), (0.6, 0.8))
            )
            for time, value in enumerate(dataset_values, start=1)
        ]
        averaged_time = average_error_rows_across_datasets(time_rows, 2)
        np.testing.assert_allclose(
            [row["max_string_error"] for row in averaged_time],
            [0.4, 0.6],
        )

    def test_nonlinear_error_is_computed_before_dataset_average(self) -> None:
        truth = {1: np.array([[5, 5]])}
        dataset_results = (
            {"counts": {1: np.array([[10, 0]])}},
            {"counts": {1: np.array([[0, 10]])}},
        )
        rows = []
        for dataset, result in enumerate(dataset_results):
            evaluated = evaluate_error_metrics(
                result,
                truth,
                10,
                1,
                [1],
                0,
                "ours",
                compute_max_time_max_string=True,
                compute_average_time_max_string=False,
            )
            rows.extend(
                {**row, "dataset": dataset}
                for row in evaluated.by_length
            )

        [averaged] = average_error_rows_across_datasets(rows, 2)

        # Each dataset has max error 0.5. Averaging histograms first would
        # incorrectly cancel the errors and produce zero.
        self.assertAlmostEqual(averaged["max_time_max_string_error"], 0.5)

    def test_average_over_trials_definitions_and_variability(self) -> None:
        length_rows: list[dict[str, object]] = []
        time_rows: list[dict[str, object]] = []
        for trial, result in enumerate(self.results):
            trial_errors = evaluate_error_metrics(
                result,
                self.truth,
                self.n_users,
                self.k,
                [1, 2],
                trial,
                "ours",
                time_ell_values=[1],
                compute_max_time_max_string=True,
                compute_average_time_max_string=True,
            )
            length_rows.extend(trial_errors.by_length)
            time_rows.extend(trial_errors.by_time)

        np.testing.assert_allclose(
            [row["max_string_error"] for row in time_rows],
            [0.1, 0.2, 0.0, 0.1],
        )
        self.assertEqual([row["time"] for row in time_rows], [2, 3, 2, 3])

        summary = summarize_error_by_length(
            pd.DataFrame(length_rows),
            self.n_users,
            True,
        )
        variability = summarize_trial_variability(
            pd.DataFrame(length_rows)
        )
        ell_one_trial_values = [
            row["average_time_max_string_error"]
            for row in length_rows
            if row["ell"] == 1
        ]
        np.testing.assert_allclose(ell_one_trial_values, [0.15, 0.05])

        def value(definition: str, ell: int) -> float:
            selected = summary.loc[
                (summary["definition"] == definition)
                & (summary["ell"] == ell),
                "normalized_error",
            ]
            return float(selected.iloc[0])

        self.assertAlmostEqual(
            value(AVERAGE_TRIALS_REST_MAX, 1), 0.15
        )
        ell_one_variability = variability.loc[
            (variability["ell"] == 1)
            & (variability["statistic"] == "max_time_max_string")
        ].iloc[0]
        ell_one_time_average = variability.loc[
            (variability["ell"] == 1)
            & (variability["statistic"] == "average_time_max_string")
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
            ell_one_time_average["mean_normalized_error"], 0.10
        )
        self.assertAlmostEqual(
            ell_one_time_average["trial_standard_deviation"], 0.05
        )
        self.assertAlmostEqual(
            ell_one_time_average["minimum_normalized_error"], 0.05
        )
        self.assertNotIn("maximum_normalized_error", variability.columns)
        self.assertEqual(
            ell_one_variability["successful_trials"], 2
        )
        self.assertIn("estimator", summary.columns)
        self.assertIn("n_scaled_error", summary.columns)
        self.assertNotIn("absolute_count_error", summary.columns)

    def test_disabled_definitions_are_not_computed(self) -> None:
        length_rows = evaluate_error_metrics(
            self.results[0],
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "ours",
            compute_max_time_max_string=False,
            compute_average_time_max_string=True,
        ).by_length

        self.assertEqual(len(length_rows), 2)
        self.assertIn("average_time_max_string_error", length_rows[0])
        self.assertNotIn("max_time_max_string_error", length_rows[0])

    def test_time_plot_lengths_are_independent_of_length_summaries(self) -> None:
        evaluated = evaluate_error_metrics(
            self.results[0],
            self.truth,
            self.n_users,
            self.k,
            [1],
            0,
            "ours",
            time_ell_values=[2],
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
        )

        self.assertEqual({row["ell"] for row in evaluated.by_length}, {1})
        self.assertEqual({row["ell"] for row in evaluated.by_time}, {2})
        np.testing.assert_allclose(
            [row["max_string_error"] for row in evaluated.by_time],
            [0.30, 0.40],
        )

    def test_trial_variability_requires_both_plotted_statistics(self) -> None:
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
            ValueError, "average_time_max_string_error"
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

        length_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-debiased",
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        ).by_length

        for row in length_rows:
            self.assertEqual(row["max_time_max_string_error"], 0.0)
            self.assertEqual(
                row["average_time_max_string_error"], 0.0
            )
        for ell in raw_counts:
            np.testing.assert_array_equal(raw_counts[ell], unchanged[ell])

    def test_private_synopsis_counts_need_not_sum_to_population(self) -> None:
        result = {
            "counts": {
                2: np.array(
                    [
                        [0, 0, 0, 0],
                        [3, 0, 0, 0],
                        [0, 4, 0, 0],
                    ]
                )
            },
            "population_size": self.n_users,
        }

        rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [2],
            0,
            "our-private-synopsis",
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        ).by_length

        self.assertEqual(
            rows[0]["algorithm"], "Sparse private synopsis (ours)"
        )
        self.assertEqual(
            rows[0]["estimator"], "thresholded_clipped_count / n"
        )
        self.assertAlmostEqual(rows[0]["max_time_max_string_error"], 0.3)
        self.assertAlmostEqual(
            rows[0]["average_time_max_string_error"], 0.3
        )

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

        length_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-raw",
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        ).by_length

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

        length_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [1, 2],
            0,
            "bun-raw-proportion",
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        ).by_length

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

        length_rows = evaluate_error_metrics(
            result,
            self.truth,
            self.n_users,
            self.k,
            [2],
            0,
            "bun-debiased",
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
        ).by_length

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
                compute_max_time_max_string=True,
                compute_average_time_max_string=False,
            )

    def test_pattern_error_distribution_keeps_bun_padding_peak(self) -> None:
        truth = {
            1: np.array([[5, 5], [5, 5], [5, 5]]),
            2: np.array(
                [[3, 2, 2, 3], [3, 2, 2, 3], [3, 2, 2, 3]]
            ),
        }
        padded = {
            1: truth[1] + 6,
            2: truth[2] + 3,
        }
        result = {
            "counts": padded,
            "population_size": 22,
            "padding_per_bin": 3,
        }

        raw = evaluate_error_metrics(
            result,
            truth,
            n_users=10,
            k=2,
            ell_values=[],
            trial=0,
            mode="bun-raw",
            pattern_error_ell_values=[1, 2],
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
        )
        self.assertEqual(raw.by_length, [])
        self.assertEqual(raw.by_time, [])
        self.assertEqual(
            [
                (
                    row["ell"],
                    row["error"],
                    row["pattern_count"],
                )
                for row in raw.by_pattern_error
            ],
            [(1, 0.6, 2), (2, 0.3, 4)],
        )

        debiased = evaluate_error_metrics(
            result,
            truth,
            n_users=10,
            k=2,
            ell_values=[],
            trial=0,
            mode="bun-debiased",
            pattern_error_ell_values=[1, 2],
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
        )
        self.assertEqual(
            [
                (
                    row["ell"],
                    row["error"],
                    row["pattern_count"],
                )
                for row in debiased.by_pattern_error
            ],
            [(1, 0.0, 2), (2, 0.0, 4)],
        )

    def test_binary_pattern_distribution_takes_each_patterns_time_maximum(
        self,
    ) -> None:
        truth = {2: np.array([[4, 3, 3, 0]] * 4, dtype=np.int64)}
        # Different patterns peak at different times. The first row is outside
        # the comparison range and must not enter the maximum.
        differences = np.array(
            [[-4, 0, 4, 0], [1, -1, 0, 0], [0, 2, -2, 0], [-3, 0, 3, 0]]
        )
        for mode in (
            "ours", "our-private-synopsis", "bun-raw",
            "bun-raw-proportion", "bun-debiased",
        ):
            with self.subTest(mode=mode):
                padded = mode.startswith("bun-")
                evaluated = evaluate_error_metrics(
                    {
                        "counts": {2: truth[2] + differences + (3 if padded else 0)},
                        "population_size": 22 if padded else 10,
                        "padding_per_bin": 3,
                    },
                    truth,
                    n_users=10,
                    k=2,
                    ell_values=[],
                    trial=0,
                    mode=mode,
                    pattern_error_ell_values=[2],
                    compute_max_time_max_string=False,
                    compute_average_time_max_string=False,
                )
                actual = [
                    (row["error"], row["pattern_count"])
                    for row in evaluated.by_pattern_error
                ]
                expected = (
                    [(0.3, 1), (0.4, 1), (0.5, 1), (0.6, 1)]
                    if mode in {"bun-raw", "bun-raw-proportion"}
                    else [(0.0, 1), (0.2, 1), (0.3, 2)]
                )
                self.assertEqual(actual, expected)
                self.assertEqual(
                    {row["release_count"] for row in evaluated.by_pattern_error}, {3}
                )
                self.assertEqual(
                    {row["time_aggregation"] for row in evaluated.by_pattern_error},
                    {"max"},
                )
                self.assertEqual(
                    sum(row["pattern_count"] for row in evaluated.by_pattern_error), 4
                )

    def test_categorical_pattern_distribution_takes_each_patterns_time_maximum(
        self,
    ) -> None:
        alphabet = (0, 1, 2)
        source = np.zeros((3, 4), dtype=np.int64)
        synthetic = np.array([[0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]])
        truth = categorical_suffix_histograms(source, alphabet, 2)
        # At t=2,3,4 the spurious patterns are respectively 01, 11, and
        # {10,01}. Each must survive the reduction, including 11 at t=3 only.
        for mode in (
            "categorical", "bun_blackbox_categorical", "bun_direct_categorical"
        ):
            with self.subTest(mode=mode):
                evaluated = evaluate_categorical_error_metrics(
                    {
                        "synthetic_data": synthetic,
                        "population_size": 3,
                        "alphabet": alphabet,
                    },
                    truth,
                    n_users=3,
                    k=2,
                    ell_values=[],
                    trial=0,
                    mode=mode,
                    pattern_error_ell_values=[2],
                    compute_max_time_max_string=False,
                    compute_average_time_max_string=False,
                )
                self.assertEqual(
                    [
                        (row["error"], row["pattern_count"])
                        for row in evaluated.by_pattern_error
                    ],
                    [(0.0, 5), (1.0 / 3, 3), (2.0 / 3, 1)],
                )
                self.assertEqual(
                    {row["release_count"] for row in evaluated.by_pattern_error}, {3}
                )

    def test_categorical_pattern_distribution_counts_unseen_bins(self) -> None:
        alphabet = (0, 1, 2)
        source = np.array([[0, 0], [1, 1]], dtype=np.int64)
        truth = categorical_suffix_histograms(source, alphabet, 2)

        evaluated = evaluate_categorical_error_metrics(
            {
                "synthetic_data": source.copy(),
                "population_size": 2,
                "alphabet": alphabet,
            },
            truth,
            n_users=2,
            k=2,
            ell_values=[],
            trial=0,
            pattern_error_ell_values=[2],
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
        )

        [zero_row] = evaluated.by_pattern_error
        self.assertEqual(zero_row["ell"], 2)
        self.assertEqual(zero_row["error"], 0.0)
        self.assertEqual(zero_row["release_count"], 1)
        self.assertEqual(zero_row["patterns_per_dataset"], 9)
        self.assertEqual(zero_row["pattern_count"], 9)
        self.assertEqual(zero_row["time_aggregation"], "max")
        self.assertEqual(zero_row["population_size"], 2)

    def test_pattern_distribution_always_uses_n_without_changing_other_metrics(
        self,
    ) -> None:
        # n*=130 while n=10. Some absent patterns remain exact zeros; others
        # have count errors far above n. Neither kind may be dropped or clipped.
        truth = {2: np.array([[10, 0, 0, 0]] * 3, dtype=np.int64)}
        trial_counts = (
            np.array(
                [[130, 0, 0, 0], [10, 40, 40, 40], [50, 40, 40, 0]],
                dtype=np.int64,
            ),
            np.array([[130, 0, 0, 0]] * 3, dtype=np.int64),
        )
        for mode in ("bun-raw", "bun-raw-proportion"):
            with self.subTest(mode=mode):
                rows = []
                for trial, counts in enumerate(trial_counts):
                    evaluated = evaluate_error_metrics(
                        {
                            "counts": {2: counts},
                            "population_size": 130,
                            "padding_per_bin": 30,
                        },
                        truth,
                        n_users=10,
                        k=2,
                        ell_values=[2],
                        trial=trial,
                        mode=mode,
                        time_ell_values=[2],
                        pattern_error_ell_values=[2],
                        compute_max_time_max_string=True,
                        compute_average_time_max_string=True,
                    )
                    rows.extend(
                        {**row, "dataset": 0}
                        for row in evaluated.by_pattern_error
                    )
                    expected_errors = (
                        np.abs(counts[1:].astype(float) / 130 - truth[2][1:] / 10)
                        if mode == "bun-raw-proportion"
                        else np.abs(counts[1:] - truth[2][1:]) / 10
                    )
                    [by_length] = evaluated.by_length
                    self.assertAlmostEqual(
                        by_length["max_time_max_string_error"],
                        expected_errors.max(),
                    )
                    self.assertAlmostEqual(
                        by_length["average_time_max_string_error"],
                        expected_errors.max(axis=1).mean(),
                    )
                    np.testing.assert_allclose(
                        [row["max_string_error"] for row in evaluated.by_time],
                        expected_errors.max(axis=1),
                    )
                    [l1_by_length] = evaluated.l1_by_length
                    self.assertAlmostEqual(
                        l1_by_length["max_time_l1_error"],
                        expected_errors.sum(axis=1).max(),
                    )
                    self.assertEqual(
                        by_length["estimator"],
                        "released_padded_count / n_star"
                        if mode == "bun-raw-proportion"
                        else "released_padded_count / n",
                    )

                summary = summarize_pattern_error_distribution(rows, 1)
                self.assertEqual([row["error"] for row in summary], [0.0, 4.0, 12.0])
                np.testing.assert_allclose(
                    [row["mean_patterns_per_dataset"] for row in summary],
                    [1.5, 2.0, 0.5],
                )
                self.assertEqual({row["evaluated_releases"] for row in summary}, {4})
                self.assertEqual({row["successful_trials"] for row in summary}, {2})
                self.assertEqual(
                    {row["estimator"] for row in summary},
                    {"released_padded_count / n"},
                )
                self.assertEqual(
                    {row["algorithm"] for row in summary},
                    {"Bun fixed-window private synthetic dataset (padding included)"},
                )
                self.assertEqual({row["mode"] for row in summary}, {mode})

    def test_categorical_bun_pattern_errors_preserve_values_above_one(self) -> None:
        alphabet = (0, 1)
        source = np.zeros((2, 2), dtype=np.int64)
        synthetic = np.ones((8, 2), dtype=np.int64)
        truth = categorical_suffix_histograms(source, alphabet, 2)
        for mode in ("bun_blackbox_categorical", "bun_direct_categorical"):
            with self.subTest(mode=mode):
                evaluated = evaluate_categorical_error_metrics(
                    {
                        "synthetic_data": synthetic,
                        "population_size": 8,
                        "alphabet": alphabet,
                        "mechanism": mode,
                    },
                    truth,
                    n_users=2,
                    k=2,
                    ell_values=[],
                    trial=0,
                    mode=mode,
                    pattern_error_ell_values=[2],
                    compute_max_time_max_string=False,
                    compute_average_time_max_string=False,
                )
                self.assertEqual(
                    [
                        (row["error"], row["pattern_count"])
                        for row in evaluated.by_pattern_error
                    ],
                    [(0.0, 2), (1.0, 1), (4.0, 1)],
                )

    def test_pattern_distribution_gives_absent_patterns_equal_weight(self) -> None:
        alphabet = (0, 1, 2)
        source = np.zeros((2, 2), dtype=np.int64)
        synthetic = np.ones((2, 2), dtype=np.int64)
        truth = categorical_suffix_histograms(source, alphabet, 2)

        evaluated = evaluate_categorical_error_metrics(
            {
                "synthetic_data": synthetic,
                "population_size": 2,
                "alphabet": alphabet,
            },
            truth,
            n_users=2,
            k=2,
            ell_values=[],
            trial=0,
            pattern_error_ell_values=[2],
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
        )

        rows = {row["error"]: row for row in evaluated.by_pattern_error}
        self.assertEqual(rows[0.0]["pattern_count"], 7)
        self.assertEqual(rows[1.0]["pattern_count"], 2)

    def test_categorical_bun_distribution_uses_original_n_scale(self) -> None:
        alphabet = ("a", "b")
        source = np.array([["a", "a"], ["b", "b"]], dtype=object)
        synthetic = np.array(
            [
                ["a", "a"],
                ["a", "a"],
                ["a", "b"],
                ["b", "a"],
                ["b", "b"],
                ["b", "b"],
            ],
            dtype=object,
        )
        truth = categorical_suffix_histograms(source, alphabet, 2)

        evaluated = evaluate_categorical_error_metrics(
            {
                "synthetic_data": synthetic,
                "population_size": 6,
                "alphabet": alphabet,
                "mechanism": "bun_blackbox_categorical",
            },
            truth,
            n_users=2,
            k=2,
            ell_values=[],
            trial=0,
            mode="bun_blackbox_categorical",
            pattern_error_ell_values=[2],
            compute_max_time_max_string=False,
            compute_average_time_max_string=False,
        )

        [peak] = evaluated.by_pattern_error
        self.assertEqual(peak["error"], 0.5)
        self.assertEqual(peak["pattern_count"], 4)
        self.assertEqual(peak["patterns_per_dataset"], 4)

    def test_pattern_distribution_averages_complete_dataset_trials(self) -> None:
        rows: list[dict[str, object]] = []
        for trial in range(2):
            for dataset in range(2):
                run_number = 2 * trial + dataset + 1
                rows.extend(
                    {
                        "trial": trial,
                        "dataset": dataset,
                        "algorithm": "Algorithm 1 (ours)",
                        "mode": "ours",
                        "estimator": "estimated_count / n",
                        "ell": 2,
                        "error": error,
                        "pattern_count": count,
                        # Unequal lengths must not change a run's weight.
                        "release_count": run_number,
                        "patterns_per_dataset": 4,
                        "population_size": 10,
                        "time_aggregation": "max",
                    }
                    for error, count in ((0.0, run_number), (0.5, 4 - run_number))
                    if count
                )
        # Reject an incomplete logical trial unless its entire mode/trial
        # is excluded, matching expected Bun failure handling.
        rows.extend({**row, "trial": 2} for row in rows[:2])
        with self.assertRaisesRegex(ValueError, "all configured datasets"):
            summarize_pattern_error_distribution(rows, 2)

        summary = summarize_pattern_error_distribution(
            rows, 2, excluded_mode_trials={("ours", 2)}
        )
        self.assertEqual(len(summary), 2)
        self.assertEqual({row["successful_trials"] for row in summary}, {2})
        self.assertEqual({row["datasets_per_trial"] for row in summary}, {2})
        self.assertEqual({row["evaluated_dataset_trials"] for row in summary}, {4})
        self.assertEqual({row["evaluated_releases"] for row in summary}, {10})
        self.assertEqual({row["time_aggregation"] for row in summary}, {"max"})
        self.assertEqual([row["pattern_observations"] for row in summary], [10, 6])
        np.testing.assert_allclose(
            [row["mean_patterns_per_dataset"] for row in summary], [2.5, 1.5]
        )
        self.assertAlmostEqual(
            sum(row["mean_patterns_per_dataset"] for row in summary), 4.0
        )
        np.testing.assert_allclose(
            [row["observation_fraction"] for row in summary], [0.625, 0.375]
        )

    def test_pattern_distribution_rejects_release_pooled_rows(self) -> None:
        row = {
            "trial": 0,
            "dataset": 0,
            "algorithm": "Algorithm 1 (ours)",
            "mode": "ours",
            "estimator": "estimated_count / n",
            "ell": 2,
            "error": 0.0,
            "pattern_count": 4,
            "release_count": 2,
            "patterns_per_dataset": 4,
            "population_size": 10,
            "time_aggregation": "max",
        }
        with self.assertRaisesRegex(ValueError, "time_aggregation='max'"):
            summarize_pattern_error_distribution(
                [{**row, "time_aggregation": "mean"}], 1
            )
        with self.assertRaisesRegex(ValueError, "every pattern exactly once"):
            summarize_pattern_error_distribution([{**row, "pattern_count": 8}], 1)
        self.assertEqual(
            summarize_pattern_error_distribution(
                [row], 1, excluded_mode_trials={("ours", 0)}
            ),
            [],
        )

    def test_categorical_errors_use_the_existing_metric_row_schema(
        self,
    ) -> None:
        alphabet = ("a", "b", "c")
        source = np.array(
            [
                ["a", "b", "c"],
                ["a", "c", "c"],
                ["b", "b", "a"],
            ],
            dtype=object,
        )
        synthetic = source.copy()
        synthetic[2, 2] = "c"
        truth = categorical_suffix_histograms(source, alphabet, 2)
        result = {
            "name": "Categorical continual mechanism",
            "synthetic_data": synthetic,
            "population_size": 3,
            "alphabet": alphabet,
        }

        evaluated = evaluate_categorical_error_metrics(
            result,
            truth,
            n_users=3,
            k=2,
            ell_values=[1, 2],
            trial=7,
            time_ell_values=[1, 2],
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
        )

        self.assertEqual(len(evaluated.by_length), 2)
        for row in evaluated.by_length:
            self.assertEqual(row["trial"], 7)
            self.assertEqual(
                row["algorithm"], "Categorical continual mechanism"
            )
            self.assertEqual(row["mode"], "categorical")
            self.assertEqual(row["mechanism"], "categorical")
            self.assertEqual(row["estimator"], "synthetic_count / n")
            self.assertAlmostEqual(
                row["max_time_max_string_error"], 1 / 3
            )
            self.assertAlmostEqual(
                row["average_time_max_string_error"], 1 / 6
            )

        self.assertEqual(
            [(row["ell"], row["time"]) for row in evaluated.by_time],
            [(1, 2), (1, 3), (2, 2), (2, 3)],
        )
        np.testing.assert_allclose(
            [row["max_string_error"] for row in evaluated.by_time],
            [0.0, 1 / 3, 0.0, 1 / 3],
        )

    def test_categorical_bun_modes_use_released_population_but_original_scale(
        self,
    ) -> None:
        alphabet = ("a", "b")
        source = np.array(
            [["a", "a", "a"], ["b", "b", "b"]],
            dtype=object,
        )
        synthetic = np.full((4, 3), "a", dtype=object)
        truth = categorical_suffix_histograms(source, alphabet, 2)

        cases = (
            (
                "bun_blackbox_categorical",
                "Bun et al. through binary reduction",
            ),
            (
                "bun_direct_categorical",
                "Direct categorical extension of Bun et al.",
            ),
        )
        for mechanism, label in cases:
            with self.subTest(mechanism=mechanism):
                evaluated = evaluate_categorical_error_metrics(
                    {
                        "synthetic_data": synthetic,
                        "population_size": 4,
                        "alphabet": alphabet,
                        "mechanism": mechanism,
                    },
                    truth,
                    n_users=2,
                    k=2,
                    ell_values=[1, 2],
                    trial=3,
                    mode=mechanism,
                    time_ell_values=[1],
                    compute_max_time_max_string=True,
                    compute_average_time_max_string=True,
                )

                self.assertEqual(len(evaluated.by_length), 2)
                for row in evaluated.by_length:
                    self.assertEqual(row["algorithm"], label)
                    self.assertEqual(row["mode"], mechanism)
                    self.assertEqual(row["mechanism"], mechanism)
                    self.assertEqual(row["estimator"], "synthetic_count / n")
                    # The largest count difference is 4 - 1 = 3, divided by
                    # original n=2 rather than the released population 4.
                    self.assertEqual(row["max_time_max_string_error"], 1.5)
                    self.assertEqual(row["average_time_max_string_error"], 1.5)
                self.assertEqual(
                    [row["time"] for row in evaluated.by_time],
                    [2, 3],
                )
                self.assertEqual(
                    [row["max_string_error"] for row in evaluated.by_time],
                    [1.5, 1.5],
                )

    def test_categorical_mechanism_metadata_survives_aggregation(self) -> None:
        rows = [
            {
                "dataset": dataset,
                "trial": 0,
                "algorithm": "Bun et al. through binary reduction",
                "mode": "bun_blackbox_categorical",
                "mechanism": "bun_blackbox_categorical",
                "estimator": "synthetic_count / n",
                "ell": 1,
                "max_time_max_string_error": value,
                "average_time_max_string_error": value,
            }
            for dataset, value in enumerate((0.25, 0.75))
        ]

        [averaged] = average_error_rows_across_datasets(rows, 2)
        self.assertEqual(averaged["mechanism"], "bun_blackbox_categorical")
        frame = pd.DataFrame([averaged])
        summary = summarize_error_by_length(frame, 4, True)
        variability = summarize_trial_variability(frame)
        self.assertEqual(
            summary.iloc[0]["mechanism"], "bun_blackbox_categorical"
        )
        self.assertEqual(
            set(variability["mechanism"]), {"bun_blackbox_categorical"}
        )

    def test_categorical_identity_output_has_zero_error(self) -> None:
        alphabet = (0, 1, 2, 3)
        source = np.array([[0, 3], [3, 0]], dtype=np.int64)
        truth = categorical_suffix_histograms(source, alphabet, 2)
        evaluated = evaluate_categorical_error_metrics(
            {
                "synthetic_data": source.copy(),
                "population_size": 2,
                "alphabet": alphabet,
            },
            truth,
            n_users=2,
            k=2,
            ell_values=[2],
            trial=0,
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
        )

        self.assertEqual(
            evaluated.by_length[0]["max_time_max_string_error"],
            0.0,
        )

    def test_categorical_error_rejects_mismatched_alphabet_order(self) -> None:
        source = np.array([["a", "b"], ["b", "a"]], dtype=object)
        truth = categorical_suffix_histograms(source, ("a", "b"), 1)

        with self.assertRaisesRegex(ValueError, "same order"):
            evaluate_categorical_error_metrics(
                {
                    "synthetic_data": source.copy(),
                    "population_size": 2,
                    "alphabet": ("b", "a"),
                },
                truth,
                n_users=2,
                k=1,
                ell_values=[1],
                trial=0,
                compute_max_time_max_string=True,
                compute_average_time_max_string=False,
            )

    def test_categorical_privacy_uses_expanded_binary_parameters(self) -> None:
        table = categorical_privacy_table(
            k=2,
            horizon=4,
            rho=0.25,
            delta=1e-6,
            alphabet_size=5,
        )

        self.assertEqual(len(table), 3)
        row = table.iloc[0]
        self.assertEqual(row["algorithm"], "Categorical continual mechanism")
        self.assertEqual(row["binary_algorithm"], "Algorithm 1 (ours)")
        self.assertEqual(row["categorical_window_length"], 2)
        self.assertEqual(row["categorical_horizon"], 4)
        self.assertEqual(row["alphabet_size"], 5)
        self.assertEqual(row["bits_per_category"], 3)
        self.assertEqual(row["binary_window_length"], 6)
        self.assertEqual(row["binary_horizon"], 12)
        self.assertEqual(row["native_pattern_count"], 25)
        self.assertEqual(row["zCDP_rho"], 0.25)
        self.assertEqual(row["max_privacy_relevant_calls"], 144)
        self.assertAlmostEqual(
            row["per_call_epsilon"],
            math.sqrt(0.25 / (6 * 12)),
        )

        bun = table.iloc[1]
        self.assertEqual(
            bun["algorithm"], "Bun et al. through binary reduction"
        )
        self.assertEqual(bun["mechanism"], "bun_blackbox_categorical")
        self.assertEqual(
            bun["binary_algorithm"],
            "Bun et al. fixed-window mechanism",
        )
        self.assertEqual(bun["binary_window_length"], 6)
        self.assertEqual(bun["binary_horizon"], 12)
        self.assertEqual(bun["zCDP_rho"], 0.25)
        self.assertEqual(bun["max_privacy_relevant_calls"], 7)
        self.assertAlmostEqual(
            bun["discrete_gaussian_sigma_squared"], 7 / 0.25
        )

        direct = table.iloc[2]
        self.assertEqual(
            direct["algorithm"],
            "Direct categorical extension of Bun et al.",
        )
        self.assertEqual(direct["mechanism"], "bun_direct_categorical")
        self.assertTrue(pd.isna(direct["binary_algorithm"]))
        self.assertTrue(pd.isna(direct["bits_per_category"]))
        self.assertTrue(pd.isna(direct["binary_window_length"]))
        self.assertTrue(pd.isna(direct["binary_horizon"]))
        self.assertEqual(direct["categorical_window_length"], 2)
        self.assertEqual(direct["categorical_horizon"], 4)
        self.assertEqual(direct["alphabet_size"], 5)
        self.assertEqual(direct["native_pattern_count"], 25)
        self.assertEqual(direct["max_privacy_relevant_calls"], 3)
        self.assertEqual(
            direct["discrete_gaussian_sigma_squared"],
            3 / 0.25,
        )
        self.assertEqual(direct["zCDP_rho"], 0.25)

        binary_special_table = categorical_privacy_table(
            k=2,
            horizon=4,
            rho=0.25,
            delta=1e-6,
            alphabet_size=2,
        )
        binary_special_case = binary_special_table.iloc[0]
        ordinary_table = privacy_table(2, 4, 0.25, 1e-6)
        ordinary = ordinary_table.iloc[0]
        self.assertEqual(
            binary_special_case["max_privacy_relevant_calls"],
            ordinary["max_privacy_relevant_calls"],
        )
        self.assertEqual(
            binary_special_case["per_call_epsilon"],
            ordinary["per_call_epsilon"],
        )
        direct_binary_special_case = binary_special_table.iloc[2]
        ordinary_bun = ordinary_table.iloc[2]
        self.assertEqual(
            direct_binary_special_case["max_privacy_relevant_calls"],
            ordinary_bun["max_privacy_relevant_calls"],
        )
        self.assertEqual(
            direct_binary_special_case[
                "discrete_gaussian_sigma_squared"
            ],
            ordinary_bun["discrete_gaussian_sigma_squared"],
        )


if __name__ == "__main__":
    unittest.main()
