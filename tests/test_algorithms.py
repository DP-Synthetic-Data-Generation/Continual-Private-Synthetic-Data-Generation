import math
import unittest
from unittest.mock import patch

import numpy as np

from algorithms import (
    _overlapping_block_candidates,
    private_synopsis_processed_lengths,
    run_algorithm_1,
    run_algorithm_2,
    run_our_private_synopsis,
    suffix_histograms,
)
from metrics import padding_per_bin, privacy_table


class AlgorithmImplementationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
            ],
            dtype=np.uint8,
        )

    def _assert_consistent_counts(
        self,
        counts: dict[int, np.ndarray],
        k: int,
        population_size: int,
        first_release_time: int | None = None,
    ) -> None:
        horizon = self.data.shape[1]
        for ell in range(1, k + 1):
            start = ell - 1
            if first_release_time is not None:
                start = max(start, first_release_time)
            for t in range(start, horizon):
                current = counts[ell][t]
                self.assertTrue(np.all(current >= 0))
                self.assertEqual(int(current.sum()), population_size)
                if ell > 1:
                    np.testing.assert_array_equal(
                        current.reshape(2, -1).sum(axis=0),
                        counts[ell - 1][t],
                    )
                    if first_release_time is None or t > first_release_time:
                        np.testing.assert_array_equal(
                            current.reshape(-1, 2).sum(axis=1),
                            counts[ell - 1][t - 1],
                        )

    def test_algorithm_1_preserves_all_consistency_constraints(self) -> None:
        k = 3
        result = run_algorithm_1(
            self.data,
            k,
            rho=0.7,
            rng=np.random.default_rng(123),
        )

        self._assert_consistent_counts(
            result["counts"],
            k,
            population_size=self.data.shape[0],
        )

    def test_private_synopsis_recovers_truth_with_zero_noise(self) -> None:
        data = np.array(
            [
                [0, 0, 0],
                [0, 1, 1],
                [1, 1, 0],
            ],
            dtype=np.uint8,
        )
        truth = suffix_histograms(data, 3)

        def zero_noise(
            sigma_squared: float,
            size: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            return np.zeros(size, dtype=np.int64)

        with patch(
            "algorithms._sample_discrete_gaussian",
            side_effect=zero_noise,
        ) as sampler:
            result = run_our_private_synopsis(
                data,
                k=3,
                rho=1e6,
                beta=0.1,
                rng=np.random.default_rng(17),
                true_counts=truth,
            )

        self.assertEqual(result["processed_lengths"], (1, 2, 3))
        self.assertEqual(result["sigma_squared"], 9e-6)
        self.assertTrue(all(value < 1 for value in result["thresholds"].values()))
        for ell in result["processed_lengths"]:
            np.testing.assert_array_equal(result["counts"][ell], truth[ell])
        self.assertEqual(
            [call.args[1] for call in sampler.call_args_list],
            [2, 2, 4, 2, 4, 5],
        )
        self.assertTrue(
            all(call.args[0] == 9e-6 for call in sampler.call_args_list)
        )
        np.testing.assert_array_equal(
            result["active_patterns"][3][2],
            np.array([0, 3, 6]),
        )
        self.assertEqual(
            result["sparse_counts"][3][2],
            {0: 1, 3: 1, 6: 1},
        )
        self.assertEqual(result["candidate_evaluations"], 19)

    def test_private_synopsis_thresholds_before_clipping(self) -> None:
        data = np.array([[0], [1]], dtype=np.uint8)
        rho = math.log(16.0) / 4.0

        with patch(
            "algorithms._sample_discrete_gaussian",
            return_value=np.array([3, 4], dtype=np.int64),
        ):
            result = run_our_private_synopsis(
                data,
                k=1,
                rho=rho,
                beta=0.5,
                rng=np.random.default_rng(19),
            )

        self.assertAlmostEqual(result["thresholds"][1], 4.0)
        # Y_0 equals the threshold and is omitted; Y_1 exceeds n and is clipped.
        np.testing.assert_array_equal(result["counts"][1][0], [0, 2])

    def test_private_synopsis_power_length_uses_half_window_offset(self) -> None:
        data = np.array([[0, 0, 1, 1]], dtype=np.uint8)

        def zero_noise(
            sigma_squared: float,
            size: int,
            rng: np.random.Generator,
        ) -> np.ndarray:
            return np.zeros(size, dtype=np.int64)

        with patch(
            "algorithms._sample_discrete_gaussian",
            side_effect=zero_noise,
        ) as sampler:
            result = run_our_private_synopsis(
                data,
                k=4,
                rho=1e6,
                beta=0.1,
                rng=np.random.default_rng(23),
            )

        self.assertEqual(result["processed_lengths"], (1, 2, 4))
        self.assertEqual(np.flatnonzero(result["counts"][4][3]).tolist(), [3])
        self.assertEqual(int(result["counts"][4][3, 3]), 1)
        # Length k is evaluated once through the power-of-two loop, not twice.
        self.assertEqual(
            [call.args[1] for call in sampler.call_args_list],
            [2, 2, 1, 2, 1, 2, 1, 1],
        )

    def test_private_synopsis_processed_lengths_and_overlap_join(self) -> None:
        self.assertEqual(private_synopsis_processed_lengths(1), (1,))
        self.assertEqual(private_synopsis_processed_lengths(2), (1, 2))
        self.assertEqual(private_synopsis_processed_lengths(3), (1, 2, 3))
        self.assertEqual(private_synopsis_processed_lengths(4), (1, 2, 4))
        self.assertEqual(
            private_synopsis_processed_lengths(5), (1, 2, 4, 5)
        )

        for block_length, total_length in ((2, 3), (4, 5), (4, 6)):
            prefixes = np.arange(1 << block_length, dtype=np.int64)
            suffixes = np.arange(1 << block_length, dtype=np.int64)[::2]
            overlap = 2 * block_length - total_length
            appended = total_length - block_length
            expected = sorted(
                {
                    (int(prefix) << appended)
                    | (int(suffix) & ((1 << appended) - 1))
                    for prefix in prefixes
                    for suffix in suffixes
                    if int(prefix) & ((1 << overlap) - 1)
                    == int(suffix) >> appended
                }
            )
            actual = _overlapping_block_candidates(
                prefixes,
                suffixes,
                block_length,
                total_length,
            )
            np.testing.assert_array_equal(actual, expected)

    def test_private_synopsis_rejects_invalid_true_histograms(self) -> None:
        truth = suffix_histograms(self.data, 2)
        floating_truth = dict(truth)
        floating_truth[1] = truth[1].astype(float)
        with self.assertRaisesRegex(ValueError, "integer counts"):
            run_our_private_synopsis(
                self.data,
                k=2,
                rho=1.0,
                beta=0.1,
                rng=np.random.default_rng(29),
                true_counts=floating_truth,
            )

        wrong_total = {ell: values.copy() for ell, values in truth.items()}
        wrong_total[2][1, 0] += 1
        with self.assertRaisesRegex(ValueError, "sum to n_users"):
            run_our_private_synopsis(
                self.data,
                k=2,
                rho=1.0,
                beta=0.1,
                rng=np.random.default_rng(31),
                true_counts=wrong_total,
            )

    def test_algorithm_2_uses_replace_one_noise_and_is_consistent(self) -> None:
        k = 2
        rho = 0.5
        n_pad = 7
        rounds = self.data.shape[1] - k + 1
        zero_noise = np.zeros(1 << k, dtype=np.int64)

        with patch(
            "algorithms._sample_discrete_gaussian",
            return_value=zero_noise,
        ):
            result = run_algorithm_2(
                self.data,
                k,
                rho,
                n_pad,
                np.random.default_rng(456),
            )

        self.assertEqual(result["sigma_squared"], rounds / rho)
        self._assert_consistent_counts(
            result["counts"],
            k,
            population_size=int(result["population_size"]),
            first_release_time=k - 1,
        )

        truth = suffix_histograms(self.data, k)
        np.testing.assert_array_equal(
            result["counts"][k][k - 1],
            truth[k][k - 1] + n_pad,
        )

    def test_bun_zero_noise_preserves_padding_at_every_length_and_time(
        self,
    ) -> None:
        k = 3
        n_pad = 11
        rounds = self.data.shape[1] - k + 1
        truth = suffix_histograms(self.data, k)

        with patch(
            "algorithms._sample_discrete_gaussian",
            side_effect=[
                np.zeros(1 << k, dtype=np.int64)
                for _ in range(rounds)
            ],
        ):
            result = run_algorithm_2(
                self.data,
                k,
                rho=1.0,
                n_pad=n_pad,
                rng=np.random.default_rng(90210),
                true_counts=truth,
            )

        for ell in range(1, k + 1):
            padding_for_suffix = (1 << (k - ell)) * n_pad
            np.testing.assert_array_equal(
                result["counts"][ell][k - 1 :],
                truth[ell][k - 1 :] + padding_for_suffix,
            )

    def test_algorithm_2_rejects_nonintegral_padding(self) -> None:
        for invalid in (1.5, True, np.bool_(False)):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(
                    ValueError, "nonnegative integer"
                ):
                    run_algorithm_2(
                        self.data,
                        k=2,
                        rho=1.0,
                        n_pad=invalid,
                        rng=np.random.default_rng(0),
                    )

    def test_algorithm_2_half_integer_rounding_preserves_margins(self) -> None:
        k = 2
        noises = [
            np.zeros(1 << k, dtype=np.int64),
            np.array([1, 0, 0, 0], dtype=np.int64),
            np.zeros(1 << k, dtype=np.int64),
        ]

        with patch(
            "algorithms._sample_discrete_gaussian",
            side_effect=noises,
        ):
            result = run_algorithm_2(
                self.data,
                k,
                rho=1.0,
                n_pad=7,
                rng=np.random.default_rng(789),
            )

        self.assertGreaterEqual(result["rounding_events"], 1)
        self._assert_consistent_counts(
            result["counts"],
            k,
            population_size=int(result["population_size"]),
            first_release_time=k - 1,
        )

    def test_algorithm_2_shorter_errors_sum_length_k_errors(self) -> None:
        k = 3
        n_pad = 100
        noises = [
            np.array([1, -2, 3, -1, 0, 2, -3, 1], dtype=np.int64),
            np.array([-1, 2, 0, 1, -2, 3, 1, -3], dtype=np.int64),
        ]
        truth = suffix_histograms(self.data, k)

        with patch(
            "algorithms._sample_discrete_gaussian",
            side_effect=noises,
        ):
            result = run_algorithm_2(
                self.data,
                k,
                rho=1.0,
                n_pad=n_pad,
                rng=np.random.default_rng(321),
                true_counts=truth,
            )

        k_errors = (
            result["counts"][k][k - 1 :]
            - n_pad
            - truth[k][k - 1 :]
        )
        for ell in range(1, k):
            bins_per_suffix = 1 << (k - ell)
            expected = k_errors.reshape(
                k_errors.shape[0],
                bins_per_suffix,
                1 << ell,
            ).sum(axis=1)
            actual = (
                result["counts"][ell][k - 1 :]
                - bins_per_suffix * n_pad
                - truth[ell][k - 1 :]
            )
            np.testing.assert_array_equal(actual, expected)

    def test_privacy_and_padding_use_replace_one_calibration(self) -> None:
        k = 2
        horizon = 5
        rho = 0.25
        beta = 0.05
        rounds = horizon - k + 1

        table = privacy_table(k, horizon, rho, delta=1e-6)
        baseline = table.loc[
            table["algorithm"] == "Bun et al. fixed-window mechanism"
        ].iloc[0]
        self.assertEqual(
            baseline["discrete_gaussian_sigma_squared"],
            rounds / rho,
        )
        self.assertEqual(baseline["zCDP_rho"], rho)

        synopsis = table.loc[
            table["algorithm"] == "Sparse private synopsis (ours)"
        ].iloc[0]
        m = k.bit_length()
        self.assertEqual(
            synopsis["discrete_gaussian_sigma_squared"],
            (m + 1) * horizon / rho,
        )
        self.assertEqual(
            synopsis["max_privacy_relevant_calls"],
            (m + 1) * horizon,
        )
        self.assertEqual(synopsis["zCDP_rho"], rho)

        expected = math.ceil(
            2.0
            * math.sqrt(
                (2.0 * horizon / rho + 9.0)
                * (k + math.log(horizon) + math.log(4.0 / beta))
            )
        )
        self.assertEqual(
            padding_per_bin(k, horizon, rho, beta, rule="corrected"),
            expected,
        )

    def test_fixed_padding_rejects_boolean_and_fractional_values(self) -> None:
        for invalid in (True, np.bool_(False), 1.2):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(
                    ValueError, "nonnegative integer"
                ):
                    padding_per_bin(
                        k=2,
                        horizon=5,
                        rho=1.0,
                        beta=0.05,
                        rule="fixed",
                        fixed_padding=invalid,
                    )


if __name__ == "__main__":
    unittest.main()
