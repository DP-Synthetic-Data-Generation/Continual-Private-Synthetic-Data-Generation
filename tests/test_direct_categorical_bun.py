import math
import unittest
from unittest.mock import patch

import numpy as np

from algorithms import run_algorithm_2, suffix_histograms
from categorical_algorithms import (
    categorical_suffix_histograms,
    run_bun_direct_categorical,
)
from metrics import categorical_padding_per_bin


class DirectCategoricalBunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.alphabet = ("a", "b", "c")
        self.data = np.array(
            [
                ["a", "b", "c", "a"],
                ["a", "c", "a", "b"],
                ["b", "a", "c", "c"],
                ["b", "b", "a", "a"],
                ["c", "a", "b", "c"],
                ["c", "c", "b", "b"],
            ],
            dtype=object,
        )

    def test_zero_noise_d3_reproduces_padded_truth_and_margins(self) -> None:
        k = 2
        n_pad = 2
        truth = categorical_suffix_histograms(
            self.data,
            self.alphabet,
            max_length=k,
        )
        rounds = self.data.shape[1] - k + 1

        with patch(
            "categorical_algorithms._sample_discrete_gaussian",
            side_effect=[
                np.zeros(len(self.alphabet) ** k, dtype=np.int64)
                for _ in range(rounds)
            ],
        ):
            result = run_bun_direct_categorical(
                self.data,
                self.alphabet,
                k=k,
                rho=0.5,
                n_pad=n_pad,
                rng=np.random.default_rng(123),
                true_counts=truth,
            )

        synthetic = np.asarray(result["synthetic_data"])
        realized = categorical_suffix_histograms(
            synthetic,
            self.alphabet,
            max_length=k,
        )
        first_release = k - 1
        for ell in range(1, k + 1):
            marginal_padding = len(self.alphabet) ** (k - ell) * n_pad
            np.testing.assert_array_equal(
                realized[ell][first_release:],
                truth[ell][first_release:] + marginal_padding,
            )

        expected_overhead = len(self.alphabet) ** k * n_pad
        self.assertEqual(
            synthetic.shape,
            (self.data.shape[0] + expected_overhead, self.data.shape[1]),
        )
        self.assertEqual(result["population_size"], synthetic.shape[0])
        self.assertEqual(result["planned_padding"], expected_overhead)
        self.assertEqual(result["realized_population_overhead"], expected_overhead)
        self.assertEqual(result["release_times"], (2, 3, 4))
        self.assertEqual(result["window_domain_size"], 9)
        self.assertEqual(result["alphabet"], self.alphabet)
        self.assertTrue(set(synthetic.flat).issubset(self.alphabet))

    def test_k_one_zero_noise_reproduces_every_categorical_histogram(self) -> None:
        data = np.array(
            [
                ["a", "b", "c"],
                ["a", "c", "a"],
                ["b", "b", "a"],
                ["c", "a", "b"],
            ],
            dtype=object,
        )
        n_pad = 3
        truth = categorical_suffix_histograms(data, self.alphabet, 1)

        with patch(
            "categorical_algorithms._sample_discrete_gaussian",
            side_effect=[np.zeros(3, dtype=np.int64) for _ in range(3)],
        ):
            result = run_bun_direct_categorical(
                data,
                self.alphabet,
                k=1,
                rho=1.0,
                n_pad=n_pad,
                rng=np.random.default_rng(77),
            )

        synthetic = np.asarray(result["synthetic_data"])
        realized = categorical_suffix_histograms(
            synthetic,
            self.alphabet,
            max_length=1,
        )
        np.testing.assert_array_equal(realized[1], truth[1] + n_pad)
        self.assertEqual(synthetic.shape, (data.shape[0] + 3 * n_pad, 3))
        self.assertEqual(result["release_times"], (1, 2, 3))

    def test_binary_alphabet_matches_binary_bun_when_rounding_is_exact(
        self,
    ) -> None:
        data = np.array(
            [
                [0, 0, 1, 0],
                [0, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 1, 0, 0],
            ],
            dtype=np.uint8,
        )
        k = 2
        n_pad = 2
        binary_truth = suffix_histograms(data, k)
        categorical_truth = categorical_suffix_histograms(data, (0, 1), k)
        rounds = data.shape[1] - k + 1

        with (
            patch(
                "algorithms._sample_discrete_gaussian",
                side_effect=[
                    np.zeros(1 << k, dtype=np.int64)
                    for _ in range(rounds)
                ],
            ),
            patch(
                "categorical_algorithms._sample_discrete_gaussian",
                side_effect=[
                    np.zeros(1 << k, dtype=np.int64)
                    for _ in range(rounds)
                ],
            ),
        ):
            binary = run_algorithm_2(
                data,
                k,
                rho=0.5,
                n_pad=n_pad,
                rng=np.random.default_rng(1),
                true_counts=binary_truth,
            )
            direct = run_bun_direct_categorical(
                data,
                (0, 1),
                k,
                rho=0.5,
                n_pad=n_pad,
                rng=np.random.default_rng(2),
                true_counts=categorical_truth,
            )

        direct_counts = categorical_suffix_histograms(
            np.asarray(direct["synthetic_data"]),
            (0, 1),
            k,
        )
        np.testing.assert_array_equal(
            direct_counts[k][k - 1 :],
            binary["counts"][k][k - 1 :],
        )
        self.assertEqual(direct["population_size"], binary["population_size"])

    def test_replace_one_noise_calibration_and_draw_metadata(self) -> None:
        k = 3
        rho = 0.4
        rounds = self.data.shape[1] - k + 1
        domain_size = len(self.alphabet) ** k
        expected_sigma_squared = rounds / rho
        rng = np.random.default_rng(19)
        calls: list[tuple[float, int, np.random.Generator]] = []

        def zero_sampler(
            sigma_squared: float,
            size: int,
            supplied_rng: np.random.Generator,
        ) -> np.ndarray:
            calls.append((sigma_squared, size, supplied_rng))
            return np.zeros(size, dtype=np.int64)

        with patch(
            "categorical_algorithms._sample_discrete_gaussian",
            side_effect=zero_sampler,
        ):
            result = run_bun_direct_categorical(
                self.data,
                self.alphabet,
                k=k,
                rho=rho,
                n_pad=1,
                rng=rng,
            )

        self.assertEqual(len(calls), rounds)
        for sigma_squared, size, supplied_rng in calls:
            self.assertEqual(sigma_squared, expected_sigma_squared)
            self.assertEqual(size, domain_size)
            self.assertIs(supplied_rng, rng)
        self.assertEqual(result["sigma_squared"], expected_sigma_squared)
        self.assertEqual(result["noise_draws"], rounds * domain_size)
        self.assertEqual(result["mechanism"], "bun_direct_categorical")

    def test_seeded_balanced_rounding_handles_both_discrepancy_signs(self) -> None:
        data = np.array(
            [
                ["a", "a", "b"],
                ["b", "b", "c"],
                ["c", "c", "a"],
            ],
            dtype=object,
        )
        truth = categorical_suffix_histograms(data, self.alphabet, 1)
        noises = (
            np.zeros(3, dtype=np.int64),
            np.array([-1, 0, 0], dtype=np.int64),
            np.array([1, 0, 0], dtype=np.int64),
        )

        def run_once() -> dict[str, object]:
            with patch(
                "categorical_algorithms._sample_discrete_gaussian",
                side_effect=[noise.copy() for noise in noises],
            ):
                return run_bun_direct_categorical(
                    data,
                    self.alphabet,
                    k=1,
                    rho=1.0,
                    n_pad=4,
                    rng=np.random.default_rng(314159),
                )

        first = run_once()
        second = run_once()
        np.testing.assert_array_equal(
            first["synthetic_data"],
            second["synthetic_data"],
        )

        realized = categorical_suffix_histograms(
            np.asarray(first["synthetic_data"]),
            self.alphabet,
            max_length=1,
        )[1]
        positive_discrepancy_adjustment = (
            realized[1] - (truth[1][1] + 4 + noises[1])
        )
        negative_discrepancy_adjustment = (
            realized[2] - (truth[1][2] + 4 + noises[2])
        )

        np.testing.assert_array_equal(
            np.sort(positive_discrepancy_adjustment),
            np.array([0, 0, 1]),
        )
        np.testing.assert_array_equal(
            np.sort(negative_discrepancy_adjustment),
            np.array([-1, 0, 0]),
        )
        self.assertEqual(int(realized[0].sum()), int(realized[1].sum()))
        self.assertEqual(int(realized[1].sum()), int(realized[2].sum()))
        self.assertEqual(first["rounding_events"], 2)

    def test_negative_reconciled_count_fails_the_whole_trial(self) -> None:
        data = np.array(
            [["a", "a"], ["b", "b"], ["c", "c"]],
            dtype=object,
        )

        with patch(
            "categorical_algorithms._sample_discrete_gaussian",
            side_effect=[
                np.zeros(3, dtype=np.int64),
                np.array([-20, 0, 0], dtype=np.int64),
            ],
        ):
            with self.assertRaisesRegex(RuntimeError, "negative count at time 2"):
                run_bun_direct_categorical(
                    data,
                    self.alphabet,
                    k=1,
                    rho=1.0,
                    n_pad=0,
                    rng=np.random.default_rng(5),
                )

    def test_rejects_invalid_parameters_and_true_counts(self) -> None:
        base_kwargs = {
            "data": self.data,
            "alphabet": self.alphabet,
            "k": 2,
            "rho": 1.0,
            "n_pad": 1,
            "rng": np.random.default_rng(1),
        }
        invalid_cases = (
            ({"alphabet": ("a",)}, "at least two"),
            ({"k": 0}, "integer in \\[1, horizon\\]"),
            ({"k": True}, "integer in \\[1, horizon\\]"),
            ({"rho": 0.0}, "positive and finite"),
            ({"rho": math.inf}, "positive and finite"),
            ({"n_pad": -1}, "nonnegative integer"),
            ({"n_pad": 1.5}, "nonnegative integer"),
            ({"n_pad": True}, "nonnegative integer"),
        )
        for replacement, message in invalid_cases:
            with self.subTest(replacement=replacement):
                kwargs = dict(base_kwargs)
                kwargs.update(replacement)
                with self.assertRaisesRegex(ValueError, message):
                    run_bun_direct_categorical(**kwargs)

        with self.assertRaisesRegex(ValueError, "outside the alphabet"):
            run_bun_direct_categorical(
                np.array([["a", "unknown"]], dtype=object),
                self.alphabet,
                k=1,
                rho=1.0,
                n_pad=1,
                rng=np.random.default_rng(2),
            )

        with self.assertRaisesRegex(ValueError, "must contain"):
            run_bun_direct_categorical(**base_kwargs, true_counts={})

        wrong_shape = {2: np.zeros((self.data.shape[1], 8), dtype=np.int64)}
        with self.assertRaisesRegex(ValueError, "must have shape"):
            run_bun_direct_categorical(
                **base_kwargs,
                true_counts=wrong_shape,
            )


class DirectCategoricalPaddingTests(unittest.TestCase):
    def test_native_domain_padding_formulas(self) -> None:
        k = 4
        horizon = 13
        rho = 0.7
        beta = 0.03
        alphabet_size = 5
        log_domain_size = k * math.log(alphabet_size)

        expected_corrected = math.ceil(
            2.0
            * math.sqrt(
                (2.0 * horizon / rho + 9.0)
                * (
                    log_domain_size
                    + math.log(horizon)
                    + math.log(4.0 / beta)
                )
            )
        )
        rounds = horizon - k + 1
        expected_original = math.ceil(
            (math.sqrt(2.0 * rounds / rho) + 1.0 / math.sqrt(2.0))
            * math.sqrt(
                log_domain_size + math.log(rounds) - math.log(beta)
            )
        )

        self.assertEqual(
            categorical_padding_per_bin(
                k,
                horizon,
                rho,
                beta,
                alphabet_size,
                rule="corrected",
            ),
            expected_corrected,
        )
        self.assertEqual(
            categorical_padding_per_bin(
                k,
                horizon,
                rho,
                beta,
                alphabet_size,
                rule="bun-original",
            ),
            expected_original,
        )
        self.assertEqual(
            categorical_padding_per_bin(
                k,
                horizon,
                rho,
                beta,
                alphabet_size,
                rule="fixed",
                fixed_padding=17,
            ),
            17,
        )

    def test_padding_validation(self) -> None:
        valid = {
            "k": 2,
            "horizon": 5,
            "rho": 1.0,
            "beta": 0.05,
            "alphabet_size": 3,
        }
        invalid_cases = (
            ({"k": 0}, "1 <= k <= horizon"),
            ({"horizon": True}, "integer parameters"),
            ({"alphabet_size": 1}, "at least 2"),
            ({"alphabet_size": True}, "at least 2"),
            ({"rho": 0.0}, "positive and finite"),
            ({"beta": 1.0}, "lie in \\(0,1\\)"),
            ({"rule": "unknown"}, "PADDING_RULE"),
            (
                {"rule": "fixed", "fixed_padding": -1},
                "nonnegative integer",
            ),
        )
        for replacement, message in invalid_cases:
            with self.subTest(replacement=replacement):
                kwargs = dict(valid)
                kwargs.update(replacement)
                with self.assertRaisesRegex(ValueError, message):
                    categorical_padding_per_bin(**kwargs)


if __name__ == "__main__":
    unittest.main()
