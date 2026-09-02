import math
import unittest
from unittest.mock import Mock, patch

import numpy as np

from algorithms import suffix_histograms
from categorical_algorithms import (
    categorical_suffix_histograms,
    materialize_algorithm_1_data,
    run_algorithm_1_adapter,
    run_categorical_algorithm,
)


class CategoricalAlgorithmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.binary_data = np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
            ],
            dtype=np.uint8,
        )

    def test_categorical_suffix_histograms_use_stable_base_d_order(
        self,
    ) -> None:
        data = np.array(
            [
                ["a", "b", "c"],
                ["a", "c", "c"],
                ["b", "b", "a"],
            ],
            dtype=object,
        )

        counts = categorical_suffix_histograms(
            data,
            alphabet=("a", "b", "c"),
            max_length=2,
        )

        self.assertEqual(counts.alphabet, ("a", "b", "c"))
        np.testing.assert_array_equal(
            counts[1],
            np.array(
                [
                    [2, 1, 0],
                    [0, 2, 1],
                    [1, 0, 2],
                ],
                dtype=np.int64,
            ),
        )
        # aa, ab, ac, ba, bb, bc, ca, cb, cc.  In particular,
        # (a, b) -> 0 * 3 + 1 and (b, a) -> 1 * 3 + 0.
        np.testing.assert_array_equal(
            counts[2],
            np.array(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 1, 1, 0, 1, 0, 0, 0, 0],
                    [0, 0, 0, 1, 0, 1, 0, 0, 1],
                ],
                dtype=np.int64,
            ),
        )

    def test_categorical_suffix_histograms_match_binary_special_case(
        self,
    ) -> None:
        expected = suffix_histograms(self.binary_data, 3)
        actual = categorical_suffix_histograms(
            self.binary_data,
            alphabet=(0, 1),
            max_length=3,
        )

        for ell in range(1, 4):
            np.testing.assert_array_equal(actual[ell], expected[ell])

    def test_categorical_suffix_histograms_keep_unobserved_bins(
        self,
    ) -> None:
        counts = categorical_suffix_histograms(
            np.array([["a", "c"], ["c", "a"]], dtype=object),
            alphabet=("a", "b", "c", "d"),
            max_length=2,
        )

        self.assertEqual(counts[1].shape, (2, 4))
        self.assertEqual(counts[2].shape, (2, 16))
        np.testing.assert_array_equal(
            np.flatnonzero(counts[2][1]),
            np.array([2, 8]),
        )

    def test_black_box_receives_lsb_encoding_and_transformed_parameters(
        self,
    ) -> None:
        data = np.array(
            [["a", "b"], ["c", "a"]],
            dtype=object,
        )
        rng = np.random.default_rng(123)
        calls: list[dict[str, object]] = []

        def binary_algorithm(**kwargs: object) -> np.ndarray:
            calls.append(kwargs)
            return np.array(
                [
                    [1, 0, 0, 1],
                    [1, 1, 0, 0],
                ],
                dtype=np.uint8,
            )

        result = run_categorical_algorithm(
            data,
            alphabet=("a", "b", "c"),
            k=1,
            rho=0.7,
            rng=rng,
            binary_algorithm=binary_algorithm,
            fallback_category="c",
            binary_algorithm_kwargs={"marker": 17},
        )

        self.assertEqual(len(calls), 1)
        call = calls[0]
        np.testing.assert_array_equal(
            call["data"],
            np.array(
                [[0, 0, 1, 0], [0, 1, 0, 0]],
                dtype=np.uint8,
            ),
        )
        self.assertEqual(call["k"], 2)
        self.assertEqual(call["rho"], 0.7)
        self.assertIs(call["rng"], rng)
        self.assertEqual(call["marker"], 17)
        np.testing.assert_array_equal(
            result["synthetic_data"],
            np.array(
                [["b", "c"], ["c", "a"]],
                dtype=object,
            ),
        )
        self.assertEqual(result["bits_per_category"], 2)
        self.assertEqual(result["binary_window_length"], 2)
        self.assertEqual(result["binary_horizon"], 4)
        self.assertEqual(result["mechanism"], "categorical")
        self.assertNotIn("binary_synthetic_data", result)

    def test_identity_black_box_round_trips_explicit_unobserved_alphabet(
        self,
    ) -> None:
        data = np.array(
            [["a", "e"], ["e", "a"]],
            dtype=object,
        )
        observed: dict[str, object] = {}

        def identity(**kwargs: object) -> np.ndarray:
            observed.update(kwargs)
            return np.asarray(kwargs["data"]).copy()

        result = run_categorical_algorithm(
            data,
            alphabet=("a", "b", "c", "d", "e"),
            k=2,
            rho=1.0,
            rng=np.random.default_rng(9),
            binary_algorithm=identity,
        )

        np.testing.assert_array_equal(result["synthetic_data"], data)
        self.assertEqual(result["bits_per_category"], 3)
        self.assertEqual(observed["k"], 6)
        self.assertEqual(np.asarray(observed["data"]).shape, (2, 6))

    def test_binary_black_box_must_preserve_population_size(self) -> None:
        def padded(**kwargs: object) -> np.ndarray:
            horizon = np.asarray(kwargs["data"]).shape[1]
            return np.zeros((7, horizon), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "population size"):
            run_categorical_algorithm(
                np.array([["x"], ["y"]], dtype=object),
                alphabet=("x", "y", "z"),
                k=1,
                rho=1.0,
                rng=np.random.default_rng(2),
                binary_algorithm=padded,
            )

    def test_invalid_code_uses_first_category_as_default_fallback(self) -> None:
        result = run_categorical_algorithm(
            np.array([["a"]], dtype=object),
            alphabet=("a", "b", "c"),
            k=1,
            rho=1.0,
            rng=np.random.default_rng(3),
            binary_algorithm=Mock(
                return_value=np.array([[1, 1]], dtype=np.uint8)
            ),
        )

        np.testing.assert_array_equal(
            result["synthetic_data"], np.array([["a"]], dtype=object)
        )
        self.assertEqual(result["fallback_category"], "a")

    def test_materializer_reproduces_every_algorithm_1_histogram(self) -> None:
        k = 3
        counts = suffix_histograms(self.binary_data, k)

        first = materialize_algorithm_1_data(
            counts,
            population_size=self.binary_data.shape[0],
            k=k,
            horizon=self.binary_data.shape[1],
        )
        second = materialize_algorithm_1_data(
            counts,
            population_size=self.binary_data.shape[0],
            k=k,
            horizon=self.binary_data.shape[1],
        )

        expected = np.array(
            [
                [0, 0, 1, 0],
                [0, 1, 1, 0],
                [1, 0, 1, 1],
                [1, 1, 0, 0],
                [1, 1, 1, 1],
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(second, expected)
        realized_counts = suffix_histograms(first, k)
        for ell in range(1, k + 1):
            np.testing.assert_array_equal(realized_counts[ell], counts[ell])

    def test_materializer_handles_k_one(self) -> None:
        data = np.array([[0, 1, 1], [1, 0, 1]], dtype=np.uint8)
        counts = suffix_histograms(data, 1)

        result = materialize_algorithm_1_data(
            counts,
            population_size=2,
            k=1,
            horizon=3,
        )

        np.testing.assert_array_equal(
            suffix_histograms(result, 1)[1], counts[1]
        )

    def test_algorithm_1_adapter_treats_algorithm_as_a_black_box(self) -> None:
        k = 3
        counts = suffix_histograms(self.binary_data, k)
        rng = np.random.default_rng(31)
        black_box_result = {
            "name": "test mechanism",
            "counts": counts,
            "population_size": self.binary_data.shape[0],
        }

        with patch(
            "categorical_algorithms.run_algorithm_1",
            return_value=black_box_result,
        ) as algorithm:
            synthetic = run_algorithm_1_adapter(
                data=self.binary_data,
                k=k,
                rho=0.4,
                rng=rng,
                true_counts=counts,
            )

        algorithm.assert_called_once_with(
            data=self.binary_data,
            k=k,
            rho=0.4,
            rng=rng,
            true_counts=counts,
        )
        realized_counts = suffix_histograms(synthetic, k)
        for ell in range(1, k + 1):
            np.testing.assert_array_equal(realized_counts[ell], counts[ell])

    def test_real_algorithm_1_integration_returns_categorical_rows(self) -> None:
        data = np.array(
            [
                ["red", "green", "blue"],
                ["blue", "green", "red"],
                ["green", "red", "green"],
            ],
            dtype=object,
        )

        result = run_categorical_algorithm(
            data,
            alphabet=("red", "green", "blue"),
            k=2,
            rho=0.8,
            rng=np.random.default_rng(44),
        )

        synthetic = result["synthetic_data"]
        self.assertEqual(synthetic.shape, data.shape)
        self.assertEqual(synthetic.dtype, object)
        self.assertTrue(
            set(synthetic.flat).issubset({"red", "green", "blue"})
        )

    def test_rejects_invalid_categorical_inputs_before_black_box_call(
        self,
    ) -> None:
        algorithm = Mock(return_value=np.zeros((1, 2), dtype=np.uint8))
        rng = np.random.default_rng(1)
        valid_data = np.array([["a"]], dtype=object)
        cases = [
            (np.empty((0, 1), dtype=object), ("a", "b"), 1, 1.0, {}),
            (valid_data, ("a",), 1, 1.0, {}),
            (valid_data, ("a", "a"), 1, 1.0, {}),
            (valid_data, {"a", "b"}, 1, 1.0, {}),
            (np.array([["c"]], dtype=object), ("a", "b"), 1, 1.0, {}),
            (valid_data, ("a", "b"), 0, 1.0, {}),
            (valid_data, ("a", "b"), 1, math.inf, {}),
            (valid_data, ("a", "b"), 1, 1.0, {"k": 4}),
        ]

        for data, alphabet, k, rho, kwargs in cases:
            with self.subTest(data=data, alphabet=alphabet, k=k, rho=rho):
                with self.assertRaises(ValueError):
                    run_categorical_algorithm(
                        data,
                        alphabet=alphabet,
                        k=k,
                        rho=rho,
                        rng=rng,
                        binary_algorithm=algorithm,
                        binary_algorithm_kwargs=kwargs,
                    )

        with self.assertRaisesRegex(ValueError, "fallback_category"):
            run_categorical_algorithm(
                valid_data,
                alphabet=("a", "b"),
                k=1,
                rho=1.0,
                rng=rng,
                binary_algorithm=algorithm,
                fallback_category="c",
            )
        algorithm.assert_not_called()

    def test_rejects_malformed_binary_black_box_outputs(self) -> None:
        data = np.array([["a", "b"]], dtype=object)
        invalid_outputs = [
            None,
            np.zeros(4, dtype=np.uint8),
            np.zeros((0, 4), dtype=np.uint8),
            np.zeros((1, 3), dtype=np.uint8),
            np.array([[0, 0, 0, 2]], dtype=np.int64),
        ]

        for output in invalid_outputs:
            with self.subTest(output=output):
                with self.assertRaises(ValueError):
                    run_categorical_algorithm(
                        data,
                        alphabet=("a", "b", "c"),
                        k=1,
                        rho=1.0,
                        rng=np.random.default_rng(5),
                        binary_algorithm=Mock(return_value=output),
                    )

    def test_rejects_malformed_algorithm_1_counts(self) -> None:
        k = 3
        truth = suffix_histograms(self.binary_data, k)

        malformed: list[dict[int, np.ndarray]] = []
        missing = dict(truth)
        del missing[2]
        malformed.append(missing)

        floating = {ell: values.copy() for ell, values in truth.items()}
        floating[1] = floating[1].astype(float)
        malformed.append(floating)

        negative = {ell: values.copy() for ell, values in truth.items()}
        negative[1][0, 0] = -1
        malformed.append(negative)

        wrong_shape = {ell: values.copy() for ell, values in truth.items()}
        wrong_shape[3] = wrong_shape[3][:, :-1]
        malformed.append(wrong_shape)

        nonzero_before_release = {
            ell: values.copy() for ell, values in truth.items()
        }
        nonzero_before_release[3][0, 0] = 1
        malformed.append(nonzero_before_release)

        wrong_total = {ell: values.copy() for ell, values in truth.items()}
        wrong_total[1][0, 0] += 1
        malformed.append(wrong_total)

        wrong_within_margin = {
            ell: values.copy() for ell, values in truth.items()
        }
        wrong_within_margin[2][1] = np.array([0, 2, 1, 2])
        malformed.append(wrong_within_margin)

        wrong_cross_margin = {
            ell: values.copy() for ell, values in truth.items()
        }
        wrong_cross_margin[2][1] = np.array([0, 1, 2, 2])
        malformed.append(wrong_cross_margin)

        for counts in malformed:
            with self.subTest(counts=counts):
                with self.assertRaises(ValueError):
                    materialize_algorithm_1_data(
                        counts,
                        population_size=self.binary_data.shape[0],
                        k=k,
                        horizon=self.binary_data.shape[1],
                    )

    def test_algorithm_1_adapter_rejects_malformed_results(self) -> None:
        counts = suffix_histograms(self.binary_data, 2)
        invalid_results = [
            None,
            {},
            {"population_size": True, "counts": counts},
            {
                "population_size": self.binary_data.shape[0] + 1,
                "counts": counts,
            },
            {
                "population_size": self.binary_data.shape[0],
                "counts": None,
            },
        ]

        for invalid_result in invalid_results:
            with self.subTest(result=invalid_result):
                with (
                    patch(
                        "categorical_algorithms.run_algorithm_1",
                        return_value=invalid_result,
                    ),
                    self.assertRaises(ValueError),
                ):
                    run_algorithm_1_adapter(
                        data=self.binary_data,
                        k=2,
                        rho=1.0,
                        rng=np.random.default_rng(8),
                    )


if __name__ == "__main__":
    unittest.main()
