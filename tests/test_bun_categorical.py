import unittest
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np

from algorithms import bun_blackbox_categorical, suffix_histograms
from categorical_algorithms import run_categorical_algorithm


class BunBlackboxCategoricalTests(unittest.TestCase):
    def test_calls_bun_once_with_lsb_encoding_and_transformed_parameters(
        self,
    ) -> None:
        data = np.array(
            [["a", "b", "e"], ["e", "c", "d"]],
            dtype=object,
        )
        alphabet = ("a", "b", "c", "d", "e")
        # Four padded rows containing only valid three-bit category codes.
        binary_rows = np.array(
            [
                [0, 0, 0, 1, 0, 0, 0, 0, 1],  # a, b, e
                [0, 0, 1, 1, 1, 0, 0, 1, 0],  # e, d, c
                [0, 1, 0, 0, 0, 0, 1, 1, 0],  # c, a, d
                [1, 0, 0, 0, 0, 1, 0, 0, 0],  # b, e, a
            ],
            dtype=np.uint8,
        )
        bun_result = {
            "counts": suffix_histograms(binary_rows, 6),
            "population_size": binary_rows.shape[0],
            "padding_per_bin": 11,
        }
        rng = np.random.default_rng(123)

        with patch(
            "algorithms.run_algorithm_2", return_value=bun_result
        ) as bun:
            result = bun_blackbox_categorical(
                data,
                alphabet,
                k=2,
                rho=0.7,
                n_pad=11,
                rng=rng,
            )

        bun.assert_called_once()
        call = bun.call_args.kwargs
        np.testing.assert_array_equal(
            call["data"],
            np.array(
                [
                    # a=000, b=100, e=001 (LSB first)
                    [0, 0, 0, 1, 0, 0, 0, 0, 1],
                    # e=001, c=010, d=110 (LSB first)
                    [0, 0, 1, 0, 1, 0, 1, 1, 0],
                ],
                dtype=np.uint8,
            ),
        )
        self.assertEqual(np.asarray(call["data"]).shape, (2, 9))
        self.assertEqual(call["k"], 6)
        self.assertEqual(np.asarray(call["data"]).shape[1], 9)
        self.assertEqual(call["rho"], 0.7)
        self.assertEqual(call["n_pad"], 11)
        self.assertIs(call["rng"], rng)

        self.assertEqual(result["population_size"], 4)
        self.assertEqual(result["synthetic_data"].shape, (4, 3))
        self.assertEqual(result["binary_window_length"], 6)
        self.assertEqual(result["binary_horizon"], 9)
        self.assertEqual(result["release_times"], (2, 3))
        self.assertEqual(result["mechanism"], "bun_blackbox_categorical")
        self.assertNotIn("counts", result)
        self.assertNotIn("binary_synthetic_data", result)
        self.assertEqual(
            Counter(map(tuple, result["synthetic_data"])),
            Counter(
                {
                    ("a", "b", "e"): 1,
                    ("e", "d", "c"): 1,
                    ("c", "a", "d"): 1,
                    ("b", "e", "a"): 1,
                }
            ),
        )

    def test_invalid_codes_use_same_first_category_fallback(self) -> None:
        alphabet = ("a", "b", "c")
        binary_rows = np.array(
            [
                [0, 0],  # a
                [1, 0],  # b
                [0, 1],  # c
                [1, 1],  # invalid code 3
            ],
            dtype=np.uint8,
        )
        bun_binary = Mock(
            return_value={
                "counts": suffix_histograms(binary_rows, 2),
                "population_size": binary_rows.shape[0],
            }
        )

        bun_result = bun_blackbox_categorical(
            np.array([["b"]], dtype=object),
            alphabet,
            k=1,
            rho=1.0,
            n_pad=0,
            rng=np.random.default_rng(5),
            binary_algorithm=bun_binary,
        )
        existing_result = run_categorical_algorithm(
            np.array([["b"]], dtype=object),
            alphabet,
            k=1,
            rho=1.0,
            rng=np.random.default_rng(6),
            binary_algorithm=Mock(
                return_value=np.array([[1, 1]], dtype=np.uint8)
            ),
        )

        bun_binary.assert_called_once()
        self.assertEqual(bun_result["fallback_category"], "a")
        self.assertEqual(
            bun_result["fallback_category"],
            existing_result["fallback_category"],
        )
        self.assertEqual(
            Counter(bun_result["synthetic_data"].flat),
            Counter({"a": 2, "b": 1, "c": 1}),
        )
        self.assertTrue(
            set(bun_result["synthetic_data"].flat).issubset(alphabet)
        )
        np.testing.assert_array_equal(
            existing_result["synthetic_data"],
            np.array([["a"]], dtype=object),
        )

    def test_materialization_preserves_padded_population_across_releases(
        self,
    ) -> None:
        # d=2 gives b=1, so native categorical histograms can directly check
        # every materialized Bun length-k binary release.
        binary_rows = np.array(
            [
                [0, 0, 1, 0],
                [0, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 1, 0, 0],
                [1, 1, 1, 0],
            ],
            dtype=np.uint8,
        )
        counts = suffix_histograms(binary_rows, 2)

        result = bun_blackbox_categorical(
            np.array([[0, 1, 0, 1], [1, 0, 1, 0]], dtype=np.uint8),
            alphabet=(0, 1),
            k=2,
            rho=0.4,
            n_pad=3,
            rng=np.random.default_rng(7),
            binary_algorithm=Mock(
                return_value={
                    "counts": counts,
                    "population_size": binary_rows.shape[0],
                }
            ),
        )

        synthetic = result["synthetic_data"].astype(np.uint8)
        realized = suffix_histograms(synthetic, 2)
        np.testing.assert_array_equal(realized[2][1:], counts[2][1:])
        self.assertEqual(result["population_size"], binary_rows.shape[0])
        self.assertEqual(synthetic.shape, binary_rows.shape)
        self.assertEqual(result["release_times"], (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
