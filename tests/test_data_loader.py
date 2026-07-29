import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import (
    load_binary_matrix,
    load_dataset,
    preprocess_sipp_2021,
)

TEST_TMP_DIR = Path(__file__).resolve().parents[1] / "tmp"


class SippPreprocessingTests(unittest.TestCase):
    def _fixture_path(self, name: str) -> Path:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / name
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    @staticmethod
    def _person_rows(
        ssuid: int,
        shhadid: int,
        pnum: int,
        relation: int,
        values: list[float | None],
    ) -> list[dict[str, object]]:
        return [
            {
                "SSUID": ssuid,
                "SHHADID": shhadid,
                "PNUM": pnum,
                "ERELRPE": relation,
                "MONTHCODE": month,
                "THINCPOVT2": value,
            }
            for month, value in enumerate(values, start=1)
        ]

    def test_selects_one_complete_reference_series_per_household(self) -> None:
        rows: list[dict[str, object]] = []

        # The non-reference person's conflicting values must not create a
        # second trajectory or replace the reference person's history.
        rows += self._person_rows(
            100, 11, 101, 1, [0.5, 1.0] + [2.0] * 10
        )
        rows += self._person_rows(100, 11, 102, 3, [0.2] * 12)

        # Select the reference series first, then remove this household because
        # that series has a missing month. A complete non-reference series does
        # not rescue it.
        missing_series: list[float | None] = [2.0] * 12
        missing_series[5] = None
        rows += self._person_rows(200, 11, 101, 1, missing_series)
        rows += self._person_rows(200, 11, 102, 3, [0.2] * 12)

        # SHHADID differentiates two households spawned from the same SSUID.
        rows += self._person_rows(300, 11, 101, 1, [2.0] * 12)
        rows += self._person_rows(300, 21, 102, 2, [0.2] * 12)

        path = self._fixture_path("test_sipp_preprocessing.csv")
        pd.DataFrame(rows).to_csv(path, sep="|", index=False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            matrix = preprocess_sipp_2021(path, chunk_rows=7)

        expected = np.array(
            [
                [1, 0] + [0] * 10,
                [0] * 12,
                [1] * 12,
            ],
            dtype=np.uint8,
        )
        np.testing.assert_array_equal(matrix, expected)

    def test_rejects_nonpositive_chunk_size(self) -> None:
        path = self._fixture_path("test_sipp_invalid_chunk.csv")
        path.write_text(
            "SSUID|SHHADID|PNUM|MONTHCODE|THINCPOVT2\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            preprocess_sipp_2021(path, chunk_rows=0)

    def test_supports_a_configurable_leading_horizon(self) -> None:
        values: list[float | None] = [0.5, 1.0, 2.0] + [None] * 9
        rows = self._person_rows(100, 11, 101, 1, values)
        path = self._fixture_path("test_sipp_horizon.csv")
        pd.DataFrame(rows).to_csv(path, sep="|", index=False)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            matrix = preprocess_sipp_2021(
                path,
                chunk_rows=5,
                horizon=3,
            )

        np.testing.assert_array_equal(
            matrix,
            np.array([[1, 0, 0]], dtype=np.uint8),
        )

    def test_demo_mode_generates_the_configured_horizon(self) -> None:
        matrix = load_dataset(
            mode="demo",
            path="unused",
            auto_download_sipp=False,
            max_users=None,
            seed=123,
            demo_n_users=7,
            demo_initial_one_probability=0.1,
            demo_zero_to_one_probability=0.2,
            demo_one_to_one_probability=0.8,
            horizon=3,
        )

        self.assertEqual(matrix.shape, (7, 3))

    def test_demo_horizon_is_not_limited_to_twelve(self) -> None:
        matrix = load_dataset(
            mode="demo",
            path="unused",
            auto_download_sipp=False,
            max_users=None,
            seed=123,
            demo_n_users=7,
            demo_initial_one_probability=0.1,
            demo_zero_to_one_probability=0.2,
            demo_one_to_one_probability=0.8,
            horizon=20,
        )

        self.assertEqual(matrix.shape, (7, 20))

    def test_demo_mode_requires_an_explicit_horizon(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "HORIZON.*positive integer.*demo",
        ):
            load_dataset(
                mode="demo",
                path="unused",
                auto_download_sipp=False,
                max_users=None,
                seed=123,
                demo_n_users=7,
                demo_initial_one_probability=0.1,
                demo_zero_to_one_probability=0.2,
                demo_one_to_one_probability=0.8,
                horizon=None,
            )

    def test_matrix_mode_loads_a_preprocessed_binary_csv(self) -> None:
        path = self._fixture_path("test_binary_matrix.csv")
        expected = np.array([[0, 1, 1], [1, 0, 1]], dtype=np.uint8)
        pd.DataFrame(expected).to_csv(path, index=False)

        matrix = load_binary_matrix(path)

        np.testing.assert_array_equal(matrix, expected)

    def test_matrix_mode_rejects_raw_sipp_with_actionable_message(self) -> None:
        path = self._fixture_path("test_raw_sipp_in_matrix_mode.csv")
        pd.DataFrame(
            self._person_rows(100, 11, 101, 1, [0.5])
        ).to_csv(path, index=False)

        with self.assertRaisesRegex(
            ValueError,
            r"raw SIPP.*DATASET_MODE = 'sipp'",
        ):
            load_binary_matrix(path)


if __name__ == "__main__":
    unittest.main()
