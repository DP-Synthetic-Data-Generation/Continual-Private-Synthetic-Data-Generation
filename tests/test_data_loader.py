import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import preprocess_sipp_2021

TEST_TMP_DIR = Path(__file__).resolve().parents[1] / "tmp"


class SippPreprocessingTests(unittest.TestCase):
    def _fixture_path(self, name: str) -> Path:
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


if __name__ == "__main__":
    unittest.main()
