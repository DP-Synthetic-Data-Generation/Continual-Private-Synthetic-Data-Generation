import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from london_smartmeter import preprocess_london_smartmeter


TEST_TMP_DIR = Path(__file__).resolve().parents[1] / "tmp"


class LondonSmartMeterPreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        self.data_dir = TEST_TMP_DIR / (
            f"test_london_smartmeter_{self._testMethodName}"
        )
        self.data_dir.mkdir(exist_ok=True)
        self._fixture_paths: list[Path] = []
        self.addCleanup(self._cleanup_fixtures)

    def _cleanup_fixtures(self) -> None:
        for path in self._fixture_paths:
            path.unlink(missing_ok=True)
        try:
            self.data_dir.rmdir()
        except OSError:
            # Do not remove unexpected files from a stale test directory.
            pass

    @staticmethod
    def _day_rows(
        household: str,
        day: str,
        half_hourly_value: object,
        *,
        tariff: str = "Std",
    ) -> list[dict[str, object]]:
        """Build one complete day using interval-ending timestamps."""
        start = pd.Timestamp(day)
        return [
            {
                "LCLid": household,
                "stdorToU": tariff,
                "DateTime": start + pd.Timedelta(minutes=30 * slot),
                "KWH/hh (per half hour) ": half_hourly_value,
            }
            for slot in range(1, 49)
        ]

    def _write_partition(
        self,
        filename: str,
        rows: list[dict[str, object]],
        *,
        rename: dict[str, str] | None = None,
    ) -> Path:
        frame = pd.DataFrame(rows)
        if rename is not None:
            frame = frame.rename(columns=rename)
        path = self.data_dir / filename
        self._fixture_paths.append(path)
        frame.to_csv(path, index=False)
        return path

    def test_resolves_headers_shifts_intervals_and_uses_strict_median(self) -> None:
        rows: list[dict[str, object]] = []
        # The calibration daily totals are 48, 144, and 96, so the median is
        # 96. Equality on the first evaluation day must map to zero.
        for day, value in (
            ("2013-01-01", 1),
            ("2013-01-02", 3),
            ("2013-01-03", 2),
            ("2013-01-04", 2),
            ("2013-01-05", 4),
        ):
            rows.extend(self._day_rows("household-a", day, value))
            # A complete non-standard trajectory makes the assertion below
            # exercise tariff-header resolution and filtering as well.
            rows.extend(
                self._day_rows(
                    "time-of-use-household",
                    day,
                    value,
                    tariff="ToU",
                )
            )

        self._write_partition(
            "part_headers.csv",
            rows,
            rename={
                "LCLid": "  lClID ",
                "stdorToU": " STDORTOu  ",
                "DateTime": " dateTIME ",
                "KWH/hh (per half hour) ": " kWh/HH (PER HALF HOUR)  ",
            },
        )

        result = preprocess_london_smartmeter(
            self.data_dir,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-03",
            evaluation_start="2013-01-04",
            evaluation_end="2013-01-05",
        )

        self.assertEqual(result.household_ids, ("household-a",))
        self.assertEqual(result.matrix.dtype, np.uint8)
        np.testing.assert_array_equal(
            result.matrix,
            np.array([[0, 1]], dtype=np.uint8),
        )

    def test_missing_or_nonnumeric_expected_reading_excludes_household(
        self,
    ) -> None:
        rows: list[dict[str, object]] = []
        for household in ("complete", "missing", "nonnumeric"):
            rows.extend(self._day_rows(household, "2013-01-01", 1))
            evaluation_rows = self._day_rows(
                household,
                "2013-01-02",
                2,
            )
            if household == "missing":
                evaluation_rows.pop(17)
            elif household == "nonnumeric":
                evaluation_rows[17]["KWH/hh (per half hour) "] = "Null"
            rows.extend(evaluation_rows)

        self._write_partition("part_completeness.csv", rows)

        result = preprocess_london_smartmeter(
            self.data_dir,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-01",
            evaluation_start="2013-01-02",
            evaluation_end="2013-01-02",
        )

        self.assertEqual(result.household_ids, ("complete",))
        np.testing.assert_array_equal(
            result.matrix,
            np.array([[1]], dtype=np.uint8),
        )
        self.assertEqual(result.metadata["distinct_households"], 3)
        self.assertEqual(result.metadata["retained_households"], 1)

    def test_collapses_exact_duplicates_but_rejects_conflicts(self) -> None:
        exact_rows = self._day_rows("exact", "2013-01-01", 2)
        exact_rows += self._day_rows("exact", "2013-01-02", 1)
        exact_rows.append(dict(exact_rows[9]))

        conflicting_rows = self._day_rows(
            "conflicting",
            "2013-01-01",
            1,
        )
        conflicting_rows += self._day_rows(
            "conflicting",
            "2013-01-02",
            2,
        )
        conflict = dict(conflicting_rows[9])
        conflict["KWH/hh (per half hour) "] = 99
        conflicting_rows.append(conflict)
        self._write_partition(
            "part_duplicates.csv",
            exact_rows + conflicting_rows,
        )

        result = preprocess_london_smartmeter(
            self.data_dir,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-01",
            evaluation_start="2013-01-02",
            evaluation_end="2013-01-02",
        )

        self.assertEqual(result.household_ids, ("exact",))
        np.testing.assert_array_equal(
            result.matrix,
            np.array([[0]], dtype=np.uint8),
        )

    def test_combines_partitions_before_applying_completeness_filter(self) -> None:
        first_rows = self._day_rows("split", "2013-01-01", 1)
        first_rows += self._day_rows("calibration-only", "2013-01-01", 1)
        second_rows = self._day_rows("split", "2013-01-02", 2)
        second_rows += self._day_rows("evaluation-only", "2013-01-02", 2)

        self._write_partition("part_01.csv", first_rows)
        self._write_partition("part_02.csv", second_rows)
        # The configurable pattern must prevent unrelated CSVs in the folder
        # from being scanned as London partitions.
        ignored_path = self.data_dir / "ignored.csv"
        self._fixture_paths.append(ignored_path)
        ignored_path.write_text(
            "this,is,not,a,partition\n",
            encoding="utf-8",
        )

        result = preprocess_london_smartmeter(
            self.data_dir,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-01",
            evaluation_start="2013-01-02",
            evaluation_end="2013-01-02",
        )

        self.assertEqual(result.household_ids, ("split",))
        np.testing.assert_array_equal(
            result.matrix,
            np.array([[1]], dtype=np.uint8),
        )
        self.assertEqual(result.metadata["file_count"], 2)
        self.assertEqual(result.metadata["distinct_households"], 3)
        self.assertEqual(result.metadata["retained_households"], 1)


if __name__ == "__main__":
    unittest.main()
