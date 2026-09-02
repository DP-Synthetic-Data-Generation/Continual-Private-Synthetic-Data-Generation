import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from london_smartmeter import (
    preprocess_london_smartmeter,
    preprocess_london_smartmeter_categorical,
)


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

    @staticmethod
    def _day_rows_with_values(
        household: str,
        day: str,
        half_hourly_values: list[object],
        *,
        tariff: str = "Std",
    ) -> list[dict[str, object]]:
        """Build one interval-ending day from 48 individual readings."""
        if len(half_hourly_values) != 48:
            raise ValueError("A complete day must contain 48 half-hour values")
        start = pd.Timestamp(day)
        return [
            {
                "LCLid": household,
                "stdorToU": tariff,
                "DateTime": start + pd.Timedelta(minutes=30 * slot),
                "KWH/hh (per half hour) ": value,
            }
            for slot, value in enumerate(half_hourly_values, start=1)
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

    def test_resolves_headers_outputs_half_hours_and_uses_strict_median(
        self,
    ) -> None:
        rows: list[dict[str, object]] = []
        # The calibration half-hour readings are 1, 3, and 2 on three days,
        # so the per-household median is 2. Equality must map to zero.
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
            np.array([[0] * 48 + [1] * 48], dtype=np.uint8),
        )
        self.assertEqual(result.matrix.shape, (1, 2 * 48))
        self.assertEqual(result.metadata["time_step"], "half_hour")
        self.assertEqual(result.metadata["time_step_minutes"], 30)
        self.assertEqual(result.metadata["calibration_time_steps"], 3 * 48)
        self.assertEqual(result.metadata["evaluation_time_steps"], 2 * 48)
        self.assertEqual(
            result.metadata["configured_evaluation_time_steps"],
            2 * 48,
        )

    def test_interval_ending_midnight_belongs_to_preceding_day(self) -> None:
        calibration = [2] * 48
        evaluation = [2] * 48
        evaluation[0] = 3
        evaluation[-1] = 4
        rows = self._day_rows_with_values(
            "household-a",
            "2013-01-01",
            calibration,
        )
        rows += self._day_rows_with_values(
            "household-a",
            "2013-01-02",
            evaluation,
        )
        self._write_partition("part_interval_boundaries.csv", rows)

        result = preprocess_london_smartmeter(
            self.data_dir,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-01",
            evaluation_start="2013-01-02",
            evaluation_end="2013-01-02",
        )

        # Evaluation slots run from Jan 2 at 00:30 through Jan 3 at 00:00.
        # Jan 2 at 00:00 is the calibration day's final reading.
        expected = np.zeros((1, 48), dtype=np.uint8)
        expected[0, 0] = 1
        expected[0, -1] = 1
        np.testing.assert_array_equal(result.matrix, expected)

    def test_categorical_bins_use_household_calibration_quantiles(self) -> None:
        # The 48 individual calibration readings have quartiles 0.75, 1.5,
        # and 2.25. Exact-threshold values stay in the lower category.
        calibration = [0] * 12 + [1] * 12 + [2] * 12 + [3] * 12
        evaluation_pattern = [0, 0.75, 1, 1.5, 2, 2.25, 3, 4]
        evaluation = evaluation_pattern * 6
        rows = self._day_rows_with_values(
            "household-a",
            "2013-01-01",
            calibration,
        )
        rows += self._day_rows_with_values(
            "household-a",
            "2013-01-02",
            evaluation,
        )
        self._write_partition("part_categorical.csv", rows)

        result = preprocess_london_smartmeter_categorical(
            self.data_dir,
            alphabet_size=4,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-01",
            evaluation_start="2013-01-02",
            evaluation_end="2013-01-02",
        )

        np.testing.assert_array_equal(
            result.matrix,
            np.array([[0, 0, 1, 1, 2, 2, 3, 3] * 6], dtype=np.int64),
        )
        self.assertEqual(result.metadata["alphabet"], (0, 1, 2, 3))
        self.assertEqual(
            result.metadata["calibration_quantile_probabilities"],
            (0.25, 0.5, 0.75),
        )
        self.assertEqual(result.metadata["time_step"], "half_hour")
        self.assertEqual(result.metadata["calibration_time_steps"], 48)
        self.assertEqual(result.metadata["evaluation_time_steps"], 48)

    def test_two_categorical_bins_exactly_match_binary_preprocessing(self) -> None:
        calibration = list(range(48)) + list(reversed(range(48)))
        evaluation = [0, 12, 23.5, 24, 35, 47] * 8
        rows = self._day_rows_with_values(
            "household-a",
            "2013-01-01",
            calibration[:48],
        )
        rows += self._day_rows_with_values(
            "household-a",
            "2013-01-02",
            calibration[48:],
        )
        rows += self._day_rows_with_values(
            "household-a",
            "2013-01-03",
            evaluation,
        )
        self._write_partition("part_binary_special_case.csv", rows)
        arguments = {
            "file_pattern": "part_*.csv",
            "calibration_start": "2013-01-01",
            "calibration_end": "2013-01-02",
            "evaluation_start": "2013-01-03",
            "evaluation_end": "2013-01-03",
            "horizon": 17,
        }

        binary = preprocess_london_smartmeter(
            self.data_dir,
            **arguments,
        )
        categorical = preprocess_london_smartmeter_categorical(
            self.data_dir,
            alphabet_size=2,
            **arguments,
        )

        np.testing.assert_array_equal(categorical.matrix, binary.matrix)
        self.assertEqual(categorical.matrix.shape, (1, 17))
        self.assertEqual(categorical.matrix.dtype, binary.matrix.dtype)
        self.assertEqual(categorical.metadata, binary.metadata)

    def test_horizon_selects_prefix_before_completeness_filtering(self) -> None:
        rows = self._day_rows("complete", "2013-01-01", 1)
        rows += self._day_rows("complete", "2013-01-02", 2)
        rows += self._day_rows("prefix-only", "2013-01-01", 1)
        rows += self._day_rows("prefix-only", "2013-01-02", 2)[:2]
        self._write_partition("part_horizon.csv", rows)
        arguments = {
            "file_pattern": "part_*.csv",
            "calibration_start": "2013-01-01",
            "calibration_end": "2013-01-01",
            "evaluation_start": "2013-01-02",
            "evaluation_end": "2013-01-02",
        }

        prefix = preprocess_london_smartmeter(
            self.data_dir,
            horizon=2,
            **arguments,
        )
        self.assertEqual(prefix.household_ids, ("complete", "prefix-only"))
        np.testing.assert_array_equal(
            prefix.matrix,
            np.ones((2, 2), dtype=np.uint8),
        )
        self.assertEqual(prefix.metadata["evaluation_time_steps"], 2)
        self.assertEqual(
            prefix.metadata["configured_evaluation_time_steps"],
            48,
        )
        self.assertEqual(
            prefix.metadata["selected_evaluation_first_timestamp"],
            pd.Timestamp("2013-01-02 00:30:00"),
        )
        self.assertEqual(
            prefix.metadata["selected_evaluation_last_timestamp"],
            pd.Timestamp("2013-01-02 01:00:00"),
        )

        longer_prefix = preprocess_london_smartmeter(
            self.data_dir,
            horizon=3,
            **arguments,
        )
        self.assertEqual(longer_prefix.household_ids, ("complete",))
        np.testing.assert_array_equal(
            longer_prefix.matrix,
            np.ones((1, 3), dtype=np.uint8),
        )

    def test_horizon_is_strictly_validated_before_file_scanning(self) -> None:
        arguments = {
            "file_pattern": "missing_*.csv",
            "calibration_start": "2013-01-01",
            "calibration_end": "2013-01-01",
            "evaluation_start": "2013-01-02",
            "evaluation_end": "2013-01-02",
        }
        for horizon in (True, 0, -1, 1.5):
            with self.subTest(horizon=horizon):
                with self.assertRaisesRegex(
                    ValueError,
                    "horizon must be None or a positive integer",
                ):
                    preprocess_london_smartmeter(
                        self.data_dir,
                        horizon=horizon,
                        **arguments,
                    )

        with self.assertRaisesRegex(
            ValueError,
            "Requested horizon 49.*48 half-hour time steps",
        ):
            preprocess_london_smartmeter(
                self.data_dir,
                horizon=49,
                **arguments,
            )

    def test_categorical_alphabet_size_is_strictly_validated(self) -> None:
        for alphabet_size in (None, True, 1, 1.5):
            with self.subTest(alphabet_size=alphabet_size):
                with self.assertRaisesRegex(
                    ValueError,
                    "alphabet_size.*at least 2",
                ):
                    preprocess_london_smartmeter_categorical(
                        self.data_dir,
                        alphabet_size=alphabet_size,
                    )

    def test_missing_or_nonnumeric_expected_reading_excludes_household(
        self,
    ) -> None:
        rows: list[dict[str, object]] = []
        for household in (
            "complete",
            "missing-calibration",
            "missing-evaluation",
            "nonnumeric",
        ):
            calibration_rows = self._day_rows(household, "2013-01-01", 1)
            evaluation_rows = self._day_rows(
                household,
                "2013-01-02",
                2,
            )
            if household == "missing-calibration":
                calibration_rows.pop(17)
            elif household == "missing-evaluation":
                evaluation_rows.pop(17)
            elif household == "nonnumeric":
                evaluation_rows[17]["KWH/hh (per half hour) "] = "Null"
            rows.extend(calibration_rows)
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
            np.ones((1, 48), dtype=np.uint8),
        )
        self.assertEqual(result.metadata["distinct_households"], 4)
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
            np.zeros((1, 48), dtype=np.uint8),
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
            np.ones((1, 48), dtype=np.uint8),
        )
        self.assertEqual(result.metadata["file_count"], 2)
        self.assertEqual(result.metadata["distinct_households"], 3)
        self.assertEqual(result.metadata["retained_households"], 1)


if __name__ == "__main__":
    unittest.main()
