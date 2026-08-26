import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from data_loader import (
    DATASET_SUBSAMPLE_NAMESPACE,
    DatasetLoaderSpec,
    configured_dataset_loader,
    generate_demo_data,
    load_binary_matrix,
    load_dataset,
    load_with_dataset_loader,
    normalize_dataset_identifier,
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
        for chunk_rows in (0, True, 1.5):
            with self.subTest(chunk_rows=chunk_rows):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    preprocess_sipp_2021(path, chunk_rows=chunk_rows)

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

    def test_matrix_mode_rejects_nonbinary_source_data(self) -> None:
        path = self._fixture_path("test_raw_sipp_in_matrix_mode.csv")
        pd.DataFrame(
            self._person_rows(100, 11, 101, 1, [0.5])
        ).to_csv(path, index=False)

        with self.assertRaisesRegex(ValueError, "contain only 0/1"):
            load_binary_matrix(path)

    def test_matrix_mode_rejects_an_empty_npz_archive(self) -> None:
        path = self._fixture_path("test_empty_matrix.npz")
        np.savez(path)

        with self.assertRaisesRegex(ValueError, "contains no arrays"):
            load_binary_matrix(path)


class DatasetLoaderInterfaceTests(unittest.TestCase):
    def test_common_loader_controls_are_strictly_validated(self) -> None:
        calls: list[tuple[int, int | None]] = []

        def translate(*, seed: int, horizon: int | None) -> np.ndarray:
            calls.append((seed, horizon))
            return np.zeros((2, 2), dtype=np.uint8)

        invalid_controls = (
            ({"seed": True, "horizon": None, "max_users": None}, "seed"),
            ({"seed": -1, "horizon": None, "max_users": None}, "seed"),
            ({"seed": 1.5, "horizon": None, "max_users": None}, "seed"),
            ({"seed": 1, "horizon": True, "max_users": None}, "horizon"),
            ({"seed": 1, "horizon": 0, "max_users": None}, "horizon"),
            ({"seed": 1, "horizon": 1.5, "max_users": None}, "horizon"),
            ({"seed": 1, "horizon": None, "max_users": True}, "max_users"),
            ({"seed": 1, "horizon": None, "max_users": 0}, "max_users"),
            ({"seed": 1, "horizon": None, "max_users": 1.5}, "max_users"),
        )
        for controls, message in invalid_controls:
            with self.subTest(controls=controls):
                with self.assertRaisesRegex(ValueError, message):
                    load_with_dataset_loader(
                        DatasetLoaderSpec(load=translate),
                        **controls,
                    )

        self.assertEqual(calls, [])

    def test_demo_generator_rejects_invalid_source_parameters(self) -> None:
        valid = {
            "n_users": 2,
            "horizon": 2,
            "seed": 1,
            "initial_one_probability": 0.2,
            "zero_to_one_probability": 0.3,
            "one_to_one_probability": 0.8,
        }
        invalid_parameters = (
            ("n_users", 0),
            ("n_users", True),
            ("horizon", 0),
            ("seed", -1),
            ("initial_one_probability", -0.1),
            ("zero_to_one_probability", 1.1),
            ("one_to_one_probability", np.nan),
            ("one_to_one_probability", True),
        )
        for name, value in invalid_parameters:
            with self.subTest(name=name, value=value):
                arguments = {**valid, name: value}
                with self.assertRaisesRegex(ValueError, name):
                    generate_demo_data(**arguments)

    def test_dataset_identifier_is_normalized_to_a_safe_slug(self) -> None:
        self.assertEqual(
            normalize_dataset_identifier("  My_Data-2  "),
            "my_data-2",
        )

    def test_custom_loader_cannot_bypass_identifier_validation(self) -> None:
        invalid_identifiers = (
            None,
            "",
            " ",
            ".",
            "..",
            "../outside",
            "nested/source",
            r"nested\source",
            "source name",
            "CON",
            "nul",
            "com1",
            "lpt9",
        )
        for identifier in invalid_identifiers:
            with self.subTest(identifier=identifier):
                with self.assertRaisesRegex(ValueError, "DATASET_MODE"):
                    configured_dataset_loader(
                        SimpleNamespace(
                            DATASET_MODE=identifier,
                            DATASET_LOADER=lambda *, seed, horizon: np.zeros(
                                (2, 2), dtype=np.uint8
                            ),
                        )
                    )

    def test_custom_translation_uses_common_horizon_and_subsampling(self) -> None:
        source = np.array(
            [
                [0, 0, 1, 1],
                [0, 1, 0, 1],
                [1, 0, 1, 0],
                [1, 1, 0, 0],
            ],
            dtype=np.int64,
        )
        calls: list[tuple[int, int | None]] = []

        def translate(*, seed: int, horizon: int | None) -> np.ndarray:
            calls.append((seed, horizon))
            return source.copy()

        result = load_with_dataset_loader(
            DatasetLoaderSpec(load=translate),
            seed=17,
            horizon=2,
            max_users=2,
        )

        expected_indices = np.sort(
            np.random.default_rng(
                np.random.SeedSequence(
                    [17, DATASET_SUBSAMPLE_NAMESPACE]
                )
            ).choice(4, size=2, replace=False)
        )
        np.testing.assert_array_equal(
            result, source[expected_indices, :2]
        )
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(calls, [(17, 2)])

    def test_custom_loader_bypasses_the_builtin_mode_registry(self) -> None:
        loader = DatasetLoaderSpec(
            load=lambda *, seed, horizon: np.zeros((2, 3)),
            supports_independent_draws=True,
            snapshot_loaded_data=True,
        )
        settings = SimpleNamespace(
            DATASET_MODE="future_source",
            DATASET_LOADER=loader,
        )

        resolved = configured_dataset_loader(settings)

        self.assertIs(resolved, loader)
        self.assertTrue(resolved.supports_independent_draws)
        self.assertTrue(resolved.snapshot_loaded_data)

    def test_builtin_loader_capabilities_are_source_metadata(self) -> None:
        expected = {
            "demo": (True, True),
            "sipp": (False, False),
            "matrix": (False, False),
        }
        for mode, capabilities in expected.items():
            with self.subTest(mode=mode):
                loader = configured_dataset_loader(
                    SimpleNamespace(DATASET_MODE=mode, DATASET_LOADER=None)
                )
                self.assertEqual(
                    (
                        loader.supports_independent_draws,
                        loader.snapshot_loaded_data,
                    ),
                    capabilities,
                )

    def test_builtin_adapter_preserves_demo_loading_behavior(self) -> None:
        settings = SimpleNamespace(
            DATASET_MODE="demo",
            DATASET_LOADER=None,
            DEMO_N_USERS=7,
            DEMO_INITIAL_ONE_PROBABILITY=0.1,
            DEMO_ZERO_TO_ONE_PROBABILITY=0.2,
            DEMO_ONE_TO_ONE_PROBABILITY=0.8,
        )

        result = load_with_dataset_loader(
            configured_dataset_loader(settings),
            seed=123,
            horizon=4,
            max_users=None,
        )

        self.assertEqual(result.shape, (7, 4))
        self.assertEqual(result.dtype, np.uint8)

    def test_builtin_matrix_adapter_requires_only_matrix_settings(self) -> None:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / "test_builtin_matrix_adapter.csv"
        self.addCleanup(path.unlink, missing_ok=True)
        pd.DataFrame([[0, 1, 0], [1, 0, 1]]).to_csv(
            path,
            index=False,
        )
        settings = SimpleNamespace(
            DATASET_MODE="matrix",
            DATASET_LOADER=None,
            DATASET_PATH=path,
        )

        result = load_with_dataset_loader(
            configured_dataset_loader(settings),
            seed=123,
            horizon=2,
            max_users=None,
        )

        np.testing.assert_array_equal(
            result,
            np.array([[0, 1], [1, 0]], dtype=np.uint8),
        )

    def test_builtin_sipp_adapter_does_not_require_demo_settings(self) -> None:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / "test_builtin_sipp_adapter.csv"
        self.addCleanup(path.unlink, missing_ok=True)
        rows = SippPreprocessingTests._person_rows(
            100,
            11,
            101,
            1,
            [0.5, 2.0],
        )
        pd.DataFrame(rows).to_csv(path, sep="|", index=False)
        settings = SimpleNamespace(
            DATASET_MODE="sipp",
            DATASET_LOADER=None,
            DATASET_PATH=path,
            AUTO_DOWNLOAD_SIPP=False,
            SIPP_CHUNK_ROWS=100,
        )

        result = load_with_dataset_loader(
            configured_dataset_loader(settings),
            seed=123,
            horizon=2,
            max_users=None,
        )

        np.testing.assert_array_equal(
            result,
            np.array([[1, 0]], dtype=np.uint8),
        )

    def test_unknown_mode_requires_a_translation_layer(self) -> None:
        with self.assertRaisesRegex(ValueError, "DATASET_LOADER"):
            configured_dataset_loader(
                SimpleNamespace(
                    DATASET_MODE="future_source",
                    DATASET_LOADER=None,
                )
            )

    def test_custom_loader_cannot_bypass_binary_panel_validation(self) -> None:
        invalid_outputs = [
            np.array([0, 1], dtype=np.uint8),
            np.empty((0, 2), dtype=np.uint8),
            np.array([[0, 2]], dtype=np.int64),
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                loader = DatasetLoaderSpec(
                    load=lambda *, seed, horizon, value=output: value
                )
                with self.assertRaises(ValueError):
                    load_with_dataset_loader(
                        loader,
                        seed=1,
                        horizon=None,
                        max_users=None,
                    )


if __name__ == "__main__":
    unittest.main()
