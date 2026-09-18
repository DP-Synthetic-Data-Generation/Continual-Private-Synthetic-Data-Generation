import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_loader import (
    BINARY_DATA_KIND,
    CATEGORICAL_DATA_KIND,
    DATASET_SUBSAMPLE_NAMESPACE,
    DatasetLoaderSpec,
    configured_dataset_loader,
    generate_categorical_demo_data,
    generate_demo_data,
    load_binary_matrix,
    load_categorical_matrix,
    load_dataset,
    load_with_dataset_loader,
    normalize_dataset_identifier,
    preprocess_sipp_2021,
    resolve_categorical_alphabet,
    validate_categorical_alphabet,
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

    def test_binary_csv_preserves_a_single_time_column(self) -> None:
        path = self._fixture_path("test_binary_single_column.csv")
        for header in (0, "time_1"):
            for values in ([0], [1], [0, 1, 0]):
                with self.subTest(header=header, values=values):
                    expected = np.array(values, dtype=np.uint8)[:, None]
                    pd.DataFrame(expected, columns=[header]).to_csv(
                        path, index=False
                    )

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


class CategoricalDataLoaderTests(unittest.TestCase):
    def _fixture_path(self, name: str) -> Path:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / name
        self.addCleanup(path.unlink, missing_ok=True)
        return path

    def test_categorical_demo_is_reproducible_and_sticky(self) -> None:
        arguments = {
            "n_users": 40,
            "horizon": 6,
            "seed": 123,
            "alphabet_size": 4,
            "stay_probability": 1.0,
        }

        first = generate_categorical_demo_data(**arguments)
        second = generate_categorical_demo_data(**arguments)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape, (40, 6))
        self.assertEqual(first.dtype, np.int64)
        np.testing.assert_array_equal(
            first[:, 0],
            np.random.default_rng(123).integers(4, size=40),
        )
        np.testing.assert_array_equal(
            first,
            np.repeat(first[:, :1], 6, axis=1),
        )
        self.assertTrue(set(first.flat).issubset(range(4)))

        always_moves = generate_categorical_demo_data(
            **{**arguments, "stay_probability": 0.0}
        )
        self.assertTrue(
            np.all(always_moves[:, 1:] != always_moves[:, :-1])
        )

    def test_categorical_demo_rejects_invalid_parameters(self) -> None:
        valid = {
            "n_users": 2,
            "horizon": 2,
            "seed": 1,
            "alphabet_size": 3,
            "stay_probability": 0.8,
        }
        invalid_parameters = (
            ("n_users", 0),
            ("n_users", None),
            ("horizon", True),
            ("horizon", None),
            ("seed", -1),
            ("alphabet_size", 1),
            ("alphabet_size", True),
            ("alphabet_size", None),
            ("stay_probability", -0.1),
            ("stay_probability", np.nan),
        )
        for name, value in invalid_parameters:
            with self.subTest(name=name, value=value):
                with self.assertRaisesRegex(ValueError, name):
                    generate_categorical_demo_data(
                        **{**valid, name: value}
                    )

    def test_categorical_matrix_preserves_labels_and_checks_alphabet(
        self,
    ) -> None:
        path = self._fixture_path("test_categorical_matrix.csv")
        expected = np.array(
            [["red", "NA", "001"], ["blue", "red", "green"]],
            dtype=object,
        )
        pd.DataFrame(expected).to_csv(path, index=False)

        inferred = load_categorical_matrix(path)
        explicit = load_categorical_matrix(
            path,
            alphabet=("amber", "red", "green", "blue", "NA", "001"),
        )

        np.testing.assert_array_equal(inferred, expected)
        np.testing.assert_array_equal(explicit, expected)
        with self.assertRaisesRegex(ValueError, "outside.*alphabet"):
            load_categorical_matrix(path, alphabet=("red", "green"))

        pd.DataFrame([["red", None], ["blue", "green"]]).to_csv(
            path,
            index=False,
        )
        with self.assertRaisesRegex(ValueError, "missing value"):
            load_categorical_matrix(path)

    def test_categorical_csv_preserves_a_single_time_column(self) -> None:
        path = self._fixture_path("test_categorical_single_column.csv")
        for header in (0, "time_1"):
            for values in (["red"], ["NA", "001", "red,blue"]):
                with self.subTest(header=header, values=values):
                    expected = np.array(values, dtype=object)[:, None]
                    pd.DataFrame(expected, columns=[header]).to_csv(
                        path, index=False
                    )

                    matrix = load_categorical_matrix(path)

                    np.testing.assert_array_equal(matrix, expected)

    def test_alphabet_validation_is_ordered_and_strict(self) -> None:
        self.assertEqual(
            validate_categorical_alphabet(["later", "earlier"]),
            ("later", "earlier"),
        )
        invalid = (
            {"a", "b"},
            ("a",),
            ("a", "a"),
            ("a", np.nan),
            ("a", ["unhashable"]),
        )
        for alphabet in invalid:
            with self.subTest(alphabet=alphabet):
                with self.assertRaises(ValueError):
                    validate_categorical_alphabet(alphabet)

    def test_resolver_infers_first_occurrence_across_datasets(self) -> None:
        loader = DatasetLoaderSpec(
            load=lambda *, seed, horizon: np.empty((1, 1)),
            data_kind=CATEGORICAL_DATA_KIND,
        )
        datasets = [
            np.array([["z", "a"], ["z", "z"]], dtype=object),
            np.array([["b", "a"]], dtype=object),
        ]

        alphabet = resolve_categorical_alphabet(loader, datasets)

        self.assertEqual(alphabet, ("z", "a", "b"))

    def test_resolver_uses_explicit_unobserved_categories(self) -> None:
        loader = DatasetLoaderSpec(
            load=lambda *, seed, horizon: np.empty((1, 1)),
            data_kind=CATEGORICAL_DATA_KIND,
            alphabet=("a", "b", "c"),
        )

        alphabet = resolve_categorical_alphabet(
            loader,
            [np.array([["c", "a"]], dtype=object)],
        )

        self.assertEqual(alphabet, ("a", "b", "c"))
        with self.assertRaisesRegex(ValueError, "outside.*alphabet"):
            resolve_categorical_alphabet(
                loader,
                [np.array([["unknown"]], dtype=object)],
            )

    def test_resolver_requires_a_usable_categorical_collection(self) -> None:
        categorical = DatasetLoaderSpec(
            load=lambda *, seed, horizon: np.empty((1, 1)),
            data_kind=CATEGORICAL_DATA_KIND,
        )
        binary = DatasetLoaderSpec(
            load=lambda *, seed, horizon: np.empty((1, 1)),
        )

        with self.assertRaisesRegex(ValueError, "At least one"):
            resolve_categorical_alphabet(categorical, [])
        with self.assertRaisesRegex(ValueError, "at least two"):
            resolve_categorical_alphabet(
                categorical,
                [np.array([["only"]], dtype=object)],
            )
        with self.assertRaisesRegex(ValueError, "categorical dataset loader"):
            resolve_categorical_alphabet(
                binary,
                [np.array([[0, 1]], dtype=np.uint8)],
            )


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

    def test_custom_categorical_translation_uses_shared_controls(self) -> None:
        source = np.array(
            [
                ["red", "green", "blue"],
                ["blue", "green", "red"],
                ["green", "red", "blue"],
                ["red", "blue", "green"],
            ],
            dtype=object,
        )
        calls: list[tuple[int, int | None]] = []

        def translate(*, seed: int, horizon: int | None) -> np.ndarray:
            calls.append((seed, horizon))
            return source.copy()

        loader = DatasetLoaderSpec(
            load=translate,
            data_kind=CATEGORICAL_DATA_KIND,
            alphabet=("red", "green", "blue"),
        )
        resolved = configured_dataset_loader(
            SimpleNamespace(
                DATASET_MODE="future_household_states",
                DATASET_LOADER=loader,
            )
        )
        result = load_with_dataset_loader(
            resolved,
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
            result,
            source[expected_indices, :2],
        )
        self.assertIs(resolved, loader)
        self.assertEqual(resolved.data_kind, CATEGORICAL_DATA_KIND)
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
            "london_smartmeter_binary": (False, False),
            "london_smartmeter_categorical": (False, False),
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

    def test_builtin_categorical_demo_declares_domain_and_capabilities(
        self,
    ) -> None:
        settings = SimpleNamespace(
            DATASET_MODE="categorical_demo",
            DATASET_LOADER=None,
            CATEGORICAL_DEMO_N_USERS=12,
            CATEGORICAL_ALPHABET_SIZE=4,
            CATEGORICAL_DEMO_STAY_PROBABILITY=0.75,
        )

        loader = configured_dataset_loader(settings)
        data = load_with_dataset_loader(
            loader,
            seed=42,
            horizon=5,
            max_users=None,
        )

        self.assertEqual(loader.data_kind, CATEGORICAL_DATA_KIND)
        self.assertEqual(loader.alphabet, (0, 1, 2, 3))
        self.assertTrue(loader.supports_independent_draws)
        self.assertTrue(loader.snapshot_loaded_data)
        self.assertEqual(data.shape, (12, 5))
        self.assertEqual(
            resolve_categorical_alphabet(loader, [data]),
            (0, 1, 2, 3),
        )

        # A single observed value must not shrink the demo's configured domain.
        single_value = load_with_dataset_loader(
            loader, seed=42, horizon=1, max_users=1
        )
        self.assertEqual(single_value.shape, (1, 1))
        self.assertEqual(
            resolve_categorical_alphabet(loader, [single_value]),
            (0, 1, 2, 3),
        )

    def test_builtin_categorical_matrix_can_infer_or_declare_alphabet(
        self,
    ) -> None:
        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / "test_builtin_categorical_matrix.csv"
        self.addCleanup(path.unlink, missing_ok=True)
        expected = np.array(
            [["medium", "low", "high"], ["high", "medium", "low"]],
            dtype=object,
        )
        pd.DataFrame(expected).to_csv(path, index=False)

        inferred_loader = configured_dataset_loader(
            SimpleNamespace(
                DATASET_MODE="categorical_matrix",
                DATASET_LOADER=None,
                DATASET_PATH=path,
            )
        )
        inferred_data = load_with_dataset_loader(
            inferred_loader,
            seed=1,
            horizon=2,
            max_users=None,
        )

        self.assertEqual(inferred_loader.data_kind, CATEGORICAL_DATA_KIND)
        self.assertIsNone(inferred_loader.alphabet)
        np.testing.assert_array_equal(inferred_data, expected[:, :2])
        self.assertEqual(
            resolve_categorical_alphabet(inferred_loader, [inferred_data]),
            ("medium", "low", "high"),
        )

        explicit_loader = configured_dataset_loader(
            SimpleNamespace(
                DATASET_MODE="categorical_matrix",
                DATASET_LOADER=None,
                DATASET_PATH=path,
                CATEGORICAL_ALPHABET=("low", "medium", "high", "absent"),
            )
        )
        explicit_data = load_with_dataset_loader(
            explicit_loader,
            seed=1,
            horizon=None,
            max_users=None,
        )
        np.testing.assert_array_equal(explicit_data, expected)
        self.assertEqual(
            resolve_categorical_alphabet(explicit_loader, [explicit_data]),
            ("low", "medium", "high", "absent"),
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

    def test_builtin_london_adapter_passes_horizon_and_source_settings(self) -> None:
        expected = np.array([[0, 1]], dtype=np.uint8)
        settings = SimpleNamespace(
            DATASET_MODE="london_smartmeter_binary",
            DATASET_LOADER=None,
            LONDON_SMARTMETER_DATA_DIR=Path("raw-london"),
            LONDON_SMARTMETER_FILE_PATTERN="part_*.csv",
            LONDON_SMARTMETER_CALIBRATION_START="2013-01-01",
            LONDON_SMARTMETER_CALIBRATION_END="2013-01-31",
            LONDON_SMARTMETER_EVALUATION_START="2013-02-01",
            LONDON_SMARTMETER_EVALUATION_END="2013-03-02",
            LONDON_SMARTMETER_TARIFF="Std",
            LONDON_SMARTMETER_CHUNK_ROWS=123,
        )

        with patch(
            "london_smartmeter.load_london_smartmeter_binary",
            return_value=expected,
        ) as translate:
            result = load_with_dataset_loader(
                configured_dataset_loader(settings),
                seed=7,
                horizon=2,
                max_users=None,
            )

        np.testing.assert_array_equal(result, expected)
        translate.assert_called_once_with(
            data_dir=Path("raw-london"),
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-31",
            evaluation_start="2013-02-01",
            evaluation_end="2013-03-02",
            horizon=2,
            tariff="Std",
            chunk_rows=123,
        )

    def test_builtin_categorical_london_adapter_declares_ordered_domain(
        self,
    ) -> None:
        expected = np.array([[0, 1, 2], [3, 2, 1]], dtype=np.int64)
        settings = SimpleNamespace(
            DATASET_MODE="london_smartmeter_categorical",
            DATASET_LOADER=None,
            LONDON_SMARTMETER_DATA_DIR=Path("raw-london"),
            LONDON_SMARTMETER_FILE_PATTERN="part_*.csv",
            LONDON_SMARTMETER_CALIBRATION_START="2013-01-01",
            LONDON_SMARTMETER_CALIBRATION_END="2013-01-31",
            LONDON_SMARTMETER_EVALUATION_START="2013-02-01",
            LONDON_SMARTMETER_EVALUATION_END="2013-03-02",
            LONDON_SMARTMETER_TARIFF="Std",
            LONDON_SMARTMETER_CHUNK_ROWS=123,
            LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE=4,
        )

        with patch(
            "london_smartmeter.load_london_smartmeter_categorical",
            return_value=expected,
        ) as translate:
            loader = configured_dataset_loader(settings)
            result = load_with_dataset_loader(
                loader,
                seed=7,
                horizon=2,
                max_users=None,
            )

        self.assertEqual(loader.data_kind, CATEGORICAL_DATA_KIND)
        self.assertEqual(loader.alphabet, (0, 1, 2, 3))
        self.assertFalse(loader.supports_independent_draws)
        self.assertFalse(loader.snapshot_loaded_data)
        np.testing.assert_array_equal(result, expected[:, :2])
        self.assertEqual(
            resolve_categorical_alphabet(loader, [result]),
            (0, 1, 2, 3),
        )
        translate.assert_called_once_with(
            data_dir=Path("raw-london"),
            alphabet_size=4,
            file_pattern="part_*.csv",
            calibration_start="2013-01-01",
            calibration_end="2013-01-31",
            evaluation_start="2013-02-01",
            evaluation_end="2013-03-02",
            horizon=2,
            tariff="Std",
            chunk_rows=123,
        )

    def test_builtin_categorical_london_adapter_rejects_invalid_domain(
        self,
    ) -> None:
        for alphabet_size in (None, True, 1, 1.5):
            with self.subTest(alphabet_size=alphabet_size):
                with self.assertRaisesRegex(
                    ValueError,
                    "LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE.*at least 2",
                ):
                    configured_dataset_loader(
                        SimpleNamespace(
                            DATASET_MODE="london_smartmeter_categorical",
                            DATASET_LOADER=None,
                            LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE=alphabet_size,
                        )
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

    def test_categorical_loader_rejects_missing_and_out_of_domain_values(
        self,
    ) -> None:
        invalid_outputs = [
            np.array([["a", None]], dtype=object),
            np.array([["a", "outside"]], dtype=object),
        ]
        for output in invalid_outputs:
            with self.subTest(output=output):
                loader = DatasetLoaderSpec(
                    load=lambda *, seed, horizon, value=output: value,
                    data_kind=CATEGORICAL_DATA_KIND,
                    alphabet=("a", "b"),
                )
                with self.assertRaises(ValueError):
                    load_with_dataset_loader(
                        loader,
                        seed=1,
                        horizon=None,
                        max_users=None,
                    )

    def test_loader_metadata_is_strictly_validated(self) -> None:
        invalid_loaders = (
            DatasetLoaderSpec(
                load=lambda **kwargs: np.zeros((1, 1)),
                data_kind="counts",
            ),
            DatasetLoaderSpec(
                load=lambda **kwargs: np.zeros((1, 1)),
                data_kind=BINARY_DATA_KIND,
                alphabet=(0, 1),
            ),
            DatasetLoaderSpec(
                load=lambda **kwargs: np.array([["a"]], dtype=object),
                data_kind=CATEGORICAL_DATA_KIND,
                alphabet=("a", "a"),
            ),
        )
        for loader in invalid_loaders:
            with self.subTest(loader=loader):
                with self.assertRaises(ValueError):
                    load_with_dataset_loader(
                        loader,
                        seed=1,
                        horizon=None,
                        max_users=None,
                    )

    def test_legacy_loader_supports_both_categorical_modes(self) -> None:
        common = {
            "auto_download_sipp": False,
            "max_users": None,
            "seed": 12,
            "demo_n_users": 2,
            "demo_initial_one_probability": 0.2,
            "demo_zero_to_one_probability": 0.3,
            "demo_one_to_one_probability": 0.8,
        }
        demo = load_dataset(
            mode="categorical_demo",
            path="unused",
            horizon=4,
            categorical_demo_n_users=6,
            categorical_alphabet_size=3,
            categorical_demo_stay_probability=1.0,
            **common,
        )
        self.assertEqual(demo.shape, (6, 4))
        np.testing.assert_array_equal(
            demo,
            np.repeat(demo[:, :1], 4, axis=1),
        )

        TEST_TMP_DIR.mkdir(parents=True, exist_ok=True)
        path = TEST_TMP_DIR / "test_legacy_categorical_matrix.csv"
        self.addCleanup(path.unlink, missing_ok=True)
        expected = np.array([["a", "b"], ["b", "c"]], dtype=object)
        pd.DataFrame(expected).to_csv(path, index=False)
        matrix = load_dataset(
            mode="categorical_matrix",
            path=path,
            horizon=None,
            categorical_alphabet=("a", "b", "c"),
            **common,
        )
        np.testing.assert_array_equal(matrix, expected)


if __name__ == "__main__":
    unittest.main()
