"""Numerical sweep checks using direct window enumeration as the oracle.

The oracle deliberately does not call the histogram builders or metric
evaluators used by the experiment, and every mechanism runs normally.
"""

from collections import Counter, defaultdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import config
import t_scaling


class TScalingOracleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="test_t_scaling_oracle_")
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

    def settings(self, **overrides):
        values = {
            name: value for name, value in vars(config).items()
            if not name.startswith("__")
        }
        values.update(
            DATASET_MODE="demo",
            DATASET_LOADER=None,
            T_SCALING_T_VALUES=[2, 4],
            T_SCALING_K_VALUES=[1, 2],
            T_SCALING_N_VALUES=[4, 8],
            T_SCALING_N_TRIALS=2,
            T_SCALING_OUTPUT_DIR=self.output,
            T_SCALING_Y_SCALE="linear",
            RHO=10.0,
            BETA=0.05,
            RANDOM_SEED=491,
            MULTI_DATASET_MODE=False,
            N_DATASETS=2,
            PADDING_RULE="corrected",
            FIXED_PADDING_PER_BIN=None,
            private_synopsis_plot_options=[
                "bun_et_al_debiased", "our_private_synopsis",
            ],
            synthetic_dataset_plot_options=[
                "algorithm_1_ours", "bun_et_al_padding_included",
            ],
            SAVE_CSV_RESULTS=False,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    @staticmethod
    def window_counts(panel, time_index, k):
        return Counter(
            tuple(row[time_index - k + 1:time_index + 1]) for row in panel
        )

    def independent_errors(self, release, data, k, mechanism, alphabet):
        """Count actual input/synthetic rows; inspect raw binary releases."""
        n, horizon = data.shape
        categories = (0, 1) if alphabet is None else tuple(alphabet)
        patterns = tuple(product(categories, repeat=k))
        modes = ("bun-raw", "bun-debiased") if mechanism == "bun" else (mechanism,)
        maxima = {mode: {t_scaling.METRIC: 0.0, t_scaling.L1_METRIC: 0.0} for mode in modes}
        for time_index in range(k - 1, horizon):
            truth = self.window_counts(data, time_index, k)
            l1_at_time = dict.fromkeys(modes, 0.0)
            if alphabet is not None:
                estimated = self.window_counts(
                    release["synthetic_data"], time_index, k,
                )
            for code, pattern in enumerate(patterns):
                released_count = (
                    int(release["counts"][k][time_index, code])
                    if alphabet is None else estimated[pattern]
                )
                for mode in modes:
                    padding = int(release["padding_per_bin"]) if mode == "bun-debiased" else 0
                    error = abs(released_count - padding - truth[pattern]) / n
                    maxima[mode][t_scaling.METRIC] = max(maxima[mode][t_scaling.METRIC], error)
                    l1_at_time[mode] += error
            for mode in modes:
                maxima[mode][t_scaling.L1_METRIC] = max(maxima[mode][t_scaling.L1_METRIC], l1_at_time[mode])
        return maxima

    def run_with_oracle(self, settings):
        expected = {}
        seed_context = None
        real_seed = t_scaling.mechanism_seed
        real_release = t_scaling._run_release

        def capture_seed(root_seed, n, k, horizon, dataset, trial, mechanism):
            nonlocal seed_context
            seed_context = (n, k, horizon, dataset, trial)
            return real_seed(root_seed, n, k, horizon, dataset, trial, mechanism)

        def capture_release(settings, mechanism, data, k, rng, truth, alphabet):
            release = real_release(settings, mechanism, data, k, rng, truth, alphabet)
            n, horizon = data.shape
            self.assertEqual(seed_context[:3], (n, k, horizon))
            if mechanism == "ours":
                self.assertAlmostEqual(release["epsilon0"], sqrt(settings.RHO / (k * horizon)))
            elif mechanism in ("bun", "bun_direct_categorical"):
                self.assertAlmostEqual(release["sigma_squared"], (horizon - k + 1) / settings.RHO)
            elif mechanism == "bun_blackbox_categorical":
                bits = (len(alphabet) - 1).bit_length()
                self.assertAlmostEqual(
                    release["sigma_squared"],
                    (bits * horizon - bits * k + 1) / settings.RHO,
                )
            if mechanism.startswith("bun"):
                self.assertGreater(release["population_size"], n)
            for mode, value in self.independent_errors(
                release, data, k, mechanism, alphabet,
            ).items():
                key = (*seed_context, mode)
                self.assertNotIn(key, expected)
                expected[key] = value
            return release

        with (
            patch.object(t_scaling, "mechanism_seed", side_effect=capture_seed),
            patch.object(t_scaling, "_run_release", side_effect=capture_release),
            patch.object(t_scaling, "_plot_pair"),
            patch("builtins.print"),
        ):
            result = t_scaling.run_t_scaling_experiment(settings)
        self.assert_aggregates_match(result, expected, settings)
        return result

    def assert_aggregates_match(self, result, expected, settings):
        self.assertTrue(result.dataset_trials.succeeded.all())
        self.assertEqual(len(result.dataset_trials), len(expected))
        for row in result.dataset_trials.itertuples(index=False):
            key = (row.n, row.k, row.T, row.dataset, row.trial, row.mode)
            for metric, value in expected[key].items():
                self.assertAlmostEqual(getattr(row, metric), value)
            self.assertEqual(row.ell, row.k)

        expected_trials = defaultdict(list)
        for (n, k, horizon, dataset, trial, mode), value in expected.items():
            expected_trials[n, k, horizon, trial, mode].append(value)
        dataset_count = settings.N_DATASETS if settings.MULTI_DATASET_MODE else 1
        self.assertEqual(len(result.trials), len(expected_trials))
        for row in result.trials.itertuples(index=False):
            values = expected_trials[row.n, row.k, row.T, row.trial, row.mode]
            self.assertEqual(len(values), dataset_count)
            self.assertEqual(row.dataset_count, dataset_count)
            for metric in (t_scaling.METRIC, t_scaling.L1_METRIC):
                self.assertAlmostEqual(getattr(row, metric), mean(value[metric] for value in values))

        expected_summary = defaultdict(list)
        for (n, k, horizon, trial, mode), values in expected_trials.items():
            expected_summary[n, k, horizon, mode].append({
                metric: mean(value[metric] for value in values)
                for metric in (t_scaling.METRIC, t_scaling.L1_METRIC)
            })
        self.assertEqual(len(result.summary), len(expected_summary))
        for row in result.summary.itertuples(index=False):
            values = expected_summary[row.n, row.k, row.T, row.mode]
            self.assertEqual(len(values), settings.T_SCALING_N_TRIALS)
            self.assertEqual(row.successful_trials, len(values))
            self.assertEqual(row.failed_trials, 0)
            for metric, mean_column, std_column in (
                (t_scaling.METRIC, "mean_error", "std_error"),
                (t_scaling.L1_METRIC, "mean_l1_error", "std_l1_error"),
            ):
                errors = [value[metric] for value in values]
                self.assertAlmostEqual(getattr(row, mean_column), mean(errors))
                if len(errors) > 1:
                    self.assertAlmostEqual(getattr(row, std_column), stdev(errors))

    def test_binary_real_sweep_matches_enumerated_windows_and_dataset_aggregation(self):
        result = self.run_with_oracle(self.settings(MULTI_DATASET_MODE=True))
        self.assertEqual(
            set(result.trials["mode"]),
            {"ours", "our-private-synopsis", "bun-raw", "bun-debiased"},
        )
        self.assertTrue((result.trials["T"] == result.trials["k"]).any())

    def test_three_category_real_sweep_matches_enumerated_synthetic_windows(self):
        result = self.run_with_oracle(self.settings(
            DATASET_MODE="categorical_demo",
            CATEGORICAL_ALPHABET_SIZE=3,
            CATEGORICAL_ALPHABET=None,
        ))
        self.assertEqual(
            set(result.trials["mode"]),
            {"categorical", "bun_blackbox_categorical", "bun_direct_categorical"},
        )
        self.assertTrue((result.trials["T"] == result.trials["k"]).any())

    def test_real_results_survive_reordering_and_inserting_interior_grid_values(self):
        baseline = self.run_with_oracle(self.settings())
        expanded = self.run_with_oracle(self.settings(
            T_SCALING_T_VALUES=[4, 3, 2],
            T_SCALING_K_VALUES=[2, 1],
            T_SCALING_N_VALUES=[8, 6, 4],
        ))
        keys = ["n", "k", "T", "dataset", "trial", "mode"]
        expected = baseline.dataset_trials.set_index(keys)[[t_scaling.METRIC, t_scaling.L1_METRIC]]
        actual = expanded.dataset_trials.set_index(keys)[[t_scaling.METRIC, t_scaling.L1_METRIC]]
        np.testing.assert_array_equal(actual.loc[expected.index], expected)


if __name__ == "__main__":
    unittest.main()
