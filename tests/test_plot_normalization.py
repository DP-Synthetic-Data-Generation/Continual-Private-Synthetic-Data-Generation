"""Plot equations must match the already normalized metric coordinates."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import main
import t_scaling


def count_error_formulas():
    return (
        main.AVERAGE_TRIALS_REST_MAX_FORMULA,
        main.K_SWEEP_ERROR_FORMULA,
        main.MAX_TIME_MAX_STRING_FORMULA,
        main.AVERAGE_TIME_MAX_STRING_FORMULA,
        main.AVERAGE_TRIALS_MAX_TIME_L1_FORMULA,
        main.K_SWEEP_L1_ERROR_FORMULA,
        main.MAX_TIME_L1_FORMULA,
        main.AVERAGE_TIME_L1_FORMULA,
        main.time_max_string_formula(4),
        main.time_l1_formula(4),
        main.combined_time_max_string_formula([2, 4]),
        main.combined_time_l1_formula([2, 4]),
        main.pattern_error_formula(),
        t_scaling.t_scaling_error_formula(False),
        t_scaling.t_scaling_error_formula(True),
    )


class PlotNormalizationTests(unittest.TestCase):
    def test_all_count_error_formulas_render_with_one_population_divisor(self):
        figure, axis = main.plt.subplots()
        self.addCleanup(main.plt.close, figure)
        for formula in count_error_formulas():
            with self.subTest(formula=formula):
                self.assertEqual(formula.count(r"\frac{1}{n}"), 1)
                self.assertIn(r"\frac{1}{n}|e_", formula)
                main.set_error_plot_title(axis, formula)
                figure.canvas.draw()

    def test_proportion_formulas_use_a_separate_explicit_residual(self):
        comparison = main.PairwiseComparison(
            key="mixed", modes=("ours", "bun-raw-proportion"),
            caption="Mixed count and proportion estimates", use_log_scale=False,
        )
        figure, axis = main.plt.subplots()
        self.addCleanup(main.plt.close, figure)
        # Histograms are intentionally excluded: they always use count errors.
        for formula in count_error_formulas()[:12]:
            with self.subTest(formula=formula):
                main.set_error_plot_title(axis, formula, comparison)
                title = axis.get_title()
                equation = title.splitlines()[0]
                self.assertIn(r"|\delta_", equation)
                self.assertNotIn(r"\frac{1}{n}", equation)
                self.assertNotIn(r"|e_", equation)
                self.assertIn(r"\delta=e/n", title)
                self.assertIn(r"\delta=C/n-p/n^\star", title)
                self.assertIn("synthetic population", title)
                figure.canvas.draw()

    def test_length_and_k_curves_keep_metric_coordinates_for_every_estimand(self):
        modes_and_labels = (
            ("ours", "Algorithm 1 (ours)"),
            ("bun-raw", "Bun (padding included)"),
            ("bun-debiased", "Bun debiased"),
            ("bun-raw-proportion", "Bun raw proportion"),
            ("categorical", "Categorical continual mechanism"),
            ("bun_blackbox_categorical", "Bun et al. through binary reduction"),
            ("bun_direct_categorical", "Direct categorical extension of Bun et al."),
        )
        with TemporaryDirectory(prefix="plot_normalization_") as directory:
            for mode, label in modes_and_labels:
                for x_column, formula in (
                    ("ell", main.AVERAGE_TRIALS_REST_MAX_FORMULA),
                    ("k", main.K_SWEEP_L1_ERROR_FORMULA),
                ):
                    with self.subTest(mode=mode, x_column=x_column):
                        values = [0.02, 0.4, 3.0]
                        frame = pd.DataFrame({
                            "mode": [mode] * 3, "algorithm": [label] * 3,
                            "definition": ["test"] * 3,
                            x_column: [1, 2, 4], "normalized_error": values,
                        })
                        comparison = main.PairwiseComparison(
                            key="test", modes=(mode,), caption="test",
                            use_log_scale=False,
                        )
                        captured = []

                        def capture(figure, *args, **kwargs):
                            figure.canvas.draw()
                            captured.append(figure)

                        with (
                            patch.object(main.plt.Figure, "savefig", capture),
                            patch.object(
                                main, "comparison_output_dir",
                                return_value=Path(directory),
                            ),
                        ):
                            main._plot_error_curve(
                                frame, "test", formula, "test.png", comparison,
                                x_column=x_column, x_label="Length",
                                footer="n=100", l1=(x_column == "k"),
                            )
                        self.assertEqual(len(captured), 1)
                        axis = captured[0].axes[0]
                        np.testing.assert_array_equal(axis.lines[0].get_ydata(), values)
                        self.assertEqual(axis.lines[0].get_label(), main.algorithm_label(mode, label))
                        self.assertEqual(
                            [text.get_text() for text in axis.get_legend().get_texts()],
                            [main.algorithm_label(mode, label)],
                        )
                        if mode == "bun-raw-proportion":
                            self.assertIn(r"\delta=C/n-p/n^\star", axis.get_title())
                        else:
                            self.assertIn(r"\frac{1}{n}|e_", axis.get_title())


if __name__ == "__main__":
    unittest.main()
