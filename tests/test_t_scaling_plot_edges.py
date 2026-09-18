"""Render sweep means without uncertainty bands or failure annotations."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import t_scaling


class TScalingPlotEdgeTests(unittest.TestCase):
    def render(self, values, *, y_scale="linear", multi=False):
        temporary = TemporaryDirectory(prefix="t_scaling_plot_edges_")
        self.addCleanup(temporary.cleanup)
        output = Path(temporary.name)
        settings = SimpleNamespace(
            T_SCALING_Y_SCALE=y_scale, RHO=1.0, BETA=0.05, FIGURE_DPI=30,
            T_SCALING_N_TRIALS=50, MULTI_DATASET_MODE=multi, N_DATASETS=2,
            PADDING_RULE="corrected", FIXED_PADDING_PER_BIN=None,
        )
        result = SimpleNamespace(summary=pd.DataFrame({
            "n": [10] * len(values), "k": [1] * len(values),
            "mode": ["bun-raw"] * len(values),
            "T": list(range(2, 2 + len(values))), "mean_error": values,
        }))
        rendered = []
        savefig = t_scaling.plt.Figure.savefig

        def capture_and_save(figure, *args, **kwargs):
            rendered.append(figure)
            return savefig(figure, *args, **kwargs)

        with patch.object(t_scaling.plt.Figure, "savefig", capture_and_save):
            t_scaling._plot_pair(
                result, settings, output, "demo", 10, 1,
                {"synthetic": ("bun-raw",)},
            )
        self.assertTrue((output / "L_inf" / "demo_n10_k1_synthetic_error_vs_T.png").is_file())
        self.assertFalse((output / "L_inf_private_synopsis").exists())
        self.assertEqual(len(rendered), 1)
        self.assertFalse(t_scaling.plt.fignum_exists(rendered[0].number))
        axis = rendered[0].axes[0]
        self.assertEqual(axis.get_ylabel(), "Normalized error")
        self.assertEqual(len(axis.collections), 0)
        self.assertEqual(axis.lines[0].get_label(), "Bun fixed-window private synthetic dataset (padding included)")
        return axis

    def test_all_failed_trials_remain_missing_without_annotations(self):
        for y_scale in ("linear", "log"):
            with self.subTest(y_scale=y_scale):
                axis = self.render([np.nan, np.nan], y_scale=y_scale)
                self.assertEqual(axis.get_xscale(), "linear")
                self.assertEqual(axis.get_yscale(), "linear")
                self.assertFalse(axis.texts)
                self.assertNotIn("successful", axis.lines[0].get_label())
                self.assertTrue(np.isnan(axis.lines[0].get_ydata()).all())

    def test_single_horizon_has_a_visible_marker(self):
        axis = self.render([0.2])
        self.assertEqual(len(axis.lines), 1)
        line = axis.lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [2])
        np.testing.assert_array_equal(line.get_ydata(), [0.2])
        self.assertNotIn(line.get_marker(), (None, "None", "", " "))
        self.assertGreater(line.get_markersize(), 0)

    def test_isolated_success_is_visible_and_failed_horizons_remain_gaps(self):
        axis = self.render([np.nan, 0.2, np.nan], y_scale="log")
        self.assertEqual(axis.get_yscale(), "log")
        self.assertEqual(len(axis.lines), 1)
        line = axis.lines[0]
        np.testing.assert_array_equal(line.get_xdata(), [2, 3, 4])
        np.testing.assert_array_equal(line.get_ydata(), [np.nan, 0.2, np.nan])
        self.assertNotIn(line.get_marker(), (None, "None", "", " "))
        self.assertFalse(axis.texts)

    def test_zero_error_uses_linear_axis_without_changing_values(self):
        values = [0.0, 0.2, 4.0]
        axis = self.render(values, y_scale="log")
        self.assertEqual(axis.get_yscale(), "linear")
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), values)
        self.assertGreaterEqual(axis.get_ylim()[1], 4.0)
        self.assertFalse(axis.texts)

    def test_equation_and_footer_describe_trial_and_dataset_averages(self):
        axis = self.render([0.2, 0.4], multi=True)
        title = axis.get_title()
        self.assertIn("Error across horizons", title)
        self.assertIn(r"\operatorname{avg}_{\mathrm{trials}}", title)
        self.assertIn("datasets", title)
        self.assertIn("r,d,s", title)
        self.assertIn(r"\max_{s,\,|s|=k}", title)
        self.assertIn(r"\frac{1}{n}|e_{r,d,s}^{t}|", title)
        self.assertEqual(title.count(r"\frac{1}{n}"), 1)
        self.assertNotIn("successful", title)
        self.assertNotIn(r"\widehat", title)
        footer = " ".join(text.get_text() for text in axis.figure.texts)
        for required in ("10", "50", "rho", "beta"):
            self.assertIn(required, footer)


if __name__ == "__main__":
    unittest.main()
