"""Publication labels and violin centers must agree across plotting paths."""

import unittest

import matplotlib

matplotlib.use("Agg")

from matplotlib.collections import LineCollection, PolyCollection
import numpy as np
import pandas as pd

import main
from plot_labels import algorithm_label


PAPER_MODES = (
    ("ours", "Algorithm 1 (ours)", "Ours-Bin"),
    ("categorical", "Categorical continual mechanism", "Ours-Cat"),
    ("bun-raw", "Bun (padding included)", "BGNZ-Bin"),
    ("bun_blackbox_categorical", "Bun et al. through binary reduction", "BGNZ-Red"),
    ("bun_direct_categorical", "Direct categorical extension of Bun et al.", "BGNZ-Dir"),
)


class PlotLabelTests(unittest.TestCase):
    def test_labels_preserve_other_estimands_and_synopses(self):
        for mode, saved_name, expected in PAPER_MODES:
            self.assertEqual(algorithm_label(mode, saved_name), expected)
        self.assertEqual(
            algorithm_label("bun-raw-proportion", "Bun raw proportion"),
            "BGNZ-Bin (proportions)",
        )
        for mode, saved_name in (
            ("bun-debiased", "Bun debiased"),
            ("our-private-synopsis", "Sparse private synopsis (ours)"),
        ):
            self.assertEqual(algorithm_label(mode, saved_name), saved_name)

    def test_mixed_axes_keep_configured_order_and_new_names(self):
        figure, primary = main.plt.subplots()
        self.addCleanup(main.plt.close, figure)
        raw = primary.twinx()
        modes = ("bun-raw-proportion", "ours", "bun-raw")
        saved_names = ("Bun raw proportion", "Algorithm 1 (ours)", "Bun padding included")
        frame = pd.DataFrame({"mode": modes, "algorithm": saved_names})
        originals = frame.copy(deep=True)
        handles = {}
        # Drawing order differs from the configured order, across two axes.
        for mode, saved_name in reversed(list(zip(modes, saved_names))):
            axis = raw if mode == "bun-raw-proportion" else primary
            (handles[mode],) = axis.plot([1, 2], [0.1, 0.2], label=algorithm_label(mode, saved_name))
        ordered_handles, labels = main.configured_legend_handles(frame, primary, raw)
        self.assertEqual(ordered_handles, [handles[mode] for mode in modes])
        self.assertEqual(labels, ["BGNZ-Bin (proportions)", "Ours-Bin", "BGNZ-Bin"])
        pd.testing.assert_frame_equal(frame, originals)

    def test_violin_bodies_mean_bars_and_mean_lines_share_actual_coordinates(self):
        # L-infinity and L1 use the same renderer; exercise both inputs and axes,
        # including KDE bodies, constant/singleton fallback bars and zero errors.
        for x_column in ("time", "ell"):
            for value_column in ("max_string_error", "l1_error"):
                for use_log, values in (
                    (False, [0.1, 0.2, 0.4]),
                    (True, [0.1, 0.2, 0.4]),
                    (True, [0.0, 0.1, 0.3]),
                    (False, [0.2, 0.2]),
                    (True, [0.2]),
                ):
                    with self.subTest(x_column=x_column, value_column=value_column, use_log=use_log, values=values):
                        x_values = [2, 5]
                        frame = pd.DataFrame([
                            {
                                "trial": trial, "algorithm": saved_name,
                                "mode": mode, x_column: x,
                                value_column: value,
                            }
                            for mode, saved_name, _ in PAPER_MODES
                            for x in x_values
                            for trial, value in enumerate(values)
                        ])
                        comparison = main.PairwiseComparison(
                            key="test", modes=tuple(row[0] for row in PAPER_MODES),
                            caption="test", use_log_scale=use_log,
                        )
                        figure, axis = main.plt.subplots()
                        try:
                            handles, _ = main.draw_trial_violin_axis(
                                axis, frame, x_column=x_column,
                                value_column=value_column, x_label="x", y_label="error",
                                comparison=comparison,
                            )
                            self.assertEqual([handle.get_label() for handle in handles], [row[2] for row in PAPER_MODES])
                            self.assertEqual(len(axis.lines), len(PAPER_MODES))
                            for line in axis.lines:
                                np.testing.assert_array_equal(line.get_xdata(), x_values)
                            body_centers = []
                            bar_centers = []
                            for collection in axis.collections:
                                if isinstance(collection, PolyCollection):
                                    for path in collection.get_paths():
                                        xs = path.vertices[:, 0]
                                        body_centers.append((xs.min() + xs.max()) / 2)
                                elif isinstance(collection, LineCollection):
                                    for segment in collection.get_segments():
                                        bar_centers.append(segment[:, 0].mean())
                            expected_centers = x_values * len(PAPER_MODES)
                            if len(set(values)) > 1:
                                np.testing.assert_allclose(body_centers, expected_centers)
                                np.testing.assert_allclose(bar_centers, expected_centers)
                            else:
                                self.assertEqual(body_centers, [])
                                np.testing.assert_allclose(bar_centers, np.repeat(expected_centers, 2))
                        finally:
                            main.plt.close(figure)


if __name__ == "__main__":
    unittest.main()
