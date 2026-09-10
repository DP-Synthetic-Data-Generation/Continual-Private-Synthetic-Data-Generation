"""Parameter names preserve distinct sweep grids without creating folders."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from output_paths import family_directory, grid_label, run_directory


class OutputPathTests(unittest.TestCase):
    def test_fixed_and_default_sweep_names(self):
        base = Path("outputs/categorical_demo")
        self.assertEqual(run_directory(base, [8], [30], 2000), base / "k=8_T=30_n=2000")
        self.assertEqual(run_directory(base, [16, 4, 8], [200], 2000), base / "k=4,8,16_T=200_n=2000")
        horizons = list(range(50, 550, 10))
        self.assertEqual(len(horizons), 50)
        self.assertEqual(run_directory(base / "T_scaling", [8], horizons, 2000).name, "k=8_T=50-540_step=10_n=2000")

    def test_long_irregular_grids_do_not_collide_and_ignore_input_order(self):
        first = [1, 2, 4, 7, 10, 12, 20, 40, 50]
        second = [1, 2, 4, 8, 10, 12, 20, 40, 50]
        self.assertNotEqual(grid_label(first), grid_label(second))
        self.assertEqual(grid_label(first), grid_label(reversed(first)))
        self.assertLess(len(grid_label(first)), 80)

    def test_resolving_family_paths_creates_no_directories(self):
        with TemporaryDirectory() as temporary:
            root = run_directory(Path(temporary), [8], [30], 2000)
            self.assertEqual(family_directory(root), root / "L_inf")
            self.assertEqual(family_directory(root, l1=True), root / "L_1")
            self.assertEqual(family_directory(root, private_synopsis=True), root / "L_inf_private_synopsis")
            self.assertEqual(family_directory(root, private_synopsis=True, l1=True), root / "L_1_private_synopsis")
            self.assertFalse(root.exists())


if __name__ == "__main__":
    unittest.main()
