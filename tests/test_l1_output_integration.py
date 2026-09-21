import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import config
import main


class L1OutputIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        settings = patch.multiple(
            main.config, RUN_T_SCALING=False, EXPERIMENT_MODE="fixed_k"
        )
        settings.start()
        self.addCleanup(settings.stop)

    @staticmethod
    def comparison(key: str) -> main.PairwiseComparison:
        return main.PairwiseComparison(
            key=key,
            modes=("ours",),
            caption=key,
            use_log_scale=False,
        )

    @staticmethod
    def sweep_point(k: int) -> main.ErrorExperimentResult:
        common = {
            "algorithm": "Algorithm 1 (ours)",
            "mode": "ours",
            "estimator": "estimated_count / n",
            "ell": k,
            "successful_trials": 1,
        }
        linf_summary = main.pd.DataFrame(
            [
                {
                    **common,
                    "definition": main.AVERAGE_TRIALS_REST_MAX,
                    "normalized_error": k / 10,
                    "n_scaled_error": float(k),
                }
            ]
        )
        l1_summary = main.pd.DataFrame(
            [
                {
                    **common,
                    "definition": main.AVERAGE_TRIALS_REST_L1,
                    "normalized_error": k / 5,
                    "n_scaled_error": float(2 * k),
                }
            ]
        )
        return main.ErrorExperimentResult(
            error_by_length_trials=main.pd.DataFrame(
                [{**common, "max_time_max_string_error": k / 10}]
            ),
            error_by_time_trials=main.pd.DataFrame(),
            error_by_length_summary=linf_summary,
            trial_variability_summary=main.pd.DataFrame(),
            tracking=main.pd.DataFrame(
                {
                    "algorithm": ["Algorithm 1 (ours)"],
                    "trial": [0],
                    "succeeded": [True],
                }
            ),
            privacy=main.pd.DataFrame(
                {"algorithm": ["Algorithm 1 (ours)"], "rho": [0.05]}
            ),
            l1_error_by_length_trials=main.pd.DataFrame(
                [{**common, "max_time_l1_error": k / 5}]
            ),
            l1_error_by_length_summary=l1_summary,
        )

    def test_config_places_l1_families_inside_the_same_run(self) -> None:
        self.assertEqual(config.L1_DATASET_OUTPUT_DIR, config.DATASET_OUTPUT_DIR)
        self.assertEqual(config.L1_EVALUATION_OUTPUT_DIR, config.EVALUATION_OUTPUT_DIR)
        self.assertEqual(config.L1_OUTPUT_DIR, config.OUTPUT_DIR)
        self.assertEqual(
            config.L1_PRIVATE_SYNOPSIS_OUTPUT_DIR,
            config.OUTPUT_DIR / "L_1_private_synopsis",
        )
        self.assertEqual(
            config.L1_PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
            config.OUTPUT_DIR / "L_1",
        )

    def test_comparison_output_routing_honors_a_supplied_l1_root(self) -> None:
        root = Path("isolated-l1-root")
        synopsis = self.comparison("ours_vs_private_synopsis")
        synthetic = self.comparison("ours_vs_private_synthetic_data")
        categorical = self.comparison(main.CATEGORICAL_COMPARISON_KEY)

        self.assertEqual(
            main.comparison_output_dir(synopsis, output_root=root, l1=True),
            root / "L_1_private_synopsis",
        )
        for comparison in (synthetic, categorical):
            with self.subTest(comparison=comparison.key):
                self.assertEqual(
                    main.comparison_output_dir(
                        comparison, output_root=root, l1=True
                    ),
                    root / "L_1",
                )

        # Supplying a second output namespace must not alter legacy routing.
        self.assertEqual(
            main.comparison_output_dir(synopsis),
            config.PRIVATE_SYNOPSIS_OUTPUT_DIR,
        )
        self.assertEqual(
            main.comparison_output_dir(synthetic),
            config.PRIVATE_SYNTHETIC_DATA_OUTPUT_DIR,
        )

    def test_fixed_presenter_saves_l1_values_and_adds_plots_without_copying_distribution(
        self,
    ) -> None:
        comparison = self.comparison("ours_vs_private_synthetic_data")
        linf_summary = main.pd.DataFrame({"mode": ["ours"]})
        l1_summary = main.pd.DataFrame({"mode": ["ours"]})
        pattern_distribution = main.pd.DataFrame({"mode": ["ours"]})
        binned = main.pd.DataFrame({"ell": [1]})
        result = main.ErrorExperimentResult(
            error_by_length_trials=main.pd.DataFrame(),
            error_by_time_trials=main.pd.DataFrame(),
            error_by_length_summary=linf_summary,
            trial_variability_summary=main.pd.DataFrame(),
            tracking=main.pd.DataFrame(),
            privacy=main.pd.DataFrame(),
            pattern_error_distribution=pattern_distribution,
            l1_error_by_length_summary=l1_summary,
        )
        modes = main.ExperimentModes(
            ell_values=[1],
            time_variability_ell_values=[],
            enabled_definitions={},
            compute_max_time_max_string=True,
            compute_average_time_max_string=False,
            pattern_error_ell_values=[1],
        )

        with (
            patch.object(
                main.config, "EVALUATE_AVERAGE_TRIALS_REST_MAX", True
            ),
            patch.object(main.config, "EVALUATE_TRIAL_VARIABILITY", False),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", False),
            patch.object(
                main,
                "pairwise_comparison_frames",
                side_effect=lambda frame: [(comparison, frame)],
            ),
            patch.object(main, "csv_error_experiment_results") as save_csv,
            patch.object(
                main,
                "prepare_pattern_error_distribution_bins",
                return_value=[(comparison, binned)],
            ) as prepare_distribution,
            patch.object(
                main, "csv_pattern_error_distribution"
            ) as save_distribution,
            patch.object(
                main, "plot_pattern_error_distribution"
            ) as plot_distribution,
            patch.object(main, "plot_error_by_length") as plot_length,
            patch.object(main, "print_error_experiment_results"),
        ):
            main._present_fixed_error_experiment_result(
                result,
                modes,
                k=1,
                horizon=2,
                n_users=10,
            )

        # Both metrics share releases and one export call. The per-pattern
        # distribution is shared rather than duplicated for each norm.
        save_csv.assert_called_once()
        self.assertIs(save_csv.call_args.kwargs["l1_error_by_length_trials"], result.l1_error_by_length_trials)
        self.assertIs(save_csv.call_args.kwargs["l1_error_by_time_trials"], result.l1_error_by_time_trials)
        self.assertIs(save_csv.call_args.kwargs["l1_error_by_length_summary"], l1_summary)
        prepare_distribution.assert_called_once_with(
            pattern_distribution, [1], 10
        )
        save_distribution.assert_called_once()
        plot_distribution.assert_called_once()
        self.assertEqual(plot_length.call_count, 2)
        linf_call, l1_call = plot_length.call_args_list
        self.assertIs(linf_call.args[0], linf_summary)
        self.assertNotIn("output_root", linf_call.kwargs)
        self.assertIs(l1_call.args[0], l1_summary)
        self.assertEqual(l1_call.args[2], main.AVERAGE_TRIALS_REST_L1)
        self.assertEqual(l1_call.kwargs["output_root"], config.L1_OUTPUT_DIR)
        self.assertTrue(l1_call.kwargs["l1"])

    def test_k_sweep_carries_and_plots_l1_from_each_existing_point_run(
        self,
    ) -> None:
        datasets = [main.np.zeros((2, 3), dtype=main.np.uint8)]
        comparison = self.comparison("ours_vs_private_synthetic_data")

        with (
            patch.object(main.config, "N_TRIALS", 1),
            patch.object(main.config, "RANDOM_SEED", 23),
            patch.object(main, "configured_dataset_count", return_value=1),
            patch.object(main, "selected_k_sweep_modes", return_value=("ours",)),
            patch.object(
                main,
                "_run_error_experiment_for_k",
                side_effect=lambda *args, **kwargs: self.sweep_point(
                    kwargs["k"]
                ),
            ) as run_point,
            patch.object(main, "csv_k_sweep_results") as save_csv,
            patch.object(main, "validate_k_sweep_coverage") as validate,
            patch.object(
                main,
                "pairwise_comparison_frames",
                side_effect=lambda frame: [(comparison, frame)],
            ),
            patch.object(main, "plot_error_by_k") as plot,
            patch("builtins.print"),
        ):
            result = main.run_k_sweep_experiment(
                datasets,
                n_users=2,
                horizon=3,
                k_values=(2, 1),
            )

        # L1 is obtained from the same two point results, not from a second
        # mechanism sweep.
        self.assertEqual(run_point.call_count, 2)
        self.assertEqual(
            [call.kwargs["k"] for call in run_point.call_args_list], [1, 2]
        )
        self.assertEqual(result.error_by_k_summary["k"].to_list(), [1, 2])
        self.assertEqual(result.l1_error_by_k_summary["k"].to_list(), [1, 2])
        self.assertEqual(
            result.l1_error_by_k_summary["normalized_error"].to_list(),
            [0.2, 0.4],
        )
        self.assertEqual(result.l1_error_by_k_trials["k"].to_list(), [1, 2])
        save_csv.assert_called_once_with(result, 3, 2)
        self.assertEqual(validate.call_count, 2)

        self.assertEqual(plot.call_count, 2)
        linf_call, l1_call = plot.call_args_list
        self.assertIs(linf_call.args[0], result.error_by_k_summary)
        self.assertEqual(linf_call.args[2], main.AVERAGE_TRIALS_REST_MAX)
        self.assertNotIn("output_root", linf_call.kwargs)
        self.assertIs(l1_call.args[0], result.l1_error_by_k_summary)
        self.assertEqual(l1_call.args[2], main.AVERAGE_TRIALS_REST_L1)
        self.assertEqual(l1_call.kwargs["output_root"], config.L1_OUTPUT_DIR)
        self.assertTrue(l1_call.kwargs["l1"])

    def test_complete_fixed_l1_plot_suite_renders_in_the_l1_tree(self) -> None:
        comparison = self.comparison("ours_vs_private_synthetic_data")
        length_rows = []
        time_rows = []
        for trial in range(2):
            for ell in (1, 2):
                length_rows.append(
                    {
                        "trial": trial,
                        "algorithm": "Algorithm 1 (ours)",
                        "mode": "ours",
                        "estimator": "estimated_count / n",
                        "ell": ell,
                        "max_time_l1_error": 0.2 + 0.1 * ell + 0.02 * trial,
                        "average_time_l1_error": (
                            0.1 + 0.05 * ell + 0.01 * trial
                        ),
                    }
                )
                for time in range(2, 5):
                    time_rows.append(
                        {
                            "trial": trial,
                            "algorithm": "Algorithm 1 (ours)",
                            "mode": "ours",
                            "estimator": "estimated_count / n",
                            "ell": ell,
                            "time": time,
                            "l1_error": (
                                0.1 * ell + 0.01 * time + 0.005 * trial
                            ),
                        }
                    )
        summary = main.pd.DataFrame(
            [
                {
                    "algorithm": "Algorithm 1 (ours)",
                    "mode": "ours",
                    "estimator": "estimated_count / n",
                    "definition": main.AVERAGE_TRIALS_REST_L1,
                    "ell": ell,
                    "successful_trials": 2,
                    "normalized_error": 0.2 + 0.1 * ell,
                    "n_scaled_error": 2.0 + ell,
                }
                for ell in (1, 2)
            ]
        )
        result = main.ErrorExperimentResult(
            error_by_length_trials=main.pd.DataFrame(),
            error_by_time_trials=main.pd.DataFrame(),
            error_by_length_summary=main.pd.DataFrame(),
            trial_variability_summary=main.pd.DataFrame(),
            tracking=main.pd.DataFrame(),
            privacy=main.pd.DataFrame(),
            l1_error_by_length_trials=main.pd.DataFrame(length_rows),
            l1_error_by_time_trials=main.pd.DataFrame(time_rows),
            l1_error_by_length_summary=summary,
        )
        modes = main.ExperimentModes(
            ell_values=[1, 2],
            time_variability_ell_values=[1, 2],
            enabled_definitions={},
            compute_max_time_max_string=True,
            compute_average_time_max_string=True,
            combined_time_variability_ell_values=[1, 2],
        )

        directory = TemporaryDirectory(prefix="l1_render_")
        self.addCleanup(directory.cleanup)
        output_root = Path(directory.name) / "demo" / "k=2_T=4_n=10"
        figure_dir = output_root / "L_1"
        self.assertFalse(figure_dir.exists())
        with (
            patch.object(main.config, "L1_OUTPUT_DIR", output_root),
            patch.object(main.config, "FIGURE_DPI", 30),
            patch.object(main.config, "COMBINED_TIME_Y_SCALE", "linear"),
            patch.object(
                main.config, "EVALUATE_AVERAGE_TRIALS_REST_MAX", True
            ),
            patch.object(main.config, "EVALUATE_TRIAL_VARIABILITY", True),
            patch.object(main.config, "EVALUATE_TIME_VARIABILITY", True),
            patch.object(
                main, "pairwise_comparisons", return_value=(comparison,)
            ),
        ):
            main._present_fixed_l1_error_plots(
                result,
                modes,
                k=2,
                horizon=4,
                n_users=10,
            )

        outputs = list(figure_dir.glob("error_*.png"))
        self.assertEqual(len(outputs), 8)
        self.assertTrue(all(output.stat().st_size > 0 for output in outputs))
        self.assertEqual({path.name for path in output_root.iterdir()}, {"L_1"})


if __name__ == "__main__":
    unittest.main()
