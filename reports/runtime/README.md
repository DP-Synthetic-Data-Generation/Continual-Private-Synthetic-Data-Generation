# Runtime comparison from saved execution logs

Durations are seconds per mechanism execution. Cells show mean ± sample standard deviation, with the number of timed successful executions in parentheses. A dash means no timed result is available. Error evaluation, plotting, and dataset loading are outside these timers.

Fixed binary runs measure the internal release loop (BGNZ-Bin excludes marginal aggregation). Fixed categorical runs and all T-scaling runs measure the mechanism call; BGNZ-Red includes binary reduction, materialization, and decoding. These scopes are kept separate. Existing logs do not record hardware or system load, so these are observed implementation runtimes, not a controlled hardware benchmark.

Only the five named algorithms are included. Each BGNZ-Bin mechanism execution is counted once even when it supplies multiple error estimators. Archived previous_runs directories are excluded. Each plot uses one source run and holds dataset, n, k, rho, and beta fixed while varying horizon T; axes are linear.

Means use available successful executions independently for each algorithm. Failures, successes lacking durations, and known unlogged executions are counted separately in runtime_summary.csv; they are never treated as zero duration. Missing configured horizons appear as gaps. Multi-dataset runs give each mechanism invocation equal weight. Fixed runs lack requested trial metadata, so their unlogged execution counts are unknown.

## Fixed configurations

| Dataset (n, T, k) | Ours-Bin | Ours-Cat | BGNZ-Bin | BGNZ-Red | BGNZ-Dir |
|---|---:|---:|---:|---:|---:|
| ASSISTments (100, 548, 16) | 19.67 ± 0.2899 (50) | — | 52.61 ± 0.3081 (50) | — | — |
| ASSISTments (1109, 50, 3) | 0.01677 ± 0.0001914 (5) | — | 0.003196 ± 3.218e-05 (5) | — | — |
| ASSISTments (100, 548, 4) | 0.203 ± 0.003866 (50) | — | 0.04038 ± 0.0008815 (50) | — | — |
| Artificial categorical (2000, 500, 4) | — | 2.213 ± 0.02038 (50) | — | 23.83 ± 0.24 (50) | 4.987 ± 0.03393 (50) |
| Artificial binary (10000, 500, 16) | 19.23 ± 1.218 (50) | — | 26.34 ± 1.685 (50) | — | — |
| London binary (155, 500, 16) | 12.68 ± 3.225 (50) | — | 33.02 ± 7.605 (50) | — | — |
| SEC (200, 50, 16) | 1.457 ± 0.02846 (50) | — | 3.644 ± 0.0293 (50) | — | — |
| SEC (200, 50, 4) | 0.02174 ± 0.001089 (50) | — | 0.003692 ± 4.921e-05 (50) | — | — |
| SIPP (24038, 12, 4) | 0.007406 ± 0.0002685 (50) | — | 0.0003788 ± 1.009e-05 (50) | — | — |

The wide CSV contains the unrounded means. runtime_summary.csv contains SD, counts, parameters, and source paths; runtime_executions.csv retains per-execution observations. sources.json records input/configuration SHA-256 hashes and excluded algorithms.

## Duration versus horizon

- [categorical_demo_n2000_k4_229660a1_runtime_vs_T.png](categorical_demo_n2000_k4_229660a1_runtime_vs_T.png) (also available as PDF)
- [demo_n10000_k16_97cda2b4_runtime_vs_T.png](demo_n10000_k16_97cda2b4_runtime_vs_T.png) (also available as PDF)
- [demo_n2000_k16_67f1e88a_runtime_vs_T.png](demo_n2000_k16_67f1e88a_runtime_vs_T.png) (also available as PDF)
- [demo_n50000_k16_efbab0ba_runtime_vs_T.png](demo_n50000_k16_efbab0ba_runtime_vs_T.png) (also available as PDF)
- [demo_n10000_k4_8ff640a2_runtime_vs_T.png](demo_n10000_k4_8ff640a2_runtime_vs_T.png) (also available as PDF)
- [demo_n2000_k4_baba81f3_runtime_vs_T.png](demo_n2000_k4_baba81f3_runtime_vs_T.png) (also available as PDF)
- [demo_n50000_k4_127039ea_runtime_vs_T.png](demo_n50000_k4_127039ea_runtime_vs_T.png) (also available as PDF)
- [demo_n10000_k8_a596f061_runtime_vs_T.png](demo_n10000_k8_a596f061_runtime_vs_T.png) (also available as PDF)
- [demo_n2000_k8_88fd38d6_runtime_vs_T.png](demo_n2000_k8_88fd38d6_runtime_vs_T.png) (also available as PDF)
- [demo_n50000_k8_f9cffb68_runtime_vs_T.png](demo_n50000_k8_f9cffb68_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n155_k16_1aff6745_runtime_vs_T.png](london_smartmeter_binary_n155_k16_1aff6745_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n155_k4_e17cbb01_runtime_vs_T.png](london_smartmeter_binary_n155_k4_e17cbb01_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n155_k8_4473d682_runtime_vs_T.png](london_smartmeter_binary_n155_k8_4473d682_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n946_k2_17b1e3a7_runtime_vs_T.png](london_smartmeter_categorical_n946_k2_17b1e3a7_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n946_k3_34fb26c3_runtime_vs_T.png](london_smartmeter_categorical_n946_k3_34fb26c3_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n155_k4_b6329205_runtime_vs_T.png](london_smartmeter_categorical_n155_k4_b6329205_runtime_vs_T.png) (also available as PDF)
