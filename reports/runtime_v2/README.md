# Runtime comparison from saved execution logs

Durations are seconds per mechanism execution. Cells show mean ± sample standard deviation, with the number of timed successful executions in parentheses. A dash means no timed result is available. Error evaluation, plotting, and dataset loading are outside these timers.

Fixed binary runs measure the internal release loop (BGNZ-Bin excludes marginal aggregation). Fixed categorical runs and all T-scaling runs measure the mechanism call; BGNZ-Red includes binary reduction, materialization, and decoding. These scopes are kept separate. Existing logs do not record hardware or system load, so these are observed implementation runtimes, not a controlled hardware benchmark.

Only the five named algorithms are included. Each BGNZ-Bin mechanism execution is counted once even when it supplies multiple error estimators. Archived previous_runs directories are excluded. Each plot uses one source run and holds dataset, n, k, rho, and beta fixed while varying horizon T; axes are linear.

Runtime violins show observed durations across trials at each actual horizon T. Algorithms share the same T coordinate and may overlap. Short horizontal bars and connected lines show arithmetic means; singleton or constant samples are shown as horizontal bars. In multi-dataset runs, the distributions contain individual dataset/trial executions and the axis is labeled per execution. Only experiment parameters appear beneath plots; requested trial counts come from saved configuration snapshots when available.

Means use available successful executions independently for each algorithm. Failures, successes lacking durations, and known unlogged executions are counted separately in runtime_summary.csv; they are never treated as zero duration. Missing configured horizons appear as gaps. Multi-dataset runs give each mechanism invocation equal weight. Fixed runs lack requested trial metadata, so their unlogged execution counts are unknown.

## Fixed configurations

| Dataset (n, T, k) | Ours-Bin | Ours-Cat | BGNZ-Bin | BGNZ-Red | BGNZ-Dir |
|---|---:|---:|---:|---:|---:|
| ASSISTments (2755, 12, 4) | 0.006519 ± 0.0001485 (50) | — | 0.0006452 ± 0.000113 (50) | — | — |
| ASSISTments (200, 50, 4) | 0.01686 ± 0.0009567 (50) | — | 0.002659 ± 5.902e-05 (50) | — | — |
| ASSISTments (100, 548, 4) | 0.1976 ± 0.005382 (50) | — | 0.03891 ± 0.0005918 (50) | — | — |
| London binary (200, 500, 16) | 12.2 ± 0.1645 (50) | — | 31.85 ± 0.2401 (50) | — | — |
| London categorical (200, 500, 4) | — | 1.445 ± 0.02094 (50) | — | 29.77 ± 5.994 (50) | 6.235 ± 0.2548 (50) |
| SEC (200, 50, 16) | 0.9288 ± 0.01478 (50) | — | 2.245 ± 0.01543 (50) | — | — |
| SEC (5, 548, 16) | 12.54 ± 0.1443 (50) | — | 35.14 ± 0.2788 (50) | — | — |

The wide CSV contains the unrounded means. runtime_summary.csv contains SD, counts, parameters, and source paths; runtime_executions.csv retains per-execution observations. sources.json records input/configuration SHA-256 hashes and excluded algorithms.

## Duration versus horizon

- [assistments_2009_2010_binary_n100_k16_f5fef6c0_runtime_vs_T.png](assistments_2009_2010_binary_n100_k16_f5fef6c0_runtime_vs_T.png) (also available as PDF)
- [assistments_2009_2010_binary_n100_k4_67bf3fb9_runtime_vs_T.png](assistments_2009_2010_binary_n100_k4_67bf3fb9_runtime_vs_T.png) (also available as PDF)
- [assistments_2009_2010_binary_n100_k8_709d6688_runtime_vs_T.png](assistments_2009_2010_binary_n100_k8_709d6688_runtime_vs_T.png) (also available as PDF)
- [categorical_demo_n2000_k2_f9b2e6c8_runtime_vs_T.png](categorical_demo_n2000_k2_f9b2e6c8_runtime_vs_T.png) (also available as PDF)
- [categorical_demo_n2000_k4_30846f86_runtime_vs_T.png](categorical_demo_n2000_k4_30846f86_runtime_vs_T.png) (also available as PDF)
- [demo_n200_k16_3283ae29_runtime_vs_T.png](demo_n200_k16_3283ae29_runtime_vs_T.png) (also available as PDF)
- [demo_n200_k4_a1a7e4c9_runtime_vs_T.png](demo_n200_k4_a1a7e4c9_runtime_vs_T.png) (also available as PDF)
- [demo_n200_k8_f96a128f_runtime_vs_T.png](demo_n200_k8_f96a128f_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n946_k16_775e03a5_runtime_vs_T.png](london_smartmeter_binary_n946_k16_775e03a5_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n946_k4_d8421e95_runtime_vs_T.png](london_smartmeter_binary_n946_k4_d8421e95_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_binary_n946_k8_058e7114_runtime_vs_T.png](london_smartmeter_binary_n946_k8_058e7114_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n946_k2_a72b6a2e_runtime_vs_T.png](london_smartmeter_categorical_n946_k2_a72b6a2e_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n946_k3_d259e3ab_runtime_vs_T.png](london_smartmeter_categorical_n946_k3_d259e3ab_runtime_vs_T.png) (also available as PDF)
- [london_smartmeter_categorical_n946_k4_c70a969a_runtime_vs_T.png](london_smartmeter_categorical_n946_k4_c70a969a_runtime_vs_T.png) (also available as PDF)
