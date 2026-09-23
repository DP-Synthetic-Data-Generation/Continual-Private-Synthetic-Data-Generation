# Running time for every current paper-table configuration

All 12 configurations have 50 timed trials for every applicable algorithm (26 algorithm/configuration pairs, 1300 durations). No algorithm was rerun.

The 12 individual plots use algorithm names on the x-axis and seconds on a linear y-axis. Each violin contains the 50 trial durations; the short horizontal bar is their arithmetic mean. The shared paper style hides titles and parameter footers; parameters are recorded in coverage.csv and the filenames. The additional artificial-binary plot compares k=4,8,16 at n=10000,T=500; violins share each actual k coordinate, and lines connect arithmetic means.

## What the saved timers measure

Fixed binary logs time the internal release loop. They exclude common truth preparation and BGNZ's later marginal aggregation. Fixed categorical logs time the mechanism call, including reduction/materialization where applicable. The runtime_scope column in coverage.csv identifies the scope; include it in the figure caption. Neither includes external data loading, error evaluation, or plotting. These scopes are not interchangeable with binary T-scaling logs, which time complete calls.

The logs do not record machine identity or load. Comparisons describe the observed implementations in the saved runs, rather than controlled hardware scaling. The large-n fixed runs provide durations at their saved configurations; they do not supply additional horizon points. In particular, the available artificial-binary horizon sweeps use n=200, not n=10000.

## Coverage and means

| Dataset | n | k | T | Algorithm | Trials | Mean seconds | SD seconds |
|---|---:|---:|---:|---|---:|---:|---:|
| ASSISTments | 100 | 4 | 548 | Ours-Bin | 50 | 0.197616 | 0.0053817 |
| ASSISTments | 100 | 4 | 548 | BGNZ-Bin | 50 | 0.0389077 | 0.000591825 |
| ASSISTments | 2755 | 4 | 12 | Ours-Bin | 50 | 0.00651855 | 0.000148497 |
| ASSISTments | 2755 | 4 | 12 | BGNZ-Bin | 50 | 0.000645175 | 0.000112984 |
| Artificial categorical | 2000 | 4 | 500 | Ours-Cat | 50 | 4.45995 | 0.291182 |
| Artificial categorical | 2000 | 4 | 500 | BGNZ-Red | 50 | 57.4254 | 2.34558 |
| Artificial categorical | 2000 | 4 | 500 | BGNZ-Dir | 50 | 12.3936 | 0.550657 |
| Artificial binary | 10000 | 4 | 500 | Ours-Bin | 50 | 0.386912 | 0.00195284 |
| Artificial binary | 10000 | 4 | 500 | BGNZ-Bin | 50 | 0.0268548 | 0.000482209 |
| Artificial binary | 10000 | 8 | 500 | Ours-Bin | 50 | 2.83758 | 0.0524569 |
| Artificial binary | 10000 | 8 | 500 | BGNZ-Bin | 50 | 0.146063 | 0.00281237 |
| Artificial binary | 10000 | 16 | 500 | Ours-Bin | 50 | 35.1562 | 0.812259 |
| Artificial binary | 10000 | 16 | 500 | BGNZ-Bin | 50 | 42.2605 | 0.934047 |
| London binary | 200 | 4 | 500 | Ours-Bin | 50 | 0.195806 | 0.00282901 |
| London binary | 200 | 4 | 500 | BGNZ-Bin | 50 | 0.0337391 | 0.00108238 |
| London binary | 200 | 16 | 500 | Ours-Bin | 50 | 12.2025 | 0.164477 |
| London binary | 200 | 16 | 500 | BGNZ-Bin | 50 | 31.8526 | 0.240115 |
| London binary | 946 | 8 | 500 | Ours-Bin | 50 | 0.934813 | 0.0292892 |
| London binary | 946 | 8 | 500 | BGNZ-Bin | 50 | 0.141216 | 0.00327819 |
| London categorical | 200 | 4 | 500 | Ours-Cat | 50 | 1.44494 | 0.0209436 |
| London categorical | 200 | 4 | 500 | BGNZ-Red | 50 | 29.7732 | 5.99417 |
| London categorical | 200 | 4 | 500 | BGNZ-Dir | 50 | 6.23503 | 0.254793 |
| SEC | 200 | 4 | 50 | Ours-Bin | 50 | 0.0158004 | 0.000756651 |
| SEC | 200 | 4 | 50 | BGNZ-Bin | 50 | 0.00260078 | 5.9865e-05 |
| SIPP | 24038 | 4 | 12 | Ours-Bin | 50 | 0.0131182 | 0.000197139 |
| SIPP | 24038 | 4 | 12 | BGNZ-Bin | 50 | 0.000747857 | 8.02639e-05 |

## Figures

- [assistments_2009_2010_binary_n100_k4_T548_runtime_trials.png](assistments_2009_2010_binary_n100_k4_T548_runtime_trials.png) (also PDF)
- [assistments_2009_2010_binary_n2755_k4_T12_runtime_trials.png](assistments_2009_2010_binary_n2755_k4_T12_runtime_trials.png) (also PDF)
- [categorical_demo_n2000_k4_T500_runtime_trials.png](categorical_demo_n2000_k4_T500_runtime_trials.png) (also PDF)
- [demo_n10000_k4_T500_runtime_trials.png](demo_n10000_k4_T500_runtime_trials.png) (also PDF)
- [demo_n10000_k8_T500_runtime_trials.png](demo_n10000_k8_T500_runtime_trials.png) (also PDF)
- [demo_n10000_k16_T500_runtime_trials.png](demo_n10000_k16_T500_runtime_trials.png) (also PDF)
- [london_smartmeter_binary_n200_k4_T500_runtime_trials.png](london_smartmeter_binary_n200_k4_T500_runtime_trials.png) (also PDF)
- [london_smartmeter_binary_n200_k16_T500_runtime_trials.png](london_smartmeter_binary_n200_k16_T500_runtime_trials.png) (also PDF)
- [london_smartmeter_binary_n946_k8_T500_runtime_trials.png](london_smartmeter_binary_n946_k8_T500_runtime_trials.png) (also PDF)
- [london_smartmeter_categorical_n200_k4_T500_runtime_trials.png](london_smartmeter_categorical_n200_k4_T500_runtime_trials.png) (also PDF)
- [sec_insider_2025_binary_n200_k4_T50_runtime_trials.png](sec_insider_2025_binary_n200_k4_T50_runtime_trials.png) (also PDF)
- [sipp_n24038_k4_T12_runtime_trials.png](sipp_n24038_k4_T12_runtime_trials.png) (also PDF)
- [demo_n10000_T500_runtime_vs_k.png](demo_n10000_T500_runtime_vs_k.png) (also PDF)

Copies for the paper are in `outputs-v2-selected/running_time/fixed_paper/`. `coverage.csv` contains means, SDs, trial counts, and source paths; `runtime_trials.csv` retains individual durations; `sources.json` records source hashes.

Regenerate from the repository root with `module load python` followed by `MPLBACKEND=Agg python runtime_fixed_paper_report.py`. The script checks complete trial coverage and timer compatibility before producing each comparison.
