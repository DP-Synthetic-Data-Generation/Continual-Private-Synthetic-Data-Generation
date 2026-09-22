# Rebuilding runtime comparisons

Run from the repository root, using the existing Python dependencies:

```bash
python runtime_report.py --input-root outputs_paper_v2 --output-dir reports/runtime_v2
```

These are also the defaults, so `python runtime_report.py` is sufficient. The script reads current `mechanism_tracking.csv` and `*_t_scaling_tracking.csv` files. It does not run algorithms or modify input files. Archived `previous_runs` directories are excluded.

The output contains:

- `README.md`: dataset-by-algorithm table in seconds, displaying mean ± sample SD and execution counts, with links to horizon plots.
- `fixed_runtime_table.csv`: unrounded mean runtimes in a wide table.
- `runtime_summary.csv`: mean, SD, range, successful/failed/missing timing counts, configuration, and source for each algorithm and horizon.
- `runtime_executions.csv`: individual observations, retaining trial and dataset identities.
- `*_runtime_vs_T.png` and `.pdf`: linear violin plots of individual trial durations at each horizon, with connected arithmetic means. All algorithms are centered at their actual `T`, so violins may overlap. Each plot holds dataset, population size `n`, window length `k`, privacy parameters, and source run fixed. The current sweep provides this direct comparison; varying `n` or `k` can be studied separately from the exported summary.
- `sources.json`: exact source paths and SHA-256 hashes, configuration hashes, excluded methods, and missing configured horizons.

Only Ours-Bin, Ours-Cat, BGNZ-Bin, BGNZ-Red, and BGNZ-Dir are compared. BGNZ-Bin supplies several error estimators from one mechanism execution; it is counted once. Other private-synopsis methods are excluded explicitly in provenance.

The runtime figures use the same algorithm colors, translucent violin bodies, mean bars, and parameter-footer layout as the error figures. The y-axis is `Duration per trial (seconds)` for a single fixed dataset. The connected curve shows the mean, while each violin uses the individual observed durations; it is not a distribution of means. A singleton or constant sample appears as a horizontal bar. Missing horizons remain gaps. Footers contain only saved parameters (`k`, horizon range, `n`, trial count, `rho`, `beta`, and alphabet size when available). The trial-count parameter comes from the saved configuration when available; actual observation counts remain in the CSVs. There is no explanatory caption beneath the plot.

For multi-dataset runs, each dataset/trial execution remains a separate duration observation, and the plot y-axis is explicitly labeled per execution instead of per trial.

Each mean uses timed successful executions of that algorithm. Failed executions and successes without a duration are recorded separately and never substituted with zero. Requested trial and dataset counts in T-scaling configuration snapshots expose partial sweeps and missing horizons; fixed-run logs do not store requested counts. Multi-dataset timing averages individual calls across datasets and trials, not one summed duration per trial. These timing means therefore need not have the same sample count as an error table requiring complete successful logical trials.

Saved times have different measurement scopes. Fixed binary times measure the internal release loops; BGNZ-Bin's later marginal aggregation is excluded. Fixed categorical and all T-scaling times cover the mechanism call, including BGNZ-Red's materialization and decoding. Data loading, external truth preparation, metric evaluation, and plotting are excluded; categorical mechanisms can also prepare counts internally. Fixed and scaling measurements are consequently reported separately. Legacy files do not record hardware or system load, so the figures describe observed implementation runtimes on those runs. Missing `runtime_scope` values are inferred from these existing code paths; an explicit future value takes precedence.

Reports can be rebuilt after future experiments without changing the script. Saved trial counts are used; changing the current configuration does not relabel historical observations. Only `reports/runtime_v2` is retained for the current runtime reports.
