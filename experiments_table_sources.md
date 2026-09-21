# Sources for the tables in experiments_labeled.tex

The revised section uses the pasted attachment as its source, not the older `experiments_draft.tex`. The original source and experiment outputs were not modified. No experiments or figure regeneration were run.

Changes are limited to introducing and consistently using the five algorithm labels, adding the three requested summary tables and missing-data notes, and aligning the SEC dataset sentence with the user-selected main comparison k=4 (k=16 remains in the appendix). Existing figure paths, algorithm labels/references, pseudocode, and other formulas are preserved. Embedded PNG legends still need regeneration.

## Algorithm mapping

| Table label | CSV `mode` |
|---|---|
| Ours-Bin | `ours` |
| Ours-Cat | `categorical` |
| BGNZ-Bin | `bun-raw` |
| BGNZ-Red | `bun_blackbox_categorical` |
| BGNZ-Dir | `bun_direct_categorical` |

Binary BGNZ values use padding-included `bun-raw`, not the padding-subtracted private synopsis. All five modes measure absolute count error divided by the original n.

## Exact source directories

Paths below are relative to the repository root. Each populated row uses `csv/error_by_length_trials.csv`; length-k means were independently checked against `csv/error_by_length_summary.csv`. Trial success was checked in `csv/mechanism_tracking.csv`, and privacy parameters in `csv/privacy_summary.csv`.

| Dataset | Source directory | Trials per applicable algorithm |
|---|---|---|
| Artificial binary | [outputs/demo/k=16_T=500_n=10000/csv](/nfs/scistore08/mhenzgrp/nbabasha/SyntheticData/Continual-Private-Synthetic-Data-Generation/outputs/demo/k=16_T=500_n=10000/csv) | 50 |
| Artificial categorical | [outputs/categorical_demo/k=4_T=500_n=2000/csv](/nfs/scistore08/mhenzgrp/nbabasha/SyntheticData/Continual-Private-Synthetic-Data-Generation/outputs/categorical_demo/k=4_T=500_n=2000/csv) | 50 |
| SIPP | [outputs/sipp/k=4_T=12_n=24038/csv](/nfs/scistore08/mhenzgrp/nbabasha/SyntheticData/Continual-Private-Synthetic-Data-Generation/outputs/sipp/k=4_T=12_n=24038/csv) | 50 |
| ASSISTments | [outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv](/nfs/scistore08/mhenzgrp/nbabasha/SyntheticData/Continual-Private-Synthetic-Data-Generation/outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv) | 50 |
| SEC | [outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv](/nfs/scistore08/mhenzgrp/nbabasha/SyntheticData/Continual-Private-Synthetic-Data-Generation/outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv) | 50 |

## Calculations

- Length-k maximum error: select `ell == k_config` and average `max_time_max_string_error` across the 50 trials for each `mode`.
- Maximum error over lengths 1 through k: take the maximum of `max_time_max_string_error` across all lengths within each `(mode, trial)`, then average those 50 trial maxima. This is not the maximum of the saved mean errors by length.
- Every populated run has one fixed dataset, complete lengths 1 through k, 50 complete trials per applicable mode, rho=beta=0.05, and no recorded mechanism failures.
- Error reduction: `100 * (B - O) / B`, with B the smallest applicable baseline mean for that row and metric. For the categorical row, BGNZ-Dir is the selected baseline in both populated tables.
- LaTeX error entries use five significant digits; reductions use two decimal places and are computed from unrounded means. Cells contain means, not standard deviations or confidence intervals.

## Means before display rounding

| Dataset | Algorithm | Length-k maximum error | Maximum over lengths 1 through k |
|---|---|---:|---:|
| Artificial binary | Ours-Bin | 0.11897000000000001 | 0.47631000000000001 |
| Artificial binary | BGNZ-Bin | 0.199874 | 4788.5097240000005 |
| Artificial categorical | Ours-Cat | 0.48992999999999998 | 0.74999000000000005 |
| Artificial categorical | BGNZ-Red | 1.1963900000000001 | 57.875279999999997 |
| Artificial categorical | BGNZ-Dir | 0.79047999999999996 | 37.559489999999997 |
| SIPP | Ours-Bin | 0.0095765038688742816 | 0.011198935019552375 |
| SIPP | BGNZ-Bin | 0.0075255844912222314 | 0.05074715034528663 |
| ASSISTments | Ours-Bin | 0.81000000000000005 | 0.87019999999999997 |
| ASSISTments | BGNZ-Bin | 15.2156 | 97.955200000000005 |
| SEC | Ours-Bin | 0.88960000000000006 | 0.90720000000000001 |
| SEC | BGNZ-Bin | 2.0485000000000002 | 13.413500000000001 |

## Missing values and decisions

- London: the pasted section describes daily totals and T=30, without a final n or k. The existing `outputs/london_smartmeter_binary/k=16_T=500_n=155/` run uses half-hourly observations. Its results were not substituted for the daily dataset. Applicable London cells remain `\nb{todo}`.
- L1: the saved CSVs do not retain the L1 statistics. All applicable L1 cells and their reduction cells remain `\nb{todo}`. Inapplicable binary/categorical combinations are dashes.
- Direct categorical calibration: the pasted algorithm uses `(T-k+1)/(2*rho)`, whereas `categorical_algorithms.py:311` uses `(T-k+1)/rho`. The artificial categorical `privacy_summary.csv` records 9940, consistent with `(500-4+1)/0.05`, rather than 4970. BGNZ-Dir numerical entries explicitly describe the saved implementation; the discrepancy is marked as a manuscript TODO, and the pseudocode was not changed.
- SEC: the user selected k=4 for these tables. The dataset sentence now identifies k=4 as the main comparison and k=16 as the appendix comparison.
- Existing horizon protocol and captions disagree: the protocol states n in {2000,20000}, 50 trials, and T=50,60,...,540; plotted configurations/captions use populations including 10000 and 50000, 5 trials, and T=50,100,...,500. This does not enter the new fixed-horizon tables and was left unchanged.
- The saved PNGs retain their original legend names. The manuscript includes a TODO to regenerate their labels.

## Validation

All 22 populated error cells and 10 percentage-reduction cells were independently checked against the CSVs using decimal arithmetic, including display rounding. Missing and inapplicable cells were checked separately. LaTeX braces and environments are balanced, labels are unique, and local table/figure references resolve. Original figure paths, displayed equations, and algorithm pseudocode are preserved. A PDF build was not run because no LaTeX compiler is installed.

## Source checksums

SHA-256 checksums identify the exact input files used for the numerical checks.

```text
3e811e3413bea60443fb93014e216945b2282184b59bed79417290ba8f2ef047  pasted-text.txt (user attachment)
5a0a608ed166724e6096f5cfc351f3450eb5dd5ff3698463dd8b355ce0e7ec96  outputs/demo/k=16_T=500_n=10000/csv/error_by_length_trials.csv
2c1c287518407d825489bf897b400b65fa7c3242d36328bdd6ca17e457dc9c1c  outputs/demo/k=16_T=500_n=10000/csv/error_by_length_summary.csv
2fcac85a0799da5d6393d561133089883fb490f59dd73fcd549ab514c42b9f5f  outputs/demo/k=16_T=500_n=10000/csv/mechanism_tracking.csv
88aeb28174a52522574e7fcf4fbc7a99a55f9cd2f93aaead798a7aee1c8ede9c  outputs/demo/k=16_T=500_n=10000/csv/privacy_summary.csv
3b3ed695d11c8178d7165a10d1c746f6cd92411604760464af432df4d099cf52  outputs/categorical_demo/k=4_T=500_n=2000/csv/error_by_length_trials.csv
7e0085a2b1ca382593f4ab36c4498fdf171e058a456fba1236ce4f2d7a69e8ff  outputs/categorical_demo/k=4_T=500_n=2000/csv/error_by_length_summary.csv
40f01846cb8d4a8b3a5f019265322d7dc0c59a76fdced1f3a2c78841a09d44c6  outputs/categorical_demo/k=4_T=500_n=2000/csv/mechanism_tracking.csv
59229224935a8873b73d640560ba1c6b3ef365b95f0802fc7ffe9719337a3140  outputs/categorical_demo/k=4_T=500_n=2000/csv/privacy_summary.csv
ef3eab90d0c9ca21ff33620b6e6a752e7f29cbb640a22fa7856333f6da2e639d  outputs/sipp/k=4_T=12_n=24038/csv/error_by_length_trials.csv
d115433a37a0df06aeb442a30e6908bfb813190b2cf05939144adeddf8af0be8  outputs/sipp/k=4_T=12_n=24038/csv/error_by_length_summary.csv
3554ff6e66239aff3da5a7b88ca3fd8b6d9f1f6034cd634847846889dd366dce  outputs/sipp/k=4_T=12_n=24038/csv/mechanism_tracking.csv
a962c91be801c778df2d44498821a3177c078eee8e0a4922553f735d9311bba4  outputs/sipp/k=4_T=12_n=24038/csv/privacy_summary.csv
7bf6117801b20ccfa4eb5f0068c168fa463167718a83c150aa5c4a897699f276  outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv/error_by_length_trials.csv
7bef4074560d64d4f5308dd3aa81813728da4d7f8e4ae5eeb8ccf3d042b9750a  outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv/error_by_length_summary.csv
c2ecd8571ff01927d297fb7c274dbae8f60d011bdddbc6c2c6306b1901c23c4e  outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv/mechanism_tracking.csv
8faefd4155774e7035101e97872cd449b7a466a9ad5833ae4e1c58d9824010db  outputs/assistments_2009_2010_binary/k=4_T=548_n=100/csv/privacy_summary.csv
ae997db8a4bef3741b433ba08ab9c0ef8c0467fdb1a5b67557ae0999096c1271  outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv/error_by_length_trials.csv
4fe9f30db88307a121a8c206a240f655aad70303a2846d538dc56a41c6d16824  outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv/error_by_length_summary.csv
9af1cd4b13929e6286c9c83aca3a611ff843bba5b95209e6acd816d58885e545  outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv/mechanism_tracking.csv
929eb9ead6b06addd8e6e6c69edb43fad50e030a00ef59bd60edfea2a2a7a07f  outputs/sec_insider_2025_binary/k=4_T=50_n=200/csv/privacy_summary.csv
```
