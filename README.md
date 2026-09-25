# Continual Differentially Private Synthetic Data

Code for the experiments on continual release of differentially private
synthetic data from longitudinal binary and categorical datasets. The repository
compares our mechanisms with the fixed-window mechanism of Bun, Gaboardi,
Neunhoeffer, and Zhang (2024), using count error, proportion error, and running time.

## Installation

Use Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Quick start

Experiment settings are in [config.py](config.py). For a small binary experiment
that requires no external data, set:

```python
DATASET_MODE = "demo"
EXPERIMENT_MODE = "fixed_k"
RUN_T_SCALING = False
DEMO_N_USERS = 100
MAX_USERS = None
HORIZON = 20
K = 4
ELL_VALUES = None
N_TRIALS = 3
MULTI_DATASET_MODE = False
```

Then run:

```bash
python main.py
```

This example uses the configured artificial binary generator. It is a small
example, not the configuration used for the paper's reported results.

## Experiments and data

[config.py](config.py) controls the dataset, population size, horizon, window
length, privacy budget (`RHO`), padding rule, trial count, and random seed.
The runner supports a fixed window (`fixed_k`), a window-length sweep
(`k_sweep`), and a horizon sweep (`t_scaling`). Horizon sweeps use the separate
`T_SCALING_*` settings, including their own population sizes and trial count.

Available datasets include artificial binary and categorical data, London
smart-meter data, ASSISTments, SEC insider transactions, and SIPP. Real-world
source files are not included; obtain them separately and configure their paths.
See [dataset preprocessing](dataset_preprocessing.md) for source descriptions,
input formats, and preprocessing rules.

Results are written beneath `OUTPUT_ROOT`, grouped by dataset and experiment
parameters. Outputs include error figures, CSV summaries, and mechanism timing
records. Saved figures are available in [outputs_paper_v2](outputs_paper_v2/)
and [outputs-v2-selected](outputs-v2-selected/).

Count error is normalized by the original population size. Proportion error
normalizes each mechanism's output by its own synthetic population size; these
are distinct metrics. The binary baseline's estimand is selected with
`RAW_BASELINE_ESTIMAND`. Horizon sweeps use normalized count error.

## Code overview

- [algorithms.py](algorithms.py): binary mechanisms and the sparse private synopsis.
- [categorical_algorithms.py](categorical_algorithms.py): categorical reductions and the direct categorical baseline.
- [data_loader.py](data_loader.py): dataset loading and generation.
- [main.py](main.py): experiment runner and error plots.
- [t_scaling.py](t_scaling.py): horizon sweeps.
- [metrics.py](metrics.py): error evaluation and experiment tracking.

## Reference

Mark Bun, Marco Gaboardi, Marcel Neunhoeffer, and Wanrong Zhang.
“Continual Release of Differentially Private Synthetic Data from Longitudinal
Data Collections.” *Proceedings of the ACM on Management of Data*, 2024.
