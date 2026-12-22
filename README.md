# Continual Differentially Private Synthetic Data

Experiments on continual release of differentially private synthetic data for longitudinal binary and categorical datasets. The repository compares our mechanisms against the mechanism of [Bun, Gaboardi, Neunhoeffer, and Zhang (2024)](https://dl.acm.org/doi/pdf/10.1145/3651595).

## Installation and Start

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

```

Configure the run in [config.py](config.py), then run:

```bash
python main.py

```

Results are saved under `OUTPUT_ROOT`, grouped by dataset and experiment parameters.

## Config Parameters

1. **`DATASET_MODE`** — Chooses the dataset or synthetic generator (for example, `london_smartmeter_binary`, `demo`, or `categorical_demo`) and sets the output folder name.
2. **`HORIZON`** — Sets the number of timesteps.
3. **`K`** — Sets the time window length.
4. **`RHO`** — Sets the total zCDP privacy budget.
5. **`N_TRIALS`** — Sets how many independent runs are averaged.



## Datasets

Supports artificial binary and categorical generators alongside external datasets ([London smart-meter data](https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d), [ASSISTments](https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010), [SEC insider transactions](https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets), and [SIPP](https://www.census.gov/programs-surveys/sipp.html)).
