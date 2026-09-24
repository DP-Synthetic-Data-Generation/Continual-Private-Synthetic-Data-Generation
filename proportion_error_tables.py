"""Build separate proportion-error tables; optionally replay baseline trials.

Run without arguments to refresh tables from available results. --run ID
replays only BGNZ for one configuration, checks its original count errors
against the saved v2 run, and checkpoints the additional metrics per trial.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs_paper_v2" / "proportion_error_tables"
METRICS = ("linf_k", "linf_all", "l1_k")
# Configurations in the user's latest paper attachment (dec2e644...).
PROFILES = {
    "assistments-t548": ("ASSISTments", "assistments_2009_2010_binary", 100, 4, 548),
    "demo-k16": ("Artificial binary", "demo", 10000, 16, 500),
    "london-binary-k16": ("London", "london_smartmeter_binary", 200, 16, 500),
    "london-binary-k8": ("London", "london_smartmeter_binary", 946, 8, 500),
    "sec": ("SEC", "sec_insider_2025_binary", 200, 4, 50),
    "sipp": ("SIPP", "sipp", 24038, 4, 12),
    "assistments-t12": ("ASSISTments", "assistments_2009_2010_binary", 2755, 4, 12),
    "categorical-demo": ("Artificial categorical", "categorical_demo", 2000, 4, 500),
    "london-categorical": ("London", "london_smartmeter_categorical", 200, 4, 500),
}


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def source_info(identifier):
    label, dataset, n, k, horizon = PROFILES[identifier]
    base = ROOT / "outputs_paper_v2" / dataset / f"k={k}_T={horizon}_n={n}"
    categorical = dataset in {"categorical_demo", "london_smartmeter_categorical"}
    modes = (["categorical", "bun_blackbox_categorical", "bun_direct_categorical"]
             if categorical else ["ours", "bun-raw"])
    inf_path = base / "csv/error_by_length_trials.csv"
    l1_path = base / "csv/error_l1_by_length_trials.csv"
    tracking_path = base / "csv/mechanism_tracking.csv"
    rows, l1 = read_csv(inf_path), read_csv(l1_path)
    expected = {}
    for mode in modes:
        selected = [r for r in rows if r["mode"] == mode]
        keys = {(int(r["trial"]), int(r["ell"])) for r in selected}
        if len(selected) != 50 * k or keys != {(r, ell) for r in range(50) for ell in range(1, k + 1)}:
            raise ValueError(f"{identifier}/{mode}: need all lengths and 50 distinct trials")
        selected_l1 = [r for r in l1 if r["mode"] == mode]
        if len(selected_l1) != len(selected) or {(int(r['trial']), int(r['ell'])) for r in selected_l1} != keys:
            raise ValueError(f"{identifier}/{mode}: incomplete L1 results")
        for records, field in [(selected, "max_time_max_string_error"), (selected_l1, "max_time_l1_error")]:
            for r in records:
                if (int(r["n"]), int(r["k_config"]), int(r["T"])) != (n, k, horizon):
                    raise ValueError("Source dimensions do not match the table")
                if r["multi_dataset_mode"] != "False" or int(r["datasets_averaged"]) != 1:
                    raise ValueError("Only single-dataset fixed runs are supported")
                if float(r["rho"]) != .05 or float(r["beta"]) != .05:
                    raise ValueError("Source privacy parameters changed")
                expected[mode, int(r["trial"]), int(r["ell"]), field] = float(r[field])
    digest = hashlib.sha256()
    for path in [inf_path, l1_path, tracking_path]:
        digest.update(path.read_bytes())
    for filename in ["algorithms.py", "categorical_algorithms.py", "proportion_error_tables.py", "main.py"]:
        digest.update((ROOT / filename).read_bytes())
    return dict(id=identifier, label=label, dataset=dataset, n=n, k=k, T=horizon,
                categorical=categorical, modes=modes, base=base, expected=expected,
                tracking=read_csv(tracking_path), fingerprint=digest.hexdigest())


def measure_histograms(estimated, truth, n, n_prime, k):
    """Both normalizations, reducing patterns before time for the L1 metric."""
    if n <= 0 or n_prime <= 0:
        raise ValueError("Population sizes must be positive")
    values = []
    for ell in range(1, k + 1):
        p, c = np.asarray(estimated[ell][k - 1:]), np.asarray(truth[ell][k - 1:])
        if p.shape != c.shape or p.ndim != 2 or not len(p):
            raise ValueError("Histogram shapes must match over common release times")
        if np.any(p < 0) or np.any(c < 0) or not np.all(p.sum(axis=1) == n_prime) or not np.all(c.sum(axis=1) == n):
            raise ValueError("Histograms must be nonnegative and sum to their populations")
        absolute = np.abs(p.astype(float) / n_prime - c / n)
        row = dict(ell=ell, max_time_max_string_error=float(absolute.max()),
                   max_time_l1_error=float(absolute.sum(axis=1).max()))
        if row["max_time_max_string_error"] > 1 + 1e-12 or row["max_time_l1_error"] > 2 + 1e-12:
            raise AssertionError("Proportion error exceeds its mathematical bounds")
        del absolute
        original = np.abs((p.astype(float) - c) / n)
        row.update(count_linf=float(original.max()), count_l1=float(original.sum(axis=1).max()))
        values.append(row)
    return values


def aggregate(length_rows, k):
    groups = {}
    for row in length_rows:
        groups.setdefault(int(row["trial"]), []).append(row)
    if set(groups) != set(range(50)):
        return None
    for rows in groups.values():
        if len(rows) != k or {int(r['ell']) for r in rows} != set(range(1, k + 1)):
            raise ValueError("Incomplete or duplicated lengths in a completed trial")
    end = [next(r for r in rows if int(r["ell"]) == k) for rows in groups.values()]
    return dict(linf_k=float(np.mean([r["max_time_max_string_error"] for r in end])),
                linf_all=float(np.mean([max(r["max_time_max_string_error"] for r in rows) for rows in groups.values()])),
                l1_k=float(np.mean([r["max_time_l1_error"] for r in end])))


def checkpoint_path(info, mode, trial):
    return OUTPUT / info["id"] / mode / f"trial_{trial:02d}.json"


def read_checkpoint(info, mode, trial):
    path = checkpoint_path(info, mode, trial)
    if not path.exists():
        return None
    saved = json.loads(path.read_text())
    if saved["fingerprint"] != info["fingerprint"]:
        raise ValueError(f"Stale checkpoint: {path}; source results or code changed")
    return saved


def replay(info):
    import config
    from algorithms import run_algorithm_2, suffix_histograms, bun_blackbox_categorical
    from categorical_algorithms import categorical_suffix_histograms, run_bun_direct_categorical
    from data_loader import configured_dataset_loader, load_with_dataset_loader
    from main import mechanism_seed_grid

    remaining = [(mode, r) for mode in info["modes"][1:] for r in range(50)
                 if read_checkpoint(info, mode, r) is None]
    if not remaining:
        return
    snapshot = info["base"] / "datasets/dataset_1.csv"
    if snapshot.exists():
        data = np.loadtxt(snapshot, delimiter=",", skiprows=1, dtype=np.int64)
    else:
        settings = SimpleNamespace(**vars(config))
        settings.DATASET_MODE = info["dataset"]
        settings.DATASET_LOADER = None
        settings.ASSISTMENTS_ORIGINAL_ONLY = True
        settings.LONDON_SMARTMETER_CATEGORICAL_ALPHABET_SIZE = 4
        data = load_with_dataset_loader(configured_dataset_loader(settings), seed=2025,
                                        horizon=info["T"], max_users=info["n"])
    if data.shape != (info["n"], info["T"]):
        raise ValueError(f"Unexpected data shape: {data.shape}")
    data_hash = hashlib.sha256(np.asarray(data, dtype='<i8').tobytes()).hexdigest()
    k, n = info["k"], info["n"]
    alphabet = (0, 1, 2, 3)
    truth = (categorical_suffix_histograms(data, alphabet, k) if info["categorical"]
             else suffix_histograms(data, k))
    seeds = mechanism_seed_grid(2025, 50, 1)[0]
    for mode, trial in remaining:
        index = 2 if mode == "bun_direct_categorical" else 1
        # Read padding and released population from the actual original run.
        records = [r for r in info["tracking"] if int(r["trial"]) == trial and
                   (r["mechanism"] == mode if info["categorical"] else r["algorithm"] == "Bun et al. fixed-window mechanism")]
        if len(records) != 1 or records[0]["succeeded"] != "True":
            raise ValueError("Missing baseline execution in source tracking CSV")
        pad = int(records[0]["padding_per_bin"])
        rng = np.random.default_rng(seeds[trial][index])
        if mode == "bun-raw":
            release = run_algorithm_2(data, k, .05, pad, rng, true_counts=truth)
            counts = release["counts"]
        else:
            release = (bun_blackbox_categorical(data, alphabet, k, .05, pad, rng)
                       if mode == "bun_blackbox_categorical" else
                       run_bun_direct_categorical(data, alphabet, k, .05, pad, rng, true_counts=truth))
            counts = categorical_suffix_histograms(release["synthetic_data"], alphabet, k)
        n_prime = int(release["population_size"])
        if n_prime != int(records[0]["population_size"]):
            raise ValueError(f"{mode} trial {trial}: replay population differs from original")
        rows = measure_histograms(counts, truth, n, n_prime, k)
        for row in rows:
            for new, old in [("count_linf", "max_time_max_string_error"), ("count_l1", "max_time_l1_error")]:
                expected = info["expected"][mode, trial, row["ell"], old]
                if not np.isclose(row[new], expected, rtol=1e-10, atol=1e-12):
                    raise ValueError(f"{mode} trial {trial}: count-error replay mismatch; no result saved")
            row.update(trial=trial, mode=mode, n=n, n_prime=n_prime, k=k, T=info["T"],
                       estimator="synthetic_count / n_prime - true_count / n")
        destination = checkpoint_path(info, mode, trial)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temp = destination.with_suffix('.json.tmp')
        temp.write_text(json.dumps(dict(fingerprint=info["fingerprint"], dataset_sha256=data_hash,
                                      seed=2025, rho=.05, beta=.05, rows=rows), indent=2) + '\n')
        temp.replace(destination)
        del counts, release
        print(f"{info['id']}: {mode} trial {trial + 1}/50 verified and saved", flush=True)


def collect(info):
    result = {}
    rows = []
    ours = info["modes"][0]
    for trial in range(50):
        for ell in range(1, info['k'] + 1):
            rows.append(dict(trial=trial, ell=ell,
                             max_time_max_string_error=info['expected'][ours, trial, ell, 'max_time_max_string_error'],
                             max_time_l1_error=info['expected'][ours, trial, ell, 'max_time_l1_error']))
    result[ours] = aggregate(rows, info['k'])
    for mode in info['modes'][1:]:
        rows = []
        for trial in range(50):
            saved = read_checkpoint(info, mode, trial)
            if saved:
                rows.extend(saved['rows'])
        result[mode] = aggregate(rows, info['k'])
        if rows:
            path = OUTPUT / info['id'] / f'{mode}_proportion_trials.csv'
            with path.open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return result


def write_tables():
    infos = [source_info(identifier) for identifier in PROFILES]
    results = {info['id']: collect(info) for info in infos}
    text = [r'\paragraph{Proportion errors.}',
            r'For each mechanism and trial $r$, let $n^{\prime}_r$ be its actual synthetic population size, including padding. Define $\widetilde E_{r,\infty}^t(\ell)=\max_{s:|s|=\ell}|p_{r,s}^t/n^{\prime}_r-C_s^t/n|$ and $\widetilde E_{r,1}^t(\ell)=\sum_{s:|s|=\ell}|p_{r,s}^t/n^{\prime}_r-C_s^t/n|$. Each entry averages the indicated maximum over $R=50$ trials. The denominator $n$ is the original population size; $n^{\prime}_r$ is determined separately for each mechanism and trial. Missing values are marked by \nb{}. Improvement is $100(B-O)/B$, using the smallest applicable baseline mean and unrounded values.', '']
    descriptions = {
        'linf_k': r'proportion $\ell_\infty$ error for length-$k$ patterns, $\frac1R\sum_{r=1}^R\max_{k\le t\le T}\widetilde E_{r,\infty}^t(k)$',
        'linf_all': r'proportion $\ell_\infty$ error over all lengths, $\frac1R\sum_{r=1}^R\max_{1\le\ell\le k}\max_{k\le t\le T}\widetilde E_{r,\infty}^t(\ell)$',
        'l1_k': r'proportion $\ell_1$ error for length-$k$ patterns, $\frac1R\sum_{r=1}^R\max_{k\le t\le T}\widetilde E_{r,1}^t(k)$',
    }
    for metric in METRICS:
        for cat in [False, True]:
            kind = 'categorical' if cat else 'binary'
            text += [r'\begin{table*}[tbp]', r'\centering\small',
                     r'\begin{tabular}{@{}l' + 'r' * (7 if cat else 6) + r'@{}}', r'\toprule',
                     r'Dataset & $n$ & $k$ & $T$ & ' + (r'\ourscat & \bgnzred & \bgnzdir' if cat else r'\oursbin & \bgnzbin') + r' & Improvement (\%) \\', r'\midrule']
            for info in infos:
                if info['categorical'] != cat:
                    continue
                values = [results[info['id']][m] for m in info['modes']]
                shown = [r'\nb{}' if v is None else f'{v[metric]:.5g}' for v in values]
                improvement = r'\nb{}'
                if all(v is not None for v in values):
                    best = min(v[metric] for v in values[1:])
                    improvement = f'{100*(best-values[0][metric])/best:.2f}' if best else r'---'
                text.append(' & '.join([info['label'], str(info['n']), str(info['k']), str(info['T']), *shown, improvement]) + r' \\')
            text += [r'\bottomrule', r'\end{tabular}',
                     r'\caption{' + kind.capitalize() + ' datasets: ' + descriptions[metric] + '. Lower is better.}',
                     r'\label{tab:proportions-' + kind + '-' + metric.replace('_', '-') + '}', r'\end{table*}', '']
    (ROOT / 'experiments_proportion_tables.tex').write_text('\n'.join(text))
    notes = ['# Proportion-table sources', '',
             'Rows match the latest supplied section (attachment dec2e644...), including London k=8, but excluding demo k=8 as in that attachment. All values use 50 trials and maximum over time inside each trial. The existing count-error tables are untouched.', '',
             'Ours values are reused from v2 because n_prime=n. Baseline values are included only after all 50 deterministic replays match the original population and both count-error metrics at every pattern length. Percentages use unrounded means. Missing baselines and improvements remain `\\nb{}`.', '',
             '| Run ID | v2 source directory | Completed baseline modes |', '|---|---|---|']
    for info in infos:
        completed = [m for m in info['modes'][1:] if results[info['id']][m] is not None]
        notes.append(f"| `{info['id']}` | [{info['base'].relative_to(ROOT)}]({info['base'].relative_to(ROOT)}) | {', '.join(completed) or 'Pending'} |")
    notes += ['', 'Per-trial checkpoints and CSVs are saved under `outputs_paper_v2/proportion_error_tables/`. Each exported row records the actual original and synthetic population sizes, both proportion metrics, and the reproduced count metrics. The existing v2 raw-count output directories are read only.']
    (ROOT / 'experiments_proportion_sources.md').write_text('\n'.join(notes) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', choices=PROFILES, default=[])
    parser.add_argument('--run-all', action='store_true')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.list:
        for key, (_, _, n, k, horizon) in PROFILES.items():
            print(f'{key}: n={n}, k={k}, T={horizon}, R=50')
        return
    try:
        for identifier in (PROFILES if args.run_all else args.run):
            replay(source_info(identifier))
    finally:
        write_tables()
    print('Updated experiments_proportion_tables.tex and experiments_proportion_sources.md')


if __name__ == '__main__':
    main()
