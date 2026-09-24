"""Build the four-column binary proportion-error ratio table from v2 runs.

Run with --replay-missing to recover missing BGNZ proportion errors. Replays
must reproduce every saved per-trial count error and synthetic population.
No mechanism is rerun without that option, and existing checkpoints are kept.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
from statistics import mean

import numpy as np

import proportion_error_tables as source
from proportion_table_report import collect, format_number

ROOT = source.ROOT
METRICS = ("linf_k", "linf_half_k", "linf_all", "l1_k")
PROFILES = {
    "assistments-t548": ("ASSISTments", "assistments_2009_2010_binary", 100, 4, 548),
    "demo-k16": ("Artificial binary", "demo", 10000, 16, 500),
    "demo-k8": ("Artificial binary", "demo", 10000, 8, 500),
    "demo-k4": ("Artificial binary", "demo", 10000, 4, 500),
    "demo-persistent-k4-n10000": ("Skewed artificial", "demo", 10000, 4, 500),
    "london-binary-k16": ("London", "london_smartmeter_binary", 200, 16, 500),
    "london-binary-k8": ("London", "london_smartmeter_binary", 946, 8, 500),
    "london-binary-k4": ("London", "london_smartmeter_binary", 200, 4, 500),
    "sec": ("SEC", "sec_insider_2025_binary", 200, 4, 50),
    "sipp": ("SIPP", "sipp", 24038, 4, 12),
    "assistments-t12": ("ASSISTments", "assistments_2009_2010_binary", 2755, 4, 12),
}
# Existing checkpoints predate main.py's plot-formatting edits. Use the exact
# historical blob only after verifying that its seed-generating code is equal.
LEGACY_MAIN_BLOB = "5f882b70331048e255c198c7672f818daca9f4d6"


def fixed_run_info(identifier):
    """Distinguish generator variants sharing n,k,T without changing old fingerprints."""
    label, dataset, n, k, horizon = PROFILES[identifier]
    directory = ("uniform-k=4_T=500_n=10000" if identifier == "demo-k4"
                 else f"k={k}_T={horizon}_n={n}")
    base = ROOT / "outputs_paper_v2" / dataset / directory
    paths = [base / "csv" / name for name in
             ("error_by_length_trials.csv", "error_l1_by_length_trials.csv", "mechanism_tracking.csv")]
    expected = {}
    required = {(trial, ell) for trial in range(50) for ell in range(1, k + 1)}
    for path, field in zip(paths[:2], ("max_time_max_string_error", "max_time_l1_error")):
        rows = source.read_csv(path)
        for mode in ("ours", "bun-raw"):
            selected = [row for row in rows if row["mode"] == mode]
            if len(selected) != 50*k or {(int(r['trial']), int(r['ell'])) for r in selected} != required:
                raise ValueError(f"{identifier}/{mode}: need 50 trials and all lengths")
            for row in selected:
                if (int(row['n']), int(row['k_config']), int(row['T'])) != (n, k, horizon):
                    raise ValueError("Source configuration differs")
                if row['multi_dataset_mode'] != 'False' or int(row['datasets_averaged']) != 1:
                    raise ValueError("Need a single fixed input dataset")
                if (float(row['rho']), float(row['beta'])) != (.05, .05):
                    raise ValueError("Source privacy settings differ")
                value = float(row[field])
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid count error")
                expected[mode, int(row['trial']), int(row['ell']), field] = value
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    # Preserve the original checkpoint provenance convention. The aggregation
    # code independently validates count errors and populations for every trial.
    for name in ("algorithms.py", "categorical_algorithms.py", "proportion_error_tables.py", "main.py"):
        digest.update((ROOT / name).read_bytes())
    return dict(id=identifier, label=label, dataset=dataset, n=n, k=k, T=horizon,
                categorical=False, modes=["ours", "bun-raw"], base=base,
                expected=expected, tracking=source.read_csv(paths[2]), fingerprint=digest.hexdigest())


def verify_seed_functions(historical, current):
    names = {"mechanism_seed_grid", "_mechanism_seed_grid_from_root"}
    def functions(text):
        return {node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(text).body
                if isinstance(node, ast.FunctionDef) and node.name in names}
    old, new = functions(historical), functions(current)
    if old.keys() != names or old != new:
        raise ValueError("Historical and current mechanism seeds differ")


def compatible_info(identifier):
    info = fixed_run_info(identifier)
    fingerprints = set()
    for trial in range(50):
        path = source.checkpoint_path(info, "bun-raw", trial)
        if path.exists():
            fingerprints.add(json.loads(path.read_text())["fingerprint"])
    if not fingerprints or fingerprints == {info["fingerprint"]}:
        info["fingerprint_basis"] = "current source files"
        return info
    historical = subprocess.check_output(
        ["git", "show", LEGACY_MAIN_BLOB], cwd=ROOT
    )
    verify_seed_functions(historical, (ROOT / "main.py").read_bytes())
    digest = hashlib.sha256()
    for name in ("error_by_length_trials.csv", "error_l1_by_length_trials.csv",
                 "mechanism_tracking.csv"):
        digest.update((info["base"] / "csv" / name).read_bytes())
    for name in ("algorithms.py", "categorical_algorithms.py", "proportion_error_tables.py"):
        digest.update((ROOT / name).read_bytes())
    digest.update(historical)
    if fingerprints != {digest.hexdigest()}:
        raise ValueError(f"{identifier}: checkpoints do not match the v2 sources/code")
    info["fingerprint"] = digest.hexdigest()
    info["fingerprint_basis"] = f"verified historical main.py {LEGACY_MAIN_BLOB}"
    return info


def count_means(info, mode):
    result = {}
    for metric in METRICS:
        field = "max_time_l1_error" if metric == "l1_k" else "max_time_max_string_error"
        lengths = (range(1, info["k"] + 1) if metric == "linf_all" else
                   [info["k"] // 2 if metric == "linf_half_k" else info["k"]])
        result[metric] = mean(max(info["expected"][mode, trial, ell, field]
                                  for ell in lengths) for trial in range(50))
    return result


def population_record(info, trial, algorithm):
    records = [row for row in info["tracking"]
               if int(row["trial"]) == trial and row["algorithm"] == algorithm]
    if len(records) != 1 or records[0]["succeeded"] != "True":
        raise ValueError("Missing or duplicate population record")
    return int(records[0]["population_size"])


def proportion_means(info):
    # This validates dimensions, trial counts, all lengths, privacy parameters,
    # mathematical bounds, and both saved count-error diagnostics at each length.
    results, completed = collect(info)
    if completed != {"ours": 50, "bun-raw": 50}:
        raise ValueError(f"{info['id']}: incomplete proportion results; use --replay-missing")
    baseline_rows = []
    checkpoint_digest = hashlib.sha256()
    dataset_hashes = set()
    for trial in range(50):
        if population_record(info, trial, "Algorithm 1 (ours)") != info["n"]:
            raise ValueError("Ours does not preserve n in this trial")
        n_prime = population_record(info, trial, "Bun et al. fixed-window mechanism")
        saved = source.read_checkpoint(info, "bun-raw", trial)
        if saved["seed"] != 2025:
            raise ValueError("Unexpected mechanism seed")
        if any(row["n_prime"] != n_prime for row in saved["rows"]):
            raise ValueError("Checkpoint synthetic population differs from original run")
        dataset_hashes.add(saved["dataset_sha256"])
        baseline_rows.extend(saved["rows"])
        checkpoint_digest.update(source.checkpoint_path(info, "bun-raw", trial).read_bytes())
    if len(dataset_hashes) != 1:
        raise ValueError("Trials must use one fixed input dataset")
    snapshot = info["base"] / "datasets/dataset_1.csv"
    if snapshot.exists():
        data = np.loadtxt(snapshot, delimiter=",", skiprows=1, dtype=np.int64)
        data_hash = hashlib.sha256(np.asarray(data, dtype="<i8").tobytes()).hexdigest()
        if data.shape != (info["n"], info["T"]) or dataset_hashes != {data_hash}:
            raise ValueError("Checkpoint input differs from saved original dataset")
        if info["id"] == "demo-persistent-k4-n10000":
            from data_loader import generate_demo_data
            expected = generate_demo_data(info["n"], info["T"], 2025, .8, .08, .98)
            if not np.array_equal(data, expected):
                raise ValueError("Skewed input does not match the stated persistent generator")
    results["ours"]["linf_half_k"] = count_means(info, "ours")["linf_half_k"]
    results["bun-raw"]["linf_half_k"] = mean(
        row["max_time_max_string_error"] for row in baseline_rows if row["ell"] == info["k"] // 2
    )
    info["dataset_sha256"] = dataset_hashes.pop()
    info["checkpoint_sha256"] = checkpoint_digest.hexdigest()
    # Export recoverable per-trial metrics, including ell=k/2, beside checkpoints.
    path = source.OUTPUT / info["id"] / "bun-raw_proportion_trials.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(baseline_rows[0]))
        writer.writeheader()
        writer.writerows(baseline_rows)
    return results


INTRO = r"""\paragraph{Proportion errors.}
For each mechanism and trial $r$, let $n'_r$ be its actual synthetic population size, including padding. Define
\begin{align*}
\widetilde E_{r,\infty}^t(\ell)
&=\max_{s:|s|=\ell}\left|\frac{p_{r,s}^t}{n'_r}-\frac{C_s^t}{n}\right|,\\
\widetilde E_{r,1}^t(\ell)
&=\sum_{s:|s|=\ell}\left|\frac{p_{r,s}^t}{n'_r}-\frac{C_s^t}{n}\right|.
\end{align*}
For \oursbin, $n'_r=n$. For \bgnzbin, we use the actual population in each trial without subtracting padding.
\Cref{tab:proportions-binary-ratios} uses the same aggregations as \Cref{tab:experiments-binary-ratios}, with these proportion errors.
Ratios divide the unrounded mean errors; values below $1$ favor \oursbin. Skewed artificial denotes a binary Markov dataset with initial probability $\Pr(x_i^1=1)=0.8$ and transitions $\Pr(x_i^t=1\mid x_i^{t-1}=0)=0.08$ and $\Pr(x_i^t=1\mid x_i^{t-1}=1)=0.98$.

"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-missing", action="store_true")
    args = parser.parse_args()
    infos = [compatible_info(identifier) for identifier in PROFILES]
    rows, audit = [], []
    for info in infos:
        if args.replay_missing:
            source.replay(info)
        results = proportion_means(info)
        cells = [info["label"], str(info["n"]), str(info["k"]), str(info["T"])]
        for metric in METRICS:
            ours, baseline = results["ours"][metric], results["bun-raw"][metric]
            if not math.isfinite(baseline) or baseline <= 0:
                raise ValueError("Cannot report a finite ratio with this baseline error")
            ratio = ours / baseline
            cells.append(format_number(ratio))
            audit.append(dict(
                run_id=info["id"], dataset=info["label"], n=info["n"], k=info["k"], T=info["T"],
                metric=metric, trials=50, ours=ours, bgnz=baseline, ratio=ratio,
                v2_source=str(info["base"].relative_to(ROOT)),
                checkpoints=str((source.OUTPUT / info["id"] / "bun-raw").relative_to(ROOT)),
                fingerprint=info["fingerprint"], fingerprint_basis=info["fingerprint_basis"],
                dataset_sha256=info["dataset_sha256"], checkpoint_sha256=info["checkpoint_sha256"],
            ))
        rows.append(" & ".join(cells) + r" \\")
        print(f"{info['id']}: 50 trials verified; ratios " + ", ".join(cells[4:]), flush=True)
    # Preserve the exact column format of the current count-error ratio table.
    template = (ROOT / "experiments_binary_ratios_condensed.tex").read_text()
    start, end = template.index("\\midrule") + len("\\midrule"), template.index("\\bottomrule")
    table = template[:start] + "\n" + "\n".join(rows) + "\n" + template[end:]
    table = table.replace("ratios of the normalized errors", "ratios of the proportion errors")
    table = table.replace("% Binary: condensed ratios for length k and all lengths",
                          "% Binary: condensed proportion-error ratios")
    table = table.replace("tab:experiments-binary-ratios", "tab:proportions-binary-ratios")
    destination = ROOT / "experiments_binary_proportion_ratios_condensed.tex"
    destination.write_text(INTRO + table)
    with (ROOT / "experiments_binary_proportion_sources.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    print(f"Wrote {destination.name}", flush=True)


if __name__ == "__main__":
    main()
