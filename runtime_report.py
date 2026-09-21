"""Regenerate runtime tables and horizon plots from saved execution tracking.

Usage: python runtime_report.py --input-root outputs --output-dir reports/runtime
No experiment code is imported or executed. See runtime_reporting.md for scope.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_labels import algorithm_label


MODES = ("ours", "categorical", "bun-raw", "bun_blackbox_categorical", "bun_direct_categorical")
ALIASES = {
    "Algorithm 1 (ours)": "ours",
    "Categorical continual mechanism": "categorical",
    "Bun et al. fixed-window mechanism": "bun-raw",
    "Bun et al. through binary reduction": "bun_blackbox_categorical",
    "Direct categorical extension of Bun et al.": "bun_direct_categorical",
    "bun": "bun-raw",
    "bun-debiased": "bun-raw",
    "bun-raw-proportion": "bun-raw",
    **{mode: mode for mode in MODES},
    **{algorithm_label(mode): mode for mode in MODES},
}
DATASETS = {
    "demo": "Artificial binary",
    "categorical_demo": "Artificial categorical",
    "sipp": "SIPP",
    "london_smartmeter_binary": "London binary",
    "london_smartmeter_categorical": "London categorical",
    "assistments_2009_2010_binary": "ASSISTments",
    "sec_insider_2025_binary": "SEC",
}
COLORS = dict(zip(MODES, ("tab:orange", "tab:orange", "tab:cyan", "tab:cyan", "#1f4e8c")))
SUMMARY_FIELDS = (
    "source_file", "experiment_kind", "dataset_mode", "n", "k", "T", "rho", "beta",
    "runtime_scope", "mode", "algorithm", "mean_seconds", "std_seconds",
    "min_seconds", "max_seconds", "timed_successful_executions", "failed_executions",
    "successful_executions_without_duration", "logged_executions", "expected_executions",
    "unlogged_executions",
)


def _bool(value: str) -> bool:
    if value.lower() in ("true", "1"):
        return True
    if value.lower() in ("false", "0"):
        return False
    raise ValueError(f"Invalid succeeded value: {value!r}")


def _duration(value: str) -> float | None:
    if not value or value.lower() in ("nan", "none"):
        return None
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid runtime_seconds: {value!r}")
    return number


def _mode(row: dict) -> str | None:
    for key in ("mechanism", "algorithm"):
        if row.get(key) in ALIASES:
            return ALIASES[row[key]]
    return None


def tracking_files(root: Path) -> list[Path]:
    """Current tracking files only; archived runs never enter current averages."""
    return sorted(
        path for path in root.rglob("*.csv")
        if "previous_runs" not in path.parts
        and (path.name == "mechanism_tracking.csv" or path.name.endswith("_t_scaling_tracking.csv"))
    )


def read_source(path: Path) -> tuple[list[dict], dict]:
    """Read one run, preserving its identity and checking duplicate executions."""
    payload = path.read_bytes()
    raw_rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    scaling = path.name.endswith("_t_scaling_tracking.csv")
    run_root = path.parent.parent
    dataset_root = run_root.parent if run_root.name.startswith("k=") else run_root
    if dataset_root.name == "multi_dataset":
        dataset_root = dataset_root.parent
    dataset = path.name.removesuffix("_t_scaling_tracking.csv") if scaling else dataset_root.name
    metadata_path = run_root / f"{dataset}_t_scaling_config.json"
    metadata = json.loads(metadata_path.read_text()) if scaling and metadata_path.is_file() else {}
    expected = None
    if metadata.get("T_SCALING_N_TRIALS") is not None:
        expected = int(metadata["T_SCALING_N_TRIALS"]) * int(metadata.get("dataset_count", 1))
    rows = []
    seen = {}
    skipped = set()
    duplicates = 0
    for row in raw_rows:
        mode = _mode(row)
        if mode is None:
            skipped.add(row.get("algorithm", "<unnamed>"))
            continue
        is_categorical = mode in ("categorical", "bun_blackbox_categorical", "bun_direct_categorical")
        record = {
            "source_file": str(path), "experiment_kind": "T_scaling" if scaling else "fixed",
            "dataset_mode": row.get("dataset_mode") or dataset,
            "n": int(row["n"]), "k": int(row.get("k") or row["k_config"]), "T": int(row["T"]),
            "rho": row.get("rho") or row.get("rho_per_mechanism_run") or metadata.get("RHO", ""),
            "beta": row.get("beta") or metadata.get("BETA", ""),
            "runtime_scope": row.get("runtime_scope") or (
                "mechanism_call" if scaling or is_categorical else "binary_release_loop"
            ),
            "mode": mode, "algorithm": algorithm_label(mode),
            "trial": int(row["trial"]), "dataset": int(row.get("dataset") or 0),
            "succeeded": _bool(row["succeeded"]), "runtime_seconds": _duration(row.get("runtime_seconds", "")),
            "error": row.get("error", ""), "expected_executions": expected,
        }
        identity = tuple(record[key] for key in (
            "dataset_mode", "n", "k", "T", "rho", "beta", "runtime_scope", "mode", "trial", "dataset",
        ))
        if identity in seen:
            if record != seen[identity]:
                raise ValueError(f"Conflicting duplicate mechanism execution in {path}: {identity}")
            duplicates += 1
            continue
        seen[identity] = record
        rows.append(record)
    horizons = metadata.get("T_SCALING_T_VALUES", [])
    source = {
        "source_file": str(path), "sha256": sha256(payload).hexdigest(),
        "config_file": str(metadata_path) if metadata else None,
        "config_sha256": sha256(metadata_path.read_bytes()).hexdigest() if metadata else None,
        "raw_rows": len(raw_rows), "included_executions": len(rows),
        "excluded_algorithms": sorted(skipped), "duplicate_estimator_views_removed": duplicates,
        "expected_horizons": horizons, "expected_executions_per_algorithm_and_horizon": expected,
        "missing_horizons": sorted(set(horizons) - {row["T"] for row in rows}),
        "expected_modes": sorted({
            ALIASES[mode] for modes in metadata.get("comparison_families", {}).values()
            for mode in modes if mode in ALIASES
        }),
    }
    return rows, source


def summarize(rows: list[dict], sources: list[dict]) -> list[dict]:
    keys = SUMMARY_FIELDS[:11]
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    # Known but unlogged T points/algorithms remain explicit missing observations.
    for source in sources:
        source_rows = [row for row in rows if row["source_file"] == source["source_file"]]
        if not source_rows or source_rows[0]["experiment_kind"] != "T_scaling":
            continue
        modes = source["expected_modes"] or sorted({row["mode"] for row in source_rows})
        templates = {tuple(row[key] for key in keys if key not in ("T", "mode", "algorithm")): row for row in source_rows}
        for template in templates.values():
            for horizon in source["expected_horizons"]:
                for mode in modes:
                    candidate = {**template, "T": int(horizon), "mode": mode, "algorithm": algorithm_label(mode)}
                    groups.setdefault(tuple(candidate[key] for key in keys), [])
    source_by_path = {source["source_file"]: source for source in sources}
    result = []
    for key, group in sorted(groups.items(), key=lambda item: str(item[0])):
        values = [row["runtime_seconds"] for row in group if row["succeeded"] and row["runtime_seconds"] is not None]
        expected = source_by_path[key[0]]["expected_executions_per_algorithm_and_horizon"]
        result.append({
            **dict(zip(keys, key)),
            "mean_seconds": statistics.mean(values) if values else None,
            "std_seconds": statistics.stdev(values) if len(values) > 1 else None,
            "min_seconds": min(values) if values else None, "max_seconds": max(values) if values else None,
            "timed_successful_executions": len(values),
            "failed_executions": sum(not row["succeeded"] for row in group),
            "successful_executions_without_duration": sum(row["succeeded"] and row["runtime_seconds"] is None for row in group),
            "logged_executions": len(group), "expected_executions": expected,
            "unlogged_executions": max(0, expected - len(group)) if expected is not None else None,
        })
    return result


def _write_csv(path: Path, rows: list[dict], fields) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_fixed_table(summary: list[dict], output: Path) -> list[str]:
    fixed = defaultdict(dict)
    for row in summary:
        if row["experiment_kind"] == "fixed":
            identity = tuple(row[key] for key in (
                "source_file", "dataset_mode", "n", "k", "T", "rho", "beta", "runtime_scope",
            ))
            fixed[identity][row["mode"]] = row
    fields = ("dataset", "n", "T", "k", "rho", "beta", "runtime_scope", *(algorithm_label(mode) for mode in MODES), "source_file")
    table = []
    lines = ["| Dataset (n, T, k) | " + " | ".join(algorithm_label(mode) for mode in MODES) + " |", "|---|" + "---:|" * len(MODES)]
    for identity, algorithms in sorted(fixed.items(), key=lambda item: str(item[0])):
        source = identity[0]
        example = next(iter(algorithms.values()))
        dataset = DATASETS.get(example["dataset_mode"], example["dataset_mode"])
        row = {"dataset": dataset, **{key: example[key] for key in ("n", "T", "k", "rho", "beta", "runtime_scope")}, "source_file": source}
        cells = []
        for mode in MODES:
            item = algorithms.get(mode)
            mean = item["mean_seconds"] if item else None
            row[algorithm_label(mode)] = mean
            if mean is None:
                cells.append("—")
            else:
                deviation = f" ± {item['std_seconds']:.4g}" if item["std_seconds"] is not None else ""
                cells.append(f"{mean:.4g}{deviation} ({item['timed_successful_executions']})")
        table.append(row)
        lines.append(f"| {dataset} ({example['n']}, {example['T']}, {example['k']}) | " + " | ".join(cells) + " |")
    _write_csv(output / "fixed_runtime_table.csv", table, fields)
    return lines


def plot_horizons(summary: list[dict], output: Path) -> list[str]:
    groups = defaultdict(list)
    for row in summary:
        if row["experiment_kind"] == "T_scaling":
            key = tuple(row[field] for field in ("source_file", "dataset_mode", "n", "k", "rho", "beta", "runtime_scope"))
            groups[key].append(row)
    names = []
    for key, rows in groups.items():
        source, dataset, n, k, rho, beta, scope = key
        figure, axis = plt.subplots(figsize=(7.2, 4.4))
        counts = []
        for mode in MODES:
            series = sorted((row for row in rows if row["mode"] == mode), key=lambda row: row["T"])
            if not series:
                continue
            means = [row["mean_seconds"] if row["mean_seconds"] is not None else math.nan for row in series]
            stds = [row["std_seconds"] if row["std_seconds"] is not None else 0.0 for row in series]
            axis.errorbar([row["T"] for row in series], means, yerr=stds, marker="o", markersize=4, capsize=2,
                          label=algorithm_label(mode), color=COLORS[mode])
            counts.extend(row["timed_successful_executions"] for row in series)
        axis.set(xlabel="Horizon T", ylabel="Mean duration per execution (seconds)", ylim=(0, None),
                 title=f"{DATASETS.get(dataset, dataset)}: n={n:,}, k={k}\nρ={rho}, β={beta}")
        axis.grid(alpha=0.2)
        axis.legend()
        figure.text(0.5, 0.015, f"Mean ± sample SD; successful executions per point: {min(counts)}–{max(counts)}",
                    ha="center", fontsize=8)
        figure.tight_layout(rect=(0, 0.035, 1, 1))
        tag = sha256(str(key).encode()).hexdigest()[:8]
        stem = f"{dataset}_n{n}_k{k}_{tag}_runtime_vs_T"
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{stem}.{suffix}", dpi=160)
        plt.close(figure)
        names.append(stem + ".png")
    return names


def generate_report(input_root: Path, output: Path) -> dict:
    files = tracking_files(input_root)
    if not files:
        raise ValueError(f"No current execution tracking CSV files found under {input_root}")
    rows, sources = [], []
    for path in files:
        source_rows, provenance = read_source(path)
        rows.extend(source_rows)
        sources.append(provenance)
    if not rows:
        raise ValueError("No tracking rows for the five comparison algorithms")
    summary = summarize(rows, sources)
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runtime_summary.csv", summary, SUMMARY_FIELDS)
    _write_csv(output / "runtime_executions.csv", rows, tuple(rows[0]))
    table = write_fixed_table(summary, output)
    plots = plot_horizons(summary, output)
    provenance = {
        "input_root": str(input_root), "sources": sources,
        "aggregation": "Arithmetic mean and sample standard deviation of timed, successful mechanism executions; each dataset/trial execution has equal weight.",
        "plots": plots,
    }
    (output / "sources.json").write_text(json.dumps(provenance, indent=2) + "\n")
    lines = [
        "# Runtime comparison from saved execution logs", "",
        "Durations are seconds per mechanism execution. Cells show mean ± sample standard deviation, with the number of timed successful executions in parentheses. A dash means no timed result is available. Error evaluation, plotting, and dataset loading are outside these timers.", "",
        "Fixed binary runs measure the internal release loop (BGNZ-Bin excludes marginal aggregation). Fixed categorical runs and all T-scaling runs measure the mechanism call; BGNZ-Red includes binary reduction, materialization, and decoding. These scopes are kept separate. Existing logs do not record hardware or system load, so these are observed implementation runtimes, not a controlled hardware benchmark.", "",
        "Only the five named algorithms are included. Each BGNZ-Bin mechanism execution is counted once even when it supplies multiple error estimators. Archived previous_runs directories are excluded. Each plot uses one source run and holds dataset, n, k, rho, and beta fixed while varying horizon T; axes are linear.", "",
        "Means use available successful executions independently for each algorithm. Failures, successes lacking durations, and known unlogged executions are counted separately in runtime_summary.csv; they are never treated as zero duration. Missing configured horizons appear as gaps. Multi-dataset runs give each mechanism invocation equal weight. Fixed runs lack requested trial metadata, so their unlogged execution counts are unknown.", "",
        "## Fixed configurations", "", *table, "",
        "The wide CSV contains the unrounded means. runtime_summary.csv contains SD, counts, parameters, and source paths; runtime_executions.csv retains per-execution observations. sources.json records input/configuration SHA-256 hashes and excluded algorithms.", "",
        "## Duration versus horizon", "", *[f"- [{name}]({name}) (also available as PDF)" for name in plots], "",
    ]
    (output / "README.md").write_text("\n".join(lines))
    return {"source_files": len(files), "included_executions": len(rows), "plots": len(plots), "output_dir": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/runtime"))
    args = parser.parse_args()
    print(json.dumps(generate_report(args.input_root, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
