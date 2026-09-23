"""Independent horizon sweep with full-window, population-normalized error.

This module takes an explicit settings object and never changes global config.
Each (n, k, T) point is a fresh privacy-calibrated mechanism experiment.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import matplotlib.pyplot as plt
from plot_style import save_figure
import numpy as np
import pandas as pd

from algorithms import (
    bun_blackbox_categorical,
    run_algorithm_1,
    run_algorithm_2,
    run_our_private_synopsis,
    suffix_histograms,
)
from categorical_algorithms import (
    categorical_suffix_histograms,
    run_bun_direct_categorical,
    run_categorical_algorithm,
)
from data_loader import (
    CATEGORICAL_DATA_KIND,
    configured_dataset_loader,
    load_with_dataset_loader,
    normalize_dataset_identifier,
    resolve_categorical_alphabet,
)
from output_paths import family_directory, grid_label, run_directory
from plot_labels import algorithm_label
from metrics import (
    categorical_padding_per_bin,
    evaluate_categorical_error_metrics,
    evaluate_error_metrics,
    padding_per_bin,
    tracking_record,
)

PRIVATE_OPTIONS = {
    "bun_et_al_debiased": "bun-debiased",
    "algorithm_1_ours": "ours",
    "our_private_synopsis": "our-private-synopsis",
}
SYNTHETIC_OPTIONS = {
    "bun_et_al_padding_included": "bun-raw",
    "bun_et_al_debiased": "bun-debiased",
    "algorithm_1_ours": "ours",
}
CATEGORICAL_MODES = (
    "categorical", "bun_blackbox_categorical", "bun_direct_categorical"
)
LABELS = {
    "ours": "Algorithm 1 (ours)",
    "our-private-synopsis": "Sparse private synopsis (ours)",
    "bun-raw": "Bun fixed-window private synthetic dataset (padding included)",
    "bun-debiased": "Bun fixed-window private synopsis (potentially negative)",
    "categorical": "Categorical continual mechanism",
    "bun_blackbox_categorical": "Bun et al. through binary reduction",
    "bun_direct_categorical": "Direct categorical extension of Bun et al.",
}
COLORS = {
    "ours": "tab:orange", "our-private-synopsis": "tab:green",
    "bun-raw": "tab:cyan", "bun-debiased": "tab:blue",
    "categorical": "tab:orange", "bun_blackbox_categorical": "tab:cyan",
    "bun_direct_categorical": "#1f4e8c",
}
MECHANISM_IDS = {
    "ours": 1, "bun": 2, "our-private-synopsis": 3,
    "categorical": 4, "bun_blackbox_categorical": 5,
    "bun_direct_categorical": 6,
}
SEED_NAMESPACE = 0x5453434C
METRIC = "max_time_max_string_error"
L1_METRIC = "max_time_l1_error"


@dataclass
class TScalingResult:
    """Compact results; no raw panels or release histories are retained."""

    trials: pd.DataFrame
    summary: pd.DataFrame
    tracking: pd.DataFrame
    dataset_trials: pd.DataFrame


def _positive_integer(value: object, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _values(settings: object, suffix: str) -> tuple[int, ...]:
    name = f"T_SCALING_{suffix}_VALUES"
    values = getattr(settings, name)
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{name} must be a nonempty list of positive integers")
    normalized = tuple(_positive_integer(value, name) for value in values)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(sorted(normalized))


def _families(settings: object, categorical: bool) -> dict[str, tuple[str, ...]]:
    if categorical:
        return {"categorical": CATEGORICAL_MODES}
    families = {}
    for family, setting, allowed in (
        ("private_synopsis", "private_synopsis_plot_options", PRIVATE_OPTIONS),
        ("synthetic", "synthetic_dataset_plot_options", SYNTHETIC_OPTIONS),
    ):
        options = getattr(settings, setting)
        if not isinstance(options, list):
            raise ValueError(f"{setting} must be a list")
        if any(
            not isinstance(option, str) or option not in allowed
            for option in options
        ):
            raise ValueError(f"{setting} must contain only {', '.join(allowed)}")
        if len(set(options)) != len(options):
            raise ValueError(f"{setting} must not contain duplicates")
        if options:
            families[family] = tuple(allowed[option] for option in options)
    if not families:
        raise ValueError("Enable at least one algorithm plot option for T scaling")
    return families


def _loader_settings(settings: object) -> SimpleNamespace:
    copied = SimpleNamespace(**{
        name: getattr(settings, name)
        for name in dir(settings) if not name.startswith("_")
    })
    copied.HORIZON = max(_values(settings, "T"))
    copied.MAX_USERS = max(_values(settings, "N"))
    copied.DEMO_N_USERS = copied.MAX_USERS
    copied.CATEGORICAL_DEMO_N_USERS = copied.MAX_USERS
    return copied


def _check_dimensions(k: int, horizon: int, alphabet_size: int) -> None:
    """Reject integer/address-space overflow, without imposing a RAM quota."""
    bits = (alphabet_size - 1).bit_length()
    limit = int(np.iinfo(np.intp).max) // np.dtype(np.int64).itemsize
    # Both the native categorical metrics and binary reductions are dense.
    if bits * k >= 63 or horizon * alphabet_size ** k > limit:
        raise ValueError("T scaling histogram dimensions exceed the platform address space; reduce k or the alphabet size")
    if bits * horizon * (1 << (bits * k)) > limit:
        raise ValueError("T scaling binary-reduction dimensions exceed the platform address space; reduce k, T, or the alphabet size")


def validate_settings(settings: object) -> None:
    """Validate only settings used by this experiment, leaving old modes alone."""
    horizons = _values(settings, "T")
    windows = _values(settings, "K")
    _values(settings, "N")
    if windows[-1] > horizons[0]:
        raise ValueError("Every T_SCALING_K_VALUES entry must be <= every T_SCALING_T_VALUES entry")
    _positive_integer(getattr(settings, "T_SCALING_N_TRIALS"), "T_SCALING_N_TRIALS")
    if getattr(settings, "T_SCALING_Y_SCALE") not in ("linear", "log"):
        raise ValueError("T_SCALING_Y_SCALE must be 'linear' or 'log'")
    try:
        Path(getattr(settings, "T_SCALING_OUTPUT_DIR"))
    except TypeError as error:
        raise ValueError("T_SCALING_OUTPUT_DIR must be a filesystem path") from error
    for name in ("RHO", "BETA", "DELTA"):
        value = getattr(settings, name)
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, Real)
            or not np.isfinite(value)
        ):
            raise ValueError(f"{name} must be finite and numeric")
        if value <= 0 or (name != "RHO" and value >= 1):
            raise ValueError(f"{name} must be positive" if name == "RHO" else f"{name} must lie in (0, 1)")
    seed = getattr(settings, "RANDOM_SEED")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, Integral)
        or seed < 0
    ):
        raise ValueError("RANDOM_SEED must be a nonnegative integer")
    multi = getattr(settings, "MULTI_DATASET_MODE")
    if not isinstance(multi, (bool, np.bool_)):
        raise ValueError("MULTI_DATASET_MODE must be boolean")
    _positive_integer(getattr(settings, "N_DATASETS"), "N_DATASETS")
    loader = configured_dataset_loader(_loader_settings(settings))
    categorical = loader.data_kind == CATEGORICAL_DATA_KIND
    families = _families(settings, categorical)
    if multi and not loader.supports_independent_draws:
        raise ValueError("MULTI_DATASET_MODE requires a dataset loader that supports independent draws")
    if (
        normalize_dataset_identifier(getattr(settings, "DATASET_MODE")) == "sipp"
        and getattr(settings, "DATASET_LOADER", None) is None
        and horizons[-1] > 12
    ):
        raise ValueError("SIPP supports at most 12 time steps; reduce T_SCALING_T_VALUES and T_SCALING_K_VALUES")
    alphabet_size = len(loader.alphabet) if categorical and loader.alphabet else 2
    _check_dimensions(windows[-1], horizons[-1], alphabet_size)
    if categorical or any(
        mode.startswith("bun") for modes in families.values() for mode in modes
    ):
        padding_per_bin(
            windows[-1], horizons[-1], settings.RHO, settings.BETA,
            settings.PADDING_RULE, settings.FIXED_PADDING_PER_BIN,
        )


def mechanism_seed(
    root_seed: int, n: int, k: int, horizon: int,
    dataset: int, trial: int, mechanism: str,
) -> np.random.SeedSequence:
    """Seeds depend on actual sweep values, never their positions in lists."""
    return np.random.SeedSequence([
        int(root_seed), SEED_NAMESPACE, 2, int(n), int(k), int(horizon),
        int(dataset), int(trial), MECHANISM_IDS[mechanism],
    ])


def _load_masters(settings: object):
    copied = _loader_settings(settings)
    loader = configured_dataset_loader(copied)
    count = int(settings.N_DATASETS) if settings.MULTI_DATASET_MODE else 1
    masters = []
    for dataset in range(count):
        seed = int(np.random.SeedSequence([
            int(settings.RANDOM_SEED), SEED_NAMESPACE, 0, dataset,
        ]).generate_state(1, dtype=np.uint64)[0])
        panel = load_with_dataset_loader(
            loader, seed=seed, horizon=copied.HORIZON, max_users=copied.MAX_USERS,
        )
        if panel.shape != (copied.MAX_USERS, copied.HORIZON):
            raise ValueError(
                f"T scaling requests n={copied.MAX_USERS}, T={copied.HORIZON}, "
                f"but dataset {dataset} has shape {panel.shape}; "
                "reduce the requested sweep values or provide more data"
            )
        order = np.random.default_rng(np.random.SeedSequence([
            int(settings.RANDOM_SEED), SEED_NAMESPACE, 1, dataset,
        ])).permutation(copied.MAX_USERS)
        masters.append(panel[order])
    alphabet = (
        resolve_categorical_alphabet(loader, masters)
        if loader.data_kind == CATEGORICAL_DATA_KIND else None
    )
    _check_dimensions(max(_values(settings, "K")), copied.HORIZON, len(alphabet) if alphabet else 2)
    return loader, masters, alphabet


def _mechanism_groups(modes: tuple[str, ...]):
    """One Bun release supplies both raw and padding-subtracted estimates."""
    groups: dict[str, list[str]] = {}
    for mode in modes:
        mechanism = "bun" if mode in ("bun-raw", "bun-debiased") else mode
        groups.setdefault(mechanism, []).append(mode)
    return groups


def _run_release(settings, mechanism, data, k, rng, truth, alphabet):
    horizon = data.shape[1]
    if mechanism == "ours":
        return run_algorithm_1(data, k, settings.RHO, rng, true_counts=truth)
    if mechanism == "our-private-synopsis":
        return run_our_private_synopsis(data, k, settings.RHO, settings.BETA, rng, true_counts=truth)
    if mechanism == "categorical":
        return run_categorical_algorithm(data, alphabet, k, settings.RHO, rng)
    if mechanism == "bun_direct_categorical":
        padding = categorical_padding_per_bin(
            k, horizon, settings.RHO, settings.BETA, len(alphabet),
            rule=settings.PADDING_RULE, fixed_padding=settings.FIXED_PADDING_PER_BIN,
        )
        return run_bun_direct_categorical(data, alphabet, k, settings.RHO, padding, rng, true_counts=truth)
    bits = (len(alphabet) - 1).bit_length() if alphabet else 1
    padding = padding_per_bin(
        bits * k, bits * horizon, settings.RHO, settings.BETA,
        settings.PADDING_RULE, settings.FIXED_PADDING_PER_BIN,
    )
    if mechanism == "bun_blackbox_categorical":
        return bun_blackbox_categorical(data, alphabet, k, settings.RHO, padding, rng)
    return run_algorithm_2(data, k, settings.RHO, padding, rng, true_counts=truth)


def _evaluate_release(release, truth, n, k, trial, mode, categorical):
    evaluator = (
        evaluate_categorical_error_metrics if categorical
        else evaluate_error_metrics
    )
    evaluated = evaluator(
        release, truth, n, k, [k], trial, mode=mode,
        time_ell_values=(), pattern_error_ell_values=(),
        compute_max_time_max_string=True, compute_average_time_max_string=False,
    )
    # Both metrics come from the same release and use the original n.
    return {
        METRIC: float(evaluated.by_length[0][METRIC]),
        L1_METRIC: float(evaluated.l1_by_length[0][L1_METRIC]),
    }


def _point_rows(settings, masters, alphabet, n, k, horizon, modes, dataset_mode):
    categorical = alphabet is not None
    rows, tracking = [], []
    groups = _mechanism_groups(modes)
    for dataset, master in enumerate(masters):
        data = master[:n, :horizon]
        truth = (
            categorical_suffix_histograms(data, alphabet, k)
            if categorical else suffix_histograms(data, k)
        )
        for trial in range(int(settings.T_SCALING_N_TRIALS)):
            context = dict(
                dataset_mode=dataset_mode, n=n, k=k, T=horizon,
                ell=k, dataset=dataset, trial=trial,
            )
            for mechanism, evaluation_modes in groups.items():
                rng = np.random.default_rng(mechanism_seed(
                    settings.RANDOM_SEED, n, k, horizon, dataset, trial, mechanism,
                ))
                started = perf_counter()
                release = None
                try:
                    release = _run_release(settings, mechanism, data, k, rng, truth, alphabet)
                    release["runtime_seconds"] = perf_counter() - started
                    values = {
                        mode: _evaluate_release(release, truth, n, k, trial, mode, categorical)
                        for mode in evaluation_modes
                    }
                except RuntimeError as error:
                    if not mechanism.startswith("bun"):
                        raise
                    # Stop on allocation failures instead of repeatedly
                    # retrying the same oversized arrays. Earlier points
                    # have already been saved to CSV.
                    if isinstance(error.__cause__, MemoryError):
                        raise
                    message = str(error) or type(error).__name__
                    tracking.append({
                        **tracking_record(
                            {"name": mechanism}, trial,
                            succeeded=False, error=message,
                        ),
                        **context, "mechanism": mechanism,
                    })
                    for mode in evaluation_modes:
                        rows.append({
                            **context, "algorithm": LABELS[mode], "mode": mode,
                            METRIC: np.nan, L1_METRIC: np.nan,
                            "succeeded": False,
                            "failure_reason": message,
                        })
                    print(
                        f"T scaling n={n}, k={k}, T={horizon}, dataset={dataset}, "
                        f"trial={trial}: {mechanism} failed: {message}", flush=True,
                    )
                else:
                    tracking.append({
                        **tracking_record(release, trial), **context,
                        "mechanism": mechanism,
                    })
                    for mode, metrics in values.items():
                        rows.append({
                            **context, "algorithm": LABELS[mode], "mode": mode,
                            **metrics, "succeeded": True, "failure_reason": "",
                        })
                finally:
                    # No release survives into the next mechanism or trial.
                    del release
        del truth
    return rows, tracking


def _assemble(dataset_rows, tracking_rows, dataset_count) -> TScalingResult:
    datasets = pd.DataFrame(dataset_rows)
    logical_rows = []
    keys = ["dataset_mode", "n", "k", "T", "ell", "trial", "algorithm", "mode"]
    for key, group in datasets.groupby(keys, sort=False, dropna=False):
        succeeded = len(group) == dataset_count and bool(group.succeeded.all())
        logical_rows.append({
            **dict(zip(keys, key)), "succeeded": succeeded,
            METRIC: float(group[METRIC].mean()) if succeeded else np.nan,
            L1_METRIC: float(group[L1_METRIC].mean()) if succeeded else np.nan,
            "dataset_count": dataset_count,
            "failure_reason": "; ".join(dict.fromkeys(group.loc[~group.succeeded, "failure_reason"])),
        })
    trials = pd.DataFrame(logical_rows)
    summaries = []
    summary_keys = [key for key in keys if key != "trial"]
    for key, group in trials.groupby(summary_keys, sort=False, dropna=False):
        values = group.loc[group.succeeded, METRIC]
        count = len(values)
        mean = float(values.mean()) if count else np.nan
        std = float(values.std(ddof=1)) if count > 1 else np.nan
        l1_values = group.loc[group.succeeded, L1_METRIC]
        summaries.append({
            **dict(zip(summary_keys, key)), "mean_error": mean,
            "std_error": std,
            "mean_l1_error": float(l1_values.mean()) if count else np.nan,
            "std_l1_error": float(l1_values.std(ddof=1)) if count > 1 else np.nan,
            "successful_trials": count, "failed_trials": len(group) - count,
            "requested_trials": len(group), "dataset_count": dataset_count,
        })
    return TScalingResult(trials, pd.DataFrame(summaries), pd.DataFrame(tracking_rows), datasets)


def _save_csv(result: TScalingResult, output: Path, dataset_mode: str) -> None:
    """Checkpoint one (n, k) sweep inside its parameter directory."""
    csv_output = output / "csv"
    csv_output.mkdir(parents=True, exist_ok=True)
    for suffix, frame in (
        ("trials", result.trials), ("summary", result.summary),
        ("tracking", result.tracking), ("dataset_trials", result.dataset_trials),
    ):
        destination = csv_output / f"{dataset_mode}_t_scaling_{suffix}.csv"
        temporary = destination.with_suffix(".csv.tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(destination)


def _archive_previous_outputs(output: Path, dataset_mode: str) -> None:
    """Archive only managed artifacts from this exact parameter directory.

    Preserve their relative paths so old metadata, data snapshots, figures,
    and tables stay together. Other parameter runs and user files stay put.
    """
    if not output.exists():
        return
    table_names = {
        f"{dataset_mode}_t_scaling_{suffix}.csv"
        for suffix in ("trials", "summary", "tracking", "dataset_trials")
    }
    figure_name = re.compile(
        re.escape(dataset_mode)
        + r"_n[1-9][0-9]*_k[1-9][0-9]*_"
        + r"(?:private_synopsis|synthetic|categorical)_error_vs_T\.png"
    )
    managed = []
    metadata = output / f"{dataset_mode}_t_scaling_config.json"
    if metadata.is_file():
        managed.append(metadata)
    managed_directories = (
        "csv", "datasets", "L_inf", "L_inf_private_synopsis",
        "L_1", "L_1_private_synopsis",
    )
    for name in managed_directories:
        directory = output / name
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if (
                (name == "csv" and path.name in table_names)
                or (name == "datasets" and re.fullmatch(r"dataset_[1-9][0-9]*\.csv", path.name))
                or (name.startswith("L_") and figure_name.fullmatch(path.name))
            ):
                managed.append(path)
    if managed:
        archive = output / "previous_runs" / f"{dataset_mode}_{uuid4().hex}"
        for path in sorted(managed):
            destination = archive / path.relative_to(output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            path.rename(destination)
        print(f"Archived previous T-scaling results to {archive}", flush=True)
    # Recreate a managed directory only if this run actually saves to it.
    for name in managed_directories:
        try:
            (output / name).rmdir()
        except OSError:
            pass


def _save_metadata(settings, output, dataset_mode, alphabet, families, *, n, k):
    """Keep this sweep's parameters with its figure and CSV artifacts."""
    setting_names = (
        "DATASET_MODE", "DATASET_PATH", "DATASET_LOADER", "RHO", "BETA",
        "DELTA", "RANDOM_SEED", "PADDING_RULE", "FIXED_PADDING_PER_BIN",
        "MULTI_DATASET_MODE", "N_DATASETS", "T_SCALING_N_TRIALS",
        "T_SCALING_Y_SCALE", "DEMO_INITIAL_ONE_PROBABILITY",
        "DEMO_ZERO_TO_ONE_PROBABILITY", "DEMO_ONE_TO_ONE_PROBABILITY",
        "CATEGORICAL_DEMO_STAY_PROBABILITY", "CATEGORICAL_ALPHABET_SIZE",
        "CATEGORICAL_ALPHABET", "AUTO_DOWNLOAD_SIPP", "SIPP_CHUNK_ROWS",
    )
    source_names = {
        name for name in dir(settings)
        if name.startswith(("LONDON_SMARTMETER_", "ASSISTMENTS_", "SEC_INSIDER_"))
    }
    metadata = {
        name: getattr(settings, name, None)
        for name in sorted(set(setting_names) | source_names)
    }
    if (
        dataset_mode == "assistments_2009_2010_binary"
        and getattr(settings, "DATASET_LOADER", None) is None
    ):
        from assistments_2009 import assistments_source_metadata

        metadata["source_provenance"] = assistments_source_metadata(
            settings.ASSISTMENTS_PATH,
            original_only=getattr(settings, "ASSISTMENTS_ORIGINAL_ONLY", True),
        )
    if (
        dataset_mode == "sec_insider_2025_binary"
        and getattr(settings, "DATASET_LOADER", None) is None
    ):
        from sec_insider import sec_insider_source_metadata

        metadata["source_provenance"] = sec_insider_source_metadata(
            settings.SEC_INSIDER_DATA_DIR,
            year=getattr(settings, "SEC_INSIDER_YEAR", 2025),
        )
    metadata.update({
        f"T_SCALING_{suffix}_VALUES": _values(settings, suffix)
        for suffix in ("T", "K", "N")
    })
    metadata.update({
        "n": n,
        "k": k,
        "resolved_alphabet": alphabet,
        "master_horizon": max(_values(settings, "T")),
        "master_population": max(_values(settings, "N")),
        "snapshot_horizon": max(_values(settings, "T")),
        "snapshot_population": n,
        "dataset_count": int(settings.N_DATASETS) if settings.MULTI_DATASET_MODE else 1,
        "comparison_families": families,
        "metric": "maximum over patterns and times k..T of absolute count error / n",
        "l1_metric": "maximum over times k..T of sum over length-k patterns of absolute count error / n",
        "metric_columns": {
            "L_inf": {"trials": METRIC, "mean": "mean_error", "std": "std_error"},
            "L_1": {"trials": L1_METRIC, "mean": "mean_l1_error", "std": "std_l1_error"},
        },
        "ell": "k",
        "bun_raw_estimand": "normalized-count",
        "aggregation": "mean across datasets within trial, then mean across successful complete trials",
        "seed_namespace": SEED_NAMESPACE,
        "mechanism_seed_ids": MECHANISM_IDS,
    })
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{dataset_mode}_t_scaling_config.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8",
    )
    temporary.replace(destination)


def _save_dataset_snapshots(loader, masters, output, n, horizon):
    """Save the actual nested panels when requested by the dataset adapter."""
    if not loader.snapshot_loaded_data:
        return
    snapshots = output / "datasets"
    snapshots.mkdir(parents=True, exist_ok=True)
    columns = [f"time_{time}" for time in range(1, horizon + 1)]
    for dataset, master in enumerate(masters, start=1):
        destination = snapshots / f"dataset_{dataset}.csv"
        temporary = destination.with_suffix(".csv.tmp")
        pd.DataFrame(master[:n, :horizon], columns=columns).to_csv(
            temporary, index=False,
        )
        temporary.replace(destination)
        print(f"Saved {destination}", flush=True)


def t_scaling_error_formula(multi_dataset: bool) -> str:
    """Match the implemented order: maxima, dataset mean, then trial mean."""
    dataset_average = (
        r"\operatorname{avg}_{d\in\mathrm{datasets}}\,"
        if multi_dataset else ""
    )
    subscript = "r,d,s" if multi_dataset else "r,s"
    return (
        r"$\operatorname{avg}_{\mathrm{trials}}\left["
        + dataset_average
        + r"\max_{k\leq t\leq T}\max_{s,\,|s|=k}"
        + rf"\frac{{1}}{{n}}|e_{{{subscript}}}^{{t}}|\right]$"
    )


def t_scaling_parameter_text(settings, n, k, horizons, alphabet=None) -> str:
    """Use the same compact parameter footer as the other sweep figures."""
    horizons = tuple(sorted(int(value) for value in horizons))
    horizon_text = grid_label(horizons).replace("_step=", ", step=")
    if "_count=" in horizon_text:
        horizon_text = f"{horizons[0]}-{horizons[-1]} ({len(horizons)} horizons)"
    text = (
        f"k={k}, T values={horizon_text}, n={n}, "
        f"trials={settings.T_SCALING_N_TRIALS}, "
        f"rho per run={settings.RHO:g}, beta={settings.BETA:g}"
    )
    if alphabet is not None:
        text += f", d={len(alphabet)}"
    if settings.MULTI_DATASET_MODE:
        text += f", datasets/trial={settings.N_DATASETS}"
    return text


def _plot_pair(result, settings, output, dataset_mode, n, k, families, alphabet=None):
    for family, modes in families.items():
        figure, axis = plt.subplots(figsize=(9.0, 5.6))
        try:
            pair_summary = result.summary.loc[
                (result.summary.n == n) & (result.summary.k == k)
                & result.summary["mode"].isin(modes)
            ]
            for mode in modes:
                selected = pair_summary.loc[
                    pair_summary["mode"] == mode
                ].sort_values("T")
                # Markers preserve singleton and isolated finite points;
                # missing means remain gaps, with no invented error values.
                axis.plot(
                    selected["T"].to_numpy(),
                    selected.mean_error.to_numpy(),
                    color=COLORS[mode], label=algorithm_label(mode, LABELS[mode]),
                    marker={
                        "bun_blackbox_categorical": "s",
                        "bun_direct_categorical": "D",
                    }.get(mode, "o"),
                    linewidth=2,
                )
            axis.set_xscale("linear")
            finite_errors = pair_summary.mean_error.to_numpy(dtype=float)
            finite_errors = finite_errors[np.isfinite(finite_errors)]
            if settings.T_SCALING_Y_SCALE == "log":
                if finite_errors.size and np.all(finite_errors > 0):
                    axis.set_yscale("log")
                else:
                    print(
                        f"T scaling n={n}, k={k}, {family}: using a linear "
                        "y-axis because logarithmic axes require positive "
                        "error values; the plotted values are unchanged.",
                        flush=True,
                    )
            axis.set_xlabel("Horizon T")
            axis.set_ylabel("Normalized error")
            axis.set_title(
                "Error across horizons\n"
                + t_scaling_error_formula(settings.MULTI_DATASET_MODE),
                pad=16,
            )
            figure.text(
                0.5, 0.01,
                t_scaling_parameter_text(
                    settings, n, k, sorted(pair_summary["T"].unique()), alphabet,
                ),
                ha="center", fontsize=9,
            )
            axis.grid(True, linewidth=0.5, alpha=0.35)
            axis.legend(frameon=False)
            figure.tight_layout(rect=(0, 0.04, 1, 1))
            directory = family_directory(
                output, private_synopsis=(family == "private_synopsis"),
            )
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / f"{dataset_mode}_n{n}_k{k}_{family}_error_vs_T.png"
            temporary = destination.with_suffix(".png.tmp")
            try:
                save_figure(figure,
                    temporary, settings=settings, format="png",
                    dpi=getattr(settings, "FIGURE_DPI", 300),
                    bbox_inches="tight",
                )
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Saved {destination}", flush=True)
        finally:
            plt.close(figure)


def run_t_scaling_experiment(settings: object) -> TScalingResult:
    """Run only this sweep and checkpoint each point in its parameter folder."""
    validate_settings(settings)
    loader, masters, alphabet = _load_masters(settings)
    families = _families(settings, loader.data_kind == CATEGORICAL_DATA_KIND)
    modes = tuple(dict.fromkeys(mode for values in families.values() for mode in values))
    dataset_mode = normalize_dataset_identifier(settings.DATASET_MODE)
    base = Path(settings.T_SCALING_OUTPUT_DIR)
    horizons = _values(settings, "T")
    dataset_rows, tracking_rows = [], []
    for n in _values(settings, "N"):
        for k in _values(settings, "K"):
            output = run_directory(base, [k], horizons, n)
            _archive_previous_outputs(output, dataset_mode)
            _save_metadata(
                settings, output, dataset_mode, alphabet, families, n=n, k=k,
            )
            _save_dataset_snapshots(loader, masters, output, n, horizons[-1])
            pair_rows, pair_tracking = [], []
            for horizon in horizons:
                print(
                    f"T scaling: n={n:,}, k={k}, T={horizon}, "
                    f"{settings.T_SCALING_N_TRIALS} trials", flush=True,
                )
                rows, tracking = _point_rows(
                    settings, masters, alphabet, n, k, horizon, modes,
                    dataset_mode,
                )
                pair_rows.extend(rows)
                pair_tracking.extend(tracking)
                dataset_rows.extend(rows)
                tracking_rows.extend(tracking)
                pair_result = _assemble(pair_rows, pair_tracking, len(masters))
                if getattr(settings, "SAVE_CSV_RESULTS", True):
                    _save_csv(pair_result, output, dataset_mode)
                # Save the completed prefix before starting another horizon.
                # A long or interrupted sweep must still have usable figures,
                # including when CSV output is disabled.
                _plot_pair(
                    pair_result, settings, output, dataset_mode, n, k, families,
                    alphabet=alphabet,
                )
    return _assemble(dataset_rows, tracking_rows, len(masters))
