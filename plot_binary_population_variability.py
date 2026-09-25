"""Plot saved Bun synthetic population ratios for the binary paper datasets."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter, MaxNLocator, LogFormatterMathtext

from plot_style import save_figure


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs_paper_v2/synthetic_population"
SELECTED = ROOT / "outputs-v2-selected/synthetic_population"
ALGORITHM = "Bun et al. fixed-window mechanism"
PROFILES = (
    ("ASSISTments", 100, 548, "#0072B2", "assistments_2009_2010_binary/k=4_T=548_n=100"),
    ("Uniform artificial", 10000, 500, "#E69F00", "demo/uniform-k=4_T=500_n=10000"),
    ("Skewed artificial", 10000, 500, "#009E73", "demo/skewed-k=4_T=500_n=10000"),
    ("London", 200, 500, "#CC79A7", "london_smartmeter_binary/k=4_T=500_n=200"),
    ("SEC", 200, 50, "#D55E00", "sec_insider_2025_binary/k=4_T=50_n=200"),
    ("SIPP", 24038, 12, "#56B4E9", "sipp/k=4_T=12_n=24038"),
)
# A wider canvas keeps all six dataset names and their parameters readable.
STYLE = SimpleNamespace(
    PAPER_PLOT_STYLE=True,
    PLOT_SHOW_TITLES=False,
    PLOT_SHOW_PARAMETERS=False,
    PLOT_SHOW_AXIS_LABELS=False,
    PLOT_SHOW_LEGEND_TITLES=False,
    PLOT_FIGURE_SIZE=(13.2, 6.0),
    PLOT_TICK_LABEL_SIZE=14,
    PLOT_LEGEND_LABEL_SIZE=13,
    PLOT_MAX_X_TICK_LABELS=6,
    PLOT_MAX_Y_TICK_LABELS=8,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def profiles_for_k(k):
    return tuple((label, n, horizon, color, directory.replace("k=4_", f"k={k}_"))
                 for label, n, horizon, color, directory in PROFILES if horizon >= k)


def load_trials(k=4):
    records, sources = [], []
    for label, n, horizon, _, directory in profiles_for_k(k):
        path = ROOT / "outputs_paper_v2" / directory / "csv/mechanism_tracking.csv"
        digest = sha256(path)
        with path.open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["algorithm"] == ALGORITHM]
        if len(rows) != 50 or {int(row["trial"]) for row in rows} != set(range(50)):
            raise ValueError(f"Expected exactly one record for each of 50 trials: {path}")
        for row in sorted(rows, key=lambda row: int(row["trial"])):
            for column, expected in {
                "n": n, "T": horizon, "k_config": k, "dataset": 0,
                "datasets_per_trial": 1, "rho": 0.05, "beta": 0.05,
            }.items():
                if float(row[column]) != expected:
                    raise ValueError(f"Unexpected {column} in {path}")
            if any(row[key] != "True" for key in ("succeeded", "logical_trial_succeeded")):
                raise ValueError(f"Unsuccessful trial in {path}")
            n_prime = int(row["population_size"])
            if n_prime <= 0:
                raise ValueError(f"Nonpositive population in {path}")
            records.append(dict(
                dataset=label, trial=int(row["trial"]), n=n, k=k, T=horizon,
                n_prime=n_prime, population_ratio=n_prime / n,
                source=str(path.relative_to(ROOT)),
            ))
        sources.append(dict(dataset=label, path=str(path.relative_to(ROOT)), sha256=digest))
    return records, sources


def render(records, *, log, k=4, output=OUTPUT, selected=SELECTED):
    profiles = profiles_for_k(k)
    fig, ax = plt.subplots()
    positions = np.arange(1, len(profiles) + 1)
    values = [np.array([row["population_ratio"] for row in records if row["dataset"] == label])
              for label, *_ in profiles]
    violins = ax.violinplot(
        values, positions=positions, widths=0.76, points=256,
        bw_method="scott", showmeans=False, showmedians=False, showextrema=False,
    )
    handles, point_artists = [], []
    for position, profile, body, ratios in zip(positions, profiles, violins["bodies"], values):
        label, _, _, color, _ = profile
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.45)
        body.set_linewidth(1.4)
        # All 50 observations share the exact category coordinate: no jitter.
        points = ax.scatter(
            np.full(50, position), ratios, s=9, color=color,
            edgecolors="none", alpha=0.8, zorder=3,
        )
        point_artists.append(points)
        handles.append(Patch(facecolor=color, edgecolor=color, alpha=0.65, label=label))
    reference = ax.axhline(
        1, color="0.3", linestyle="--", linewidth=1.3,
        label=r"Ours: $n'/n=1$", zorder=1,
    )
    handles.append(reference)
    ax.set_xticks(positions)
    ax.set_xticklabels([
        f"{label}\n" + rf"$n={n:,},\ T={horizon}$"
        for label, n, horizon, *_ in profiles
    ])
    ax.tick_params(axis="x", length=0, pad=12)
    ax.set_xlim(0.45, len(profiles) + 0.55)
    maximum = max(float(ratios.max()) for ratios in values)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(0.8, maximum * 1.2)
        ticks = ([1, 2, 5, 10, 20, 50, 100, 200] if k == 4 else
                 [10.0**power for power in range(int(np.floor(np.log10(maximum * 1.2))) + 1)])
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set_ylim(0, maximum * 1.07)
        ax.yaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200]) if k == 4
                                  else MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(LogFormatterMathtext() if log and k != 4 else ScalarFormatter())
    ax.set_axisbelow(True)
    ax.grid(axis="y", which="major", alpha=0.16, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.025),
        ncol=4, frameon=False, columnspacing=1.5, handlelength=1.4,
    )
    # KDE is computed on the same raw ratios in both exports; only the axis changes.
    stem = "bun_binary_population_ratio_violin_" + ("log" if log else "linear")
    for suffix in ("png", "pdf"):
        path = output / f"{stem}.{suffix}"
        save_figure(fig, path, settings=STYLE, dpi=300, bbox_inches="tight")
        shutil.copy2(path, selected / path.name)
        print(path.relative_to(ROOT))
    assert ax.get_xlabel() == ax.get_ylabel() == ""
    assert ax.get_yscale() == ("log" if log else "linear")
    assert len(ax.get_xticklabels()) == len(profiles)
    assert len(violins["bodies"]) == len(profiles)
    for position, artist, ratios in zip(positions, point_artists, values):
        offsets = np.asarray(artist.get_offsets())
        assert offsets.shape == (50, 2)
        assert np.all(offsets[:, 0] == position)
        assert np.array_equal(offsets[:, 1], ratios)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=(4, 16), default=4)
    k = parser.parse_args().k
    output = OUTPUT if k == 4 else OUTPUT / f"k={k}"
    selected = SELECTED if k == 4 else SELECTED / f"k={k}"
    records, sources = load_trials(k)
    output.mkdir(parents=True, exist_ok=True)
    selected.mkdir(parents=True, exist_ok=True)
    with (output / "binary_population_ratio_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    render(records, log=False, k=k, output=output, selected=selected)
    render(records, log=True, k=k, output=output, selected=selected)
    for source in sources:
        if sha256(ROOT / source["path"]) != source["sha256"]:
            raise RuntimeError("A source CSV changed during plotting")
    manifest = dict(
        algorithm=ALGORITHM, k=k, trials_per_dataset=50, rho=0.05, beta=0.05,
        metric="actual synthetic population n_prime / original population n",
        padding="included", reference="Ours: n_prime / n = 1",
        violin="Scott bandwidth; raw-ratio KDE clipped to each observed min/max",
        points="all trials; fixed category coordinates; no horizontal jitter",
        sources=sources,
        excluded=[dict(dataset=label, T=horizon, reason="T < k")
                  for label, _, horizon, *_ in PROFILES if horizon < k],
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = [
        "# Binary synthetic population variability", "",
        "Each violin contains the 50 saved Bun population ratios n'/n for one binary "
        f"configuration. All use k={k} and rho=beta=0.05. Padding and realized noise are "
        "included. The dashed line is Ours, whose synthetic population equals n.", "",
        "All 50 observations are also drawn at the center of each violin without "
        "horizontal jitter. Coincident values overlap. There are no boxplots, axis "
        "titles, or plot titles. The dataset legend and x tick labels identify the "
        "groups; each x tick label includes n and T.", "",
        "The linear and log exports use identical observations and raw-ratio KDEs "
        "with Scott bandwidth, confined to the observed range. Only the y-axis "
        "scale changes. Each violin is normalized to the same maximum width. The "
        "linear scale necessarily compresses variation for the smaller ratios.", "",
        f"Both PNG and PDF exports are copied to {selected.relative_to(ROOT)}/. "
        f"The adjacent trial CSV preserves all {len(records)} observations and source paths; "
        "manifest.json records the source hashes. No mechanisms are rerun.", "",
        "Regenerate after `module load python`: `MPLCONFIGDIR=/tmp/mpl-population-ratio python "
        f"plot_binary_population_variability.py --k {k}`.", "",
        *( ["SIPP is omitted because its horizon T=12 is shorter than k=16.", ""] if k == 16 else [] ),
        "| Dataset | n | k | T | Trials | Minimum n'/n | Maximum n'/n |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, n, horizon, *_ in profiles_for_k(k):
        ratios = [row["population_ratio"] for row in records if row["dataset"] == label]
        lines.append(f"| {label} | {n} | {k} | {horizon} | 50 | {min(ratios):.6f} | {max(ratios):.6f} |")
    (output / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
