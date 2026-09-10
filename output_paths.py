"""Shared, deterministic output names for fixed and swept experiments."""

from hashlib import sha256
from pathlib import Path
from typing import Iterable


def grid_label(values: Iterable[int]) -> str:
    """Describe a grid compactly without confusing different irregular grids."""
    ordered = tuple(sorted(set(int(value) for value in values)))
    if not ordered:
        raise ValueError("An output parameter grid must not be empty")
    if len(ordered) <= 8:
        return ",".join(map(str, ordered))
    step = ordered[1] - ordered[0]
    if all(right - left == step for left, right in zip(ordered, ordered[1:])):
        return f"{ordered[0]}-{ordered[-1]}_step={step}"
    serialized = ",".join(map(str, ordered))
    digest = sha256(serialized.encode("ascii")).hexdigest()[:12]
    return f"{ordered[0]}-{ordered[-1]}_count={len(ordered)}_{digest}"


def run_directory(
    base: Path, k_values: Iterable[int], horizons: Iterable[int], n: int,
) -> Path:
    """Return one run directory using the actual data dimensions."""
    return Path(base) / f"k={grid_label(k_values)}_T={grid_label(horizons)}_n={n}"


def family_directory(
    run_root: Path, *, private_synopsis: bool = False, l1: bool = False,
) -> Path:
    """Return a figure folder without creating unused directories."""
    name = "L_1" if l1 else "L_inf"
    if private_synopsis:
        name += "_private_synopsis"
    return Path(run_root) / name
