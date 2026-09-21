"""Paper-facing algorithm names, independent of saved metric identifiers."""

from __future__ import annotations


ALGORITHM_LABELS = {
    "ours": "Ours-Bin",
    "categorical": "Ours-Cat",
    "bun-raw": "BGNZ-Bin",
    "bun_blackbox_categorical": "BGNZ-Red",
    "bun_direct_categorical": "BGNZ-Dir",
    # This optional estimand is different from the normalized-count baseline.
    "bun-raw-proportion": "BGNZ-Bin (proportions)",
}


def algorithm_label(mode: str, fallback: object | None = None) -> str:
    """Return a paper label, retaining descriptive names for other mechanisms."""

    return ALGORITHM_LABELS.get(
        str(mode), str(fallback) if fallback is not None else str(mode)
    )
