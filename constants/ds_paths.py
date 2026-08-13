"""Canonical generated-artifact paths for dendritic-spine workflows."""

import re
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DS_OUTPUT_ROOT = REPOSITORY_ROOT / "outputs" / "ds"

DS_PRECOMPUTED_ROOT = DS_OUTPUT_ROOT / "precomputed"
DS_CURVATURE_PERCENTILES_DIR = DS_PRECOMPUTED_ROOT / "curvature_percentiles"
DS_EDGE_LENGTH_PERCENTILES_DIR = DS_PRECOMPUTED_ROOT / "edge_length_percentiles"
DS_MINIMAL_PRESENTATIONS_ROOT = DS_PRECOMPUTED_ROOT / "minimal_presentations"

DS_HILBERT_DECAY_SWEEP_ROOT = (
    DS_OUTPUT_ROOT / "hyperparameter_sweeps" / "hilbert_decay"
)
DS_HILBERT_DECAY_SWEEP_ANALYSIS_DIR = (
    DS_OUTPUT_ROOT / "analyses" / "hilbert_decay_hyperparameter_sweep"
)


def validated_sweep_name(sweep_name: str) -> str:
    """Validate a filesystem-safe, human-readable sweep identifier."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", sweep_name):
        raise ValueError(
            "sweep_name must start with a letter or digit and contain only "
            "letters, digits, periods, underscores, or hyphens"
        )
    return sweep_name


def hilbert_decay_sweep_directory(
    sweep_root: str | Path,
    sweep_name: str,
) -> Path:
    """Return the output directory for one named Hilbert-decay sweep."""
    return Path(sweep_root) / validated_sweep_name(sweep_name)
