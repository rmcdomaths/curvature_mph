"""Canonical generated-artifact paths for dendritic-spine workflows."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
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
