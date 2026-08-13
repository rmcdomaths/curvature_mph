"""Configuration for the dendritic-spine Hilbert-decay analysis."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

PRINCIPAL_RADII_BY_MESH = {
    "original": range(12, 20),
    "smooth": range(12, 20),
    "smooth_resized": range(2, 9),
}

@dataclass
class DSHilbertDecayConfiguration:
    """Scientific hyperparameters for one degree-0 Hilbert-decay configuration."""

    distance_filtration: Literal["euclidean", "geodesic"]
    mesh_type: Literal["original", "smooth", "smooth_resized"]
    curvature_type: Literal["k1", "k2", "mean", "gaussian_prod"]
    principal_radius: int
    min_dist: float
    max_dist: float
    lower_percentile: float
    upper_percentile: float
    hilbert_resolution: tuple[int, int] = (100, 100)
    curvature_filtration: Literal["superlevel"] = "superlevel"

    def distance_range(self) -> tuple[float, float]:
        """Return the selected distance-vectorization bounds."""
        return self.min_dist, self.max_dist


# Provisional reference; replace these values after the sensitivity analysis.
PAPER_HILBERT_DECAY_CONFIGURATION = DSHilbertDecayConfiguration(
    distance_filtration="geodesic",
    mesh_type="smooth_resized",
    curvature_type="gaussian_prod",
    principal_radius=4,
    min_dist=0.25,
    max_dist=0.9,
    lower_percentile=85.0,
    upper_percentile=98.0,
)
