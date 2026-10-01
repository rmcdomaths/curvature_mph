"""Configuration for the dendritic-spine Hilbert-count analysis."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal

PRINCIPAL_RADII_BY_MESH = {
    "original": range(12, 28),
    "smooth": range(12, 28),
    "smooth_resized": range(2, 9),
}

@dataclass
class DSHilbertCountConfiguration:
    """Scientific hyperparameters for one degree-0 Hilbert-count configuration."""

    distance_filtration: Literal["euclidean", "geodesic"]
    mesh_type: Literal["original", "smooth", "smooth_resized"]
    curvature_type: Literal["k1", "k2", "mean", "gaussian_prod"]
    principal_radius: int
    min_dist: float
    max_dist: float
    lower_percentile: float
    upper_percentile: float
    exclude_flagged_spine_annotations: bool
    hilbert_resolution: tuple[int, int] = (100, 100)
    curvature_filtration: Literal["superlevel"] = "superlevel"

    def distance_range(self) -> tuple[float, float]:
        """Return the selected distance-vectorization bounds."""
        return self.min_dist, self.max_dist


# Provisional reference; replace these values after the sensitivity analysis.
PAPER_HILBERT_COUNT_CONFIGURATION = DSHilbertCountConfiguration(
    distance_filtration="geodesic",
    mesh_type="original",
    curvature_type="gaussian_prod",
    principal_radius=14,
    min_dist=0.32,
    max_dist=0.69,
    lower_percentile=90.0,
    upper_percentile=98,
    exclude_flagged_spine_annotations=True,
)
