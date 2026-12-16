"""Canonical input-data and generated-artifact paths for dendritic-spine workflows."""

import os
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

# Local dendritic-spine meshes and annotation tables (not part of the repository).
# Defaults to data/ds/; set DENDRITIC_SPINE_DATA_DIR to use a directory elsewhere.
# See data/ds/README.md for the expected layout.
DS_DATA_DIR = Path(
    os.environ.get("DENDRITIC_SPINE_DATA_DIR") or REPOSITORY_ROOT / "data" / "ds"
).expanduser()

DS_OUTPUT_ROOT = REPOSITORY_ROOT / "outputs" / "ds"

DS_PRECOMPUTED_ROOT = DS_OUTPUT_ROOT / "precomputed"
DS_CURVATURE_PERCENTILES_DIR = DS_PRECOMPUTED_ROOT / "curvature_percentiles"
DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR = (
    DS_PRECOMPUTED_ROOT / "curvature_neighborhood_sizes"
)
DS_MINIMAL_PRESENTATIONS_ROOT = DS_PRECOMPUTED_ROOT / "minimal_presentations"

DS_ROI_BOUND_SENSITIVITY_ROOT = (
    DS_OUTPUT_ROOT / "analyses" / "roi_bound_sensitivity"
)
DS_GEODESIC_DISTANCE_AUDIT_ROOT = (
    DS_OUTPUT_ROOT / "analyses" / "geodesic_distance_approximation"
)
DS_DENDRITE_COMPONENT_LOCALIZATION_DIR = (
    DS_OUTPUT_ROOT / "analyses" / "dendrite_component_localization"
)
DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR = (
    DS_DENDRITE_COMPONENT_LOCALIZATION_DIR / "gallery"
)

# Preserve the existing publication output location when recipes move.
DS_PUBLICATION_FIGURES_DIR = REPOSITORY_ROOT / "figures" / "publication"
