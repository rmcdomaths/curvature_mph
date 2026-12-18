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

# Dendrite mesh location by mesh type, relative to DS_DATA_DIR, as
# (collection directory, variant subdirectory): {collection}/dXXX/{variant}/dXXX.obj.
# "resized" is the decimated original mesh (neuropil_recon_1_resized/dXXX/data_org),
# not a smoothed mesh: its vertices lie about twice as close to the original
# surface as to the Willmore-smoothed surface for every cohort dendrite. It was
# formerly named "smooth_resized". The December 2026 data release replaces this
# folder with differently downsampled meshes; the analysis keeps the earlier
# Neuropil-selected release.
DS_MESH_LOCATIONS = {
    "original": ("neuropil_recon_1", "data_org"),
    "smooth": ("neuropil_recon_1", "data_smooth"),
    "resized": ("neuropil_recon_1_resized", "data_org"),
}


def ds_mesh_path(data_dir: Path, file_num: str, mesh_type: str) -> Path:
    """Return the dendrite mesh file for one mesh type."""
    collection, variant = DS_MESH_LOCATIONS[mesh_type]
    return Path(data_dir) / collection / file_num / variant / f"{file_num}.obj"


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
