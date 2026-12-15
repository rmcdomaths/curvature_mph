"""Prepare dendritic-spine inputs for the paper's figures at fixed radii."""

from __future__ import annotations

import os
from pathlib import Path

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import (
    PAPER_CURVATURE_COMPARISON_TYPES,
    PAPER_HILBERT_COUNT_CONFIGURATION,
    PAPER_MESH_COMPARISON_PRINCIPAL_RADII,
)
from scripts.ds.precompute_curvature_percentiles import precompute_curvature_percentiles
from scripts.ds.precompute_minimal_presentations import (
    FiltrationChoice,
    precompute_minimal_presentations,
)


def paper_minimal_presentation_plan() -> dict[tuple[str, int], dict[str, set[FiltrationChoice]]]:
    """Group the paper's degree-0 presentations by mesh, radius, and dendrite."""
    configuration = PAPER_HILBERT_COUNT_CONFIGURATION
    cohort = DSFiles.LARGE_FILE_NUMS
    reference = (
        configuration.distance_filtration,
        configuration.curvature_type,
        configuration.curvature_filtration,
    )
    plan = {
        (mesh_type, principal_radius): {file_num: {reference} for file_num in cohort}
        for mesh_type, principal_radius in PAPER_MESH_COMPARISON_PRINCIPAL_RADII.items()
    }
    # The full-cohort curvature comparison includes the reference filtration.
    reference_mesh = plan.setdefault((configuration.mesh_type, configuration.principal_radius), {})
    for file_num in cohort:
        reference_mesh.setdefault(file_num, {reference}).update(
            (configuration.distance_filtration, curvature, configuration.curvature_filtration)
            for curvature in PAPER_CURVATURE_COMPARISON_TYPES
        )
    # The paper compares distances only for d000.
    reference_mesh["d000"].add(
        ("euclidean", configuration.curvature_type, configuration.curvature_filtration)
    )
    return plan


if __name__ == "__main__":
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    for (mesh_type, principal_radius), dendrites in paper_minimal_presentation_plan().items():
        precompute_curvature_percentiles(data_dir, mesh_type, principal_radius)
        precompute_minimal_presentations(
            data_dir, mesh_type, principal_radius,
            {file_num: sorted(filtrations) for file_num, filtrations in dendrites.items()},
        )
