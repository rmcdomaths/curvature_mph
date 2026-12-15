"""Compute and save curvature percentiles for the dendrite cohort.

Run from the repository root with
``python -m scripts.ds.precompute_curvature_percentiles`` after setting
``DENDRITIC_SPINE_DATA_DIR``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import PRINCIPAL_RADII_BY_MESH
from constants.ds.paths import DS_CURVATURE_PERCENTILES_DIR
from constants.specifications import Routine
from preprocess.curvature_percentiles import TDSCurvaturePercentiles


def precompute_curvature_percentiles(
    data_dir: str | Path,
    mesh_type: str,
    principal_radius: int,
    *,
    output_dir: Path = DS_CURVATURE_PERCENTILES_DIR,
) -> None:
    """Save pooled cohort percentiles for one mesh type and fitting radius."""
    output_path = output_dir / (
        f"{mesh_type}_curvature_percentiles_radius-{principal_radius}.csv"
    )
    if output_path.exists():
        return

    compute_and_save = Routine(
        do_compute=True,
        do_save=True,
        do_load=False,
        do_plot=False,
    )
    TDSCurvaturePercentiles(
        data_dir=Path(data_dir).expanduser(),
        save_dir=output_dir,
        file_nums=DSFiles.LARGE_FILE_NUMS,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        routine=compute_and_save,
        percentiles=np.arange(0.25, 100.25, 0.25),
    )


if __name__ == "__main__":
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    for mesh_type, principal_radii in PRINCIPAL_RADII_BY_MESH.items():
        for principal_radius in principal_radii:
            precompute_curvature_percentiles(data_dir, mesh_type, principal_radius)
