"""Compute degree-0 dendritic-spine minimal presentations.

Run from the repository root with
``python -m scripts.ds.precompute_minimal_presentations`` after setting
``DENDRITIC_SPINE_DATA_DIR``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import os

from constants.specifications import (
    PresetFiltrationSpecifications,
    Routine,
    TMPHSpecification,
)
from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import PRINCIPAL_RADII_BY_MESH
from constants.ds.paths import DS_MINIMAL_PRESENTATIONS_ROOT
from preprocess.bio_data import TDS
from tda.filtrations import TFiltration
from tda.mph import TMPH

CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
CURVATURE_FILTRATIONS = ("sublevel", "superlevel")
DISTANCE_FILTRATIONS = ("euclidean", "geodesic")
MESH_TYPES = ("original", "smooth", "smooth_resized")

def minimal_presentation_directory(
    output_root: str | Path,
    distance_filtration: str,
    curvature_type: str,
    curvature_filtration: str,
    mesh_type: str,
    principal_radius: int,
) -> Path:
    """Return the canonical directory for compatible spine presentations."""

    return (
        Path(output_root)
        / curvature_type
        / f"{distance_filtration}-{curvature_filtration}"
        / f"mesh-type-{mesh_type}"
        / f"principal-curvature-radius-{principal_radius}"
    )

# Distance filtration, curvature type, curvature filtration direction.
FiltrationChoice = tuple[str, str, str]


def precompute_minimal_presentations(
    data_dir: str | Path,
    mesh_type: str,
    principal_radius: int,
    filtrations_by_dendrite: Mapping[str, Sequence[FiltrationChoice]],
    *,
    output_root: Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    overwrite: bool = False,
) -> None:
    """Save missing unquantized degree-0 presentations for one mesh and radius."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")

    mph_specification = TMPHSpecification(
        degrees=[0],
        compute_targets="minpres",
        quantize=False,
    )

    compute_and_save = Routine(
        do_compute=True,
        do_save=True,
        do_load=False,
        do_plot=False,
    )

    for file_num, filtrations in filtrations_by_dendrite.items():
        pending_presentations = []
        for distance_filtration, curvature_type, curvature_filtration in filtrations:
            output_dir = minimal_presentation_directory(
                output_root,
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                mesh_type=mesh_type,
                principal_radius=principal_radius,
            )
            output_path = output_dir / f"{file_num}_minpres.pkl"

            if output_path.is_file() and not overwrite:
                print(
                    "Skipped existing minimal presentation: "
                    f"{output_path}"
                )
                continue

            pending_presentations.append(
                (
                    distance_filtration,
                    curvature_type,
                    curvature_filtration,
                    output_dir,
                    output_path,
                )
            )

        if not pending_presentations:
            continue

        # Share one curvature computation across all pending
        # filtration and curvature-type combinations.
        tds = TDS(
            file_num=file_num,
            data_dir=data_dir,
            save_dir=None,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
            load_spine_counts=False,
        )

        for (
            distance_filtration,
            curvature_type,
            curvature_filtration,
            output_dir,
            output_path,
        ) in pending_presentations:
            filtration_specification = PresetFiltrationSpecifications(
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
            ).get(data_type="DS")

            output_dir.mkdir(parents=True, exist_ok=True)
            tds.save_dir = output_dir
            filtration = TFiltration(
                t_bio_data=tds,
                filtration_specification=filtration_specification,
            )
            TMPH(
                t_filtration=filtration,
                mph_specification=mph_specification,
                routine=compute_and_save,
            )

            print(f"Saved minimal presentation: {output_path}")


if __name__ == "__main__":
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    overwrite = False
    filtrations = tuple(
        (distance, curvature, "superlevel")
        for distance in DISTANCE_FILTRATIONS
        for curvature in CURVATURE_TYPES
    )
    cohort_filtrations = dict.fromkeys(DSFiles.LARGE_FILE_NUMS, filtrations)
    for mesh_type in MESH_TYPES:
        for principal_radius in PRINCIPAL_RADII_BY_MESH[mesh_type]:
            precompute_minimal_presentations(
                data_dir, mesh_type, principal_radius, cohort_filtrations,
                overwrite=overwrite,
            )
