"""Compute degree-0 dendritic-spine minimal presentations.

Run from the repository root with
``python -m scripts.ds.precompute_minimal_presentations`` after setting
``DENDRITIC_SPINE_DATA_DIR
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import os

from constants.specifications import (
    PresetFiltrationSpecifications,
    Routine,
    TMPHSpecification,
)
from constants.data_file_information import DSFiles
from constants.ds_hilbert_decay import PRINCIPAL_RADII_BY_MESH
from constants.ds_paths import DS_MINIMAL_PRESENTATIONS_ROOT
from preprocess.bio_data import TDS
from tda.filtrations import TFiltration
from tda.mph import TMPH

CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
CURVATURE_FILTRATIONS = ("sublevel", "superlevel")
DISTANCE_FILTRATIONS = ("euclidean", "geodesic")
MESH_TYPES = ("original", "smooth", "smooth_resized")



def _validated_file_nums(file_nums: Sequence[str]) -> tuple[str, ...]:
    if isinstance(file_nums, str):
        raise ValueError("file_nums must be a sequence of dendrite IDs.")
    selected = tuple(str(file_num) for file_num in file_nums)
    if not selected:
        raise ValueError("file_nums must contain at least one dendrite ID.")
    if len(set(selected)) != len(selected):
        raise ValueError("file_nums must not contain duplicate dendrite IDs.")
    invalid = [
        file_num
        for file_num in selected
        if len(file_num) != 4
        or not file_num.startswith("d")
        or not file_num[1:].isdigit()
    ]
    if invalid:
        raise ValueError(
            "Dendrite IDs must have the form 'd000'; "
            f"got invalid values {invalid}."
        )
    return selected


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

if __name__ == "__main__":

    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")

    output_root = DS_MINIMAL_PRESENTATIONS_ROOT


    file_nums = DSFiles.LARGE_FILE_NUMS
    curvature_filtration = "superlevel"
    overwrite = False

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

    for mesh_type in MESH_TYPES:
        for principal_radius in PRINCIPAL_RADII_BY_MESH[mesh_type]:
            for file_num in file_nums:
                pending_presentations = []
                for distance_filtration in DISTANCE_FILTRATIONS:
                    for curvature_type in CURVATURE_TYPES:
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
