"""Compute degree-0 dendritic-spine minimal presentations.

Run from the repository root with
``python -m scripts.ds.compute_minimal_presentations`` after setting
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
from preprocess.bio_data import TDS
from tda.filtrations import TFiltration
from tda.mph import TMPH

CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
CURVATURE_FILTRATIONS = ("sublevel", "superlevel")
DISTANCE_FILTRATIONS = ("euclidean", "geodesic")
MESH_TYPES = ("original", "smooth", "smooth_resized")


def _validated_choice(value: str, choices: tuple[str, ...], name: str) -> str:
    value = str(value)
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}; got {value!r}.")
    return value


def validated_principal_radius(principal_radius: int) -> int:
    if isinstance(principal_radius, bool):
        raise ValueError("principal_radius must be a positive integer.")
    try:
        radius = float(principal_radius)
    except (TypeError, ValueError) as error:
        raise ValueError("principal_radius must be a positive integer.") from error
    if not radius.is_integer() or radius <= 0:
        raise ValueError("principal_radius must be a positive integer.")
    return int(radius)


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
    *,
    distance_filtration: str,
    curvature_type: str,
    curvature_filtration: str,
    mesh_type: str,
    principal_radius: int,
) -> Path:
    """Return the canonical directory for compatible spine presentations."""
    distance_filtration = _validated_choice(
        distance_filtration,
        DISTANCE_FILTRATIONS,
        "distance_filtration",
    )
    curvature_type = _validated_choice(
        curvature_type,
        CURVATURE_TYPES,
        "curvature_type",
    )
    curvature_filtration = _validated_choice(
        curvature_filtration,
        CURVATURE_FILTRATIONS,
        "curvature_filtration",
    )
    mesh_type = _validated_choice(mesh_type, MESH_TYPES, "mesh_type")
    principal_radius = validated_principal_radius(principal_radius)

    return (
        Path(output_root)
        / curvature_type
        / f"{distance_filtration}-{curvature_filtration}"
        / f"mesh-type-{mesh_type}"
        / f"principal-curvature-radius-{principal_radius}"
    )


def compute_and_save_minimal_presentations(
    *,
    data_dir: str | Path,
    output_root: str | Path,
    file_nums: Sequence[str],
    distance_filtration: str,
    curvature_type: str,
    curvature_filtration: str,
    mesh_type: str,
    principal_radius: int,
    overwrite: bool = False,
) -> tuple[Path, ...]:
    """Compute and save unquantized degree-0 minimal presentations."""
    file_nums = _validated_file_nums(file_nums)
    distance_filtration = _validated_choice(
        distance_filtration,
        DISTANCE_FILTRATIONS,
        "distance_filtration",
    )
    curvature_type = _validated_choice(
        curvature_type,
        CURVATURE_TYPES,
        "curvature_type",
    )
    curvature_filtration = _validated_choice(
        curvature_filtration,
        CURVATURE_FILTRATIONS,
        "curvature_filtration",
    )
    mesh_type = _validated_choice(mesh_type, MESH_TYPES, "mesh_type")
    principal_radius = validated_principal_radius(principal_radius)
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be True or False.")

    output_dir = minimal_presentation_directory(
        output_root,
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
    )
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    output_paths = tuple(
        output_dir / f"{file_num}_minpres.pkl" for file_num in file_nums
    )
    if not overwrite:
        existing_paths = [path for path in output_paths if path.exists()]
        if existing_paths:
            raise FileExistsError(
                "Minimal-presentation output already exists; set overwrite=True "
                f"to replace it: {existing_paths[0]}"
            )

    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    ).get(data_type="DS")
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

    output_dir.mkdir(parents=True, exist_ok=True)
    for file_num in file_nums:
        tds = TDS(
            file_num=file_num,
            data_dir=data_dir,
            save_dir=output_dir,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
            load_spine_counts=False,
        )
        filtration = TFiltration(
            t_bio_data=tds,
            filtration_specification=filtration_specification,
        )
        TMPH(
            t_filtration=filtration,
            mph_specification=mph_specification,
            routine=compute_and_save,
        )

    return output_paths

if __name__ == "__main__":

    #data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    data_dir = Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected")
    output_root = Path(__file__).resolve().parent / "outputs"


    file_nums = ("d000",)
    distance_filtration = "geodesic"
    curvature_type = "gaussian_prod"
    curvature_filtration = "superlevel"
    mesh_type = "smooth_resized"
    principal_radius = 5
    overwrite = False

    principal_radius_dict = {"original": range(9,16), "smooth": range(9,16), "smooth_resized": (4,9)}

    for distance_filtration in DISTANCE_FILTRATIONS:
        for mesh_type in MESH_TYPES:
            for principal_radius in principal_radius_dict[mesh_type]:
                for curvature_type in CURVATURE_TYPES:
                    if curvature_type == "gaussian_prod":
                        curvature_filtration= "superlevel"
                    else:
                        curvature_filtration = "sublevel"


                    output_paths = compute_and_save_minimal_presentations(
                        data_dir=data_dir,
                        output_root=output_root,
                        file_nums=DSFiles.LARGE_FILE_NUMS,
                        distance_filtration=distance_filtration,
                        curvature_type=curvature_type,
                        curvature_filtration=curvature_filtration,
                        mesh_type=mesh_type,
                        principal_radius=principal_radius,
                        overwrite=overwrite,
                    )
                    for output_path in output_paths:
                        print(f"Saved minimal presentation: {output_path}")
