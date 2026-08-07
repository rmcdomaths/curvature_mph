from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


import numpy as np
import pandas as pd
from numpy.typing import NDArray


from constants.data_file_information import DSFiles
from preprocess.bio_data import TDS


CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
MESH_TYPES = ("original", "smooth", "smooth_resized")


DEFAULT_OUTPUT_DIR = Path("curvature_percentiles")
DEFAULT_PERCENTILES = np.arange(0.25, 100.25, 0.25)


def compute_and_save_curvature_percentiles(
    data_dir: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    spine_file_nums: Iterable[str],
    mesh_types: Iterable[str] = MESH_TYPES,
    principal_radii: Iterable[int] = range(2, 20),
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
) -> dict[str, object]:
    """
    Compute curvature percentiles across all included dendritic spine meshes.

    For each mesh type and principal radius, curvature arrays are concatenated
    across the explicitly supplied dendrite cohort. One CSV and one matching
    JSON metadata file are saved per mesh type.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    mesh_types = _validate_mesh_types(mesh_types)
    spine_file_nums = tuple(str(file_num) for file_num in spine_file_nums)
    principal_radii = _validate_principal_radii(principal_radii)
    percentiles = _validate_percentiles(percentiles)

    output_dir.mkdir(parents=True, exist_ok=True)

    base_metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "spine_file_nums": list(spine_file_nums),
        "principal_radii": list(principal_radii),
        "percentiles": [float(percentile) for percentile in percentiles],
        "curvature_types": list(CURVATURE_TYPES),
    }

    percentile_dataframes = {}
    metadata_by_mesh_type = {}
    for mesh_type in mesh_types:
        rows = []
        mesh_metadata = {}

        for principal_radius in principal_radii:
            curvature_values: dict[str, list[NDArray[np.float64]]] = {
                curvature_type: [] for curvature_type in CURVATURE_TYPES
            }
            radius_metadata = {
                "included_file_nums": [],
                "included_mesh_count": 0,
                "value_counts": {
                    curvature_type: 0 for curvature_type in CURVATURE_TYPES
                },
            }

            for file_num in spine_file_nums:
                tds = TDS(
                    file_num=file_num,
                    data_dir=data_dir,
                    save_dir=output_dir,
                    mesh_type=mesh_type,
                    principal_radius=principal_radius,
                    load_spine_counts=False,
                )

                radius_metadata["included_file_nums"].append(file_num)
                radius_metadata["included_mesh_count"] += 1

                for curvature_type in CURVATURE_TYPES:
                    values = np.asarray(tds.curvatures[curvature_type], dtype=float)
                    curvature_values[curvature_type].append(values)
                    radius_metadata["value_counts"][curvature_type] += int(
                        values.size
                    )

            percentile_values_by_type: dict[str, NDArray[np.float64]] = {}
            for curvature_type in CURVATURE_TYPES:
                if curvature_values[curvature_type]:
                    concatenated_values = np.concatenate(
                        curvature_values[curvature_type]
                    )
                    percentile_values = np.asarray(
                        np.percentile(concatenated_values, percentiles),
                        dtype=float,
                    )
                    percentile_values_by_type[curvature_type] = percentile_values
                else:
                    raise ValueError(
                        "No curvature values found for curvature type "
                        f"{curvature_type} at principal radius {principal_radius}."
                    )

            for percentile_index, percentile in enumerate(percentiles):
                row = {
                    "principal_radius": int(principal_radius),
                    "percentile": float(percentile),
                }
                for curvature_type in CURVATURE_TYPES:
                    row[curvature_type] = float(
                        percentile_values_by_type[curvature_type][percentile_index]
                    )
                rows.append(row)

            mesh_metadata[str(principal_radius)] = radius_metadata

        dataframe = pd.DataFrame(
            rows,
            columns=("principal_radius", "percentile", *CURVATURE_TYPES),
        ).set_index(["principal_radius", "percentile"])
        dataframe.to_csv(_percentiles_path(output_dir, mesh_type))

        metadata = {
            **base_metadata,
            "mesh_type": mesh_type,
            "results": mesh_metadata,
        }
        with _metadata_path(output_dir, mesh_type).open("w", encoding="utf-8") as file:
            json.dump(metadata, file, indent=2)

        percentile_dataframes[mesh_type] = dataframe
        metadata_by_mesh_type[mesh_type] = metadata

    return {"percentiles": percentile_dataframes, "metadata": metadata_by_mesh_type}


def load_curvature_percentiles(
    mesh_type: str,
    dir: Path | str = DEFAULT_OUTPUT_DIR,
):
    """
    Load saved dendritic spine curvature percentile DataFrame and metadata for one mesh type.
    """
    output_dir = Path(dir)
    _validate_mesh_type(mesh_type)

    path = _percentiles_path(output_dir, mesh_type)
    if not path.exists():
        raise FileNotFoundError(f"No curvature percentiles found at {path}.")

    dataframe = pd.read_csv(path)
    dataframe = dataframe.set_index(["principal_radius", "percentile"])

    metadata_path = _metadata_path(output_dir, mesh_type)
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    else:
        metadata = None

    return {"percentile_data":  dataframe, "metadata": metadata}


def _validate_mesh_type(mesh_type: str) -> str:
    if mesh_type not in MESH_TYPES:
        raise ValueError(
            f"mesh_type must be one of {MESH_TYPES}; got {mesh_type!r}."
        )
    return mesh_type


def _validate_mesh_types(mesh_types: Iterable[str]) -> tuple[str, ...]:
    mesh_types = tuple(str(mesh_type) for mesh_type in mesh_types)
    if not mesh_types:
        raise ValueError("mesh_types must contain at least one mesh type.")
    invalid_mesh_types = sorted(set(mesh_types) - set(MESH_TYPES))
    if invalid_mesh_types:
        raise ValueError(
            f"mesh_types contains invalid values {invalid_mesh_types}; "
            f"expected values from {MESH_TYPES}."
        )
    return mesh_types


def _validate_principal_radii(principal_radii: Iterable[int]) -> tuple[int, ...]:
    validated_radii = []
    for radius in principal_radii:
        if not float(radius).is_integer():
            raise ValueError("principal_radii must contain integer values.")
        validated_radii.append(int(radius))
    if not validated_radii:
        raise ValueError("principal_radii must contain at least one radius.")
    return tuple(validated_radii)


def _validate_percentiles(percentiles: Iterable[float]) -> NDArray[np.float64]:
    percentiles = np.asarray(tuple(percentiles), dtype=float)
    if percentiles.size == 0:
        raise ValueError("percentiles must contain at least one value.")
    if not np.all(np.isfinite(percentiles)):
        raise ValueError("percentiles must contain only finite values.")
    if np.any((percentiles < 0.0) | (percentiles > 100.0)):
        raise ValueError("percentiles must lie in the interval [0, 100].")
    return percentiles


def _percentiles_path(output_dir: Path, mesh_type: str) -> Path:
    return output_dir / f"{mesh_type}_curvature_percentiles.csv"


def _metadata_path(output_dir: Path, mesh_type: str) -> Path:
    return output_dir / f"{mesh_type}_curvature_percentiles_metadata.json"


if __name__ == "__main__":
    output_dir = Path("curvature_percentiles")
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])

    compute_and_save_curvature_percentiles(
        data_dir=data_dir,
        output_dir=output_dir,
        mesh_types=MESH_TYPES,
        spine_file_nums=DSFiles.LARGE_FILE_NUMS,
        principal_radii=range(2, 20),
        percentiles=np.arange(0.25, 100.25, 0.25),
    )
