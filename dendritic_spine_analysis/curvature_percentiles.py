from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from preprocess.bio_data import TDS


CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
MESH_TYPES = ("original", "smooth", "smooth_resized")
SPINE_FILE_NUMS = tuple(f"d{number:03d}" for number in range(0, 152))

DEFAULT_DATA_DIR = Path(
    "/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected"
)
DEFAULT_OUTPUT_DIR = Path("dendritic_spine_analysis/curvature_percentiles")
DEFAULT_PERCENTILES = np.arange(0.25, 100.25, 0.25)


def compute_and_save_curvature_percentiles(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    mesh_types: Iterable[str] = MESH_TYPES,
    spine_file_nums: Iterable[str] = SPINE_FILE_NUMS,
    principal_radii: Iterable[int] = range(2, 13),
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
    minimum_mesh_vertices: int = 100,
    skip_failed: bool = True,
) -> dict[str, object]:
    """
    Compute curvature percentiles across all included dendritic spine meshes.

    For each mesh type and principal radius, curvature arrays are concatenated
    across all loaded spine meshes with at least `minimum_mesh_vertices`
    vertices. One CSV is saved per mesh type, plus a JSON metadata file.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    mesh_types = _validate_mesh_types(mesh_types)
    spine_file_nums = tuple(str(file_num) for file_num in spine_file_nums)
    principal_radii = _validate_principal_radii(principal_radii)
    percentiles = _validate_percentiles(percentiles)
    minimum_mesh_vertices = _validate_minimum_mesh_vertices(minimum_mesh_vertices)

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "mesh_types": list(mesh_types),
        "spine_file_nums": list(spine_file_nums),
        "principal_radii": list(principal_radii),
        "percentiles": [float(percentile) for percentile in percentiles],
        "minimum_mesh_vertices": minimum_mesh_vertices,
        "skip_failed": bool(skip_failed),
        "curvature_types": list(CURVATURE_TYPES),
        "results": {},
    }

    percentile_dataframes = {}
    for mesh_type in mesh_types:
        rows = []
        mesh_metadata = {}

        for principal_radius in principal_radii:
            curvature_values = {curvature_type: [] for curvature_type in CURVATURE_TYPES}
            radius_metadata = {
                "included_file_nums": [],
                "excluded_file_nums": [],
                "failed_file_nums": {},
                "included_mesh_count": 0,
                "excluded_mesh_count": 0,
                "failed_mesh_count": 0,
                "finite_value_counts": {
                    curvature_type: 0 for curvature_type in CURVATURE_TYPES
                },
                "empty_curvature_types": [],
            }

            for file_num in spine_file_nums:
                try:
                    tds = TDS(
                        file_num=file_num,
                        data_dir=data_dir,
                        save_dir=output_dir,
                        mesh_type=mesh_type,
                        principal_radius=principal_radius,
                    )
                except Exception as exc:
                    if not skip_failed:
                        raise
                    radius_metadata["failed_file_nums"][file_num] = repr(exc)
                    radius_metadata["failed_mesh_count"] += 1
                    continue

                vertex_count = int(len(tds.mesh.vertices))
                if vertex_count < minimum_mesh_vertices:
                    radius_metadata["excluded_file_nums"].append(
                        {"file_num": file_num, "vertex_count": vertex_count}
                    )
                    radius_metadata["excluded_mesh_count"] += 1
                    continue

                radius_metadata["included_file_nums"].append(file_num)
                radius_metadata["included_mesh_count"] += 1

                for curvature_type in CURVATURE_TYPES:
                    values = np.asarray(tds.curvatures[curvature_type], dtype=float)
                    finite_values = values[np.isfinite(values)]
                    if finite_values.size > 0:
                        curvature_values[curvature_type].append(finite_values)
                        radius_metadata["finite_value_counts"][curvature_type] += int(
                            finite_values.size
                        )

            percentile_values_by_type = {}
            for curvature_type in CURVATURE_TYPES:
                if curvature_values[curvature_type]:
                    concatenated_values = np.concatenate(curvature_values[curvature_type])
                    percentile_values_by_type[curvature_type] = np.percentile(
                        concatenated_values, percentiles
                    )
                else:
                    percentile_values_by_type[curvature_type] = np.full(
                        percentiles.shape, np.nan
                    )
                    radius_metadata["empty_curvature_types"].append(curvature_type)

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

        percentile_dataframes[mesh_type] = dataframe
        metadata["results"][mesh_type] = mesh_metadata

    metadata_path = output_dir / "curvature_percentiles_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {"percentiles": percentile_dataframes, "metadata": metadata}


def load_curvature_percentiles(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> dict[str, object]:
    """
    Load saved dendritic spine curvature percentile DataFrames and metadata.
    """
    output_dir = Path(output_dir)
    percentile_dataframes = {}

    for path in sorted(output_dir.glob("*_curvature_percentiles.csv")):
        mesh_type = path.name.removesuffix("_curvature_percentiles.csv")
        dataframe = pd.read_csv(path)
        dataframe = dataframe.set_index(["principal_radius", "percentile"])
        percentile_dataframes[mesh_type] = dataframe

    metadata_path = output_dir / "curvature_percentiles_metadata.json"
    metadata = None
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)

    return {"percentiles": percentile_dataframes, "metadata": metadata}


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


def _validate_percentiles(percentiles: Iterable[float]) -> np.ndarray:
    percentiles = np.asarray(tuple(percentiles), dtype=float)
    if percentiles.size == 0:
        raise ValueError("percentiles must contain at least one value.")
    if not np.all(np.isfinite(percentiles)):
        raise ValueError("percentiles must contain only finite values.")
    if np.any((percentiles < 0.0) | (percentiles > 100.0)):
        raise ValueError("percentiles must lie in the interval [0, 100].")
    return percentiles


def _validate_minimum_mesh_vertices(minimum_mesh_vertices: int) -> int:
    if not float(minimum_mesh_vertices).is_integer():
        raise ValueError("minimum_mesh_vertices must be an integer value.")
    minimum_mesh_vertices = int(minimum_mesh_vertices)
    if minimum_mesh_vertices < 0:
        raise ValueError("minimum_mesh_vertices must be nonnegative.")
    return minimum_mesh_vertices


def _percentiles_path(output_dir: Path, mesh_type: str) -> Path:
    return output_dir / f"{mesh_type}_curvature_percentiles.csv"
