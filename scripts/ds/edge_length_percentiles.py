from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import trimesh
from numpy.typing import NDArray

from constants.data_file_information import DSFiles

MESH_TYPES = ("original", "smooth", "smooth_resized")

DEFAULT_OUTPUT_DIR = Path("edge_length_percentiles")
DEFAULT_PERCENTILES = np.arange(0.25, 100.25, 0.25)


def compute_and_save_edge_length_percentiles(
    data_dir: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    spine_file_nums: Iterable[str],
    mesh_types: Iterable[str] = MESH_TYPES,
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
) -> dict[str, object]:
    """
    Compute edge-length percentiles across included dendritic spine meshes.

    Edge lengths depend only on the mesh geometry, so all requested mesh types
    are saved as columns in one CSV.
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    mesh_types = _validate_mesh_types(mesh_types)
    spine_file_nums = tuple(str(file_num) for file_num in spine_file_nums)
    percentiles = _validate_percentiles(percentiles)

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [{"percentile": float(percentile)} for percentile in percentiles]
    metadata_by_mesh_type = {}

    for mesh_type in mesh_types:
        edge_length_values: list[NDArray[np.float64]] = []
        mesh_metadata = {
            "included_file_nums": [],
            "included_mesh_count": 0,
            "value_count": 0,
        }

        for file_num in spine_file_nums:
            mesh = _load_spine_mesh(
                data_dir=data_dir,
                file_num=file_num,
                mesh_type=mesh_type,
            )

            edge_lengths = np.asarray(mesh.edges_unique_length, dtype=float)
            if edge_lengths.size == 0:
                raise ValueError(
                    f"No edge lengths found for {file_num!r} "
                    f"with mesh type {mesh_type!r}."
                )

            edge_length_values.append(edge_lengths)
            mesh_metadata["included_file_nums"].append(file_num)
            mesh_metadata["included_mesh_count"] += 1
            mesh_metadata["value_count"] += int(edge_lengths.size)

        if not edge_length_values:
            raise ValueError(f"No edge lengths found for mesh type {mesh_type!r}.")

        percentile_values = np.asarray(
            np.percentile(np.concatenate(edge_length_values), percentiles),
            dtype=float,
        )
        for row, percentile_value in zip(rows, percentile_values):
            row[mesh_type] = float(percentile_value)

        metadata_by_mesh_type[mesh_type] = mesh_metadata

    dataframe = pd.DataFrame(rows, columns=("percentile", *mesh_types)).set_index(
        "percentile"
    )
    dataframe.to_csv(_percentiles_path(output_dir))

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "mesh_types": list(mesh_types),
        "spine_file_nums": list(spine_file_nums),
        "percentiles": [float(percentile) for percentile in percentiles],
        "results": metadata_by_mesh_type,
    }
    with _metadata_path(output_dir).open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {"percentile_data": dataframe, "metadata": metadata}


def load_edge_length_percentiles(
    dir: Path | str = DEFAULT_OUTPUT_DIR,
):
    """
    Load saved dendritic spine edge-length percentile DataFrame and metadata.
    """
    output_dir = Path(dir)

    path = _percentiles_path(output_dir)
    if not path.exists():
        raise FileNotFoundError(f"No edge-length percentiles found at {path}.")

    dataframe = pd.read_csv(path)
    dataframe = dataframe.set_index("percentile")

    metadata_path = _metadata_path(output_dir)
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)
    else:
        metadata = None

    return {"percentile_data": dataframe, "metadata": metadata}


def determine_distance_range_from_edge_length_percentiles(
    mesh_type: str,
    edge_percentile: float = 95.0,
    edge_length_factor: float = 1.05,
    max_dist: float = 0.8,
    edge_length_percentiles_dir: Path | str = DEFAULT_OUTPUT_DIR,
) -> tuple[float, float]:
    """Select a distance range from saved cohort edge-length percentiles."""
    percentiles_df = load_edge_length_percentiles(
        dir=edge_length_percentiles_dir,
    )["percentile_data"]

    if mesh_type not in percentiles_df.columns:
        raise ValueError(f"No edge-length values found for mesh_type {mesh_type!r}.")

    percentile = float(edge_percentile)
    if percentile not in percentiles_df.index:
        raise ValueError(f"Percentile {percentile} was not found.")

    min_distance = (
        float(percentiles_df.loc[percentile, mesh_type]) * edge_length_factor
    )
    return (min_distance, max_dist)


def _load_spine_mesh(
    data_dir: Path,
    file_num: str,
    mesh_type: str,
) -> trimesh.Trimesh:
    path = _spine_mesh_path(
        data_dir=data_dir,
        file_num=file_num,
        mesh_type=mesh_type,
    )
    mesh = trimesh.load_mesh(path)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"Expected a Trimesh loaded from {path}; got {type(mesh)!r}.")
    return mesh


def _spine_mesh_path(data_dir: Path, file_num: str, mesh_type: str) -> Path:
    _validate_mesh_type(mesh_type)
    if mesh_type == "smooth_resized":
        return (
            data_dir
            / f"neuropil_recon_1_resized/{file_num}/data_org/{file_num}.obj"
        )
    if mesh_type == "smooth":
        return data_dir / f"neuropil_recon_1/{file_num}/data_smooth/{file_num}.obj"
    return data_dir / f"neuropil_recon_1/{file_num}/data_org/{file_num}.obj"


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


def _validate_percentiles(percentiles: Iterable[float]) -> NDArray[np.float64]:
    percentiles = np.asarray(tuple(percentiles), dtype=float)
    if percentiles.size == 0:
        raise ValueError("percentiles must contain at least one value.")
    if not np.all(np.isfinite(percentiles)):
        raise ValueError("percentiles must contain only finite values.")
    if np.any((percentiles < 0.0) | (percentiles > 100.0)):
        raise ValueError("percentiles must lie in the interval [0, 100].")
    return percentiles


def _percentiles_path(output_dir: Path) -> Path:
    return output_dir / "edge_length_percentiles.csv"


def _metadata_path(output_dir: Path) -> Path:
    return output_dir / "edge_length_percentiles_metadata.json"


if __name__ == "__main__":
    output_dir = Path("edge_length_percentiles")
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])

    compute_and_save_edge_length_percentiles(
        data_dir=data_dir,
        output_dir=output_dir,
        mesh_types=MESH_TYPES,
        spine_file_nums=DSFiles.LARGE_FILE_NUMS,
        percentiles=np.arange(0.25, 100.25, 0.25),
    )
