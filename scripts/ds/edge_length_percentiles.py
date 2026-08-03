from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import trimesh
from numpy.typing import NDArray


MESH_TYPES = ("original", "smooth", "smooth_resized")
SPINE_FILE_NUMS = tuple(f"d{number:03d}" for number in range(0, 152))

DEFAULT_OUTPUT_DIR = Path("edge_length_percentiles")
DEFAULT_PERCENTILES = np.arange(0.25, 100.25, 0.25)


def compute_and_save_edge_length_percentiles(
    data_dir: Path | str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    *,
    mesh_types: Iterable[str] = MESH_TYPES,
    spine_file_nums: Iterable[str] = SPINE_FILE_NUMS,
    percentiles: Iterable[float] = DEFAULT_PERCENTILES,
    minimum_mesh_vertices: int = 100,
    skip_failed: bool = True,
):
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
    minimum_mesh_vertices = _validate_minimum_mesh_vertices(minimum_mesh_vertices)

    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [{"percentile": float(percentile)} for percentile in percentiles]
    metadata_by_mesh_type = {}

    for mesh_type in mesh_types:
        edge_length_values: list[NDArray[np.float64]] = []
        mesh_metadata = {
            "included_file_nums": [],
            "excluded_file_nums": [],
            "failed_file_nums": {},
            "included_mesh_count": 0,
            "excluded_mesh_count": 0,
            "failed_mesh_count": 0,
            "value_count": 0,
        }

        for file_num in spine_file_nums:
            try:
                mesh = _load_spine_mesh(
                    data_dir=data_dir,
                    file_num=file_num,
                    mesh_type=mesh_type,
                )
            except Exception as exc:
                if not skip_failed:
                    raise
                mesh_metadata["failed_file_nums"][file_num] = repr(exc)
                mesh_metadata["failed_mesh_count"] += 1
                continue

            vertex_count = int(len(mesh.vertices))
            if vertex_count < minimum_mesh_vertices:
                mesh_metadata["excluded_file_nums"].append(
                    {"file_num": file_num, "vertex_count": vertex_count}
                )
                mesh_metadata["excluded_mesh_count"] += 1
                continue

            edge_lengths = np.asarray(mesh.edges_unique_length, dtype=float)
            if edge_lengths.size == 0:
                mesh_metadata["excluded_file_nums"].append(
                    {
                        "file_num": file_num,
                        "vertex_count": vertex_count,
                        "reason": "no edge lengths",
                    }
                )
                mesh_metadata["excluded_mesh_count"] += 1
                continue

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
        "minimum_mesh_vertices": minimum_mesh_vertices,
        "skip_failed": bool(skip_failed),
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


def _validate_minimum_mesh_vertices(minimum_mesh_vertices: int) -> int:
    if not float(minimum_mesh_vertices).is_integer():
        raise ValueError("minimum_mesh_vertices must be an integer value.")
    minimum_mesh_vertices = int(minimum_mesh_vertices)
    if minimum_mesh_vertices < 0:
        raise ValueError("minimum_mesh_vertices must be nonnegative.")
    return minimum_mesh_vertices


def _percentiles_path(output_dir: Path) -> Path:
    return output_dir / "edge_length_percentiles.csv"


def _metadata_path(output_dir: Path) -> Path:
    return output_dir / "edge_length_percentiles_metadata.json"


if __name__ == "__main__":
    output_dir = Path("edge_length_percentiles")
    data_dir = Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected")

    compute_and_save_edge_length_percentiles(
        data_dir=data_dir,
        output_dir=output_dir,
        mesh_types=MESH_TYPES,
        spine_file_nums=SPINE_FILE_NUMS,
        percentiles=np.arange(0.25, 100.25, 0.25),
        minimum_mesh_vertices=100,
        skip_failed=True,
    )
