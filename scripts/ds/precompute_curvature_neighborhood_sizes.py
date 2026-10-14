"""Tabulate the physical support of principal-curvature neighborhoods.

Run from the repository root:
    DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
        ./.venv/bin/python -m scripts.ds.precompute_curvature_neighborhood_sizes

The default analyzes all three mesh types, saving each in its own subdirectory.
Set CURVATURE_NEIGHBORHOOD_MESH_TYPES to a comma-separated subset to run only
selected types. Existing legacy original-only files in the parent directory
are left untouched. Rerunning a mesh type regenerates its subdirectory artifacts.
This diagnostic includes radii 2-27 for original and smooth, and 2-8 for
smooth_resized, independently of the Hilbert-count sensitivity grid.
Diameter is the maximum edge-length-weighted shortest-path distance between
fitting vertices, with paths allowed to traverse the full mesh graph. It is
an edge-constrained surface distance, not straight-line width.
Diameters retain input mesh-coordinate units; verify those units before comparing
with a biological diameter in micrometers. No physical rescaling is applied.

Vertices are sampled uniformly without replacement across each entire mesh,
not specifically at spine heads. The same sample is used for every radius.
summary.csv equally averages per-dendrite means; per_dendrite.csv and
metadata.json retain the input identities, sample indices, and settings.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import PRINCIPAL_RADII_BY_MESH
from constants.ds.paths import DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR
from preprocess.curvature_neighborhoods import curvature_neighborhood_diameters


MESH_TYPES = ("original", "smooth", "smooth_resized")
# Preserve this diagnostic's ranges independently of sensitivity-grid changes.
NEIGHBORHOOD_RADII_BY_MESH = {
    "original": range(2, 28),
    "smooth": range(2, 28),
    "smooth_resized": range(2, 9),
}
SAMPLE_SIZE = 256
RANDOM_SEED = 0
COORDINATE_UNITS = "mesh_coordinate_units"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_and_save_curvature_neighborhood_sizes(
    data_dir: Path | str,
    output_dir: Path | str = DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR,
    *,
    file_nums: Iterable[str],
    mesh_types: Iterable[str] = MESH_TYPES,
    sample_size: int = SAMPLE_SIZE,
    random_seed: int = RANDOM_SEED,
    coordinate_units: str = COORDINATE_UNITS,
) -> pd.DataFrame:
    """Save one diameter measurement, per-dendrite means, and cohort means.

    Sample up to sample_size vertices per mesh using a fresh PCG64 generator
    with random_seed for each mesh. Adding meshes does not change earlier samples.
    A sampled neighborhood with fewer than six vertices fails explicitly rather
    than silently excluding it. coordinate_units labels inputs, without conversion.
    """
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    file_nums, mesh_types = tuple(file_nums), tuple(mesh_types)
    if not file_nums or len(set(file_nums)) != len(file_nums):
        raise ValueError("Supply a nonempty cohort without duplicate file numbers.")
    if not mesh_types or len(set(mesh_types)) != len(mesh_types):
        raise ValueError("Supply nonempty, distinct mesh types.")
    if set(mesh_types) - PRINCIPAL_RADII_BY_MESH.keys():
        raise ValueError("Unknown mesh type.")
    if not isinstance(sample_size, int) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")
    if not coordinate_units:
        raise ValueError("Supply the input coordinate-unit label.")

    mesh_locations = {
        "original": ("neuropil_recon_1", "data_org"),
        "smooth": ("neuropil_recon_1", "data_smooth"),
        "smooth_resized": ("neuropil_recon_1_resized", "data_org"),
    }
    rows = []
    inputs = []
    for mesh_type in mesh_types:
        radii = tuple(NEIGHBORHOOD_RADII_BY_MESH[mesh_type])
        directory, variant = mesh_locations[mesh_type]
        for file_num in file_nums:
            path = data_dir / directory / file_num / variant / f"{file_num}.obj"
            # Match the existing TDS mesh loader's processing convention.
            mesh = trimesh.load_mesh(path)
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
                raise ValueError(f"Expected a nonempty triangle mesh at {path}.")
            vertices = np.asarray(mesh.vertices, dtype=float)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            vertex_indices = np.sort(
                np.random.Generator(np.random.PCG64(random_seed)).choice(
                    len(vertices), size=min(sample_size, len(vertices)), replace=False
                )
            )
            measurements = curvature_neighborhood_diameters(
                vertices, faces, principal_radii=radii, vertex_indices=vertex_indices
            )
            for radius, diameters in measurements.items():
                rows.append({
                    "mesh_type": mesh_type,
                    "file_num": file_num,
                    "principal_radius": radius,
                    "sampled_vertex_count": len(vertex_indices),
                    "mean_neighborhood_diameter": float(diameters.mean()),
                })
            inputs.append({
                "mesh_type": mesh_type,
                "file_num": file_num,
                "path": str(path.resolve()),
                "sha256": _sha256(path),
                "vertex_count": len(vertices),
                "face_count": len(faces),
                "sampled_vertex_indices": vertex_indices.tolist(),
            })
            print(f"Measured {mesh_type}/{file_num}: {len(vertex_indices)} vertices", flush=True)

    per_dendrite = pd.DataFrame(rows)
    summary = per_dendrite.groupby(
        ["mesh_type", "principal_radius"], sort=False, as_index=False
    ).agg(
        dendrite_count=("file_num", "size"),
        mean_neighborhood_diameter=("mean_neighborhood_diameter", "mean"),
    )
    repository_root = Path(__file__).resolve().parents[2]
    source_paths = (
        "preprocess/curvature_neighborhoods.py",
        "scripts/ds/precompute_curvature_neighborhood_sizes.py",
        "constants/ds/hilbert_count_config.py",
        "constants/data_file_information.py",
    )
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "coordinate_units": coordinate_units,
        "coordinate_rescaling": None,
        "measurement": "maximum edge-length-weighted graph shortest-path distance between fitting vertices",
        "path_domain": "full mesh graph; intermediate vertices need not be fitting vertices",
        "edge_weights": "Euclidean length of each unique mesh edge in input coordinate units",
        "diameter_algorithm": "Dijkstra shortest paths with exact eccentricity bounds; no double-sweep approximation",
        "neighborhood": "k-ring including center; positive normal-dot filter adopted only if >=6 vertices remain",
        "principal_radius_units": "mesh-edge hops",
        "normal_weighting": "libigl default (area)",
        "sampling_population": "all mesh vertices; uniform without replacement",
        "sample_size": sample_size,
        "random_seed": random_seed,
        "random_generator": "numpy PCG64; reset to the same seed for each mesh",
        "aggregation": "mean over sampled vertices, then equal-weight mean over dendrites",
        "mesh_loading": "trimesh.load_mesh with default processing; no coordinate rescaling",
        "file_nums": list(file_nums),
        "principal_radii_by_mesh": {
            mesh_type: list(NEIGHBORHOOD_RADII_BY_MESH[mesh_type]) for mesh_type in mesh_types
        },
        "software_versions": {
            name: version(name) for name in ("numpy", "scipy", "pandas", "trimesh", "libigl")
        },
        "source_sha256": {name: _sha256(repository_root / name) for name in source_paths},
        "inputs": inputs,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_dendrite.to_csv(output_dir / "per_dendrite.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    mesh_types = tuple(
        value.strip()
        for value in os.environ.get(
            "CURVATURE_NEIGHBORHOOD_MESH_TYPES", ",".join(MESH_TYPES)
        ).split(",")
    )
    if len(set(mesh_types)) != len(mesh_types) or set(mesh_types) - set(MESH_TYPES):
        raise ValueError("Select distinct mesh types from " + ", ".join(MESH_TYPES))
    for mesh_type in mesh_types:
        summary = compute_and_save_curvature_neighborhood_sizes(
            data_dir=Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]),
            output_dir=DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR / mesh_type,
            file_nums=DSFiles.LARGE_FILE_NUMS,
            mesh_types=(mesh_type,),
            sample_size=SAMPLE_SIZE,
            random_seed=RANDOM_SEED,
            coordinate_units=COORDINATE_UNITS,
        )
        print(summary.to_string(index=False), flush=True)
