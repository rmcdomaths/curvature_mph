"""Localize dendritic-spine annotations in degree-0 bifiltration slices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from constants.bifiltration_types import SimplicialBifiltration
from constants.ds.hilbert_count_config import DSHilbertCountConfiguration
from constants.specifications import PresetFiltrationSpecifications
from preprocess.bio_data import TDS
from tda.bifiltration_slices import bifiltration_masks
from tda.filtrations import TFiltration


@dataclass(frozen=True)
class DendriteAnnotations:
    """PSD locations and inclusion decisions pooled across annotation trials."""

    table: pd.DataFrame
    trial_counts: tuple[int, ...]
    paths: tuple[Path, ...]
    discarded_ids_by_trial: dict[str, list[str]]


@dataclass(frozen=True)
class LocalizedSlice:
    """Degree-0 components and annotation matches at one bifiltration grade."""

    label: str
    distance_threshold: float
    curvature_threshold: float
    vertex_mask: np.ndarray
    edge_mask: np.ndarray
    triangle_mask: np.ndarray
    vertex_component: np.ndarray
    annotated_component_ids: tuple[int, ...]
    annotation_matches: tuple[dict[str, object], ...]

    @property
    def component_count(self) -> int:
        return int(np.unique(self.vertex_component[self.vertex_mask]).size)

    @property
    def matched_component_count(self) -> int:
        return len(self.annotated_component_ids)

    @property
    def localized_psd_count(self) -> int:
        return sum(bool(match["matched"]) for match in self.annotation_matches)

    @property
    def unmarked_component_count(self) -> int:
        return self.component_count - self.matched_component_count


def load_dendrite_annotations(
    data_dir: Path,
    file_num: str,
) -> DendriteAnnotations:
    """Pool median PSD locations and inclusion decisions from four trials."""
    coordinate_columns = [f"psd_az_loc_{axis}" for axis in "xyz"]
    trial_frames = []
    paths = tuple(
        data_dir / f"spine_head_analysis.trial_{trial}.csv"
        for trial in range(1, 5)
    )
    discarded_ids_by_trial = {}

    for trial, path in enumerate(paths, start=1):
        frame = pd.read_csv(path, usecols=["sy", *coordinate_columns, "exclude"])
        frame = frame.loc[frame["sy"].astype(str).str[:4].eq(file_num)].copy()
        synapse_mask = frame["sy"].astype(str).str.contains("_sy", regex=False)
        discarded_ids_by_trial[str(trial)] = sorted(
            frame.loc[~synapse_mask, "sy"].astype(str)
        )
        frame = frame.loc[synapse_mask].copy()
        if frame["sy"].duplicated().any():
            raise ValueError(f"Duplicate {file_num} synapse IDs in {path}.")
        frame["trial"] = trial
        frame["included"] = ~frame["exclude"]
        trial_frames.append(frame)

    combined = pd.concat(trial_frames, ignore_index=True)
    if combined.empty:
        raise ValueError(f"No synapse annotations found for {file_num}.")
    if any(group["trial"].nunique() != 4 for _, group in combined.groupby("sy")):
        raise ValueError(f"Every {file_num} synapse ID must occur in all four trials.")

    rows = []
    for synapse_id, group in combined.groupby("sy", sort=True):
        coordinates = group[coordinate_columns].to_numpy(dtype=float)
        coordinates = coordinates[
            np.all(np.isfinite(coordinates), axis=1)
            & np.any(coordinates != 0.0, axis=1)
        ]
        if not len(coordinates):
            raise ValueError(f"No finite PSD coordinates found for {synapse_id}.")
        x, y, z = np.median(coordinates, axis=0)
        rows.append(
            {
                "synapse_id": str(synapse_id),
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "included_trial_count": int(group["included"].sum()),
            }
        )

    return DendriteAnnotations(
        table=pd.DataFrame(rows),
        trial_counts=tuple(int(frame["included"].sum()) for frame in trial_frames),
        paths=paths,
        discarded_ids_by_trial=discarded_ids_by_trial,
    )


def load_dendrite_filtration(
    *,
    data_dir: Path,
    file_num: str,
    configuration: DSHilbertCountConfiguration,
) -> tuple[TDS, TFiltration]:
    """Construct the configured geodesic-curvature bifiltration."""
    if configuration.distance_filtration != "geodesic":
        raise ValueError("Component localization requires geodesic distance.")
    tds = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=None,
        mesh_type=configuration.mesh_type,
        principal_radius=configuration.principal_radius,
        load_spine_counts=False,
    )
    specification = PresetFiltrationSpecifications(
        distance_filtration=configuration.distance_filtration,
        curvature_type=configuration.curvature_type,
        curvature_filtration=configuration.curvature_filtration,
    ).get(data_type="DS")
    return tds, TFiltration(t_bio_data=tds, filtration_specification=specification)


def _component_labels(
    vertex_count: int,
    edges: np.ndarray,
    vertex_mask: np.ndarray,
    edge_mask: np.ndarray,
) -> np.ndarray:
    parent = np.arange(vertex_count, dtype=int)
    rank = np.zeros(vertex_count, dtype=np.int8)

    def find(vertex: int) -> int:
        root = vertex
        while parent[root] != root:
            root = int(parent[root])
        while parent[vertex] != vertex:
            parent[vertex], vertex = root, int(parent[vertex])
        return root

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left == right:
            return
        if rank[left] < rank[right]:
            left, right = right, left
        parent[right] = left
        if rank[left] == rank[right]:
            rank[left] += 1

    for left, right in edges[edge_mask]:
        union(int(left), int(right))

    labels = np.full(vertex_count, -1, dtype=int)
    active_vertices = np.flatnonzero(vertex_mask)
    roots = np.fromiter(
        (find(int(vertex)) for vertex in active_vertices),
        dtype=int,
        count=len(active_vertices),
    )
    labels[active_vertices] = np.unique(roots, return_inverse=True)[1]
    return labels


def localize_slice(
    *,
    label: str,
    bifiltration: SimplicialBifiltration,
    distance_threshold: float,
    curvature_threshold: float,
    curvature_filtration: str,
    annotations: pd.DataFrame,
    annotation_match_distance: float,
) -> LocalizedSlice:
    """Match included PSD locations to selected degree-0 components."""
    if curvature_filtration not in {"superlevel", "sublevel"}:
        raise ValueError("curvature_filtration must be superlevel or sublevel.")
    bifiltration_curvature = (
        -curvature_threshold
        if curvature_filtration == "superlevel"
        else curvature_threshold
    )
    vertex_mask, edge_mask, triangle_mask = bifiltration_masks(
        bifiltration,
        curvature_coordinate=bifiltration_curvature,
        distance_threshold=distance_threshold,
    )
    vertices = np.asarray(bifiltration.V, dtype=float)
    vertex_component = _component_labels(
        len(vertices),
        np.asarray(bifiltration.E, dtype=int),
        vertex_mask,
        edge_mask,
    )
    active_vertex_indices = np.flatnonzero(vertex_mask)
    active_vertices = vertices[active_vertex_indices]
    matches = []
    annotated_component_ids = set()

    for annotation in annotations.loc[
        annotations["included_trial_count"] > 0
    ].itertuples(index=False):
        if len(active_vertices):
            distances = np.linalg.norm(
                active_vertices - (annotation.x, annotation.y, annotation.z),
                axis=1,
            )
            nearest_local_index = int(np.argmin(distances))
            nearest_distance = float(distances[nearest_local_index])
            nearest_vertex = int(active_vertex_indices[nearest_local_index])
            component_id = int(vertex_component[nearest_vertex])
            matched = nearest_distance <= annotation_match_distance
        else:
            nearest_vertex = nearest_distance = component_id = None
            matched = False
        if matched:
            annotated_component_ids.add(component_id)
        matches.append(
            {
                "synapse_id": annotation.synapse_id,
                "included_trial_count": int(annotation.included_trial_count),
                "nearest_selected_vertex": nearest_vertex,
                "nearest_selected_vertex_distance": nearest_distance,
                "component_id": component_id if matched else None,
                "matched": bool(matched),
            }
        )

    return LocalizedSlice(
        label=label,
        distance_threshold=float(distance_threshold),
        curvature_threshold=float(curvature_threshold),
        vertex_mask=vertex_mask,
        edge_mask=edge_mask,
        triangle_mask=triangle_mask,
        vertex_component=vertex_component,
        annotated_component_ids=tuple(sorted(annotated_component_ids)),
        annotation_matches=tuple(matches),
    )


def slice_metadata(localized_slice: LocalizedSlice) -> dict[str, object]:
    """Return the reproducible component and annotation-match summary."""
    return {
        "label": localized_slice.label,
        "distance_threshold": localized_slice.distance_threshold,
        "curvature_threshold": localized_slice.curvature_threshold,
        "component_count": localized_slice.component_count,
        "components_with_included_psd_marker": (
            localized_slice.matched_component_count
        ),
        "components_without_included_psd_marker": (
            localized_slice.unmarked_component_count
        ),
        "included_psd_markers_localized": localized_slice.localized_psd_count,
        "included_psd_markers_missed": (
            len(localized_slice.annotation_matches)
            - localized_slice.localized_psd_count
        ),
        "annotation_matches": list(localized_slice.annotation_matches),
    }
