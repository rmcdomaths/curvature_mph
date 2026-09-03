"""Show why a correct component count need not identify the correct spines.

The figure overlays PSD/synapse coordinates from four annotation trials on
d009 and compares two degree-0 bifiltration slices.  One slice retains every
included PSD location.  The other has exactly as many connected components as
included PSD locations but misses several of those locations while retaining
components without nearby markers.

Components without a nearby marker are descriptive geometric candidates, not
confirmed nonsynaptic protrusions.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

# Direct execution adds only this subdirectory to sys.path.
if not __package__:
    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.specifications import PresetFiltrationSpecifications
from plot.plot_filtrations import bifiltration_masks
from plot.plot_meshes import plot_mesh_surface, set_3d_axes_equal, style_3d_mesh_axis
from preprocess.bio_data import TDS
from tda.filtrations import TFiltration


FILE_NUM = "d009"
ANNOTATED_COMPONENT_COLOR = "#277da1"
NO_MARKER_COMPONENT_COLOR = "#e76f51"
ANNOTATION_MARKER_COLOR = "#f4c430"
PERSPECTIVE_FOCAL_LENGTH = 1.25
SURFACE_LIGHT_DIRECTION = (-0.35, -0.55, 0.75)


@dataclass(frozen=True)
class LocalizedSlice:
    """One bifiltration grade and its localized degree-0 components."""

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
    def localized_psd_count(self) -> int:
        return int(sum(bool(match["matched"]) for match in self.annotation_matches))

    @property
    def unmarked_component_count(self) -> int:
        component_ids = set(
            int(value) for value in np.unique(self.vertex_component[self.vertex_mask])
        )
        return len(component_ids - set(self.annotated_component_ids))


def _boolean_exclude(values: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)
    normalized = values.astype(str).str.strip().str.lower()
    if not normalized.isin({"true", "false"}).all():
        raise ValueError("Annotation exclude values must be boolean.")
    return normalized.eq("true")


def _load_d009_annotations(
    data_dir: Path,
) -> tuple[pd.DataFrame, tuple[int, ...], tuple[Path, ...]]:
    """Combine PSD locations and inclusion decisions across four trials."""
    coordinate_columns = tuple(f"psd_az_loc_{axis}" for axis in "xyz")
    trial_frames = []
    annotation_paths = []
    for trial in range(1, 5):
        path = data_dir / f"spine_head_analysis.trial_{trial}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Annotation trial not found: {path}")
        annotation_paths.append(path)
        frame = pd.read_csv(path, usecols=["sy", *coordinate_columns, "exclude"])
        frame = frame.loc[frame["sy"].astype(str).str[:4].eq(FILE_NUM)].copy()
        if frame["sy"].duplicated().any():
            raise ValueError(f"Duplicate d009 synapse IDs in {path}.")
        frame["trial"] = trial
        frame["included"] = ~_boolean_exclude(frame["exclude"])
        trial_frames.append(frame)

    combined = pd.concat(trial_frames, ignore_index=True)
    expected_trials = set(range(1, 5))
    if any(set(group["trial"]) != expected_trials for _, group in combined.groupby("sy")):
        raise ValueError("Every d009 synapse ID must occur in all four trials.")

    rows = []
    for synapse_id, group in combined.groupby("sy", sort=True):
        coordinates = group[list(coordinate_columns)].to_numpy(dtype=float)
        valid_coordinates = np.all(np.isfinite(coordinates), axis=1) & np.any(
            coordinates != 0.0,
            axis=1,
        )
        if not np.any(valid_coordinates):
            raise ValueError(f"No finite PSD coordinates found for {synapse_id}.")
        x, y, z = np.median(coordinates[valid_coordinates], axis=0)
        rows.append(
            {
                "synapse_id": str(synapse_id),
                "x": float(x),
                "y": float(y),
                "z": float(z),
                "included_trial_count": int(group["included"].sum()),
            }
        )

    annotations = pd.DataFrame(rows)
    trial_counts = tuple(int(frame["included"].sum()) for frame in trial_frames)
    return annotations, trial_counts, tuple(annotation_paths)


def _load_d009_filtration(
    *,
    data_dir: Path,
    configuration: DSHilbertCountConfiguration,
) -> tuple[TDS, TFiltration]:
    """Construct the configured geodesic-curvature bifiltration for d009."""
    if configuration.distance_filtration != "geodesic":
        raise ValueError("This localized slice figure requires geodesic distance.")
    tds = TDS(
        file_num=FILE_NUM,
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
    *,
    vertex_count: int,
    edges: np.ndarray,
    vertex_mask: np.ndarray,
    edge_mask: np.ndarray,
) -> np.ndarray:
    """Label connected components of the selected one-skeleton."""
    parent = np.arange(vertex_count, dtype=int)
    rank = np.zeros(vertex_count, dtype=np.int8)

    def find(vertex: int) -> int:
        root = vertex
        while parent[root] != root:
            root = int(parent[root])
        while parent[vertex] != vertex:
            next_vertex = int(parent[vertex])
            parent[vertex] = root
            vertex = next_vertex
        return root

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root == right_root:
            return
        if rank[left_root] < rank[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        if rank[left_root] == rank[right_root]:
            rank[left_root] += 1

    for left, right in edges[edge_mask]:
        union(int(left), int(right))

    labels = np.full(vertex_count, -1, dtype=int)
    active_vertices = np.flatnonzero(vertex_mask)
    roots = np.fromiter(
        (find(int(vertex)) for vertex in active_vertices),
        dtype=int,
        count=len(active_vertices),
    )
    _, compact_labels = np.unique(roots, return_inverse=True)
    labels[active_vertices] = compact_labels
    return labels


def _localize_slice(
    *,
    label: str,
    bifiltration,
    distance_threshold: float,
    curvature_threshold: float,
    curvature_filtration: str,
    annotations: pd.DataFrame,
    annotation_match_distance: float,
) -> LocalizedSlice:
    """Localize selected components and included PSD markers at one grade."""
    if curvature_filtration == "superlevel":
        bifiltration_curvature = -float(curvature_threshold)
    elif curvature_filtration == "sublevel":
        bifiltration_curvature = float(curvature_threshold)
    else:
        raise ValueError("curvature_filtration must be superlevel or sublevel.")

    vertex_mask, edge_mask, triangle_mask = bifiltration_masks(
        bifiltration,
        c=bifiltration_curvature,
        r=float(distance_threshold),
    )
    vertices = np.asarray(bifiltration.V, dtype=float)
    edges = np.asarray(bifiltration.E, dtype=int)
    vertex_component = _component_labels(
        vertex_count=len(vertices),
        edges=edges,
        vertex_mask=vertex_mask,
        edge_mask=edge_mask,
    )

    active_vertex_indices = np.flatnonzero(vertex_mask)
    active_vertices = vertices[active_vertex_indices]
    if len(active_vertices) == 0:
        raise ValueError(f"The {label} slice contains no vertices.")

    annotation_matches = []
    annotated_component_ids = set()
    included_annotations = annotations.loc[annotations["included_trial_count"] > 0]
    for annotation in included_annotations.itertuples(index=False):
        point = np.asarray((annotation.x, annotation.y, annotation.z), dtype=float)
        distances = np.linalg.norm(active_vertices - point, axis=1)
        nearest_local_index = int(np.argmin(distances))
        nearest_distance = float(distances[nearest_local_index])
        nearest_vertex = int(active_vertex_indices[nearest_local_index])
        component_id = int(vertex_component[nearest_vertex])
        matched = nearest_distance <= annotation_match_distance
        if matched:
            annotated_component_ids.add(component_id)
        annotation_matches.append(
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
        annotation_matches=tuple(annotation_matches),
    )


def _style_mesh_axis(ax, vertices: np.ndarray, view: tuple[float, float]) -> None:
    set_3d_axes_equal(ax, vertices)
    ax.view_init(elev=float(view[0]), azim=float(view[1]))
    ax.set_proj_type("persp", focal_length=PERSPECTIVE_FOCAL_LENGTH)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=1.18)
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    style_3d_mesh_axis(ax, show_axes=False)


def _set_panel_heading(ax, *, title: str, subtitle: str) -> None:
    """Draw a short panel title with a smaller descriptive second line."""
    ax.set_title(
        title,
        fontsize=7.8,
        fontweight="semibold",
        pad=14,
    )
    ax.text2D(
        0.5,
        1.01,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.4,
        color="#3d3d3d",
    )


def _add_count_summary(
    ax,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
) -> None:
    """Place the component/annotation count inside the panel."""
    ax.text2D(
        0.5,
        0.015,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=6.2,
        linespacing=1.25,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": facecolor,
            "edgecolor": edgecolor,
            "linewidth": 0.7,
            "alpha": 0.97,
        },
        zorder=20,
    )


def _add_component_legend(ax) -> None:
    """Add a compact, self-contained legend to a filtration panel."""
    ax.legend(
        handles=[
            Patch(
                facecolor=ANNOTATED_COMPONENT_COLOR,
                label="Component with annotation",
            ),
            Patch(
                facecolor=NO_MARKER_COMPONENT_COLOR,
                label="Component without annotation",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor=ANNOTATION_MARKER_COLOR,
                markeredgecolor="#202020",
                markersize=6.0,
                label="Annotated spine location",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.035),
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#d6dce1",
        fontsize=5.65,
        handlelength=1.15,
        handletextpad=0.4,
        labelspacing=0.24,
        borderpad=0.38,
    )


def _projected_occlusion_mask(
    ax,
    *,
    mesh,
    coordinates: np.ndarray,
    depth_tolerance_fraction: float = 0.05,
) -> np.ndarray:
    """Identify markers hidden by a meaningfully nearer mesh surface.

    The calculation uses the same perspective projection as the rendered axis.
    A small relative depth tolerance prevents a marker lying on its own surface
    triangle from being classified as occluded because of numerical noise.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    if len(coordinates) == 0:
        return np.zeros(0, dtype=bool)

    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    projection = ax.get_proj()
    projected_vertices = np.column_stack(
        proj3d.proj_transform(
            vertices[:, 0],
            vertices[:, 1],
            vertices[:, 2],
            projection,
        )
    )
    projected_markers = np.column_stack(
        proj3d.proj_transform(
            coordinates[:, 0],
            coordinates[:, 1],
            coordinates[:, 2],
            projection,
        )
    )
    triangles = projected_vertices[faces]
    projected_depth_span = float(np.ptp(projected_vertices[:, 2]))
    depth_tolerance = depth_tolerance_fraction * projected_depth_span

    x1, y1 = triangles[:, 0, 0], triangles[:, 0, 1]
    x2, y2 = triangles[:, 1, 0], triangles[:, 1, 1]
    x3, y3 = triangles[:, 2, 0], triangles[:, 2, 1]
    denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    valid = np.abs(denominator) > np.finfo(float).eps
    safe_denominator = np.where(valid, denominator, 1.0)

    occluded = np.zeros(len(projected_markers), dtype=bool)
    for marker_index, (marker_x, marker_y, marker_z) in enumerate(
        projected_markers
    ):
        first_weight = (
            (y2 - y3) * (marker_x - x3)
            + (x3 - x2) * (marker_y - y3)
        ) / safe_denominator
        second_weight = (
            (y3 - y1) * (marker_x - x3)
            + (x1 - x3) * (marker_y - y3)
        ) / safe_denominator
        third_weight = 1.0 - first_weight - second_weight
        inside = (
            valid
            & (first_weight >= 0.0)
            & (second_weight >= 0.0)
            & (third_weight >= 0.0)
        )
        if not np.any(inside):
            continue
        surface_depth = (
            first_weight * triangles[:, 0, 2]
            + second_weight * triangles[:, 1, 2]
            + third_weight * triangles[:, 2, 2]
        )
        occluded[marker_index] = bool(
            np.any(surface_depth[inside] < marker_z - depth_tolerance)
        )
    return occluded


def _plot_annotations(
    ax,
    annotations: pd.DataFrame,
    *,
    marker_size: float,
    occluded: bool,
    zorder: float,
) -> None:
    values = annotations.loc[annotations["occluded"].eq(occluded)]
    if values.empty:
        return
    ax.scatter(
        values["x"],
        values["y"],
        values["z"],
        s=marker_size,
        marker="*",
        c="#f9e69a" if occluded else ANNOTATION_MARKER_COLOR,
        edgecolors="#6f6b5c" if occluded else "#202020",
        linewidths=0.42 if occluded else 0.58,
        alpha=0.48 if occluded else 1.0,
        depthshade=False,
        zorder=zorder,
    )


def _plot_occluded_annotation_outlines(
    ax,
    annotations: pd.DataFrame,
    *,
    marker_size: float,
    zorder: float,
) -> None:
    """Keep rear locations legible with a distinct translucent treatment."""
    values = annotations.loc[annotations["occluded"]]
    if values.empty:
        return
    ax.scatter(
        values["x"],
        values["y"],
        values["z"],
        s=marker_size,
        marker="*",
        facecolors="#ffe16a",
        edgecolors="#5f5014",
        linewidths=0.78,
        alpha=0.9,
        depthshade=False,
        zorder=zorder,
    )


def _annotations_with_occlusion(
    ax,
    *,
    mesh,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    """Return included annotations with view-dependent occlusion flags."""
    values = annotations.loc[annotations["included_trial_count"] > 0].copy()
    coordinates = values[["x", "y", "z"]].to_numpy(dtype=float)
    values["occluded"] = _projected_occlusion_mask(
        ax,
        mesh=mesh,
        coordinates=coordinates,
    )
    return values


def _plot_annotation_mesh(
    ax,
    *,
    mesh,
    annotations: pd.DataFrame,
    view: tuple[float, float],
) -> None:
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False
    vertices = np.asarray(mesh.vertices, dtype=float)
    _style_mesh_axis(ax, vertices, view)
    plotted_annotations = _annotations_with_occlusion(
        ax,
        mesh=mesh,
        annotations=annotations,
    )
    _plot_annotations(
        ax,
        plotted_annotations,
        marker_size=23.0,
        occluded=True,
        zorder=0,
    )
    _, _, collection = plot_mesh_surface(
        mesh,
        ax=ax,
        color="#aebbc4",
        alpha=0.86,
        add_lighting=True,
        light_direction=SURFACE_LIGHT_DIRECTION,
        ambient=0.5,
        diffuse=0.5,
        view=view,
        show_axes=False,
    )
    collection.set_zorder(1)
    collection.set_rasterized(True)
    _plot_annotations(
        ax,
        plotted_annotations,
        marker_size=23.0,
        occluded=False,
        zorder=2,
    )
    _plot_occluded_annotation_outlines(
        ax,
        plotted_annotations,
        marker_size=23.0,
        zorder=3,
    )


def _component_color(component_id: int, annotated_component_ids: set[int]) -> str:
    if component_id in annotated_component_ids:
        return ANNOTATED_COMPONENT_COLOR
    return NO_MARKER_COMPONENT_COLOR


def _shaded_component_facecolors(
    vertices: np.ndarray,
    triangles: np.ndarray,
    base_colors: list[str],
) -> np.ndarray:
    """Apply restrained directional lighting while retaining component colors."""
    triangle_vertices = vertices[triangles]
    normals = np.cross(
        triangle_vertices[:, 1] - triangle_vertices[:, 0],
        triangle_vertices[:, 2] - triangle_vertices[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0.0
    normals[valid] /= lengths[valid, None]
    light = np.asarray(SURFACE_LIGHT_DIRECTION, dtype=float)
    light /= np.linalg.norm(light)
    intensity = 0.64 + 0.36 * np.clip(normals @ light, 0.0, 1.0)
    facecolors = np.asarray(
        [mcolors.to_rgba(color, alpha=0.84) for color in base_colors]
    )
    facecolors[:, :3] *= intensity[:, None]
    return facecolors


def _plot_component_slice(
    ax,
    *,
    mesh,
    bifiltration,
    localized_slice: LocalizedSlice,
    annotations: pd.DataFrame,
    view: tuple[float, float],
) -> None:
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False
    vertices = np.asarray(bifiltration.V, dtype=float)
    _style_mesh_axis(ax, vertices, view)
    plotted_annotations = _annotations_with_occlusion(
        ax,
        mesh=mesh,
        annotations=annotations,
    )
    _plot_annotations(
        ax,
        plotted_annotations,
        marker_size=20.0,
        occluded=True,
        zorder=0,
    )
    _, _, context_collection = plot_mesh_surface(
        mesh,
        ax=ax,
        color="#cbd4db",
        alpha=0.22,
        add_lighting=True,
        light_direction=SURFACE_LIGHT_DIRECTION,
        ambient=0.72,
        diffuse=0.28,
        view=view,
        show_axes=False,
    )
    context_collection.set_zorder(1)
    context_collection.set_rasterized(True)

    edges = np.asarray(bifiltration.E, dtype=int)
    triangles = np.asarray(bifiltration.T, dtype=int)
    labels = localized_slice.vertex_component
    annotated_component_ids = set(localized_slice.annotated_component_ids)

    selected_triangles = triangles[localized_slice.triangle_mask]
    if len(selected_triangles):
        base_facecolors = [
            _component_color(int(component), annotated_component_ids)
            for component in labels[selected_triangles[:, 0]]
        ]
        collection = Poly3DCollection(
            vertices[selected_triangles],
            facecolors=_shaded_component_facecolors(
                vertices,
                selected_triangles,
                base_facecolors,
            ),
            edgecolors="none",
        )
        collection.set_zorder(2)
        collection.set_rasterized(True)
        ax.add_collection3d(collection)

    selected_edges = edges[localized_slice.edge_mask]
    if len(selected_edges):
        edgecolors = [
            _component_color(int(component), annotated_component_ids)
            for component in labels[selected_edges[:, 0]]
        ]
        collection = Line3DCollection(
            vertices[selected_edges],
            colors=edgecolors,
            linewidths=0.14,
            alpha=0.28,
        )
        collection.set_zorder(3)
        collection.set_rasterized(True)
        ax.add_collection3d(collection)

    selected_vertex_indices = np.flatnonzero(localized_slice.vertex_mask)
    if len(selected_vertex_indices):
        vertex_colors = [
            _component_color(int(labels[index]), annotated_component_ids)
            for index in selected_vertex_indices
        ]
        ax.scatter(
            vertices[selected_vertex_indices, 0],
            vertices[selected_vertex_indices, 1],
            vertices[selected_vertex_indices, 2],
            s=0.16,
            c=vertex_colors,
            edgecolors="none",
            alpha=0.35,
            depthshade=True,
            zorder=4,
        )

    _plot_annotations(
        ax,
        plotted_annotations,
        marker_size=20.0,
        occluded=False,
        zorder=5,
    )
    _plot_occluded_annotation_outlines(
        ax,
        plotted_annotations,
        marker_size=20.0,
        zorder=6,
    )


def _slice_metadata(localized_slice: LocalizedSlice) -> dict[str, object]:
    return {
        "label": localized_slice.label,
        "distance_threshold": localized_slice.distance_threshold,
        "curvature_threshold": localized_slice.curvature_threshold,
        "component_count": localized_slice.component_count,
        "components_with_included_psd_marker": (
            localized_slice.component_count - localized_slice.unmarked_component_count
        ),
        "components_without_included_psd_marker": (
            localized_slice.unmarked_component_count
        ),
        "included_psd_markers_localized": localized_slice.localized_psd_count,
        "included_psd_markers_missed": (
            len(localized_slice.annotation_matches) - localized_slice.localized_psd_count
        ),
        "annotation_matches": list(localized_slice.annotation_matches),
    }


def generate_d009_overcounting_plot(
    *,
    data_dir: str | Path,
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    annotation_preserving_grade: tuple[float, float] = (0.5, 26.0),
    count_matched_grade: tuple[float, float] = (0.5, 80.0),
    annotation_match_distance: float = 0.12,
    mesh_view: tuple[float, float] = (18.0, -66.0),
    publication_save_dir: str | Path | None = None,
    figure_size: tuple[float, float] = (9.0, 3.55),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate the d009 count-versus-localization case-study figure."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    if publication_save_dir is None:
        publication_save_dir = Path(__file__).resolve().parent / "publication"
    publication_save_dir = Path(publication_save_dir)
    annotation_match_distance = float(annotation_match_distance)
    if not np.isfinite(annotation_match_distance) or annotation_match_distance <= 0:
        raise ValueError("annotation_match_distance must be positive and finite.")
    if len(mesh_view) != 2:
        raise ValueError("mesh_view must contain (elevation, azimuth).")
    mesh_view = float(mesh_view[0]), float(mesh_view[1])
    if len(annotation_preserving_grade) != 2 or len(count_matched_grade) != 2:
        raise ValueError("Each slice grade must contain (distance, curvature).")

    annotations, trial_counts, annotation_paths = _load_d009_annotations(data_dir)
    included_psd_count = int((annotations["included_trial_count"] > 0).sum())
    tds, filtration = _load_d009_filtration(
        data_dir=data_dir,
        configuration=configuration,
    )
    slice_specs = (
        ("Annotation-preserving slice", *annotation_preserving_grade),
        ("Count-matched slice", *count_matched_grade),
    )
    localized_slices = tuple(
        _localize_slice(
            label=label,
            bifiltration=filtration.filtration,
            distance_threshold=float(distance),
            curvature_threshold=float(curvature),
            curvature_filtration=configuration.curvature_filtration,
            annotations=annotations,
            annotation_match_distance=annotation_match_distance,
        )
        for label, distance, curvature in slice_specs
    )
    annotation_preserving, count_matched = localized_slices
    if annotation_preserving.localized_psd_count != included_psd_count:
        raise ValueError(
            "The annotation-preserving slice does not localize every included PSD."
        )
    if count_matched.component_count != included_psd_count:
        raise ValueError(
            "The count-matched slice does not contain exactly as many components as "
            "included PSD locations."
        )
    if count_matched.localized_psd_count >= included_psd_count:
        raise ValueError(
            "The count-matched slice does not demonstrate a localization mismatch."
        )

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=figure_size, constrained_layout=False)
        grid = figure.add_gridspec(
            1,
            3,
            width_ratios=(0.94, 1.03, 1.03),
            left=0.025,
            right=0.99,
            bottom=0.225,
            top=0.87,
            wspace=0.14,
        )
        annotation_ax = figure.add_subplot(grid[0], projection="3d")
        preserving_ax = figure.add_subplot(grid[1], projection="3d")
        count_matched_ax = figure.add_subplot(grid[2], projection="3d")

        _plot_annotation_mesh(
            annotation_ax,
            mesh=tds.mesh,
            annotations=annotations,
            view=mesh_view,
        )
        for ax, localized_slice in zip(
            (preserving_ax, count_matched_ax),
            localized_slices,
            strict=True,
        ):
            _plot_component_slice(
                ax,
                mesh=tds.mesh,
                bifiltration=filtration.filtration,
                localized_slice=localized_slice,
                annotations=annotations,
                view=mesh_view,
            )

        _set_panel_heading(
            annotation_ax,
            title="(a) Human annotations",
            subtitle=f"{included_psd_count} annotated spine locations",
        )
        _set_panel_heading(
            preserving_ax,
            title="(b) Lower curvature threshold",
            subtitle=(
                rf"$r \leq {annotation_preserving.distance_threshold:g}$, "
                rf"$c \geq {annotation_preserving.curvature_threshold:g}$"
            ),
        )
        _set_panel_heading(
            count_matched_ax,
            title="(c) Higher curvature threshold",
            subtitle=(
                rf"$r \leq {count_matched.distance_threshold:g}$, "
                rf"$c \geq {count_matched.curvature_threshold:g}$"
            ),
        )
        _add_count_summary(
            preserving_ax,
            (
                f"{annotation_preserving.component_count} connected components\n"
                f"{annotation_preserving.localized_psd_count}/"
                f"{included_psd_count} annotations retained"
            ),
            facecolor="#f1f8fb",
            edgecolor=ANNOTATED_COMPONENT_COLOR,
        )
        _add_count_summary(
            count_matched_ax,
            (
                f"{count_matched.component_count} connected components = "
                f"{included_psd_count} annotations\n"
                f"{count_matched.localized_psd_count} matching · "
                f"{included_psd_count - count_matched.localized_psd_count} missed · "
                f"{count_matched.unmarked_component_count} extra"
            ),
            facecolor="#f1f8fb",
            edgecolor=ANNOTATED_COMPONENT_COLOR,
        )

        annotation_ax.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    marker="*",
                    linestyle="none",
                    markerfacecolor=ANNOTATION_MARKER_COLOR,
                    markeredgecolor="#202020",
                    markersize=6.0,
                    label="Annotated spine location",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.035),
            frameon=True,
            fancybox=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor="#d6dce1",
            fontsize=5.65,
            handlelength=1.15,
            handletextpad=0.4,
            labelspacing=0.24,
            borderpad=0.38,
        )
        _add_component_legend(preserving_ax)
        _add_component_legend(count_matched_ax)

    filename_stem = (
        f"ds-{FILE_NUM}-count-matched-components_"
        f"mesh-{configuration.mesh_type}_radius-{configuration.principal_radius}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "d009_count_matched_components",
        "interpretation": (
            "A component total equal to the number of included PSD locations does "
            "not imply localization of those same PSD-associated protrusions. "
            "Components without nearby markers are not asserted to be false positives "
            "or confirmed nonsynaptic protrusions."
        ),
        "file_num": FILE_NUM,
        "data_dir": str(data_dir),
        "mesh_path": str(tds.obj_file),
        "mesh_view": list(mesh_view),
        "mesh_projection": {
            "type": "perspective",
            "focal_length": PERSPECTIVE_FOCAL_LENGTH,
            "rear_marker_treatment": (
                "Projection-occluded markers are softly de-emphasized and drawn "
                "beneath the mesh and filtration-component surfaces."
            ),
        },
        "filtration_configuration": asdict(configuration),
        "slice_grades": {
            localized_slice.label: _slice_metadata(localized_slice)
            for localized_slice in localized_slices
        },
        "slice_grade_source": (
            "Explicit figure settings in natural coordinates; each pair is "
            "(distance threshold, curvature threshold)."
        ),
        "annotation_files": [str(path) for path in annotation_paths],
        "annotation_trial_counts": list(trial_counts),
        "included_psd_location_count": included_psd_count,
        "annotation_marker_definition": "median nonzero PSD active-zone coordinate",
        "annotation_marker_style": (
            "Every PSD location included in at least one trial is shown with the "
            "same star marker; trial dependence is retained only in metadata."
        ),
        "annotation_summary": {
            "unique_synapse_ids": int(len(annotations)),
            "included_in_4_trials": int(
                annotations["included_trial_count"].eq(4).sum()
            ),
            "included_in_1_to_3_trials": int(
                annotations["included_trial_count"].between(1, 3).sum()
            ),
            "excluded_in_4_trials": int(
                annotations["included_trial_count"].eq(0).sum()
            ),
        },
        "annotation_match_distance": annotation_match_distance,
        "annotation_match_definition": (
            "An included PSD marker is assigned to its nearest selected vertex and "
            "matches that component when the Euclidean distance is at most the "
            "configured annotation_match_distance."
        ),
        "figure_size_inches": list(figure_size),
        "output_dpi": int(dpi),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    if save:
        publication_save_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(png_path, dpi=dpi)
        figure.savefig(pdf_path, dpi=dpi)
        metadata_path.write_text(
            json.dumps(provenance, indent=2) + "\n",
            encoding="utf-8",
        )
    if show:
        plt.show()
    if close:
        plt.close(figure)

    return {
        "figure": None if close else figure,
        "localized_slices": localized_slices,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the d009 case-study figure from the local mesh and annotations."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    result = generate_d009_overcounting_plot(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
