"""Shared panels for dendritic-spine component-localization figures."""

from __future__ import annotations

from typing import Literal

import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import trimesh
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from constants.bifiltration_types import SimplicialBifiltration
from figures.ds.style import (
    EXTRA_COMPONENT_COLOR,
    HUMAN_ANNOTATION_COLOR,
    MATCHED_COMPONENT_COLOR,
    MISSED_ANNOTATION_COLOR,
)
from plot.plot_meshes import plot_mesh_surface, set_3d_axes_equal, style_3d_mesh_axis
from scripts.ds.component_localization import LocalizedSlice


ANNOTATED_COMPONENT_COLOR = MATCHED_COMPONENT_COLOR
NO_MARKER_COMPONENT_COLOR = EXTRA_COMPONENT_COLOR
ANNOTATION_MARKER_COLOR = HUMAN_ANNOTATION_COLOR
PERSPECTIVE_FOCAL_LENGTH = 1.25
SURFACE_LIGHT_DIRECTION = (-0.35, -0.55, 0.75)
AnnotationDisplay = Literal["all", "missed", "none"]
# Camera angles in degrees: (elevation, azimuth) or (elevation, azimuth, roll).
MeshView = tuple[float, float] | tuple[float, float, float]


def set_panel_heading(ax: Axes, *, title: str, subtitle: str) -> None:
    """Draw a short panel title with a smaller descriptive second line."""
    ax.set_title(title, fontsize=8.0, fontweight="semibold", pad=14)
    ax.text2D(
        0.5,
        1.01,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.0,
        color="#3d3d3d",
    )


def add_count_summary(
    ax: Axes,
    text: str,
    *,
    facecolor: str,
    edgecolor: str,
    fontsize: float = 8.0,
    y: float = 0.015,
    verticalalignment: str = "bottom",
) -> None:
    """Place the component and annotation counts inside the panel."""
    ax.annotate(
        text,
        xy=(0.5, y),
        xycoords="axes fraction",
        ha="center",
        va=verticalalignment,
        fontsize=fontsize,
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


def plot_localization_count_bar(
    ax: Axes,
    *,
    matched: int,
    unmatched: int,
    missed: int,
    show_labels: bool = False,
    fontsize: float = 5.2,
    horizontal_padding: float = 0.02,
    bar_height: float = 0.30,
    bar_center: float = 0.52,
    outside_label_side: Literal["above", "below"] = "above",
    outside_label_y: float | None = None,
    leader_shrink_points: float = 2.0,
    leader_linewidth: float = 0.45,
    attach_label_to_leader: bool = False,
) -> None:
    """Stack component matches, unmatched components, and missed annotations.

    Widths use the sum of all three counts, not an annotation-recovery rate.
    Small positive counts are labeled outside the bar, on
    ``outside_label_side``; zero counts are unlabeled. Vertical positions are
    axes fractions; ``outside_label_y`` overrides the default label height
    (0.92 above, 0.08 below) and may lie outside the axes.
    ``leader_shrink_points`` trims each end of the leader line. With
    ``attach_label_to_leader`` the leader ends at ``outside_label_y`` and the
    label baseline sits 1 pt beyond it, avoiding the text-box gap (above only).
    """
    if outside_label_side not in ("above", "below"):
        raise ValueError("outside_label_side must be 'above' or 'below'.")
    counts = np.asarray((matched, unmatched, missed), dtype=float)
    if np.any(counts < 0) or not np.all(np.isfinite(counts)):
        raise ValueError("Localization counts must be finite and nonnegative.")
    total = float(counts.sum())
    widths = counts / total if total else np.zeros(3)
    colors = (MATCHED_COMPONENT_COLOR, EXTRA_COMPONENT_COLOR, MISSED_ANNOTATION_COLOR)
    ax.set_axis_off()
    ax.set_xlim(-horizontal_padding, 1.0 + horizontal_padding)
    ax.set_ylim(0, 1)
    left = 0.0
    outside_positions = []
    for count, width, color in zip(counts, widths, colors, strict=True):
        ax.barh(
            bar_center, width, left=left, height=bar_height, color=color, linewidth=0
        )
        center = left + width / 2
        if width >= 0.05:
            ax.text(center, bar_center, str(int(count)), ha="center", va="center",
                    fontsize=fontsize, color="black")
        elif count > 0:
            outside_positions.append((center, int(count)))
        left += width
    # Separate adjacent tiny categories while retaining their true anchors.
    if outside_label_side == "above":
        anchor_y, label_y = bar_center + bar_height / 2 + 0.01, 0.92
    else:
        anchor_y, label_y = bar_center - bar_height / 2 - 0.01, 0.08
    if outside_label_y is not None:
        label_y = outside_label_y
    label_right = 1.0
    for center, count in reversed(outside_positions):
        label_x = min(center, label_right)
        if attach_label_to_leader and outside_label_side == "above":
            ax.plot((center, label_x), (anchor_y, label_y), color="0.35",
                    linewidth=leader_linewidth, solid_capstyle="butt",
                    clip_on=False)
            ax.annotate(str(count), xy=(label_x, label_y), xytext=(0, 1),
                        textcoords="offset points", ha="center",
                        va="baseline", fontsize=fontsize, annotation_clip=False)
            label_right = label_x - 0.07
            continue
        ax.annotate(str(count), xy=(center, anchor_y), xytext=(label_x, label_y),
                    ha="center", va="center", fontsize=fontsize,
                    arrowprops={"arrowstyle": "-", "lw": leader_linewidth, "color": "0.35",
                                "shrinkA": leader_shrink_points,
                                "shrinkB": leader_shrink_points})
        label_right = label_x - 0.07
    if show_labels:
        ax.legend(
            handles=localization_count_legend_handles(),
            loc="lower center", bbox_to_anchor=(0.5, -0.08),
            **LOCALIZATION_COUNT_LEGEND_STYLE,
        )


LOCALIZATION_COUNT_LEGEND_STYLE = {
    "ncol": 3,
    "frameon": False,
    "fontsize": 4.7,
    "handlelength": 0.85,
    "handletextpad": 0.3,
    "columnspacing": 0.8,
    "borderaxespad": 0,
}


def localization_count_legend_handles() -> list[Artist]:
    """Legend handles for the matched, extra, and missed count categories."""
    return [
        Patch(facecolor=MATCHED_COMPONENT_COLOR, label="Matched"),
        Patch(facecolor=EXTRA_COMPONENT_COLOR, label="Extra"),
        Line2D([], [], marker="*", linestyle="none", markersize=5.5,
               markerfacecolor=MISSED_ANNOTATION_COLOR,
               markeredgecolor="#202020", markeredgewidth=0.45,
               label="Missed"),
    ]


def add_annotation_legend(ax: Axes) -> None:
    """Add the human-annotation marker legend."""
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor=ANNOTATION_MARKER_COLOR,
                markeredgecolor="#202020",
                markersize=6.0,
                label="Synapse annotation",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.035),
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#d6dce1",
        fontsize=8.0,
        handlelength=1.15,
        handletextpad=0.4,
        labelspacing=0.24,
        borderpad=0.38,
    )


def component_legend_handles(
    annotation_display: AnnotationDisplay = "all",
    *,
    color_annotations_by_match: bool = False,
) -> tuple[Patch | Line2D, ...]:
    """Return the shared component-localization legend artists."""
    handles: tuple[Patch | Line2D, ...] = (
        Patch(
            facecolor=ANNOTATED_COMPONENT_COLOR,
            label="Matched component",
        ),
        Patch(
            facecolor=NO_MARKER_COMPONENT_COLOR,
            label="Extra component",
        ),
    )
    if annotation_display == "none":
        return handles
    if color_annotations_by_match and annotation_display == "all":
        return handles + (
            Line2D(
                [0], [0], marker="*", linestyle="none",
                markerfacecolor=ANNOTATION_MARKER_COLOR,
                markeredgecolor="#202020", markersize=6.0,
                label="Matched annotation",
            ),
            Line2D(
                [0], [0], marker="*", linestyle="none",
                markerfacecolor=MISSED_ANNOTATION_COLOR,
                markeredgecolor="#202020", markersize=6.0,
                label="Missed annotation",
            ),
        )
    annotation_label = (
        "Missed synapse annotation"
        if annotation_display == "missed"
        else "Synapse annotation"
    )
    return handles + (
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="none",
            markerfacecolor=ANNOTATION_MARKER_COLOR,
            markeredgecolor="#202020",
            markersize=6.0,
            label=annotation_label,
        ),
    )


def add_component_legend(
    ax: Axes,
    annotation_display: AnnotationDisplay = "all",
) -> None:
    """Add the component and annotation legend."""
    ax.legend(
        handles=component_legend_handles(annotation_display),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.035),
        frameon=True,
        fancybox=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#d6dce1",
        fontsize=8.0,
        handlelength=1.15,
        handletextpad=0.4,
        labelspacing=0.24,
        borderpad=0.38,
    )


def _style_mesh_axis(
    ax: Axes,
    vertices: np.ndarray,
    view: MeshView,
    box_zoom: float,
) -> None:
    set_3d_axes_equal(ax, vertices)
    ax.view_init(*(float(angle) for angle in view))
    ax.set_proj_type("persp", focal_length=PERSPECTIVE_FOCAL_LENGTH)
    try:
        ax.set_box_aspect((1, 1, 1), zoom=box_zoom)
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    style_3d_mesh_axis(ax, show_axes=False)


def _projected_occlusion_mask(
    ax: Axes,
    *,
    mesh: trimesh.Trimesh,
    coordinates: np.ndarray,
    depth_tolerance_fraction: float = 0.05,
) -> np.ndarray:
    """Identify markers hidden by a meaningfully nearer mesh surface."""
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
    depth_tolerance = depth_tolerance_fraction * float(
        np.ptp(projected_vertices[:, 2])
    )

    x1, y1 = triangles[:, 0, 0], triangles[:, 0, 1]
    x2, y2 = triangles[:, 1, 0], triangles[:, 1, 1]
    x3, y3 = triangles[:, 2, 0], triangles[:, 2, 1]
    denominator = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    valid = np.abs(denominator) > np.finfo(float).eps
    safe_denominator = np.where(valid, denominator, 1.0)

    occluded = np.zeros(len(projected_markers), dtype=bool)
    for index, (marker_x, marker_y, marker_z) in enumerate(projected_markers):
        first_weight = (
            (y2 - y3) * (marker_x - x3) + (x3 - x2) * (marker_y - y3)
        ) / safe_denominator
        second_weight = (
            (y3 - y1) * (marker_x - x3) + (x1 - x3) * (marker_y - y3)
        ) / safe_denominator
        third_weight = 1.0 - first_weight - second_weight
        inside = (
            valid
            & (first_weight >= 0.0)
            & (second_weight >= 0.0)
            & (third_weight >= 0.0)
        )
        surface_depth = (
            first_weight * triangles[:, 0, 2]
            + second_weight * triangles[:, 1, 2]
            + third_weight * triangles[:, 2, 2]
        )
        occluded[index] = bool(
            np.any(surface_depth[inside] < marker_z - depth_tolerance)
        )
    return occluded


def _annotations_with_occlusion(
    ax: Axes,
    *,
    mesh: trimesh.Trimesh,
    annotations: pd.DataFrame,
) -> pd.DataFrame:
    values = annotations.loc[annotations["included_trial_count"] > 0].copy()
    values["occluded"] = _projected_occlusion_mask(
        ax,
        mesh=mesh,
        coordinates=values[["x", "y", "z"]].to_numpy(dtype=float),
    )
    return values


def _displayed_annotations(
    annotations: pd.DataFrame,
    localized_slice: LocalizedSlice,
    annotation_display: AnnotationDisplay,
) -> pd.DataFrame:
    if annotation_display == "all":
        return annotations
    if annotation_display == "none":
        return annotations.iloc[0:0]
    if annotation_display == "missed":
        missed_ids = {
            match["synapse_id"]
            for match in localized_slice.annotation_matches
            if not match["matched"]
        }
        return annotations.loc[annotations["synapse_id"].isin(missed_ids)]
    raise ValueError("annotation_display must be 'all', 'missed', or 'none'.")


def _plot_annotations(
    ax: Axes,
    annotations: pd.DataFrame,
    *,
    marker_size: float,
    occluded: bool,
    zorder: float,
    color: str = ANNOTATION_MARKER_COLOR,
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
        c=color,
        edgecolors="#6f6b5c" if occluded else "#202020",
        linewidths=0.5 if occluded else 0.58,
        alpha=0.48 if occluded else 1.0,
        depthshade=False,
        zorder=zorder,
    )


def _plot_occluded_annotation_outlines(
    ax: Axes,
    annotations: pd.DataFrame,
    *,
    marker_size: float,
    zorder: float,
    color: str | None = None,
) -> None:
    values = annotations.loc[annotations["occluded"]]
    if values.empty:
        return
    ax.scatter(
        values["x"],
        values["y"],
        values["z"],
        s=marker_size,
        marker="*",
        facecolors="#ffe16a" if color is None else color,
        edgecolors="#5f5014" if color is None else "#202020",
        linewidths=0.78,
        alpha=0.9,
        depthshade=False,
        zorder=zorder,
    )


def plot_annotation_mesh(
    ax: Axes,
    *,
    mesh: trimesh.Trimesh,
    annotations: pd.DataFrame,
    view: MeshView,
    box_zoom: float = 1.18,
) -> None:
    """Plot the dendrite mesh with included PSD annotation locations."""
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False
    _style_mesh_axis(ax, np.asarray(mesh.vertices, dtype=float), view, box_zoom)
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


def plot_component_slice(
    ax: Axes,
    *,
    mesh: trimesh.Trimesh,
    bifiltration: SimplicialBifiltration,
    localized_slice: LocalizedSlice,
    annotations: pd.DataFrame,
    view: MeshView,
    box_zoom: float = 1.18,
    annotation_display: AnnotationDisplay = "all",
    annotation_color: str = ANNOTATION_MARKER_COLOR,
    color_annotations_by_match: bool = False,
) -> None:
    """Plot localized components and optionally distinguish matched PSD markers."""
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False
    vertices = np.asarray(bifiltration.V, dtype=float)
    _style_mesh_axis(ax, vertices, view, box_zoom)
    plotted_annotations = _annotations_with_occlusion(
        ax,
        mesh=mesh,
        annotations=_displayed_annotations(
            annotations,
            localized_slice,
            annotation_display,
        ),
    )
    if color_annotations_by_match:
        matched_ids = {
            match["synapse_id"]
            for match in localized_slice.annotation_matches
            if match["matched"]
        }
        annotation_groups = (
            (plotted_annotations.loc[
                plotted_annotations["synapse_id"].isin(matched_ids)
            ], ANNOTATION_MARKER_COLOR),
            (plotted_annotations.loc[
                ~plotted_annotations["synapse_id"].isin(matched_ids)
            ], MISSED_ANNOTATION_COLOR),
        )
    else:
        annotation_groups = ((plotted_annotations, annotation_color),)
    for group, color in annotation_groups:
        _plot_annotations(
            ax, group, marker_size=20.0, occluded=True, zorder=0, color=color,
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

    for group, color in annotation_groups:
        _plot_annotations(
            ax, group, marker_size=20.0, occluded=False, zorder=5, color=color,
        )
        _plot_occluded_annotation_outlines(
            ax, group, marker_size=20.0, zorder=6,
            color=color if color != ANNOTATION_MARKER_COLOR else None,
        )
