"""Relate a Hilbert-count ROI to five exact geodesic bifiltration slices.

Run ``python -m figures.ds.hilbert_count_roi`` with DENDRITIC_SPINE_DATA_DIR
set. Exterior grades illustrate geometry, rather than annotation-based optima.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
from mpl_toolkits.mplot3d import proj3d
from mpl_toolkits.mplot3d.art3d import Path3DCollection

from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from figures.ds.style import COMPARISON_STYLE
from figures.ds.component_localization_panels import set_panel_heading
from plot.plot_meshes import fit_3d_axis_to_vertices
from scripts.ds.component_localization import _component_labels, load_dendrite_filtration
from scripts.ds.curvature_range_from_saved_percentiles import (
    curvature_range_from_saved_percentiles,
)
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.bifiltration_slices import bifiltration_masks


# Editable heatmap appearance; counts above the cap share the highest color.
HILBERT_COLORMAP = "viridis"
HILBERT_COUNT_COLOR_CAP = 100
# Fixed display ranges, independent of the b-f grades; natural curvature bounds
# are ascending here and displayed in decreasing order on the y axis.
HEATMAP_DISTANCE_RANGE = (0.0, 1.3)
HEATMAP_CURVATURE_RANGE = (-10.0, 100.0)

SLICE_TITLES = (
    "Within ROI", "Smaller radius", "Larger radius",
    "Higher curvature threshold", "Lower curvature threshold",
)
SLICE_COLORS = ("#0072B2", "#A65A00", "#7654A3", "#AE426B", "#487B60")
# Editable figure layout: (row, column), zero-based; (0, 0) holds the matrix.
SLICE_POSITIONS = {
    "b": (0, 1), "c": (0, 2), "d": (1, 0), "e": (1, 1), "f": (1, 2),
}
# Custom (distance radius, natural curvature threshold) pairs for panels b-f.
# Edit these directly; there is no automatic grade-selection mode.
SLICE_GRADES = {
    "b": (0.50, 32.0),  # within ROI
    "c": (0.1, 32.0),  # smaller radius; same curvature as b
    "d": (1, 32.0),  # larger radius; same curvature as b
    "e": (0.50, 80.0), # higher curvature; same radius as b
    "f": (0.50, 5.0),   # lower curvature; same radius as b
}


def _resolve_slice_positions(
    positions: Mapping[str, tuple[int, int]] | None,
) -> dict[str, tuple[int, int]]:
    """Keep slice identities fixed while permuting the five free grid cells."""
    positions = dict(SLICE_POSITIONS if positions is None else positions)
    if set(positions) != set("bcdef"):
        raise ValueError("slice_positions must specify exactly panels b, c, d, e, f.")
    for position in positions.values():
        if len(position) != 2 or any(isinstance(n, bool) or not isinstance(n, int) for n in position):
            raise ValueError("Each slice position must be an integer (row, column) pair.")
    positions = {panel: tuple(position) for panel, position in positions.items()}
    if set(positions.values()) != {(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)}:
        raise ValueError("Slice positions must fill the five distinct cells outside matrix cell (0, 0).")
    return positions


def _plot_hilbert_heatmap(
    ax: Axes,
    matrix: np.ndarray,
    distance_extent: tuple[float, float],
    curvature_extent: tuple[float, float],
) -> QuadMesh:
    """Display (distance, negative-curvature) counts with natural c decreasing up.

    The axes box is square; distance and curvature retain their separate units.
    Color is linear from zero to the display cap; underlying counts are intact.
    """
    image = ax.pcolormesh(
        np.linspace(*distance_extent, matrix.shape[0]),
        np.linspace(*curvature_extent, matrix.shape[1]),
        matrix[:, ::-1].T, shading="nearest", cmap=HILBERT_COLORMAP,
        norm=Normalize(vmin=0, vmax=HILBERT_COUNT_COLOR_CAP, clip=True),
        rasterized=True,
    )
    ax.set_xlim(distance_extent)
    ax.set_ylim(curvature_extent[1], curvature_extent[0])
    ax.set_box_aspect(1)
    return image


def _validate_grades(
    grades: Sequence[tuple[float, float]],
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
) -> np.ndarray:
    """Require one interior grade and four strict, one-coordinate contrasts."""
    values = np.asarray(grades, dtype=float)
    if values.shape != (5, 2) or not np.all(np.isfinite(values)):
        raise ValueError("Supply five finite (distance, natural curvature) grades.")
    r0, r1 = distance_range
    c0, c1 = curvature_range
    r, c = values[0]
    if not (0 <= r0 < r < r1 and c0 < c < c1):
        raise ValueError("The reference grade must lie strictly inside the ROI.")
    if not (
        0 <= values[1, 0] < r0 and values[2, 0] > r1
        and values[3, 1] > c1 and values[4, 1] < c0
        and np.all(values[1:3, 1] == c)
        and np.all(values[3:5, 0] == r)
    ):
        raise ValueError("Exterior grades must vary only their named coordinate outside the ROI.")
    return values


def _resolve_slice_grades(
    grades: Mapping[str, tuple[float, float]] | Sequence[tuple[float, float]] | None,
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
) -> tuple[np.ndarray, str]:
    """Resolve custom grades from an argument or the editable script setting."""
    source = "argument" if grades is not None else "in_script"
    if grades is None:
        grades = SLICE_GRADES
    if grades is None:
        raise ValueError("Set custom SLICE_GRADES or supply slice_grades for panels b-f.")
    if isinstance(grades, Mapping):
        if set(grades) != set("bcdef"):
            raise ValueError("slice_grades must specify exactly panels b, c, d, e, f.")
        grades = tuple(grades[panel] for panel in "bcdef")
    return _validate_grades(grades, distance_range, curvature_range), source


def generate_hilbert_count_roi(
    *,
    data_dir: str | Path,
    file_num: str = "d009",
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    slice_grades: Mapping[str, tuple[float, float]] | Sequence[tuple[float, float]] | None = None,
    slice_positions: Mapping[str, tuple[int, int]] | None = None,
    mesh_view: tuple[float, float] = (18.0, -66.0),
    heatmap_resolution: tuple[int, int] = (300, 300),
    heatmap_distance_range: tuple[float, float] | None = None,
    heatmap_curvature_range: tuple[float, float] | None = None,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    dpi: int = 600,
) -> dict[str, Path]:
    """Export a 7-inch figure, checking component counts at the exact five grades.

    The displayed matrix uses fixed, editable heatmap ranges independent of slice
    grades. It is separate from the configured counting grid. Superlevel coordinates are sign-restored for
    display, with natural curvature decreasing up.
    slice_positions maps panels b-f to distinct zero-based (row, column) cells;
    (0, 0) is reserved for the square Hilbert panel.
    slice_grades accepts a panel-letter mapping or five pairs in b-f order.
    When omitted, SLICE_GRADES supplies the custom grades. The heatmap range
    arguments override HEATMAP_DISTANCE_RANGE and HEATMAP_CURVATURE_RANGE.
    """
    if configuration.distance_filtration != "geodesic" or configuration.curvature_filtration != "superlevel":
        raise ValueError("This figure requires geodesic distance and superlevel curvature.")
    if len(heatmap_resolution) != 2 or any(
        isinstance(n, bool) or int(n) != n or n < 2 for n in heatmap_resolution
    ):
        raise ValueError("Heatmap resolution must contain two integers >= 2.")
    if len(mesh_view) != 2 or not np.all(np.isfinite(mesh_view)):
        raise ValueError("mesh_view must contain finite (elevation, azimuth) values.")
    positions = _resolve_slice_positions(slice_positions)
    data_dir = Path(data_dir).expanduser()
    curvature_range, percentile_path = curvature_range_from_saved_percentiles(
        mesh_type=configuration.mesh_type,
        principal_radius=configuration.principal_radius,
        curvature_type=configuration.curvature_type,
        curvature_percentiles=(configuration.lower_percentile, configuration.upper_percentile),
        curvature_percentiles_dir=Path(curvature_percentiles_dir),
    )
    distance_range = configuration.distance_range()
    grades, grade_source = _resolve_slice_grades(slice_grades, distance_range, curvature_range)
    presentation_dir = minimal_presentation_directory(
        minimal_presentation_root, configuration.distance_filtration,
        configuration.curvature_type, configuration.curvature_filtration,
        configuration.mesh_type, configuration.principal_radius,
    )
    presentation_path = presentation_dir / f"{file_num}_minpres.pkl"
    if not presentation_path.is_file():
        raise FileNotFoundError(f"Missing saved degree-0 presentation: {presentation_path}")
    tds, filtration = load_dendrite_filtration(
        data_dir=data_dir, file_num=file_num, configuration=configuration,
    )
    tds.save_dir = presentation_dir

    def load_matrix(ranges: tuple[tuple[float, float], tuple[float, float]],
                    resolution: tuple[int, int]) -> np.ndarray:
        return hilbert_matrix_from_saved_minpres(
            tds, distance_filtration=configuration.distance_filtration,
            curvature_type=configuration.curvature_type,
            curvature_filtration=configuration.curvature_filtration,
            distance_range=ranges[0], curvature_range=ranges[1],
            hilbert_resolution=resolution,
        )

    distance_extent = tuple(HEATMAP_DISTANCE_RANGE if heatmap_distance_range is None else heatmap_distance_range)
    curvature_extent = tuple(HEATMAP_CURVATURE_RANGE if heatmap_curvature_range is None else heatmap_curvature_range)
    for name, extent in (("distance", distance_extent), ("curvature", curvature_extent)):
        if len(extent) != 2 or not np.all(np.isfinite(extent)) or extent[0] >= extent[1]:
            raise ValueError(f"Heatmap {name} range must contain two finite increasing bounds.")
    if distance_extent[0] < 0:
        raise ValueError("Heatmap distance range must be nonnegative.")
    matrix = load_matrix((distance_extent, curvature_extent), heatmap_resolution)
    records = []
    for index, ((radius, curvature), title, color) in enumerate(zip(grades, SLICE_TITLES, SLICE_COLORS)):
        vertex_mask, edge_mask, triangle_mask = bifiltration_masks(
            filtration.filtration, curvature_coordinate=-curvature,
            distance_threshold=radius,
        )
        labels = _component_labels(
            len(vertex_mask), np.asarray(filtration.filtration.E, dtype=int),
            vertex_mask, edge_mask,
        )
        component_count = int(np.unique(labels[vertex_mask]).size)
        # A singleton grid evaluates the exact grade; never interpolate or use
        # the nearest heatmap pixel to establish agreement with the slice.
        exact_value = float(load_matrix(((radius, radius), (curvature, curvature)), (1, 1))[0, 0])
        if exact_value != component_count:
            raise ValueError(f"{title}: {component_count} components != Hilbert value {exact_value}.")
        records.append({
            "panel": chr(ord("b") + index), "title": title, "color": color,
            "distance_threshold": float(radius), "curvature_threshold": float(curvature),
            "component_count": component_count, "exact_hilbert_value": int(exact_value),
            "selected_simplices": {
                "vertices": int(vertex_mask.sum()), "edges": int(edge_mask.sum()),
                "triangles": int(triangle_mask.sum()),
            },
        })

    figure_size = (7.0, 5.3)
    with plt.rc_context(COMPARISON_STYLE):
        figure = plt.figure(figsize=figure_size)
        grid = figure.add_gridspec(
            2, 3, left=0.085, right=0.985, bottom=0.12, top=0.91,
            wspace=0.50, hspace=0.45,
        )
        matrix_ax = figure.add_subplot(grid[0, 0])
        image = _plot_hilbert_heatmap(matrix_ax, matrix, distance_extent, curvature_extent)
        matrix_ax.set_xlabel(r"Distance-filtration radius $r$", fontsize=8, labelpad=3)
        matrix_ax.set_ylabel(r"Curvature threshold $c$", fontsize=8, labelpad=3)
        matrix_ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        matrix_ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        matrix_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        matrix_ax.tick_params(labelsize=7, length=2.5, pad=2)
        matrix_ax.set_title("(a) Hilbert matrix", fontsize=8, fontweight="semibold", pad=14)
        matrix_position = matrix_ax.get_position()
        colorbar_ax = figure.add_axes((matrix_position.x1 + 0.014, matrix_position.y0,
                                     0.009, matrix_position.height))
        colorbar = figure.colorbar(image, cax=colorbar_ax)
        colorbar.set_label("Hilbert count", fontsize=8, labelpad=3)
        colorbar.ax.tick_params(labelsize=7, length=2)
        color_ticks = np.linspace(0, HILBERT_COUNT_COLOR_CAP, 6)
        colorbar.set_ticks(color_ticks)
        colorbar.set_ticklabels([
            *(f"{value:g}" for value in color_ticks[:-1]),
            rf"$\geq {HILBERT_COUNT_COLOR_CAP:g}$",
        ])
        r0, r1 = distance_range
        c0, c1 = curvature_range
        roi_outline = Rectangle((r0, c0), r1-r0, c1-c0, fill=False,
                                edgecolor="white", linewidth=1.2, zorder=5)
        matrix_ax.add_patch(roi_outline)
        matrix_ax.annotate("ROI", (r0, c0), xytext=(4, -4), textcoords="offset points",
                           color="white", fontsize=7, fontweight="bold", va="top",
                           bbox={"facecolor": "0.2", "alpha": 0.65, "edgecolor": "none", "pad": 1}, zorder=8)

        mesh_zoom = 1.3
        for slice_index, record in enumerate(records):
            row, column = positions[record["panel"]]
            ax = figure.add_subplot(grid[row, column], projection="3d")
            ax.set_proj_type("persp", focal_length=1.25)
            _, _, plotted_counts = filtration.plot(
                radius_threshold=record["distance_threshold"],
                curvature_threshold=record["curvature_threshold"], ax=ax,
                view=mesh_view, box_zoom=mesh_zoom, title="",
                context_color="#BCC8CE", context_alpha=0.17,
                triangle_color=record["color"], triangle_alpha=0.94, shade_triangles=True,
                hide_redundant_simplices=True,
                edge_color=record["color"], edge_alpha=0.26, edge_width=0.13,
                vertex_color=record["color"], vertex_alpha=0.5, vertex_size=0.22,
            )
            for simplex in ("vertices", "edges", "triangles"):
                if plotted_counts[simplex] != record["selected_simplices"][simplex]:
                    raise ValueError(f"Rendered {simplex} do not match the checked slice.")
            for collection in ax.collections:
                if not isinstance(collection, Path3DCollection):
                    collection.set_rasterized(True)
            if slice_index == 0:
                reference_slice_ax = ax
                mesh_zoom = fit_3d_axis_to_vertices(
                    ax, np.asarray(tds.mesh.vertices), initial_zoom=mesh_zoom,
                    # Leave room for the projected mesh above its center,
                    # keeping the full surface clear of the grade subtitle.
                    target_fraction=0.90, maximum_zoom=2.0,
                )
            heading = record["title"].replace(" curvature threshold", " curvature")
            set_panel_heading(
                ax, title=f'({record["panel"]}) {heading}',
                subtitle=rf'$r = {record["distance_threshold"]:.2f},\ c = {record["curvature_threshold"]:.3g}$',
            )
            ax.title.set_color(record["color"])
            count_label = "component" if record["component_count"] == 1 else "components"
            ax.text2D(0.5, -0.10, f'{record["component_count"]} {count_label}',
                      transform=ax.transAxes, ha="center", va="top", fontsize=8,
                      clip_on=False)
            grade = record["distance_threshold"], record["curvature_threshold"]
            matrix_ax.scatter(*grade, s=110, facecolor="white", edgecolor=record["color"],
                              linewidth=1.2, zorder=9)
            matrix_ax.text(*grade, record["panel"], ha="center", va="center",
                           fontsize=7, fontweight="bold", color=record["color"], zorder=10)
        figure.text(0.5, 0.035,
                    f"Dendrite segment {file_num} | {configuration.curvature_type.replace('gaussian_prod', 'Gaussian-product')} curvature",
                    ha="center", fontsize=7, color="0.3")
        output_dir = Path(publication_save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {suffix: output_dir / f"{file_num}_hilbert_count_roi.{suffix}" for suffix in ("png", "pdf", "json")}
        for suffix in ("png", "pdf"):
            figure.savefig(paths[suffix], dpi=dpi, bbox_inches=None)
        matrix_box = matrix_ax.get_window_extent().transformed(figure.dpi_scale_trans.inverted())
        vertices = np.asarray(tds.mesh.vertices)
        projected_x, projected_y, _ = proj3d.proj_transform(
            vertices[:, 0], vertices[:, 1], vertices[:, 2], reference_slice_ax.get_proj(),
        )
        projected_xy = reference_slice_ax.transData.transform(np.column_stack((projected_x, projected_y)))
        mesh_height_inches = float(np.ptp(projected_xy[:, 1]) / figure.dpi)
        panel_layout = [["a", "", ""], ["", "", ""]]
        for panel, (row, column) in positions.items():
            panel_layout[row][column] = panel
        plt.close(figure)

    metadata = {
        "figure": "hilbert_count_roi_and_bifiltration_slices", "file_num": file_num,
        "configuration": asdict(configuration), "homological_degree": 0,
        "interpretation": "Illustrative geometric examples; no annotation-based selection or scoring",
        "data_dir": str(data_dir), "mesh_path": str(tds.obj_file),
        "minimal_presentation_path": str(presentation_path),
        "curvature_percentiles_path": str(percentile_path),
        "curvature_percentiles_metadata_path": str(percentile_path.with_name(percentile_path.stem + "_metadata.json")),
        "curvature_clipping_percentiles": tds.clip_curvature_percentiles,
        "filtration_specification": vars(filtration.filtration_specification),
        "roi": {"distance_range": distance_range, "curvature_range": curvature_range,
                "curvature_percentiles": [configuration.lower_percentile, configuration.upper_percentile],
                "counting_resolution": configuration.hilbert_resolution,
                "counting_measure": "uniform_over_configured_ROI_grid_entries"},
        "slice_grade_source": grade_source,
        "slices": records,
        "heatmap": {"distance_range": distance_extent, "curvature_range": curvature_extent,
                    "resolution": heatmap_resolution, "matrix": matrix.tolist(),
                    "array_coordinates": ["distance", "ascending negative curvature"],
                    "display_coordinates": ["distance", "natural curvature decreasing upwards"],
                    "display_axis_limits": {"distance": distance_extent, "curvature": curvature_extent[::-1]},
                    "axes_box_size_inches": [matrix_box.width, matrix_box.height],
                    "display_transform": "matrix[:, ::-1].T", "color_limits": [0, HILBERT_COUNT_COLOR_CAP],
                    "colormap": HILBERT_COLORMAP,
                    "color_normalization": {"type": "Normalize", "clip": True},
                    "entries_above_color_cap": int(np.count_nonzero(matrix > HILBERT_COUNT_COLOR_CAP))},
        "verification": "All five exact singleton-grid Hilbert values equal connected-component counts; rendered simplex counts checked",
        "mesh_view": mesh_view, "projection": "perspective", "focal_length": 1.25,
        "box_zoom": mesh_zoom, "projected_mesh_height_inches": mesh_height_inches,
        "figure_size_inches": figure_size, "output_dpi": dpi,
        "panel_layout": panel_layout, "slice_positions": positions,
        "slice_rendering": "Shaded faces, edges outside drawn faces, and vertices outside drawn faces/edges",
        "triangle_shading": "Matplotlib Poly3DCollection default light source",
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    """Render the d009 example using the configured local dataset."""
    for kind, path in generate_hilbert_count_roi(data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"]).items():
        print(f"{kind.upper()}: {path}")


if __name__ == "__main__":
    main()
