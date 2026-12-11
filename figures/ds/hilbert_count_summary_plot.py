"""Compare localized dendrite components with Hilbert count summaries."""

from __future__ import annotations

import json
import warnings
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from constants.specifications import PresetFiltrationSpecifications
from figures.ds.component_localization_panels import (
    MeshView,
    ANNOTATED_COMPONENT_COLOR,
    NO_MARKER_COMPONENT_COLOR,
    LOCALIZATION_COUNT_LEGEND_STYLE,
    localization_count_legend_handles,
    plot_localization_count_bar,
    plot_component_slice,
)
from figures.ds.style import (
    HUMAN_ANNOTATION_COLOR, MISSED_ANNOTATION_COLOR,
    HILBERT_SURVIVAL_LINE_COLOR, HILBERT_SURVIVAL_MARKER_COLOR,
)
from figures.ds.survival_panels import plot_human_annotation_region
from plot.plot_meshes import (
    center_projected_vertices,
    fit_3d_axis_to_vertices,
    projected_inches_per_unit,
    rectangular_3d_panel,
    render_figure_rgb,
)
from preprocess.bio_data import TDS
from scripts.ds.component_localization import (
    DendriteAnnotations,
    load_dendrite_annotations,
    localize_slice,
    slice_metadata,
)
from scripts.ds.hilbert_count import (
    count_survival_function,
    estimate_spine_count_from_hilbert_matrix,
    hilbert_count_probability_distribution,
)
from scripts.ds.curvature_range_from_saved_percentiles import (
    curvature_range_from_saved_percentiles,
)
from scripts.ds.hilbert_matrix_from_saved_minpres import (
    hilbert_matrix_from_saved_minpres,
)
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.filtrations import TFiltration


DEFAULT_DENDRITE_FILE_NUMS = ("d001", "d009", "d014")
DISTANCE_FILTRATION = PAPER_HILBERT_COUNT_CONFIGURATION.distance_filtration
HILBERT_DEGREE = 0
DEFAULT_HILBERT_RESOLUTION = (
    PAPER_HILBERT_COUNT_CONFIGURATION.hilbert_resolution
)
DEFAULT_CURVATURE_PERCENTILES_DIR = DS_CURVATURE_PERCENTILES_DIR
HILBERT_DISTRIBUTION_COLOR = "#6f879d"
HILBERT_DISTRIBUTION_EDGE_COLOR = "#173a5e"
# Vertical layout in inches, so the figure height can change without moving
# the titles, legend, labels, or count bars relative to each other.
COLUMN_TITLE_MARGIN_INCHES = 0.16  # figure top to the column-title baseline
TOP_GRID_MARGIN_INCHES = 0.15  # figure top to the first row
PANEL_LABEL_DROP_INCHES = 0.05  # row top to the top of the panel letter
BOTTOM_GRID_MARGIN_INCHES = 0.3675
ROW_GAP_INCHES = 0.06
SURVIVAL_TOP_INSET_INCHES = 0.10  # keeps adjacent survival tick labels apart
COUNT_BAR_STRIP_INCHES = 0.17
COUNT_BAR_HEIGHT_INCHES = 0.085
COUNT_BAR_TOP_GAP_INCHES = 0.012  # mesh image bottom to count-bar top
COUNT_BAR_HORIZONTAL_PADDING = 0.02
COUNT_BAR_OUTSIDE_LABEL_OFFSET_INCHES = 0.035  # bar top to small-count leader end
COUNT_LEGEND_GAP_INCHES = 0.015  # last count bar bottom to the legend top
MESH_IMAGE_PAD_INCHES = 0.01
MESH_INK_THRESHOLD = 250  # an RGB pixel with any channel below this is mesh
SCALE_BAR_FONTSIZE = 5.2
SCALE_BAR_BOTTOM_INCHES = 0.02  # mesh-panel bottom to the scale bar
SCALE_BAR_LABEL_GAP_INCHES = 0.012
SCALE_BAR_CLEARANCE_INCHES = 0.015  # minimum mesh distance above the label


@dataclass(frozen=True)
class DendriteHilbertData:
    """Data needed for one component-localization and Hilbert-count row."""

    annotations: DendriteAnnotations
    filtration: TFiltration
    minimal_presentation_path: Path
    tds: TDS
    hilbert_matrix: np.ndarray


def _validated_file_nums(file_nums: Sequence[str]) -> tuple[str, str, str]:
    selected = tuple(str(file_num) for file_num in file_nums)
    if len(selected) != 3:
        raise ValueError("file_nums must contain exactly three dendrite IDs.")
    if len(set(selected)) != len(selected):
        raise ValueError("file_nums must contain three distinct dendrite IDs.")
    return selected


def _resolved_view(
    file_num: str,
    view: MeshView,
    views: Mapping[str, MeshView] | None,
) -> MeshView:
    selected_view = view if views is None else views.get(file_num, view)
    if len(selected_view) not in (2, 3):
        raise ValueError(
            "Each view must contain (elevation, azimuth) or "
            "(elevation, azimuth, roll)."
        )
    return tuple(float(angle) for angle in selected_view)


def _mesh_ink(image: np.ndarray) -> np.ndarray:
    """Boolean mask of non-white pixels in an RGB render."""
    return np.min(image, axis=2) < MESH_INK_THRESHOLD


def _crop_blank_rows(image: np.ndarray, *, pad_px: int) -> np.ndarray:
    """Remove white rows above and below the rendered mesh, keeping all columns."""
    ink_rows = np.flatnonzero(np.any(_mesh_ink(image), axis=1))
    if len(ink_rows) == 0:
        return image
    top = max(0, int(ink_rows[0]) - pad_px)
    bottom = min(image.shape[0], int(ink_rows[-1]) + 1 + pad_px)
    return image[top:bottom]


def _scale_bar_geometry(
    *,
    panel_width_inches: float,
    bar_inches: float,
    label: str,
    fontsize: float,
) -> dict[str, float]:
    """Scale-bar placement in inches from the mesh panel's lower-left corner.

    The bar is left-aligned with the count bar below, with its label centred
    above it. ``box_*`` is the region the mesh must not cover.
    """
    bar_left = panel_width_inches * COUNT_BAR_HORIZONTAL_PADDING / (
        1.0 + 2 * COUNT_BAR_HORIZONTAL_PADDING
    )
    bar_right = bar_left + bar_inches
    bar_center = (bar_left + bar_right) / 2
    label_width = 0.6 * len(label) * fontsize / 72  # conservative estimate
    label_bottom = SCALE_BAR_BOTTOM_INCHES + SCALE_BAR_LABEL_GAP_INCHES
    return {
        "bar_left": bar_left,
        "bar_right": bar_right,
        "bar_y": SCALE_BAR_BOTTOM_INCHES,
        "label_x": bar_center,
        "label_bottom": label_bottom,
        "box_left": max(0.0, min(bar_left, bar_center - label_width / 2)),
        "box_right": max(bar_right, bar_center + label_width / 2),
        "box_top": label_bottom + fontsize / 72 + SCALE_BAR_CLEARANCE_INCHES,
    }


def _place_mesh_above_scale_bar(
    panel_image: np.ndarray,
    *,
    scale_bar: dict[str, float] | None,
    dpi: int,
) -> tuple[np.ndarray, float, int]:
    """Move the mesh as low as possible without covering the scale bar.

    ``panel_image`` is the full off-screen render of the mesh panel. Returns the
    recomposed panel, the unused height above the mesh in inches, and the
    number of mesh pixels left inside the scale-bar box (0 when it is clear).
    """
    panel_height_px, panel_width_px = panel_image.shape[:2]
    mesh_image = _crop_blank_rows(
        panel_image, pad_px=int(round(MESH_IMAGE_PAD_INCHES * dpi))
    )
    mesh_height_px = mesh_image.shape[0]
    maximum_lift_px = panel_height_px - mesh_height_px
    lift_px = 0
    if scale_bar is not None:
        box_columns = slice(
            max(0, int(np.floor(scale_bar["box_left"] * dpi))),
            min(panel_width_px, int(np.ceil(scale_bar["box_right"] * dpi))),
        )
        box_height_px = int(np.ceil(scale_bar["box_top"] * dpi))
        ink_rows = np.flatnonzero(np.any(_mesh_ink(mesh_image)[:, box_columns], axis=1))
        if len(ink_rows):
            lowest_ink_height_px = mesh_height_px - 1 - int(ink_rows[-1])
            lift_px = max(0, box_height_px - lowest_ink_height_px)
    lift_px = min(lift_px, maximum_lift_px)

    composed = np.full_like(panel_image, 255)
    top = panel_height_px - lift_px - mesh_height_px
    composed[top:top + mesh_height_px] = mesh_image
    overlap_px = 0
    if scale_bar is not None:
        box_rows = slice(panel_height_px - box_height_px, panel_height_px)
        overlap_px = int(_mesh_ink(composed[box_rows, box_columns]).sum())
    return composed, top / dpi, overlap_px


def _add_scale_bar(
    ax: Axes,
    geometry: dict[str, float],
    *,
    label: str,
    fontsize: float,
) -> None:
    """Draw a scale bar from ``_scale_bar_geometry`` in a mesh panel."""
    figure = ax.get_figure()
    position = ax.get_position()
    width = position.width * figure.get_figwidth()
    height = position.height * figure.get_figheight()
    ax.plot(
        (geometry["bar_left"] / width, geometry["bar_right"] / width),
        (geometry["bar_y"] / height, geometry["bar_y"] / height),
        transform=ax.transAxes,
        color="0.15",
        linewidth=1.0,
        solid_capstyle="butt",
        clip_on=False,
    )
    ax.text(
        geometry["label_x"] / width,
        geometry["label_bottom"] / height,
        label,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        color="0.15",
    )


def _style_survival_axis(
    ax,
    *,
    max_threshold: int,
    show_xlabel: bool,
    show_ylabel: bool,
) -> None:
    ax.set_xlim(0, max_threshold)
    ax.set_ylim(0, 1.02)
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=8.0,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel(
            r"Component-count threshold $\xi$",
            fontsize=8.0,
            labelpad=2.5,
        )
    if show_ylabel:
        ax.set_ylabel(
            r"Fraction with $\geq \xi$ components",
            fontsize=8.0,
            labelpad=2.5,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("0.25")
        ax.spines[spine_name].set_linewidth(0.55)


def _style_probability_axis(
    ax,
    *,
    max_count: int,
    max_probability: float,
    show_xlabel: bool,
    show_ylabel: bool,
) -> None:
    """Style an empirical Hilbert count-probability panel."""
    ax.set_xlim(-0.5, max_count + 0.5)
    ax.set_ylim(0, min(1.02, max(0.05, 1.1 * max_probability)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=8.0,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel("Number of connected components", fontsize=8.0, labelpad=2.5)
    if show_ylabel:
        ax.set_ylabel("Probability", fontsize=8.0, labelpad=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("0.25")
        ax.spines[spine_name].set_linewidth(0.55)


def _load_dendrite_hilbert_data(
    *,
    file_num: str,
    data_dir: Path,
    minimal_presentation_root: Path,
    mesh_type: str,
    curvature_type: str,
    curvature_filtration: str,
    principal_radius: int,
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
    hilbert_resolution: tuple[int, int],
    exclude_flagged_spine_annotations: bool,
) -> DendriteHilbertData:
    """Load the Hilbert matrix and annotation locations for one summary row."""
    presentation_dir = minimal_presentation_directory(
        minimal_presentation_root,
        distance_filtration=DISTANCE_FILTRATION,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
    )
    tds = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=presentation_dir,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
        load_obj=True,
    )
    filtration = TFiltration(
        t_bio_data=tds,
        filtration_specification=PresetFiltrationSpecifications(
            distance_filtration=DISTANCE_FILTRATION,
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
        ).get(data_type="DS"),
    )
    hilbert_matrix = hilbert_matrix_from_saved_minpres(
        tds,
        distance_filtration=DISTANCE_FILTRATION,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        distance_range=distance_range,
        curvature_range=curvature_range,
        hilbert_resolution=hilbert_resolution,
    )
    return DendriteHilbertData(
        annotations=load_dendrite_annotations(data_dir, file_num),
        filtration=filtration,
        minimal_presentation_path=presentation_dir / f"{file_num}_minpres.pkl",
        tds=tds,
        hilbert_matrix=hilbert_matrix,
    )


def generate_multi_dendrite_publication_plot(
    *,
    data_dir: str | Path,
    minimal_presentation_root: str | Path,
    file_nums: Sequence[str] = DEFAULT_DENDRITE_FILE_NUMS,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    curvature_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.curvature_filtration
    ),
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
    min_distance: float = PAPER_HILBERT_COUNT_CONFIGURATION.min_dist,
    max_distance: float = PAPER_HILBERT_COUNT_CONFIGURATION.max_dist,
    lower_curvature_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile
    ),
    upper_curvature_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile
    ),
    curvature_percentiles_dir: str | Path = DEFAULT_CURVATURE_PERCENTILES_DIR,
    hilbert_resolution: tuple[int, int] = DEFAULT_HILBERT_RESOLUTION,
    exclude_flagged_spine_annotations: bool = (
        PAPER_HILBERT_COUNT_CONFIGURATION.exclude_flagged_spine_annotations
    ),
    slice_radius: float = 0.4,
    slice_curvature: float = 20.0,
    annotation_match_distance: float = 0.12,
    survival_max_threshold: int = 40,
    count_representation: Literal[
        "survival_function",
        "probability_distribution",
    ] = "survival_function",
    hilbert_spine_estimate_percentage: float | None = None,
    view: MeshView = (18.0, -72.0),
    views: Mapping[str, MeshView] | None = None,
    rasterize_localization_panels: bool = True,
    mesh_base_zoom: float = 1.2,
    auto_fit_mesh_panels: bool = True,
    mesh_fit_target_fraction: float = 0.95,
    mesh_fit_maximum_zoom: float = 1.65,
    figure_size: tuple[float, float] = (3.375, 4.9),
    scale_bar_length: float | None = None,
    mesh_length_unit: str = "µm",
    publication_save_dir: str | Path | None = None,
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Plot localized components with Hilbert-count survival or mass functions.

    ``scale_bar_length`` is in mesh-coordinate units, labelled with
    ``mesh_length_unit``; ``None`` omits the scale bars. Each bar is exact at
    the depth of its mesh's bounding-box centre under the perspective view.
    """
    selected_file_nums = _validated_file_nums(file_nums)
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    distance_range = (min_distance, max_distance)
    if curvature_filtration not in {"superlevel", "sublevel"}:
        raise ValueError(
            "curvature_filtration must be either 'superlevel' or 'sublevel'."
        )
    curvature_range, _ = curvature_range_from_saved_percentiles(
        curvature_percentiles_dir=curvature_percentiles_dir,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        curvature_type=curvature_type,
        curvature_percentiles=(lower_curvature_percentile, upper_curvature_percentile),
    )
    survival_max_threshold = int(survival_max_threshold)
    if survival_max_threshold < 1:
        raise ValueError("survival_max_threshold must be a positive integer.")
    annotation_match_distance = float(annotation_match_distance)
    if not np.isfinite(annotation_match_distance) or annotation_match_distance <= 0:
        raise ValueError("annotation_match_distance must be positive and finite.")
    if count_representation not in {"survival_function", "probability_distribution"}:
        raise ValueError(
            "count_representation must be 'survival_function' or 'probability_distribution'."
        )
    if (
        hilbert_spine_estimate_percentage is not None
        and not 0 < hilbert_spine_estimate_percentage <= 1
    ):
        raise ValueError(
            "hilbert_spine_estimate_percentage must be in (0, 1] or None."
        )
    if scale_bar_length is not None:
        scale_bar_length = float(scale_bar_length)
        if not np.isfinite(scale_bar_length) or scale_bar_length <= 0:
            raise ValueError("scale_bar_length must be positive and finite.")
    mesh_base_zoom = float(mesh_base_zoom)
    mesh_fit_target_fraction = float(mesh_fit_target_fraction)
    mesh_fit_maximum_zoom = float(mesh_fit_maximum_zoom)
    if not np.isfinite(mesh_base_zoom) or mesh_base_zoom <= 0:
        raise ValueError("mesh_base_zoom must be a positive finite value.")
    if (
        not np.isfinite(mesh_fit_target_fraction)
        or not 0 < mesh_fit_target_fraction <= 1
    ):
        raise ValueError("mesh_fit_target_fraction must be in (0, 1].")
    if (
        not np.isfinite(mesh_fit_maximum_zoom)
        or mesh_fit_maximum_zoom < mesh_base_zoom
    ):
        raise ValueError(
            "mesh_fit_maximum_zoom must be finite and at least mesh_base_zoom."
        )

    data_dir = Path(data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    minimal_presentation_root = Path(minimal_presentation_root)
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)

    loaded: list[DendriteHilbertData] = []
    for file_num in selected_file_nums:
        loaded.append(
            _load_dendrite_hilbert_data(
                file_num=file_num,
                data_dir=data_dir,
                minimal_presentation_root=minimal_presentation_root,
                mesh_type=mesh_type,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                principal_radius=principal_radius,
                distance_range=distance_range,
                curvature_range=curvature_range,
                hilbert_resolution=hilbert_resolution,
                exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
            )
        )

    count_distributions = [
        hilbert_count_probability_distribution(sample.hilbert_matrix)
        for sample in loaded
    ]
    displayed_count_max = (
        survival_max_threshold
        if count_representation == "survival_function"
        else max(
            max(distribution.size - 1 for distribution in count_distributions),
            max(
                int(count)
                for sample in loaded
                for count in sample.tds.spine_counts
            ),
        )
    )
    displayed_max_probability = max(
        float(np.max(distribution, initial=0.0))
        for distribution in count_distributions
    )

    style = {
        "font.family": "sans-serif",
        "font.size": 8.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.05,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    row_count = len(selected_file_nums)
    row_height_inches = (
        figure_size[1]
        - TOP_GRID_MARGIN_INCHES
        - BOTTOM_GRID_MARGIN_INCHES
        - (row_count - 1) * ROW_GAP_INCHES
    ) / row_count
    mesh_panel_height_inches = row_height_inches - COUNT_BAR_STRIP_INCHES
    if mesh_panel_height_inches <= 0:
        raise ValueError("figure_size is too short for the mesh panels.")
    bar_center = (
        COUNT_BAR_STRIP_INCHES
        - COUNT_BAR_TOP_GAP_INCHES
        - COUNT_BAR_HEIGHT_INCHES / 2
    ) / COUNT_BAR_STRIP_INCHES

    with plt.rc_context(style):
        figure = plt.figure(figsize=figure_size, constrained_layout=False)
        grid = figure.add_gridspec(
            row_count,
            2,
            width_ratios=(0.443, 0.557),
            left=0.015,
            right=0.985,
            bottom=BOTTOM_GRID_MARGIN_INCHES / figure_size[1],
            top=1.0 - TOP_GRID_MARGIN_INCHES / figure_size[1],
            hspace=ROW_GAP_INCHES / row_height_inches,
            wspace=0.36,
        )

        mesh_axes = []
        panel_axes = []
        count_axes = []
        results = []
        count_reference_axis = None

        for row, (file_num, loaded_sample, count_distribution) in enumerate(
            zip(selected_file_nums, loaded, count_distributions, strict=True)
        ):
            localization_grid = grid[row, 0].subgridspec(
                2,
                1,
                height_ratios=(mesh_panel_height_inches, COUNT_BAR_STRIP_INCHES),
                hspace=0,
            )
            if rasterize_localization_panels:
                # Render off-screen so the 3D panel can fill the rectangle.
                panel_ax = figure.add_subplot(localization_grid[0])
                panel_ax.set_axis_off()
                panel_position = panel_ax.get_position()
                _, mesh_ax = rectangular_3d_panel(
                    panel_position.width * figure.get_figwidth(),
                    panel_position.height * figure.get_figheight(),
                )
            else:
                mesh_ax = figure.add_subplot(
                    localization_grid[0], projection="3d"
                )
                panel_ax = mesh_ax
            panel_axes.append(panel_ax)
            summary_ax = figure.add_subplot(localization_grid[1])
            summary_ax.set_axis_off()
            # Inset from the row top so adjacent survival panels' tick labels
            # do not collide across the narrow row gap.
            count_cell = grid[row, 1].subgridspec(
                2,
                1,
                height_ratios=(
                    SURVIVAL_TOP_INSET_INCHES,
                    row_height_inches - SURVIVAL_TOP_INSET_INCHES,
                ),
                hspace=0,
            )[1]
            if count_reference_axis is None:
                count_ax = figure.add_subplot(count_cell)
                count_reference_axis = count_ax
            else:
                count_ax = figure.add_subplot(
                    count_cell,
                    sharex=count_reference_axis,
                    sharey=count_reference_axis,
                )

            sample_view = _resolved_view(file_num, view, views)
            annotations = loaded_sample.annotations.table
            localized_slice = localize_slice(
                label="Publication summary slice",
                bifiltration=loaded_sample.filtration.filtration,
                distance_threshold=slice_radius,
                curvature_threshold=slice_curvature,
                curvature_filtration=curvature_filtration,
                annotations=annotations,
                annotation_match_distance=annotation_match_distance,
            )
            plot_component_slice(
                mesh_ax,
                mesh=loaded_sample.tds.mesh,
                bifiltration=loaded_sample.filtration.filtration,
                localized_slice=localized_slice,
                annotations=annotations,
                view=sample_view,
                box_zoom=mesh_base_zoom,
                annotation_display="missed",
                annotation_color=MISSED_ANNOTATION_COLOR,
            )
            annotation_count = len(localized_slice.annotation_matches)
            plot_localization_count_bar(
                summary_ax,
                matched=localized_slice.matched_component_count,
                unmatched=localized_slice.unmarked_component_count,
                missed=annotation_count - localized_slice.localized_psd_count,
                show_labels=False,
                horizontal_padding=COUNT_BAR_HORIZONTAL_PADDING,
                bar_height=COUNT_BAR_HEIGHT_INCHES / COUNT_BAR_STRIP_INCHES,
                bar_center=bar_center,
                outside_label_side="above",
                outside_label_y=bar_center
                + (
                    COUNT_BAR_HEIGHT_INCHES / 2
                    + COUNT_BAR_OUTSIDE_LABEL_OFFSET_INCHES
                )
                / COUNT_BAR_STRIP_INCHES,
                leader_shrink_points=0.0,
                leader_linewidth=0.8,
                attach_label_to_leader=True,
            )

            if count_representation == "survival_function":
                thresholds = np.arange(1, survival_max_threshold + 1, dtype=int)
                survival = count_survival_function(
                    loaded_sample.hilbert_matrix,
                    thresholds,
                )
                count_ax.plot(
                    thresholds,
                    survival,
                    color=HILBERT_SURVIVAL_LINE_COLOR,
                    linewidth=1.3,
                    zorder=5,
                )
                count_ax.scatter(
                    thresholds,
                    survival,
                    s=2.5,
                    color=HILBERT_SURVIVAL_MARKER_COLOR,
                    edgecolors="none",
                    zorder=6,
                )
            else:
                displayed_counts = np.arange(
                    min(count_distribution.size, displayed_count_max + 1)
                )
                count_ax.bar(
                    displayed_counts,
                    count_distribution[displayed_counts],
                    width=0.8,
                    color=HILBERT_DISTRIBUTION_COLOR,
                    edgecolor=HILBERT_DISTRIBUTION_EDGE_COLOR,
                    linewidth=0.5,
                    zorder=2,
                )

            human_spine_counts = tuple(
                int(count) for count in loaded_sample.tds.spine_counts
            )
            plot_human_annotation_region(count_ax, human_spine_counts)

            hilbert_spine_estimate = None
            if hilbert_spine_estimate_percentage is not None:
                hilbert_spine_estimate = estimate_spine_count_from_hilbert_matrix(
                    loaded_sample.hilbert_matrix,
                    hilbert_spine_estimate_percentage,
                )
                count_ax.axvline(
                    hilbert_spine_estimate,
                    color="0.1",
                    linestyle=":",
                    linewidth=0.9,
                    zorder=1,
                )

            if count_representation == "survival_function":
                _style_survival_axis(
                    count_ax,
                    max_threshold=survival_max_threshold,
                    show_xlabel=row == len(selected_file_nums) - 1,
                    show_ylabel=row == len(selected_file_nums) // 2,
                )
            else:
                _style_probability_axis(
                    count_ax,
                    max_count=displayed_count_max,
                    max_probability=displayed_max_probability,
                    show_xlabel=row == len(selected_file_nums) - 1,
                    show_ylabel=row == 1,
                )
            mesh_axes.append(mesh_ax)
            count_axes.append(count_ax)
            results.append(
                {
                    "file_num": file_num,
                    "view": sample_view,
                    "mesh_box_zoom": mesh_base_zoom,
                    "human_spine_counts": list(human_spine_counts),
                    "hilbert_count_probabilities": count_distribution.tolist(),
                    "hilbert_spine_estimate": hilbert_spine_estimate,
                    "component_localization": slice_metadata(localized_slice),
                    "annotation_files": [
                        str(path) for path in loaded_sample.annotations.paths
                    ],
                    "annotation_trial_counts": list(
                        loaded_sample.annotations.trial_counts
                    ),
                    "discarded_non_synapse_ids_by_trial": (
                        loaded_sample.annotations.discarded_ids_by_trial
                    ),
                    "minimal_presentation_path": (
                        loaded_sample.minimal_presentation_path
                    ),
                }
            )

        if auto_fit_mesh_panels:
            for mesh_ax, loaded_sample, result in zip(
                mesh_axes,
                loaded,
                results,
                strict=True,
            ):
                result["mesh_box_zoom"] = fit_3d_axis_to_vertices(
                    mesh_ax,
                    np.asarray(loaded_sample.tds.mesh.vertices, dtype=float),
                    initial_zoom=mesh_base_zoom,
                    target_fraction=mesh_fit_target_fraction,
                    maximum_zoom=mesh_fit_maximum_zoom,
                    fit_region=(
                        "figure" if rasterize_localization_panels else "axes"
                    ),
                )
            figure.canvas.draw()

        for mesh_ax, loaded_sample, result in zip(
            mesh_axes,
            loaded,
            results,
            strict=True,
        ):
            mesh_vertices = np.asarray(loaded_sample.tds.mesh.vertices, dtype=float)
            if rasterize_localization_panels:
                center_projected_vertices(mesh_ax, mesh_vertices)
            mesh_ax.get_figure().canvas.draw()
            result["mesh_inches_per_unit"] = projected_inches_per_unit(
                mesh_ax,
                np.asarray(loaded_sample.tds.mesh.vertices, dtype=float),
            )

        scale_bar_label = (
            None
            if scale_bar_length is None
            else f"{scale_bar_length:g} {mesh_length_unit}"
        )
        panel_width_inches = panel_axes[0].get_position().width * figure_size[0]
        scale_bars = [
            None
            if scale_bar_length is None
            else _scale_bar_geometry(
                panel_width_inches=panel_width_inches,
                bar_inches=scale_bar_length * result["mesh_inches_per_unit"],
                label=scale_bar_label,
                fontsize=SCALE_BAR_FONTSIZE,
            )
            for result in results
        ]
        if rasterize_localization_panels:
            for panel_ax, mesh_ax, scale_bar, result in zip(
                panel_axes, mesh_axes, scale_bars, results, strict=True
            ):
                panel_image, unused_height, overlap_px = _place_mesh_above_scale_bar(
                    render_figure_rgb(mesh_ax.get_figure(), dpi=dpi),
                    scale_bar=scale_bar,
                    dpi=dpi,
                )
                result["mesh_unused_height_inches"] = unused_height
                result["scale_bar_mesh_overlap_pixels"] = overlap_px
                if overlap_px:
                    warnings.warn(
                        f"{result['file_num']}: the mesh covers {overlap_px} "
                        "pixels of the scale-bar region.",
                        stacklevel=2,
                    )
                panel_ax.imshow(panel_image, interpolation="nearest", aspect="auto")
                panel_ax.set_axis_off()
            mesh_axes = panel_axes

        for panel_ax, scale_bar in zip(mesh_axes, scale_bars, strict=True):
            if scale_bar is not None:
                _add_scale_bar(
                    panel_ax,
                    scale_bar,
                    label=scale_bar_label,
                    fontsize=SCALE_BAR_FONTSIZE,
                )

        title_y = 1.0 - COLUMN_TITLE_MARGIN_INCHES / figure.get_figheight()
        mesh_position = mesh_axes[0].get_position()
        count_position = count_axes[0].get_position()
        figure.text(
            (mesh_position.x0 + mesh_position.x1) / 2,
            title_y,
            "Bifiltration slice",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="semibold",
        )
        figure.text(
            count_position.x1,
            title_y,
            (
                "Hilbert-count survival curve"
                if count_representation == "survival_function"
                else "Hilbert count distribution"
            ),
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="semibold",
        )
        figure.canvas.draw()
        xlabel_bounds = count_axes[-1].xaxis.label.get_window_extent(
            renderer=figure.canvas.get_renderer()
        )
        xlabel_center_y = figure.transFigure.inverted().transform(
            (0.0, (xlabel_bounds.y0 + xlabel_bounds.y1) / 2)
        )[1]
        filtration_annotation_fontsize = 8.0
        filtration_annotation_line_spacing = (
            filtration_annotation_fontsize * 1.2 / 72 / figure.get_figheight()
        )
        filtration_annotation_x = (mesh_position.x0 + mesh_position.x1) / 2
        figure.text(
            filtration_annotation_x,
            xlabel_center_y + filtration_annotation_line_spacing,
            f"Radius: {float(slice_radius):g}",
            ha="center",
            va="center",
            fontsize=filtration_annotation_fontsize,
            color="0.12",
        )
        figure.text(
            filtration_annotation_x,
            xlabel_center_y,
            f"Curvature threshold: {float(slice_curvature):g}",
            ha="center",
            va="center",
            fontsize=filtration_annotation_fontsize,
            color="0.12",
        )
        for row, panel_ax in enumerate(mesh_axes):
            figure.text(
                0.018,
                panel_ax.get_position().y1
                - PANEL_LABEL_DROP_INCHES / figure.get_figheight(),
                f"({chr(ord('a') + row)})",
                ha="left",
                va="top",
                fontsize=8.0,
                fontweight="bold",
            )
        # Shared category legend just below the last count bar.
        last_bar_bottom_inches = (
            summary_ax.get_position().y0 * figure.get_figheight()
            + bar_center * COUNT_BAR_STRIP_INCHES
            - COUNT_BAR_HEIGHT_INCHES / 2
        )
        figure.legend(
            handles=localization_count_legend_handles(),
            loc="upper center",
            bbox_to_anchor=(
                (mesh_position.x0 + mesh_position.x1) / 2,
                (last_bar_bottom_inches - COUNT_LEGEND_GAP_INCHES)
                / figure.get_figheight(),
            ),
            bbox_transform=figure.transFigure,
            **LOCALIZATION_COUNT_LEGEND_STYLE,
        )

        hilbert_legend_handle = (
            Line2D(
                [0],
                [0],
                color=HILBERT_SURVIVAL_LINE_COLOR,
                linewidth=0.9,
                marker="o",
                markersize=2.0,
                markerfacecolor=HILBERT_SURVIVAL_MARKER_COLOR,
                markeredgewidth=0,
                label="Hilbert-count\nsurvival curve",
            )
            if count_representation == "survival_function"
            else Patch(
                facecolor=HILBERT_DISTRIBUTION_COLOR,
                edgecolor=HILBERT_DISTRIBUTION_EDGE_COLOR,
                linewidth=0.5,
                label="Hilbert count probability",
            )
        )
        legend_handles = [
            hilbert_legend_handle,
            Line2D(
                [0],
                [0],
                color=HUMAN_ANNOTATION_COLOR,
                linestyle="--",
                linewidth=0.8,
                label="Human\nannotations",
            ),
        ]
        if hilbert_spine_estimate_percentage is not None:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    color="0.1",
                    linestyle=":",
                    linewidth=0.9,
                    label="Hilbert-derived estimate",
                )
            )
        count_axes[0].legend(
            handles=legend_handles,
            loc="upper right",
            fontsize=5.75,
            frameon=False,
            handlelength=1.6,
            handletextpad=0.45,
            borderaxespad=0.3,
            labelspacing=0.25,
        )

    filename_stem = "_".join(
        (
            (
                "hilbert-count-survival"
                if count_representation == "survival_function"
                else "hilbert-count-distribution"
            ),
            "-".join(selected_file_nums),
        )
    )

    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    filtration_specification = loaded[0].filtration.filtration_specification
    provenance = {
        "figure": (
            "multi_dendrite_hilbert_count_survival"
            if count_representation == "survival_function"
            else "multi_dendrite_hilbert_count_distribution"
        ),
        "count_representation": count_representation,
        "file_nums": list(selected_file_nums),
        "mesh_type": mesh_type,
        "distance_filtration": DISTANCE_FILTRATION,
        "curvature_type": curvature_type,
        "curvature_filtration": curvature_filtration,
        "principal_radius": principal_radius,
        "distance_range_source": "explicit",
        "min_distance": min_distance,
        "max_distance": max_distance,
        "lower_curvature_percentile": lower_curvature_percentile,
        "upper_curvature_percentile": upper_curvature_percentile,
        "curvature_percentiles_dir": str(curvature_percentiles_dir),
        "distance_range": list(distance_range),
        "curvature_range": list(curvature_range),
        "hilbert_resolution": list(hilbert_resolution),
        "exclude_flagged_spine_annotations": exclude_flagged_spine_annotations,
        "human_annotation_policy": (
            "exclude rows marked exclude"
            if exclude_flagged_spine_annotations
            else "include rows marked exclude"
        ),
        "slice_radius": slice_radius,
        "slice_curvature": slice_curvature,
        "component_localization": {
            "annotation_match_distance": annotation_match_distance,
            "annotation_policy": (
                "Median nonzero PSD active-zone coordinate per synapse ID; "
                "match locations included in at least one of four trials and "
                "display only annotations missed at the plotted slice."
            ),
            "annotation_id_filter": "identifier contains '_sy'",
            "samples": {
                result["file_num"]: {
                    "localization": result["component_localization"],
                    "annotation_files": result["annotation_files"],
                    "annotation_trial_counts": result["annotation_trial_counts"],
                    "discarded_non_synapse_ids_by_trial": (
                        result["discarded_non_synapse_ids_by_trial"]
                    ),
                }
                for result in results
            },
            "component_with_annotation_color": ANNOTATED_COMPONENT_COLOR,
            "component_without_annotation_color": NO_MARKER_COMPONENT_COLOR,
            "annotation_marker_color": MISSED_ANNOTATION_COLOR,
            "annotation_marker_shape": "star",
            "annotation_display": "missed",
            "count_bar": {
                "categories": ["matched", "unmatched", "missed"],
                "count_fields": [
                    "components_with_included_psd_marker",
                    "components_without_included_psd_marker",
                    "included_psd_markers_missed",
                ],
                "normalization": "sum of the three category counts",
                "labels": "absolute counts; shared category legend below the last count bar",
                "interpretation": "count composition at displayed slice, not annotation recovery rate",
            },
        },
        "hilbert_degree": HILBERT_DEGREE,
        "survival_max_threshold": survival_max_threshold,
        "displayed_count_max": displayed_count_max,
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "hilbert_count_probability_distributions": {
            result["file_num"]: result["hilbert_count_probabilities"]
            for result in results
        },
        "hilbert_spine_estimate_percentage": hilbert_spine_estimate_percentage,
        "view_angles": "(elevation, azimuth[, roll]) in degrees",
        "default_view": list(view),
        "sample_views": {
            result["file_num"]: list(result["view"]) for result in results
        },
        "mesh_scale_bars": {
            "length_mesh_units": scale_bar_length,
            "label_unit": mesh_length_unit if scale_bar_length is not None else None,
            "reference_depth": "mesh vertex bounding-box centre (perspective projection)",
            "displayed_inches_per_mesh_unit": {
                result["file_num"]: result["mesh_inches_per_unit"]
                for result in results
            },
            "position": (
                "mesh-panel bottom left, left-aligned with the count bar"
            ),
            "mesh_overlap_pixels": {
                result["file_num"]: result.get("scale_bar_mesh_overlap_pixels")
                for result in results
            },
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                result["file_num"]: str(result["minimal_presentation_path"])
                for result in results
            },
        },
        "filtration_scaling": {
            "distance": filtration_specification.scale_points,
            "curvature": filtration_specification.scale_curvature,
        },
        "curvature_clipping_percentiles": loaded[0].tds.clip_curvature_percentiles,
        "mesh_panel_fit": {
            "automatic": bool(auto_fit_mesh_panels),
            "base_zoom": mesh_base_zoom,
            "target_fraction": mesh_fit_target_fraction,
            "maximum_zoom": mesh_fit_maximum_zoom,
            "sample_box_zooms": {
                result["file_num"]: result["mesh_box_zoom"] for result in results
            },
        },
        "figure_size_inches": list(figure_size),
        "row_layout_inches": {
            "row_height": row_height_inches,
            "row_gap": ROW_GAP_INCHES,
            "mesh_panel": mesh_panel_height_inches,
            "survival_top_inset": SURVIVAL_TOP_INSET_INCHES,
            "count_bar_strip": COUNT_BAR_STRIP_INCHES,
            "count_bar_height": COUNT_BAR_HEIGHT_INCHES,
            "mesh_image": (
                "projected mesh centred, then moved as low as possible "
                "without covering the scale bar"
            ),
            "mesh_unused_height_above": {
                result["file_num"]: result.get("mesh_unused_height_inches")
                for result in results
            },
        },
        "rasterize_localization_panels": rasterize_localization_panels,
        "output_dpi": dpi,
        "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
        "numpy_version": np.__version__,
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
        "file_nums": selected_file_nums,
        "samples": results,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def generate_paper_figure(
    *,
    data_dir: str | Path,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
) -> dict[str, object]:
    """Render the main-paper figure with the retained manuscript settings."""
    configuration = PAPER_HILBERT_COUNT_CONFIGURATION
    return generate_multi_dendrite_publication_plot(
        data_dir=data_dir,
        minimal_presentation_root=DS_MINIMAL_PRESENTATIONS_ROOT,
        publication_save_dir=publication_save_dir,
        file_nums=("d014", "d009", "d000"),
        mesh_type=configuration.mesh_type,
        curvature_type=configuration.curvature_type,
        curvature_filtration=configuration.curvature_filtration,
        principal_radius=configuration.principal_radius,
        min_distance=configuration.min_dist,
        max_distance=configuration.max_dist,
        lower_curvature_percentile=configuration.lower_percentile,
        upper_curvature_percentile=configuration.upper_percentile,
        curvature_percentiles_dir=DS_CURVATURE_PERCENTILES_DIR,
        hilbert_resolution=configuration.hilbert_resolution,
        exclude_flagged_spine_annotations=configuration.exclude_flagged_spine_annotations,
        slice_radius=0.5,
        slice_curvature=30.0,
        annotation_match_distance=0.12,
        survival_max_threshold=90,
        count_representation="survival_function",
        hilbert_spine_estimate_percentage=None,
        view=(18.0, -66.0),
        # Image-plane roll only: it lays each dendrite roughly horizontal
        # without changing which surfaces or annotations are occluded.
        views={
            "d014": (18.0, -66.0, 64.0),
            # Rotated 180 degrees from -70 so the scale-bar corner is free.
            "d009": (18.0, -66.0, 110.0),
            "d000": (18.0, -66.0, -82.0),
        },
        figure_size=(3.375, 3.455),
        scale_bar_length=1.0,
        mesh_length_unit="µm",
    )


def main() -> None:
    """Generate the main-paper figure from the configured local data directory."""
    result = generate_paper_figure(data_dir=Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]))
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
