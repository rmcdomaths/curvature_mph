"""Compare localized dendrite components with Hilbert count summaries."""

from __future__ import annotations

import json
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_EDGE_LENGTH_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from constants.specifications import PresetFiltrationSpecifications
from figures.ds.component_localization_panels import (
    ANNOTATED_COMPONENT_COLOR,
    ANNOTATION_MARKER_COLOR,
    NO_MARKER_COMPONENT_COLOR,
    add_count_summary,
    component_legend_handles,
    plot_component_slice,
)
from figures.ds.style import HUMAN_ANNOTATION_COLOR
from figures.ds.survival_panels import plot_human_annotation_region
from plot.plot_meshes import fit_3d_axis_to_vertices, replace_3d_panels_with_rasters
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
from scripts.ds.precompute_edge_length_percentiles import (
    determine_distance_range_from_edge_length_percentiles,
)
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.filtrations import TFiltration


DEFAULT_DENDRITE_FILE_NUMS = ("d001", "d009", "d014")
DISTANCE_FILTRATION = PAPER_HILBERT_COUNT_CONFIGURATION.distance_filtration
HILBERT_DEGREE = 0
DEFAULT_HILBERT_RESOLUTION = (
    PAPER_HILBERT_COUNT_CONFIGURATION.hilbert_resolution
)
DEFAULT_EDGE_LENGTH_PERCENTILES_DIR = DS_EDGE_LENGTH_PERCENTILES_DIR
DEFAULT_CURVATURE_PERCENTILES_DIR = DS_CURVATURE_PERCENTILES_DIR
HILBERT_SURVIVAL_LINE_COLOR = "#6f879d"
HILBERT_SURVIVAL_MARKER_COLOR = "#173a5e"
HILBERT_DISTRIBUTION_COLOR = "#6f879d"
HILBERT_DISTRIBUTION_EDGE_COLOR = "#173a5e"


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
    view: tuple[float, float],
    views: Mapping[str, tuple[float, float]] | None,
) -> tuple[float, float]:
    selected_view = view if views is None else views.get(file_num, view)
    if len(selected_view) != 2:
        raise ValueError("Each view must contain (elevation, azimuth).")
    return float(selected_view[0]), float(selected_view[1])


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
    ax.grid(axis="y", color="0.85", linewidth=0.35, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=6.5,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel(
            r"Component-count threshold $\xi$",
            fontsize=7.25,
            labelpad=2.5,
        )
    if show_ylabel:
        ax.set_ylabel(
            r"Fraction with $\geq \xi$ components",
            fontsize=7.25,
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
    ax.grid(axis="y", color="0.85", linewidth=0.35, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=6.5,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel("Number of connected components", fontsize=7.25, labelpad=2.5)
    if show_ylabel:
        ax.set_ylabel("Probability", fontsize=7.25, labelpad=2.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("0.25")
        ax.spines[spine_name].set_linewidth(0.55)


def _filename_value(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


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
    edge_percentile: float = 95.0,
    edge_length_factor: float = 1.05,
    min_distance: float | None = PAPER_HILBERT_COUNT_CONFIGURATION.min_dist,
    max_distance: float = PAPER_HILBERT_COUNT_CONFIGURATION.max_dist,
    lower_curvature_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile
    ),
    upper_curvature_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile
    ),
    edge_length_percentiles_dir: str | Path = DEFAULT_EDGE_LENGTH_PERCENTILES_DIR,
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
    view: tuple[float, float] = (18.0, -72.0),
    views: Mapping[str, tuple[float, float]] | None = None,
    rasterize_localization_panels: bool = True,
    mesh_base_zoom: float = 1.2,
    auto_fit_mesh_panels: bool = True,
    mesh_fit_target_fraction: float = 0.95,
    mesh_fit_maximum_zoom: float = 1.65,
    figure_size: tuple[float, float] = (3.375, 4.9),
    publication_save_dir: str | Path | None = None,
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Plot localized components with Hilbert-count survival or mass functions."""
    selected_file_nums = _validated_file_nums(file_nums)
    edge_length_percentiles_dir = Path(edge_length_percentiles_dir)
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if min_distance is None:
        distance_range = determine_distance_range_from_edge_length_percentiles(
            mesh_type=mesh_type,
            edge_percentile=edge_percentile,
            edge_length_factor=edge_length_factor,
            max_dist=max_distance,
            edge_length_percentiles_dir=edge_length_percentiles_dir,
        )
    else:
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
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.05,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=figure_size, constrained_layout=False)
        grid = figure.add_gridspec(
            3,
            2,
            width_ratios=(0.42, 0.58),
            left=0.015,
            right=0.985,
            bottom=0.075,
            top=0.91,
            hspace=0.10,
            wspace=0.24,
        )

        mesh_axes = []
        count_axes = []
        results = []
        count_reference_axis = None

        for row, (file_num, loaded_sample, count_distribution) in enumerate(
            zip(selected_file_nums, loaded, count_distributions, strict=True)
        ):
            localization_grid = grid[row, 0].subgridspec(
                2,
                1,
                height_ratios=(0.82, 0.18),
                hspace=0,
            )
            mesh_ax = figure.add_subplot(localization_grid[0], projection="3d")
            summary_ax = figure.add_subplot(localization_grid[1])
            summary_ax.set_axis_off()
            if count_reference_axis is None:
                count_ax = figure.add_subplot(grid[row, 1])
                count_reference_axis = count_ax
            else:
                count_ax = figure.add_subplot(
                    grid[row, 1],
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
            )
            annotation_count = len(localized_slice.annotation_matches)
            add_count_summary(
                summary_ax,
                (
                    f"{localized_slice.component_count} components · "
                    f"{annotation_count} annotations\n"
                    f"{localized_slice.matched_component_count} matched · "
                    f"{localized_slice.unmarked_component_count} extra · "
                    f"{annotation_count - localized_slice.localized_psd_count} missed"
                ),
                facecolor="#f1f8fb",
                edgecolor=ANNOTATED_COMPONENT_COLOR,
                fontsize=4.7,
                y=0.5,
                verticalalignment="center",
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
                    linewidth=0.35,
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
                )
            figure.canvas.draw()

        if rasterize_localization_panels:
            mesh_axes = replace_3d_panels_with_rasters(
                figure,
                mesh_axes,
                dpi=dpi,
            )

        title_y = 0.965
        mesh_position = mesh_axes[0].get_position()
        count_position = count_axes[0].get_position()
        figure.text(
            (mesh_position.x0 + mesh_position.x1) / 2,
            title_y,
            "Bifiltration slice",
            ha="center",
            va="bottom",
            fontsize=7.25,
            fontweight="semibold",
        )
        component_legend = figure.legend(
            handles=component_legend_handles("missed"),
            labels=("matched\ncomponent", "extra\ncomponent", "missed\nannotation"),
            loc="upper center",
            bbox_to_anchor=(
                (mesh_position.x0 + mesh_position.x1) / 2,
                0.953,
            ),
            ncol=3,
            frameon=True,
            fancybox=True,
            framealpha=0.96,
            facecolor="white",
            edgecolor="#d6dce1",
            fontsize=4.25,
            handlelength=0.85,
            handletextpad=0.25,
            columnspacing=0.55,
            borderpad=0.28,
            labelspacing=0.2,
            borderaxespad=0,
            markerscale=0.82,
        )
        component_legend.set_zorder(30)
        figure.text(
            (count_position.x0 + count_position.x1) / 2,
            title_y,
            (
                "Hilbert-count survival function"
                if count_representation == "survival_function"
                else "Hilbert count distribution"
            ),
            ha="center",
            va="bottom",
            fontsize=7.25,
            fontweight="semibold",
        )
        figure.canvas.draw()
        xlabel_bounds = count_axes[-1].xaxis.label.get_window_extent(
            renderer=figure.canvas.get_renderer()
        )
        xlabel_center_y = figure.transFigure.inverted().transform(
            (0.0, (xlabel_bounds.y0 + xlabel_bounds.y1) / 2)
        )[1]
        filtration_annotation_fontsize = 7.25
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
        for row, count_ax in enumerate(count_axes):
            figure.text(
                0.018,
                count_ax.get_position().y1,
                f"({chr(ord('a') + row)})",
                ha="left",
                va="top",
                fontsize=7.5,
                fontweight="bold",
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
                label="Hilbert-count survival",
            )
            if count_representation == "survival_function"
            else Patch(
                facecolor=HILBERT_DISTRIBUTION_COLOR,
                edgecolor=HILBERT_DISTRIBUTION_EDGE_COLOR,
                linewidth=0.35,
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
                label="Human annotations",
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

    estimate_token = (
        "none"
        if hilbert_spine_estimate_percentage is None
        else _filename_value(hilbert_spine_estimate_percentage)
    )
    filename_stem = "_".join(
        (
            (
                "multi-dendrite-hilbert-count-survival"
                if count_representation == "survival_function"
                else "multi-dendrite-hilbert-count-distribution"
            ),
            f"samples-{'-'.join(selected_file_nums)}",
            f"mesh-{mesh_type}",
            f"curv-{curvature_type}-{curvature_filtration}",
            f"principal-radius-{_filename_value(principal_radius)}",
            f"slice-r-{_filename_value(slice_radius)}",
            f"c-{_filename_value(slice_curvature)}",
            (
                f"survival-max-{survival_max_threshold}"
                if count_representation == "survival_function"
                else f"count-max-{displayed_count_max}"
            ),
            f"estimate-pct-{estimate_token}",
            (
                "exclude-flagged-spine-annotations-"
                f"{exclude_flagged_spine_annotations}"
            ),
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
        "distance_range_source": (
            "edge_length_percentile" if min_distance is None else "explicit"
        ),
        "edge_percentile": edge_percentile,
        "edge_length_factor": edge_length_factor,
        "min_distance": min_distance,
        "max_distance": max_distance,
        "lower_curvature_percentile": lower_curvature_percentile,
        "upper_curvature_percentile": upper_curvature_percentile,
        "edge_length_percentiles_dir": str(edge_length_percentiles_dir),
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
            "annotation_marker_color": ANNOTATION_MARKER_COLOR,
            "annotation_display": "missed",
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
        "default_view": list(view),
        "sample_views": {
            result["file_num"]: list(result["view"]) for result in results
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
        edge_percentile=95.0,
        edge_length_factor=1.05,
        min_distance=configuration.min_dist,
        max_distance=configuration.max_dist,
        lower_curvature_percentile=configuration.lower_percentile,
        upper_curvature_percentile=configuration.upper_percentile,
        edge_length_percentiles_dir=DS_EDGE_LENGTH_PERCENTILES_DIR,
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
    )


def main() -> None:
    """Generate the main-paper figure from the configured local data directory."""
    result = generate_paper_figure(data_dir=Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]))
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
