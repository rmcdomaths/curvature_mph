"""Illustrate the human-count survival construction and Hilbert comparison, d011."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from figures.ds.style import COMPARISON_STYLE, HUMAN_ANNOTATION_COLOR
from plot.plot_meshes import plot_mesh_surface
from preprocess.bio_data import TDS
from scripts.ds.curvature_range_from_saved_percentiles import (
    curvature_range_from_saved_percentiles,
)
from scripts.ds.hilbert_count import count_survival_function
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory


def generate_human_count_survival_construction(
    *,
    data_dir: str | Path,
    publication_save_dir: str | Path | None = None,
    dpi: int = 600,
) -> dict[str, Path]:
    """Show four equally weighted annotation trials and uniform-grid Hilbert counts.

    The threshold 8 illustrates the inclusive count-survival convention; it is
    not a spine-count estimate or a selected analysis hyperparameter.
    """
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    data_dir = Path(data_dir).expanduser()
    output_dir = (
        Path(publication_save_dir).expanduser()
        if publication_save_dir is not None else DS_PUBLICATION_FIGURES_DIR
    )
    presentation_dir = minimal_presentation_directory(
        DS_MINIMAL_PRESENTATIONS_ROOT,
        distance_filtration=config.distance_filtration,
        curvature_type=config.curvature_type,
        curvature_filtration=config.curvature_filtration,
        mesh_type=config.mesh_type,
        principal_radius=config.principal_radius,
    )
    curvature_range, curvature_artifact = curvature_range_from_saved_percentiles(
        mesh_type=config.mesh_type,
        principal_radius=config.principal_radius,
        curvature_type=config.curvature_type,
        curvature_percentiles=(config.lower_percentile, config.upper_percentile),
        curvature_percentiles_dir=DS_CURVATURE_PERCENTILES_DIR,
    )
    tds = TDS(
        file_num="d011", data_dir=data_dir, save_dir=presentation_dir,
        mesh_type=config.mesh_type, principal_radius=config.principal_radius,
        exclude_flagged_spine_annotations=config.exclude_flagged_spine_annotations,
        load_obj=True,
    )
    human_counts = np.asarray(tds.spine_counts, dtype=int)
    if human_counts.shape != (4,):
        raise ValueError("This illustration requires four human annotation trials.")
    matrix = hilbert_matrix_from_saved_minpres(
        tds,
        distance_filtration=config.distance_filtration,
        curvature_type=config.curvature_type,
        curvature_filtration=config.curvature_filtration,
        distance_range=config.distance_range(),
        curvature_range=curvature_range,
        hilbert_resolution=config.hilbert_resolution,
    )
    max_threshold = int(max(matrix.max(), human_counts.max())) + 1
    display_max_threshold = max(20, max_threshold + 3)
    thresholds = np.arange(display_max_threshold + 1, dtype=int)
    human_survival = count_survival_function(human_counts, thresholds)
    hilbert_survival = count_survival_function(matrix, thresholds)
    illustration_threshold = 8
    included = human_counts >= illustration_threshold
    illustrated_fraction = float(included.mean())
    figure_size = (7.0, 4.2)
    mesh_view, mesh_zoom = (18.0, -66.0), 1.2
    hilbert_color = "#173a5e"
    threshold_color = "0.45"
    threshold_region_color = "0.94"

    with plt.rc_context(COMPARISON_STYLE):
        figure = plt.figure(figsize=figure_size)
        grid = figure.add_gridspec(
            2, 2, width_ratios=(0.95, 1.2), height_ratios=(0.85, 1.15),
            left=0.025, right=0.975, bottom=0.17, top=0.87,
            wspace=0.28, hspace=0.65,
        )
        mesh_ax = figure.add_subplot(grid[:, 0], projection="3d")
        counts_ax = figure.add_subplot(grid[0, 1])
        survival_ax = figure.add_subplot(grid[1, 1], sharex=counts_ax)
        _, _, surface = plot_mesh_surface(
            mesh=tds.mesh, ax=mesh_ax, color="#c8cdd2",
            add_lighting=True, ambient=0.58, diffuse=0.42,
            view=mesh_view, show_axes=False,
        )
        surface.set_rasterized(True)
        surface.set_clip_on(False)
        mesh_ax.set_box_aspect((1, 1, 1), zoom=mesh_zoom)
        figure.text(
            0.22, 0.90, "(a) Dendrite segment d011",
            ha="center", fontsize=8, fontweight="semibold",
        )

        trials = np.arange(1, 5)
        counts_ax.axvspan(
            illustration_threshold, display_max_threshold,
            facecolor=threshold_region_color, edgecolor="none", zorder=0,
        )
        counts_ax.scatter(
            human_counts, trials, s=28,
            color=HUMAN_ANNOTATION_COLOR, linewidths=0, zorder=5,
        )
        for count, trial in zip(human_counts, trials):
            counts_ax.annotate(
                str(count), (count, trial),
                xytext=(-4, 0),
                textcoords="offset points",
                ha="right", va="center", fontsize=8,
            )
        counts_ax.set_yticks(trials, [f"Trial {trial}" for trial in trials])
        counts_ax.set_ylim(4.65, 0.35)
        counts_ax.set_xlabel("Human spine count", labelpad=2.5)
        counts_ax.set_title(
            "(b) Four human annotation counts", loc="left", fontsize=8,
            fontweight="semibold", pad=6,
        )
        # Lines guide the eye between the inclusive integer-threshold values.
        survival_ax.plot(
            thresholds, human_survival,
            color=HUMAN_ANNOTATION_COLOR, linewidth=1.3,
            label=r"$A_S(\xi)$", zorder=4,
        )
        survival_ax.scatter(
            thresholds, human_survival, s=6,
            color=HUMAN_ANNOTATION_COLOR, linewidths=0, zorder=5,
        )
        survival_ax.plot(
            thresholds, hilbert_survival, color=hilbert_color,
            linewidth=1.3, label=r"$h_S(\xi)$", zorder=3,
        )
        survival_ax.scatter(
            thresholds, hilbert_survival, s=6,
            color=hilbert_color, linewidths=0, zorder=3.5,
        )
        survival_ax.scatter(
            [illustration_threshold], [illustrated_fraction], s=28,
            color=HUMAN_ANNOTATION_COLOR, edgecolors="white", linewidths=0.6,
            zorder=6,
        )
        survival_ax.hlines(
            illustrated_fraction, 0, illustration_threshold,
            color=threshold_color, linestyle=":", linewidth=0.8,
        )
        survival_ax.set_title(
            "(c) Count survival functions", loc="left", fontsize=8,
            fontweight="semibold", pad=6,
        )
        survival_ax.set_xlabel(r"Count threshold $\xi$", labelpad=2.5)
        survival_ax.set_ylabel(r"Fraction with count $\geq\xi$", labelpad=2.5)
        survival_ax.set_ylim(0, 1.05)
        survival_ax.set_yticks((0, 0.25, 0.5, 0.75, 1))
        survival_ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
        survival_ax.legend(
            loc="upper right", bbox_to_anchor=(0.98, 0.98),
            frameon=True, facecolor="white", edgecolor="none",
            framealpha=1, fontsize=8,
            handlelength=1.8, handletextpad=0.5,
        )
        survival_ax.annotate(
            rf"$A_S({illustration_threshold})={int(included.sum())}/4={illustrated_fraction:g}$",
            (illustration_threshold, illustrated_fraction),
            xytext=(-6, -8), textcoords="offset points",
            ha="right", va="top",
            fontsize=8, color=HUMAN_ANNOTATION_COLOR,
        )
        for ax in (counts_ax, survival_ax):
            ax.axvline(
                illustration_threshold, color=threshold_color,
                linestyle=":", linewidth=0.8, zorder=2,
            )
            ax.set_xlim(0, display_max_threshold)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=2.5, width=0.55, pad=1.5)

        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "ds-human-count-survival-construction-d011"
        paths = {suffix: output_dir / f"{stem}.{suffix}" for suffix in ("png", "pdf", "json")}
        # Trim only vertical whitespace, preserving the full 7-inch width.
        figure.canvas.draw()
        content_bounds = figure.get_tightbbox(figure.canvas.get_renderer())
        vertical_padding = 0.04  # Inches around the visible content.
        export_bounds = Bbox.from_extents(
            0, content_bounds.y0 - vertical_padding,
            figure_size[0], content_bounds.y1 + vertical_padding,
        )
        export_size = (export_bounds.width, export_bounds.height)
        figure.savefig(paths["png"], dpi=dpi, bbox_inches=export_bounds, pad_inches=0)
        figure.savefig(paths["pdf"], dpi=dpi, bbox_inches=export_bounds, pad_inches=0)
        plt.close(figure)

    metadata = {
        "figure": "d011_human_count_survival_construction",
        "file_num": "d011", "configuration": asdict(config),
        "mesh_path": str(tds.obj_file), "mesh_view": mesh_view, "mesh_zoom": mesh_zoom,
        "annotation_paths": [
            str(data_dir / f"spine_head_analysis.trial_{trial}.csv") for trial in trials
        ],
        "annotation_trials": trials.tolist(), "human_spine_counts": human_counts.tolist(),
        "human_survival_definition": "A_S(xi) = (1/4) sum_j 1_[xi,infinity)(n_j)",
        "human_survival_definition_latex": r"A_S(\xi)=\frac{1}{4}\sum_{j=1}^{4}\mathbbm{1}_{[\xi,\infty)}(n_j)",
        "human_probability_measure": "uniform_over_four_annotation_trials",
        "hilbert_survival_definition": "h_S(xi) = fraction of Hilbert-matrix entries >= xi",
        "hilbert_probability_measure": "uniform_over_distance_curvature_grid_entries",
        "hilbert_degree": 0, "hilbert_matrix_shape": list(matrix.shape),
        "hilbert_grid_entry_count": int(matrix.size),
        "minimal_presentation_path": str(presentation_dir / "d011_minpres.pkl"),
        "minimal_presentation_quantized": False,
        "curvature_percentile_artifact": str(curvature_artifact),
        "curvature_range": curvature_range,
        "thresholds": thresholds.tolist(), "human_survival": human_survival.tolist(),
        "hilbert_survival": hilbert_survival.tolist(),
        "survival_rendering": {
            "human": "inclusive integer-threshold values marked by dots and connected by line segments",
            "hilbert": "integer-threshold values marked by dots and connected by line segments",
        },
        "illustration_threshold": illustration_threshold,
        "illustration_fraction": illustrated_fraction,
        "human_count_region": {
            "bounds": [illustration_threshold, display_max_threshold],
            "interpretation": "counts at least the illustration threshold",
            "fill_color": threshold_region_color,
            "marker_style": "uniform filled dots for all four human counts",
        },
        "threshold_guide_color": threshold_color,
        "survival_y_limits": [0, 1.05],
        "illustration_interpretation": "inclusive threshold example, not a spine-count estimate",
        "comparison_interpretation": "aggregate count agreement, not spatial correspondence",
        "axis_limits": [0, display_max_threshold], "figure_size_inches": figure_size,
        "export_size_inches": export_size,
        "vertical_export_padding_inches": vertical_padding,
        "output_dpi": dpi, "human_color": HUMAN_ANNOTATION_COLOR,
        "hilbert_color": hilbert_color,
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    """Render from the local data directory supplied through the environment."""
    paths = generate_human_count_survival_construction(
        data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"],
    )
    for kind, path in paths.items():
        print(f"{kind.upper()}: {path}")


if __name__ == "__main__":
    main()
