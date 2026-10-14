"""Illustrate d004's geodesic count distribution and its survival construction.

Run with ``python -m figures.ds.hilbert_count_survival_construction`` and set
DENDRITIC_SPINE_DATA_DIR to the local data directory.
"""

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


from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from plot.plot_meshes import plot_mesh_surface
from preprocess.bio_data import TDS
from scripts.ds.hilbert_count import (
    count_survival_function,
    hilbert_count_probability_distribution,
)
from scripts.ds.curvature_range_from_saved_percentiles import (
    curvature_range_from_saved_percentiles,
)
from scripts.ds.hilbert_matrix_from_saved_minpres import (
    hilbert_matrix_from_saved_minpres,
)
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory


def generate_d004_survival_construction(
    *,
    data_dir: str | Path,
    publication_save_dir: str | Path | None = None,
    illustration_threshold: int | None = None,
    dpi: int = 600,
) -> dict[str, Path]:
    """Plot the empirical grid-count PMF and h_S(xi) = P(N >= xi).

    All grid entries have equal weight. The highlighted threshold is illustrative,
    not a spine-count estimate; by default it is the median grid count.
    Scientific settings come from the current paper reference configuration.
    """
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    if config.distance_filtration != "geodesic":
        raise ValueError("This figure requires a geodesic paper configuration.")
    data_dir = Path(data_dir).expanduser()
    output_dir = (
        Path(publication_save_dir)
        if publication_save_dir is not None
        else DS_PUBLICATION_FIGURES_DIR
    )
    curvature_percentiles = (config.lower_percentile, config.upper_percentile)
    curvature_range, artifact_path = curvature_range_from_saved_percentiles(
        mesh_type=config.mesh_type,
        principal_radius=config.principal_radius,
        curvature_type=config.curvature_type,
        curvature_percentiles=curvature_percentiles,
        curvature_percentiles_dir=DS_CURVATURE_PERCENTILES_DIR,
    )
    presentation_dir = minimal_presentation_directory(
        DS_MINIMAL_PRESENTATIONS_ROOT,
        distance_filtration=config.distance_filtration,
        curvature_type=config.curvature_type,
        curvature_filtration=config.curvature_filtration,
        mesh_type=config.mesh_type,
        principal_radius=config.principal_radius,
    )
    tds = TDS(
        file_num="d004",
        data_dir=data_dir,
        save_dir=presentation_dir,
        mesh_type=config.mesh_type,
        principal_radius=config.principal_radius,
        exclude_flagged_spine_annotations=config.exclude_flagged_spine_annotations,
        load_obj=False,
        load_spine_counts=False,
    )
    sample = {
        "file_num": "d004",
        "minimal_presentation_path": presentation_dir / f"{tds.file_num}_minpres.pkl",
        "hilbert_matrix": hilbert_matrix_from_saved_minpres(
            tds,
            distance_filtration=config.distance_filtration,
            curvature_type=config.curvature_type,
            curvature_filtration=config.curvature_filtration,
            distance_range=config.distance_range(),
            curvature_range=curvature_range,
            hilbert_resolution=config.hilbert_resolution,
        ),
    }
    probability = hilbert_count_probability_distribution(sample["hilbert_matrix"])
    # Include zero-count mass and one threshold beyond the support to show h_S = 0.
    thresholds = np.arange(probability.size + 1)
    survival = count_survival_function(sample["hilbert_matrix"], thresholds)
    np.testing.assert_allclose(
        survival, np.r_[np.cumsum(probability[::-1])[::-1], 0.0], atol=1e-14
    )
    automatic_threshold = illustration_threshold is None
    if automatic_threshold:
        illustration_threshold = int(np.searchsorted(np.cumsum(probability), 0.5))
    if (
        isinstance(illustration_threshold, bool)
        or not float(illustration_threshold).is_integer()
        or not 0 <= illustration_threshold < probability.size
    ):
        raise ValueError("illustration_threshold must be an integer in the count support.")
    k = int(illustration_threshold)
    mesh_data = TDS(
        file_num="d004", data_dir=data_dir, save_dir=None,
        mesh_type=config.mesh_type, principal_radius=config.principal_radius,
        load_obj=True, load_spine_counts=False,
    )
    mesh_view = (18.0, -35.0)
    mesh_roll = -34.0
    mesh_zoom = 1.5225
    mesh_horizontal_shift = -0.033
    mesh_heading_x = 0.137
    figure_size = (7.0, 4.2)
    count_axis_limits = (0, int(probability.size) + 5)
    curve_color, tail_color = "#173a5e", "#168b82"
    with plt.rc_context({"font.size": 8, "axes.linewidth": 0.6}):
        figure = plt.figure(figsize=figure_size)
        grid = figure.add_gridspec(
            2, 2, width_ratios=(0.95, 1.2), left=0.025, right=0.975,
            bottom=0.12, top=0.88, wspace=0.28, hspace=0.5,
        )
        mesh_ax = figure.add_subplot(grid[:, 0], projection="3d")
        pmf_ax = figure.add_subplot(grid[0, 1])
        survival_ax = figure.add_subplot(grid[1, 1], sharex=pmf_ax)
        _, _, collection = plot_mesh_surface(
            mesh=mesh_data.mesh, ax=mesh_ax, color="#c8cdd2",
            add_lighting=True, ambient=0.58, diffuse=0.42,
            view=mesh_view, show_axes=False,
        )
        mesh_ax.view_init(elev=mesh_view[0], azim=mesh_view[1], roll=mesh_roll)
        collection.set_rasterized(True)
        # The enlarged projection extends beyond the square 3D axes patch.
        collection.set_clip_on(False)
        mesh_ax.set_box_aspect((1, 1, 1), zoom=mesh_zoom)
        mesh_position = mesh_ax.get_position()
        mesh_ax.set_position((
            mesh_position.x0 + mesh_horizontal_shift, mesh_position.y0,
            mesh_position.width, mesh_position.height,
        ))
        figure.text(
            mesh_heading_x, 0.90, "(a) Dendrite segment d004",
            ha="center", fontsize=9,
        )
        counts = np.arange(probability.size)
        pmf_ax.bar(
            counts, probability, width=0.85,
            color=np.where(counts >= k, tail_color, "#b9c6d2"),
        )
        pmf_ax.set_title("(b) Hilbert-count distribution", loc="left", fontsize=9)
        pmf_ax.set_ylabel(r"Probability $P(N=\xi)$")
        pmf_ax.set_xlabel(r"Component count $\xi$")
        pmf_ax.set_ylim(0, float(probability.max()) * 1.4)
        pmf_ax.annotate(
            rf"Highlighted: $\xi \geq {k}$",
            xy=(k, 0.95), xycoords=("data", "axes fraction"),
            xytext=(-7, 0), textcoords="offset points",
            ha="right", va="top", color=tail_color,
        )
        survival_ax.plot(thresholds, survival, color=curve_color, linewidth=1.5)
        survival_ax.scatter(
            thresholds, survival, s=6, color=curve_color,
            linewidths=0, zorder=4, clip_on=False,
        )
        survival_ax.scatter([k], [survival[k]], color=tail_color, s=22, zorder=5)
        survival_ax.hlines(survival[k], 0, k, color=tail_color, linestyle=":", linewidth=1)
        survival_ax.set_title("(c) Hilbert-count survival curve", loc="left", fontsize=9)
        survival_ax.set_ylabel(r"Fraction $h_S(\xi)$")
        survival_ax.set_xlabel(r"Component-count threshold $\xi$")
        survival_ax.set_ylim(0, 1.06)
        survival_ax.annotate(
            r"$h_S(\xi)=P(N\geq\xi)$" + "\n" + rf"$h_S({k})={survival[k]:.3f}$",
            xy=(k, survival[k]), xytext=(-7, -10), textcoords="offset points",
            ha="right", va="top",
            multialignment="left", linespacing=1.6, color=curve_color,
        )
        for ax in (pmf_ax, survival_ax):
            ax.axvline(k, color=tail_color, linestyle=":", linewidth=1)
            ax.set_xlim(*count_axis_limits)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
            ax.spines[["top", "right"]].set_visible(False)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "ds-hilbert-count-survival-construction-d004"
        paths = {suffix: output_dir / f"{stem}.{suffix}" for suffix in ("png", "pdf", "json")}
        figure.savefig(paths["png"], dpi=dpi)
        figure.savefig(paths["pdf"], dpi=dpi)
        plt.close(figure)

    metadata = {
        "figure": "d004_geodesic_hilbert_count_survival_construction",
        "file_num": "d004",
        "configuration": asdict(config),
        "data_dir": str(data_dir),
        "mesh_path": str(mesh_data.obj_file),
        "mesh_view": mesh_view, "mesh_zoom": mesh_zoom,
        "mesh_roll": mesh_roll,
        "mesh_horizontal_shift_figure_fraction": mesh_horizontal_shift,
        "mesh_heading_x_figure_fraction": mesh_heading_x,
        "curve_color": curve_color, "highlight_color": tail_color,
        "hilbert_degree": 0,
        "minimal_presentation_path": str(sample["minimal_presentation_path"]),
        "minimal_presentation_quantized": False,
        "curvature_percentile_artifact": str(artifact_path),
        "curvature_range": curvature_range,
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "grid_entry_count": int(sample["hilbert_matrix"].size),
        "probability_counts": counts.tolist(),
        "probability_mass": probability.tolist(),
        "thresholds": thresholds.tolist(),
        "survival": survival.tolist(),
        "survival_definition": "h_S(xi) = P(N >= xi) = sum(p(n) for n >= xi)",
        "survival_rendering": "dots at integer thresholds; connecting line segments guide the eye",
        "illustration_threshold": k,
        "illustration_threshold_source": "median grid count" if automatic_threshold else "explicit",
        "illustration_interpretation": "Tail-sum illustration, not a spine-count estimate",
        "count_axis_limits": count_axis_limits,
        "probability_axis_limits": (0, float(probability.max()) * 1.4),
        "survival_axis_limits": (0, 1.06),
        "figure_size_inches": figure_size, "output_dpi": dpi,
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    """Generate the focused figure using the local data environment variable."""
    for kind, path in generate_d004_survival_construction(
        data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"],
    ).items():
        print(f"{kind.upper()}: {path}")


if __name__ == "__main__":
    main()
