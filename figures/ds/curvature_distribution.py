"""Plot pooled vertex-curvature density with the paper percentile bounds."""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import DS_CURVATURE_PERCENTILES_DIR, DS_PUBLICATION_FIGURES_DIR
from constants.specifications import Routine
from figures.ds.curvature_percentile_selection import (
    FULL_CURVE_COLOR, LOWER_BOUND_COLOR, UPPER_BOUND_COLOR,
    _curvature_label, _filename_value,
)
from figures.ds.style import COMPARISON_STYLE
from preprocess.bio_data import TDS
from preprocess.curvature_percentiles import TCurvaturePercentiles


def generate_curvature_distribution_figure(
    *,
    data_dir: str | Path,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
    lower_percentile: float = PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile,
    upper_percentile: float = PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile,
    display_percentiles: tuple[float, float] = (0.25, 99.75),
    zoom_range: tuple[float, float] = (10.0, 100.0),
    bins: int = 100,
    figure_size: tuple[float, float] = (7.0, 2.75),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Render a linear density histogram and a zoom around the upper bound.

    Pool vertices from the saved percentile artifact's cohort. Density uses all
    pooled vertices as its denominator, including those outside the displayed
    range; meshes are neither equally weighted nor curvature-clipped anew.
    """
    if not 0 <= display_percentiles[0] < lower_percentile < upper_percentile <= display_percentiles[1] <= 100:
        raise ValueError("Display percentiles must enclose the selected bounds.")
    if not np.all(np.isfinite(zoom_range)) or zoom_range[0] >= zoom_range[1]:
        raise ValueError("Zoom curvature bounds must be finite and increasing.")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    data_dir = Path(data_dir).expanduser()
    publication_save_dir = Path(publication_save_dir)
    artifact = TCurvaturePercentiles(
        save_dir=curvature_percentiles_dir,
        file_prefix=f"{mesh_type}_curvature_percentiles",
        principal_radius=principal_radius,
        routine=Routine(do_compute=False, do_save=False, do_load=True, do_plot=False),
    )
    metadata = artifact.metadata
    if metadata is None or metadata.get("mesh_type") != mesh_type or metadata.get("principal_radius") != principal_radius:
        raise ValueError("Matching percentile artifact provenance is required.")
    if metadata.get("curvature_clipping_percentiles") != 0:
        raise ValueError("The dendrite distribution requires unclipped curvature.")
    file_nums = metadata["results"]["included_file_nums"]
    if not file_nums or len(set(file_nums)) != len(file_nums):
        raise ValueError("The percentile artifact must specify a nonempty unique cohort.")
    lower_threshold = artifact.curvature_value_at_percentile(curvature_type, lower_percentile)
    upper_threshold = artifact.curvature_value_at_percentile(curvature_type, upper_percentile)
    display_range = tuple(
        artifact.curvature_value_at_percentile(curvature_type, percentile)
        for percentile in display_percentiles
    )
    if not display_range[0] <= zoom_range[0] < upper_threshold < zoom_range[1] <= display_range[1]:
        raise ValueError("Zoom curvature range must enclose the upper bound within the display range.")
    pooled_values = []
    source_meshes = []
    for file_num in file_nums:
        print(f"Loading curvature: {file_num}", flush=True)
        dendrite = TDS(
            file_num=file_num, data_dir=data_dir, save_dir=publication_save_dir,
            mesh_type=mesh_type, principal_radius=principal_radius,
            load_spine_counts=False,
        )
        pooled_values.append(np.asarray(dendrite.curvatures[curvature_type], dtype=float))
        source_meshes.append(str(dendrite.obj_file))
    values = np.concatenate(pooled_values)
    if not np.all(np.isfinite(values)):
        raise ValueError("Pooled curvatures must be finite.")
    # Detect stale artifacts rather than marking bounds from a different dataset.
    checked_percentiles = (*display_percentiles, lower_percentile, upper_percentile)
    if not np.allclose(
        np.percentile(values, checked_percentiles),
        (*display_range, lower_threshold, upper_threshold), rtol=1e-7, atol=1e-10,
    ):
        raise ValueError("Mesh curvatures disagree with the saved percentile artifact.")
    counts, edges = np.histogram(values, bins=bins, range=display_range)
    density = counts / (values.size * np.diff(edges))

    with plt.rc_context(COMPARISON_STYLE):
        figure, axes = plt.subplots(1, 2, figsize=figure_size, constrained_layout=True)
        selected_bounds = (
            (lower_percentile, lower_threshold, LOWER_BOUND_COLOR),
            (upper_percentile, upper_threshold, UPPER_BOUND_COLOR),
        )
        for axis, x_range, bounds, panel, title in (
            (axes[0], display_range, selected_bounds, "a", "Pooled curvature distribution"),
            (axes[1], zoom_range, selected_bounds[1:], "b", f"Around the {upper_percentile:g}th percentile"),
        ):
            # Both panels show the same bins and global density normalization.
            axis.stairs(density, edges, baseline=None, color=FULL_CURVE_COLOR, linewidth=1.2)
            axis.set_xlim(*x_range)
            visible_bins = (edges[:-1] < x_range[1]) & (edges[1:] > x_range[0])
            axis.set_ylim(0, 1.15 * float(density[visible_bins].max()))
            axis.set_xlabel(_curvature_label(curvature_type))
            axis.set_ylabel("Probability density")
            axis.set_title(title, fontsize=8)
            axis.set_title(panel, loc="left", fontsize=8, fontweight="bold")
            axis.grid(axis="y", color="0.88", linewidth=0.5)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            for percentile, threshold, color in bounds:
                axis.axvline(threshold, color=color, linestyle="--", linewidth=0.9,
                             label=f"{percentile:g}th percentile ({threshold:.2f})")
            axis.legend(frameon=False, fontsize=7, loc="upper right")

    stem = "_".join((
        "curvature-distribution", f"mesh-{mesh_type}", f"curv-{curvature_type}",
        f"principal-radius-{_filename_value(principal_radius)}",
        f"percentiles-{_filename_value(lower_percentile)}-{_filename_value(upper_percentile)}",
    ))
    png_path = publication_save_dir / f"{stem}.png"
    pdf_path = publication_save_dir / f"{stem}.pdf"
    metadata_path = publication_save_dir / f"{stem}.json"
    provenance = {
        "figure": "dendritic_spine_curvature_distribution",
        "distribution": "vertex_weighted_curvature_values_pooled_across_dendrites",
        "mesh_type": mesh_type, "curvature_type": curvature_type,
        "principal_radius": principal_radius, "curvature_clipping_percentiles": 0,
        "lower_percentile": lower_percentile, "upper_percentile": upper_percentile,
        "lower_curvature_threshold": lower_threshold, "upper_curvature_threshold": upper_threshold,
        "display_percentiles": list(display_percentiles), "display_range": list(display_range),
        "zoom_range": list(zoom_range), "zoom_coordinates": "natural_curvature",
        "panel_y_limits": [list(axis.get_ylim()) for axis in axes],
        "included_file_nums": file_nums, "source_meshes": source_meshes,
        "source_percentiles_csv": str(artifact._percentiles_path()),
        "source_artifact_metadata": metadata,
        "pooled_vertex_count": int(values.size), "displayed_vertex_count": int(counts.sum()),
        "bin_edges": edges.tolist(), "bin_counts": counts.tolist(),
        "probability_density": density.tolist(), "density_normalization": "all_pooled_vertices",
        "x_scale": "linear", "y_scale": "linear", "empty_bins": "zero_density",
        "figure_size_inches": list(figure_size), "output_dpi": dpi,
        "matplotlib_version": matplotlib.__version__, "numpy_version": np.__version__,
    }
    if save:
        publication_save_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(png_path, dpi=dpi)
        figure.savefig(pdf_path, dpi=dpi)
        metadata_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    if show:
        plt.show()
    if close:
        plt.close(figure)
    return {
        "figure": None if close else figure, "provenance": provenance,
        "png_path": png_path if save else None, "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the distribution figure from local dendrite meshes."""
    result = generate_curvature_distribution_figure(data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"])
    for kind in ("png_path", "pdf_path", "metadata_path"):
        print(f"Saved: {result[kind]}")


if __name__ == "__main__":
    main()
