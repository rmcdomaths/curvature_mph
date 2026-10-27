"""Plot pooled vertex-curvature density and complementary CDF with the paper percentile bounds."""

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
from figures.ds.style import COMPARISON_STYLE
from preprocess.bio_data import TDS
from preprocess.curvature_percentiles import TCurvaturePercentiles


FULL_CURVE_COLOR = "#71879a"
DENSITY_FILL_COLOR = "#d5dee6"
SELECTED_RANGE_COLOR = "#f1f4f7"
LOWER_BOUND_COLOR = "#007c78"
UPPER_BOUND_COLOR = "#a23b72"


def _filename_value(value: float | int) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def _curvature_label(curvature_type: str) -> str:
    labels = {
        "k1": "First principal curvature",
        "k2": "Second principal curvature",
        "mean": "Mean curvature",
        "gaussian_prod": r"Gaussian-product curvature $\kappa_1\cdot\kappa_2$",
    }
    return labels.get(curvature_type, curvature_type.replace("_", " ").title())


def _load_pooled_curvatures(
    file_nums: list[str], *, data_dir: Path, save_dir: Path,
    mesh_type: str, curvature_type: str, principal_radius: int,
) -> tuple[np.ndarray, list[str]]:
    """Concatenate per-vertex curvature values of the cohort, vertex-weighted."""
    pooled_values = []
    source_meshes = []
    for file_num in file_nums:
        print(f"Loading curvature: {file_num}", flush=True)
        dendrite = TDS(
            file_num=file_num, data_dir=data_dir, save_dir=save_dir,
            mesh_type=mesh_type, principal_radius=principal_radius,
            load_spine_counts=False,
        )
        pooled_values.append(np.asarray(dendrite.curvatures[curvature_type], dtype=float))
        source_meshes.append(str(dendrite.obj_file))
    values = np.concatenate(pooled_values)
    if not np.all(np.isfinite(values)):
        raise ValueError("Pooled curvatures must be finite.")
    return values, source_meshes


def generate_curvature_percentile_selection_figure(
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
    bins: int = 100,
    ccdf_points: int = 2000,
    density_y_max: float | None = 0.07,
    figure_size: tuple[float, float] = (7.0, 2.6),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Render the pooled curvature density beside its complementary CDF.

    Both panels share one linear curvature axis. The density (top, linear scale)
    uses all pooled vertices as its denominator, including those outside the
    displayed range; its axis is capped at ``density_y_max`` (``None`` shows the
    full peak) and the clipped peak value is printed. The complementary CDF (bottom) is the exact empirical
    fraction of pooled vertices whose curvature is at least each threshold,
    matching the superlevel filtration. Vertices are pooled across the saved percentile
    artifact's cohort without equal mesh weighting or new clipping.
    """
    if not 0 <= display_percentiles[0] < lower_percentile < upper_percentile <= display_percentiles[1] <= 100:
        raise ValueError("Display percentiles must enclose the selected bounds.")
    if not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer.")
    if not isinstance(ccdf_points, int) or ccdf_points < 2:
        raise ValueError("ccdf_points must be an integer of at least 2.")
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
    values, source_meshes = _load_pooled_curvatures(
        file_nums, data_dir=data_dir, save_dir=publication_save_dir, mesh_type=mesh_type,
        curvature_type=curvature_type, principal_radius=principal_radius,
    )
    # Detect stale artifacts rather than marking bounds from a different dataset.
    checked_percentiles = (*display_percentiles, lower_percentile, upper_percentile)
    if not np.allclose(
        np.percentile(values, checked_percentiles),
        (*display_range, lower_threshold, upper_threshold), rtol=1e-7, atol=1e-10,
    ):
        raise ValueError("Mesh curvatures disagree with the saved percentile artifact.")

    counts, edges = np.histogram(values, bins=bins, range=display_range)
    density = counts / (values.size * np.diff(edges))
    sorted_values = np.sort(values)

    def fraction_at_least(thresholds: np.ndarray) -> np.ndarray:
        return 1.0 - np.searchsorted(sorted_values, thresholds, side="left") / values.size

    ccdf_thresholds = np.linspace(*display_range, ccdf_points)
    ccdf_fractions = fraction_at_least(ccdf_thresholds)
    lower_fraction, upper_fraction = fraction_at_least(np.array([lower_threshold, upper_threshold]))
    peak_density = float(density.max())
    density_y_limits = (0.0, density_y_max if density_y_max is not None else 1.1 * peak_density)
    clipped_bins = density > density_y_limits[1]

    with plt.rc_context(COMPARISON_STYLE):
        figure, (density_axis, ccdf_axis) = plt.subplots(
            1, 2, figsize=figure_size, sharex=True, constrained_layout=True,
        )
        selected_bounds = (
            (lower_percentile, lower_threshold, lower_fraction, LOWER_BOUND_COLOR),
            (upper_percentile, upper_threshold, upper_fraction, UPPER_BOUND_COLOR),
        )
        # Bounds lie above the density histogram but below the CCDF curve and markers.
        for axis, bound_zorder in ((density_axis, 4), (ccdf_axis, 1)):
            axis.axvspan(lower_threshold, upper_threshold, color=SELECTED_RANGE_COLOR, linewidth=0, zorder=0)
            for _, threshold, _, color in selected_bounds:
                axis.axvline(threshold, color=color, linestyle="--", linewidth=0.8, zorder=bound_zorder)
            axis.grid(axis="y", color="0.88", linewidth=0.5, zorder=0)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            axis.set_xlabel(_curvature_label(curvature_type))

        density_axis.stairs(density, edges, fill=True, color=DENSITY_FILL_COLOR, linewidth=0, zorder=2)
        density_axis.stairs(density, edges, baseline=None, color=FULL_CURVE_COLOR, linewidth=0.8, zorder=3)
        density_axis.set_ylim(*density_y_limits)
        # A capped linear axis keeps the tail visible; state the clipped peak value.
        if clipped_bins.any():
            density_axis.annotate(
                f"peak {peak_density:.2f}", xy=(float(edges[:-1][clipped_bins].min()), 1.0),
                xycoords=density_axis.get_xaxis_transform(),
                xytext=(-3, -1), textcoords="offset points", ha="right", va="top",
                fontsize=6.5, color="0.3", zorder=5,
            )
        density_axis.set_ylabel("Probability density")
        density_axis.set_title("(a) Pooled vertex curvature", loc="left", fontsize=8)

        ccdf_axis.plot(ccdf_thresholds, ccdf_fractions, color=FULL_CURVE_COLOR, linewidth=1.3, zorder=3)
        for percentile, threshold, fraction, color in selected_bounds:
            ccdf_axis.scatter([threshold], [fraction], s=16, color=color,
                              edgecolor="white", linewidth=0.5, zorder=4)
            ccdf_axis.annotate(
                f"{percentile:g}th percentile ({threshold:.2f})",
                xy=(threshold, 0.97), xycoords=ccdf_axis.get_xaxis_transform(),
                xytext=(2.5, 0), textcoords="offset points", rotation=270,
                ha="left", va="top", color=color, fontsize=6.5, zorder=5,
            )
        ccdf_axis.set_ylim(0, 1)
        ccdf_axis.set_yticks((0, 0.25, 0.5, 0.75, 1))
        ccdf_axis.set_ylabel("Complementary CDF")
        ccdf_axis.set_xlim(*display_range)
        ccdf_axis.set_title("(b) Fraction at or above threshold", loc="left", fontsize=8)

    stem = "_".join((
        "curvature-percentile-selection", f"mesh-{mesh_type}",
        f"curv-{curvature_type}-superlevel",
        f"principal-radius-{_filename_value(principal_radius)}",
        f"percentiles-{_filename_value(lower_percentile)}-{_filename_value(upper_percentile)}",
    ))
    png_path = publication_save_dir / f"{stem}.png"
    pdf_path = publication_save_dir / f"{stem}.pdf"
    metadata_path = publication_save_dir / f"{stem}.json"
    provenance = {
        "figure": "dendritic_spine_curvature_percentile_selection",
        "panels": ["probability_density", "empirical_complementary_cdf"],
        "distribution": "vertex_weighted_curvature_values_pooled_across_dendrites",
        "mesh_type": mesh_type, "curvature_type": curvature_type,
        "curvature_filtration": "superlevel",
        "principal_radius": principal_radius, "curvature_clipping_percentiles": 0,
        "lower_percentile": lower_percentile, "upper_percentile": upper_percentile,
        "lower_curvature_threshold": lower_threshold, "upper_curvature_threshold": upper_threshold,
        "fraction_at_least_lower_threshold": float(lower_fraction),
        "fraction_at_least_upper_threshold": float(upper_fraction),
        "display_percentiles": list(display_percentiles), "display_range": list(display_range),
        "included_file_nums": file_nums, "source_meshes": source_meshes,
        "source_percentiles_csv": str(artifact._percentiles_path()),
        "source_artifact_metadata": metadata,
        "pooled_vertex_count": int(values.size), "displayed_vertex_count": int(counts.sum()),
        "bin_edges": edges.tolist(), "bin_counts": counts.tolist(),
        "probability_density": density.tolist(), "density_normalization": "all_pooled_vertices",
        "ccdf_definition": "fraction_of_pooled_vertices_with_curvature_at_least_threshold",
        "ccdf_threshold_count": ccdf_points,
        "x_scale": "linear", "density_y_scale": "linear", "ccdf_y_scale": "linear",
        "density_y_limits": list(density_y_limits),
        "peak_density": peak_density, "clipped_density_bins": int(clipped_bins.sum()), "empty_bins": "zero_density",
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
    """Generate the appendix curvature-percentile figure from local dendrite meshes."""
    result = generate_curvature_percentile_selection_figure(data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"])
    for kind in ("png_path", "pdf_path", "metadata_path"):
        print(f"Saved: {result[kind]}")


if __name__ == "__main__":
    main()
