"""Plot the pooled curvature distribution motivating the lower percentile bound.

Alternative to ``curvature_percentile_selection.py``. Instead of a visual
elbow on linear axes, it shows the vertex density on a logarithmic scale and
the upper-tail survival on log-log axes, so that the lower bound can be read
as the transition from the near-zero bulk into the positive-curvature tail.
The upper bound is not motivated by the distribution and is not drawn.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import DS_CURVATURE_PERCENTILES_DIR, DS_PUBLICATION_FIGURES_DIR
from constants.specifications import Routine
from figures.ds.curvature_percentile_selection import (
    FULL_CURVE_COLOR,
    LOWER_BOUND_COLOR,
    _curvature_label,
    _filename_value,
)
from preprocess.curvature_percentiles import TCurvaturePercentiles


def quantile_table_density(
    percentiles: np.ndarray, thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate vertex density from a quantile table by finite differences.

    Returns curvature midpoints and the fraction of pooled vertices per unit
    curvature between consecutive tabulated percentiles. Intervals with zero
    curvature width are dropped.
    """
    curvature_widths = np.diff(thresholds)
    keep = curvature_widths > 0
    midpoints = 0.5 * (thresholds[1:] + thresholds[:-1])
    density = np.diff(percentiles) / 100.0 / np.where(keep, curvature_widths, 1.0)
    return midpoints[keep], density[keep]


def generate_curvature_distribution_tail_figure(
    *,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
    lower_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile
    ),
    display_upper_percentile: float = 99.75,
    figure_size: tuple[float, float] = (7.0, 2.75),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate the log-scale curvature-distribution figure for the lower bound.

    Panel (a) shows the vertex-weighted pooled density of the curvature on a
    logarithmic vertical axis. Panel (b) shows, for positive curvature, the
    percentage of vertices whose curvature is at least the threshold on
    log-log axes, matching the superlevel curvature filtration.
    """
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)

    lower_percentile = float(lower_percentile)
    display_upper_percentile = float(display_upper_percentile)
    if not 0 < lower_percentile < display_upper_percentile < 100:
        raise ValueError(
            "Percentiles must satisfy 0 < lower < display_upper < 100."
        )

    curvature_percentiles = TCurvaturePercentiles(
        save_dir=curvature_percentiles_dir,
        file_prefix=f"{mesh_type}_curvature_percentiles",
        principal_radius=principal_radius,
        routine=Routine(
            do_compute=False,
            do_save=False,
            do_load=True,
            do_plot=False,
        ),
    )
    table = curvature_percentiles.computed
    percentiles = table.index.to_numpy(dtype=float)
    thresholds = table[curvature_type].to_numpy(dtype=float)
    if np.any(np.diff(percentiles) <= 0):
        raise ValueError("Curvature percentiles must be strictly increasing.")
    if np.any(np.diff(thresholds) < 0):
        raise ValueError("Curvature thresholds must be nondecreasing.")

    display_mask = percentiles <= display_upper_percentile
    displayed_percentiles = percentiles[display_mask]
    displayed_thresholds = thresholds[display_mask]
    density_curvatures, densities = quantile_table_density(
        displayed_percentiles, displayed_thresholds,
    )
    positive = displayed_thresholds > 0
    tail_thresholds = displayed_thresholds[positive]
    tail_percentages_above = 100.0 - displayed_percentiles[positive]

    lower_threshold = curvature_percentiles.curvature_value_at_percentile(
        curvature_type,
        lower_percentile,
    )
    lower_percentage_above = 100.0 - lower_percentile
    percentile_below_zero = float(np.interp(0.0, thresholds, percentiles))

    style = {
        "font.family": "sans-serif",
        "font.size": 8.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.05,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    label_box = {
        "boxstyle": "round,pad=0.25",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.94,
    }
    bound_label = (
        f"{lower_percentile:g}th percentile\n"
        f"Curvature {lower_threshold:.2f}"
    )
    with plt.rc_context(style):
        figure, (density_axis, tail_axis) = plt.subplots(
            1,
            2,
            figsize=figure_size,
            constrained_layout=True,
        )

        for axis in (density_axis, tail_axis):
            axis.grid(color="0.88", linewidth=0.5, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            axis.tick_params(which="minor", length=1.5, width=0.45)
            axis.set_xlabel(f"{_curvature_label(curvature_type)} threshold")
            axis.axvline(
                lower_threshold,
                color=LOWER_BOUND_COLOR,
                linestyle="--",
                linewidth=0.9,
                zorder=1,
            )

        density_axis.plot(
            density_curvatures,
            densities,
            color=FULL_CURVE_COLOR,
            linewidth=1.35,
            zorder=2,
        )
        density_axis.set_yscale("log")
        density_axis.set_ylabel("Vertex density (fraction per unit)")
        density_axis.set_title(
            "(a) Curvature density (log scale)", loc="left", fontsize=8,
            fontweight="normal", pad=6,
        )
        x_padding = 0.025 * np.ptp(displayed_thresholds)
        density_axis.set_xlim(
            displayed_thresholds[0] - x_padding,
            displayed_thresholds[-1] + x_padding,
        )
        density_axis.annotate(
            bound_label,
            xy=(lower_threshold, 0.97),
            xycoords=density_axis.get_xaxis_transform(),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            color=LOWER_BOUND_COLOR,
            fontsize=8.0,
            bbox=label_box,
            zorder=5,
        )

        tail_axis.plot(
            tail_thresholds,
            tail_percentages_above,
            color=FULL_CURVE_COLOR,
            linewidth=1.35,
            zorder=2,
        )
        tail_axis.scatter(
            [lower_threshold],
            [lower_percentage_above],
            s=17,
            color=LOWER_BOUND_COLOR,
            edgecolor="white",
            linewidth=0.5,
            zorder=4,
        )
        tail_axis.set_xscale("log")
        tail_axis.set_yscale("log")
        tail_axis.set_ylabel("Vertices with curvature ≥ threshold (%)")
        tail_axis.set_title(
            "(b) Positive-curvature tail (log–log)", loc="left", fontsize=8,
            fontweight="normal", pad=6,
        )
        tail_axis.annotate(
            bound_label,
            xy=(lower_threshold, 0.30),
            xycoords=tail_axis.get_xaxis_transform(),
            xytext=(-5, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            color=LOWER_BOUND_COLOR,
            fontsize=8.0,
            bbox=label_box,
            zorder=5,
        )

    filename_stem = "_".join(
        (
            "curvature-distribution-tail",
            f"mesh-{mesh_type}",
            f"curv-{curvature_type}-superlevel",
            f"principal-radius-{_filename_value(principal_radius)}",
            f"lower-percentile-{_filename_value(lower_percentile)}",
        )
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendritic_spine_curvature_distribution_tail",
        "selection_method": "lower_bound_bulk_to_tail_transition_visual",
        "distribution": "vertex_weighted_curvature_values_pooled_across_dendrites",
        "density_estimate": "finite_differences_of_tabulated_percentiles",
        "mesh_type": mesh_type,
        "curvature_type": curvature_type,
        "curvature_filtration": "superlevel",
        "principal_radius": principal_radius,
        "lower_percentile": lower_percentile,
        "lower_curvature_threshold": lower_threshold,
        "upper_bound_shown": False,
        "percentile_of_zero_curvature": percentile_below_zero,
        "display_upper_percentile": display_upper_percentile,
        "source_percentiles_csv": str(curvature_percentiles._percentiles_path()),
        "source_metadata_json": str(curvature_percentiles._metadata_path()),
        "source_artifact_metadata": curvature_percentiles.metadata,
        "figure_size_inches": list(figure_size),
        "output_dpi": dpi,
        "matplotlib_version": matplotlib.__version__,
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
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the log-scale curvature-distribution figure."""
    result = generate_curvature_distribution_tail_figure()
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
