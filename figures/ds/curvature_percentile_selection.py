"""Plot the pooled curvature-percentile curve used to select paper bounds."""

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
from preprocess.curvature_percentiles import TCurvaturePercentiles


FULL_CURVE_COLOR = "#71879a"
LOWER_BOUND_COLOR = "#007c78"
UPPER_BOUND_COLOR = "#a23b72"


def _filename_value(value: float | int) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def _curvature_label(curvature_type: str) -> str:
    labels = {
        "k1": "First principal curvature",
        "k2": "Second principal curvature",
        "mean": "Mean curvature",
        "gaussian_prod": "Gaussian-product curvature",
    }
    return labels.get(curvature_type, curvature_type.replace("_", " ").title())


def generate_curvature_percentile_selection_figure(
    *,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
    lower_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile
    ),
    upper_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile
    ),
    display_upper_percentile: float = 99.75,
    tail_max_percentage: float = 10.0,
    figure_size: tuple[float, float] = (7.0, 2.75),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate the paper figure documenting visual percentile-bound selection.

    The vertical coordinate is the percentage of pooled mesh vertices whose
    curvature is at least the horizontal-axis threshold. This orientation is
    appropriate for the configured superlevel curvature filtration.
    """
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)

    lower_percentile = float(lower_percentile)
    upper_percentile = float(upper_percentile)
    display_upper_percentile = float(display_upper_percentile)
    tail_max_percentage = float(tail_max_percentage)
    if not 0 < lower_percentile < upper_percentile <= 100:
        raise ValueError(
            "Percentile bounds must satisfy 0 < lower < upper <= 100."
        )
    if not upper_percentile <= display_upper_percentile < 100:
        raise ValueError(
            "display_upper_percentile must include the selected upper bound "
            "and be less than 100."
        )
    if not 0 < tail_max_percentage < 100:
        raise ValueError("tail_max_percentage must lie between 0 and 100.")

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
    percentages_above = 100.0 - displayed_percentiles
    lower_threshold = curvature_percentiles.curvature_value_at_percentile(
        curvature_type,
        lower_percentile,
    )
    upper_threshold = curvature_percentiles.curvature_value_at_percentile(
        curvature_type,
        upper_percentile,
    )
    selected_bounds = (
        (lower_percentile, lower_threshold, LOWER_BOUND_COLOR),
        (upper_percentile, upper_threshold, UPPER_BOUND_COLOR),
    )

    style = {
        "font.family": "sans-serif",
        "font.size": 8.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.05,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(
            1,
            2,
            figsize=figure_size,
            sharex=True,
            constrained_layout=True,
        )
        full_axis, tail_axis = axes

        for axis, bounds_to_show in (
            (full_axis, selected_bounds),
            (tail_axis, selected_bounds[1:]),
        ):
            axis.plot(
                displayed_thresholds,
                percentages_above,
                color=FULL_CURVE_COLOR,
                linewidth=1.35,
                zorder=2,
            )
            axis.grid(color="0.88", linewidth=0.5, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            axis.set_xlabel(f"{_curvature_label(curvature_type)} threshold")

            for percentile, threshold, color in bounds_to_show:
                percentage_above = 100.0 - percentile
                axis.axvline(
                    threshold,
                    color=color,
                    linestyle="--",
                    linewidth=0.9,
                    zorder=1,
                )
                axis.scatter(
                    [threshold],
                    [percentage_above],
                    s=17,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=4,
                )

        full_axis.set_ylim(0, 100)
        full_axis.axhspan(
            0, tail_max_percentage, color="#eaf1f4", zorder=0,
        )
        full_axis.text(
            0.98, 0.055, "Shaded range shown in (b)",
            transform=full_axis.transAxes, ha="right", va="center",
            fontsize=7, color="#526879", zorder=5,
        )
        full_axis.set_ylabel("Vertices with curvature ≥ threshold (%)")
        full_axis.set_title(
            "(a) Full scale (0–100%)", loc="left", fontsize=8,
            fontweight="normal", pad=6,
        )
        label_box = {
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.94,
        }
        full_axis.annotate(
            (
                f"{lower_percentile:g}th percentile\n"
                f"Curvature {lower_threshold:.2f}"
            ),
            xy=(lower_threshold, 0.68),
            xycoords=full_axis.get_xaxis_transform(),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            color=LOWER_BOUND_COLOR,
            fontsize=8.0,
            bbox=label_box,
            zorder=5,
        )
        full_axis.annotate(
            (
                f"{upper_percentile:g}th percentile\n"
                f"Curvature {upper_threshold:.2f}"
            ),
            xy=(upper_threshold, 0.49),
            xycoords=full_axis.get_xaxis_transform(),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            color=UPPER_BOUND_COLOR,
            fontsize=8.0,
            bbox=label_box,
            zorder=5,
        )

        tail_axis.set_ylim(0, tail_max_percentage)
        tail_axis.set_ylabel("Vertices with curvature ≥ threshold (%)")
        tail_axis.set_title(
            f"(b) Upper tail (0–{tail_max_percentage:g}%)",
            loc="left", fontsize=8, fontweight="normal", pad=6,
        )
        tail_axis.annotate(
            (
                f"{upper_percentile:g}th percentile\n"
                f"Curvature {upper_threshold:.2f}"
            ),
            xy=(upper_threshold, 0.73),
            xycoords=tail_axis.get_xaxis_transform(),
            xytext=(5, 0),
            textcoords="offset points",
            ha="left",
            va="top",
            color=UPPER_BOUND_COLOR,
            fontsize=8.0,
            bbox=label_box,
            zorder=5,
        )

        x_padding = 0.025 * np.ptp(displayed_thresholds)
        full_axis.set_xlim(
            displayed_thresholds[0] - x_padding,
            displayed_thresholds[-1] + x_padding,
        )

    filename_stem = "_".join(
        (
            "curvature-percentile-selection",
            f"mesh-{mesh_type}",
            f"curv-{curvature_type}-superlevel",
            f"principal-radius-{_filename_value(principal_radius)}",
            (
                "percentiles-"
                f"{_filename_value(lower_percentile)}-"
                f"{_filename_value(upper_percentile)}"
            ),
        )
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    source_csv_path = curvature_percentiles._percentiles_path()
    source_metadata_path = curvature_percentiles._metadata_path()
    provenance = {
        "figure": "dendritic_spine_curvature_percentile_selection",
        "selection_method": "visual_elbow_heuristic",
        "distribution": "vertex_weighted_curvature_values_pooled_across_dendrites",
        "mesh_type": mesh_type,
        "curvature_type": curvature_type,
        "curvature_filtration": "superlevel",
        "principal_radius": principal_radius,
        "lower_percentile": lower_percentile,
        "upper_percentile": upper_percentile,
        "lower_curvature_threshold": lower_threshold,
        "upper_curvature_threshold": upper_threshold,
        "display_upper_percentile": display_upper_percentile,
        "tail_max_percentage": tail_max_percentage,
        "highlighted_percentage_range": [0, tail_max_percentage],
        "source_percentiles_csv": str(source_csv_path),
        "source_metadata_json": str(source_metadata_path),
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
    """Generate the appendix curvature-percentile selection figure."""
    result = generate_curvature_percentile_selection_figure()
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
