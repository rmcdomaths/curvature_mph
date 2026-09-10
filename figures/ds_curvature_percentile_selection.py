"""Plot the pooled curvature-percentile curve used to select paper bounds."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Direct execution adds only this subdirectory to sys.path. Add the repository
# root so local packages are imported in the same way as module execution.
if not __package__:
    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from constants.ds.hilbert_count_config import (
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import DS_CURVATURE_PERCENTILES_DIR
from constants.specifications import Routine
from preprocess.curvature_percentiles import TCurvaturePercentiles


FULL_CURVE_COLOR = "#71879a"
LOWER_BOUND_COLOR = "#007c78"
UPPER_BOUND_COLOR = "#a23b72"
MESH_COLORS = {
    "original": "#365f91",
    "smooth": "#2d8064",
    "smooth_resized": "#8a4f7d",
}

# Exploratory comparison settings. Original and smooth meshes use the
# established TDS convenience radius; smooth-resized retains the paper radius.
DEFAULT_COMPARISON_PRINCIPAL_RADII = {
    "original": 14,
    "smooth": 14,
    "smooth_resized": 5,
}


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
    figure_size: tuple[float, float] = (7.1, 2.75),
    dpi: int = 300,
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
        publication_save_dir = Path(__file__).resolve().parent / "publication"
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
        "font.size": 7.0,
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
            axis.grid(color="0.88", linewidth=0.45, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            axis.set_xlabel("Curvature threshold")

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
                    linewidth=0.4,
                    zorder=4,
                )

        full_axis.set_ylim(0, 100)
        full_axis.set_ylabel("Vertices at or above threshold (%)")
        full_axis.set_title(
            (
                "a   Pooled percentile curve "
                f"(through {display_upper_percentile:g}th)"
            ),
            loc="left",
            pad=5,
        )
        label_box = {
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.94,
        }
        full_axis.text(
            0.36,
            0.68,
            (
                f"{lower_percentile:g}th percentile\n"
                f"{100 - lower_percentile:g}% above; threshold {lower_threshold:.2f}"
            ),
            transform=full_axis.transAxes,
            ha="left",
            va="top",
            color=LOWER_BOUND_COLOR,
            fontsize=6.5,
            bbox=label_box,
            zorder=5,
        )
        full_axis.text(
            0.61,
            0.49,
            (
                f"{upper_percentile:g}th percentile\n"
                f"{100 - upper_percentile:g}% above; threshold {upper_threshold:.2f}"
            ),
            transform=full_axis.transAxes,
            ha="left",
            va="top",
            color=UPPER_BOUND_COLOR,
            fontsize=6.5,
            bbox=label_box,
            zorder=5,
        )

        tail_axis.set_ylim(0, tail_max_percentage)
        tail_axis.set_ylabel("Vertices at or above threshold (%)")
        tail_axis.set_title(
            f"b   Upper tail (0-{tail_max_percentage:g}%)",
            loc="left",
            pad=5,
        )
        tail_axis.text(
            0.58,
            0.73,
            (
                f"{upper_percentile:g}th percentile\n"
                f"{100 - upper_percentile:g}% above; threshold {upper_threshold:.2f}"
            ),
            transform=tail_axis.transAxes,
            ha="left",
            va="top",
            color=UPPER_BOUND_COLOR,
            fontsize=6.5,
            bbox=label_box,
            zorder=5,
        )

        x_padding = 0.025 * np.ptp(displayed_thresholds)
        full_axis.set_xlim(
            displayed_thresholds[0] - x_padding,
            displayed_thresholds[-1] + x_padding,
        )
        figure.suptitle(
            (
                f"{_curvature_label(curvature_type)} percentile bounds "
                f"({mesh_type.replace('_', ' ')}, principal radius {principal_radius})"
            ),
            fontsize=8.0,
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


def generate_mesh_comparison_figure(
    *,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    principal_radii: Mapping[str, int] = DEFAULT_COMPARISON_PRINCIPAL_RADII,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    lower_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile
    ),
    upper_percentile: float = (
        PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile
    ),
    display_upper_percentile: float = 99.75,
    tail_max_percentage: float = 10.0,
    figure_size: tuple[float, float] = (7.1, 2.75),
    dpi: int = 300,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Compare pooled curvature-percentile curves across mesh variants.

    Principal radii are explicit per mesh because the mesh sampling densities
    differ. This is an exploratory comparison, not parameter optimization.
    """
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = Path(__file__).resolve().parent / "publication"
    publication_save_dir = Path(publication_save_dir)
    principal_radii = {
        str(mesh_type): int(principal_radius)
        for mesh_type, principal_radius in principal_radii.items()
    }
    uses_default_principal_radii = principal_radii == dict(
        DEFAULT_COMPARISON_PRINCIPAL_RADII
    )
    if not principal_radii:
        raise ValueError("principal_radii must contain at least one mesh type.")
    if any(principal_radius < 1 for principal_radius in principal_radii.values()):
        raise ValueError("Every principal radius must be a positive integer.")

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

    mesh_curves: dict[str, dict[str, object]] = {}
    for mesh_type, principal_radius in principal_radii.items():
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
            raise ValueError(
                f"Curvature percentiles for {mesh_type!r} must be increasing."
            )
        if np.any(np.diff(thresholds) < 0):
            raise ValueError(
                f"Curvature thresholds for {mesh_type!r} must be nondecreasing."
            )

        display_mask = percentiles <= display_upper_percentile
        mesh_curves[mesh_type] = {
            "principal_radius": principal_radius,
            "thresholds": thresholds[display_mask],
            "percentages_above": 100.0 - percentiles[display_mask],
            "lower_threshold": (
                curvature_percentiles.curvature_value_at_percentile(
                    curvature_type,
                    lower_percentile,
                )
            ),
            "upper_threshold": (
                curvature_percentiles.curvature_value_at_percentile(
                    curvature_type,
                    upper_percentile,
                )
            ),
            "source_percentiles_csv": str(
                curvature_percentiles._percentiles_path()
            ),
            "source_metadata_json": str(curvature_percentiles._metadata_path()),
            "source_artifact_metadata": curvature_percentiles.metadata,
        }

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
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
        all_displayed_thresholds = []
        mesh_legend_handles = []

        for mesh_index, (mesh_type, curve) in enumerate(mesh_curves.items()):
            color = MESH_COLORS.get(
                mesh_type,
                plt.get_cmap("tab10")(mesh_index),
            )
            thresholds = np.asarray(curve["thresholds"], dtype=float)
            percentages_above = np.asarray(
                curve["percentages_above"],
                dtype=float,
            )
            all_displayed_thresholds.append(thresholds)
            label = (
                f"{mesh_type.replace('_', ' ').title()} "
                f"(radius {curve['principal_radius']})"
            )
            mesh_legend_handles.append(
                Line2D([0], [0], color=color, linewidth=1.5, label=label)
            )

            for axis in axes:
                axis.plot(
                    thresholds,
                    percentages_above,
                    color=color,
                    linewidth=1.35,
                    zorder=2,
                )

            full_axis.scatter(
                [curve["lower_threshold"]],
                [100.0 - lower_percentile],
                marker="o",
                s=22,
                color=color,
                edgecolor="white",
                linewidth=0.5,
                zorder=4,
            )
            for axis in axes:
                axis.scatter(
                    [curve["upper_threshold"]],
                    [100.0 - upper_percentile],
                    marker="D",
                    s=20,
                    color=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=4,
                )

        for axis in axes:
            axis.grid(color="0.88", linewidth=0.45, zorder=0)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(length=2.5, width=0.55)
            axis.set_xlabel("Curvature threshold")
            axis.set_ylabel("Vertices at or above threshold (%)")

        full_axis.set_ylim(0, 100)
        full_axis.set_title(
            (
                "a   Pooled percentile curves "
                f"(through {display_upper_percentile:g}th)"
            ),
            loc="left",
            pad=5,
        )
        tail_axis.set_ylim(0, tail_max_percentage)
        tail_axis.set_title(
            f"b   Upper tails (0-{tail_max_percentage:g}%)",
            loc="left",
            pad=5,
        )

        percentile_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="0.25",
                markeredgecolor="white",
                markersize=4.5,
                label=(
                    f"{lower_percentile:g}th percentile "
                    f"({100 - lower_percentile:g}% above)"
                ),
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor="0.25",
                markeredgecolor="white",
                markersize=4.2,
                label=(
                    f"{upper_percentile:g}th percentile "
                    f"({100 - upper_percentile:g}% above)"
                ),
            ),
        ]
        full_axis.legend(
            handles=mesh_legend_handles + percentile_handles,
            loc="upper right",
            fontsize=6.0,
            frameon=True,
            framealpha=0.94,
            facecolor="white",
            edgecolor="0.82",
            borderpad=0.45,
            labelspacing=0.35,
            handlelength=1.8,
        )

        concatenated_thresholds = np.concatenate(all_displayed_thresholds)
        x_padding = 0.025 * np.ptp(concatenated_thresholds)
        full_axis.set_xlim(
            float(np.min(concatenated_thresholds) - x_padding),
            float(np.max(concatenated_thresholds) + x_padding),
        )
        figure.suptitle(
            f"{_curvature_label(curvature_type)} percentiles across mesh variants",
            fontsize=8.0,
        )

    radius_filename = "-".join(
        f"{mesh_type.replace('_', '-')}-{_filename_value(radius)}"
        for mesh_type, radius in principal_radii.items()
    )
    filename_stem = "_".join(
        (
            "curvature-percentile-mesh-comparison",
            f"curv-{curvature_type}-superlevel",
            f"radii-{radius_filename}",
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
    provenance = {
        "figure": "dendritic_spine_curvature_percentile_mesh_comparison",
        "analysis_role": "exploratory_mesh_comparison",
        "selection_method": "visual_elbow_heuristic",
        "distribution": "vertex_weighted_curvature_values_pooled_across_dendrites",
        "curvature_type": curvature_type,
        "curvature_filtration": "superlevel",
        "principal_radii": principal_radii,
        "principal_radius_policy": (
            "Original and smooth use the established TDS convenience radius; "
            "smooth_resized uses the provisional paper radius."
            if uses_default_principal_radii
            else "Explicit caller-supplied radius for each mesh type."
        ),
        "lower_percentile": lower_percentile,
        "upper_percentile": upper_percentile,
        "display_upper_percentile": display_upper_percentile,
        "tail_max_percentage": tail_max_percentage,
        "mesh_curves": {
            mesh_type: {
                key: value
                for key, value in curve.items()
                if key not in {"thresholds", "percentages_above"}
            }
            for mesh_type, curve in mesh_curves.items()
        },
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
    """Generate the paper selection and exploratory mesh-comparison figures."""
    results = (
        generate_curvature_percentile_selection_figure(),
        generate_mesh_comparison_figure(),
    )
    for result in results:
        print(f"Saved PNG: {result['png_path']}")
        print(f"Saved PDF: {result['pdf_path']}")
        print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
