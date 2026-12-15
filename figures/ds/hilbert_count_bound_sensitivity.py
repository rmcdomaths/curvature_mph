"""Four one-bound-at-a-time Hilbert-count survival comparisons for d009.

Run ``python -m figures.ds.hilbert_count_bound_sensitivity`` with
DENDRITIC_SPINE_DATA_DIR set. Distance bounds are filtration radii, distinct
from the fixed principal-curvature fitting radius. Curvature sweeps use
absolute natural curvature values, not percentile coordinates.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import multipers as mp
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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
from preprocess.bio_data import TDS
from scripts.ds.curvature_range_from_saved_percentiles import curvature_range_from_saved_percentiles
from scripts.ds.hilbert_count import count_survival_function, hilbert_count_probability_distribution
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory


BoundName = Literal["max_distance", "min_distance", "min_curvature", "max_curvature"]
BOUND_INDICES = {"min_distance": 0, "max_distance": 1, "min_curvature": 2, "max_curvature": 3}
PANEL_LABELS = {
    "max_distance": ("Maximum radius", r"$r_{\max}$"),
    "min_distance": ("Minimum radius", r"$r_{\min}$"),
    "min_curvature": ("Minimum curvature threshold", r"$c_{\min}$"),
    "max_curvature": ("Maximum curvature threshold", r"$c_{\max}$"),
}

FIGURE_TITLE = "Sensitivity of the Hilbert-count survival curve to the ROI bounds"

# Editable sweep settings: absolute (minimum, maximum) values for each bound.
# The reference is always included separately, without rounding its values.
BOUND_RANGES = {
    "max_distance": (0.35, 1.3),
    "min_distance": (0.0, 0.65),
    "min_curvature": (-5, 45),
    "max_curvature": (15, 130),
}
# Number of evenly spaced values per panel; nearby samples/reference are extra.
BOUND_NUM_LEVELS = 25
# Display limits only; full count-survival curves are retained in the sidecar.
SURVIVAL_X_RANGE = (0, 45)
# Extra samples close to the reference, included only inside the chosen range.
NEAR_REFERENCE_OFFSETS = {
    "max_distance": (-0.04, -0.02, 0.02, 0.04),
    "min_distance": (-0.02, -0.01, 0.01, 0.02),
    "min_curvature": (-2, -1, 1, 2),
    "max_curvature": (-4, -2, 2, 4),
}


def single_bound_windows(
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
    bound: BoundName,
    values: Sequence[float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Change only one natural-coordinate bound; reject inadmissible windows."""
    if bound not in BOUND_INDICES:
        raise ValueError(f"Unknown bound: {bound}")
    windows = []
    for value in values:
        bounds = [*distance_range, *curvature_range]
        bounds[BOUND_INDICES[bound]] = float(value)
        r0, r1, c0, c1 = bounds
        if not np.all(np.isfinite(bounds)) or not (0 <= r0 < r1 and c0 < c1):
            raise ValueError(f"Inadmissible window for {bound}={value}: {bounds}")
        windows.append(((r0, r1), (c0, c1)))
    return windows


def generate_hilbert_count_bound_sensitivity(
    *,
    data_dir: str | Path,
    file_num: str = "d009",
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    reference_curvature_range: tuple[float, float] | None = None,
    bound_values: Mapping[BoundName, Sequence[float]] | None = None,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    dpi: int = 600,
) -> dict[str, Path]:
    """Export four panels, holding the other three bounds fixed in each.

    BOUND_RANGES and BOUND_NUM_LEVELS control the absolute sweep intervals and
    evenly spaced levels. NEAR_REFERENCE_OFFSETS adds local samples within each
    interval. Percentiles only resolve the
    default reference once; every alternative uses absolute curvature bounds.
    Explicit bound_values may override any panel. The reference is included
    automatically. These settings describe sensitivity, not parameter quality.
    """
    if configuration.curvature_filtration != "superlevel":
        raise ValueError("This figure requires a superlevel curvature filtration.")
    resolution = configuration.hilbert_resolution
    if len(resolution) != 2 or any(isinstance(n, bool) or int(n) != n or n < 2 for n in resolution):
        raise ValueError("Hilbert resolution must contain two integers >= 2.")
    percentile_path = None
    if reference_curvature_range is None:
        reference_curvature_range, percentile_path = curvature_range_from_saved_percentiles(
            mesh_type=configuration.mesh_type, principal_radius=configuration.principal_radius,
            curvature_type=configuration.curvature_type,
            curvature_percentiles=(configuration.lower_percentile, configuration.upper_percentile),
            curvature_percentiles_dir=Path(curvature_percentiles_dir),
        )
    distance_range = configuration.distance_range()
    r0, r1 = distance_range
    c0, c1 = reference_curvature_range
    reference_values = {"max_distance": r1, "min_distance": r0, "min_curvature": c0, "max_curvature": c1}
    if bound_values is not None and set(bound_values) - set(BOUND_INDICES):
        raise ValueError("bound_values contains unknown bounds.")
    if isinstance(BOUND_NUM_LEVELS, bool) or int(BOUND_NUM_LEVELS) != BOUND_NUM_LEVELS or BOUND_NUM_LEVELS < 2:
        raise ValueError("BOUND_NUM_LEVELS must be an integer >= 2.")
    panels = {}
    for bound in BOUND_INDICES:
        explicit = bound_values is not None and bound in bound_values
        if explicit:
            selected = bound_values[bound]
        else:
            low, high = BOUND_RANGES[bound]
            if not np.all(np.isfinite([low, high])) or not low < high:
                raise ValueError(f"Invalid BOUND_RANGES interval for {bound}.")
            selected = list(np.linspace(low, high, BOUND_NUM_LEVELS))
            selected.extend(reference_values[bound] + offset for offset in NEAR_REFERENCE_OFFSETS[bound]
                            if low <= reference_values[bound] + offset <= high)
        values = sorted(set(float(value) for value in selected) | {reference_values[bound]})
        if len(values) < 2:
            raise ValueError(f"At least two distinct levels are required for {bound}.")
        panels[bound] = {"values": values, "windows": single_bound_windows(
            distance_range, reference_curvature_range, bound, values)}

    presentation_dir = minimal_presentation_directory(
        minimal_presentation_root, distance_filtration=configuration.distance_filtration,
        curvature_type=configuration.curvature_type, curvature_filtration=configuration.curvature_filtration,
        mesh_type=configuration.mesh_type, principal_radius=configuration.principal_radius,
    )
    tds = TDS(file_num=file_num, data_dir=Path(data_dir).expanduser(), save_dir=presentation_dir,
              mesh_type=configuration.mesh_type, principal_radius=configuration.principal_radius,
              load_obj=False, load_spine_counts=False)
    cache = {}
    for panel in panels.values():
        for distance, curvature in panel["windows"]:
            key = (distance, curvature)
            if key not in cache:
                matrix = hilbert_matrix_from_saved_minpres(
                    tds, distance_filtration=configuration.distance_filtration,
                    curvature_type=configuration.curvature_type,
                    curvature_filtration=configuration.curvature_filtration,
                    distance_range=distance, curvature_range=curvature, hilbert_resolution=resolution,
                )
                cache[key] = matrix
    thresholds = np.arange(max(int(matrix.max()) for matrix in cache.values()) + 2)
    for bound, panel in panels.items():
        panel["reference_value"] = reference_values[bound]
        panel["levels_source"] = "explicit" if bound_values is not None and bound in bound_values else "in_script_absolute_ranges"
        panel["curves"] = []
        for value, (distance, curvature) in zip(panel["values"], panel.pop("windows")):
            matrix = cache[(distance, curvature)]
            panel["curves"].append({
                "value": value, "is_reference": value == reference_values[bound],
                "distance_range": distance, "curvature_range": curvature,
                "grid_entry_count": int(matrix.size),
                "count_probability_mass": hilbert_count_probability_distribution(matrix).tolist(),
                "survival": count_survival_function(matrix, thresholds).tolist(),
            })

    figure_size = (7.0, 3.65)
    with plt.rc_context(COMPARISON_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=figure_size, sharex=True, sharey=True)
        figure.subplots_adjust(left=0.09, right=0.91, bottom=0.18, top=0.86, hspace=0.38, wspace=0.26)
        figure.suptitle(FIGURE_TITLE, x=0.5, y=0.985, fontsize=10)
        # One shared label stays legible when the individual panels are short.
        figure.supylabel(r"Fraction with $\geq \xi$ components", x=0.012, fontsize=8)
        colorbars = {}
        for index, (ax, (bound, panel)) in enumerate(zip(axes.flat, panels.items())):
            # Raising a maximum expands the ROI; raising a minimum shrinks it.
            cmap_name = "coolwarm_r" if bound in {"max_distance", "max_curvature"} else "coolwarm"
            cmap = plt.get_cmap(cmap_name)
            panel["colormap"] = cmap_name
            low, high = min(panel["values"]), max(panel["values"])
            reference_value = panel["reference_value"]
            # One-sided explicit sweeps still place the reference at neutral.
            color_low = low if low < reference_value else reference_value - (high-reference_value)
            color_high = high if high > reference_value else reference_value + (reference_value-low)
            norm = TwoSlopeNorm(vmin=color_low, vcenter=reference_value, vmax=color_high)
            panel["color_scale"] = {"minimum": color_low, "reference": reference_value, "maximum": color_high}
            for curve in panel["curves"]:
                if curve["is_reference"]:
                    reference_curve = curve
                    continue
                ax.plot(thresholds, curve["survival"], color=cmap(norm(curve["value"])),
                        linewidth=0.7, alpha=0.72, zorder=2)
            # Draw last so the same reference is unmistakable in every panel.
            reference_line, = ax.plot(thresholds, reference_curve["survival"],
                                      color="#111111", linewidth=1.6, linestyle="-", zorder=5)
            reference_line.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
            title, symbol = PANEL_LABELS[bound]
            ax.set_title(f"({chr(97+index)}) {title}", loc="left", fontsize=9)
            # Even spacing on the displayed colorbar, with the reference at
            # its midpoint, despite unequal numerical ranges on either side.
            ticks = norm.inverse(np.linspace(0, 1, 5))
            panel["colorbar_ticks"] = ticks.tolist()
            colorbar = figure.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                                      fraction=0.045, pad=0.035, ticks=ticks)
            colorbar.set_label(symbol, labelpad=10, rotation=270)
            colorbars[bound] = colorbar
            precision = 2 if bound in {"max_distance", "min_distance"} else 1
            colorbar.ax.set_yticklabels([f"{value:.{precision}f}" for value in ticks])
            colorbar.ax.axhline(panel["reference_value"], color="black", linewidth=1.0)
            ax.set_xlim(*SURVIVAL_X_RANGE)
            ax.set_ylim(0, 1.04)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            ax.spines[["top", "right"]].set_visible(False)
            if index >= 2:
                ax.set_xlabel(r"Component-count threshold $\xi$")
        figure.legend(handles=[Line2D([], [], color="#111111", linestyle="-", linewidth=1.6,
                                      label=(r"Hilbert-count survival curve for our chosen ROI "
                                             rf"$\mathcal{{R}}=[{r0:.2f},{r1:.2f}]\times[{c0:.2f},{c1:.2f}]$"))],
                      loc="lower center", bbox_to_anchor=(0.5, -0.005), frameon=False)
        # Tick widths differ; align c_max to the existing r_max label position.
        figure.canvas.draw()
        radius_label = colorbars["max_distance"].ax.yaxis.label
        label_x = figure.transFigure.inverted().transform(
            radius_label.get_transform().transform(radius_label.get_position())
        )[0]
        curvature_axis = colorbars["max_curvature"].ax
        label_y = curvature_axis.get_position().y0 + curvature_axis.get_position().height / 2
        curvature_axis.yaxis.set_label_coords(label_x, label_y, transform=figure.transFigure)
        output_dir = Path(publication_save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths = {suffix: output_dir / f"{file_num}_hilbert_count_bound_sensitivity.{suffix}"
                 for suffix in ("png", "pdf", "json")}
        for suffix in ("png", "pdf"):
            figure.savefig(paths[suffix], dpi=dpi)
        plt.close(figure)

    metadata = {
        "file_num": file_num, "data_dir": str(Path(data_dir).expanduser()),
        "configuration": asdict(configuration), "homological_degree": 0,
        "reference_distance_range": distance_range, "reference_curvature_range": reference_curvature_range,
        "reference_curvature_source": "explicit_absolute_bounds" if percentile_path is None else "saved_pooled_percentiles",
        "curvature_percentiles_path": str(percentile_path) if percentile_path is not None else None,
        "minimal_presentation_path": str(presentation_dir / f"{file_num}_minpres.pkl"),
        "interpretation": "Descriptive sensitivity, no annotation-based scoring or parameter selection",
        "radius_interpretation": "Distance-filtration bounds vary; principal-curvature fitting radius stays fixed",
        "curvature_coordinates": "absolute natural curvature; superlevel sign handled by vectorization",
        "probability_measure": "uniform_over_each_window_grid_entries",
        "survival_definition": "fraction of Hilbert-matrix entries >= k",
        "survival_rendering": "integer-threshold values connected by line segments",
        "thresholds": thresholds.tolist(), "panels": panels,
        "colormap": "coolwarm; reversed for maximum bounds",
        "color_interpretation": "red shrinks the ROI; blue expands the ROI relative to the reference",
        "color_normalization": "TwoSlopeNorm centered on each reference bound",
        "in_script_bound_ranges": BOUND_RANGES, "in_script_bound_num_levels": BOUND_NUM_LEVELS,
        "in_script_near_reference_offsets": NEAR_REFERENCE_OFFSETS,
        "survival_y_limits": (0, 1.04), "colorbar_ticks": "five_evenly_spaced_color_positions_including_reference",
        "survival_x_limits": SURVIVAL_X_RANGE,
        "alternative_curve_style": {"linewidth": 0.7, "alpha": 0.72},
        "reference_curve_style": {"color": "#111111", "linewidth": 1.6, "linestyle": "-",
                                  "white_halo_linewidth": 2.6},
        "figure_title": FIGURE_TITLE, "figure_size_inches": figure_size, "output_dpi": dpi,
        "numpy_version": np.__version__, "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    """Render d009 using the local data environment variable."""
    for kind, path in generate_hilbert_count_bound_sensitivity(
        data_dir=os.environ["DENDRITIC_SPINE_DATA_DIR"],
    ).items():
        print(f"{kind.upper()}: {path}")


if __name__ == "__main__":
    main()
