"""Pairwise ROI-bound sensitivity heatmaps of Hilbert-count survival curves.

Each panel shifts two of the four ROI bounds by absolute offsets. The colour
of a cell is the dataset-wide relative L1 distance between the variant and the
reference-ROI survival curves, pooled over the full large-dendrite cohort.
The centre cell of every panel is the reference ROI and is zero by
construction. Values come from ``scripts.ds.compute_roi_bound_sensitivity``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR, DS_ROI_BOUND_SENSITIVITY_ROOT
from dataclasses import asdict
from figures.ds.style import COMPARISON_STYLE
from scripts.ds.compute_roi_bound_sensitivity import (
    ROI_BOUND_SENSITIVITY_ANALYSIS_NAME,
    summarize_single_bound_changes,
    compute_and_save_roi_bound_sensitivity,
    summarize_roi_bound_sensitivity,
)

# Panel order of the 2 x 3 grid, as (horizontal bound, vertical bound).
PANEL_PAIRS = (
    ("min_curvature", "max_curvature"),
    ("min_dist", "max_dist"),
    ("min_curvature", "min_dist"),
    ("min_curvature", "max_dist"),
    ("max_curvature", "min_dist"),
    ("max_curvature", "max_dist"),
)
BOUND_SYMBOLS = {
    "min_dist": r"r_{\min}",
    "max_dist": r"r_{\max}",
    "min_curvature": r"c_{\min}",
    "max_curvature": r"c_{\max}",
}
BOUND_TITLE_SYMBOLS = {
    "min_dist": r"\mathbf{r}_{\mathbf{min}}",
    "max_dist": r"\mathbf{r}_{\mathbf{max}}",
    "min_curvature": r"\mathbf{c}_{\mathbf{min}}",
    "max_curvature": r"\mathbf{c}_{\mathbf{max}}",
}
BOUND_TICKS = {
    "min_dist": (-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15),
    "max_dist": (-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15),
    "min_curvature": (-6, -3, 0, 3, 6),
    "max_curvature": (-24, -12, 0, 12, 24),
}
# Horizontal axes have less room per label than vertical axes.
HORIZONTAL_DISTANCE_TICKS = (-0.1, 0.0, 0.1)
# Colour scale cap; larger values use the darkest colour and the top colorbar
# tick reads ">= cap". Contours and saved values are not capped.
COLOR_MAXIMUM_PERCENT = 10.0
# Below the colour cap, so contour lines stay on light-to-medium cells.
CONTOUR_LEVELS_PERCENT = (2.5, 5.0)
COLORMAP = "Blues"
REFERENCE_OUTLINE_COLOR = "#a23b72"
CONTOUR_COLOR = "#2b2b2b"


def _cell_edges(levels: np.ndarray) -> np.ndarray:
    """Return cell edges for sorted, possibly nonuniform, level centres."""
    midpoints = 0.5 * (levels[1:] + levels[:-1])
    return np.concatenate((
        [levels[0] - (midpoints[0] - levels[0])],
        midpoints,
        [levels[-1] + (levels[-1] - midpoints[-1])],
    ))


def _tick_label(value: float, bound: str) -> str:
    if value == 0:
        return "0"
    if "curvature" in bound:
        text = f"{value:+g}"
    else:
        text = f"{value:+.2f}".rstrip("0")
    return text.replace("-", "\N{MINUS SIGN}")


def _panel_grid(summary: pd.DataFrame, bound_x: str, bound_y: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x offsets, y offsets, and pooled relative L1 in percent [y, x]."""
    stored = summary[(summary.bound_x == bound_x) & (summary.bound_y == bound_y)]
    swap = stored.empty
    if swap:
        stored = summary[(summary.bound_x == bound_y) & (summary.bound_y == bound_x)]
    if stored.empty:
        raise ValueError(f"No ROI-sensitivity rows for {bound_x} x {bound_y}")
    x_column, y_column = ("offset_y", "offset_x") if swap else ("offset_x", "offset_y")
    grid = stored.pivot(index=y_column, columns=x_column, values="pooled_relative_l1_distance")
    return (
        grid.columns.to_numpy(dtype=float),
        grid.index.to_numpy(dtype=float),
        100.0 * grid.to_numpy(dtype=float),
    )


def generate_hilbert_count_roi_bound_sensitivity(
    *,
    data_dir: str | Path | None = None,
    analysis_dir: str | Path = DS_ROI_BOUND_SENSITIVITY_ROOT / ROI_BOUND_SENSITIVITY_ANALYSIS_NAME,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    figure_size: tuple[float, float] = (7.0, 3.5),
    dpi: int = 600,
) -> dict[str, Path]:
    """Export the six pairwise ROI-bound sensitivity heatmaps.

    Loads the saved per-dendrite analysis, computing it first from
    ``data_dir`` when it does not exist. The saved analysis must use the
    current paper configuration.
    """
    analysis_dir = Path(analysis_dir)
    metrics_path = analysis_dir / "per_dendrite_metrics.csv"
    metadata_path = analysis_dir / "metadata.json"
    if not metrics_path.is_file():
        if data_dir is None:
            raise FileNotFoundError(
                f"No ROI-sensitivity analysis at {analysis_dir}; pass data_dir to compute it."
            )
        compute_and_save_roi_bound_sensitivity(
            data_dir=data_dir, output_dir=analysis_dir,
            file_nums=DSFiles.LARGE_FILE_NUMS, analysis_name=analysis_dir.name,
        )
    analysis_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if analysis_metadata["configuration"] != json.loads(json.dumps(asdict(PAPER_HILBERT_COUNT_CONFIGURATION))):
        raise ValueError(
            "Saved ROI-sensitivity analysis does not use the current paper "
            f"configuration; recompute it: {analysis_dir}"
        )
    per_dendrite = pd.read_csv(metrics_path)
    summary = summarize_roi_bound_sensitivity(per_dendrite)
    reference_bounds = analysis_metadata["reference_bounds"]

    color_maximum = COLOR_MAXIMUM_PERCENT
    capped_cell_fraction = float(
        (100.0 * summary["pooled_relative_l1_distance"] > color_maximum).mean()
    )
    cmap = plt.get_cmap(COLORMAP)
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=color_maximum)
    panels = []
    with plt.rc_context(COMPARISON_STYLE):
        figure, axes = plt.subplots(2, 3, figsize=figure_size, layout="constrained")
        figure.get_layout_engine().set(w_pad=0.04, h_pad=0.02, wspace=0.07, hspace=0.02)
        for index, (axis, (bound_x, bound_y)) in enumerate(zip(axes.flat, PANEL_PAIRS)):
            x_levels, y_levels, values = _panel_grid(summary, bound_x, bound_y)
            if len(x_levels) != len(y_levels):
                raise ValueError("Square cells require equal level counts for both bounds")
            axis.set_box_aspect(1)
            mesh = axis.pcolormesh(
                _cell_edges(x_levels), _cell_edges(y_levels), values,
                cmap=cmap, norm=norm, shading="flat", rasterized=True,
            )
            contours = axis.contour(
                x_levels, y_levels, values, levels=CONTOUR_LEVELS_PERCENT,
                colors=CONTOUR_COLOR, linewidths=0.6,
            )
            axis.clabel(contours, fmt=lambda level: f"{level:g}%", fontsize=6, inline_spacing=2)
            x_edges, y_edges = _cell_edges(x_levels), _cell_edges(y_levels)
            x_centre, y_centre = np.flatnonzero(x_levels == 0)[0], np.flatnonzero(y_levels == 0)[0]
            axis.add_patch(Rectangle(
                (x_edges[x_centre], y_edges[y_centre]),
                x_edges[x_centre + 1] - x_edges[x_centre],
                y_edges[y_centre + 1] - y_edges[y_centre],
                fill=False, edgecolor=REFERENCE_OUTLINE_COLOR, linewidth=1.0, zorder=4,
            ))
            for set_ticks, set_labels, bound in (
                (axis.set_xticks, axis.set_xlabel, bound_x),
                (axis.set_yticks, axis.set_ylabel, bound_y),
            ):
                ticks = BOUND_TICKS[bound]
                if bound is bound_x and "dist" in bound:
                    ticks = HORIZONTAL_DISTANCE_TICKS
                set_ticks(ticks, [_tick_label(tick, bound) for tick in ticks])
                set_ticks(x_levels if bound is bound_x else y_levels, minor=True)
                reference = reference_bounds[bound]
                set_labels(
                    rf"$\Delta {BOUND_SYMBOLS[bound]}$ (ROI {reference:.2f})", labelpad=2,
                )
            axis.tick_params(length=2.5, width=0.55, labelsize=7)
            axis.tick_params(which="minor", length=1.3, width=0.45)
            axis.set_title(
                rf"({chr(97 + index)})  ${BOUND_TITLE_SYMBOLS[bound_x]}$ and "
                rf"${BOUND_TITLE_SYMBOLS[bound_y]}$",
                loc="left", fontsize=9, fontweight="bold", pad=5,
            )
            panels.append({
                "bound_x": bound_x, "bound_y": bound_y,
                "maximum_pooled_relative_l1_percent": float(np.nanmax(values)),
            })
        colorbar = figure.colorbar(mesh, ax=axes, fraction=0.035, pad=0.02)
        colorbar.set_label(
            "Dataset-wide relative L1 distance to ROI (%)", rotation=270, labelpad=11,
        )
        colorbar_ticks = np.arange(0.0, color_maximum + 1e-9, 2.5)
        colorbar.set_ticks(
            colorbar_ticks,
            labels=[f"{tick:g}" for tick in colorbar_ticks[:-1]] + [rf"$\geq {color_maximum:g}$"],
        )
        colorbar.ax.tick_params(length=2.5, width=0.55, labelsize=7)
        # Square panels leave slack in the layout; match the colorbar to the
        # top of the upper heatmaps and the bottom of the lower heatmaps.
        figure.canvas.draw()
        figure.set_layout_engine("none")
        # Square panels leave horizontal slack after the height reduction.
        # Bring the outer columns inward, keeping the middle column centred.
        column_inset = 0.12 / figure_size[0]
        for row in axes:
            for axis, shift in zip(row, (column_inset, 0.0, -column_inset)):
                position = axis.get_position()
                axis.set_position([position.x0 + shift, position.y0,
                                   position.width, position.height])
        top = axes[0, -1].get_position().y1
        bottom = axes[-1, -1].get_position().y0
        colorbar_position = colorbar.ax.get_position()
        colorbar.ax.set_position(
            [colorbar_position.x0 - column_inset, bottom, colorbar_position.width, top - bottom]
        )

        output_dir = Path(publication_save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "hilbert_count_roi_bound_sensitivity_all_large_dendrites"
        paths = {suffix: output_dir / f"{stem}.{suffix}" for suffix in ("png", "pdf", "json")}
        for suffix in ("png", "pdf"):
            figure.savefig(paths[suffix], dpi=dpi)
        plt.close(figure)

    metadata = {
        "figure": "dendritic_spine_hilbert_count_roi_bound_sensitivity",
        "analysis_dir": str(analysis_dir),
        "analysis_metadata": analysis_metadata,
        "plotted_metric": "pooled_relative_l1_distance in percent",
        "panel_pairs": [list(pair) for pair in PANEL_PAIRS],
        "panels": panels,
        "single_bound_changes": summarize_single_bound_changes(
            summary, reference_bounds, analysis_metadata["curvature_level_percentiles"],
        ).to_dict(orient="records"),
        "contour_levels_percent": list(CONTOUR_LEVELS_PERCENT),
        "color_scale_percent": [0.0, float(color_maximum)],
        "color_scale_capped": True,
        "capped_variant_fraction": capped_cell_fraction,
        "colormap": COLORMAP,
        "reference_cell": "outlined; zero by construction",
        "figure_size_inches": list(figure_size),
        "output_dpi": dpi,
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> None:
    """Render the ROI-bound sensitivity heatmaps from the saved analysis."""
    import os

    paths = generate_hilbert_count_roi_bound_sensitivity(
        data_dir=os.environ.get("DENDRITIC_SPINE_DATA_DIR"),
    )
    for kind, path in paths.items():
        print(f"Saved {kind.upper()}: {path}")


if __name__ == "__main__":
    main()
